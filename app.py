# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "streamlit>=1.38.0",
#     "plotly>=5.18.0",
#     "pandas>=2.0.0",
#     "pyyaml>=6.0",
# ]
# ///
"""
llm-d Architecture Simulator
==============================
Interactive Streamlit dashboard visualizing three advanced llm-d deployment
patterns: Prefill/Decode disaggregation, Precise Prefix Caching, and
Mixture of Experts (MoE).

Run with:
    uv run streamlit run app.py
"""

import hashlib
import random
import time
from dataclasses import dataclass, field

import plotly.graph_objects as go
import streamlit as st
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class PodInfo:
    name: str
    role: str  # "prefill", "decode", "prefill-decode"
    ip: str
    running_requests: int = 0
    queue_depth: int = 0
    kv_cache_pct: float = 0.0
    prefix_hit_ratio: float = 0.0
    gpu_count: int = 1
    gpu_memory_gb: int = 80


@dataclass
class KVBlock:
    block_hash: str
    tokens: list[int] = field(default_factory=list)
    device_tier: str = "gpu"  # "gpu", "cpu", "disk"
    speculative: bool = False
    pod_name: str = ""
    timestamp: float = 0.0


@dataclass
class KVEvent:
    event_type: str  # "BlockStored", "BlockRemoved", "AllBlocksCleared"
    pod_name: str
    pod_ip: str
    block_hashes: list[str] = field(default_factory=list)
    device_tier: str = "gpu"
    topic: str = ""
    timestamp: float = 0.0


# ---------------------------------------------------------------------------
# Simulation: Block Hash Computation (FNV-64a style)
# ---------------------------------------------------------------------------

def compute_block_hashes(
    prompt_tokens: list[int],
    block_size: int,
    hash_seed: str = "42",
) -> list[str]:
    """Simulate FNV-64a block hash chaining as done by the token processor."""
    blocks = []
    parent_hash = hash_seed
    num_blocks = len(prompt_tokens) // block_size

    for i in range(num_blocks):
        chunk = prompt_tokens[i * block_size : (i + 1) * block_size]
        data = f"{parent_hash}:{','.join(str(t) for t in chunk)}"
        block_hash = hashlib.sha256(data.encode()).hexdigest()[:12]
        parent_hash = block_hash
        blocks.append(block_hash)
    return blocks


def generate_prompt_tokens(length: int, shared_prefix_length: int = 0,
                           base_tokens: list[int] | None = None) -> list[int]:
    if base_tokens and shared_prefix_length > 0:
        prefix = base_tokens[:shared_prefix_length]
        suffix = [random.randint(100, 30000) for _ in range(length - len(prefix))]
        return prefix + suffix
    return [random.randint(100, 30000) for _ in range(length)]


# ---------------------------------------------------------------------------
# Simulation: P/D Decider
# ---------------------------------------------------------------------------

def pd_decider(
    input_tokens: int,
    match_blocks: int,
    block_size: int,
    non_cached_threshold: int,
) -> dict:
    """Simulate the prefix-based PD decider logic."""
    cached_tokens = match_blocks * block_size
    non_cached_tokens = max(0, input_tokens - cached_tokens)
    disaggregate = non_cached_tokens >= non_cached_threshold and non_cached_threshold > 0

    return {
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "non_cached_tokens": non_cached_tokens,
        "threshold": non_cached_threshold,
        "decision": "DISAGGREGATE" if disaggregate else "DECODE-ONLY",
        "reason": (
            f"nonCachedTokens ({non_cached_tokens}) >= threshold ({non_cached_threshold})"
            if disaggregate else
            f"nonCachedTokens ({non_cached_tokens}) < threshold ({non_cached_threshold}) — "
            f"suffix is short, decode pod can handle it"
        ),
    }


# ---------------------------------------------------------------------------
# Simulation: KV Block Index
# ---------------------------------------------------------------------------

def build_index(events: list[KVEvent]) -> dict[str, list[dict]]:
    """Build an in-memory KV block index from events."""
    index: dict[str, list[dict]] = {}
    for event in events:
        if event.event_type == "BlockStored":
            for bh in event.block_hashes:
                if bh not in index:
                    index[bh] = []
                existing_pods = {e["pod"] for e in index[bh]}
                if event.pod_name not in existing_pods:
                    index[bh].append({
                        "pod": event.pod_name,
                        "device": event.device_tier,
                        "speculative": False,
                        "time": event.timestamp,
                    })
        elif event.event_type == "BlockRemoved":
            for bh in event.block_hashes:
                if bh in index:
                    index[bh] = [e for e in index[bh] if e["pod"] != event.pod_name]
                    if not index[bh]:
                        del index[bh]
        elif event.event_type == "AllBlocksCleared":
            to_remove = []
            for bh, entries in index.items():
                index[bh] = [e for e in entries if e["pod"] != event.pod_name]
                if not index[bh]:
                    to_remove.append(bh)
            for bh in to_remove:
                del index[bh]
    return index


def score_prefix_match(
    block_hashes: list[str],
    index: dict[str, list[dict]],
    pod_names: list[str],
    device_weights: dict[str, float] | None = None,
) -> dict[str, dict]:
    """LongestPrefixScorer: score each pod by consecutive block matches."""
    if device_weights is None:
        device_weights = {"gpu": 1.0, "cpu": 0.8, "disk": 0.5}

    pod_scores: dict[str, dict] = {
        name: {"raw_score": 0.0, "match_length": 0, "total_blocks": len(block_hashes)}
        for name in pod_names
    }

    for name in pod_names:
        consecutive = 0
        weighted_sum = 0.0
        for bh in block_hashes:
            entries = index.get(bh, [])
            pod_entry = next((e for e in entries if e["pod"] == name), None)
            if pod_entry is None:
                break
            consecutive += 1
            weighted_sum += device_weights.get(pod_entry["device"], 0.5)
        pod_scores[name]["match_length"] = consecutive
        pod_scores[name]["raw_score"] = weighted_sum

    # Normalize to [0, 1]
    max_score = max((s["raw_score"] for s in pod_scores.values()), default=0)
    min_score = min((s["raw_score"] for s in pod_scores.values()), default=0)
    for name in pod_scores:
        if max_score == min_score:
            pod_scores[name]["normalized"] = 1.0 if max_score > 0 else 0.0
        else:
            pod_scores[name]["normalized"] = (
                (pod_scores[name]["raw_score"] - min_score) / (max_score - min_score)
            )
    return pod_scores


# ---------------------------------------------------------------------------
# Simulation: MoE Topology
# ---------------------------------------------------------------------------

def compute_moe_topology(
    data_parallel: int,
    data_local: int,
    tensor_parallel: int,
    expert_parallel: bool,
    gpus_per_pod: int = 8,
) -> dict:
    num_pods = data_parallel // data_local if data_local > 0 else 1
    pods = []
    for pod_idx in range(num_pods):
        start_rank = pod_idx * data_local
        ranks = list(range(start_rank, start_rank + data_local))
        pods.append({
            "name": f"worker-{pod_idx}",
            "ranks": ranks,
            "gpus": gpus_per_pod,
            "start_rank": start_rank,
            "is_head": pod_idx == 0,
        })

    return {
        "num_pods": num_pods,
        "pods": pods,
        "total_gpus": num_pods * gpus_per_pod,
        "total_ranks": data_parallel,
        "expert_parallel": expert_parallel,
        "tensor_parallel": tensor_parallel,
        "data_parallel": data_parallel,
        "data_local": data_local,
    }


def compute_moe_resources(
    num_pods: int,
    gpus_per_pod: int,
    gpu_memory_gb: int,
    cpu_per_pod: int = 128,
    memory_per_pod_gb: int = 512,
) -> dict:
    return {
        "total_gpus": num_pods * gpus_per_pod,
        "total_gpu_memory_tb": round(num_pods * gpus_per_pod * gpu_memory_gb / 1024, 1),
        "total_cpu_cores": num_pods * cpu_per_pod,
        "total_memory_tb": round(num_pods * memory_per_pod_gb / 1024, 1),
        "rdma_devices": num_pods,
        "per_pod": {
            "gpus": gpus_per_pod,
            "gpu_memory_gb": gpu_memory_gb * gpus_per_pod,
            "cpu": cpu_per_pod,
            "memory_gb": memory_per_pod_gb,
            "rdma": 1,
        },
    }


# ---------------------------------------------------------------------------
# YAML Generators
# ---------------------------------------------------------------------------

def generate_pd_yaml(
    prefill_replicas: int,
    decode_replicas: int,
    non_cached_threshold: int,
    prefill_weights: dict[str, int],
    decode_weights: dict[str, int],
    model_name: str,
) -> str:
    config = {
        "apiVersion": "inference.networking.x-k8s.io/v1alpha1",
        "kind": "EndpointPickerConfig",
        "plugins": [
            {"type": "prefix-cache-scorer"},
            {"type": "queue-scorer"},
            {"type": "prefill-filter"},
            {"type": "decode-filter"},
            {"type": "max-score-picker"},
            {
                "type": "prefix-based-pd-decider",
                "parameters": {"nonCachedTokens": non_cached_threshold},
            },
            {
                "type": "disagg-profile-handler",
                "parameters": {"deciders": {"prefill": "prefix-based-pd-decider"}},
            },
        ],
        "schedulingProfiles": [
            {
                "name": "prefill",
                "plugins": [
                    {"pluginRef": "prefill-filter"},
                    {"pluginRef": "max-score-picker"},
                    {"pluginRef": "prefix-cache-scorer", "weight": prefill_weights.get("prefix", 2)},
                    {"pluginRef": "queue-scorer", "weight": prefill_weights.get("queue", 1)},
                ],
            },
            {
                "name": "decode",
                "plugins": [
                    {"pluginRef": "decode-filter"},
                    {"pluginRef": "max-score-picker"},
                    {"pluginRef": "prefix-cache-scorer", "weight": decode_weights.get("prefix", 2)},
                    {"pluginRef": "queue-scorer", "weight": decode_weights.get("queue", 1)},
                ],
            },
        ],
    }
    return yaml.dump(config, default_flow_style=False, sort_keys=False)


def generate_moe_yaml(
    data_parallel: int,
    data_local: int,
    tensor_parallel: int,
    expert_parallel: bool,
    gpu_count: int,
    model_name: str,
) -> str:
    spec = {
        "apiVersion": "serving.kserve.io/v1alpha1",
        "kind": "LLMInferenceService",
        "metadata": {"name": "moe-deployment"},
        "spec": {
            "modelSpec": {"uri": f"hf://{model_name}"},
            "parallelism": {
                "data": data_parallel,
                "dataLocal": data_local,
                "tensor": tensor_parallel,
                "expert": expert_parallel,
            },
            "template": {
                "containers": [{
                    "name": "main",
                    "resources": {
                        "limits": {
                            "nvidia.com/gpu": str(gpu_count),
                            "rdma/roce_gdr": 1,
                            "cpu": 128,
                            "memory": "512Gi",
                        },
                    },
                }],
            },
        },
    }
    return yaml.dump(spec, default_flow_style=False, sort_keys=False)


# ---------------------------------------------------------------------------
# Streamlit App
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="llm-d Architecture Simulator",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        "<h1 style='margin-bottom:0'>🔬 llm-d Architecture Simulator</h1>"
        "<p style='color:gray; margin-top:4px; margin-bottom:0'>"
        "Interactive visualization of advanced llm-d deployment patterns</p>"
        "<p style='color:gray; font-size:0.8em; margin-top:2px'>"
        "Source: <a href='https://github.com/llm-d/llm-d-router' style='color:#888'>"
        "llm-d-router</a> &nbsp;|&nbsp; "
        "<a href='https://github.com/llm-d/llm-d-kv-cache' style='color:#888'>"
        "llm-d-kv-cache</a> &nbsp;|&nbsp; "
        "<a href='https://github.com/kubernetes-sigs/gateway-api-inference-extension' "
        "style='color:#888'>Gateway API Inference Extension</a></p>",
        unsafe_allow_html=True,
    )

    # ── Sidebar ──────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Global Settings")
        model_name = st.selectbox(
            "Model", ["granite-3.3-8b-instruct", "Qwen/Qwen3-0.6B",
                       "DeepSeek-R1-0528", "llama-3-70b"],
        )
        block_size = st.selectbox("KV Block Size (tokens)", [16, 64], index=0,
                                  help="Must match vLLM --block-size")
        hash_seed = st.text_input("Hash Seed", value="42",
                                  help="Must match PYTHONHASHSEED on vLLM pods")

    # ── Tabs ─────────────────────────────────────────────────────────────
    tab_pd, tab_cache, tab_moe = st.tabs([
        "Prefill/Decode Disaggregation",
        "Precise Prefix Cache",
        "MoE (Mixture of Experts)",
    ])

    # ══════════════════════════════════════════════════════════════════════
    # Tab 1: Prefill/Decode Disaggregation
    # ══════════════════════════════════════════════════════════════════════
    with tab_pd:
        st.subheader("Prefill/Decode Disaggregation")
        st.markdown("""
In P/D disaggregated serving, the inference pipeline is split across two pod pools:
- **Prefill pods** — handle the compute-heavy initial prompt processing
- **Decode pods** — handle the memory-bound token-by-token generation

The EPP's `disagg-profile-handler` decides whether to disaggregate each request
based on how much of the prompt is already cached on the selected decode pod.
If the uncached suffix is long, a separate prefill pod computes the KV-cache and
transfers it via **NIXL** (RDMA/TCP) to the decode pod.
        """)

        st.markdown("---")

        # ── Pod Topology ─────────────────────────────────────────────────
        st.markdown("#### Pod Topology")
        col_config_p, col_config_d = st.columns(2)
        with col_config_p:
            prefill_replicas = st.number_input("Prefill Replicas", 1, 4, 2, key="pd_pf_rep")
        with col_config_d:
            decode_replicas = st.number_input("Decode Replicas", 1, 4, 1, key="pd_dc_rep")

        prefill_pods = [
            PodInfo(f"prefill-{i}", "prefill", f"10.11.{i}.10",
                    running_requests=random.randint(2, 15),
                    queue_depth=random.randint(0, 5),
                    kv_cache_pct=random.uniform(0.2, 0.7))
            for i in range(prefill_replicas)
        ]
        decode_pods = [
            PodInfo(f"decode-{i}", "decode", f"10.11.{i}.20",
                    running_requests=random.randint(5, 25),
                    queue_depth=random.randint(0, 8),
                    kv_cache_pct=random.uniform(0.3, 0.9),
                    prefix_hit_ratio=random.uniform(0.1, 0.95))
            for i in range(decode_replicas)
        ]

        col_pf, col_dc = st.columns(2)
        with col_pf:
            st.markdown("**Prefill Pool** (role: `prefill`)")
            for p in prefill_pods:
                st.markdown(
                    f"- **{p.name}** ({p.ip}) — "
                    f"running={p.running_requests}, queue={p.queue_depth}, "
                    f"kv={p.kv_cache_pct:.0%}"
                )
        with col_dc:
            st.markdown("**Decode Pool** (role: `decode`)")
            for p in decode_pods:
                st.markdown(
                    f"- **{p.name}** ({p.ip}) — "
                    f"running={p.running_requests}, queue={p.queue_depth}, "
                    f"kv={p.kv_cache_pct:.0%}, prefix_hit={p.prefix_hit_ratio:.0%}"
                )

        st.markdown("---")

        # ── PD Decider Calculator ────────────────────────────────────────
        st.markdown("#### PD Decider — Should This Request Disaggregate?")
        st.caption(
            "The `prefix-based-pd-decider` checks how many tokens are NOT cached "
            "on the selected decode pod. If the uncached suffix exceeds the threshold, "
            "the request is disaggregated to a separate prefill pod."
        )

        calc_cols = st.columns([1, 1, 1])
        with calc_cols[0]:
            input_tokens = st.number_input("Prompt length (tokens)", 16, 32768, 2048,
                                           key="pd_input_tok")
        with calc_cols[1]:
            match_blocks = st.number_input("Cached prefix blocks on decode pod",
                                           0, 2048, 100, key="pd_match_blk")
        with calc_cols[2]:
            non_cached_threshold = st.number_input("nonCachedTokens threshold",
                                                   0, 4096, 16, key="pd_threshold",
                                                   help="0 = disable disaggregation")

        result = pd_decider(input_tokens, match_blocks, block_size, non_cached_threshold)

        # Visual math
        st.markdown(
            f"**Math:** `nonCachedTokens = {result['input_tokens']} - "
            f"({match_blocks} blocks x {block_size} tokens/block) = "
            f"{result['input_tokens']} - {result['cached_tokens']} = "
            f"**{result['non_cached_tokens']}**`"
        )

        if result["decision"] == "DISAGGREGATE":
            st.error(
                f"**{result['decision']}** — {result['reason']}\n\n"
                f"Request will be sent to a prefill pod first, then KV transferred "
                f"via NIXL to the decode pod."
            )
        else:
            st.success(
                f"**{result['decision']}** — {result['reason']}\n\n"
                f"The decode pod can handle this request directly — the uncached "
                f"suffix is short enough to compute locally."
            )

        st.markdown("---")

        # ── Request Lifecycle ────────────────────────────────────────────
        st.markdown("#### Request Lifecycle — Step by Step")

        is_disagg = result["decision"] == "DISAGGREGATE"

        steps = [
            ("1. Request arrives", "Client sends POST /v1/chat/completions", "gateway"),
            ("2. EPP: Decode profile", "decode-filter keeps only decode pods → scorers → "
             f"max-score-picker selects **{decode_pods[0].name}**", "epp"),
            ("3. PD Decider check", f"{result['reason']}", "epp"),
        ]

        if is_disagg:
            steps.extend([
                ("4. EPP: Prefill profile", "prefill-filter keeps only prefill pods → scorers → "
                 f"max-score-picker selects **{prefill_pods[0].name}**", "epp"),
                ("5. NIXL: Prefill request", f"Decode sidecar sends request to "
                 f"{prefill_pods[0].name} (max_tokens=1, stream=false)", "nixl"),
                ("6. Prefill computes KV", f"{prefill_pods[0].name} processes "
                 f"{result['non_cached_tokens']} uncached tokens, returns "
                 f"kv_transfer_params (engine_id, block_ids, host:port)", "prefill"),
                ("7. NIXL: KV transfer", f"{decode_pods[0].name}'s vLLM fetches KV blocks "
                 f"from {prefill_pods[0].name} via NIXL (port 5600, UCX transport)", "nixl"),
                ("8. Decode generates tokens", f"{decode_pods[0].name} streams tokens "
                 f"back to client", "decode"),
            ])
        else:
            steps.extend([
                ("4. Decode handles all", f"{decode_pods[0].name} computes prefill + "
                 f"decode locally (no NIXL needed)", "decode"),
                ("5. Decode generates tokens", f"{decode_pods[0].name} streams tokens "
                 f"back to client", "decode"),
            ])

        step_colors = {
            "gateway": "#1a3a5c", "epp": "#1a3a2a",
            "nixl": "#5c1a3a", "prefill": "#3a1a5c", "decode": "#1a5c3a",
        }

        for step_title, step_desc, step_type in steps:
            color = step_colors.get(step_type, "#333")
            st.markdown(
                f"<div style='background:{color}; padding:10px 15px; "
                f"border-radius:6px; margin-bottom:6px'>"
                f"<b>{step_title}</b><br>"
                f"<span style='color:#ccc'>{step_desc}</span></div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # ── NIXL Transfer Details ────────────────────────────────────────
        with st.expander("NIXL KV Transfer — Protocol Details", expanded=False):
            st.markdown("""
**NIXL (NVIDIA Inter-node eXchange Library)** transfers KV-cache tensors between pods:

| Field | Value |
|---|---|
| **Port** | 5600 (VLLM_NIXL_SIDE_CHANNEL_PORT) |
| **Transport** | UCX: tcp, sm (shared memory), cuda_copy, cuda_ipc |
| **KV Connector** | NixlConnector |
| **KV Role** | kv_both (can send and receive) |

**Prefill request modifications:**
- `stream: false` (no streaming during prefill)
- `max_tokens: 1` (force single token output)
- `kv_transfer_params.do_remote_decode: true`

**Prefill response contains:**
- `remote_engine_id` — vLLM engine ID on prefill pod
- `remote_block_ids` — allocated KV cache block IDs
- `remote_host` — prefill pod IP
- `remote_port` — NIXL port (5600)

The decode pod's vLLM uses these params to fetch KV blocks via RDMA/TCP.
            """)

        # ── Config YAML ──────────────────────────────────────────────────
        st.markdown("#### Generated EndpointPickerConfig")

        with st.expander("Prefill/Decode profile weights"):
            pw_cols = st.columns(2)
            with pw_cols[0]:
                st.markdown("**Prefill profile weights:**")
                pf_prefix_w = st.slider("prefix-cache-scorer (prefill)", 0, 5, 2, key="pd_pfw_p")
                pf_queue_w = st.slider("queue-scorer (prefill)", 0, 5, 1, key="pd_pfw_q")
            with pw_cols[1]:
                st.markdown("**Decode profile weights:**")
                dc_prefix_w = st.slider("prefix-cache-scorer (decode)", 0, 5, 2, key="pd_dcw_p")
                dc_queue_w = st.slider("queue-scorer (decode)", 0, 5, 1, key="pd_dcw_q")

        pd_yaml = generate_pd_yaml(
            prefill_replicas, decode_replicas, non_cached_threshold,
            {"prefix": pf_prefix_w, "queue": pf_queue_w},
            {"prefix": dc_prefix_w, "queue": dc_queue_w},
            model_name,
        )
        st.code(pd_yaml, language="yaml")

    # ══════════════════════════════════════════════════════════════════════
    # Tab 2: Precise Prefix Cache
    # ══════════════════════════════════════════════════════════════════════
    with tab_cache:
        st.subheader("Precise Prefix Cache Scoring")
        st.markdown("""
The `precise-prefix-cache-scorer` maintains a **real-time KV-block index** by
subscribing to ZMQ events from each vLLM pod. When a request arrives, the scorer
tokenizes the prompt into blocks, computes block hashes (FNV-64a with chaining),
and looks up which pods hold matching blocks. The pod with the **longest consecutive
prefix match** scores highest.

This is more accurate than the regular `prefix-cache-scorer` which only reads
pre-computed match ratios from vLLM's `/metrics` endpoint.
        """)

        st.markdown("---")

        # ── Setup ────────────────────────────────────────────────────────
        num_pods = st.slider("Number of vLLM pods", 2, 6, 3, key="cache_pods")
        cache_pods = [
            PodInfo(f"vllm-pod-{i}", "decode", f"10.11.{i}.10")
            for i in range(num_pods)
        ]

        # ── Simulate existing cached blocks ──────────────────────────────
        st.markdown("#### Step 1: Existing KV-Cache State")
        st.caption(
            "Simulate vLLM pods that have already cached KV blocks from previous "
            "requests. Each pod publishes `BlockStoredEvent` via ZMQ when blocks "
            "are computed."
        )

        # Generate a shared system prompt
        if "base_tokens" not in st.session_state:
            st.session_state["base_tokens"] = generate_prompt_tokens(512)
        base_tokens = st.session_state["base_tokens"]
        all_base_hashes = compute_block_hashes(base_tokens, block_size, hash_seed)

        # Each pod caches a different portion
        events: list[KVEvent] = []
        now = time.time()
        pod_cache_info = []
        for i, pod in enumerate(cache_pods):
            cached_count = max(0, len(all_base_hashes) - i * 4)
            cached_hashes = all_base_hashes[:cached_count]
            if cached_hashes:
                events.append(KVEvent(
                    event_type="BlockStored", pod_name=pod.name, pod_ip=pod.ip,
                    block_hashes=cached_hashes, device_tier="gpu",
                    topic=f"kv@{pod.ip}@{model_name}",
                    timestamp=now - 10 + i,
                ))
            pod_cache_info.append({
                "Pod": pod.name,
                "IP": pod.ip,
                "Cached Blocks": cached_count,
                "Total Available": len(all_base_hashes),
                "Coverage": f"{cached_count}/{len(all_base_hashes)} "
                            f"({cached_count/len(all_base_hashes)*100:.0f}%)"
                            if all_base_hashes else "0",
            })

        st.dataframe(pd.DataFrame(pod_cache_info), use_container_width=True, hide_index=True)

        # ── ZMQ Event Log ────────────────────────────────────────────────
        st.markdown("#### Step 2: ZMQ Event Stream")
        st.caption(
            "Each event represents a `BlockStoredEvent` published by a vLLM pod "
            "over ZMQ (tcp://*:5557). The EPP's indexer subscribes and updates "
            "its in-memory index."
        )

        event_rows = []
        for ev in events:
            event_rows.append({
                "Time": f"T-{now - ev.timestamp:.0f}s",
                "Event": ev.event_type,
                "Pod": ev.pod_name,
                "Topic": ev.topic,
                "Blocks": len(ev.block_hashes),
                "Device": ev.device_tier,
                "Hashes (first 3)": ", ".join(ev.block_hashes[:3]) + (
                    "..." if len(ev.block_hashes) > 3 else ""),
            })
        st.dataframe(pd.DataFrame(event_rows), use_container_width=True, hide_index=True)

        # ── Build index ──────────────────────────────────────────────────
        index = build_index(events)

        st.markdown("#### Step 3: KV-Block Index State")
        st.caption(
            "The in-memory index maps block hashes to pods. Format: "
            "`hash → [(pod, device_tier)]`. Only first 10 blocks shown."
        )

        index_rows = []
        for bh in list(index.keys())[:10]:
            entries = index[bh]
            pods_str = ", ".join(
                f"{e['pod']} ({e['device']})" for e in entries
            )
            index_rows.append({
                "Block Hash": bh,
                "Pods Holding Block": pods_str,
                "Replicas": len(entries),
            })
        if index_rows:
            st.dataframe(pd.DataFrame(index_rows), use_container_width=True, hide_index=True)

        st.markdown("---")

        # ── Incoming request scoring ─────────────────────────────────────
        st.markdown("#### Step 4: Score an Incoming Request")

        shared_pct = st.slider(
            "Prompt prefix overlap with cached system prompt (%)",
            0, 100, 75, key="cache_shared_pct",
            help="How much of the new request's prompt shares the same "
                 "prefix as previously cached requests.",
        )
        prompt_length = st.number_input(
            "Prompt length (tokens)", 32, 8192, 512, key="cache_prompt_len",
        )

        shared_len = int(len(base_tokens) * shared_pct / 100)
        new_tokens = generate_prompt_tokens(prompt_length, shared_len, base_tokens)
        new_hashes = compute_block_hashes(new_tokens, block_size, hash_seed)

        st.caption(
            f"Prompt chunked into **{len(new_hashes)} blocks** of {block_size} tokens. "
            f"First {shared_len} tokens share the cached system prompt prefix."
        )

        # ── Block hash chaining visualization ────────────────────────────
        st.markdown("##### Block Hash Chaining (FNV-64a)")
        st.caption(
            "Each block's hash = hash(parent_hash, tokens). This creates a chain — "
            "if block N differs, all subsequent hashes change too. "
            "This is why prefix matching works: shared prefixes produce identical chains."
        )

        chain_rows = []
        for i, bh in enumerate(new_hashes[:8]):
            in_index = bh in index
            pods_with_block = [e["pod"] for e in index.get(bh, [])]
            chain_rows.append({
                "Block #": i,
                "Hash": bh,
                "In Index?": "Yes" if in_index else "No",
                "Pods": ", ".join(pods_with_block) if pods_with_block else "—",
                "Status": "MATCH" if in_index else "MISS (chain breaks here)",
            })
            if not in_index:
                if i + 1 < len(new_hashes):
                    chain_rows.append({
                        "Block #": f"{i+1}+",
                        "Hash": "...",
                        "In Index?": "—",
                        "Pods": "—",
                        "Status": "Remaining blocks not checked (prefix broken)",
                    })
                break

        chain_df = pd.DataFrame(chain_rows)

        def _color_chain(val: str) -> str:
            if val == "MATCH":
                return "background-color: #1a472a; color: #4ade80"
            if "MISS" in str(val) or "not checked" in str(val):
                return "background-color: #4a1a1a; color: #f87171"
            return ""

        st.dataframe(
            chain_df.style.map(_color_chain, subset=["Status"]),
            use_container_width=True, hide_index=True,
        )

        # ── Scoring results ──────────────────────────────────────────────
        st.markdown("##### LongestPrefixScorer Results")
        st.caption(
            "Device weights: GPU=1.0, CPU=0.8. Score = sum of weights for "
            "consecutive matching blocks, normalized to [0, 1]."
        )

        pod_names = [p.name for p in cache_pods]
        scores = score_prefix_match(new_hashes, index, pod_names)

        score_rows = []
        best_pod = ""
        best_score = -1.0
        for name, s in scores.items():
            if s["normalized"] > best_score:
                best_score = s["normalized"]
                best_pod = name
            score_rows.append({
                "Pod": name,
                "Consecutive Matches": s["match_length"],
                "Total Blocks": s["total_blocks"],
                "Raw Score": round(s["raw_score"], 3),
                "Normalized (0-1)": round(s["normalized"], 3),
            })

        st.dataframe(pd.DataFrame(score_rows), use_container_width=True, hide_index=True)

        if best_score > 0:
            st.success(
                f"**Winner: {best_pod}** (normalized={best_score:.3f}) — "
                f"{scores[best_pod]['match_length']} consecutive blocks matched"
            )
        else:
            st.warning("No cache hits — all pods score equally (cold request)")

        st.markdown("---")

        # ── Speculative Indexing ─────────────────────────────────────────
        st.markdown("#### Speculative Indexing")
        spec_enabled = st.toggle("Enable speculative indexing", value=True,
                                 key="spec_toggle")
        spec_ttl = st.slider("Speculative TTL (seconds)", 1, 10, 2,
                             key="spec_ttl") if spec_enabled else 2

        st.markdown(
            "##### The Blind Spot Problem\n\n"
            "After the EPP routes a request to a pod, there's a **delay** before "
            "the pod actually computes the KV blocks and publishes a ZMQ event. "
            "During this window, the index is stale — the next request might be "
            "routed to a different pod, missing the cache locality."
        )

        timeline_fig = go.Figure()
        # Routing decision
        timeline_fig.add_trace(go.Scatter(
            x=[0, 0], y=[0, 1], mode="lines+markers+text",
            name="Routing Decision",
            text=["", "EPP routes to pod-0"],
            textposition="top right",
            line=dict(color="#4ade80", width=3),
            marker=dict(size=12),
        ))

        if spec_enabled:
            # Speculative entry
            timeline_fig.add_trace(go.Scatter(
                x=[0.1, 0.1], y=[0, 0.8], mode="lines+markers+text",
                name="Speculative Add",
                text=["", f"Index updated (speculative, TTL={spec_ttl}s)"],
                textposition="top right",
                line=dict(color="#fbbf24", width=2, dash="dash"),
                marker=dict(size=10),
            ))
            # TTL expiry
            timeline_fig.add_trace(go.Scatter(
                x=[spec_ttl, spec_ttl], y=[0, 0.6], mode="lines+markers+text",
                name="TTL Expiry",
                text=["", "Speculative entry evicted"],
                textposition="top right",
                line=dict(color="#f87171", width=2, dash="dot"),
                marker=dict(size=10),
            ))

        # Actual KV event
        timeline_fig.add_trace(go.Scatter(
            x=[1.5, 1.5], y=[0, 0.9], mode="lines+markers+text",
            name="Actual KV Event",
            text=["", "ZMQ BlockStoredEvent arrives"],
            textposition="top right",
            line=dict(color="#60a5fa", width=3),
            marker=dict(size=12),
        ))

        # Blind spot
        if not spec_enabled:
            timeline_fig.add_shape(
                type="rect", x0=0, x1=1.5, y0=-0.1, y1=0.1,
                fillcolor="rgba(248,113,113,0.3)", line_width=0,
            )
            timeline_fig.add_annotation(
                x=0.75, y=-0.05, text="BLIND SPOT — index stale",
                showarrow=False, font=dict(color="#f87171", size=12),
            )

        timeline_fig.update_layout(
            xaxis_title="Time (seconds)",
            yaxis=dict(visible=False),
            height=300,
            margin=dict(l=40, r=40, t=20, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=-0.3),
        )
        st.plotly_chart(timeline_fig, use_container_width=True)

        if spec_enabled:
            st.info(
                f"With speculation ON, the index is updated **immediately** after routing. "
                f"The speculative entry has a {spec_ttl}s TTL — if the actual ZMQ event "
                f"arrives before expiry, it confirms the entry. If not, it's auto-evicted."
            )
        else:
            st.warning(
                "With speculation OFF, the index is stale for ~1-2 seconds after routing. "
                "The next request in this window might miss the cache and go to a different pod."
            )

        st.markdown("---")

        # ── Regular vs Precise comparison ────────────────────────────────
        st.markdown("#### Regular vs Precise — When Does It Matter?")
        comparison_df = pd.DataFrame([
            {"Aspect": "Data Source", "prefix-cache-scorer": "vLLM /metrics endpoint",
             "precise-prefix-cache-scorer": "ZMQ events + KV-block indexer"},
            {"Aspect": "Accuracy", "prefix-cache-scorer": "Estimated (block count ratio)",
             "precise-prefix-cache-scorer": "Exact (per-block hash matching)"},
            {"Aspect": "Latency Awareness", "prefix-cache-scorer": "No (stale /metrics scrape)",
             "precise-prefix-cache-scorer": "Yes (real-time ZMQ + speculative indexing)"},
            {"Aspect": "Requires Tokenizer Sidecar", "prefix-cache-scorer": "No",
             "precise-prefix-cache-scorer": "Yes"},
            {"Aspect": "Requires ZMQ Port 5557", "prefix-cache-scorer": "No",
             "precise-prefix-cache-scorer": "Yes"},
            {"Aspect": "Support Status", "prefix-cache-scorer": "GA (supported)",
             "precise-prefix-cache-scorer": "Tech Preview"},
            {"Aspect": "Best For", "prefix-cache-scorer": "Most workloads, single-model",
             "precise-prefix-cache-scorer": "High-scale RAG with many pods + shared prefixes"},
            {"Aspect": "Code Complexity", "prefix-cache-scorer": "~120 lines",
             "precise-prefix-cache-scorer": "~830 lines + kv-cache library"},
        ])
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    # ══════════════════════════════════════════════════════════════════════
    # Tab 3: MoE (Mixture of Experts)
    # ══════════════════════════════════════════════════════════════════════
    with tab_moe:
        st.subheader("Mixture of Experts (MoE) Deployment")
        st.markdown("""
MoE models (like DeepSeek-R1) use **expert parallelism** to distribute different
expert sub-networks across GPUs. Combined with **data parallelism**, this creates
a multi-pod topology where GPUs communicate via **RoCE/RDMA** for the all-to-all
expert routing operation.
        """)

        st.markdown("---")

        # ── Parallelism Config ───────────────────────────────────────────
        st.markdown("#### Parallelism Configuration")

        par_cols = st.columns(4)
        with par_cols[0]:
            data_par = st.number_input("data (global ranks)", 1, 128, 32, key="moe_dp")
        with par_cols[1]:
            data_local = st.number_input("dataLocal (per pod)", 1, 16, 8, key="moe_dl")
        with par_cols[2]:
            tensor_par = st.number_input("tensor", 1, 8, 1, key="moe_tp")
        with par_cols[3]:
            expert_par = st.toggle("expert parallelism", value=True, key="moe_ep")

        gpus_per_pod = st.selectbox("GPUs per pod", [1, 2, 4, 8], index=3, key="moe_gpus")

        topo = compute_moe_topology(data_par, data_local, tensor_par, expert_par, gpus_per_pod)

        # ── Topology Summary ─────────────────────────────────────────────
        m_cols = st.columns(4)
        m_cols[0].metric("Total Pods", topo["num_pods"])
        m_cols[1].metric("Total GPUs", topo["total_gpus"])
        m_cols[2].metric("Total Ranks", topo["total_ranks"])
        m_cols[3].metric("Expert Parallel", "Enabled" if expert_par else "Disabled")

        # ── GPU Topology Diagram ─────────────────────────────────────────
        st.markdown("#### GPU Topology — Rank Assignment")
        st.caption(
            f"Each pod runs {data_local} ranks on {gpus_per_pod} GPUs. "
            f"Rank 0 is the head node. Workers are headless."
        )

        topo_fig = go.Figure()
        pod_width = 1.5
        gpu_size = 0.15
        spacing = 2.0

        for pod_idx, pod in enumerate(topo["pods"]):
            x_center = pod_idx * spacing
            # Pod box
            topo_fig.add_shape(
                type="rect",
                x0=x_center - pod_width / 2, x1=x_center + pod_width / 2,
                y0=0, y1=1.2,
                fillcolor="rgba(100,100,100,0.2)",
                line=dict(color="#888", width=2 if pod["is_head"] else 1),
            )
            # Pod label
            role_label = "HEAD (rank 0)" if pod["is_head"] else "WORKER"
            topo_fig.add_annotation(
                x=x_center, y=1.3,
                text=f"<b>{pod['name']}</b><br>{role_label}",
                showarrow=False, font=dict(size=11),
            )

            # GPUs inside pod
            gpus_in_pod = min(gpus_per_pod, len(pod["ranks"]))
            for g in range(gpus_in_pod):
                gx = x_center - pod_width / 2 + 0.2 + g * (pod_width - 0.4) / max(gpus_in_pod - 1, 1)
                rank_num = pod["ranks"][g] if g < len(pod["ranks"]) else "?"
                topo_fig.add_trace(go.Scatter(
                    x=[gx], y=[0.6],
                    mode="markers+text",
                    marker=dict(size=30, color="#22c55e" if pod["is_head"] and g == 0 else "#3b82f6",
                                symbol="square"),
                    text=[f"R{rank_num}"],
                    textposition="middle center",
                    textfont=dict(size=9, color="white"),
                    showlegend=False,
                    hovertext=f"GPU {g}, Rank {rank_num}, {pod['name']}",
                ))

        # RoCE connections between pods
        for i in range(len(topo["pods"]) - 1):
            x1 = i * spacing + pod_width / 2
            x2 = (i + 1) * spacing - pod_width / 2
            topo_fig.add_annotation(
                x=(x1 + x2) / 2, y=0.2,
                text="RoCE/RDMA",
                showarrow=False,
                font=dict(size=9, color="#f59e0b"),
            )
            topo_fig.add_shape(
                type="line", x0=x1, x1=x2, y0=0.3, y1=0.3,
                line=dict(color="#f59e0b", width=2, dash="dash"),
            )

        topo_fig.update_layout(
            xaxis=dict(visible=False, range=[-1, len(topo["pods"]) * spacing]),
            yaxis=dict(visible=False, range=[-0.2, 1.6]),
            height=250,
            margin=dict(l=20, r=20, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(topo_fig, use_container_width=True)

        st.markdown("---")

        # ── Communication Patterns ───────────────────────────────────────
        st.markdown("#### Communication Patterns")

        comm_df = pd.DataFrame([
            {"Scope": "Intra-pod (GPU↔GPU)", "Transport": "NVLink / PCIe + Shared Memory",
             "Protocol": "NCCL", "Latency": "~1-5μs",
             "Used For": "Tensor parallel sharding, expert routing within node"},
            {"Scope": "Inter-pod (Pod↔Pod)", "Transport": "RoCE v2 / InfiniBand RDMA",
             "Protocol": "NCCL over RDMA", "Latency": "~5-20μs",
             "Used For": "All-to-all expert routing, data-parallel gradient sync"},
        ])
        st.dataframe(comm_df, use_container_width=True, hide_index=True)

        with st.expander("Environment Variables Reference"):
            env_df = pd.DataFrame([
                {"Variable": "NCCL_IB_GID_INDEX", "Value": "3",
                 "Purpose": "GID index for RoCE v2 addressing"},
                {"Variable": "NCCL_SOCKET_IFNAME", "Value": "net1",
                 "Purpose": "Network interface for NCCL (high-speed)"},
                {"Variable": "NCCL_IB_TIMEOUT", "Value": "100",
                 "Purpose": "InfiniBand timeout in ms"},
                {"Variable": "NVSHMEM_REMOTE_TRANSPORT", "Value": "ibgda",
                 "Purpose": "GPU Direct Async RDMA transport"},
                {"Variable": "NVSHMEM_USE_IBGDA", "Value": "1",
                 "Purpose": "Enable IB GatherDirect Async"},
                {"Variable": "UCX_TLS", "Value": "rc,sm,self,cuda_copy,cuda_ipc",
                 "Purpose": "UCX transport layers"},
                {"Variable": "NVIDIA_GDRCOPY", "Value": "enabled",
                 "Purpose": "GPU Direct RDMA copy"},
            ])
            st.dataframe(env_df, use_container_width=True, hide_index=True)

        st.markdown("---")

        # ── Resource Calculator ──────────────────────────────────────────
        st.markdown("#### Resource Calculator")

        res_cols = st.columns(2)
        with res_cols[0]:
            gpu_mem = st.selectbox("GPU Memory (GB)", [40, 80, 96], index=1, key="moe_gmem")
            cpu_per = st.number_input("CPU cores per pod", 32, 256, 128, key="moe_cpu")
            mem_per = st.number_input("Memory per pod (GB)", 128, 1024, 512, key="moe_mem")

        resources = compute_moe_resources(
            topo["num_pods"], gpus_per_pod, gpu_mem, cpu_per, mem_per,
        )

        with res_cols[1]:
            st.metric("Total GPUs", resources["total_gpus"])
            st.metric("Total GPU Memory", f"{resources['total_gpu_memory_tb']} TB")
            st.metric("Total CPU Cores", resources["total_cpu_cores"])
            st.metric("Total System Memory", f"{resources['total_memory_tb']} TB")
            st.metric("RDMA Devices", resources["rdma_devices"])

        st.markdown("---")

        # ── Security Capabilities ────────────────────────────────────────
        st.markdown("#### Required Security Capabilities")
        st.caption("These capabilities are needed in the pod securityContext for RDMA:")

        cap_df = pd.DataFrame([
            {"Capability": "IPC_LOCK", "Why": "Lock memory pages for RDMA DMA buffers"},
            {"Capability": "SYS_RAWIO", "Why": "Raw I/O for GPU device access"},
            {"Capability": "NET_RAW", "Why": "Raw network sockets for NCCL communication"},
        ])
        st.dataframe(cap_df, use_container_width=True, hide_index=True)

        st.markdown("---")

        # ── Generated YAML ───────────────────────────────────────────────
        st.markdown("#### Generated LLMInferenceService")
        moe_yaml = generate_moe_yaml(
            data_par, data_local, tensor_par, expert_par, gpus_per_pod, model_name,
        )
        st.code(moe_yaml, language="yaml")

    # ── Footer ───────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:#666; font-size:0.8em; padding:1em 0'>"
        "<b>llm-d Architecture Simulator</b> &nbsp;|&nbsp; "
        "Source: <a href='https://github.com/aneeshkp/llm-d-architecture-simulator' "
        "style='color:#888'>aneeshkp/llm-d-architecture-simulator</a> &nbsp;|&nbsp; "
        "Architecture from <a href='https://github.com/llm-d' style='color:#888'>llm-d</a>"
        " and <a href='https://github.com/kubernetes-sigs/gateway-api-inference-extension' "
        "style='color:#888'>Gateway API Inference Extension</a>"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
