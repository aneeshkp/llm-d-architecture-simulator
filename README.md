# llm-d Architecture Simulator

Interactive Streamlit dashboard visualizing three advanced llm-d deployment patterns:

1. **Prefill/Decode Disaggregation** — Split inference across prefill and decode pod pools with NIXL KV-cache transfer
2. **Precise Prefix Cache** — Real-time KV-block indexing via ZMQ events with speculative indexing
3. **MoE (Mixture of Experts)** — Expert parallelism, GPU topology, and RoCE/RDMA networking

Built for platform engineers working with [llm-d](https://github.com/llm-d/llm-d), [Gateway API Inference Extension](https://github.com/kubernetes-sigs/gateway-api-inference-extension), and [KServe](https://github.com/kserve/kserve).

## Quick Start

```bash
# Run with uv (auto-installs dependencies)
uv run streamlit run app.py

# Or with pip
pip install streamlit plotly pandas pyyaml
streamlit run app.py
```

## What Each Tab Covers

### Prefill/Decode Disaggregation

- Pod topology: prefill and decode pools with editable metrics
- **PD Decider calculator**: input prompt length, cached blocks, threshold → see the disaggregation decision with full math
- Request lifecycle: step-by-step flow from request arrival through NIXL KV transfer to token streaming
- NIXL protocol details: ports, transports, kv_transfer_params fields
- Generated `EndpointPickerConfig` YAML with `disagg-profile-handler`

### Precise Prefix Cache

- KV-block index: see which blocks are cached on which pods
- Block hash chaining: FNV-64a hash computation with parent chaining visualization
- ZMQ event stream: simulated BlockStoredEvent/BlockRemovedEvent log
- LongestPrefixScorer: scoring with device weights (GPU=1.0, CPU=0.8)
- Speculative indexing: toggle on/off, see the blind spot problem and TTL timeline
- Regular vs Precise comparison table

### MoE (Mixture of Experts)

- Parallelism calculator: data, dataLocal, tensor, expert → pod count, rank assignment
- GPU topology diagram: pods with GPU rank visualization and RoCE connections
- Communication patterns: intra-pod (NVLink) vs inter-pod (RDMA)
- Environment variables reference: NCCL, NVSHMEM, UCX config
- Resource calculator: total GPUs, memory, CPU, RDMA devices
- Security capabilities: IPC_LOCK, SYS_RAWIO, NET_RAW
- Generated `LLMInferenceService` YAML

## Source References

- P/D disaggregation: `llm-d-router/pkg/sidecar/proxy/connector_nixlv2.go`, `llm-d-router/pkg/epp/framework/plugins/scheduling/profilehandler/disagg/`
- Precise prefix cache: `llm-d-router/pkg/epp/framework/plugins/scheduling/scorer/preciseprefixcache/`, `llm-d-kv-cache/pkg/kvcache/kvblock/`
- MoE topology: `llm-d-conformance-manifests/moe.yaml`, `kserve/pkg/apis/serving/v1alpha1/llm_inference_service_types.go`

## Related

- [EPP Simulator](https://github.com/aneeshkp/epp-simulator) — Interactive EPP scoring and flow control dashboard
