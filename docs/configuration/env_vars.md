# Environment Variables

vLLM uses the following environment variables to configure the system:

!!! warning
    Please note that `VLLM_PORT` and `VLLM_HOST_IP` set the port and ip for vLLM's **internal usage**. It is not the port and ip for the API server. If you use `--host $VLLM_HOST_IP` and `--port $VLLM_PORT` to start the API server, it will not work.

    Most vLLM-specific environment variables are prefixed with `VLLM_` (a handful of standard names — for example `CUDA_VISIBLE_DEVICES`, `MAX_JOBS`, `S3_ACCESS_KEY_ID`/`S3_SECRET_ACCESS_KEY`/`S3_ENDPOINT_URL`, `DO_NOT_TRACK`, `NO_COLOR` — are also read directly when set). **Special care should be taken for Kubernetes users**: please do not name the service as `vllm`, otherwise environment variables set by Kubernetes might conflict with vLLM's environment variables, because [Kubernetes sets environment variables for each service with the capitalized service name as the prefix](https://kubernetes.io/docs/concepts/services-networking/service/#environment-variables).

```python
--8<-- "vllm/envs.py:env-vars-definition"
```

`VLLM_TK300_D32_SERIALIZE_STEPS=1` is a diagnostic for the V2 model runner
with the DeepEP v2 PCIe adapter, for DP32 or a single-host DP16 PD consumer.
It synchronizes the main CUDA stream
before the next batch's DP rendezvous, including dummy batches, to test overlap
between DSpark proposals and the next step. Profiling and active CUDA graph
capture skip this synchronization. The default is `0`. This removes
inter-step CPU/GPU overlap and requires a measured latency and stability
comparison before adoption.

`VLLM_TK300_D32_FENCE_OUTPUT_STEP=1` keeps V2 PD consumer results behind a
CUDA event recorded after DSpark, postprocessing, KV finalization and the
post-step EPLB writes on the compute stream. This
prevents scheduler retirement from making request pages reusable while the
step still touches them. It applies to DP32 and single-host DP16 consumers
with the DeepEP v2 PCIe adapter;
the default is `0`. Async output copies can still overlap the proposal. Measure
request latency and repeated stability before adopting this candidate.

The optional startup setting `VLLM_OBS_LEVEL` accepts `off`, `l0_edge`,
`l1_step`, `l2_stage`, and `l3_canary`. The engine preserves its legacy
metrics policy when this setting is unset. At `off` and `l0_edge`, CPU KV
offloads use an untimed completion fence and publish transferred bytes without
transfer-size histograms. Startup calibration for adaptive speculative
verification is independent of serving observability.
