# Deploy TK300 Prefill and the router on VKE

This example targets Volcengine Kubernetes Engine (VKE) with VPC-CNI and the shared-host RDMA device plugin. It uses a single 8-GPU producer Pod. Deploy the [FP4 Decode pair from PR #198](https://github.com/bytedance-iaas/vllm/pull/198) first, in the same namespace. Use that branch's `tools/tk300_decode/deploy` for both Decode nodes. The older `decode-head` and `decode-worker` commands in this checkout start a different TP1/DP32 configuration.

## Traffic and launch parameters

| Component | Placement and endpoints | Settings |
| --- | --- | --- |
| Router | CPU container in the Prefill Pod, private Service `tk300-router:30020` | One process, 7,200 s upstream timeout, `n=1` |
| Prefill | `127.0.0.1:31021` inside the Pod | TP1, DP8, eager execution, two API processes, 128 sequences, 4,096 batched tokens per rank, GPU utilization 0.88 |
| Mooncake | Producer Pod IPv4 on port 31298, DP RPC on 35261 | RDMA, `kv_producer`, 128-token blocks, `fp8_ds_mla` |
| Decode | `http://tk300-decode:31000` | Remote TP4/DP8 head, 32 ingress slots |

The two containers run `python -B /opt/tk300-launch/launch.py ROLE --vke --config /opt/tk300-launch/config.json`, with `ROLE` set to `prefill` or `router`. The launcher enables DeepGEMM, DeepEP v2 PCIe and a local MXFP4 indexer. Prefill exports FP8 pages. The producer keeps its DSpark configuration with five draft tokens and submits one output token per Prefill request. The consumer independently uses four proposals with adaptive verification. Keep the same checkpoint, model alias, tokenizer, context limit and KV format on both releases.

The router uses the Pod IP for Mooncake bootstrap and a Service name for the Decode HTTP API. The router fields `X-Decode-DP-Rank` and `decode_ranks` describe ingress slots. The FP4 consumer maps slots to eight DP groups and may choose a less busy group.

## Prepare the image and nodes

- Install this branch and the native libraries from the [runtime build instructions](../README.md#prepare-the-runtimes) in a private image. Put Python 3.12, `numactl` and `nvidia-smi` on the container path. Install the patched FlashInfer package and headers, Mooncake, FastAPI, HTTPX and Uvicorn. Check that the DeepEP LSA extension, `gather5120.so` and all compiled kernels are in `prefill_lib_dir`. Provide writable executable temporary storage for JIT builds.
- Use a dedicated SM120 node with eight allocated GPUs, CPU and memory on the selected NUMA node, working GPU peer access and NVIDIA peer memory. Check device order with `nvidia-smi topo -m` in the allocation. The example assumes container indices 0–7, NUMA node 1 and `mlx5_5` through `mlx5_8`. Change these together. A NUMA bind cannot move GPUs between sockets.
- Check [VKE GPU scheduling](https://docs.volcengine.com/docs/vke/nvidia-gpu-scheduling?lang=en) and [VKE RDMA configuration](https://docs.volcengine.com/docs/vke/using-rdma-resources-in-vke-clusters?lang=en). The Pod requests `nvidia.com/gpu: 8` and `vke.volcengine.com/rdma-host: 1` with one RDMA network attachment. The example assumes bare metal and `vke.node.rdma.mode=shared-host`. Other RDMA modes need matching resources and annotations. Check cluster policy for `IPC_LOCK`, `SYS_NICE` and NUMA system calls.
- Supply an existing multi-node PVC named `tk300-models` with the checkpoint at `DeepSeek-V4.1-Flash-1017` under the volume root. Both engines mount it read-only at `/models`. Plan for CPU offload and the 256 GiB memory-backed `/dev/shm`. CPU and memory requests are examples. Account for tmpfs usage in the container memory budget.
- Use a private namespace and limit access to trusted peers. The router is unauthenticated and binds all Pod interfaces. Restrict clients to the router via an authenticated gateway and cluster network controls. Allow DNS and bidirectional transport between the engine Pods, including dynamic worker ports. Keep bootstrap, DP and worker endpoints private.

## Render a private copy

Run from the Prefill checkout root. Use a current kubectl with Kustomize support. The working copy contains all Kustomize inputs. Keep secrets in the cluster's image pull and storage configuration. Treat permission to edit the generated ConfigMap as permission to change executable code.

```bash
set -eu
umask 077
NS=tk300
PY="$PWD/.venv/bin/python"
P_DIR=$(mktemp -d)
cp -R tools/tk300_prefill/deploy/. "$P_DIR/"
kubectl get nodes -L tk300-role,vke.node.rdma.mode
kubectl -n "$NS" get pvc tk300-models
kubectl -n "$NS" get service tk300-decode
```

Edit the image in `$P_DIR/kustomization.yaml`. Replace the invalid sample registry and tag with the tested Prefill image, preferably pinned by digest. Adapt the `tk300-role: prefill` selector, tolerations, image pull credentials, PVC and resource requests in `$P_DIR/vke/prefill.yaml`. Edit [the VKE configuration](config.example.json) in `$P_DIR/vke/`. Keep the matching ports in the manifest, probes and JSON together.

Preview both commands with an example IP. Kubernetes injects the real `status.podIP` into both containers at startup. The generated ConfigMap supplies the same launcher, router and JSON used for the preview.

```bash
for role in prefill router
do
  POD_IP=192.0.2.10 "$PY" "$P_DIR/launch.py" "$role" --vke \
    --config "$P_DIR/vke/config.example.json" --dry-run
done
kubectl kustomize "$P_DIR" > "$P_DIR/prefill.yaml"
if grep -Eq 'registry[.]example[.]invalid|:replace-me' "$P_DIR/prefill.yaml"; then
  echo "Set the runtime image in kustomization.yaml before deploying." >&2
  exit 1
fi
kubectl -n "$NS" apply --dry-run=server --validate=strict -f "$P_DIR/prefill.yaml"
```

## Start and verify

Keep admissions closed during startup and warmup. The producer probe uses loopback. Router readiness requires both engine health checks and eight consistent Mooncake registrations from a single producer epoch.

```bash
kubectl -n "$NS" apply -f "$P_DIR/prefill.yaml"
kubectl -n "$NS" rollout status deployment/tk300-prefill --timeout=120m
kubectl -n "$NS" logs deployment/tk300-prefill -c prefill --tail=80
kubectl -n "$NS" logs deployment/tk300-prefill -c router --tail=40
kubectl -n "$NS" port-forward service/tk300-router 30020:30020
```

From a second terminal, check readiness, the model alias and an ordinary KV transfer. Use the configured model name if it differs from the example.

```bash
URL=http://127.0.0.1:30020
curl -fsS "$URL/health"
curl -fsS "$URL/runtime-info"
curl -fsS "$URL/v1/models"
curl -fsS -i "$URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash-1017","messages":[{"role":"user","content":"What is 2 + 2?"}],"max_tokens":64,"stream":false}'
```

Verify an HTTP 200 response, both rank headers and transfer completion in both engine logs. Repeat with streaming enabled. Inspect `/runtime-info` for eight producer IDs and a common epoch. Check output quality, errors and latency under representative traffic before opening admissions. Port forwarding is for diagnostics.

## Recover or roll back

To check GPU and NUMA placement, run `kubectl -n "$NS" exec deployment/tk300-prefill -c prefill -- nvidia-smi topo -m` and `kubectl -n "$NS" exec deployment/tk300-prefill -c prefill -- numactl --show`. Check the allocated HCAs under `/sys/class/infiniband`.

For a pending Pod, inspect `kubectl -n "$NS" describe pod -l app.kubernetes.io/name=tk300-prefill` for device, volume and scheduling errors. For HTTP 503, check both engine logs, the `tk300-decode` Service endpoints and the producer bootstrap registrations. Confirm that both Decode Pods can reach the new Pod IP after a producer restart.

Drain requests before replacing the producer. Reapply the saved, matching manifest and image using `kubectl -n "$NS" apply -f "$PREVIOUS_PREFILL_YAML"`. The Deployment uses `Recreate`. Keep the old ConfigMap until rollback is verified. Check the new producer epoch and repeat the KV transfer before resuming traffic.
