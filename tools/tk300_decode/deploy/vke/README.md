# Deploy TK300 FP4 Decode on VKE

Use this example on Volcengine Kubernetes Engine (VKE) with VPC-CNI and the shared-host RDMA device plugin. It starts one Decode engine across two 16-GPU nodes. Deploy the [DP8 Prefill producer and router from PR #195](https://github.com/bytedance-iaas/vllm/pull/195) in the same namespace after both Decode Pods are ready. Use the VKE instructions in that branch's `tools/tk300_prefill/deploy` directory.

## Process layout and launch parameters

| Component | Endpoint | Role |
| --- | --- | --- |
| `tk300-decode-0` | Pod IPv4, HTTP 31000 | DP ranks 0–3, one API process |
| `tk300-decode-1` | Pod IPv4, headless | DP ranks 4–7, `--data-parallel-start-rank 4` |
| `tk300-decode-peers` | Headless Service, DP RPC 31100 | Publishes Pod addresses before readiness |
| `tk300-decode` | Private ClusterIP, HTTP 31000 | Selects only the ready head for the Prefill router |

Each Pod runs `python -B /opt/tk300-launch/launch.py vke --config /opt/tk300-launch/config.json --trace-dir /tmp/tk300-trace`. The launcher maps the Pod name to a role and resolves both peer addresses via the headless Service. It checks its own DNS record against `status.podIP` and retries discovery for five minutes. Both roles use the head Pod IP for DP coordination and the same Mooncake consumer identity. The example IPs in the JSON are replaced at runtime.

- Topology is TP4, DP8, SP4 and EP32 with four local DP ranks per Pod. The launcher enables `VLLM_TK300_FP4_DECODE=1`, Humming INDEXED, DeepEP v2 PCIe Magic, DSpark with four proposals and adaptive verification.
- The profile uses 45 sequences per rank, 1,024 batched tokens, 0.90 GPU memory utilization and a 1,048,576-token context limit. Both roles use `fp8_ds_mla`, a block size of 128 and `kv_consumer` over RDMA. Use the same model alias, checkpoint and tokenizer as Prefill.
- Reserve Pod TCP ports 31000, 31100 and 31200 and the Mooncake range 32000–32095. Allow private bidirectional traffic between engine Pods for dynamically allocated worker and collective ports. The producer bootstrap is at the Prefill Pod IP on 31298. Allow cluster DNS. Restrict API access to trusted peers.

## Prepare the cluster and image

1. Build a private image with this checkout, the isolated Humming patch and the matching DeepEP Magic, FlashInfer and CUDA toolchain. Follow the [runtime checks and installation steps](../README.md#prepare-an-isolated-runtime-on-each-host) during the build. Persist the patched Humming directory in `PYTHONPATH`. Put Python 3.12, `nvidia-smi` and `nvcc` on the path and provide writable, executable temporary storage. Use the same image digest on both nodes.
2. Choose two bare-metal SM120 nodes with 16 allocatable GPUs each, GPU peer access and NVIDIA peer memory. Check [VKE GPU scheduling](https://docs.volcengine.com/docs/vke/nvidia-gpu-scheduling?lang=en) and [VKE RDMA configuration](https://docs.volcengine.com/docs/vke/using-rdma-resources-in-vke-clusters?lang=en). The example requests `vke.volcengine.com/rdma-host: 1` and one RDMA attachment per Pod. Other modes require matching resources and annotations. Allow `IPC_LOCK` and verify the memory locking limit.
3. Mount an existing multi-node PVC named `tk300-models` read-only at `/models`. The example expects the checkpoint under `DeepSeek-V4.1-Flash-1017`. Size host memory for CPU offload, the model and the 360 GiB memory-backed `/dev/shm` on each node. The CPU and memory requests are starting values. Include tmpfs usage in any memory limit.

## Render and review

Run from the Decode checkout root. Use a current kubectl with Kustomize support and an existing private namespace. Install the Python package `regex` in the local environment for the log checker. Keep the rendered manifest for rollback. The generated ConfigMap contains executable launcher code and configuration. Restrict write access and keep credentials outside it.

```bash
set -eu
umask 077
NS=tk300
PY="$PWD/.venv/bin/python"
D_DIR=$(mktemp -d)
cp -R tools/tk300_decode/deploy/. "$D_DIR/"
kubectl get nodes -L tk300-role,vke.node.rdma.mode
kubectl -n "$NS" get pvc tk300-models
```

Edit `$D_DIR/kustomization.yaml` to replace the invalid registry and image tag, preferably using a digest. Adapt the `tk300-role: decode` selector, tolerations, image pull credentials, resources and PVC in `$D_DIR/vke/decode.yaml`. Configure `$D_DIR/config.example.json` using the interfaces, GPU indices or UUIDs and HCAs visible inside each allocation. The sample expects `eth0` and `mlx5_1` through `mlx5_8`. Keep Service, probe and JSON ports aligned. The launcher depends on the exact StatefulSet and peer Service names.

Preview the full argument vectors and environment overrides without GPUs or cluster DNS. The two direct roles use the example IPs for this preview.

```bash
for role in decode-head decode-worker
do
  "$PY" "$D_DIR/launch.py" "$role" --config "$D_DIR/config.example.json" \
    --trace-dir /tmp/tk300-trace --dry-run
done
kubectl kustomize "$D_DIR" > "$D_DIR/decode.yaml"
if grep -Eq 'registry[.]example[.]invalid|:replace-me' "$D_DIR/decode.yaml"; then
  echo "Set the runtime image in kustomization.yaml before deploying." >&2
  exit 1
fi
kubectl -n "$NS" apply --dry-run=server --validate=strict -f "$D_DIR/decode.yaml"
```

## Start and verify

For a first installation, apply the pair together. The StatefulSet uses `Parallel` and required host anti-affinity. Both readiness probes query the head directly through peer DNS. This avoids waiting for a worker HTTP listener or a ready Service endpoint during startup.

```bash
kubectl -n "$NS" apply -f "$D_DIR/decode.yaml"
for pod in tk300-decode-0 tk300-decode-1
do
  kubectl -n "$NS" wait --for=create "pod/$pod" --timeout=10m
done
kubectl -n "$NS" wait --for=condition=Ready \
  pod/tk300-decode-0 pod/tk300-decode-1 --timeout=120m
kubectl -n "$NS" get pods -l app.kubernetes.io/name=tk300-decode -o wide
kubectl -n "$NS" get endpointslices -l kubernetes.io/service-name=tk300-decode
```

Confirm distinct nodes and one ready head endpoint. Run `kubectl -n "$NS" exec tk300-decode-0 -- nvidia-smi topo -m` and repeat for `tk300-decode-1`. Check the HCAs under `/sys/class/infiniband` on both Pods. If DNS times out, check both Pods, their primary IPv4 addresses and `tk300-decode-peers` EndpointSlices. Check scheduling events, GPU visibility, HCA names and image dependencies in both Pods. Readiness checks API availability. Verify a normal KV transfer through the Prefill router and inspect output quality before admitting traffic.

Once the [Prefill and router deployment](https://github.com/shaoyuyoung/vllm/blob/perf/tk300-prefill-d2-fast-20261216/tools/tk300_prefill/deploy/vke/README.md) is ready, send warmup requests and collect complete logs from one launch. The checker expects 26 startup markers on each of the 32 EP ranks. Use retained logs if the node log files have rotated.

```bash
kubectl -n "$NS" logs tk300-decode-0 -c decode > "$D_DIR/head.log"
kubectl -n "$NS" logs tk300-decode-1 -c decode > "$D_DIR/worker.log"
"$PY" "$D_DIR/check_load.py" --head "$D_DIR/head.log" --worker "$D_DIR/worker.log"
```

For the optional second [EPLB calibration](../README.md#launch-calibrate-and-check), wait for the initial target and draft placements on the head. Stop admissions and fully drain the pair. Create `/tmp/tk300-trace/placements.log.arm` in **both** containers while drained. Confirm both files before resuming warmup. If either step fails, keep admissions stopped and recover the pair together. Check `placements.log.balance` and `placements.log.draft.balance` on the head after the 160-step calibration. The trace directory is local to each container.

## Replace or roll back the pair

The StatefulSet uses `OnDelete`. Applying a new template leaves running Pods on their old revision. Treat a peer replacement or address change as a coordinated restart. Stop admissions at the router, drain in-flight requests, and select a saved, reviewed manifest as `TARGET_YAML`. Pin the same application and dependency versions on both Pods.

```bash
kubectl -n "$NS" scale statefulset/tk300-decode --replicas=0
kubectl -n "$NS" wait --for=delete pod/tk300-decode-0 pod/tk300-decode-1 --timeout=10m
kubectl -n "$NS" apply -f "$TARGET_YAML"
kubectl -n "$NS" scale statefulset/tk300-decode --replicas=2
```

Repeat the readiness, warmup and KV transfer checks. Retain the previous manifest, image digest and ConfigMap until verification is complete.
