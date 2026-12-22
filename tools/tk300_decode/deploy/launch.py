# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch one node of a two-host TP4/DP8 TK300 FP4 Decode deployment."""

import argparse
import ipaddress
import json
import os
import socket
import subprocess
import sys
import time
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

ROLES = ("decode-head", "decode-worker")
HUMMING_SHA256 = "a6038895429cac89b0e57212e94e685f3bfe89c5638072921e5cef9d3bd4042b"


def vke_role(config):
    """Resolve both StatefulSet peers before building the shared engine ID."""
    pods = ("tk300-decode-0", "tk300-decode-1")
    name = os.environ["POD_NAME"]
    if name not in pods:
        raise ValueError(f"Unexpected Decode Pod {name}")
    local = pods.index(name)
    own_ip = ipaddress.IPv4Address(os.environ["POD_IP"])
    if own_ip.is_loopback or own_ip.is_unspecified or own_ip.is_multicast:
        raise ValueError("POD_IP must be a routable IPv4 address")

    # The headless Service publishes both addresses before the API is ready.
    # Wait out negative DNS caching and a stale record for a replaced Pod.
    deadline = time.monotonic() + 300
    while True:
        try:
            addresses = [
                socket.gethostbyname(f"{pod}.tk300-decode-peers") for pod in pods
            ]
            if addresses[local] == str(own_ip) and len(set(addresses)) == 2:
                for role, address in zip(ROLES, addresses, strict=True):
                    config["nodes"][role]["ip"] = address
                return ROLES[local]
        except socket.gaierror:
            pass
        if time.monotonic() >= deadline:
            raise ValueError(
                f"Check tk300-decode-peers DNS and both Pod IPs for {name} ({own_ip})"
            )
        time.sleep(2)


def validate(config):
    addresses = set()
    for role in ROLES:
        node = config["nodes"][role]
        addresses.add(ipaddress.IPv4Address(node["ip"]))
        gpus = node["gpus"]
        if len(gpus) != 16 or len(set(map(str, gpus))) != 16:
            raise ValueError(f"{role} needs 16 distinct GPU indices or UUIDs")
        if (
            not node["interface"]
            or not node["hcas"]
            or not all(node["hcas"])
            or len(set(node["hcas"])) != len(node["hcas"])
        ):
            raise ValueError(f"{role} requires a control interface and RDMA HCAs")
        if not Path(node.get("model_path", config["model_path"])).is_absolute():
            raise ValueError("Provide an absolute checkpoint path on each host")
    if len(addresses) != 2:
        raise ValueError("The two nodes need distinct addresses")
    cfg = config["decode"]
    start = cfg["mc_rpc_start"]
    ports = [
        cfg["port"],
        cfg["bootstrap_port"],
        cfg["dp_rpc_port"],
        *range(start, start + 96),
    ]
    if len(set(ports)) != len(ports) or not all(1 <= p <= 65535 for p in ports):
        raise ValueError("Invalid or overlapping control and Mooncake ports")


def gpu_uuids(node):
    """Resolve nvidia-smi indices before CUDA can reorder the devices."""
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,compute_cap", "--format=csv,noheader"],
        text=True,
    )
    available = {}
    for line in output.splitlines():
        index, uuid, capability = (field.strip() for field in line.split(","))
        if capability == "12.0":
            available[index] = available[uuid] = uuid
    try:
        devices = [available[str(gpu)] for gpu in node["gpus"]]
    except KeyError as error:
        raise ValueError(f"Missing SM120 GPU {error.args[0]}") from error
    if len(set(devices)) != len(devices):
        raise ValueError("Multiple IDs refer to the same GPU")
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        mask = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        if not set(devices) <= {available.get(key.strip()) for key in mask}:
            raise ValueError("Requested GPUs are outside CUDA_VISIBLE_DEVICES")
    return ",".join(devices)


def engine(config, role, trace_dir=None):
    """Build argv and the environment overrides without allocating any resources."""
    validate(config)
    if role not in ROLES:
        raise ValueError("Expected decode-head or decode-worker")
    node = config["nodes"][role]
    head = config["nodes"]["decode-head"]["ip"]
    settings = config["decode"]
    rpc = settings["dp_rpc_port"]
    start = settings["mc_rpc_start"]
    env = {
        "DSV41_ENGINE_ROLE": role,
        "VLLM_TK300_FP4_DECODE": "1",
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, node["gpus"])),
        "CUDA_MODULE_LOADING": "LAZY",
        "VLLM_HOST_IP": node["ip"],
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
        "VLLM_MOONCAKE_BOOTSTRAP_PORT": str(settings["bootstrap_port"]),
        "GLOO_SOCKET_IFNAME": node["interface"],
        "NCCL_SOCKET_IFNAME": "=" + node["interface"],
        "NCCL_IB_HCA": "=" + ",".join(f"{hca}:1" for hca in node["hcas"]),
        "NCCL_P2P_LEVEL": "SYS",
        "NCCL_NVLS_ENABLE": "0",
        "NCCL_IB_DISABLE": "0",
        "NCCL_DEBUG": "WARN",
        "NCCL_GIN_TYPE": "3",
        "NCCL_LSA_TEAM_SIZE": "8",
        "WITH_NVIDIA_PEERMEM": "1",
        "VLLM_DEEPEP_V2_USE_PCIE": "1",
        "VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE": "0",
        "VLLM_DEEPEP_V2_PREFER_OVERLAP": "0",
        "VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION": "0",
        "TK300_HUMMING_MEGA_MOE": "0",
        "TK300_HUMMING_PACK_DISPATCH": "1",
        "VLLM_DSV41_MIXED_REPLAY_GRAPH": "0",
        "VLLM_HUMMING_MOE_GEMM_TYPE": "indexed",
        "VLLM_RANDOMIZE_DP_DUMMY_INPUTS": "1",
        "D512_SP_IPC": "ag_rs",
        "VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN": "1024",
        "VLLM_ADAPTIVE_VERIFICATION_POST_DP_REFILL": "1",
        "EP_MAGIC_NUM_LSA_SEND_CTAS": "8",
        "EP_MAGIC_LSA_BULK": "4",
        "EP_MAGIC_GIN_BULK": "2",
        "EP_MAGIC_DISPATCH_LSA_BULK": "4",
        "EP_MAGIC_DISPATCH_GIN_BULK": "3",
    }
    # Different Mooncake releases read the RPC and PRC spellings.
    for spelling in ("RPC", "PRC"):
        env[f"MC_MIN_{spelling}_PORT"] = str(start)
        env[f"MC_MAX_{spelling}_PORT"] = str(start + 95)
    if trace_dir is not None:
        env["D512_PLACEMENTS"] = str(trace_dir.resolve() / "placements.log")

    transfer = {
        "kv_connector": "MooncakeConnector",
        "kv_role": "kv_consumer",
        "kv_buffer_device": "cuda",
        "kv_load_failure_policy": "fail",
        "engine_id": f"decode-{head}-{rpc}",
        "dsv41_encoder_only_prefill": False,
        "kv_connector_extra_config": {
            "mooncake_protocol": "rdma",
            "device_name": ",".join(node["hcas"]),
        },
    }
    options = {
        "served-model-name": config["served_model_name"],
        "host": node["ip"],
        "port": settings["port"],
        "tensor-parallel-size": 4,
        "distributed-executor-backend": "mp",
        "tokenizer-mode": "deepseek_v41",
        "attention-backend": "FLASHINFER_MLA_SPARSE_DSV41",
        "engram-config": {"cpu_offload": True},
        "kv-cache-dtype": "fp8_ds_mla",
        "block-size": 128,
        "max-model-len": 1048576,
        "max-num-seqs": 45,
        "max-num-batched-tokens": 1024,
        "moe-backend": "humming",
        "speculative-config": {
            "draft_sample_method": "probabilistic",
            "enable_adaptive_verification": True,
            "method": "dspark",
            "num_speculative_tokens": 4,
            "rejection_sample_method": "block",
        },
        "kv-transfer-config": transfer,
        "reasoning-parser": "deepseek_v41",
        "data-parallel-size": 8,
        "data-parallel-size-local": 4,
        "data-parallel-address": head,
        "data-parallel-rpc-port": rpc,
        "all2all-backend": "deepep_v2",
        "linear-backend": "humming",
        "gpu-memory-utilization": "0.90",
        "eplb-config": {
            "communicator": "pynccl",
            "log_balancedness": False,
            "log_balancedness_interval": 128,
            "num_redundant_experts": 32,
            "step_interval": 640,
            "use_async": False,
            "window_size": 160,
        },
        "compilation-config": {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "max_cudagraph_capture_size": 192,
            "cudagraph_capture_sizes": list(range(4, 193, 4)),
            "decoder_replay_cudagraph_capture_sizes": [144, 192, 256],
            "mode": 0,
        },
    }
    argv = [
        sys.executable,
        "-P",
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        node.get("model_path", config["model_path"]),
        "--disable-custom-all-reduce",
        "--enable-hybrid-kv-cache-manager",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--swa-bounded-replay",
        "--enable-expert-parallel",
        "--enable-eplb",
        "--disable-flashinfer-autotune",
        "--cudagraph-metrics",
        "--enable-batch-sharded-sampling",
    ]
    if role == "decode-worker":
        argv.append("--headless")
        options["data-parallel-start-rank"] = 4
    else:
        options.update({"api-server-count": 1, "renderer-num-workers": 8})
    for key, value in options.items():
        argv.extend(
            ["--" + key, json.dumps(value) if isinstance(value, dict) else str(value)]
        )
    return argv, env


def check_installation():
    spec = find_spec("humming")
    if spec is None or spec.origin is None:
        raise ValueError("Missing Humming package")
    kernel = Path(spec.origin).parent / "kernel/humming.py"
    if sha256(kernel.read_bytes()).hexdigest() != HUMMING_SHA256:
        raise ValueError("Expected a separate Humming install with humming.patch")
    spec = find_spec("vllm")
    if spec is None or spec.origin is None:
        raise ValueError("Install the TK300 Decode branch first")
    root = Path(spec.origin).parent
    if "VLLM_TK300_FP4_DECODE" not in (root / "envs.py").read_text():
        raise ValueError("This vLLM install lacks the TK300 FP4 Decode profile")
    for filename in (
        "distributed/device_communicators/tk300_reduce.cu",
        "distributed/device_communicators/tk300_logits.cu",
        "distributed/device_communicators/tk300_engram.cu",
        "model_executor/kernels/mhc/tk300_projection.cu",
        "models/deepseek_v41/nvidia/tk300_sparse_mla.cu",
    ):
        if not (root / filename).is_file():
            raise ValueError(f"Missing runtime kernel {filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "role",
        choices=(*ROLES, "vke"),
        help="Use vke inside the StatefulSet to discover the role and Pod addresses",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--trace-dir", type=Path, help="New private host-local directory"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        role = vke_role(config) if args.role == "vke" else args.role
        argv, env = engine(config, role, args.trace_dir)
        if args.dry_run:
            print(json.dumps({"argv": argv, "env": env}, indent=2))
            return
        check_installation()
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuids(config["nodes"][role])
        if args.trace_dir:
            args.trace_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        subprocess.SubprocessError,
    ) as err:
        parser.error(str(err))
    run_env = os.environ.copy()
    run_env.pop("D512_PLACEMENTS", None)
    os.execve(argv[0], argv, run_env | env)


if __name__ == "__main__":
    main()
