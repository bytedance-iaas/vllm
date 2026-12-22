# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch one TK300 process on its assigned machine."""

import argparse
import json
import os
import subprocess
import sys
import sysconfig
from ipaddress import IPv4Address
from pathlib import Path
from uuid import uuid4

LOCAL = "127.0.0.1"
GPUS = {"prefill": 8, "decode-head": 16, "decode-worker": 16}
PREFILL_ENV = {
    "DSV41_DP8_LSA": "1",
    "DSV41_DP_SKIP_INTERMEDIATE_SAMPLER": "1",
    "DSV41_TK300_PREFILL": "1",
    "DSV41_COMBINE_CTAS": "base",
    "EP_DISABLE_GIN": "1",
    "EP_AVOID_RECORD_STREAM": "1",
    "NCCL_IB_DISABLE": "1",
    "VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
    "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD": "256",
    "VLLM_DISABLED_KERNELS": "HummingMxfp8BmmLinearKernel",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}
DECODE_ENV = {
    "NCCL_IB_DISABLE": "0",
    "NCCL_DEBUG": "WARN",
    "NCCL_GIN_TYPE": "3",
    "NCCL_LSA_TEAM_SIZE": "8",
    "TK300_HUMMING_MEGA_MOE": "0",
    "TK300_HUMMING_MEGA_MOE_MAX_SOURCE_ROWS": "96",
    "TK300_HUMMING_PACK_DISPATCH": "1",
    "VLLM_DSV41_MIXED_REPLAY_GRAPH": "0",
    "VLLM_HUMMING_MOE_GEMM_TYPE": "indexed",
    "VLLM_RANDOMIZE_DP_DUMMY_INPUTS": "1",
}


def validate(config, *, vke=False):
    # In VKE the Decode pair lives in its own StatefulSet and image.
    devices = {"prefill": GPUS["prefill"]} if vke else GPUS
    addresses = set()
    for role, count in devices.items():
        node = config["nodes"][role]
        ip = IPv4Address(node["ip"])
        if ip.is_loopback or ip.is_unspecified or ip.is_multicast:
            raise ValueError(f"{role} needs a routable IPv4 address")
        if ip in addresses:
            raise ValueError(
                "Assign Prefill, Decode head and worker distinct addresses"
            )
        addresses.add(ip)
        hcas = node["hcas"]
        if (
            not node["interface"]
            or not isinstance(hcas, list)
            or not hcas
            or not all(hcas)
        ):
            raise ValueError(f"{role} needs a control interface and RDMA HCAs")
        gpus = node["gpus"]
        if (
            not isinstance(gpus, list)
            or len(gpus) != count
            or len(set(map(str, gpus))) != count
        ):
            raise ValueError(f"{role} needs {count} distinct GPUs")
    if not 0 < config["prefill"]["max_num_batched_tokens"] <= 4096:
        raise ValueError("DP8 Magic supports 1 to 4096 tokens per rank")
    ranks = {"prefill": 8}
    if vke:
        endpoint = config["decode"]
        if not endpoint["service"] or not 1 <= endpoint["port"] <= 65535:
            raise ValueError("Provide a Decode Service name and port")
    else:
        ranks["decode"] = 32
    for role, count in ranks.items():
        settings = config[role]
        ports = [settings[k] for k in ("port", "bootstrap_port", "dp_rpc_port")]
        if role == "prefill":
            ports.append(config["router"]["port"])
        if len(set(ports)) != len(ports) or not all(1 <= p <= 65535 for p in ports):
            raise ValueError(f"Invalid or conflicting ports for {role}")
        if (384 + settings["eplb_config"]["num_redundant_experts"]) % count:
            raise ValueError(f"{role} experts must divide evenly across ranks")
    if not Path(config["prefill_lib_dir"]).is_absolute():
        raise ValueError("prefill_lib_dir must be an absolute path")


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


def engine(config, role):
    prefill = role == "prefill"
    node = config["nodes"][role]
    head = node["ip"] if prefill else config["nodes"]["decode-head"]["ip"]
    settings = config["prefill" if prefill else "decode"]
    rpc_port = settings["dp_rpc_port"]
    env = {
        "DSV41_ENGINE_ROLE": role,
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, node["gpus"])),
        "VLLM_HOST_IP": node["ip"],
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
        "VLLM_MOONCAKE_BOOTSTRAP_PORT": str(settings["bootstrap_port"]),
        "GLOO_SOCKET_IFNAME": node["interface"],
        "NCCL_SOCKET_IFNAME": "=" + node["interface"],
        "NCCL_P2P_LEVEL": "SYS",
        "NCCL_NVLS_ENABLE": "0",
        "WITH_NVIDIA_PEERMEM": "1",
        "VLLM_DEEPEP_V2_USE_PCIE": "1",
        "VLLM_DEEPEP_V2_ALLOW_HYBRID_MODE": "0",
        "VLLM_DEEPEP_V2_PREFER_OVERLAP": "0",
        "VLLM_DEEPEP_V2_ALLOW_MULTIPLE_REDUCTION": "0",
    }
    # A producer restart must invalidate the consumers' old worker addresses.
    transfer = {
        "kv_connector": "MooncakeConnector",
        "kv_role": "kv_producer" if prefill else "kv_consumer",
        "kv_buffer_device": "cuda",
        "kv_load_failure_policy": "fail",
        "engine_id": f"prefill-{uuid4().hex}"
        if prefill
        else f"decode-{head}-{rpc_port}",
        "dsv41_encoder_only_prefill": False,
        "kv_connector_extra_config": {
            "mooncake_protocol": "rdma",
            "device_name": ",".join(node["hcas"]),
        },
    }
    engram = {"cpu_offload": True}
    if prefill:
        engram["dp_shared_memory"] = True

    options = {
        "served-model-name": config["served_model_name"],
        "host": LOCAL if prefill else node["ip"],
        "port": settings["port"],
        "tensor-parallel-size": 1,
        "distributed-executor-backend": "mp",
        "tokenizer-mode": "deepseek_v41",
        "attention-backend": "FLASHINFER_MLA_SPARSE_DSV41",
        "engram-config": engram,
        "kv-cache-dtype": "fp8_ds_mla",
        "block-size": 128,
        "max-model-len": config["max_model_len"],
        "max-num-seqs": settings["max_num_seqs"],
        "max-num-batched-tokens": settings["max_num_batched_tokens"],
        "moe-backend": "deep_gemm" if prefill else "humming",
        "speculative-config": config["speculative_config"],
        "kv-transfer-config": transfer,
        "reasoning-parser": "deepseek_v41",
        "data-parallel-size": 8 if prefill else 32,
        "data-parallel-size-local": GPUS[role],
        "data-parallel-address": head,
        "data-parallel-rpc-port": rpc_port,
        "all2all-backend": "deepep_v2",
        "gpu-memory-utilization": settings["gpu_memory_utilization"],
        "eplb-config": settings["eplb_config"],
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
    ]
    if prefill:
        lib = Path(config["prefill_lib_dir"])
        env.update(PREFILL_ENV)
        env["DSV41_TK300_LIB_DIR"] = env["PYTHONPATH"] = str(lib)
        env["DSV41_GATHER_LIB"] = str(lib / "gather5120.so")
        options["attention-config"] = {
            "indexer_kv_dtype": "mxfp4",
            "indexer_sparse_logits": False,
        }
        options["prefill-context-parallel-size"] = 1
        options["kernel-config"] = {"enable_jit_warmup": True}
        options["prefix-caching-hash-algo"] = "sha256"
        argv.extend(
            [
                "--no-async-scheduling",
                "--enforce-eager",
                "--enable-logging-iteration-details",
            ]
        )
        numa = node["numa_node"]
        argv[:0] = ["numactl", f"--cpunodebind={numa}", f"--membind={numa}"]
    else:
        env.update(DECODE_ENV)
        env["NCCL_IB_HCA"] = "=" + ",".join(f"{hca}:1" for hca in node["hcas"])
        options["linear-backend"] = "auto"
        options["compilation-config"] = settings["compilation_config"]
        argv.extend(["--disable-flashinfer-autotune", "--cudagraph-metrics"])

    if role == "decode-worker":
        argv.append("--headless")
        options["data-parallel-start-rank"] = GPUS["decode-head"]
    else:
        options.update({"api-server-count": 2, "renderer-num-workers": 8})
    for key, value in options.items():
        argv.extend(
            ["--" + key, json.dumps(value) if isinstance(value, dict) else str(value)]
        )
    return argv, env


def router_options(config, *, vke=False):
    nodes = config["nodes"]
    p, d = config["prefill"], config["decode"]
    decode_host = d["service"] if vke else nodes["decode-head"]["ip"]
    return {
        "prefill": f"http://{LOCAL}:{p['port']}",
        "decode": f"http://{decode_host}:{d['port']}",
        "bootstrap": f"http://{nodes['prefill']['ip']}:{p['bootstrap_port']}",
        "timeout": config["router"]["upstream_timeout_seconds"],
        "max_tokens": p["max_num_batched_tokens"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=[*GPUS, "router"])
    parser.add_argument(
        "--config", required=True, type=Path, help="Local deployment JSON"
    )
    parser.add_argument(
        "--vke",
        action="store_true",
        help="Use POD_IP for the producer and a Kubernetes Service for Decode",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the plan without using GPUs or starting services",
    )
    args = parser.parse_args()
    if args.vke and args.role not in ("prefill", "router"):
        parser.error("Start VKE Decode from the separate FP4 Decode checkout")
    try:
        config = json.loads(args.config.read_text())
        if args.vke:
            config["nodes"]["prefill"]["ip"] = os.environ["POD_IP"]
        validate(config, vke=args.vke)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(f"Invalid deployment config {args.config}: {error}")
    if args.role == "router":
        upstreams = router_options(config, vke=args.vke)
        bind = {key: config["router"][key] for key in ("host", "port")}
        if args.dry_run:
            print(json.dumps({"bind": bind, "upstreams": upstreams}, indent=2))
            return
        import uvicorn
        from router import create_app

        uvicorn.run(create_app(**upstreams), **bind)
        return

    argv, env = engine(config, args.role)
    if args.dry_run:
        print(json.dumps({"argv": argv, "env": env}, indent=2))
        return
    inherited = os.environ.copy()
    if args.role == "prefill":
        lib = Path(config["prefill_lib_dir"])
        kernels = "experts index route post rotate pack qtail woa_lt mla gather5120"
        files = [lib / f"{name}.so" for name in kernels.split()]
        files.append(
            lib / f"deep_ep_magic_lsa_C{sysconfig.get_config_var('EXT_SUFFIX')}"
        )
        for path in files:
            if not path.is_file():
                parser.error(f"Missing {path}")
        if inherited.get("PYTHONPATH"):
            env["PYTHONPATH"] += os.pathsep + inherited["PYTHONPATH"]
    else:
        for key in ("DSV41_TK300_LIB_DIR", "DSV41_GATHER_LIB", *PREFILL_ENV):
            if key.startswith(("DSV41_", "EP_")):
                inherited.pop(key, None)
    try:
        env["CUDA_VISIBLE_DEVICES"] = gpu_uuids(config["nodes"][args.role])
        os.execvpe(argv[0], argv, inherited | env)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
