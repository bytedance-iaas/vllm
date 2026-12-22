# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in humming-mega-moe for SM120 decode graphs with 16 or 32 EP ranks.

Frozen cubins/native0 are supplied by TK300_HUMMING_MEGA_MOE_ASSETS. They never
replace ordinary Humming/DeepEP modules. Draft and unsupported graphs use that path.
"""

import ctypes
import hashlib
import importlib.util
import json
import os
import socket
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger

logger = init_logger(__name__)
PTR = ctypes.c_void_p
U32 = ctypes.c_uint32
_scope: ContextVar = ContextVar("humming_mega_moe_decode_capture", default=None)
_sessions: dict[int, "HummingMegaMoESession"] = {}
PINS = {
    "w13/fused.cubin": (
        "7b4163e33ab33d5f8514d809543122dd55458204cf0c0a0d86221e858f1cb1ba"
    ),
    "w2/kernel.cubin": (
        "9e41af162cf0f319cd3cab8138b3ca9903c0dfff83b90e50139ddfcc68eae645"
    ),
    "native/deep_ep_magic_C.so": (
        "6944730b0681c59001322fc39b01b47fd107b8e581609a3747766710b709b03c"
    ),
}
NUM_EXPERTS = 384
LOCK_TILES = 242  # 220 launch CTAs plus Humming's 10% scratch margin.
DEP32_ASSET_FILES = (
    "w13/fused.cubin",
    "w2/kernel.cubin",
)
HOST_LOCAL_EXPERTS = {16: 24, 32: 12}
RETAINED_REVISION = "03ae54626fcba471557ab3c77f2101a6ce7174f76e142230975674d76e0ff744"
SOURCE_REVISION = "fa09e53ffa80a6778b0bc70f29714a4ffde10e4aad5dd15c50ab12827aabff0b"
BF16_ORIGINAL_REVISION = (
    "18a1091c743eb71122cc078eb7c31ffee6894fc154d2ed707a6a1883368f5ee2"
)
BF16_REVISION = "f4c8b1588d307f8390ae6e9702c96c420bab54250726a9ac2b6e7a9b9ac23138"


def source_row_limit(world_size: int) -> int:
    # Keep the largest receive workspace and layout shared memory near DEP16.
    if world_size == 16:
        return 192
    if world_size == 32:
        return 96
    raise ValueError(f"Unsupported humming-mega-moe world size: {world_size}")


def sorted_slots(world_size: int, receive_rows: int, local_experts=None) -> int:
    experts = (
        NUM_EXPERTS
        if world_size == 16
        else (local_experts or HOST_LOCAL_EXPERTS[world_size])
    )
    return (receive_rows * 6 + experts * 15 + 15) // 16 * 16


def layout_shared(world_size: int, receive_rows: int, local_experts=None) -> int:
    return 24 * receive_rows + 4 * (
        2 * (local_experts or HOST_LOCAL_EXPERTS[world_size]) + 1
    )


def dep32_geometry_matches(reports) -> bool:
    hosts = [report["host"] for report in reports]
    return (
        len(hosts) == 32
        and len(set(hosts[:16])) == len(set(hosts[16:])) == 1
        and hosts[0] != hosts[16]
        and all(report["domain"] == (2, 16) for report in reports)
    )


def physical_domain(stock):
    # This DeepEP binding reads NCCL's physical LSA size on the very same
    # initialized host communicator that native0 uses for ncclDevCommCreate.
    from deep_ep import _C

    return tuple(_C.get_physical_domain_size(stock.nccl_handle.get()))


def setting(suffix: str, default: str | None = None) -> str | None:
    """Prefer canonical settings while accepting retained deployment aliases."""
    key = "TK300_HUMMING_MEGA_MOE" + ("_" + suffix if suffix else "")
    legacy = "TK300_R35_" + (suffix or "MEGAMOE")
    return os.environ.get(key, os.environ.get(legacy, default))


def enabled() -> bool:
    return setting("") == "1" or os.getenv("VLLM_TK300_IAAS_MEGA_MOE") == "1"


def _ok(result):
    if int(result[0]) != 0:
        raise RuntimeError(f"humming-mega-moe CUDA driver call failed: {result}")
    return result[1:]


@dataclass
class CaptureScope:
    rows: int
    inventory: tuple
    session: "HummingMegaMoESession"
    calls: list[tuple[int, int]] = dataclass_field(default_factory=list)
    w2_calls: list[int] = dataclass_field(default_factory=list)


def admit_graph(manager, desc) -> bool:
    # The descriptor carries the admission decision into FULL graph capture.
    return (
        getattr(manager, "humming_mega_moe_session", None) is not None
        and desc.humming_mega_moe_pure_decode
        and manager.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
        and desc.cg_mode == CUDAGraphMode.FULL
        and (desc.uniform_token_count is not None or desc.max_query_len is not None)
        and desc.num_active_loras == 0
        and desc.num_ubatches == 1
        and 0 < desc.num_tokens <= manager.humming_mega_moe_session.max_rows
    )


@contextmanager
def capture_scope(manager, desc):
    if not admit_graph(manager, desc):
        yield None
        return
    session = manager.humming_mega_moe_session
    scope = CaptureScope(desc.num_tokens, manager.humming_mega_moe_inventory, session)
    # Reserve outside capture. Each session owns one maximum-sized workspace;
    # all layers/buckets borrow views, and combine joins before reuse.
    session.reserve()
    token = _scope.set(scope)
    try:
        yield scope
    finally:
        _scope.reset(token)


class DriverKernel:
    def __init__(self, path: Path, symbol: bytes | None = None, *, shared=None):
        import cuda.bindings.driver as d

        self.d = d
        (self.module,) = _ok(d.cuModuleLoad(str(path).encode()))
        if symbol is None:
            (count,) = _ok(d.cuModuleGetFunctionCount(self.module))
            (functions,) = _ok(d.cuModuleEnumerateFunctions(count, self.module))
            candidates = []
            for function in functions:
                (name,) = _ok(d.cuFuncGetName(function))
                if (name.decode() if isinstance(name, bytes) else name).startswith(
                    "_Z7humming"
                ):
                    candidates.append(function)
            if len(candidates) != 1:
                raise RuntimeError(
                    "humming-mega-moe expected one Humming function: "
                    f"{path}, {candidates}"
                )
            self.function = candidates[0]
        else:
            (self.function,) = _ok(d.cuModuleGetFunction(self.module, symbol))
        if shared is None:
            address, size = _ok(d.cuModuleGetGlobal(self.module, b"SMEM_SIZE"))
            assert size == 4
            value = U32()
            _ok(d.cuMemcpyDtoH(ctypes.addressof(value), address, size))
            shared = value.value
        self.shared = shared
        _ok(
            d.cuFuncSetAttribute(
                self.function,
                d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                shared,
            )
        )
        self.resources = {"dynamic_shared": shared}
        for name, attr in (
            ("registers", "NUM_REGS"),
            ("local_bytes", "LOCAL_SIZE_BYTES"),
        ):
            (value,) = _ok(
                d.cuFuncGetAttribute(
                    getattr(d.CUfunction_attribute, "CU_FUNC_ATTRIBUTE_" + attr),
                    self.function,
                )
            )
            self.resources[name] = value
        if self.resources["local_bytes"]:
            raise RuntimeError(
                f"humming-mega-moe cubin spills to local memory: {self.resources}"
            )
        self.cuda = ctypes.CDLL("libcuda.so.1")
        self.cuda.cuLaunchKernel.argtypes = [
            PTR,
            U32,
            U32,
            U32,
            U32,
            U32,
            U32,
            U32,
            PTR,
            ctypes.POINTER(PTR),
            ctypes.POINTER(PTR),
        ]
        self.cuda.cuLaunchKernel.restype = ctypes.c_int

    def launch(self, values, grid, threads=256, shared=None, grid_y=1):
        parameters = (PTR * len(values))(
            *(ctypes.cast(ctypes.pointer(value), PTR) for value in values)
        )
        status = self.cuda.cuLaunchKernel(
            int(self.function),
            grid,
            grid_y,
            1,
            threads,
            1,
            1,
            self.shared if shared is None else shared,
            torch.cuda.current_stream().cuda_stream,
            parameters,
            None,
        )
        if status:
            raise RuntimeError(f"humming-mega-moe cuLaunchKernel failed: {status}")

    def constant(self, name):
        address, size = _ok(self.d.cuModuleGetGlobal(self.module, name.encode()))
        assert size == 4
        value = U32()
        _ok(self.d.cuMemcpyDtoH(ctypes.addressof(value), address, size))
        return value.value


class HummingMegaMoEAssets:
    """Only local ABI/asset work; no native collective may run before the vote."""

    def __init__(self, root, max_rows, world_size=16, local_experts=None):
        self.root = root
        self.world_size = world_size
        self.local_experts = local_experts or HOST_LOCAL_EXPERTS[world_size]
        self.num_experts = world_size * self.local_experts
        build = json.loads((root / "service-build.json").read_text())
        rebuilt = "source_revision" in build
        variant = build.get("partial_variant")
        self.bf16 = variant == "bf16-vector"
        if self.bf16 and not (
            rebuilt
            and world_size == 32
            and self.local_experts == 13
            and build.get("layout_variant") == "warp-v3"
        ):
            raise ValueError("BF16 combine requires a DEP32 13-slot warp-v3 build")
        if self.bf16:
            layout_file = "layout/dep32_layout.cubin"
            partial_file = "partial/partial_bf16.cubin"
            layout_symbol = b"dep32_layout"
            partial_symbol = b"partial_bf16"
        else:
            layout_file = "layout/r35_layout.cubin"
            partial_file = "partial/partial_int8_r35.cubin"
            layout_symbol = b"r35_local_layout"
            partial_symbol = b"partial_int8_r35"
            if world_size == 32:
                layout_symbol = (
                    b"r35_dep32_layout_warp"
                    if build.get("layout_variant") == "warp-v2"
                    else b"r35_dep32_layout"
                )
                if variant == "loop-v2":
                    partial_symbol = b"partial_int8_loop"
        if rebuilt:
            revisions = (
                (BF16_ORIGINAL_REVISION, BF16_REVISION)
                if self.bf16
                else (RETAINED_REVISION, SOURCE_REVISION)
            )
            if build["source_revision"] not in revisions:
                raise ValueError(
                    "humming-mega-moe build differs from the retained source closure"
                )
            if build["abi"] != {
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
            }:
                raise ValueError(
                    "humming-mega-moe native extension Torch/CUDA ABI differs"
                )
            if build["native_sidecar"] != 0:
                raise ValueError("humming-mega-moe requires native0")
        pins = {**build["sha256"], **PINS}
        if world_size == 32:
            if self.local_experts not in (12, 13):
                raise ValueError(
                    "humming-mega-moe DEP32 requires 12 or 13 physical slots"
                )
            if (build["world_size"], build["num_local_experts"]) != (
                32,
                self.local_experts,
            ):
                raise ValueError("humming-mega-moe DEP32 cubin geometry differs")
            if self.local_experts == 13:
                assert build["num_physical_experts"] == 416
                assert build["num_logical_experts"] == 384
                assert build["num_redundant_experts"] == 32
            pins = {
                name: build["sha256"][name]
                for name in (*DEP32_ASSET_FILES, layout_file, partial_file)
            }
            pins["native/deep_ep_magic_C.so"] = (
                build["sha256"]["native/deep_ep_magic_C.so"]
                if rebuilt
                else PINS["native/deep_ep_magic_C.so"]
            )
        for name, digest in pins.items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"humming-mega-moe asset hash mismatch: {name}")
        self.pins = pins
        native_digest = pins["native/deep_ep_magic_C.so"]
        spec = importlib.util.spec_from_file_location(
            f"vllm_humming_mega_moe_native_{native_digest}.deep_ep_magic_C",
            root / "native/deep_ep_magic_C.so",
        )
        assert spec is not None and spec.loader is not None
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        assert native.NATIVE_SIDECAR == 0
        self.native = native
        self.w13 = DriverKernel(root / "w13/fused.cubin")
        self.w2 = DriverKernel(root / "w2/kernel.cubin")
        self.layout = DriverKernel(
            root / layout_file,
            layout_symbol,
            shared=layout_shared(world_size, world_size * max_rows, self.local_experts),
        )
        self.prefetch = None
        if self.bf16 and build["source_revision"] == BF16_REVISION:
            self.prefetch = DriverKernel(root / layout_file, b"prefetch_w13", shared=0)
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            self.prefetch_grid = 3 * props.multi_processor_count
        self.partial = DriverKernel(root / partial_file, partial_symbol, shared=0)
        self.partial_grid_y = (
            {32: 5, 40: 2} if world_size == 32 and variant == "loop-v2" else {}
        )
        self.gemm_grid, self.gemm_threads = (440, 128) if self.bf16 else (220, 256)
        if world_size == 16:
            assert self.w13.resources["registers"] == 110
            assert self.w2.resources["registers"] == 103
        else:
            for kernel, shape in ((self.w13, (4608, 5120)), (self.w2, (5120, 2304))):
                assert kernel.constant("NUM_EXPERTS") == self.local_experts
                assert (kernel.constant("SHAPE_N"), kernel.constant("SHAPE_K")) == shape
                assert kernel.constant("NUM_STAGES") == 2
                assert kernel.constant("NUM_THREADS") == self.gemm_threads
                assert kernel.resources["registers"] <= 128
        assert self.w13.shared == self.w2.shared == (23552 if self.bf16 else 41984)
        if self.bf16:
            assert (
                self.w13.constant("BLOCK_SHAPE_N")
                == self.w2.constant("BLOCK_SHAPE_N")
                == 128
            )
            assert self.w2.constant("USE_STREAM_K") == 0
        self.w2_locks_per_tile = self.w2.constant("NUM_STREAM_K_LOCKS_PER_TILE")
        assert self.w2_locks_per_tile in (1, 2)


class HummingMegaMoESession:
    def __init__(self, stock, max_rows, assets):
        import cuda.bindings.driver as d

        self.stock = stock
        self.assets = assets
        self.root = assets.root
        self.rank = stock.rank
        self.max_rows = max_rows
        self.world_size = stock.world_size
        self.local_experts = assets.local_experts
        self.num_experts = assets.num_experts
        assert self.world_size == assets.world_size
        assert 0 < max_rows <= source_row_limit(self.world_size)
        self.native = assets.native
        self.w13 = assets.w13
        self.w2 = assets.w2
        self.layout = assets.layout
        self.partial = assets.partial
        self.w2_locks_per_tile = assets.w2_locks_per_tile
        self.inventory: tuple = ()
        (self.original_limit,) = _ok(
            d.cuCtxGetLimit(d.CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE)
        )
        _ok(d.cuCtxSetLimit(d.CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE, 60 << 20))
        (selected,) = _ok(d.cuCtxGetLimit(d.CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE))
        assert selected >= 60 << 20
        self.storage: dict[str, torch.Tensor] | None = None
        self.destroyed = False

    def start(self):
        # Local asset, scratch and weight preparation have agreed on all ranks.
        self.runtime = self.native.MagicBuffer(
            self.rank,
            self.world_size,
            self.stock.nccl_handle.get(),
            self.max_rows,
            256 << 20,
        )
        dist.barrier(group=self.stock.group)
        self.stock.humming_mega_moe_session = self
        logger.info(
            "humming-mega-moe native0 ready: rank=%d, world=%d, "
            "source_capacity=%d, W13=%s, W2=%s, combine=%s",
            self.rank,
            self.world_size,
            self.max_rows,
            self.w13.resources,
            self.w2.resources,
            "BF16" if self.assets.bf16 else "INT8",
        )

    def reserve(self):
        if self.storage is not None:
            return
        assert not torch.cuda.is_current_stream_capturing()
        c = self.world_size * self.max_rows
        sorted_capacity = sorted_slots(self.world_size, c, self.local_experts)
        device = torch.accelerator.current_device_index()

        def empty(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=device)

        self.storage = {
            "recv": empty((c, 5120), torch.float8_e4m3fn),
            "scales": empty((c, 40), torch.int32),
            "ids": empty((c, 6), torch.int32),
            "weights": empty((c, 6), torch.float32),
            "psum": empty((self.world_size,), torch.int32),
            "live": empty((c, 6), torch.int32),
            "sorted": empty((sorted_capacity,), torch.int32),
            "experts": empty((sorted_capacity // 16,), torch.int32),
            "padded": empty((1,), torch.int32),
            "w13_locks": torch.zeros((LOCK_TILES,), dtype=torch.int32, device=device),
            "w2_locks": torch.zeros(
                (LOCK_TILES * self.w2_locks_per_tile,), dtype=torch.int32, device=device
            ),
            "scratch": empty((c * 6, 4608), torch.bfloat16),
            "act": empty((c * 6, 2304), torch.float8_e4m3fn),
            "act_scales": empty((c * 6, 18), torch.int32),
            "c2": empty((c * 6, 5120), torch.bfloat16),
            "partial": empty((c, 5120), torch.bfloat16)
            if self.assets.bf16
            else empty((c, 5280), torch.uint8),
        }
        self.expert_map = torch.full(
            (self.num_experts,), -1, dtype=torch.int32, device=device
        )
        first = self.rank * self.local_experts
        self.expert_map[first : first + self.local_experts] = torch.arange(
            self.local_experts, dtype=torch.int32, device=device
        )

    def views(self, rows):
        assert self.storage is not None
        c = self.world_size * rows
        sorted_capacity = sorted_slots(self.world_size, c, self.local_experts)
        result = {}
        for name, value in self.storage.items():
            if name in ("recv", "scales", "ids", "weights", "live", "partial"):
                result[name] = value[:c]
            elif name in ("scratch", "act", "act_scales", "c2"):
                result[name] = value[: c * 6]
            elif name == "sorted":
                result[name] = value[:sorted_capacity]
            elif name == "experts":
                result[name] = value[: sorted_capacity // 16]
            else:
                result[name] = value
        return result

    def dispatch(self, b, data, scales, ids, weights, w13):
        rows = data.size(0)
        prefetch = self.assets.prefetch
        overlap = prefetch is not None and rows >= 8
        event = self.runtime.dispatch(
            data,
            scales,
            ids,
            weights,
            b["recv"],
            b["scales"],
            b["ids"],
            b["weights"],
            self.local_experts,
            overlap,
            b["psum"],
        )
        if overlap:
            import deep_ep

            # Budget for the fixed and per-row parts of dispatch on SM120.
            # Only read weights here. Layout still waits for the complete payload.
            mib = min(60, 16 + rows * 3 // 4)
            packs = min(w13.nbytes, mib << 20) // 16
            stride = w13.stride(0) * w13.element_size() // 16
            span = 0
            # With roughly one M16 tile per expert, the first wave reaches
            # more experts. Spread the same read budget across their K panels.
            if rows * 6 <= self.local_experts * 16:
                experts = min(self.local_experts, (60 << 20) // (stride * 16))
                if experts > 1:
                    span = min(stride, packs // experts) // 128 * 128
                    packs = experts * span
            prefetch.launch(
                [PTR(w13.data_ptr()), U32(packs), U32(stride), U32(span)],
                self.assets.prefetch_grid,
                threads=128,
            )
            deep_ep.EventOverlap(event).current_stream_wait()

    def combine(self, b, output):
        rows = output.size(0)
        capacity = self.world_size * rows
        ptr = lambda tensor: PTR(tensor.data_ptr())
        args = [ptr(b["c2"]), ptr(b["weights"]), ptr(b["live"])]
        dst = [ptr(b["psum"][-1:]), ptr(b["partial"])]
        if self.assets.bf16:
            # Bound idle CTAs at typical fan-out. Grid-stride rows cover any skew.
            self.partial.launch(
                [*args, U32(self.rank * self.local_experts), *dst, U32(capacity)],
                rows * 6,
                threads=128,
                grid_y=5,
            )
            return self.runtime.combine(b["partial"], output, True, 0)
        self.partial.launch(
            [*args, ptr(self.expert_map), *dst, PTR(0), U32(capacity)],
            capacity,
            threads=128,
            grid_y=self.assets.partial_grid_y.get(rows, 10),
        )
        return self.runtime.combine(b["partial"], output, True, 40)

    def destroy(self):
        if self.destroyed:
            return
        import cuda.bindings.driver as d

        _ok(d.cuCtxResetPersistingL2Cache())
        _ok(
            d.cuCtxSetLimit(
                d.CUlimit.CU_LIMIT_PERSISTING_L2_CACHE_SIZE, self.original_limit
            )
        )
        if hasattr(self, "runtime"):
            self.runtime.destroy()
        self.destroyed = True
        _sessions.pop(id(self.stock.group), None)


def make_helper(prepare_finalize, experts):
    if not enabled():
        return None
    from vllm.distributed.device_communicators.deepep_v2_pcie import DeepEPV2PCIeBuffer
    from vllm.model_executor.layers.fused_moe.prepare_finalize.deepep_v2 import (
        DeepEPV2PrepareAndFinalize,
    )

    if not isinstance(prepare_finalize, DeepEPV2PrepareAndFinalize):
        return None
    stock = prepare_finalize.buffer
    config = experts.moe_config.moe_parallel_config
    if (
        not isinstance(stock, DeepEPV2PCIeBuffer)
        or stock.world_size not in HOST_LOCAL_EXPERTS
        or not prepare_finalize.use_cudagraph
        or prepare_finalize.sp_size != 1
        or config.tp_size != 1
        or torch.cuda.get_device_capability() != (12, 0)
        or prepare_finalize.num_topk != 6
    ):
        return None
    physical = prepare_finalize.num_experts
    eplb = bool(getattr(config, "enable_eplb", False))
    redundant32 = eplb and stock.world_size == 32 and physical == 416
    if not redundant32 and (eplb or physical != NUM_EXPERTS):
        return None
    local_experts = 13 if redundant32 else HOST_LOCAL_EXPERTS[stock.world_size]
    try:
        helper = HummingMegaMoEHelper(
            prepare_finalize, experts, local_experts, physical
        )
    except Exception as error:
        logger.warning(
            "humming-mega-moe layer preparation deferred to uniform fallback: %s",
            error,
        )
        return None
    # Construction is local and deferred. The common runner boundary votes
    # over the complete independently collected target inventory.
    helper.session = None
    return helper


class HummingMegaMoEHelper:
    def __init__(self, pf, experts, local_experts=24, num_experts=384):
        from humming import dtypes
        from humming.config import LayerConfig

        self.experts = experts
        self.pf = pf
        self.local_experts = local_experts
        self.num_experts = num_experts
        self.compatible = True
        self.reason = ""
        q = experts.quant_config
        for name, n, k in (("w13", 4608, 5120), ("w2", 5120, 2304)):
            expected = LayerConfig(
                shape_n=n,
                shape_k=k,
                num_experts=self.local_experts,
                a_dtype=dtypes.float8e4m3,
                b_dtype=dtypes.float4e2m1,
                c_dtype=dtypes.bfloat16,
                as_dtype=dtypes.float8e8m0,
                bs_dtype=dtypes.float8e8m0,
                input_quant_mode="dynamic_group",
                input_scale_group_size=32,
                weight_scale_group_size=32,
            )
            actual = experts.humming_configs[name]
            if actual.to_dict() != expected.to_dict():
                self.compatible = False
                self.reason += f"{name} config differs: {actual.to_dict()}; "
        for prefix in ("w1", "w2"):
            for field in ("zp", "bias", "input_scale", "input_scale_2"):
                if getattr(q, prefix + "_" + field) is not None:
                    self.compatible = False
                    self.reason += prefix + "_" + field + "; "
            if getattr(q, prefix + "_hadamard_block_size") not in (None, 0, 1):
                self.compatible = False
                self.reason += prefix + " Hadamard; "
        for field in ("g1_alphas", "g2_alphas"):
            if getattr(q, field) is not None:
                self.compatible = False
                self.reason += field + "; "
        if experts.activation_config.clamp_limit != 10.0:
            self.compatible = False
            self.reason += "activation clamp; "
        self.identity = None
        self.session: HummingMegaMoESession | None = None

    def validate_loaded(self, w1, w2, expert_map, rank):
        q = self.experts.quant_config
        device = torch.device("cuda", torch.accelerator.current_device_index())
        layouts = []
        for weight, scale, n, k in (
            (w1, q.w1_scale, 4608, 5120),
            (w2, q.w2_scale, 5120, 2304),
        ):
            for tensor, shape in (
                (weight, (self.local_experts, k // 32, n * 4)),
                (scale, (self.local_experts, k // 64, n // 2)),
            ):
                stride = (shape[1] * shape[2], shape[2], 1)
                assert tensor.shape == shape and tensor.stride() == stride
                assert tensor.dtype == torch.int32 and tensor.device == device
                assert tensor.is_contiguous()
                layouts.append((tuple(shape), stride, str(tensor.dtype)))
        expected = torch.full((self.num_experts,), -1, dtype=torch.int32, device=device)
        first = rank * self.local_experts
        expected[first : first + self.local_experts] = torch.arange(
            self.local_experts, dtype=torch.int32, device=device
        )
        assert expert_map is not None and expert_map.device == device
        assert torch.equal(expert_map.to(torch.int32), expected)
        self.identity = (w1.data_ptr(), w2.data_ptr())
        return layouts

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        ids,
        weights,
        activation,
        global_experts,
        expert_map,
        weight_on_input,
        shared_callback,
    ):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.v1.worker.ubatching import dbo_enabled

        scope = _scope.get()
        if scope is None or self.session is None:
            return False
        assert self.session is scope.session
        assert not dbo_enabled() and not weight_on_input
        assert activation == MoEActivation.SILU and global_experts == self.num_experts
        assert hidden_states.dtype == output.dtype == torch.bfloat16
        assert hidden_states.shape == (scope.rows, 5120)
        assert ids.shape == weights.shape == (scope.rows, 6)
        assert weights.dtype == torch.float32 and weights.is_contiguous()
        q = self.experts.quant_config
        assert (w1.data_ptr(), w2.data_ptr()) == self.identity
        s = self.session
        if getattr(s, "backend", None) == "iaas-mega-moe":
            assert not s.shared_expert, "shared layer must enter the fused graph path"
            s.apply(self, scope, output, hidden_states, w1, ids, weights)
            shared_callback()
            return True
        b = s.views(scope.rows)
        receive_rows = s.world_size * scope.rows
        data, scales, secondary = self.experts.process_input("w13", hidden_states, None)
        assert secondary is None and data.dtype == torch.float8_e4m3fn
        assert scales.dtype == torch.int32 and scales.shape == (scope.rows, 40)
        assert data.shape == hidden_states.shape and data.is_contiguous()
        assert (
            scales.is_contiguous()
            and data.device == scales.device == hidden_states.device
        )
        s.dispatch(b, data, scales, ids.to(torch.int32).contiguous(), weights, w1)
        ptr = lambda tensor: PTR(tensor.data_ptr())
        layout = (b["sorted"], b["experts"], b["padded"])
        s.layout.launch(
            [
                ptr(b["ids"]),
                ptr(b["psum"]),
                ptr(b["live"]),
                *(ptr(value) for value in layout),
                ptr(b["w13_locks"]),
                U32(s.rank),
                U32(receive_rows),
            ],
            1,
            shared=layout_shared(s.world_size, receive_rows, s.local_experts),
        )
        s.w13.launch(
            [
                ptr(b["recv"]),
                ptr(w1),
                ptr(b["scratch"]),
                ptr(b["scales"]),
                PTR(0),
                ptr(q.w1_scale),
                PTR(0),
                ptr(b["act"]),
                ptr(b["act_scales"]),
                *(ptr(value) for value in layout),
                PTR(0),
                PTR(0),
                ptr(b["w13_locks"]),
                U32(receive_rows),
                U32(6),
                ctypes.c_bool(False),
            ],
            s.assets.gemm_grid,
            threads=s.assets.gemm_threads,
        )
        s.w2.launch(
            [
                ptr(b["act"]),
                ptr(w2),
                ptr(b["c2"]),
                ptr(b["act_scales"]),
                PTR(0),
                ptr(q.w2_scale),
                PTR(0),
                PTR(0),
                PTR(0),
                *(ptr(value) for value in layout),
                PTR(0),
                PTR(0),
                ptr(b["w2_locks"]),
                U32(receive_rows * 6),
                U32(1),
                ctypes.c_bool(False),
            ],
            s.assets.gemm_grid,
            threads=s.assets.gemm_threads,
        )
        event = s.combine(b, output)
        # Match modular_finalize's shared-expert order and device-side join.
        shared_callback()
        import deep_ep

        deep_ep.EventOverlap(event).current_stream_wait()
        scope.calls.append((int(s.w13.function), w1.data_ptr()))
        scope.w2_calls.append(int(s.w2.function))
        return True


def initialize_target(manager, model):
    """Common post-load boundary reached by every EP rank, including A/fallback."""
    # Match parallel_state's model-level EP-group creation condition. Dense
    # models retain stock even when the experiment flag is absent or enabled.
    model_config = manager.vllm_config.model_config
    if model_config is not None and not model_config.is_moe:
        return
    from vllm.distributed import get_ep_group
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    group = get_ep_group().device_group
    world_size = dist.get_world_size(group)
    from .tk300_iaas_mega_moe import (
        IAASMegaMoESession,
        _validate_shared_layers,
        panel_views,
        shared_enabled,
    )

    use_iaas = os.getenv("VLLM_TK300_IAAS_MEGA_MOE") == "1"
    report: dict[str, Any] = {
        "enabled": enabled(),
        "backend": "iaas" if use_iaas else "humming",
        "ep32_variant": os.getenv("VLLM_TK300_HUMMING_EP32", ""),
        "errors": [],
        "inventory": [],
        "capacity": None,
    }
    placement = (
        {"host": socket.gethostname(), "domain": None} if world_size == 32 else None
    )
    helpers = []
    assets = None
    session = None
    existing = _sessions.get(id(group))
    try:
        if enabled():
            eplb = manager.vllm_config.parallel_config.enable_eplb
            redundant32 = eplb and world_size == 32
            local_experts = 13 if redundant32 else HOST_LOCAL_EXPERTS[world_size]
            physical_experts = world_size * local_experts
            report["geometry"] = (
                world_size,
                physical_experts,
                local_experts,
                bool(eplb),
            )
            cap_limit = source_row_limit(world_size)
            capacity_setting = setting("MAX_SOURCE_ROWS", str(cap_limit))
            assert capacity_setting is not None
            capacity = int(capacity_setting)
            report["capacity"] = capacity
            assert 0 < capacity <= cap_limit, (capacity, cap_limit)
            assert manager.vllm_config.lora_config is None, "LoRA managers stay stock"
            assert manager.ubatch_runner is None, "DBO managers stay stock"
            assert manager.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
            if use_iaas:
                assert world_size == 32 and physical_experts in (384, 416)
                if shared_enabled():
                    shared_layers = _validate_shared_layers(model, physical_experts, 6)
                    assert len(shared_layers) == 40
            layers = [
                (name, layer)
                for name, layer in model.named_modules()
                if isinstance(layer, RoutedExperts)
            ]
            assert len(layers) == 40, (
                f"Expected 40 main routed layers, got {len(layers)}"
            )
            for name, layer in layers:
                from vllm.model_executor.layers.fused_moe.modular_kernel import (
                    FusedMoEKernelModularImpl,
                )

                kernel = layer.quant_method.moe_kernel
                assert kernel is not None, f"{name}: no MoE kernel"
                impl = kernel.impl
                assert isinstance(impl, FusedMoEKernelModularImpl), (
                    f"{name}: requires modular Humming experts"
                )
                helper = impl.humming_mega_moe_helper
                assert helper is not None, f"{name}: unsupported backend/PF"
                assert helper.compatible, f"{name}: {helper.reason}"
                assert (helper.num_experts, helper.local_experts) == (
                    physical_experts,
                    local_experts,
                )
                assert helper.pf.buffer.group is group
                assert layer.activation == MoEActivation.SILU
                assert not layer.apply_router_weight_on_input
                assert (layer.global_num_experts, layer.local_num_experts) == (
                    physical_experts,
                    local_experts,
                )
                layouts = helper.validate_loaded(
                    layer.w13_weight,
                    layer.w2_weight,
                    layer.expert_map,
                    helper.pf.buffer.rank,
                )
                if use_iaas:
                    helper.iaas_panels = panel_views(layer)
                report["inventory"].append((name, layouts))
                helpers.append(helper)
            if placement is not None:
                placement["domain"] = physical_domain(helpers[0].pf.buffer)
                if placement["domain"] != (2, 16):
                    raise ValueError(
                        f"humming-mega-moe requires 2xLSA16, got {placement['domain']}"
                    )
            if use_iaas:
                inventory = tuple(helper.identity for helper in helpers)
                if existing is None:
                    session = IAASMegaMoESession(
                        helpers[0].pf.buffer, capacity, physical_experts, inventory,
                        shared_expert=shared_enabled(),
                    )
                else:
                    assert (
                        isinstance(existing, IAASMegaMoESession)
                        and existing.max_rows == capacity
                        and existing.inventory == inventory
                        and not existing.destroyed
                    )
                    session = existing
                report["reuse"] = existing is not None
            else:
                asset_path = setting("ASSETS")
                if not asset_path:
                    raise ValueError("TK300_HUMMING_MEGA_MOE_ASSETS is required")
                root = Path(asset_path)
                inventory = tuple(helper.identity for helper in helpers)
                report["reuse"] = existing is not None
                if existing is not None:
                    assert not existing.destroyed and existing.max_rows == capacity
                    assert existing.root == root and existing.inventory == inventory
                    assert existing.num_experts == physical_experts
                    assets = existing.assets
                    session = existing
                else:
                    assets = HummingMegaMoEAssets(
                        root, capacity, world_size, local_experts
                    )
                    session = HummingMegaMoESession(
                        helpers[0].pf.buffer, capacity, assets
                    )
                    session.inventory = inventory
                    session.reserve()
                report["assets"] = assets.pins
                report["abi"] = {
                    "bf16_combine": assets.bf16,
                    "torch": str(torch.__version__),
                    "cuda": torch.version.cuda,
                    "sm": torch.cuda.get_device_capability(),
                    "native": assets.native.NATIVE_SIDECAR,
                    "w13": assets.w13.resources,
                    "w2": assets.w2.resources,
                    "topology": {
                        key: value
                        for key, value in os.environ.items()
                        if key.startswith(("DEEPEP_", "NCCL_"))
                    },
                }
    except Exception as error:
        report["errors"].append(f"{type(error).__name__}: {error}")
    gathered = [None] * world_size
    dist.all_gather_object(gathered, (report, placement), group=group)
    reports, placements = zip(*gathered)
    if not any(item["enabled"] for item in reports):
        return
    inconsistent = any(item["errors"] or item != report for item in reports)
    wrong_topology = world_size == 32 and not dep32_geometry_matches(placements)
    if inconsistent or wrong_topology:
        logger.warning(
            "humming-mega-moe target uniformly retains stock graphs: "
            "reports=%s, placement=%s",
            reports,
            placements,
        )
        if session is not None and session is not existing:
            session.destroy()
        return
    assert session is not None
    if session is not existing:
        session.start()
        _sessions[id(group)] = session
    for helper in helpers:
        helper.session = session
        helper.pf.buffer.humming_mega_moe_session = session
    manager.humming_mega_moe_session = session
    manager.humming_mega_moe_inventory = tuple(helper.identity for helper in helpers)
    manager.humming_mega_moe_replay_hits = 0
    manager.add_humming_mega_moe_candidates()
    logger.info(
        "%s target admitted: rank=%d main_layers=40 capacity=%d "
        "draft=stock physical=%d local=%d eplb=%s",
        getattr(session, "backend", "humming-mega-moe"),
        session.rank,
        session.max_rows,
        physical_experts,
        local_experts,
        eplb,
    )


def configure_graph(graph, scope):
    """Validate the GEMM nodes and configure the retained INT8 weight window."""
    if getattr(scope.session, "backend", None) == "iaas-mega-moe":
        assert Counter(scope.calls) == Counter((0, w1) for w1, _ in scope.inventory)
        graph.instantiate()
        logger.info(
            "iaas-mega-moe captured rows=%d layers=%d shared=%s",
            scope.rows, len(scope.inventory), scope.session.shared_expert,
        )
        return
    import cuda.bindings.driver as d

    expected = Counter(
        (int(scope.session.w13.function), identity[0]) for identity in scope.inventory
    )
    expected_w2 = Counter({int(scope.session.w2.function): len(scope.inventory)})
    assert Counter(scope.calls) == expected, (scope.calls, expected)
    assert Counter(scope.w2_calls) == expected_w2
    actual: Counter[tuple[int, int]] = Counter()
    actual_w2: Counter[int] = Counter()
    policy = d.CUkernelNodeAttrID.CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW
    w13_functions = {function for function, _ in expected}
    w2_functions = set(scope.w2_calls)
    assets = scope.session.assets

    def walk(raw):
        _, count = _ok(d.cuGraphGetNodes(raw))
        nodes, received = _ok(d.cuGraphGetNodes(raw, count))
        assert received == count
        for node in nodes:
            (kind,) = _ok(d.cuGraphNodeGetType(node))
            if kind == d.CUgraphNodeType.CU_GRAPH_NODE_TYPE_GRAPH:
                (child,) = _ok(d.cuGraphChildGraphNodeGetGraph(node))
                walk(child)
            elif kind == d.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
                (params,) = _ok(d.cuGraphKernelNodeGetParams(node))
                function = int(params.func)
                if function in w13_functions:
                    assert params.kernelParams and int(params.kernelParams)
                    argptrs = ctypes.cast(int(params.kernelParams), ctypes.POINTER(PTR))
                    assert argptrs[1]
                    weight = ctypes.cast(argptrs[1], ctypes.POINTER(PTR))[0]
                    key = (function, weight)
                    assert key in expected
                    assert params.gridDimX == assets.gemm_grid
                    assert params.blockDimX == assets.gemm_threads
                    actual[key] += 1
                    if assets.bf16:
                        (readback,) = _ok(d.cuGraphKernelNodeGetAttribute(node, policy))
                        assert readback.accessPolicyWindow.num_bytes == 0
                        continue
                    value = d.CUkernelNodeAttrValue()
                    value.accessPolicyWindow.base_ptr = weight
                    value.accessPolicyWindow.num_bytes = 60 << 20
                    value.accessPolicyWindow.hitRatio = 1.0
                    value.accessPolicyWindow.hitProp = (
                        d.CUaccessProperty.CU_ACCESS_PROPERTY_PERSISTING
                    )
                    value.accessPolicyWindow.missProp = (
                        d.CUaccessProperty.CU_ACCESS_PROPERTY_NORMAL
                    )
                    _ok(d.cuGraphKernelNodeSetAttribute(node, policy, value))
                    (readback,) = _ok(d.cuGraphKernelNodeGetAttribute(node, policy))
                    window = readback.accessPolicyWindow
                    assert (
                        int(window.base_ptr) == weight and window.num_bytes == 60 << 20
                    )
                    assert (
                        window.hitRatio == 1.0
                        and window.hitProp == value.accessPolicyWindow.hitProp
                    )
                    assert window.missProp == value.accessPolicyWindow.missProp
                else:
                    (readback,) = _ok(d.cuGraphKernelNodeGetAttribute(node, policy))
                    assert readback.accessPolicyWindow.num_bytes == 0
                    if function in w2_functions:
                        assert params.kernelParams and int(params.kernelParams)
                        assert params.gridDimX == assets.gemm_grid
                        assert params.blockDimX == assets.gemm_threads
                        actual_w2[function] += 1

    walk(d.CUgraph(graph.raw_cuda_graph()))
    assert actual == expected, (actual, expected)
    assert actual_w2 == expected_w2
    graph.instantiate()
    logger.info(
        "humming-mega-moe graph ready: rows=%d W13=%d W2=%d weights=%d prefix=%dMiB",
        scope.rows,
        sum(actual.values()),
        sum(actual_w2.values()),
        len(actual),
        0 if assets.bf16 else 60,
    )
