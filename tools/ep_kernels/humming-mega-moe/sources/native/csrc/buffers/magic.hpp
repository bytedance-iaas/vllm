#pragma once

#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include "../comm/stream.hpp"
#include "../kernels/magic/runtime.hpp"
#include "../utils/event.hpp"
#include "../utils/system.hpp"

namespace deep_ep::magic {

class MagicBuffer {
    Runtime runtime;
    at::cuda::CUDAStream comm_stream;
    const bool avoid_record_stream;
    const unsigned sidecar_world;
#if EP_MAGIC_COMBINE_DIAGNOSTIC
    std::optional<torch::Tensor> combine_trace;
#endif

    at::cuda::CUDAStream stream_control_prologue(int device) const {
        TORCH_CHECK(device == comm_stream.device_index(), "input tensor must be on the same CUDA device as MagicBuffer");
        const auto compute_stream = at::cuda::getCurrentCUDAStream(device);
        comm::stream_wait(comm_stream, compute_stream);
        return compute_stream;
    }

    std::optional<EventHandle> stream_control_epilogue(const at::cuda::CUDAStream& compute_stream,
                                                       const std::vector<std::optional<torch::Tensor>>& tensors,
                                                       bool async_with_compute_stream) const {
        auto event = EventHandle(comm_stream);
        if (async_with_compute_stream) {
            if (avoid_record_stream) {
                event.tensors_to_record = tensors;
            } else {
                for (const auto& tensor : tensors)
                    if (tensor.has_value()) {
                        tensor->record_stream(compute_stream);
                        tensor->record_stream(comm_stream);
                    }
            }
            return event;
        }
        comm::stream_wait(compute_stream, event);
        return std::nullopt;
    }

public:
    MagicBuffer(unsigned rank, unsigned world_size, int64_t nccl_comm_ptr, unsigned max_tokens_per_rank, size_t workspace_size)
        : runtime(rank, world_size, nccl_comm_ptr, max_tokens_per_rank, workspace_size),
          comm_stream(at::cuda::getStreamFromPool(true)),
          avoid_record_stream(get_env<int>("EP_AVOID_RECORD_STREAM", 0) != 0),
          sidecar_world(world_size) {}

    void destroy() { runtime.destroy(); }

#if EP_MAGIC_COMBINE_PREFIX
    void prepare_combine_prefix(const torch::Tensor& x, const torch::Tensor& ready,
                                 const std::optional<torch::Tensor>& trace,
                                 const std::optional<torch::Tensor>& snapshot,
                                 uint64_t lsa_peer_mask = 0) {
        for (const auto& t : {x, ready})
            TORCH_CHECK(t.is_cuda() && t.get_device() == comm_stream.device_index() && t.is_contiguous());
        TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16);
        TORCH_CHECK(ready.scalar_type() == torch::kInt32 && ready.numel() == x.size(0));
        TORCH_CHECK(trace.has_value() == snapshot.has_value());
        if (trace) {
            TORCH_CHECK(trace->is_cuda() && trace->get_device() == x.get_device() && trace->is_contiguous()
                        && trace->scalar_type() == torch::kInt64 && trace->numel() == sidecar_world * 12);
            const auto layout = runtime.sidecar_combine_layout(x.size(1));
            TORCH_CHECK(snapshot->is_cuda() && snapshot->get_device() == x.get_device()
                        && snapshot->is_contiguous() && snapshot->scalar_type() == torch::kUInt8
                        && snapshot->numel() >= sidecar_world * layout[2] * layout[0]);
        }
        runtime.prepare_combine_prefix(x.data_ptr(), reinterpret_cast<unsigned*>(ready.data_ptr<int32_t>()),
            x.size(1) * x.element_size(), trace ? reinterpret_cast<uint64_t*>(trace->data_ptr<int64_t>()) : nullptr,
            snapshot ? snapshot->data_ptr() : nullptr, at::cuda::getCurrentCUDAStream(x.get_device()).stream(),
            lsa_peer_mask);
    }
    std::vector<uint64_t> combine_prefix_state() { return runtime.combine_prefix_state(); }
    void launch_combine_prefix(uint64_t budget_ns, unsigned ctas, bool observe) {
        runtime.launch_combine_prefix(budget_ns, ctas,
            at::cuda::getCurrentCUDAStream(comm_stream.device_index()).stream(), observe);
    }
#if EP_MAGIC_COMBINE_PREFIX_W2_CUTOFF
    void set_combine_prefix_w2_cutoff(const torch::Tensor& done, const torch::Tensor& padded) {
        for (const auto& t : {done, padded})
            TORCH_CHECK(t.is_cuda() && t.get_device() == comm_stream.device_index() && t.is_contiguous()
                        && t.scalar_type() == torch::kInt32, "W2 cutoff requires contiguous CUDA int32");
        TORCH_CHECK(done.dim() == 1 && done.numel() > 0 && done.numel() <= UINT32_MAX
                    && padded.numel() == 1, "invalid W2 cutoff bounds");
        runtime.set_combine_prefix_w2_cutoff(reinterpret_cast<unsigned*>(done.data_ptr<int32_t>()),
                                            padded.data_ptr<int32_t>(), done.numel());
    }
#endif
#endif

#if EP_MAGIC_COMBINE_DIAGNOSTIC
    void copy_combine_metadata(const torch::Tensor& out) {
        TORCH_CHECK(out.is_cuda() && out.get_device() == comm_stream.device_index()
                    && out.is_contiguous() && out.scalar_type() == torch::kInt32);
        runtime.copy_combine_metadata(reinterpret_cast<unsigned*>(out.data_ptr<int32_t>()),
                                     out.numel(), at::cuda::getCurrentCUDAStream(out.get_device()).stream());
    }
    void set_combine_trace(const std::optional<torch::Tensor>& trace) {
        if (trace) {
            TORCH_CHECK(trace->is_cuda() && trace->get_device() == comm_stream.device_index()
                        && trace->is_contiguous() && trace->scalar_type() == torch::kInt64,
                        "combine trace must be contiguous CUDA int64 on the buffer device");
        }
        runtime.set_combine_trace(trace ? reinterpret_cast<uint64_t*>(trace->data_ptr<int64_t>()) : nullptr,
                                  trace ? trace->numel() : 0);
        combine_trace = trace;
    }
#endif
#if EP_MAGIC_NATIVE_SIDECAR
    void set_sidecar_epoch(const torch::Tensor& epoch) {
        TORCH_CHECK(epoch.is_cuda() && epoch.get_device() == comm_stream.device_index()
                    && epoch.is_contiguous() && epoch.scalar_type() == torch::kInt32
                    && epoch.numel() == 2, "epoch must be CUDA int32[2] on the buffer device");
        runtime.set_sidecar_epoch(reinterpret_cast<unsigned*>(epoch.data_ptr<int32_t>()));
    }
    std::vector<int> sidecar_resources(unsigned token_bytes, unsigned scale_bytes, unsigned topk) {
        return runtime.sidecar_resources(token_bytes, scale_bytes, topk);
    }
    std::vector<unsigned> sidecar_peer_layout() {
        return runtime.sidecar_peer_layout();
    }
    std::vector<unsigned> sidecar_combine_layout(unsigned hidden_size) {
        return runtime.sidecar_combine_layout(hidden_size);
    }
    void set_sidecar(const torch::Tensor& rows, const torch::Tensor& experts,
                     const torch::Tensor& counts, const torch::Tensor& expected,
                     const torch::Tensor& required, const torch::Tensor& ready,
                     const torch::Tensor& published, const torch::Tensor& prefix,
                     const torch::Tensor& clock, unsigned capacity,
                     int delay_source, int delay_peer, uint64_t delay_ns) {
        const unsigned blocks = experts.numel();
        const int device = comm_stream.device_index();
        for (const auto& tensor : {rows, experts, counts, expected, required, ready, published, prefix, clock})
            TORCH_CHECK(tensor.is_cuda() && tensor.get_device() == device && tensor.is_contiguous(),
                        "sidecar outputs must be contiguous on the MagicBuffer device");
        for (const auto& tensor : {rows, experts, counts, expected, required, ready, published, prefix})
            TORCH_CHECK(tensor.scalar_type() == torch::kInt32, "sidecar index/control dtype must be int32");
        TORCH_CHECK(clock.scalar_type() == torch::kInt64 && clock.numel() >= blocks + 4 + sidecar_world);
        TORCH_CHECK(rows.numel() >= blocks * 16 && expected.numel() >= blocks && counts.numel() >= 256);
        TORCH_CHECK(published.numel() >= blocks + 1 && ready.numel() >= blocks);
        TORCH_CHECK(prefix.numel() >= sidecar_world && required.numel() >= blocks * sidecar_world);
        runtime.set_sidecar({rows.data_ptr<int32_t>(), experts.data_ptr<int32_t>(), counts.data_ptr<int32_t>(),
            expected.data_ptr<int32_t>(), required.data_ptr<int32_t>(),
            reinterpret_cast<unsigned*>(ready.data_ptr<int32_t>()),
            reinterpret_cast<unsigned*>(published.data_ptr<int32_t>()),
            reinterpret_cast<unsigned*>(prefix.data_ptr<int32_t>()),
            reinterpret_cast<uint64_t*>(clock.data_ptr<int64_t>()), capacity, blocks,
            delay_source, delay_peer, delay_ns});
    }
#endif

    std::optional<EventHandle> dispatch(const torch::Tensor& x,
                                        const std::optional<torch::Tensor>& x_scale,
                                        const torch::Tensor& topk_ids,
                                        const torch::Tensor& topk_weights,
                                        const torch::Tensor& recv_x,
                                        const std::optional<torch::Tensor>& recv_x_scale,
                                        const torch::Tensor& recv_topk_ids,
                                        const torch::Tensor& recv_topk_weights,
                                        unsigned num_local_experts,
                                        bool async_with_compute_stream,
                                        const std::optional<torch::Tensor>& psum_recv_per_rank) {
        TORCH_CHECK(!x_scale || x_scale->dim() == 2, "x_scale must be a 2D tensor");
        TORCH_CHECK(x.dim() == 2 && topk_ids.dim() == 2 && topk_weights.dim() == 2, "x, topk_ids and topk_weights must be 2D tensors");
        const auto recv_capacity = recv_x.size(0);
        const auto num_tokens = x.size(0);
        const auto topk = topk_ids.size(1);
        const auto token_bytes = x.size(1) * x.element_size();
        const auto scale_bytes = x_scale ? x_scale->size(1) * x_scale->element_size() : 0;
        TORCH_CHECK(topk <= 32, "topk must be <= 32");
        const DispatchArgs args{
            x.data_ptr(),
            x_scale ? x_scale->data_ptr() : nullptr,
            topk_ids.data_ptr<int32_t>(),
            topk_weights.data_ptr<float>(),
            recv_x.data_ptr(),
            recv_x_scale ? recv_x_scale->data_ptr() : nullptr,
            recv_topk_ids.data_ptr<int32_t>(),
            recv_topk_weights.data_ptr<float>(),
            psum_recv_per_rank ? psum_recv_per_rank->data_ptr<int32_t>() : nullptr,
            static_cast<unsigned>(num_tokens),
            static_cast<unsigned>(recv_capacity),
            static_cast<unsigned>(topk),
            static_cast<unsigned>(token_bytes),
            static_cast<unsigned>(scale_bytes),
            num_local_experts,
        };
        const auto compute_stream = stream_control_prologue(x.get_device());
        runtime.dispatch(args, comm_stream.stream());
        return stream_control_epilogue(compute_stream,
                                       {x,
                                        x_scale,
                                        topk_ids,
                                        topk_weights,
                                        recv_x,
                                        recv_x_scale,
                                        recv_topk_ids,
                                        recv_topk_weights,
                                        psum_recv_per_rank},
                                       async_with_compute_stream);
    }

    std::optional<EventHandle> combine(const torch::Tensor& x,
                                       const torch::Tensor& out,
                                       bool async_with_compute_stream,
                                       unsigned combine_num_sf_packs) {
        TORCH_CHECK(x.dim() == 2 && out.dim() == 2, "x and out must be 2D tensors");
        const bool is_quantized_combine = combine_num_sf_packs != 0;
        TORCH_CHECK(x.scalar_type() == (is_quantized_combine ? torch::kUInt8 : torch::kBFloat16),
                    "x must have dtype uint8 for quantized combine or bfloat16 otherwise");
        TORCH_CHECK(out.scalar_type() == torch::kBFloat16, "out must have dtype bfloat16");
        const auto recv_capacity = x.size(0);
        const auto num_tokens = out.size(0);
        const CombineArgs args{
            x.data_ptr(),
            out.data_ptr(),
            static_cast<unsigned>(num_tokens),
            static_cast<unsigned>(recv_capacity),
            static_cast<unsigned>(out.size(1)),
            static_cast<unsigned>(x.size(1) * x.element_size()),
            combine_num_sf_packs,
        };
        const auto compute_stream = stream_control_prologue(x.get_device());
        runtime.combine(args, comm_stream.stream());
        return stream_control_epilogue(compute_stream, {x, out}, async_with_compute_stream);
    }
};

static void register_apis(pybind11::module_& m) {
    m.attr("NATIVE_SIDECAR") = EP_MAGIC_NATIVE_SIDECAR;
    m.attr("COMBINE_DIAGNOSTIC") = EP_MAGIC_COMBINE_DIAGNOSTIC;
    m.attr("COMBINE_PREFIX") = EP_MAGIC_COMBINE_PREFIX;
    m.attr("COMBINE_PREFIX_DEFER_FLUSH") = EP_MAGIC_COMBINE_PREFIX_DEFER_FLUSH;
    m.attr("COMBINE_PREFIX_W2_CUTOFF") = EP_MAGIC_COMBINE_PREFIX_W2_CUTOFF;
    m.attr("COMBINE_PREFIX_BULK_CUTOFF") = EP_MAGIC_COMBINE_PREFIX_BULK_CUTOFF;
    m.attr("COMBINE_PREFIX_LSA") = EP_MAGIC_COMBINE_PREFIX_LSA;
    pybind11::class_<MagicBuffer>(m, "MagicBuffer", pybind11::module_local())
        .def(pybind11::init<unsigned, unsigned, int64_t, unsigned, size_t>(), pybind11::call_guard<pybind11::gil_scoped_release>())
#if EP_MAGIC_COMBINE_DIAGNOSTIC
        .def("set_combine_trace", &MagicBuffer::set_combine_trace, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("copy_combine_metadata", &MagicBuffer::copy_combine_metadata, pybind11::call_guard<pybind11::gil_scoped_release>())
#endif
#if EP_MAGIC_COMBINE_PREFIX
        .def("prepare_combine_prefix", &MagicBuffer::prepare_combine_prefix,
             pybind11::arg("x"), pybind11::arg("ready"), pybind11::arg("trace"),
             pybind11::arg("snapshot"), pybind11::arg("lsa_peer_mask") = uint64_t{0},
             pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("combine_prefix_state", &MagicBuffer::combine_prefix_state,
             pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("launch_combine_prefix", &MagicBuffer::launch_combine_prefix, pybind11::call_guard<pybind11::gil_scoped_release>())
#if EP_MAGIC_COMBINE_PREFIX_W2_CUTOFF
        .def("set_combine_prefix_w2_cutoff", &MagicBuffer::set_combine_prefix_w2_cutoff, pybind11::call_guard<pybind11::gil_scoped_release>())
#endif
#endif
#if EP_MAGIC_NATIVE_SIDECAR
        .def("set_sidecar", &MagicBuffer::set_sidecar, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("set_sidecar_epoch", &MagicBuffer::set_sidecar_epoch, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("sidecar_resources", &MagicBuffer::sidecar_resources, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("sidecar_peer_layout", &MagicBuffer::sidecar_peer_layout, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("sidecar_combine_layout", &MagicBuffer::sidecar_combine_layout, pybind11::call_guard<pybind11::gil_scoped_release>())
#endif
        .def("destroy", &MagicBuffer::destroy, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("dispatch", &MagicBuffer::dispatch, pybind11::call_guard<pybind11::gil_scoped_release>())
        .def("combine", &MagicBuffer::combine, pybind11::call_guard<pybind11::gil_scoped_release>());
}

}
