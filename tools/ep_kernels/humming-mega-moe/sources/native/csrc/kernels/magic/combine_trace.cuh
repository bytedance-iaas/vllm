#pragma once

#ifndef EP_MAGIC_COMBINE_DIAGNOSTIC
#define EP_MAGIC_COMBINE_DIAGNOSTIC 0
#endif

#if EP_MAGIC_COMBINE_DIAGNOSTIC
// Diagnostic only: 16 summary words, 24 words per peer, 2 per output token.
// Clocks are local GPU globaltimer nanoseconds. Put/signal clocks mean enqueue,
// never delivery. Only receiver copy completion is a payload arrival witness.
static constexpr unsigned kCombineTraceSummary = 16;
static constexpr unsigned kCombineTracePeer = 24;

__device__ __forceinline__ uint64_t combine_trace_now() {
    uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
    return value;
}

__device__ __forceinline__ void combine_trace_min(uint64_t* ptr, uint64_t value) {
    auto* address = reinterpret_cast<unsigned long long*>(ptr);
    unsigned long long old = atomicCAS(address, 0ull, value);
    while (old != 0 && old > value) {
        const auto observed = atomicCAS(address, old, value);
        if (observed == old) break;
        old = observed;
    }
}

__device__ __forceinline__ void combine_trace_max(uint64_t* ptr, uint64_t value) {
    atomicMax(reinterpret_cast<unsigned long long*>(ptr), static_cast<unsigned long long>(value));
}
#endif
