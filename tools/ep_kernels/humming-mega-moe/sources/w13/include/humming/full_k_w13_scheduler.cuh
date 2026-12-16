#pragma once

#include <humming/scheduler.cuh>
#ifdef HUMMING_BALANCED_TILES
#include <balanced_tiles.cuh>
#endif

// Reuse the indexed row mapping and raster, but assign complete output tiles.
// The base constructor's private Stream-K intervals are never consumed.
template <class Ctx>
class FullKW13Scheduler : public Scheduler<Ctx> {
  using Base = Scheduler<Ctx>;
  static constexpr unsigned kNTiles = Ctx::ProblemShape::N / Ctx::BlockShape::N;
  static constexpr unsigned kKTiles = Ctx::ProblemShape::K / Ctx::BlockShape::K;
  unsigned next_tile, tile_count;
  unsigned stride = gridDim.x;

public:
  CUDA_INLINE FullKW13Scheduler(Ctx &ctx) : Base(ctx) {
    static_assert(Ctx::kIsIndexedGemm && Ctx::kUseStreamK);
    static_assert(!Ctx::kUseWarpSpec && Ctx::kNumThreads == Ctx::BlockShape::N);
    static_assert(Ctx::kMultiCastSizeA == 1 && Ctx::kMultiCastSizeB == 1);
    static_assert(Ctx::kUmmaCtaGroupSize == 1);
    static_assert(Ctx::kRasterGroupM <= 1);
    static_assert(Ctx::BlockShape::M == 16 && (kNTiles == 18 || kNTiles == 36) && kKTiles == 40);
    next_tile = blockIdx.x;
    tile_count = ctx.params.num_tokens_padded_ptr[0] / 16 * kNTiles;
#ifdef HUMMING_BALANCED_TILES
    stride = balanced_tile_stride(tile_count);
    if (next_tile >= stride) next_tile = tile_count;
#endif
  }

  CUDA_INLINE bool get_next_block() {
    if (next_tile >= tile_count) return false;
    Base::map_mn_block(next_tile, this->m_block_id, this->n_block_id);
    next_tile += stride;
    this->k_block_id = 0;
    this->slice_iters = kKTiles;
    this->slice_count = 1;
    this->slice_id = 0;
    this->locks_offset = 0;
    Base::fetch_moe_index_block();
    return true;
  }
};
