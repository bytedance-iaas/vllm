// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

// Use the actual padded tile count on each rank. Keep short grids wide and
// spread longer tails over the preceding waves without splitting K.
__device__ __forceinline__ unsigned balanced_tile_stride(unsigned tiles) {
  const unsigned grid = gridDim.x;
  if (tiles <= 2 * grid) return grid;
  const unsigned waves = (tiles + grid - 1) / grid;
  return max((grid * 3 + 3) / 4, (tiles + waves - 1) / waves);
}
