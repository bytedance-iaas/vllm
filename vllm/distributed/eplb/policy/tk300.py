# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP4/EP32 expert placement from a completed synchronous calibration window."""


def build_partition(counts, tiles, peak, steps, physical, network=1.0, max_copies=8):
    """Assign repeated experts across disjoint intervals of EP ranks.

    A slot with 2, 4, or 8 copies is placed once per half, quarter, or eighth of
    the EP domain. EP rank s always selects copy floor(s*copies/32). The stock
    inverse mapping enumerates copies sorted by increasing physical location.
    Maintain the redundant capacity and avoid layer-specific constants.
    """
    import heapq

    import numpy as np

    copies_per_rank = physical // 32
    layers, experts = counts.shape
    assert experts == 384 and physical % 32 == 0
    out = np.empty((layers, physical), dtype=np.int64)
    for layer in range(layers):
        tokens = (counts[layer] / steps).tolist()
        blocks = (tiles[layer] / steps).tolist()
        spikes = peak[layer].tolist()
        # Give an extra replica to the busiest unsplit subpopulation.
        # Only split hot experts again while a replica's expected rows
        # and small spike reserve exceed this share of the EP rank mean.
        # Any remaining capacity duplicates rarely activated experts. All
        # copies still serve disjoint domains under the same routing rule.
        extra = physical - experts
        threshold = sum(tokens) * 64 / (100.0 * 32)
        degrees = [1] * experts
        pool = [(-(tokens[i] + 0.03 * spikes[i]), i) for i in range(experts)]
        heapq.heapify(pool)
        while extra > 0:
            neg, e = heapq.heappop(pool)
            if -neg <= threshold:
                break
            old = degrees[e]
            if old > extra or old >= max_copies:
                continue
            degrees[e] = 2 * old
            extra -= old
            heapq.heappush(pool, (neg / 2, e))
        unused = physical - sum(degrees)
        cold = sorted(
            (i for i in range(experts) if degrees[i] == 1),
            key=lambda i: (counts[layer, i], spikes[i], i),
        )
        # The hot degrees are fixed. Concentrate surplus copies on the
        # least busy experts to reduce the chance that all resident slots
        # need to read weights in one step. All slots remain routable.
        fill = unused
        for e in cold:
            if not fill:
                break
            while degrees[e] <= fill and degrees[e] < min(max_copies, 8):
                fill -= degrees[e]
                degrees[e] *= 2
        assert fill == 0
        assert sum(degrees) == physical
        work = []
        for e, degree in enumerate(degrees):
            rows = tokens[e] / degree
            # Each active slot incurs a weight read. Additional 16-row tiles
            # divide approximately across copies. Penalize remote transfers.
            compute = min(1.0, blocks[e]) + max(0.0, blocks[e] - 1.0) / degree
            remote = rows * max(0.0, 1.0 - degree / 4)
            pressure = (
                compute + rows / 35 + spikes[e] / (220 * degree) + network * remote / 22
            )
            work.append((pressure, degree, rows, remote))
        load = [0.0] * 32
        owners: list[list[int]] = [[] for _ in range(32)]
        for e in sorted(range(experts), key=lambda j: (-degrees[j], -work[j][0], j)):
            pressure, degree, _, _ = work[e]
            width = 32 // degree
            for start in range(0, 32, width):
                choices = (
                    r
                    for r in range(start, start + width)
                    if len(owners[r]) < copies_per_rank
                )
                chosen = min(choices, key=lambda r: (load[r], len(owners[r]), r))
                owners[chosen].append(e)
                load[chosen] += pressure
        for rank, items in enumerate(owners):
            assert len(set(items)) == len(items) == copies_per_rank
            out[layer, rank * copies_per_rank : (rank + 1) * copies_per_rank] = items
    return out


def affinity_exchange(
    initial,
    coactivated,
    counts,
    tiles,
    peak,
    steps,
    history,
    cost_weight=5,
    arrival_weight=1,
    fabric_weight=2,
    sharing_weight=8,
    sweeps=3,
):
    """Optimize repeated destinations and pressure, preserving logical routing.

    Each copy of an expert with degree d serves the corresponding 1/d source
    domain. Moves may only stay inside that domain. Two copies that end up on
    one EP rank have nested domains. Their joint mass scales with 1/max(d1,d2).
    Do these calculations on integral counters from the completed warmup only.
    """
    import numpy as np

    world = 32
    layers, experts = counts.shape
    slots = initial.shape[1] // world
    li = np.arange(layers)[:, None]
    assert experts == 384 and initial.shape == (layers, world * slots)
    assert history.shape == (steps, layers, experts)
    layout = initial.copy().reshape(layers, world, slots)
    degree = np.zeros((layers, experts), np.int32)
    np.add.at(degree, (li, initial), 1)
    assert (degree > 0).all() and not np.any(degree & (degree - 1))
    counts = counts.astype(np.int64, copy=False)
    traffic = counts * 32 // degree
    off_host = traffic * np.maximum(0, 2 - degree) // 2
    off_group = traffic * np.maximum(0, 4 - degree) // 4
    remote = (off_host + off_group) // 2
    # Fractional active slots per step. Approximate the probability that
    # no source in the selected domain uses a replica, using an integer LUT.
    limit = int(peak.max())
    active = np.zeros_like(traffic)
    unit = 32 * steps
    for d in np.unique(degree):
        hist = history[:, degree == d]
        empty = 1 << 20
        used = np.zeros(limit + 1, dtype=np.int64)
        for i in range(1, limit + 1):
            empty = (empty * (int(d) - 1) + int(d) // 2) // int(d)
            used[i] = (32 * ((1 << 20) - empty) + (1 << 19)) >> 20
        active[degree == d] = used[hist].sum(0)
    # Cold experts placed together can leave another rank with all
    # active weights. Use the Bernoulli log moment per active slot,
    # log(1 + p * expm1(6)) / 6, rounded to integer units.
    # The input index is round(256*p) from measured startup counts.
    # fmt: off
    cost = np.array([
        0, 81, 121, 149, 169, 186, 200, 212, 223, 232, 240, 248, 255, 262, 268, 273,
        279, 284, 288, 293, 297, 301, 305, 308, 312, 315, 319, 322, 325, 328, 331, 333,
        336, 339, 341, 344, 346, 348, 350, 353, 355, 357, 359, 361, 363, 365, 366, 368,
        370, 372, 374, 375, 377, 378, 380, 382, 383, 385, 386, 387, 389, 390, 392, 393,
        394, 396, 397, 398, 399, 401, 402, 403, 404, 405, 407, 408, 409, 410, 411, 412,
        413, 414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428,
        429, 430, 430, 431, 432, 433, 434, 435, 435, 436, 437, 438, 439, 439, 440, 441,
        442, 442, 443, 444, 445, 445, 446, 447, 448, 448, 449, 450, 450, 451, 452, 452,
        453, 454, 454, 455, 456, 456, 457, 458, 458, 459, 459, 460, 461, 461, 462, 462,
        463, 464, 464, 465, 465, 466, 467, 467, 468, 468, 469, 469, 470, 470, 471, 471,
        472, 473, 473, 474, 474, 475, 475, 476, 476, 477, 477, 478, 478, 479, 479, 480,
        480, 481, 481, 482, 482, 483, 483, 483, 484, 484, 485, 485, 486, 486, 487, 487,
        488, 488, 488, 489, 489, 490, 490, 491, 491, 491, 492, 492, 493, 493, 494, 494,
        494, 495, 495, 496, 496, 496, 497, 497, 498, 498, 498, 499, 499, 499, 500, 500,
        501, 501, 501, 502, 502, 503, 503, 503, 504, 504, 504, 505, 505, 505, 506, 506,
        507, 507, 507, 508, 508, 508, 509, 509, 509, 510, 510, 510, 511, 511, 511, 512,
        512,
    ], dtype=np.int64)
    # fmt: on
    key = np.minimum(256, (256 * active + unit // 2) // unit)
    more = np.maximum(0, traffic - 24 * unit) // 32
    pressure = cost[key] * steps + more + traffic // 16 + remote // 32
    pairs = coactivated.astype(np.int32, copy=False)
    share = (pairs + pairs.swapaxes(1, 2)) * 32
    share //= np.maximum(degree[:, None, :], degree[:, :, None])

    def sum_load(w):
        return w[li, initial].reshape(layers, world, slots).sum(-1)

    load, arrivals, sends = (sum_load(v) for v in (pressure, traffic, remote))

    def bound(w, slack):
        return np.maximum(w.max(1), (w.sum(1) * slack) // (world * 100))[
            :, None, None, None
        ]

    cost_bound = bound(load, 109)
    row_bound = bound(arrivals, 127)
    send_bound = bound(sends, 144)
    offsets = np.arange(world // 2)[None, :]
    idx = li[:, :, None]
    pl = idx[:, :, :, None]
    changed = 0
    saved = 0
    for turn in range(sweeps * (world - 1)):
        a = (turn + offsets) % (world - 1)
        b = (turn - offsets) % (world - 1)
        b[0, 0] = world - 1
        left = layout[li, a]
        right = layout[li, b]

        def inside(x, a=a, b=b):
            d = degree[idx, x]
            return d * a[..., None] // world == d * b[..., None] // world

        allowed = inside(left)[..., :, None] & inside(right)[..., None, :]

        def edges(x, y):
            return share[pl, x[..., :, None], y[..., None, :]]

        cross = edges(left, right)
        g1 = cross.sum(-1) - edges(left, left).sum(-1)
        g2 = cross.sum(-2) - edges(right, right).sum(-1)
        gain = g1[..., :, None] + g2[..., None, :] - 2 * cross
        score = sharing_weight * gain

        def adjust(
            w,
            metric,
            cap,
            weight,
            scale,
            *,
            a=a,
            b=b,
            left=left,
            right=right,
            allowed=allowed,
            score=score,
        ):
            delta = w[idx, right][..., None, :] - w[idx, left][..., :, None]
            la = metric[li, a][..., None, None]
            lb = metric[li, b][..., None, None]
            allowed[:] &= (la + delta <= cap) & (lb - delta <= cap)
            # Half the change in the sum of squares. Compare work and rows
            # at separate scales, with a constant unit for each warmup step.
            penalty = weight * delta * (la - lb + delta)
            score[:] -= (penalty + unit * scale // 2) // (unit * scale)
            return delta

        dw = adjust(pressure, load, cost_bound, cost_weight, 16)
        dt = adjust(traffic, arrivals, row_bound, arrival_weight, 24)
        ds = adjust(remote, sends, send_bound, fabric_weight, 16)
        score = np.where(allowed, score, 0).reshape(layers, world // 2, -1)
        pick = score.argmax(-1)
        use = score.max(-1) > unit // 16
        j, k = pick // slots, pick % slots
        item = (li, offsets, j, k)
        saved += int(gain[item][use].sum())
        changed += int(use.sum())
        for metric, delta in ((load, dw), (arrivals, dt), (sends, ds)):
            inc = np.where(use, delta[item], 0)
            metric[li, a] += inc
            metric[li, b] -= inc
        x = layout[li, a, j]
        y = layout[li, b, k]
        layout[li, a, j] = np.where(use, y, x)
        layout[li, b, k] = np.where(use, x, y)
    final = layout.reshape(initial.shape)
    assert np.array_equal(np.sort(final, 1), np.sort(initial, 1))
    pos = np.arange(world * slots)[None, :] // slots
    key = final * world + degree[li, final] * pos // world
    assert (np.diff(np.sort(key, 1), axis=1) > 0).all()
    for metric, w in ((load, pressure), (arrivals, traffic), (sends, remote)):
        actual = w[li, final].reshape(layers, world, slots).sum(-1)
        assert np.array_equal(metric, actual)
    return final, changed, saved / 32
