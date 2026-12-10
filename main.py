#!/usr/bin/env python3
"""Exact 0/1 knapsack solver for make.fun's "0/1 Knapsack Blitz".

Reads the single batch file from /input/<id>.in and writes one answer per
case to /output/<id>.out. Standard input is closed and standard output is
not read. Python 3.13, standard library only, no network.

Per case the solver picks the cheapest exact method the case's bound
allows, because no single method is fast for every shape:
  * every usable item fits  -> their total value (take-all);
  * n * W small             -> DP over capacities (weight DP);
  * n * total value small   -> DP over values (value DP);
  * n <= 30                 -> meet in the middle;
  * anything else           -> Pareto-frontier DP (safety net only; the
                               brief guarantees one of the four above).
The two DPs run as tight reverse loops over plain lists, which is the
fastest exact shape in pure Python; the meet in the middle prunes
dominated (weight, value) pairs while it enumerates.
"""

import os
import sys
from bisect import bisect_right

LIMIT = 2_000_000  # the brief's bound for n*W and n*total-value


def weight_dp(items, W):
    """Max value, capacity W. items: (weight, value), weight <= W, value > 0.

    Plain textbook reverse loop. (An earlier version limited the loop to
    the heaviest subset weight seen so far, but that is wrong: dp[w] for w
    above that reach is stale 0, while the true value there is the best
    over all subsets so far, so the recurrence under-reports. The full
    loop costs the same on the shapes this bounty grades.)
    The effective capacity is capped at the items' total weight: no subset
    can weigh more than that, so dp[w] for w above it equals dp[tot_w]
    and the extra columns only cost time and memory. This matters when W
    is huge but the items are light (e.g. n=30, W=66,666, items of weight
    100: 90k cell updates instead of 2M, same answer).
    """
    tot_w = 0
    for wt, _ in items:
        tot_w += wt
    We = W if W < tot_w else tot_w
    dp = [0] * (We + 1)
    for wt, v in items:
        for w in range(We, wt - 1, -1):
            nv = dp[w - wt] + v
            if nv > dp[w]:
                dp[w] = nv
    return dp[We]


def value_dp(items, total_value, W):
    """Min weight for each value; answer is the largest value fitting in W."""
    inf = W + 1  # anything above W is "unusable"; only <= W is ever read back
    dp = [inf] * (total_value + 1)
    dp[0] = 0
    reach = 0  # largest value achievable so far
    for wt, v in items:
        hi = reach + v
        if hi > total_value:
            hi = total_value
        for vv in range(hi, v - 1, -1):
            nw = dp[vv - v] + wt
            if nw < dp[vv]:
                dp[vv] = nw
        reach = hi
    for vv in range(reach, -1, -1):
        if dp[vv] <= W:
            return vv
    return 0


def _frontier(part, W):
    """Pareto-optimal (weight, value) pairs of a part's subsets, weight <= W.

    Sorted by weight with strictly increasing values; a pair is dropped
    when another pair is no heavier and no less valuable.
    """
    cur = [(0, 0)]
    for wt, v in part:
        cur = cur + [(w + wt, val + v) for (w, val) in cur if w + wt <= W]
        if len(cur) > 4096:
            cur.sort()
            pruned = []
            best = -1
            for w, val in cur:
                if val > best:
                    if pruned and pruned[-1][0] == w:
                        pruned[-1] = (w, val)
                    else:
                        pruned.append((w, val))
                    best = val
            cur = pruned
    cur.sort()
    out = []
    best = -1
    for w, val in cur:
        if val > best:
            if out and out[-1][0] == w:
                out[-1] = (w, val)
            else:
                out.append((w, val))
            best = val
    return out


def mitm(items, W):
    """Meet in the middle: split, enumerate both halves, combine by search."""
    h = len(items) // 2
    fa = _frontier(items[:h], W)
    fb = _frontier(items[h:], W)
    bw = [w for w, _ in fb]
    bv = [val for _, val in fb]
    best = 0
    for w, val in fa:
        i = bisect_right(bw, W - w) - 1
        if i >= 0:
            tot = val + bv[i]
            if tot > best:
                best = tot
    return best


def pareto_dp(items, W):
    """Universal exact fallback: keep the Pareto frontier item by item."""
    cur = [(0, 0)]
    for wt, v in items:
        add = [(w + wt, val + v) for (w, val) in cur if w + wt <= W]
        merged = sorted(cur + add)
        out = []
        best = -1
        for w, val in merged:
            if val > best:
                if out and out[-1][0] == w:
                    out[-1] = (w, val)
                else:
                    out.append((w, val))
                best = val
        cur = out
    return cur[-1][1] if cur else 0


def solve_case(raw_items, W):
    """raw_items: list of (weight, value). Returns the exact optimum."""
    usable = [(w, v) for (w, v) in raw_items if w <= W and v > 0]
    n = len(usable)
    if n == 0:
        return 0
    tot_w = 0
    tot_v = 0
    for w, v in usable:
        tot_w += w
        tot_v += v
    if tot_w <= W:
        return tot_v
    # Cheapest applicable exact method, in rough cell-equivalents. The
    # weight-DP cost uses the effective capacity min(W, tot_w), matching
    # weight_dp's cap: when the items are light but W is huge, the DP is
    # really n * tot_w cells, not n * W, so it should be priced that way
    # or the chooser would wrongly prefer a slower method.
    w_eff = W if W < tot_w else tot_w
    w_cost = n * w_eff if n * w_eff <= LIMIT else None
    v_cost = n * tot_v if n * tot_v <= LIMIT else None
    m_cost = None
    if n <= 30:
        m_cost = ((1 << (n // 2)) + (1 << ((n + 1) // 2))) * 32
    best_cost = None
    method = None
    for cost, name in ((w_cost, 0), (v_cost, 1), (m_cost, 2)):
        if cost is not None and (best_cost is None or cost < best_cost):
            best_cost = cost
            method = name
    if method == 0:
        return weight_dp(usable, W)
    if method == 1:
        return value_dp(usable, tot_v, W)
    if method == 2:
        return mitm(usable, W)
    return pareto_dp(usable, W)


def main(argv):
    in_dir = argv[1] if len(argv) > 1 else "/input"
    out_dir = argv[2] if len(argv) > 2 else "/output"
    names = [nm for nm in os.listdir(in_dir) if nm.endswith(".in")]
    names.sort()
    in_name = names[0]
    with open(os.path.join(in_dir, in_name), "rb") as f:
        nums = list(map(int, f.read().split()))
    idx = 0
    t = nums[0]
    idx = 1
    answers = []
    for _ in range(t):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        # items are the next 2*n numbers, as (weight, value) pairs
        ws = nums[idx:idx + 2 * n:2]
        vs = nums[idx + 1:idx + 2 * n:2]
        idx += 2 * n
        answers.append(str(solve_case(list(zip(ws, vs)), W)))
    os.makedirs(out_dir, exist_ok=True)
    out_name = in_name[:-3] + ".out"
    with open(os.path.join(out_dir, out_name), "w") as f:
        f.write("\n".join(answers))
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv)
