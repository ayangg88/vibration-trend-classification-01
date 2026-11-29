"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (keys timestamps,
values), writes one JSON line per .out file in MAKEFUN_OUTPUT_DIR with
{"label": ..., "onset_time": ...}.  Python 3.13 stdlib only, deterministic.

Method (all in log space, natural log of the amplitudes):
  1. floor/active split: the largest gap in sorted log-values separates the
     low inactive (floor) cluster from the active readings.  A split is only
     trusted as floor when the low cluster is interleaved in time with the
     active readings, drifts, or the active tail is too short to be a
     confirmed step; otherwise it is a genuine step and no floor is cut.
  2. rules A/B (fewer than 15 active readings, or active span < 14 days)
     take precedence and give insufficient_data.
  3. isolated glitches (far from the medians on both sides) are dropped
     for change detection but keep counting for rules A/B.
  4. change-point scan: mean levels of adjacent windows at two scales,
     verified by a shift of the dominant level AND of the top level (a
     real change moves both; a drifting mix of recurring operating
     levels moves only the dominant level) with the low level required
     to move too when it is informative on both sides, plus the
     confirmation counts/spans.  A short spike is verified separately:
     its peak must clear the highest level seen at least 7 days before
     the split while the late post window is back near the pre level.
  5. the change is then typed from the post-onset trajectory: recovered
     (spike), still rising (sustained rise) or flat (step).  A brief
     decaying elevation is a restart transient, not a spike.
  6. rule C: a clear new departure confined to the last 2-5 active
     readings, too short to confirm, gives insufficient_data.
"""
import json
import math
import os
from bisect import bisect_left

GAP = 0.8          # log gap that can separate the floor cluster
GLITCH = 1.0       # log distance from both neighbours that marks a glitch


def med(a):
    s = sorted(a)
    n = len(s)
    if not n:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def _top2(vals):
    """Median of the highest cluster with at least 2 readings: a peak
    needs more than one reading to be a level, not a lone glitch or a
    single cycle crest.  Falls back to the top cluster when no cluster
    has 2 readings."""
    s = sorted(vals)
    cl = [[s[0]]]
    for v in s[1:]:
        if v - cl[-1][-1] > 0.4:
            cl.append([v])
        else:
            cl[-1].append(v)
    for c in reversed(cl):
        if len(c) >= 2:
            return med(c)
    return med(cl[-1])


def _levels(vals):
    """(dominant level, low level or None) of a window of log-values.

    Values are split into clusters at gaps > 0.4 log.  The dominant level
    is the median of the largest cluster (the mode); the low level is the
    median of the lowest cluster, but only when that cluster has at least
    3 readings -- a couple of isolated dips do not count as a level, so
    the low level is then uninformative (None).  For a unimodal window
    both are the median.  A change in the mix of recurring operating
    levels moves the median but not these two levels; a real change moves
    both (or the low level is absent from one side)."""
    s = sorted(vals)
    cl = [[s[0]]]
    for v in s[1:]:
        if v - cl[-1][-1] > 0.4:
            cl.append([v])
        else:
            cl[-1].append(v)
    dom = med(max(cl, key=len))
    low = med(cl[0]) if len(cl[0]) >= 3 else None
    return dom, low


def slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / sxx if sxx > 0 else 0.0


def _is_floor(t, y, cut, g):
    """Decide whether the low cluster below `cut` is inactive floor."""
    n = len(t)
    tl = [t[j] for j in range(n) if y[j] <= cut]
    tu = [t[j] for j in range(n) if y[j] > cut]
    span = (t[-1] - t[0]) or 1.0
    lo_l, hi_l = min(tl), max(tl)
    lo_u, hi_u = min(tu), max(tu)
    ov = (min(hi_l, hi_u) - max(lo_l, lo_u)) / span
    inside = sum(1 for x in tl if lo_u <= x <= hi_u)
    # runs of cluster labels along time, ignoring runs of <= 2 readings
    # (isolated floor readings after a step must not fake interleaving)
    runs = []
    for j in range(n):
        v = 0 if y[j] <= cut else 1
        if runs and runs[-1][0] == v:
            runs[-1][1] += 1
        else:
            runs.append([v, 1])
    runs = [r for r in runs if r[1] > 2]
    merged = []
    for v, c in runs:
        if merged and merged[-1][0] == v:
            merged[-1][1] += c
        else:
            merged.append([v, c])
    if len(merged) > 3 or (ov > 0.5 and inside >= 5):
        return True
    yl = [y[j] for j in range(n) if y[j] <= cut]
    drift = abs(slope(tl, yl)) * (max(tl) - min(tl)) if len(tl) > 2 else 0.0
    if drift > 0.5:
        return True
    # a small upper cluster is floor only if it is the operating level
    # that persists to the end of the series; a short elevation that
    # returns to the lower level is a spike, not a floor.
    if max(tu) - min(tu) < 14 or len(tu) < 7:
        if sum(1 for x in tu if x >= t[-1] - 0.2 * span) >= 2:
            return True
    if med(yl) < -2.2 and g > 1.2:
        return True
    return False


def _confirmed(at, tau):
    """Confirmation counts/spans around a split time (full active times):
    >=6 readings before onset spanning >=10 days, >=7 at/after onset
    spanning >=14 days (spans are those of the whole pre/post groups)."""
    i = bisect_left(at, tau)
    before = at[:i]
    after = at[i:]
    if len(before) < 6 or len(after) < 7:
        return False
    if before[-1] - before[0] < 10:
        return False
    if after[-1] - after[0] < 14:
        return False
    return True


def _prefix(ct, cy):
    n = len(cy)
    P = [0.0] * (n + 1)
    Q = [0.0] * (n + 1)
    R = [0.0] * (n + 1)
    S = [0.0] * (n + 1)
    U = [0.0] * (n + 1)
    for i in range(n):
        x = ct[i]
        z = cy[i]
        P[i + 1] = P[i] + z
        Q[i + 1] = Q[i] + x
        R[i + 1] = R[i] + x * x
        S[i + 1] = S[i] + x * z
        U[i + 1] = U[i] + z * z
    return P, Q, R, S, U


def _sse_const(P, U, a, b):
    n = b - a
    if n <= 0:
        return 0.0
    sy = P[b] - P[a]
    return max(U[b] - U[a] - sy * sy / n, 0.0)


def _sse_lin(Q, R, S, P, U, a, b):
    n = b - a
    if n < 2:
        return _sse_const(P, U, a, b)
    st = Q[b] - Q[a]
    stt = R[b] - R[a]
    sty = S[b] - S[a]
    sy = P[b] - P[a]
    den = n * stt - st * st
    if den <= 0:
        return _sse_const(P, U, a, b)
    b1 = (n * sty - st * sy) / den
    b0 = (sy - b1 * st) / n
    return max(U[b] - U[a] - b0 * sy - b1 * sty, 0.0)


def _rise_onset(ct, cy, j):
    """Onset of a rise: best kink of a constant-then-linear fit.

    The scan's best split can sit anywhere along a rise, so the search
    runs back to the start of the series.  Local windows (12 before, 18
    after) keep the kink identifiable: a candidate sitting in a flat
    stretch has a flat after-window, so its linear fit is no better than
    the true kink's, while the true kink has a flat before-window and a
    rising after-window.  Prefix sums make each candidate O(1).  The
    kink is also located on the rolling upper-level series (the median
    of the top cluster in a 9-reading window), which is immune to a
    drifting mix of recurring operating levels; the two estimates are
    averaged, which stabilises slow rises."""
    n = len(cy)
    u = _upper_series(cy)
    g1 = _grid_kink(ct, cy, j)
    g2 = _grid_kink(ct, u, j)
    return (g1 + g2) / 2.0


def _grid_kink(ct, cy, j):
    P, Q, R, S, U = _prefix(ct, cy)
    n = len(cy)
    best = None
    for k in range(12, min(n - 1, j + 3)):
        a = max(0, k - 12)
        b = min(n, k + 18)
        if b - k < 5 or k - a < 4:
            continue
        s = _sse_const(P, U, a, k) + _sse_lin(Q, R, S, P, U, k, b)
        if best is None or s < best[0]:
            best = (s, k)
    return ct[best[1]] if best else ct[j]


def _upper_series(cy):
    """Rolling upper level: median of the top cluster (gaps > 0.4) in a
    9-reading window.  Tracks the operating level a rise acts on, while
    a second recurring level drifting underneath is ignored."""
    n = len(cy)
    u = []
    for i in range(n):
        s = sorted(cy[max(0, i - 4):min(n, i + 5)])
        top = 0
        for k in range(len(s) - 1):
            if s[k + 1] - s[k] > 0.4:
                top = k + 1
        u.append(med(s[top:]))
    return u


def _cross_onset(ct, cy, j, l0, l1):
    """Time the smoothed series crosses the midpoint of l0 and l1."""
    n = len(cy)
    mid = 0.5 * (l0 + l1)
    sm = [med(cy[max(0, i - 2):min(n, i + 3)]) for i in range(n)]
    for i in range(max(1, j - 8), min(n, j + 12)):
        if sm[i - 1] < mid <= sm[i]:
            if sm[i] == sm[i - 1]:
                return ct[i]
            f = (mid - sm[i - 1]) / (sm[i] - sm[i - 1])
            return ct[i - 1] + f * (ct[i] - ct[i - 1])
    if 0 < j < n:
        return 0.5 * (ct[j - 1] + ct[j])
    return ct[j]


def _rule_c(at, ct, cy, sig):
    """Rule C: a clear new departure in only the last 2-5 active readings."""
    m = len(cy)
    if m < 7:
        return False
    thr = max(0.30, 5.0 * sig)
    for k in (2, 3, 4, 5):
        if m - k < 5:
            continue
        tail = cy[m - k:]
        pre = cy[max(0, m - k - 10):m - k]
        l0 = med(pre)
        if med(tail) - l0 <= thr:
            continue
        if sum(1 for v in tail if v > l0 + thr) < k - 1:
            continue
        # the departure must be abrupt: the readings just before the tail
        # sit at the old level (a gradual rise does not qualify)
        if med(tail) - med(pre[-3:]) <= thr:
            continue
        t_first = ct[m - k]
        i = bisect_left(at, t_first)
        t_pre = at[i - 1] if i > 0 else ct[m - k - 1]
        if at[-1] - 0.5 * (t_pre + t_first) >= 7:
            continue
        # not a return to an earlier high regime
        earlier = max(med(cy[s:s + 7]) for s in range(0, max(1, m - k - 6)))
        if med(tail) <= earlier + 0.15:
            continue
        # not a decaying restart transient
        if tail[-1] < tail[0] - 0.3 * (med(tail) - l0) - 0.1:
            continue
        return True
    return False


def classify(t, y):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    # ---- 1. floor / active split ----
    ys = sorted(y)
    cuts = [(ys[i], ys[i + 1] - ys[i]) for i in range(n - 1)
            if ys[i + 1] - ys[i] > GAP]
    cuts.sort()
    floor_cut = None
    for cut, g in cuts:
        low = [j for j in range(n) if y[j] <= cut]
        upp = [j for j in range(n) if y[j] > cut]
        if len(low) <= 2 or len(upp) <= 2:
            continue  # a 1-2 reading cluster is glitches, not floor
        if _is_floor(t, y, cut, g):
            floor_cut = cut
        break
    act = [j for j in range(n) if floor_cut is None or y[j] > floor_cut]
    # ---- 2. rules A / B (glitches during active periods still count) ----
    aset = set(act)
    cnt = [t[j] for j in act]
    if floor_cut is not None:
        for j in range(n):
            if j not in aset and 0 < j < n - 1 and (j - 1) in aset and (j + 1) in aset:
                cnt.append(t[j])
    cnt.sort()
    if len(cnt) < 15 or (cnt and cnt[-1] - cnt[0] < 14):
        return "insufficient_data", None
    # ---- 3. glitch removal (for detection only) ----
    at = [t[j] for j in act]
    ay = [y[j] for j in act]
    m = len(at)
    sav = sorted(ay)
    keep = [True] * m
    for i in range(m):
        # a value that recurs is a real operating level, not a glitch
        lo = bisect_left(sav, ay[i] - 0.35)
        hi = bisect_left(sav, ay[i] + 0.35)
        if hi - lo >= 4:
            continue
        # a reading on a rising/falling slope is close to at least one
        # immediate neighbour; a lone glitch is far from both of them.
        if i > 0 and abs(ay[i] - ay[i - 1]) < 0.6:
            continue
        if i + 1 < m and abs(ay[i] - ay[i + 1]) < 0.6:
            continue
        lft = ay[max(0, i - 4):i]
        rgt = ay[i + 1:i + 5]
        ml = med(lft) if lft else None
        mr = med(rgt) if rgt else None
        if ml is not None and mr is not None:
            dl = ay[i] - ml
            dr = ay[i] - mr
            if dl * dr > 0 and min(abs(dl), abs(dr)) > GLITCH and abs(ml - mr) < 0.4:
                keep[i] = False
        elif ml is not None and abs(ay[i] - ml) > 1.2:
            keep[i] = False
        elif mr is not None and abs(ay[i] - mr) > 1.2:
            keep[i] = False
    ct = [at[i] for i in range(m) if keep[i]]
    cy = [ay[i] for i in range(m) if keep[i]]
    if len(ct) < 15 or ct[-1] - ct[0] < 14:
        ct, cy = at, ay
    # ---- noise scale (robust to recurring operating levels) ----
    diffs = sorted(abs(cy[i + 1] - cy[i]) for i in range(len(cy) - 1))
    s25 = diffs[len(diffs) // 4] if diffs else 0.1
    sig = min(max(s25 / 0.45, 0.02), 0.12)
    # rolling upper level, used by the spike tests: a recurring high
    # operating level must not look like a spike peak just because the
    # pre window happened to hold fewer than two of its readings.
    # upm is its prefix maximum, so a spike's peak is always measured
    # against the highest level seen at least 7 days before the onset
    # (the ramp of a step must not inflate that reference).
    u = _upper_series(cy)
    upm = [float("-inf")] * (len(cy) + 1)
    for i in range(len(cy)):
        upm[i + 1] = u[i] if u[i] > upm[i] else upm[i]
    # ---- 4. change-point scan (means, two scales) ----
    nc = len(cy)
    P = [0.0] * (nc + 1)
    for i in range(nc):
        P[i + 1] = P[i] + cy[i]
    cands = []
    for W in (12, 30):
        if nc < 2 * W + 1:
            continue
        for i in range(W, nc - W + 1):
            d = (P[i + W] - P[i]) / W - (P[i] - P[i - W]) / W
            if d > 0.10:
                cands.append((d, i))
    cands.sort(reverse=True)
    picked = []
    for d, i in cands:
        if all(abs(i - p) > 6 for _, p in picked):
            picked.append((d, i))
        if len(picked) >= 12:
            break
    thr_dom = max(0.13, 2.28 * sig)
    thr_low = max(0.09, 2.2 * sig)
    best = None
    for _, i in picked:
        for W in (10, 15, 30):
            lo = max(W, i - 2)
            hi = min(nc - W, i + 2)
            for j in range(lo, hi + 1):
                if not _confirmed(at, ct[j]):
                    continue
                d0, l0 = _levels(cy[j - W:j])
                d1, l1 = _levels(cy[j:j + W])
                dm = d1 - d0
                # a real step/rise moves the TOP level too; a drifting
                # mix of recurring levels moves only the dominant level
                # (the low and high levels themselves stay put).
                tm = _top2(cy[j:j + W]) - _top2(cy[j - W:j])
                sc = None
                if (dm > thr_dom and tm > thr_dom
                        and not (l0 is not None and l1 is not None
                                 and l1 - l0 <= thr_low)):
                    sc = dm + tm + (l1 - l0 if (l0 is not None and l1 is not None) else 0.0)
                else:
                    # spike shape: the post window holds the peak AND the
                    # recovery, so its dominant level is the baseline.
                    # Verify by the peak (max top level over 7-windows)
                    # clearing the GLOBAL pre-onset top level, so a
                    # recurring high operating level cannot fake it, while
                    # the late post window is back near the pre level.
                    # The elevation must be multi-reading and multi-day.
                    post = cy[j:j + W]
                    k = bisect_left(ct, ct[j] - 7)
                    t0g = upm[k] if k > 0 else u[0]
                    pk = _top2(post)
                    for k in range(0, max(1, len(post) - 6)):
                        pk = max(pk, _top2(post[k:k + 7]))
                    lend, lend_low = _levels(post[-7:])
                    elev = [(ct[j + k], v) for k, v in enumerate(post)
                            if v > t0g + thr_dom]
                    if (pk - t0g > thr_dom and lend - d0 < max(0.15, 2.0 * sig)
                            and len(elev) >= 2
                            and elev[-1][0] - elev[0][0] >= 2.0
                            and not (l0 is not None and lend_low is not None
                                     and abs(lend_low - l0) > thr_low)):
                        sc = 0.9 * (pk - t0g)
                if sc is not None and (best is None or sc > best[0]):
                    best = (sc, j)
    if best is None:
        # ---- 6. rule C, else no change ----
        if _rule_c(at, ct, cy, sig):
            return "insufficient_data", None
        return "no_change", None
    j = best[1]
    # ---- 5. type the change from the post-onset trajectory ----
    tau0 = ct[j]
    pre = cy[max(0, j - 15):j]
    l0, l0p = _levels(pre)
    post_y = cy[j:]
    post_t = ct[j:]
    end_y = [cy[k] for k in range(nc) if ct[k] >= ct[-1] - 14]
    if len(end_y) < 5:
        end_y = cy[-10:]
    l_end, l_endp = _levels(end_y)
    pk = l_end
    pkp = l_endp
    pk_top = _top2(end_y)
    l_end_top = _top2(end_y)
    for k in range(0, max(1, len(post_y) - 6)):
        d, lp = _levels(post_y[k:k + 7])
        pk = max(pk, d)
        pk_top = max(pk_top, _top2(post_y[k:k + 7]))
        if lp is not None and (pkp is None or lp > pkp):
            pkp = lp
    k = bisect_left(ct, ct[j] - 7)
    t0 = upm[k] if k > 0 else _top2(pre)
    r = (l_end - l0) / (pk - l0) if pk > l0 else 1.0
    rp = (l_endp - l0p) / (pkp - l0p) if (l0p is not None and pkp is not None
                                         and l_endp is not None and pkp > l0p) else 1.0
    # top-level spike: the peak cleared the pre top level (so it is not
    # just the recurring high operating level, which is what the
    # dominant-level r mistakes for a spike) but the end's top level is
    # back near it.  r_top is the fraction of the peak elevation that
    # persists at the end, measured on the top level.
    r_top = (l_end_top - t0) / (pk_top - t0) if pk_top > t0 else 1.0
    spike = (pk_top - t0 > thr_dom
             and (r_top < 0.55 or (r_top < 0.7 and rp < 0.35)))
    # slope of the post-onset segment after the transition settles.
    # The slope is fitted on the rolling upper-level series, so a
    # drifting mix of recurring operating levels cannot fake a rise
    # (dev-7: the 7-day post-gap cluster's raw mean drifts up as the
    # low level's share falls, while its upper level is flat).
    fit_t = [post_t[k] for k in range(len(post_y)) if post_t[k] >= tau0 + 7]
    fit_y = [u[j + k] for k in range(len(post_y)) if post_t[k] >= tau0 + 7]
    rise = 0.0
    if len(fit_t) >= 8 and fit_t[-1] > fit_t[0]:
        sl = slope(fit_t, fit_y)
        mt = sum(fit_t) / len(fit_t)
        sdt = math.sqrt(sum((x - mt) ** 2 for x in fit_t) / len(fit_t)) or 1.0
        se = sig / (math.sqrt(len(fit_t)) * sdt)
        rise = sl * (fit_t[-1] - fit_t[0])
        rise = rise if rise > max(0.25, 4.0 * se * (fit_t[-1] - fit_t[0])) else 0.0
    elif len(post_y) >= 10:
        # short post segment: compare the first and last few readings
        if med(u[-5:]) - med(u[j:j + 5]) > 0.3:
            rise = 1.0
    if rise > 0:
        return "sustained_rise", _rise_onset(ct, cy, j)
    # transient? brief decaying elevation only
    transient = False
    if spike:
        mid = l0 + 0.5 * (pk - l0)
        elev = [(post_t[k], post_y[k]) for k in range(len(post_y)) if post_y[k] > mid]
        if elev:
            t0e, t1e = elev[0][0], elev[-1][0]
            tm = 0.5 * (t0e + t1e)
            m1 = med([v for tt, v in elev if tt <= tm])
            m2 = med([v for tt, v in elev if tt > tm])
            if t1e - t0e < 5 and m1 - m2 > 0.5 * (pk - l0):
                transient = True
    if transient:
        return "no_change", None
    if spike:
        return "spike_recovery", _cross_onset(ct, cy, j, l0, max(pk, pk_top))
    l1 = med(post_y[:15]) if len(post_y) >= 5 else l_end
    return "step_stable", _cross_onset(ct, cy, j, l0, max(l1, l_end))


def process(din, dout):
    os.makedirs(dout, exist_ok=True)
    for name in sorted(os.listdir(din)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(din, name), "r", encoding="utf-8") as f:
                d = json.load(f)
            t = [float(x) for x in d["timestamps"]]
            v = [float(x) for x in d["values"]]
            if len(t) != len(v) or not t:
                raise ValueError("bad input")
            label, onset = classify(t, [math.log(x) for x in v])
            if onset is not None:
                onset = round(min(max(onset, t[0]), t[-1]), 4)
        except Exception:
            label, onset = "insufficient_data", None
        with open(os.path.join(dout, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset},
                               separators=(",", ":")) + "\n")


if __name__ == "__main__":
    process(os.environ.get("MAKEFUN_INPUT_DIR", "/input"),
            os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
