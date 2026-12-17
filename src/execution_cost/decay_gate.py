"""Trailing-performance gate for an alpha that may die (slice 6).

Slice 5 tested one regime break (a persistence drop) and listed an IC decay to
zero, the break that matters most for live alphas, as untested. When the IC goes
to zero the walk-forward selector keeps trading: every candidate's training
Sharpe is still dominated by the years when the alpha worked, so it pays costs on
noise until the expanding window forgets, which takes years.

The gate is an overlay on any walk-forward record. Its input is the **shadow**
record: the net returns the ungated strategy would have earned (before the first
fold, the in-sample net of the first fold's chosen rule, which is known at the
fold start). At bar ``t`` the gate is on when the mean shadow net return over
``[t - lookback, t)`` is at least ``threshold`` (per bar). When it is off the
target is zero, and the same rule that was chosen walk-forward trades toward it,
so exits and re-entries pay the full cost model. The gate reads only bars before
``t``, and the shadow never depends on the gate, so there is no feedback loop and
no look-ahead.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from execution_cost.alpha import AlphaPath
from execution_cost.costs import CostParams
from execution_cost.rebalance import Rule, net_returns, trades_from_positions
from execution_cost.walkforward import RuleRun, WalkForwardResult


@dataclass(frozen=True)
class GateParams:
    lookback: int = 252
    threshold: float = 0.0  # per-bar mean net return

    def label(self) -> str:
        return f"G{self.lookback}"


@dataclass
class GatedResult:
    on: np.ndarray  # gate state per OOS bar (1 = trading)
    weights: np.ndarray
    gross: np.ndarray
    cost: np.ndarray
    net: np.ndarray

    @property
    def turnover(self) -> float:
        return float(np.mean(np.abs(trades_from_positions(self.weights))))

    @property
    def share_on(self) -> float:
        return float(self.on.mean())


def shadow_record(wf: WalkForwardResult, runs: list[RuleRun]) -> np.ndarray:
    """Ungated net returns over the whole path (in-sample head + OOS record)."""
    s0 = wf.fold_starts[0]
    first = next(r for r in runs if r.rule.label == wf.choices[0])
    return np.concatenate([first.net[:s0], wf.net])


def gate_states(shadow: np.ndarray, start: int, gate: GateParams) -> np.ndarray:
    """Gate state for bars ``[start, len(shadow))`` using shadow bars before each."""
    if gate.lookback < 2:
        raise ValueError("lookback must be >= 2")
    if start < gate.lookback:
        raise ValueError("need lookback bars of shadow history before start")
    c = np.concatenate([[0.0], np.cumsum(shadow)])
    t = np.arange(start, shadow.size)
    trailing = (c[t] - c[t - gate.lookback]) / gate.lookback
    return (trailing >= gate.threshold).astype(float)


def gated_walk_forward(
    path: AlphaPath,
    wf: WalkForwardResult,
    runs: list[RuleRun],
    params: CostParams,
    gate: GateParams,
) -> GatedResult:
    """Replay ``wf``'s fold choices on a gated target from the held position."""
    by_label: dict[str, Rule] = {r.rule.label: r.rule for r in runs}
    shadow = shadow_record(wf, runs)
    s0 = wf.fold_starts[0]
    on = gate_states(shadow, s0, gate)
    n = path.returns.size
    w_held = 0.0
    parts = {"w": [], "g": [], "c": [], "n": []}
    for k, s in enumerate(wf.fold_starts):
        e = wf.fold_starts[k + 1] if k + 1 < len(wf.fold_starts) else n
        rule = by_label[wf.choices[k]]
        tgt = path.target[s:e] * on[s - s0 : e - s0]
        w = rule.positions(tgt, w0=w_held)
        g, c, nn = net_returns(path.returns[s:e], w, params, daily_vol=path.daily_vol[s:e], w0=w_held)
        for key, v in zip("wgcn", (w, g, c, nn)):
            parts[key].append(v)
        w_held = float(w[-1])
    return GatedResult(on=on, weights=np.concatenate(parts["w"]), gross=np.concatenate(parts["g"]),
                       cost=np.concatenate(parts["c"]), net=np.concatenate(parts["n"]))


# --- Slice 7: a sequential (CUSUM) gate with hysteresis ------------------------------------------
# Slice 6's trailing-mean gate flips on noise: a 252-bar mean of daily net returns with a daily
# Sharpe of ~0.07 is below zero a good share of the time even when the alpha is alive (it was on
# only 85% of pre-decay bars), and it switches back on just as easily. A two-sided Page CUSUM
# needs accumulated evidence in each direction, and the two directions use separate sums, so
# switching back on costs as much evidence as switching off.


@dataclass(frozen=True)
class CusumGateParams:
    arl0: float = 2520.0  # target bars between false "off" alarms while the alpha is alive
    ref_bars: int = 1260  # shadow bars before ``start`` used for the alive mean and sd
    h: float | None = None  # fixed alarm level; None derives it from ``arl0`` (``siegmund_h``)
    shrink: float = 1.0  # alive level used = shrink x the reference mean (slice 8; 1.0 = slice 7)
    on_frac: float = 1.0  # re-entry level = on_frac x h (slice 9; 1.0 = the symmetric slice 7/8 gate)
    max_off: int | None = None  # slice 11: after this many bars off, switch back on and re-check (None = never)

    def label(self) -> str:
        base = f"C{self.h:g}" if self.h is not None else f"CARL{self.arl0:g}"
        base = base if self.shrink == 1.0 else f"{base}s{self.shrink:g}"
        base = base if self.on_frac == 1.0 else f"{base}r{self.on_frac:g}"
        return base if self.max_off is None else f"{base}c{self.max_off}"


def siegmund_arl(h: float, delta: float) -> float:
    """Siegmund's approximation to a one-sided CUSUM's average run length.

    Increments have mean ``-delta`` (drift away from the alarm) and unit variance; ``h`` is the
    alarm level. Uses the usual 1.166 boundary correction.
    """
    b = h + 1.166
    x = 2.0 * delta * b
    return float((np.exp(x) - x - 1.0) / (2.0 * delta**2))


def siegmund_h(delta: float, arl0: float) -> float:
    """Smallest alarm level whose in-control ARL (``siegmund_arl``) reaches ``arl0``."""
    if delta <= 0 or arl0 <= 1:
        raise ValueError("need delta > 0 and arl0 > 1")
    lo, hi = 0.0, 1.0
    while siegmund_arl(hi, delta) < arl0:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if siegmund_arl(mid, delta) < arl0 else (lo, mid)
    return hi


def cusum_gate_states(shadow: np.ndarray, start: int, gate: CusumGateParams) -> np.ndarray:
    """Gate state for bars ``[start, len(shadow))`` from a two-sided CUSUM on the shadow net return.

    Reference: the shadow's mean ``mu`` and sd ``sd`` over the ``ref_bars`` bars before ``start``
    (the alive level, known at the start). The test is between "alive" (mean ``mu``) and "dead"
    (mean 0), so each bar adds ``(m - x) / sd`` to the off-sum and ``(x - m) / sd`` to the on-sum,
    with ``m = mu / 2``; while alive the off-sum drifts down by ``delta = mu / (2 sd)`` per bar.
    The alarm level is ``gate.h`` if set, else ``siegmund_h(delta, gate.arl0)``: a daily
    alpha Sharpe of ~0.07 gives delta ~0.03, and with that drift an h of 5 false-alarms within
    weeks, so h has to come from the ARL target, not a textbook constant. The gate turns off when
    the off-sum exceeds h and back on when the on-sum does; each switch resets both sums. State at
    bar ``t`` uses shadow bars before ``t``. If the reference mean is not positive the gate stays on.

    ``gate.shrink`` scales the alive level to ``shrink * mu`` before anything else (slice 8). The
    reference bars are the first fold's in-sample net, which overstates the OOS level; shrinking
    it moves both the midpoint ``m`` and the drift the alarm level is solved for, so the ARL target
    holds at the level the alpha actually earns, at the cost of a slower reaction to a decay.

    ``gate.on_frac`` sets the re-entry level to ``on_frac * h`` (slice 9). With 1.0 the gate needs
    the full alarm level to switch back on, so one false alarm keeps it off for hundreds of bars
    (slice 8's post-hoc reading); a lower level re-enters sooner, at the price of re-entering
    falsely more often after a real decay.

    ``gate.max_off`` (slice 11) caps an off-spell: after ``max_off`` bars off, the gate switches
    back on with both sums reset, so it has to re-detect a decay at the full level ``h``. Unlike a
    lower ``on_frac`` it never lowers the bar for switching on on evidence; it only limits how long
    one false alarm can keep the book flat.
    """
    if gate.ref_bars < 20 or (gate.h is not None and gate.h <= 0):
        raise ValueError("need ref_bars >= 20 and h > 0 when given")
    if not 0.0 < gate.shrink <= 1.0:
        raise ValueError("need 0 < shrink <= 1")
    if not 0.0 < gate.on_frac <= 1.0:
        raise ValueError("need 0 < on_frac <= 1")
    if gate.max_off is not None and gate.max_off < 1:
        raise ValueError("need max_off >= 1 when given")
    if start < gate.ref_bars:
        raise ValueError("need ref_bars bars of shadow history before start")
    ref = shadow[start - gate.ref_bars:start]
    mu, sd = gate.shrink * float(ref.mean()), float(ref.std(ddof=1))
    n = shadow.size - start
    if mu <= 0 or sd <= 0:
        return np.ones(n)
    m = 0.5 * mu
    h = gate.h if gate.h is not None else siegmund_h(m / sd, gate.arl0)
    on = np.empty(n)
    state, s_off, s_on, off_for = 1.0, 0.0, 0.0, 0
    for i in range(n):
        on[i] = state
        x = shadow[start + i]  # observed after the decision for bar start + i
        s_off = max(0.0, s_off + (m - x) / sd)
        s_on = max(0.0, s_on + (x - m) / sd)
        off_for = off_for + 1 if state == 0.0 else 0
        if state == 1.0 and s_off > h:
            state, s_off, s_on = 0.0, 0.0, 0.0
        elif state == 0.0 and (s_on > gate.on_frac * h or (gate.max_off is not None and off_for >= gate.max_off)):
            state, s_off, s_on = 1.0, 0.0, 0.0
    return on


def gated_walk_forward_states(
    path: AlphaPath, wf: WalkForwardResult, runs: list[RuleRun], params: CostParams, on: np.ndarray
) -> GatedResult:
    """``gated_walk_forward`` with precomputed OOS gate states (any gate, e.g. the CUSUM one)."""
    by_label: dict[str, Rule] = {r.rule.label: r.rule for r in runs}
    s0 = wf.fold_starts[0]
    n = path.returns.size
    if on.size != n - s0:
        raise ValueError("gate states must cover every OOS bar")
    w_held = 0.0
    parts = {"w": [], "g": [], "c": [], "n": []}
    for k, s in enumerate(wf.fold_starts):
        e = wf.fold_starts[k + 1] if k + 1 < len(wf.fold_starts) else n
        rule = by_label[wf.choices[k]]
        w = rule.positions(path.target[s:e] * on[s - s0:e - s0], w0=w_held)
        g, c, nn = net_returns(path.returns[s:e], w, params, daily_vol=path.daily_vol[s:e], w0=w_held)
        for key, v in zip("wgcn", (w, g, c, nn)):
            parts[key].append(v)
        w_held = float(w[-1])
    return GatedResult(on=on, weights=np.concatenate(parts["w"]), gross=np.concatenate(parts["g"]),
                       cost=np.concatenate(parts["c"]), net=np.concatenate(parts["n"]))


# --- Slice 12: a CUSUM on the signal's edge rather than on the strategy's net PnL ---------------
# Slices 7-11 ran the CUSUM on the shadow net return. That series is the edge of a *smoothed,
# costed* position chosen walk-forward, and its alive reference is the first fold's in-sample net
# of the rule picked on it, which is optimistic (slice 8). Both make the decay hard to see: slice
# 11's post-hoc reading found the detection delay at the ARL target, not the re-entry rule, to be
# the binding constraint. The edge of the raw desired position is a different statistic.


def ic_record(path: AlphaPath) -> np.ndarray:
    """Per-bar edge of the unsmoothed target, in units of the bar's vol: ``target[t] * r[t] / vol[t]``.

    ``target[t]`` is the position the trader wanted over bar ``t`` (built from the signal at
    ``t - 1``), so this is the return the desired position would have earned, scaled to unit asset
    vol, before any trading rule, smoothing or cost. It is known once ``returns[t]`` is, the same
    timing as the shadow record, and it does not depend on any gate or walk-forward choice, so a
    CUSUM on it has no feedback loop and its reference window carries no selection bias. Its mean
    is proportional to the signal's IC; when the IC goes to zero the mean goes to zero.

    Pass it to :func:`cusum_gate_states` in place of the shadow record.
    """
    vol = np.asarray(path.daily_vol, dtype=float)
    if np.any(vol <= 0):
        raise ValueError("daily_vol must be positive")
    return np.asarray(path.target, dtype=float) * np.asarray(path.returns, dtype=float) / vol


# --- Slice 13: one CUSUM on the edge pooled across a book of sleeves ------------------------------
# Slice 12's post-hoc reading: the IC CUSUM is slow because a single asset's alive edge is tiny (a
# per-bar Sharpe below 0.1 against an ARL of 2,520 bars). When several sleeves trade the same signal
# family and the family dies at once, the average of their edges keeps the alive mean and shrinks the
# noise by about sqrt(K) if the sleeves' noise is independent, so the drift per bar a CUSUM sees grows
# by the same factor.


def pooled_ic_record(paths: list[AlphaPath]) -> np.ndarray:
    """Equal-weight mean of :func:`ic_record` across ``paths`` (same length, same bar timing).

    Each sleeve's edge is already in units of its own vol, so the mean weights every sleeve equally in
    risk. Same timing as :func:`ic_record` (bar ``t`` is known once every ``returns[t]`` is), no gate
    feedback, no walk-forward choice. Pass it to :func:`cusum_gate_states` and apply the one state to
    every sleeve.
    """
    if not paths:
        raise ValueError("need at least one path")
    recs = [ic_record(p) for p in paths]
    if len({r.size for r in recs}) != 1:
        raise ValueError("paths must have the same length")
    return np.mean(np.vstack(recs), axis=0)


# --- Slice 14: a pooled gate that a single dying sleeve can still switch off ----------------------
# Slice 13's pooled gate assumes the whole family dies at once. If one sleeve dies while the others
# live, the pooled edge falls by only 1/K of the alive level, so its drift is diluted, and when it does
# fire it switches the live sleeves off too. The hybrid keeps the pooled gate for a common decay and adds
# each sleeve's own CUSUM as a second, stricter alarm that switches off that sleeve only.


def hybrid_gate_states(own_record: np.ndarray, pooled_on: np.ndarray, start: int, gate: CusumGateParams,
                       k: int) -> np.ndarray:
    """One sleeve's state: on only while the shared pooled gate is on *and* its own CUSUM is on.

    ``pooled_on`` is :func:`cusum_gate_states` on :func:`pooled_ic_record` (shared by the book);
    ``own_record`` is the sleeve's :func:`ic_record`. The sleeve's own CUSUM runs with ARL target
    ``k * gate.arl0`` (a Bonferroni-style split: the sleeve now has two ways to false-alarm, and the
    own alarm watches one of ``k`` sleeves), everything else as ``gate``. ``k = 1`` gives the own
    alarm the same ARL as the pooled one.
    """
    if k < 1:
        raise ValueError("need k >= 1")
    own = cusum_gate_states(own_record, start, replace(gate, arl0=gate.arl0 * k))
    pooled_on = np.asarray(pooled_on, dtype=float)
    if pooled_on.shape != own.shape:
        raise ValueError("pooled_on must cover the same OOS bars as the sleeve")
    return own * pooled_on


# --- Slice 15: a leave-one-out divergence alarm that names the sleeve that died -------------------
# Slice 14: when one sleeve of four dies, every gate tested earns less than no gate. The pooled gate
# finds the dead sleeve late (its edge falls by only 1/K) and, dragged down by it, switches the live
# sleeves off; a sleeve's own CUSUM false-alarms on live sleeves as often as it catches the dead one.
# A leave-one-out (LOO) statistic compares a sleeve with the rest of the book: d_j = edge_j - mean of
# the other edges. A common decay moves every edge together, so d_j stays put; only a sleeve that
# diverges from the others moves it. That sleeve is then switched off *and dropped from the pool*, so
# the pooled gate stops being dragged down by it.


def loo_divergence_states(records: list[np.ndarray], start: int, gate: CusumGateParams,
                          arl_factor: float = 1.0, center: str = "zero") -> np.ndarray:
    """Per-sleeve LOO divergence gate states, shape ``(K, len - start)``.

    For sleeve ``j``: ``d_j = records[j] - mean(records[i], i != j)``. Reference over the ``ref_bars``
    bars before ``start``: ``m0`` = 0 with ``center="zero"`` (the default: sleeves trade one signal
    family, so with no divergence ``d_j`` has mean 0 by design) or the reference mean of ``d_j`` with
    ``center="ref"``; ``sd`` = sd of ``d_j``, and ``mu`` = mean of the *other* sleeves' reference edges (how far ``d_j`` falls if
    sleeve ``j`` dies while the others live). A two-sided CUSUM tests "no divergence" (mean ``m0``)
    against "sleeve j dead" (mean ``m0 - mu``) with midpoint ``c = m0 - mu / 2``: the off-sum adds
    ``(c - d) / sd``, the on-sum ``(d - c) / sd``; the alarm level comes from ``siegmund_h(mu / (2 sd),
    arl_factor * gate.arl0)`` unless ``gate.h`` is set; each switch resets both sums. State at bar ``t``
    uses bars before ``t``. If ``mu <= 0`` the sleeve's gate stays on. ``gate.shrink`` scales ``mu``;
    ``on_frac`` and ``max_off`` are not used.

    Why zero by default (chosen on dev seeds 9021-9030, before any fresh seed ran): the estimated
    ``m0`` has a standard error of about ``sd / sqrt(1260)`` = 0.028 sd, the same size as the drift the
    alarm is solved for (``mu / (2 sd)`` ~ 0.03), so it moves the in-control run length far from its
    target; on the dev seeds the ``ref`` centring kept a live control sleeve on only 0.728 of the time
    (control cost CI upper 0.208) against 0.857 (0.093) for ``zero``. The price: sleeves whose alive
    edges differ by design would look divergent.
    """
    recs = [np.asarray(r, dtype=float) for r in records]
    if len(recs) < 2:
        raise ValueError("need at least two sleeves")
    if len({r.size for r in recs}) != 1:
        raise ValueError("records must have the same length")
    if arl_factor <= 0:
        raise ValueError("need arl_factor > 0")
    if center not in ("zero", "ref"):
        raise ValueError("center must be 'zero' or 'ref'")
    if start < gate.ref_bars or gate.ref_bars < 20:
        raise ValueError("need ref_bars >= 20 bars of history before start")
    mat = np.vstack(recs)
    k, n_all = mat.shape
    n = n_all - start
    total = mat.sum(axis=0)
    ref_means = mat[:, start - gate.ref_bars:start].mean(axis=1)
    out = np.ones((k, n))
    for j in range(k):
        d = mat[j] - (total - mat[j]) / (k - 1)
        ref = d[start - gate.ref_bars:start]
        m0 = float(ref.mean()) if center == "ref" else 0.0
        sd = float(ref.std(ddof=1))
        mu = gate.shrink * float((ref_means.sum() - ref_means[j]) / (k - 1))
        if mu <= 0 or sd <= 0:
            continue
        c = m0 - 0.5 * mu
        h = gate.h if gate.h is not None else siegmund_h(0.5 * mu / sd, arl_factor * gate.arl0)
        state, s_off, s_on = 1.0, 0.0, 0.0
        for i in range(n):
            out[j, i] = state
            x = d[start + i]
            s_off = max(0.0, s_off + (c - x) / sd)
            s_on = max(0.0, s_on + (x - c) / sd)
            if state == 1.0 and s_off > h:
                state, s_off, s_on = 0.0, 0.0, 0.0
            elif state == 0.0 and s_on > h:
                state, s_off, s_on = 1.0, 0.0, 0.0
    return out


def pruned_pooled_record(records: list[np.ndarray], loo_on: np.ndarray, start: int) -> np.ndarray:
    """Pooled edge that drops sleeves the LOO gate has switched off.

    Before ``start``: the plain equal-weight mean (the reference window, every sleeve on). At OOS bar
    ``start + i``: the mean over sleeves with ``loo_on[:, i] == 1`` (that set is fixed before the bar
    is observed); if every sleeve is off, the mean over all of them. Pass it to
    :func:`cusum_gate_states` in place of :func:`pooled_ic_record`.
    """
    mat = np.vstack([np.asarray(r, dtype=float) for r in records])
    on = np.asarray(loo_on, dtype=float)
    if on.shape != (mat.shape[0], mat.shape[1] - start):
        raise ValueError("loo_on must be (K, len - start)")
    out = mat.mean(axis=0)
    w = on.sum(axis=0)
    oos = mat[:, start:]
    out[start:] = np.where(w > 0, (oos * on).sum(axis=0) / np.maximum(w, 1.0), oos.mean(axis=0))
    return out


def loo_pruned_gate_states(records: list[np.ndarray], start: int, gate: CusumGateParams,
                           arl_factor: float = 1.0, center: str = "zero") -> np.ndarray:
    """Slice-15 book overlay, shape ``(K, len - start)``: sleeve ``j`` is on while its LOO gate is on
    *and* the pooled CUSUM on the pruned pool (:func:`pruned_pooled_record`) is on. The LOO part
    catches one sleeve dying alone; the pooled part keeps slice 13's protection when they die together.
    """
    loo = loo_divergence_states(records, start, gate, arl_factor, center)
    pooled = cusum_gate_states(pruned_pooled_record(records, loo, start), start, gate)
    return loo * pooled[None, :]
