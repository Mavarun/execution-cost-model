"""Slice-15 leave-one-out divergence gate and the pruned pooled gate, on synthetic edge records."""

import numpy as np
import pytest

from execution_cost.decay_gate import (
    CusumGateParams, cusum_gate_states, loo_divergence_states, loo_pruned_gate_states,
    pruned_pooled_record,
)

GP = CusumGateParams(arl0=2520.0, ref_bars=1260)
START, N, MU = 1260, 5040, 0.15


def _records(seed, dead=(), common_at=None, die_at=2520):
    rng = np.random.default_rng(seed)
    recs = []
    for j in range(4):
        x = rng.normal(0.0, 1.0, N)
        mean = np.full(N, MU)
        if j in dead:
            mean[die_at:] = 0.0
        if common_at is not None:
            mean[common_at:] = 0.0
        recs.append(x + mean)
    return recs


def test_lone_death_switches_off_that_sleeve_only_most_of_the_time():
    caught, live_off = 0, []
    for s in range(8):
        on = loo_divergence_states(_records(s, dead=(0,)), START, GP)
        post = slice(2520 - START + 600, None)
        caught += on[0, post].mean() < 0.5
        live_off.append(1 - on[1:, post].mean())
    assert caught >= 6 and np.mean(live_off) < 0.2


def test_common_death_does_not_move_the_loo_statistic_but_the_pooled_part_fires():
    recs = _records(3, common_at=2520)
    loo = loo_divergence_states(recs, START, GP)
    both = loo_pruned_gate_states(recs, START, GP)
    assert loo[:, 2520 - START:].mean() > 0.8
    assert both[:, -500:].mean() < 0.2


def test_pruned_pool_drops_off_sleeves_and_equals_plain_pool_when_all_on():
    recs = _records(1)
    on = np.ones((4, N - START))
    assert np.allclose(pruned_pooled_record(recs, on, START), pooled_ic_record_like(recs))
    on[0] = 0.0
    pr = pruned_pooled_record(recs, on, START)
    assert np.allclose(pr[START:], np.mean(np.vstack(recs[1:]), axis=0)[START:])
    assert np.allclose(pr[:START], pooled_ic_record_like(recs)[:START])
    allo = np.zeros((4, N - START))
    assert np.allclose(pruned_pooled_record(recs, allo, START), pooled_ic_record_like(recs))


def pooled_ic_record_like(recs):
    return np.mean(np.vstack(recs), axis=0)


def test_overlay_is_loo_and_pooled_and_validation():
    recs = _records(5, dead=(2,))
    loo = loo_divergence_states(recs, START, GP)
    pooled = cusum_gate_states(pruned_pooled_record(recs, loo, START), START, GP)
    assert np.array_equal(loo_pruned_gate_states(recs, START, GP), loo * pooled[None, :])
    with pytest.raises(ValueError):
        loo_divergence_states(recs[:1], START, GP)
    with pytest.raises(ValueError):
        loo_divergence_states(recs, 10, GP)
    with pytest.raises(ValueError):
        pruned_pooled_record(recs, np.ones((3, N - START)), START)


def test_non_positive_reference_keeps_the_gate_on():
    rng = np.random.default_rng(0)
    recs = [rng.normal(-0.1, 1.0, N) for _ in range(4)]
    assert loo_divergence_states(recs, START, GP).min() == 1.0


def test_zero_centring_is_the_default_and_ref_is_available():
    recs = _records(7)
    assert np.array_equal(loo_divergence_states(recs, START, GP), loo_divergence_states(recs, START, GP, center="zero"))
    ref = loo_divergence_states(recs, START, GP, center="ref")
    assert ref.shape == (4, N - START)
    # a sleeve whose alive edge sits above the others' is never flagged by zero-centring for being higher
    hi = [r + (0.2 if j == 0 else 0.0) for j, r in enumerate(recs)]
    assert loo_divergence_states(hi, START, GP)[0].min() == 1.0
    with pytest.raises(ValueError):
        loo_divergence_states(recs, START, GP, center="median")
