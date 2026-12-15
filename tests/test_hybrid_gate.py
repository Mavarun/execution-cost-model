"""Slice 14: hybrid_gate_states = shared pooled gate AND the sleeve's own (stricter) CUSUM."""

import numpy as np
import pytest

from execution_cost.alpha import AlphaParams, simulate_alpha_path, simulate_regime_path
from execution_cost.decay_gate import (
    CusumGateParams, cusum_gate_states, hybrid_gate_states, ic_record, pooled_ic_record,
)

GP = CusumGateParams(arl0=2520.0, ref_bars=1260)
BASE = AlphaParams(n=5040)


def _sleeves(dead: int | None, switch_at: int = 2520, k: int = 4, seed: int = 7):
    out = []
    for j in range(k):
        if j == dead:
            out.append(simulate_regime_path(BASE, AlphaParams(n=5040, ic=0.0), switch_at=switch_at, seed=seed * 10 + j))
        else:
            out.append(simulate_alpha_path(BASE, seed=seed * 10 + j))
    return out


def test_hybrid_is_the_and_of_pooled_and_own_gate_at_k_times_the_arl():
    paths = _sleeves(dead=0)
    start = 1260
    pooled_on = cusum_gate_states(pooled_ic_record(paths), start, GP)
    own = cusum_gate_states(ic_record(paths[0]), start, CusumGateParams(arl0=4 * 2520.0, ref_bars=1260))
    h = hybrid_gate_states(ic_record(paths[0]), pooled_on, start, GP, k=4)
    assert np.array_equal(h, own * pooled_on)
    assert set(np.unique(h)) <= {0.0, 1.0} and h.size == 5040 - start


def test_hybrid_switches_off_a_dying_sleeve_the_pooled_gate_misses():
    # the dead sleeve's own alarm fires after the break while the pooled gate (diluted 1/4) need not
    hits = 0
    for seed in range(5):
        paths = _sleeves(dead=0, seed=seed)
        pooled_on = cusum_gate_states(pooled_ic_record(paths), 1260, GP)
        h = hybrid_gate_states(ic_record(paths[0]), pooled_on, 1260, GP, k=4)
        post = slice(2520 - 1260, None)
        hits += h[post].mean() < pooled_on[post].mean()
    assert hits >= 3


def test_hybrid_never_on_when_pooled_is_off_and_k1_uses_the_same_arl():
    paths = _sleeves(dead=None)
    rec = ic_record(paths[1])
    off = np.zeros(5040 - 1260)
    assert not hybrid_gate_states(rec, off, 1260, GP, k=1).any()
    on = np.ones(5040 - 1260)
    assert np.array_equal(hybrid_gate_states(rec, on, 1260, GP, k=1), cusum_gate_states(rec, 1260, GP))


def test_validation():
    rec = ic_record(_sleeves(dead=None)[0])
    with pytest.raises(ValueError):
        hybrid_gate_states(rec, np.ones(10), 1260, GP, k=4)
    with pytest.raises(ValueError):
        hybrid_gate_states(rec, np.ones(5040 - 1260), 1260, GP, k=0)
