"""Slice 12: the signal-edge record a CUSUM can watch instead of the strategy's net PnL."""

from dataclasses import replace

import numpy as np
import pytest

from execution_cost.alpha import AlphaParams, simulate_alpha_path, simulate_regime_path
from execution_cost.decay_gate import CusumGateParams, cusum_gate_states, ic_record


def test_definition_and_timing():
    p = simulate_alpha_path(AlphaParams(n=400), seed=3)
    x = ic_record(p)
    assert x.shape == p.returns.shape and x[0] == 0.0  # target[0] = 0
    np.testing.assert_allclose(x, p.target * p.returns / p.daily_vol)
    # target[t] is built from signal[t-1]: changing returns[t] moves only x[t]
    r2 = p.returns.copy()
    r2[200] += 1.0
    x2 = ic_record(replace(p, returns=r2))
    assert np.flatnonzero(x2 != x).tolist() == [200]


def test_mean_tracks_the_ic():
    base = AlphaParams(n=40_000)
    alive = ic_record(simulate_alpha_path(base, seed=1)).mean()
    dead = ic_record(simulate_alpha_path(replace(base, ic=0.0), seed=1)).mean()
    assert alive > 0.05 and abs(dead) < 0.01
    # and the per-bar Sharpe of the edge beats the per-bar IC because tanh(s) loads on the factor
    x = ic_record(simulate_alpha_path(base, seed=2))
    assert x.mean() / x.std() > 0.08


def test_gate_turns_off_after_a_decay_on_the_ic_record():
    before, after = AlphaParams(n=8000), AlphaParams(n=8000, ic=0.0)
    p = simulate_regime_path(before, after, switch_at=4000, seed=5)
    on = cusum_gate_states(ic_record(p), 2000, CusumGateParams(arl0=2520.0, ref_bars=1260))
    assert on[:2000].mean() > 0.5 and on[2000:].mean() < on[:2000].mean()


def test_rejects_non_positive_vol():
    p = simulate_alpha_path(AlphaParams(n=50), seed=0)
    with pytest.raises(ValueError):
        ic_record(replace(p, daily_vol=np.zeros(50)))
