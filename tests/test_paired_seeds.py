"""Matched (paired) seeds: explicit pairing, the matched-seed warning, and the four regimes a design can be in."""
import numpy as np
import pytest

import retriewell as rw
from retriewell.compare import _test_only_var, _test_only_var_jackknife


def simulate(rng, rho, S=5, G=200, m=5, gap=0.0, interaction=0.0):
    """Binary hits for two recipes. Seed i of A and seed i of B share their seed effects with correlation rho
    (rho=0: independent seeds); `interaction` adds a recipe-by-item effect with mean zero."""
    g = np.repeat(np.arange(G), m); base = rng.normal(0, 1.0, G)[g] + rng.normal(0, 0.7, G * m)
    r = rng.normal(0, interaction, G)[g] if interaction else 0.0
    def effects():
        za, zb = rng.normal(size=(2, S, 1)), rng.normal(size=(2, S, G))
        mix = lambda z0, z1: rho * z0 + np.sqrt(1 - rho ** 2) * z1
        return za, zb, mix
    (za0, za1), (zw0, zw1), mix = effects()
    a = lambda z: 0.15 * z; w = lambda z: 0.6 * z
    A = rng.random((S, G * m)) < 1 / (1 + np.exp(-(base + r / 2 + a(za0) + w(zw0)[:, g])))
    B = rng.random((S, G * m)) < 1 / (1 + np.exp(-(base - r / 2 + gap + a(mix(za0, za1)) + w(mix(zw0, zw1))[:, g])))
    return A.astype(float), B.astype(float), g


@pytest.mark.parametrize('rho', [0.9, -0.9])
def test_matched_seeds_trigger_a_warning(rho):
    A, B, g = simulate(np.random.default_rng(1), rho)
    r = rw.compare(A, B, g, scale=100)
    assert any('look matched' in x for x in r.warnings)
    assert not any('look matched' in x for x in rw.compare(A, B, g, scale=100, paired_seeds=True).warnings)


def test_independent_seeds_do_not_warn():
    hits = 0
    for s in range(20):
        A, B, g = simulate(np.random.default_rng(100 + s), 0.0)
        hits += any('look matched' in x for x in rw.compare(A, B, g, scale=100).warnings)
    assert hits <= 1


def test_paired_components_match_their_definitions():
    A, B, g = simulate(np.random.default_rng(2), 0.7, S=6)
    r = rw.compare(A, B, g, paired_seeds=True)
    D = A - B
    assert r.se_seed ** 2 == pytest.approx(D.mean(1).var(ddof=1) / 6, rel=1e-12)      # s^2_{A-B} / S
    n = A.shape[1]; w = 1 / (1 - np.bincount(g) / n)
    T = [np.bincount(g, x - x.mean()) for x in D]
    brute = np.mean([float((T[i] * T[j] * w).sum()) for i in range(6) for j in range(6) if i != j]) / n ** 2
    assert _test_only_var(A, B, g, w, True) == pytest.approx(brute, rel=1e-12)          # sum_{s != t} <D_s, D_t>


def test_independent_limit_paired_and_unpaired_agree_on_average():
    rng = np.random.default_rng(3); p, u = [], []
    for _ in range(200):
        A, B, g = simulate(rng, 0.0, interaction=0.8)
        p.append(rw.compare(A, B, g, paired_seeds=True).se_total ** 2)
        u.append(rw.compare(A, B, g).se_total ** 2)
    assert np.mean(p) == pytest.approx(np.mean(u), rel=0.15)


@pytest.mark.parametrize('rho', [0.8, -0.8])
def test_declared_pairing_keeps_the_error_rate(rho):
    """Recipes equal on average with a recipe-by-item effect: declared pairing stays near 5%; ignoring negative
    pairing would be anti-conservative, ignoring positive pairing conservative."""
    rng = np.random.default_rng(4 if rho > 0 else 5); paired, unpaired = [], []
    for _ in range(300):
        A, B, g = simulate(rng, rho, interaction=0.5)
        paired.append(rw.compare(A, B, g, paired_seeds=True).p_value < 0.05)
        unpaired.append(rw.compare(A, B, g).p_value < 0.05)
    assert np.mean(paired) <= 0.09
    if rho > 0:
        assert np.mean(unpaired) <= np.mean(paired) + 0.02


def test_jackknife_needs_three_seeds_or_pairs():
    A, B, g = simulate(np.random.default_rng(6), 0.0, S=3)
    n = A.shape[1]; w = 1 / (1 - np.bincount(g) / n)
    v = _test_only_var_jackknife(A, B, g, w, False)
    assert v is not None and v > 0 and np.isfinite(v)
    assert _test_only_var_jackknife(A[:2], B[:2], g, w, True) is None
