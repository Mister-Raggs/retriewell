"""retriewell must reproduce the paper's numbers from the same per-query ranks (public Flickr30k data).

Fixtures: Flickr30k 1k text-to-image ranks (0-based rank of the gold image per caption, and each caption's image) of
two public OpenCLIP models, and of ViT-B/32 fine-tuning recipes R0 and R2 with 10 seeds each.
"""
from pathlib import Path

import numpy as np
import pytest

import retriewell as rw

DATA = Path(rw.__file__).parent / 'data'


def load(model):
    z = np.load(DATA / f'flickr1k-t2i-{model}.npz')
    return rw.hits_from_ranks(z['t2i'], 1), z['owner']


def seeds():
    z = np.load(DATA / 'flickr1k-t2i-B32-R0-R2-10seeds.npz')
    return rw.hits_from_ranks(z['R0']), rw.hits_from_ranks(z['R2']), z['owner']


def test_flickr_pair_matches_paper():
    a, owner = load('ViT-B-16__laion2b_s34b_b88k')
    b, owner_b = load('ViT-B-16__openai')
    assert (owner == owner_b).all() and len(a) == 5000 and len(np.unique(owner)) == 1000
    r = rw.compare(a, b, owner, names=('laion2b', 'openai'), unit='image', scale=100)
    assert r.mean_a == pytest.approx(69.78) and r.mean_b == pytest.approx(59.2)
    assert r.diff == pytest.approx(10.58, abs=1e-9)
    assert r.se_naive == pytest.approx(0.6891354740109582, rel=1e-9)
    assert r.se_test == pytest.approx(0.9102154097201893, rel=1e-9)   # balanced groups: CR2 == the paper's CR1
    assert r.icc_diff == pytest.approx(0.1860682822446978, rel=1e-9)
    assert r.detectable_gap == pytest.approx(2.5486, abs=0.01)           # paper: 2.8 x SE; now t on 999 df
    assert r.verdict == rw.A_BETTER and r.single_run


def test_seed_analysis_matches_paper():
    """Recipes R0 vs R2, 10 seeds each (paper Table 3 and the findings' seed analysis)."""
    R0, R2, owner = seeds()
    r = rw.compare(R0, R2, owner, unit='image', scale=100)
    assert r.n_seeds == (10, 10)
    assert r.diff == pytest.approx(-0.28, abs=1e-9)
    assert r.se_seed == pytest.approx(0.15966631871917603, rel=1e-9)
    assert r.se_test == pytest.approx(0.1739651225500786, rel=1e-9)
    assert r.se_total_upper == pytest.approx(0.23612961948302327, rel=1e-9)
    assert r.se_seed < r.se_total < r.se_total_upper
    assert r.verdict == rw.INCONCLUSIVE


def test_test_only_variance_matches_brute_force_and_ignores_seed_order():
    R0, R2, owner = seeds()
    A, B = R0 * 100, R2 * 100; g = np.unique(owner, return_inverse=True)[1]; n, k = A.shape[1], g.max() + 1
    w = 1 / (1 - np.bincount(g) / n)
    tot = lambda r: np.bincount(g, r - r.mean())
    TA, TB = [tot(r) for r in A], [tot(r) for r in B]
    dot = lambda x, y: float((x * y * w).sum())
    aa = np.mean([dot(TA[i], TA[j]) for i in range(10) for j in range(10) if i != j])
    bb = np.mean([dot(TB[i], TB[j]) for i in range(10) for j in range(10) if i != j])
    ab = np.mean([dot(TA[i], TB[j]) for i in range(10) for j in range(10)])
    expected = (aa - 2 * ab + bb) / n ** 2
    r = rw.compare(R0, R2, owner, scale=100)
    assert r.se_test_only ** 2 == pytest.approx(expected, rel=1e-9)
    p = np.random.default_rng(0).permutation(10)
    assert rw.compare(R0[p], R2[p[::-1]], owner, scale=100).se_total == pytest.approx(r.se_total, rel=1e-12)


def test_single_seed_pair_points_the_wrong_way_but_is_not_claimed():
    R0, R2, owner = seeds()
    r = rw.compare(R0[3], R2[3], owner, scale=100)
    assert r.diff > 0 > rw.compare(R0, R2, owner, scale=100).diff
    assert not r.significant


def test_consistency_on_flickr():
    a, owner = load('ViT-B-16__laion2b_s34b_b88k')
    c = rw.consistency(a, owner, scale=100)
    assert c.n_items == 1000 and c.mean == pytest.approx(69.78)
    assert c.worst_of_k < c.mean < c.best_of_k
