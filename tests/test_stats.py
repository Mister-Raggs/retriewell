import json

import numpy as np
import pytest

import retriewell as rw
from retriewell.stats import _bootstrap_se, cluster_se, critical, effective_groups, group_index, icc1, naive_se, t_ppf


def clustered(rng, k, m, icc, mean=0.0):
    """k groups of m queries with a known intraclass correlation (unit total variance)."""
    u = rng.normal(0, np.sqrt(icc), k).repeat(m)
    return mean + u + rng.normal(0, np.sqrt(1 - icc), k * m), np.arange(k).repeat(m)


def test_singletons_reduce_to_naive():
    v = np.random.default_rng(0).normal(size=200)
    assert cluster_se(v, np.arange(200)) == pytest.approx(naive_se(v), rel=1e-12)


def test_balanced_cr2_equals_cr1():
    v, g = clustered(np.random.default_rng(1), 50, 4, 0.3)
    k = 50; t = np.bincount(g, v - v.mean())
    assert cluster_se(v, g) == pytest.approx(np.sqrt(k / (k - 1) * (t ** 2).sum()) / len(v), rel=1e-12)


@pytest.mark.parametrize('df,expected', [(1, 12.7062047), (5, 2.5705818), (10, 2.2281389), (30, 2.0422725)])
def test_t_quantiles(df, expected):
    assert t_ppf(0.975, df) == pytest.approx(expected, abs=1e-6)
    assert critical(float('inf')) == pytest.approx(1.959964, abs=1e-6)


def test_group_labels():
    assert list(group_index(['img9', 'img1', 'img9', 'img5'])) == [2, 0, 2, 1]
    assert len(set(group_index([1, 1.0, 2]))) == 2                      # 1 and 1.0: same group
    assert len(set(group_index([1, '1', 2]))) == 3                      # 1 and '1': different
    for bad in ([1, None, 2], [1.0, float('nan')], [[1, 2], [3, 4]]):
        with pytest.raises(ValueError):
            group_index(bad)


def test_effective_groups():
    assert effective_groups(np.arange(10).repeat(5)) == pytest.approx(10)
    g = np.r_[np.zeros(80, int), np.arange(1, 100)]
    assert effective_groups(g) == pytest.approx(179 ** 2 / 6499)          # one group of 80 + 99 singletons


def test_icc_recovered():
    rng = np.random.default_rng(1)
    assert np.mean([icc1(*clustered(rng, 300, 5, 0.4)) for _ in range(50)]) == pytest.approx(0.4, abs=0.03)


def test_bootstrap_agrees_with_cluster_se():
    v, g = clustered(np.random.default_rng(3), 500, 5, 0.3)
    assert _bootstrap_se(v, g, reps=2000) == pytest.approx(cluster_se(v, g), rel=0.1)


def null_rate(make, reps, rng):
    return np.mean([rw.compare(*make(rng)).significant for _ in range(reps)])


def test_single_run_calibrated():
    """ICC 0.5, 5 queries per item: about 5% false detections clustered; the naive interval would give ~26%."""
    def make(rng):
        v, g = clustered(rng, 200, 5, 0.5)
        return v, np.zeros_like(v), g
    assert 0.025 < null_rate(make, 500, np.random.default_rng(2)) < 0.08


def test_unbalanced_groups_calibrated():
    """One group of 80 plus 99 singletons: CR1 with z covered only 74%; CR2 with t(G_eff - 1) must hold ~5%."""
    g = np.r_[np.zeros(80, int), np.arange(1, 100)]
    def make(rng):
        u = rng.normal(0, 1, 100)[g]; v = u + rng.normal(0, 1, len(g))
        return v, np.zeros_like(v), g
    assert null_rate(make, 600, np.random.default_rng(3)) < 0.08


@pytest.mark.parametrize('n_seeds,limit', [(2, 0.07), (3, 0.08), (5, 0.08)])
def test_few_seeds_calibrated(n_seeds, limit):
    """Equal systems, seed noise twice the test noise: false detections must stay near 5% (z gave 9-19%)."""
    k, m = 300, 5; g = np.arange(k).repeat(m)
    def make(rng):
        item = rng.normal(0, 1, k).repeat(m)
        run = lambda: item + rng.normal(0, 1, k * m) + rng.normal(0, 0.12)
        return np.stack([run() for _ in range(n_seeds)]), np.stack([run() for _ in range(n_seeds)]), g
    assert null_rate(make, 400, np.random.default_rng(n_seeds)) < limit


def test_verdicts_are_directional():
    rng = np.random.default_rng(4); k, m = 300, 10; g = np.arange(k).repeat(m); base = rng.normal(0, 1, k * m)
    assert rw.compare(base + 0.3 + rng.normal(0, 0.5, k * m), base, g).verdict == rw.A_BETTER
    assert rw.compare(base, base + 0.3 + rng.normal(0, 0.5, k * m), g).verdict == rw.B_BETTER
    assert rw.compare(base, base + 0.3, g, higher_is_better=False).verdict == rw.A_BETTER
    assert rw.compare(base + rng.normal(0, 0.5, k * m), base, g).verdict == rw.INCONCLUSIVE


def test_not_established():
    """Item-level gaps, no within-item spread: naive SE shrinks by sqrt(m), clustered does not."""
    rng = np.random.default_rng(5); k, m = 100, 10
    item = rng.normal(0, 1, k); item -= item.mean(); item /= item.std(ddof=1)
    d = (item + 0.12).repeat(m)
    r = rw.compare(d, np.zeros_like(d), np.arange(k).repeat(m))
    assert r.verdict == rw.NOT_ESTABLISHED and r.design_effect == pytest.approx(m, rel=0.02)


def test_equivalence():
    rng = np.random.default_rng(6); k, m = 2000, 5; g = np.arange(k).repeat(m)
    base = rng.normal(0, 1, k * m); other = base + rng.normal(0, 0.3, k * m)
    assert rw.compare(other, base, g, sesoi=0.05).verdict == rw.EQUIVALENT
    assert rw.compare(other, base, g).verdict == rw.INCONCLUSIVE


def test_input_guards():
    with pytest.raises(ValueError):
        rw.compare(np.zeros(5), np.zeros(6), range(5))
    with pytest.raises(ValueError):
        rw.compare(np.zeros(5), np.zeros(5), range(4))
    with pytest.raises(ValueError, match='NaN'):
        rw.compare(np.array([0, 1, np.nan, 1.]), np.zeros(4), [0, 0, 1, 1])
    with pytest.raises(ValueError, match='2 groups'):
        rw.compare(np.ones(4), np.zeros(4), [7, 7, 7, 7])
    with pytest.raises(ValueError, match='pair'):
        rw.compare(np.ones(4), np.zeros(4), [0, 0, 1, 1], names='ours')
    with pytest.raises(ValueError, match='1-D'):
        rw.compare(np.ones(4), np.zeros(4), [(0, 1), (0, 1), (1, 1), (1, 2)])


def test_warnings_for_misaligned_inputs():
    rng = np.random.default_rng(7); k, m = 300, 5; g = np.arange(k).repeat(m)
    item = rng.normal(0, 1, k).repeat(m); a = item + rng.normal(0, 1, k * m); b = item + rng.normal(0, 1, k * m)
    shuffled = rng.permutation(g)
    assert any('same order' in w for w in rw.compare(a, b, shuffled).warnings)
    assert not any('same order' in w for w in rw.compare(a, b, g).warnings)
    A = np.stack([item + rng.normal(0, 1, k * m) for _ in range(3)]); A[1] = rng.permutation(A[1])
    assert any('barely agree' in w for w in rw.compare(A, A[::-1] + 0.1, g).warnings)


def test_to_dict_is_strict_json():
    r = rw.compare(np.ones(6), np.ones(6), [0, 0, 1, 1, 2, 2])
    json.dumps(r.to_dict(), allow_nan=False)


def test_bell_mccaffrey_df():
    from retriewell.stats import bm_df
    assert bm_df(np.arange(10).repeat(5)) == pytest.approx(9)
    assert bm_df(np.arange(50)) == pytest.approx(49)
    g = np.r_[np.zeros(30, int), np.arange(1, 40).repeat(2)]
    n = len(g); X = np.ones((n, 1)); H = X @ X.T / n; cols = []
    for j in range(g.max() + 1):                                  # brute force: G'G with CR2 adjustment matrices
        idx = np.flatnonzero(g == j); Hjj = H[np.ix_(idx, idx)]
        w, V = np.linalg.eigh(np.eye(len(idx)) - Hjj); A = V @ np.diag(w ** -0.5) @ V.T
        col = (np.eye(n) - H)[:, idx] @ A @ X[idx] / n; cols.append(col.ravel())
    M = np.array(cols) @ np.array(cols).T; lam = np.linalg.eigvalsh(M)
    assert bm_df(g) == pytest.approx(lam.sum() ** 2 / (lam ** 2).sum(), rel=1e-9)


def test_extreme_t_quantiles_and_p_values():
    from retriewell.stats import p_value
    assert t_ppf(0.9999, 1) == pytest.approx(3183.0988, rel=1e-6)
    assert t_ppf(0.975, 0.5) == pytest.approx(164.5577, rel=1e-4)
    assert p_value(2.2281389, 10) == pytest.approx(0.05, abs=1e-7)
    assert 0 < p_value(12, 5) < 1e-4


def test_large_integer_and_missing_labels():
    import decimal
    assert len(set(group_index([2 ** 60, 2 ** 60 + 1, 2 ** 60]))) == 2
    with pytest.raises(ValueError):
        group_index([1, decimal.Decimal('NaN')])


def test_no_grouping_never_says_not_established():
    """With one query per group the naive and grouped tests are the same t-test: NOT_ESTABLISHED is impossible."""
    rng = np.random.default_rng(8)
    for _ in range(300):
        x = rng.normal(0.3, 1, 50)
        assert rw.compare(x, np.zeros(50), np.arange(50)).verdict != rw.NOT_ESTABLISHED


def test_estimand_and_p_value():
    rng = np.random.default_rng(9); k, m = 300, 5; g = np.arange(k).repeat(m); item = rng.normal(0, 1, k).repeat(m)
    A = np.stack([item + 0.1 + rng.normal(0, 1, k * m) + rng.normal(0, 0.1) for _ in range(5)])
    B = np.stack([item + rng.normal(0, 1, k * m) + rng.normal(0, 0.1) for _ in range(5)])
    recipe, ckpt = rw.compare(A, B, g), rw.compare(A, B, g, estimand='checkpoints')
    assert recipe.estimand == 'recipe' and ckpt.estimand == 'checkpoints'
    assert ckpt.se_total == pytest.approx(ckpt.se_test) and recipe.se_total > ckpt.se_total
    assert 'training luck' in recipe.question and 'these particular' in ckpt.question
    assert 0 <= recipe.p_value <= 1 and (recipe.p_value < 0.05) == recipe.significant


def test_degenerate_and_dominated_designs_warn():
    r = rw.compare(np.ones(10), np.zeros(10), np.arange(5).repeat(2))
    assert any('no noise' in w for w in r.warnings)
    g = np.r_[np.zeros(990, int), np.arange(1, 11)]
    r = rw.compare(np.random.default_rng(0).normal(size=1000), np.zeros(1000), g)
    assert any('unreliable' in w for w in r.warnings)
    with pytest.raises(ValueError, match='scale'):
        rw.compare(np.ones(4), np.zeros(4), [0, 0, 1, 1], scale=float('nan'))
    with pytest.raises(ValueError, match='same queries'):
        rw.compare([[1, 0, 1], [1, 0]], [[0, 0, 1], [1, 1, 0]], [0, 1, 2])


def test_plan_catches_unit_mismatch_and_bad_input():
    rng = np.random.default_rng(10); g = np.arange(200).repeat(5)
    pilot = rw.compare(rng.uniform(size=1000), rng.uniform(size=1000), g)          # 0-1 scale
    with pytest.raises(ValueError, match='0-1 scale'):
        rw.plan(0.5 * 100, comparison=pilot)
    with pytest.raises(ValueError):
        rw.plan(1.0, se_test=float('nan'))
    with pytest.raises(ValueError):
        rw.plan(1.0, se_test=0.1, seed_sd=-0.5)
    json.dumps(rw.plan(1.0, se_test=0.1, seed_sd=0.2).to_dict(), allow_nan=False)
    json.dumps(rw.consistency(np.ones(10), np.arange(5).repeat(2)).to_dict(), allow_nan=False)


def test_flickr_loader_order_mismatch_is_flagged():
    from pathlib import Path
    d = Path(rw.__file__).parent / 'data'
    z = np.load(d / 'flickr1k-t2i-ViT-B-16__laion2b_s34b_b88k.npz'); a = rw.hits_from_ranks(z['t2i']); own = z['owner']
    b = rw.hits_from_ranks(np.load(d / 'flickr1k-t2i-ViT-B-16__openai.npz')['t2i'])
    order = np.lexsort((own, np.concatenate([np.arange(c) for c in np.bincount(own)])))   # caption-major scores
    assert any('loader mismatch' in w for w in rw.compare(a[order], b[order], own).warnings)
    assert not any('loader mismatch' in w for w in rw.compare(a, b, own).warnings)


def test_crossed_grouping_calibrated():
    """Items x wording templates, effects on both: one-way grouping gave 18-35% false detections, two-way ~5%."""
    def make(rng):
        items, temps = [], []
        for i in range(150):
            ts = rng.choice(20, 10, replace=False); items += [i] * 10; temps += list(ts)
        items, temps = np.array(items), np.array(temps)
        d = rng.normal(0, 1, 150)[items] + rng.normal(0, 0.6, 20)[temps] + rng.normal(0, 1, len(items))
        return d, items, temps
    rng = np.random.default_rng(11); one = two = 0
    for _ in range(300):
        d, it, tp = make(rng)
        one += rw.compare(d, np.zeros_like(d), it).significant
        two += rw.compare(d, np.zeros_like(d), it, crossed=tp).significant
    assert one / 300 > 0.15 and two / 300 < 0.08
    r = rw.compare(d, np.zeros_like(d), it, crossed=tp, unit='item', crossed_unit='template')
    assert r.n_groups_crossed == 20 and 'two-way' in r.sentence()
    with pytest.raises(ValueError, match='crossed'):
        rw.compare(d, np.zeros_like(d), it, crossed=tp[:-1])


def test_group_weighting():
    rng = np.random.default_rng(12); g = np.repeat(np.arange(40), rng.integers(1, 12, 40)); x = rng.normal(0.2, 1, len(g))
    r = rw.compare(x, np.zeros_like(x), g, weight='group')
    means = np.bincount(g, x) / np.bincount(g)
    assert r.diff == pytest.approx(means.mean()) and r.se_total == pytest.approx(means.std(ddof=1) / np.sqrt(40))
    assert r.df == pytest.approx(39) and r.n_queries == len(g) and 'weighted equally' in r.sentence()
    assert not any('own item' in w for w in r.warnings)


def test_gallery_bootstrap():
    rng = np.random.default_rng(13); items, per = 200, 5; own = np.arange(items).repeat(per)
    def sim(noise):
        s = rng.normal(0, 1, (items * per, items)).astype(np.float32); s[np.arange(items * per), own] += noise
        return s
    a, b = sim(2.6), sim(2.4)
    r = rw.gallery_bootstrap(a, b, own, reps=300)
    fixed = rw.compare_crossmodal({'a': a, 'b': b}, own).rows[0].comparison
    assert r.diff == pytest.approx(fixed.diff) and r.se_fixed == pytest.approx(fixed.se_test)
    assert 0.8 < r.ratio < 2 and r.ci[0] < r.diff < r.ci[1]
    json.dumps(r.to_dict(), allow_nan=False)
    with pytest.raises(ValueError):
        rw.gallery_bootstrap(a, b[:, :-1], own)


def test_round3_compare_fixes():
    rng = np.random.default_rng(20); k, m = 200, 5; g = np.arange(k).repeat(m); item = rng.normal(0, 1, k).repeat(m)
    edge = rng.normal(0, 0.8, k).repeat(m)                                  # A is better on some items, worse on others
    run = lambda e=0.0: item + e + rng.normal(0, 1, k * m) + rng.normal(0, 0.2)
    A = np.stack([run(edge) for _ in range(5)]); B = np.stack([run() for _ in range(5)])
    ck = rw.compare(A, B, g, estimand='checkpoints')
    assert ck.se_test_only is not None and ck.se_total == pytest.approx(ck.se_test)     # se_test_only for both
    assert any("estimand='recipe' needs several seeds" in w for w in rw.compare(A[0], B[0], g, estimand='recipe').warnings)
    assert rw.compare(A, B, g).estimand == 'recipe' and rw.compare(A[0], B[0], g).estimand == 'checkpoints'
    with pytest.raises(ValueError, match='seeds in columns'):
        rw.compare(A.T, B.T, g)
    assert any('drop scale' in w for w in rw.compare(A * 100, B * 100, g, scale=100).warnings)
    tp = np.tile(np.arange(m), k)
    assert any('same as the' in w for w in rw.compare(A, B, g, crossed=g).warnings)
    assert any('single template' in w for w in rw.compare(A, B, g, crossed=np.zeros(k * m)).warnings)
    few = rw.compare(A[0], B[0], g, crossed=tp)
    assert any('conservative' in w for w in few.warnings) and 'two-way' in few.sentence()
    gw = rw.compare(A[0], B[0], g[: k * m], weight='group')
    assert 'independent' not in str(gw) and 'means of item means' in str(gw)
    small = rw.compare(A[0][:100], B[0][:100], g[:100], weight='group')
    assert any('approximate' in w for w in small.warnings)


def test_deterministic_system_is_calibrated():
    """A seeded system vs a fixed baseline (BM25-like), equal in expectation: about 5% false detections."""
    k, m = 300, 5; g = np.arange(k).repeat(m)
    def make(rng):
        item = rng.normal(0, 1, k).repeat(m)
        A = np.stack([item + rng.normal(0, 1, k * m) + rng.normal(0, 0.15) for _ in range(5)])
        return A, item + rng.normal(0, 1, k * m)
    rng = np.random.default_rng(21); hits = 0
    for _ in range(300):
        A, b = make(rng)
        r = rw.compare(A, b, g, deterministic=(False, True))
        hits += r.significant
    assert hits / 300 < 0.08
    assert not any('assumed for the other' in w for w in r.warnings) and r.se_test_only is not None
