"""Compare two systems on per-query scores, with queries grouped by item and (optionally) several seeds per system."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math

import numpy as np

from .stats import (bm_df, cluster_se, critical, effective_groups, group_index, icc1, naive_se, p_value,
                    power_multiplier, weighted_group_size)

QUESTIONS = {
    'recipe': 'is one training setup better than the other, allowing for training luck (seeds) and the test set?',
    'checkpoints': 'do these particular trained models differ, allowing for the test set only?',
}

A_BETTER, B_BETTER = 'a-better', 'b-better'
EQUIVALENT, NOT_ESTABLISHED, INCONCLUSIVE = 'equivalent', 'not-established', 'inconclusive'
VERDICTS = (A_BETTER, B_BETTER, EQUIVALENT, NOT_ESTABLISHED, INCONCLUSIVE)


@dataclass
class Comparison:
    """Result of :func:`compare`. All scores are on the scale given to :func:`compare`.

    se_naive        SE of the gap if every query were independent (what most papers implicitly assume)
    se_test         clustered SE of the (seed-averaged) gap: test-set sampling, plus query-level seed noise
    se_test_only    test-set sampling alone, estimated from 3+ seeds per system (None otherwise)
    se_seed         SE of the gap from training-seed noise (None for single runs)
    se_total        the SE behind the interval and the verdict
    df              degrees of freedom of the t critical value
    detectable_gap  for THIS pair on THIS test set, a true gap this large is detected 80% of the time (5% level)
    estimand        'recipe' (training luck counts as noise) or 'checkpoints' (only the test set does)
    """
    name_a: str
    name_b: str
    metric: str | None
    unit: str
    n_queries: int
    n_groups: int
    crossed_unit: str | None
    n_groups_crossed: int | None
    weight: str
    effective_groups: float
    mean_a: float
    mean_b: float
    diff: float
    se_naive: float
    se_test: float
    se_test_only: float | None
    se_seed: float | None
    se_total: float
    se_total_upper: float | None
    df: float
    p_value: float
    estimand: str
    level: float
    ci: tuple[float, float]
    ci_naive: tuple[float, float]
    icc_diff: float
    design_effect: float
    effective_n: float
    detectable_gap: float
    seed_sd: tuple[float | None, float | None]
    n_seeds: tuple[int, int]
    paired_seeds: bool
    sesoi: float | None
    higher_is_better: bool
    verdict: str
    warnings: list[str] = field(default_factory=list)
    deterministic: tuple[bool, bool] = (False, False)

    @property
    def significant(self) -> bool:
        return self.verdict in (A_BETTER, B_BETTER)

    @property
    def single_run(self) -> bool:
        return self.n_seeds == (1, 1)

    @property
    def question(self) -> str:
        q = QUESTIONS[self.estimand]
        return q + (f' (each {self.unit} weighted equally)' if self.weight == 'group' else '')

    def to_dict(self) -> dict:
        """Plain-JSON dictionary (NaN and inf become None)."""
        def clean(x):
            if isinstance(x, float) and not math.isfinite(x):
                return None
            if isinstance(x, (list, tuple)):
                return [clean(v) for v in x]
            return x
        return {k: clean(v) for k, v in asdict(self).items()}

    # ------------------------------------------------------------ text
    def _fmt(self, x, sign=False):
        return _f(x, sign, _decimals(self.se_total))

    def explanation(self) -> str:
        what = (f'grouped by {self.unit}' + (f' and {self.crossed_unit}' if self.crossed_unit else '')
                + (' and seeds' if self.estimand == 'recipe' and not self.single_run else ''))
        lo, hi = (self._fmt(v, True) for v in self.ci)
        if self.significant:
            winner, loser = (self.name_a, self.name_b) if self.verdict == A_BETTER else (self.name_b, self.name_a)
            scope = {('checkpoints', True): ' for these checkpoints (one run each: seed noise not measured)',
                     ('checkpoints', False): ' for these checkpoints (seed noise not counted)'}.get(
                         (self.estimand, self.single_run), '')
            return f'{winner} is better than {loser} on this test set, with queries {what}{scope}.'
        if self.verdict == EQUIVALENT:
            pct = round((1 - 2 * (1 - self.level)) * 100)
            return (f'the {pct}% interval lies within +/-{self._fmt(self.sesoi)}, the smallest gap you said '
                    'matters.')
        if self.verdict == NOT_ESTABLISHED:
            return (f'the gap would pass a test that treats queries as independent, but not with queries {what}. '
                    f'Do not claim it; the data are consistent with gaps from {lo} to {hi}.')
        return f'the data are consistent with gaps from {lo} to {hi}.'

    def sentence(self) -> str:
        """One sentence to paste into a paper."""
        metric = f' ({self.metric})' if self.metric else ''
        lo, hi = (self._fmt(v, True) for v in self.ci)
        if self.crossed_unit:
            how = (f'two-way cluster-robust SE over {self.n_groups:,} {self.unit}s and {self.n_groups_crossed:,} '
                   f'{self.crossed_unit}s, {self.n_queries:,} queries')
        elif self.weight == 'group':
            how = f'{self.n_groups:,} {self.unit}s weighted equally ({self.n_queries:,} queries)'
        elif self.n_queries == self.n_groups:
            how = f'{self.n_queries:,} queries treated as independent (one per {self.unit})'
        else:
            how = f'cluster-robust SE over {self.n_groups:,} {self.unit}s, {self.n_queries:,} queries'
        runs = ('single run per system' if self.single_run else
                f'{self.n_seeds[0]} and {self.n_seeds[1]} seeds{" (paired)" if self.paired_seeds else ""}'
                + (', seed noise included' if self.estimand == 'recipe' else ', seeds averaged'))
        return (f'{self.name_a} vs {self.name_b}{metric}: {self._fmt(self.diff, True)}, '
                f'{round(self.level * 100)}% CI [{lo}, {hi}], {_p_eq(self.p_value)} ({how}; {runs}); '
                f'a gap of {self._fmt(self.detectable_gap)} would be detected with 80% power.')

    def __str__(self) -> str:
        f = self._fmt
        higher = 'tied' if self.diff == 0 else (self.name_a if self.diff > 0 else self.name_b) + ' higher'
        group_w = self.weight == 'group'
        rows = [
            f'{self.name_a} vs {self.name_b}{f" ({self.metric})" if self.metric else ""}  '
            f'({self.n_queries:,} queries in {self.n_groups:,} {self.unit}s'
            + (f' x {self.n_groups_crossed:,} {self.crossed_unit}s' if self.crossed_unit else '')
            + (', each weighted equally' if group_w else '') + ')',
            f'  scores           {f(self.mean_a)} vs {f(self.mean_b)}   gap {f(self.diff, True)} ({higher})'
            + (f'   [means of {self.unit} means]' if group_w else ''),
            f'  question         {self.question}',
            f'  {round(self.level * 100)}% interval     [{f(self.ci[0], True)}, {f(self.ci[1], True)}], '
            f'{_p_eq(self.p_value)}'
            + ('' if group_w else
               f'   (if queries were independent: [{f(self.ci_naive[0], True)}, {f(self.ci_naive[1], True)}])'),
        ]
        if not group_w and self.se_naive > 0 and math.isfinite(self.design_effect):
            eff = min(self.effective_n, self.n_queries)
            rows.append(f'  grouping         widens the test-set error bars {math.sqrt(self.design_effect):.2f}x; '
                        f'~{eff:,.0f} effective independent queries (design effect {self.design_effect:.2f})')
        if not self.single_run:
            if self.se_test_only is not None:
                test = f'{f(self.se_test_only)} from the test set'
            else:
                test = f'{f(self.se_test)} from the test set (including query-level seed noise)'
            rows.append(f'  seed noise       SE {f(self.se_seed)} from seeds vs {test} '
                        f'({self.n_seeds[0]} and {self.n_seeds[1]} seeds)')
        rows += [f'  detectable gap   for this pair on this test set, a true gap of ~{f(self.detectable_gap)} '
                 'would be detected 80% of the time',
                 f'  verdict          {self.verdict.upper().replace("-", " ")}: {self.explanation()}']
        rows += [f'  note             {w}' for w in self.warnings]
        return '\n'.join(rows)


def _p(p) -> str:
    if p is None or not math.isfinite(p):
        return 'n/a'
    return '<0.0001' if p < 1e-4 else f'{p:.4f}' if p < 0.01 else f'{p:.3f}'


def _p_eq(p) -> str:
    return 'p < 0.0001' if p is not None and math.isfinite(p) and p < 1e-4 else f'p = {_p(p)}'


def _decimals(se: float) -> int:
    """Two significant digits of the standard error: 0.91 -> 2 decimals, 0.0037 -> 4."""
    return min(6, max(0, 1 - math.floor(math.log10(se)))) if se and math.isfinite(se) and se > 0 else 2


def _f(x, sign=False, d=2) -> str:
    if x is None or not math.isfinite(x):
        return 'n/a'
    return f'{x:+.{d}f}' if sign else f'{x:.{d}f}'


def _runs(x, name) -> np.ndarray:
    try:
        a = np.asarray(x, float)
    except (ValueError, TypeError):
        raise ValueError(f'{name} must be numeric, with every seed scoring the same queries') from None
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2 or a.shape[1] < 2:
        raise ValueError(f'{name} must have shape (n_queries,) or (n_seeds, n_queries), with at least 2 queries')
    if not np.isfinite(a).all():
        raise ValueError(f'{name} contains NaN or inf scores')
    if np.abs(a).max() > 1e150:
        raise ValueError(f'{name} has scores above 1e150; rescale them')
    return a


def _pair_sum(T, U, w):
    """sum over all (i, j) of sum_g w_g T[i, g] U[j, g]."""
    return float((T.sum(0) * U.sum(0) * w).sum())


def _test_only_var(A, B, g, w, paired):
    """Test-sampling variance of the seed-averaged gap with seed noise removed (all-pairs U-statistic).

    Every seed's centred group totals carry the same test-set signal but independent seed noise, so products of
    totals from DIFFERENT seeds keep only the shared part. All pairs are used, so seed order does not matter.
    """
    n = A.shape[1]; k = len(w)
    totals = lambda R: np.stack([np.bincount(g, r - r.mean(), minlength=k) for r in R])
    own = lambda T: float((T ** 2 * w).sum())
    if paired:
        T = totals(A - B); s = len(T)
        return (_pair_sum(T, T, w) - own(T)) / (s * (s - 1)) / n ** 2
    TA, TB = totals(A), totals(B); na, nb = len(TA), len(TB)
    # a single run (only allowed for a deterministic system) has no seed noise: its own product is exact
    aa = (_pair_sum(TA, TA, w) - own(TA)) / (na * (na - 1)) if na > 1 else own(TA)
    bb = (_pair_sum(TB, TB, w) - own(TB)) / (nb * (nb - 1)) if nb > 1 else own(TB)
    # Assumes the seeds of A and B are independent (order does not matter). Matched seeds must be declared with
    # paired_seeds=True, which also changes the seed-variance term; compare() warns when seeds look matched.
    return (aa - 2 * _pair_sum(TA, TB, w) / (na * nb) + bb) / n ** 2


def _test_only_var_jackknife(A, B, g, w, paired):
    """Delete-one-seed jackknife variance of the U-statistic above (for its degrees of freedom).

    Unpaired: seeds of A and of B are deleted in turn (needs 3+ seeds on a side to delete from it); paired: whole
    pairs are deleted (needs 3+ pairs). Returns None if no side can be jackknifed.
    """
    parts = []
    if paired:
        S = len(A)
        if S >= 3:
            v = np.array([_test_only_var(np.delete(A, i, 0), np.delete(B, i, 0), g, w, True) for i in range(S)])
            parts.append((S - 1) / S * ((v - v.mean()) ** 2).sum())
    else:
        for side in (0, 1):
            R = A if side == 0 else B
            if len(R) >= 3:
                v = np.array([_test_only_var(np.delete(A, i, 0) if side == 0 else A,
                                             np.delete(B, i, 0) if side == 1 else B, g, w, False) for i in range(len(R))])
                parts.append((len(R) - 1) / len(R) * ((v - v.mean()) ** 2).sum())
    return float(sum(parts)) if parts else None


def _matched_seed_signal(A, B, g):
    """How much more seed i of A agrees with seed i of B than with other seeds of B: item-level correlation of each
    seed's deviation from its system's seed average. Near 0 for independent seeds; clearly positive (or negative) if
    seeds are matched."""
    k = int(g.max()) + 1
    TA = np.stack([np.bincount(g, r - r.mean(), minlength=k) for r in A])
    TB = np.stack([np.bincount(g, r - r.mean(), minlength=k) for r in B])
    TA, TB = TA - TA.mean(0), TB - TB.mean(0)          # seed residuals: remove what every seed of a system shares
    c = np.corrcoef(TA, TB)[:len(A), len(A):]
    same = float(np.mean(np.diag(c))); other = float((c.sum() - np.trace(c)) / (c.size - len(A)))
    return same - other


def _satterthwaite(parts):
    """[(variance component, its degrees of freedom), ...] -> effective degrees of freedom."""
    num = sum(v for v, _ in parts) ** 2
    den = sum(v * v / d for v, d in parts if v > 0 and d > 0)
    return num / den if den > 0 else float('inf')


def compare(a, b, groups, *, names=('A', 'B'), unit='item', metric=None, scale=1.0, paired_seeds=False,
            sesoi=None, higher_is_better=True, level=0.95, estimand=None, crossed=None, crossed_unit='template',
            weight='query', deterministic=(False, False), note_ungrouped=True) -> Comparison:
    """Compare system A with system B.

    a, b    per-query scores, shape (n_queries,) for one run or (n_seeds, n_queries) for several training seeds.
            Both must list the same queries in the same order. Anything ``np.asarray`` accepts works.
    groups  one label per query: the image, video, scenario or topic it belongs to (see ``groups_from_qrels``).
    unit    what a group is called in the report ('image', 'video', 'scenario', 'topic').
    metric  name shown in the report, e.g. 'R@1'.
    scale   multiply scores before reporting (100 turns hit rates into R@k points). The CLI does this by default.
    paired_seeds  seed i of A and seed i of B share randomness (same seed and data order): use per-seed differences.
    sesoi   smallest gap that would matter to you, in the reported units (points if scale=100); enables the
            'equivalent' verdict (two one-sided tests).
    estimand  'recipe' asks whether the training setups differ, counting training luck as noise (needs several
            seeds; the default when there are seeds); 'checkpoints' asks whether these particular models differ,
            counting only the test set (the only possible question for single runs).
    crossed   a second grouping that cuts across the first (e.g. the wording template of each query, or the source
            video of each clip): two-way cluster-robust SE (Cameron, Gelbach and Miller 2011). Valid but conservative
            with fewer than about 10 crossed groups.
    weight    'query' (default): every query counts equally. 'group': every group counts equally (the mean of group
            means), as IR papers do for topics with different numbers of query variants. This is a different
            quantity when the gap depends on group size. Not combinable with ``crossed``.
    deterministic  (a, b): mark a system as having no training randomness (e.g. BM25, a frozen model), so it adds
            no seed noise. Otherwise a single-run system borrows the other system's seed variance.
    higher_is_better  set False for metrics like latency; only the wording of the verdict changes.

    Test-set noise: cluster-robust (CR2) SE over groups, with Bell-McCaffrey degrees of freedom.
    Seeds: between-seed variance of each system's mean (Welch) plus the test-only variance from an all-pairs
    U-statistic, with a Satterthwaite t critical value. With fewer than 3 seeds per system, or if the test-only
    estimate is not positive, the conservative sqrt(se_test^2 + se_seed^2) is used instead.
    """
    if isinstance(names, str) or len(names) != 2:
        raise ValueError("names must be a pair, e.g. names=('ours', 'baseline')")
    if not 0 < level < 1:
        raise ValueError('level must be between 0 and 1')
    if not (math.isfinite(scale) and scale != 0):
        raise ValueError('scale must be a finite, non-zero number')
    if estimand is not None and estimand not in QUESTIONS:
        raise ValueError("estimand must be 'recipe' or 'checkpoints'")
    if sesoi is not None and not (math.isfinite(sesoi) and sesoi > 0):
        raise ValueError('sesoi must be a positive number')
    if weight not in ('query', 'group'):
        raise ValueError("weight must be 'query' or 'group'")
    det_a, det_b = (bool(x) for x in deterministic)
    A0, B0 = _runs(a, 'a'), _runs(b, 'b')
    warnings = []
    if scale != 1 and max(np.abs(A0).max(), np.abs(B0).max()) > 1.5:
        warnings.append(f'Scores already exceed 1 before scaling by {scale:g}: if they are already in points, '
                        'drop scale.')
    A, B = A0 * scale, B0 * scale
    if A.shape[1] != B.shape[1]:
        raise ValueError(f'a and b score different numbers of queries ({A.shape[1]} vs {B.shape[1]})')
    g = group_index(groups)
    if len(g) != A.shape[1]:
        hint = (' (are seeds in columns? pass shape (n_seeds, n_queries))'
                if len(g) in (A.shape[0], B.shape[0]) else '')
        raise ValueError(f'{len(g)} group labels for {A.shape[1]} queries{hint}')
    n_queries = len(g); k = int(g.max()) + 1
    if k < 2:
        raise ValueError('need at least 2 groups to estimate a standard error')
    na, nb = len(A), len(B); multi = not (na == 1 and nb == 1)
    if estimand is None:
        estimand = 'recipe' if multi else 'checkpoints'
    elif estimand == 'recipe' and not multi:
        warnings.append("estimand='recipe' needs several seeds per system; with one run each, only the checkpoint "
                        'question can be answered.')
    if not multi:
        estimand = 'checkpoints'

    g2 = g12 = None
    if crossed is not None:
        if weight == 'group':
            raise ValueError("weight='group' cannot be combined with a crossed grouping")
        g2 = group_index(crossed)
        if len(g2) != n_queries:
            raise ValueError(f'{len(g2)} crossed labels for {n_queries} queries')
        k2 = int(g2.max()) + 1
        g12 = group_index(g * k2 + g2)
        if k2 < 2:
            warnings.append(f'The crossed grouping has a single {crossed_unit}; using one-way grouping by {unit}.')
            g2 = g12 = None
        elif int(g12.max()) + 1 == k == k2:
            warnings.append(f'The crossed grouping is the same as the {unit} grouping; using one-way grouping.')
            g2 = g12 = None
        elif k2 < 10:
            warnings.append(f'Only {k2} {crossed_unit}s: two-way intervals are valid but conservative with fewer than '
                            'about 10; consider also reporting the one-way result.')
    if weight == 'group':                                              # every group counts once: use group means
        sizes0 = np.bincount(g, minlength=k)
        A = np.stack([np.bincount(g, r, minlength=k) / sizes0 for r in A])
        B = np.stack([np.bincount(g, r, minlength=k) / sizes0 for r in B])
        g = np.arange(k)
    n = len(g)
    d = A.mean(0) - B.mean(0); diff = float(d.mean())
    w = 1 / (1 - np.bincount(g, minlength=k) / n)                      # CR2 weights
    g_eff = effective_groups(g); df_test = bm_df(g); small_unit = unit
    se_naive = naive_se(d); se_test = cluster_se(d, g); icc = icc1(d, g)
    if g2 is not None:
        v1, v2, v12 = se_test ** 2, cluster_se(d, g2) ** 2, cluster_se(d, g12) ** 2
        se_test = math.sqrt(max(v1 + v2 - v12, v1, v2))                # two-way; never below either one-way
        df_test = min(df_test, bm_df(g2))
        if effective_groups(g2) < g_eff:
            g_eff, small_unit = effective_groups(g2), crossed_unit
        w2 = 1 / (1 - np.bincount(g2) / n); w12 = 1 / (1 - np.bincount(g12) / n)
    deff = (se_test / se_naive) ** 2 if se_naive > 0 else float('nan')

    sd = lambda R: float(R.mean(1).std(ddof=1)) if len(R) > 1 else None
    seed_sd = (sd(A), sd(B)); se_seed = se_test_only = se_total_upper = None; var_seed = 0.0; seed_parts = []
    if multi:
        if paired_seeds:
            if na != nb:
                raise ValueError('paired_seeds needs the same number of seeds for a and b')
            var_seed = float((A - B).mean(1).var(ddof=1)) / na
            seed_parts = [(var_seed, na - 1)]
        else:
            va = 0.0 if det_a else (seed_sd[0] ** 2 if seed_sd[0] is not None else None)
            vb = 0.0 if det_b else (seed_sd[1] ** 2 if seed_sd[1] is not None else None)
            if va is None or vb is None:
                warnings.append('Only one system has several seeds; its seed variance is assumed for the other. '
                                'This is only valid if both have similar seed variance; if the other system has no '
                                'training randomness (e.g. BM25), mark it deterministic.')
                va = vb = va if va is not None else vb
                seed_parts = [(va / na + vb / nb, max(na, nb) - 1)]
            else:
                seed_parts = [(v / m, m - 1) for v, m in ((va, na), (vb, nb)) if v > 0 and m > 1]
            var_seed = va / na + vb / nb
        se_seed = math.sqrt(var_seed); se_total_upper = math.hypot(se_test, se_seed)
        for name, R in ((names[0], A), (names[1], B)):
            if len(R) >= 2 and R.std(1).min() > 0:
                c = np.corrcoef(R); np.fill_diagonal(c, np.nan)
                worst = float(np.nanmin(np.nanmean(c, 1)))          # the seed that agrees least with the others
                if worst < 3 / math.sqrt(n):
                    warnings.append(f'A seed of {name} barely agrees with the others query by query (correlation '
                                    f'{worst:.2f}): check that every seed lists the queries in the same order.')
        if not paired_seeds and na == nb >= 3 and not (det_a or det_b) and A.std(1).min() > 0 and B.std(1).min() > 0:
            excess = _matched_seed_signal(A, B, g)
            if abs(excess) > max(0.1, 3 / math.sqrt(k)):
                warnings.append(f'Seed i of {names[0]} and seed i of {names[1]} look matched (their item-level agreement '
                                f'differs from other seed pairs by {excess:+.2f}). If they share randomness (same seed or '
                                'data order), pass paired_seeds=True: the unpaired seed variance is then too '
                                f'{"large" if excess > 0 else "small"}.')
        # Seed-free test-set variance (all-pairs U-statistic): needs 3+ seeds on every non-deterministic side.
        enough = all(m >= 3 or det for m, det in ((na, det_a), (nb, det_b))) and not (det_a and det_b)
        if paired_seeds:
            enough = na >= 3
        if enough:
            vt = _test_only_var(A, B, g, w, paired_seeds)
            if g2 is not None:
                u2 = _test_only_var(A, B, g2, w2, paired_seeds); u12 = _test_only_var(A, B, g12, w12, paired_seeds)
                vt = max(vt + u2 - u12, vt, u2)
            if vt > 0:
                se_test_only = math.sqrt(vt)

    counted_seed_var = 0.0
    if not multi or estimand == 'checkpoints':
        se_total, df, test_part = se_test, df_test, se_test ** 2
        if multi:
            warnings.append('Checkpoint question: seeds are averaged and training luck is not counted. For claims '
                            "about the training setup, use estimand='recipe'.")
        elif not (det_a and det_b):
            warnings.append('Single run per system: seed noise is not measured. A different training seed can move '
                            'the gap by as much as the test set does; pass several seeds per system (or mark '
                            'systems without training randomness as deterministic).')
    else:
        counted_seed_var = var_seed
        if se_test_only is not None:
            vt = se_test_only ** 2; test_part = vt
            se_total = math.sqrt(var_seed + vt); df = _satterthwaite(seed_parts + [(vt, df_test)])
            if df < 30 and min(m for m, det in ((na, det_a), (nb, det_b)) if not det) < 5:
                warnings.append(f'Few seeds: the t value has only {df:.1f} degrees of freedom, so the interval is wide. '
                                '5 or more seeds per system help.')
        else:
            test_part = se_test ** 2
            se_total = se_total_upper; df = _satterthwaite(seed_parts + [(test_part, df_test)])
            warnings.append('Fewer than 3 seeds per system (or an unstable estimate): using the conservative '
                            'interval. 5 or more seeds per system give tighter, well-calibrated intervals.')

    crit = critical(df, level)
    ci = (diff - crit * se_total, diff + crit * se_total)
    # The same estimate if queries were independent: the test-set part shrinks by the grouping design effect.
    naive_test = test_part / deff if deff > 0 and math.isfinite(deff) else test_part
    naive_total = math.sqrt(counted_seed_var + naive_test)
    naive_df = (n - 1) if counted_seed_var == 0 else _satterthwaite(seed_parts + [(naive_test, n - 1)])
    z = critical(naive_df, level)
    ci_naive = (diff - z * naive_total, diff + z * naive_total)
    pval = p_value(diff / se_total, df) if se_total > 0 else (0.0 if diff != 0 else 1.0)
    equivalent = False
    if sesoi is not None:
        c_tost = critical(df, 1 - 2 * (1 - level))                     # two one-sided tests at the same level
        equivalent = diff - c_tost * se_total > -sesoi and diff + c_tost * se_total < sesoi

    if abs(diff) > crit * se_total:
        verdict = A_BETTER if (diff > 0) == higher_is_better else B_BETTER
        if equivalent:
            warnings.append(f'The gap is detectable but smaller than the smallest gap you said matters ({sesoi:g}).')
    elif equivalent:
        verdict = EQUIVALENT
    elif abs(diff) > z * naive_total and weight == 'query':
        verdict = NOT_ESTABLISHED
    else:
        verdict = INCONCLUSIVE
    if se_total == 0:
        warnings.append('The two systems differ by exactly the same amount on every query, so there is no noise to '
                        'estimate and the interval is degenerate. Check that the inputs are what you expect.')

    if weight == 'group':
        if k < 50:
            warnings.append(f'Only {k} {unit}s: intervals use a small-sample correction but are approximate below '
                            'about 50.')
    elif weighted_group_size(g) == 1:
        if note_ungrouped:
            warnings.append(f'Every query is its own {unit}, so no grouping was applied. If queries are variants of a '
                            'shared topic, pass that topic as the group.')
    else:
        if g_eff < 2:
            warnings.append(f'One {small_unit} holds most of the queries (~{g_eff:.1f} effective groups). No method '
                            'gives a reliable interval here: treat the result as unreliable.')
        elif g_eff < 50:
            warnings.append(f'Only ~{g_eff:.0f} effective {small_unit}s: intervals use a small-sample correction but '
                            'are approximate below about 50.')
        if k >= 30 and n > k:
            # Retrieval scores usually cluster strongly within items (item difficulty); misaligned groups give ~0.
            mw = weighted_group_size(g); noise = 2 * math.sqrt(2 / (mw * (mw - 1) * (k - 1)))
            iccs = [icc1(R.mean(0), g) for R in (A, B)]
            if all(np.isfinite(iccs)) and max(iccs) < max(noise, 0.05):
                warnings.append(f'Scores barely cluster within {unit}s (ICC {max(iccs):.3f}), which is unusual for '
                                'retrieval. Check that the groups are in the same order as the scores (a common '
                                'loader mismatch); if they are, grouping matters little here.')

    return Comparison(
        name_a=str(names[0]), name_b=str(names[1]), metric=metric, unit=unit, n_queries=n_queries, n_groups=k,
        crossed_unit=crossed_unit if g2 is not None else None,
        n_groups_crossed=int(g2.max()) + 1 if g2 is not None else None, weight=weight,
        effective_groups=g_eff, mean_a=float(A.mean()), mean_b=float(B.mean()), diff=diff, se_naive=se_naive,
        se_test=se_test, se_test_only=se_test_only, se_seed=se_seed, se_total=se_total,
        se_total_upper=se_total_upper, df=df, p_value=pval, estimand=estimand,
        level=level, ci=ci, ci_naive=ci_naive, icc_diff=icc,
        design_effect=deff, effective_n=n / deff if deff > 0 else float('nan'),
        detectable_gap=power_multiplier(df) * se_total, seed_sd=seed_sd, n_seeds=(na, nb),
        paired_seeds=bool(paired_seeds), sesoi=sesoi, higher_is_better=higher_is_better, verdict=verdict,
        warnings=warnings, deterministic=(det_a, det_b))
