"""Many systems and many metrics at once, with Holm's correction for multiple comparisons."""
from __future__ import annotations

from dataclasses import dataclass, field
import itertools

import numpy as np

from .compare import A_BETTER, B_BETTER, INCONCLUSIVE, Comparison, _p, compare


def holm(pvalues) -> list[float]:
    """Holm step-down adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(pvalues, float); m = len(p)
    order = np.argsort(p); adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i])); adj[i] = running
    return adj.tolist()


@dataclass
class Row:
    metric: str | None
    comparison: Comparison
    p_holm: float
    verdict: str          # after Holm's correction

    def to_dict(self) -> dict:
        return {'metric': self.metric, 'p_holm': self.p_holm, 'verdict_holm': self.verdict,
                **self.comparison.to_dict()}


@dataclass
class Table:
    rows: list[Row]
    family: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {'family': self.family, 'rows': [r.to_dict() for r in self.rows], 'notes': self.notes}

    def _cells(self):
        out = []
        for r in self.rows:
            c = r.comparison; f = c._fmt
            out.append([r.metric or '', f'{c.name_a} vs {c.name_b}', f(c.mean_a), f(c.mean_b), f(c.diff, True),
                        f'[{f(c.ci[0], True)}, {f(c.ci[1], True)}]', _p(c.p_value), _p(r.p_holm),
                        r.verdict + ('' if r.verdict == c.verdict else ' (after Holm)'),
                        f(c.detectable_gap)])
        return out

    HEADER = ['metric', 'comparison', 'A', 'B', 'gap', '95% CI', 'p', 'p (Holm)', 'verdict', 'detectable']

    def __str__(self) -> str:
        cells = [self.HEADER] + self._cells()
        widths = [max(len(row[i]) for row in cells) for i in range(len(self.HEADER))]
        lines = ['  '.join(v.ljust(w) for v, w in zip(row, widths)).rstrip() for row in cells]
        lines.insert(1, '  '.join('-' * w for w in widths))
        foot = [f'Holm correction across {self.family}.'] + self.notes
        return '\n'.join(lines + [''] + foot)

    def to_markdown(self) -> str:
        rows = [self.HEADER] + self._cells()
        md = ['| ' + ' | '.join(rows[0]) + ' |', '|' + '---|' * len(rows[0])]
        md += ['| ' + ' | '.join(r) + ' |' for r in rows[1:]]
        return '\n'.join(md + ['', f'Holm correction across {self.family}.'])

    def to_latex(self) -> str:
        esc = lambda s: s.replace('%', r'\%').replace('_', r'\_').replace('&', r'\&').replace('<', r'$<$')
        rows = [self.HEADER] + self._cells()
        body = [' & '.join(esc(v) for v in r) + r' \\' for r in rows[1:]]
        return '\n'.join([r'\begin{tabular}{' + 'l' * 2 + 'r' * 8 + '}', r'\toprule',
                          ' & '.join(esc(h) for h in rows[0]) + r' \\', r'\midrule', *body, r'\bottomrule',
                          r'\end{tabular}'])


def _adjust(rows_by_family, level):
    out = []
    for rows in rows_by_family:
        adj = holm([c.p_value for _, c in rows])
        for (metric, c), p in zip(rows, adj):
            verdict = c.verdict
            if c.verdict in (A_BETTER, B_BETTER) and p >= 1 - level:
                verdict = INCONCLUSIVE
            out.append(Row(metric=metric, comparison=c, p_holm=p, verdict=verdict))
    return out


def compare_many(systems: dict, groups, *, baseline=None, metric=None, level=0.95, **kwargs) -> Table:
    """Compare several systems on the same queries; Holm-adjust the p-values across all pairs.

    systems   {name: per-query scores}, each (n_queries,) or (n_seeds, n_queries).
    baseline  compare every system against this one only (fewer tests, more power); default: all pairs.
    kwargs    passed to :func:`compare` (unit, scale, estimand, paired_seeds, sesoi, ...).
    """
    names = list(systems)
    if len(names) < 2:
        raise ValueError('need at least two systems')
    if baseline is not None and baseline not in systems:
        raise ValueError(f'baseline {baseline!r} is not one of the systems')
    pairs = ([(n, baseline) for n in names if n != baseline] if baseline is not None
             else list(itertools.combinations(names, 2)))
    rows = [(metric, compare(systems[a], systems[b], groups, names=(a, b), metric=metric, level=level, **kwargs))
            for a, b in pairs]
    return Table(rows=_adjust([rows], level), family=f'{len(rows)} comparisons')


def crossmodal_scores(sim, item_of_query, ks=(1, 5, 10), directions=('T2I', 'I2T')) -> dict:
    """Per-query hit@k in both directions, and per-item RSUM, from one (queries x items) similarity matrix.

    sim[i, j] is the similarity of text query i to item j (image or video); item_of_query[i] is query i's item.
    Returns {metric: (scores in points, groups)}: query-to-item metrics are scored per query and grouped by item;
    item-to-query metrics and RSUM are scored per item (one value per item). RSUM per item is the sum over k of
    the item's mean query-to-item hit@k and its item-to-query hit@k, so its mean is RSUM (with equal queries per
    item).
    """
    s = np.asarray(sim)
    if s.ndim != 2 or s.dtype.kind not in 'fiu':
        raise ValueError('sim must be a numeric (queries x items) matrix')
    if not np.isfinite(s).all():
        raise ValueError('similarity matrix has NaN or inf values (e.g. from fp16 overflow)')
    own = np.asarray(item_of_query)
    nq, ni = s.shape
    if len(own) != nq:
        raise ValueError(f'{len(own)} item ids for {nq} queries (is the matrix transposed?)')
    if own.min() < 0 or own.max() >= ni:
        raise ValueError('item_of_query must index the columns of sim')
    gold = s[np.arange(nq), own]
    t2i = (s > gold[:, None]).sum(1)                                   # 0-based rank of each query's item
    best = np.full(ni, -np.inf); np.maximum.at(best, own, gold)        # each item's best-matching own query
    i2t = (s > best[None, :]).sum(0)
    counts = np.bincount(own, minlength=ni)
    if (counts == 0).any():
        raise ValueError(f'{int((counts == 0).sum())} items have no query; remove them from the gallery')
    q2i, i2q = directions; out = {}; rsum = np.zeros(ni); items = np.arange(ni)
    for k in ks:
        h = (t2i < k) * 100.0; hi = (i2t < k) * 100.0
        out[f'{q2i} R@{k}'] = (h, own); out[f'{i2q} R@{k}'] = (hi, items)
        rsum += np.bincount(own, h, minlength=ni) / counts + hi
    out['RSUM'] = (rsum, items)
    return out


def compare_crossmodal(sims: dict, item_of_query, *, ks=(1, 5, 10), baseline=None, unit='image',
                       directions=('T2I', 'I2T'), level=0.95, **kwargs) -> Table:
    """The standard cross-modal retrieval table for several systems, with clustered, seed-aware intervals.

    sims  {name: similarity matrix} or {name: [one matrix per seed]}, all (queries x items) with the same queries.
    Holm's correction is applied within each metric (each row block is its own family).
    """
    per = {name: [crossmodal_scores(m, item_of_query, ks, directions)
                  for m in (v if isinstance(v, (list, tuple)) else [v])] for name, v in sims.items()}
    metrics = list(next(iter(per.values()))[0])
    names = list(per)
    if len(names) < 2:
        raise ValueError('need at least two systems')
    pairs = ([(n, baseline) for n in names if n != baseline] if baseline is not None
             else list(itertools.combinations(names, 2)))
    families = []
    for m in metrics:
        groups = per[names[0]][0][m][1]
        stack = {n: np.stack([seed[m][0] for seed in per[n]]) for n in names}
        unit_m = unit if m.startswith(directions[0]) else f'{unit} (one score each)'
        families.append([(m, compare(stack[a], stack[b], groups, names=(a, b), metric=m, unit=unit_m, level=level,
                                     **kwargs)) for a, b in pairs])
    notes = [f'{directions[0]} rows: per-query scores grouped by {unit}. {directions[1]} and RSUM rows: one score '
             f'per {unit}, so no further grouping is needed.']
    return Table(rows=_adjust(families, level), family='the comparisons of each metric', notes=notes)
