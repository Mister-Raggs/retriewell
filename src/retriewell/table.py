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
        return {'family': self.family, 'rows': [r.to_dict() for r in self.rows], 'notes': self.notes,
                'footnotes': self._footnotes()[1]}

    def _footnotes(self):
        """Number each distinct row warning once; return (marks per row, list of footnotes)."""
        text, marks = [], []
        for r in self.rows:
            m = []
            for w in r.comparison.warnings:
                if w not in text:
                    text.append(w)
                m.append(str(text.index(w) + 1))
            marks.append(','.join(m))
        return marks, text

    def _cells(self):
        from .compare import _decimals, _f
        d = max((_decimals(r.comparison.se_total) for r in self.rows), default=2)   # one format per table
        marks, _ = self._footnotes(); out = []
        for r, mark in zip(self.rows, marks):
            c = r.comparison; f = lambda x, sign=False: _f(x, sign, d)
            cells = [f'{c.name_a} vs {c.name_b}', f(c.mean_a), f(c.mean_b), f(c.diff, True),
                     f'[{f(c.ci[0], True)}, {f(c.ci[1], True)}]', _p(c.p_value), _p(r.p_holm),
                     r.verdict + ('' if r.verdict == c.verdict else ' (after Holm)'), f(c.detectable_gap), mark]
            out.append(([r.metric or ''] if self._has_metric else []) + cells)
        return out

    @property
    def _has_metric(self):
        return any(r.metric for r in self.rows)

    @property
    def header(self):
        h = ['comparison', 'A', 'B', 'gap', '95% CI', 'p', 'p (Holm)', 'verdict', 'detectable', 'notes']
        return (['metric'] if self._has_metric else []) + h

    def _foot(self):
        return ([f'Holm correction across {self.family}.'] + self.notes
                + [f'[{i}] {t}' for i, t in enumerate(self._footnotes()[1], 1)])

    def __str__(self) -> str:
        cells = [self.header] + self._cells()
        widths = [max(len(row[i]) for row in cells) for i in range(len(self.header))]
        lines = ['  '.join(v.ljust(w) for v, w in zip(row, widths)).rstrip() for row in cells]
        lines.insert(1, '  '.join('-' * w for w in widths))
        return '\n'.join(lines + [''] + self._foot())

    def to_markdown(self) -> str:
        rows = [self.header] + self._cells()
        md = ['| ' + ' | '.join(rows[0]) + ' |', '|' + '---|' * len(rows[0])]
        md += ['| ' + ' | '.join(r) + ' |' for r in rows[1:]]
        return '\n'.join(md + [''] + self._foot())

    def to_latex(self) -> str:
        esc = lambda s: s.replace('%', r'\%').replace('_', r'\_').replace('&', r'\&').replace('<', r'$<$')
        rows = [self.header] + self._cells()
        body = [' & '.join(esc(v) for v in r) + r' \\' for r in rows[1:]]
        lead = 2 if self._has_metric else 1
        foot = [r'\multicolumn{%d}{l}{\footnotesize %s} \\' % (len(self.header), esc(t)) for t in self._foot()]
        return '\n'.join([r'\begin{tabular}{' + 'l' * lead + 'r' * 8 + 'l}', r'\toprule',
                          ' & '.join(esc(h) for h in rows[0]) + r' \\', r'\midrule', *body, r'\bottomrule',
                          *foot, r'\end{tabular}'])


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


def compare_many(systems: dict, groups, *, baseline=None, metric=None, level=0.95, deterministic=(), **kwargs) -> Table:
    """Compare several systems on the same queries; Holm-adjust the p-values across all pairs.

    systems   {name: per-query scores}, each (n_queries,) or (n_seeds, n_queries).
    baseline  compare every system against this one only (fewer tests, more power); default: all pairs.
    deterministic  names of systems without training randomness (e.g. BM25): they add no seed noise.
    kwargs    passed to :func:`compare` (unit, scale, estimand, paired_seeds, sesoi, crossed, weight, ...).
    """
    names = list(systems)
    if len(names) < 2:
        raise ValueError('need at least two systems')
    if baseline is not None and baseline not in systems:
        raise ValueError(f'baseline {baseline!r} is not one of the systems')
    pairs = ([(n, baseline) for n in names if n != baseline] if baseline is not None
             else list(itertools.combinations(names, 2)))
    unknown = set(deterministic) - set(systems)
    if unknown:
        raise ValueError(f'deterministic names not among the systems: {sorted(unknown)}')
    rows = [(metric, compare(systems[a], systems[b], groups, names=(a, b), metric=metric, level=level,
                             deterministic=(a in deterministic, b in deterministic), **kwargs))
            for a, b in pairs]
    return Table(rows=_adjust([rows], level), family=f'{len(rows)} comparisons')


def crossmodal_scores(sim, item_of_query, ks=(1, 5, 10), directions=('T2I', 'I2T')) -> dict:
    """Per-query hit@k in both directions, and per-item RSUM, from one (queries x items) similarity matrix.

    sim[i, j] is the similarity of text query i to item j (image or video); item_of_query[i] is query i's item.
    Items with no query stay in the pool as distractors. Returns {metric: (scores in points, groups)}:
      query-to-item rows: one score per query, grouped by item (the usual caption-weighted R@k);
      item-to-query rows: one score per item that has queries;
      RSUM: one score per item, built so that its mean is exactly the sum of the six row means (standard RSUM),
      also with unequal numbers of queries per item.
    Ties count against the query (an equally similar distractor beats it).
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
    if own.dtype.kind not in 'iu' or own.min() < 0 or own.max() >= ni:
        raise ValueError('item_of_query must be integer column indices of sim')
    gold = s[np.arange(nq), own]
    t2i = (s > gold[:, None]).sum(1)                                   # 0-based rank of each query's item
    counts = np.bincount(own, minlength=ni); has = counts > 0
    best = np.full(ni, -np.inf); np.maximum.at(best, own, gold)        # each item's best-matching own query
    i2t = (s > best[None, :]).sum(0)[has]                              # items without queries can't be queries
    items = np.flatnonzero(has); m = len(items)
    q2i, i2q = directions; out = {}; rsum = np.zeros(m)
    for k in ks:
        h = (t2i < k) * 100.0; hi = (i2t < k) * 100.0
        out[f'{q2i} R@{k}'] = (h, own); out[f'{i2q} R@{k}'] = (hi, items)
        rsum += np.bincount(own, h, minlength=ni)[has] * m / nq + hi    # item totals rescaled: mean = row mean
    out['RSUM'] = (rsum, items)
    return out


def compare_crossmodal(sims: dict, item_of_query, *, ks=(1, 5, 10), baseline=None, unit='image', directions=None,
                       level=0.95, deterministic=(), crossed=None, **kwargs) -> Table:
    """The standard cross-modal retrieval table for several systems, with clustered, seed-aware intervals.

    sims  {name: similarity matrix} or {name: [one matrix per seed]}, all (queries x items) with the same queries.
    directions  row labels, default ('T2V', 'V2T') when unit='video', else ('T2I', 'I2T').
    crossed  a second grouping of the queries (e.g. caption template): applied to the query-to-item rows only.
    Holm's correction is applied within each metric (each row block is its own family).
    """
    if directions is None:
        directions = ('T2V', 'V2T') if unit == 'video' else ('T2I', 'I2T')
    per = {name: [crossmodal_scores(m, item_of_query, ks, directions)
                  for m in (v if isinstance(v, (list, tuple)) else [v])] for name, v in sims.items()}
    names = list(per)
    if len(names) < 2:
        raise ValueError('need at least two systems')
    if baseline is not None and baseline not in per:
        raise ValueError(f'baseline {baseline!r} is not one of the systems')
    metrics = list(per[names[0]][0])
    pairs = ([(n, baseline) for n in names if n != baseline] if baseline is not None
             else list(itertools.combinations(names, 2)))
    families = []
    for m in metrics:
        groups = per[names[0]][0][m][1]; query_rows = m.startswith(directions[0])
        stack = {n: np.stack([seed[m][0] for seed in per[n]]) for n in names}
        unit_m = unit if query_rows else f'{unit} (one score each)'
        extra = dict(crossed=crossed) if (query_rows and crossed is not None) else {}
        families.append([(m, compare(stack[a], stack[b], groups, names=(a, b), metric=m, unit=unit_m, level=level,
                                     deterministic=(a in deterministic, b in deterministic),
                                     note_ungrouped=query_rows, **extra, **kwargs)) for a, b in pairs])
    notes = [f'{directions[0]} rows: per-query scores grouped by {unit}'
             + (' and crossed groups' if crossed is not None else '') + f'. {directions[1]} and RSUM rows: one score '
             f'per {unit}, so no further grouping is needed.']
    return Table(rows=_adjust(families, level), family='the comparisons of each metric', notes=notes)
