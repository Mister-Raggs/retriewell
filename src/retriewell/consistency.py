"""Consistency across the queries of one item: is a system robust to how the item is described? (experimental)

Paraphrases and multiple captions are not wasted: they measure robustness to wording. This reports it as its own
number. Worst- and best-case scores are computed over k wordings drawn at random from each item (exactly, not by
sampling), so they do not depend on how many queries an item happens to have.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import comb

import numpy as np

from .stats import group_index, icc1


@dataclass
class Consistency:
    mean: float           # average over items of the item's mean score (each item weighted equally)
    worst_of_k: float     # expected worst score among k random wordings of an item, averaged over items
    best_of_k: float      # expected best score among k random wordings
    wording_gap: float    # mean - worst_of_k (for lower-is-better metrics: worst_of_k - mean); 0 = wording-proof
    within_sd: float      # average over items of the SD of scores across its wordings
    icc: float            # share of score variance between items rather than between wordings (binary: depends on
                          # the hit rate)
    k: int
    n_items: int          # items with at least k queries (the only ones used)
    higher_is_better: bool

    def to_dict(self) -> dict:
        return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in asdict(self).items()}

    def __str__(self) -> str:
        return (f'mean {self.mean:.2f}; worst of {self.k} wordings {self.worst_of_k:.2f}, best of {self.k} '
                f'{self.best_of_k:.2f} (wording gap {self.wording_gap:.2f}); within-item SD {self.within_sd:.2f}; '
                f'ICC {self.icc:.3f}; {self.n_items:,} items')


_WEIGHTS: dict = {}


def _expected_extremes(sorted_block, k):
    """E[min] and E[max] of a random k-subset (without replacement) of an ascending-sorted block."""
    m = len(sorted_block)
    if (m, k) not in _WEIGHTS:
        _WEIGHTS[m, k] = np.array([comb(m - 1 - i, k - 1) for i in range(m)], float) / comb(m, k)
    w_min = _WEIGHTS[m, k]
    return float(w_min @ sorted_block), float(w_min @ sorted_block[::-1])


def consistency(scores, groups, *, k: int = 2, higher_is_better: bool = True, scale: float = 1.0) -> Consistency:
    """Per-query scores of ONE system and the item each query describes. Items with fewer than k queries are skipped.

    For binary scores (hit@k), worst_of_k is the chance that k random wordings of an item all succeed, and
    1 - best_of_k the chance that all fail.
    """
    if not (np.isfinite(scale) and scale != 0):
        raise ValueError('scale must be a finite, non-zero number')
    s = np.asarray(scores, float) * scale; g = group_index(groups)
    if len(s) != len(g):
        raise ValueError(f'{len(g)} group labels for {len(s)} scores')
    if not np.isfinite(s).all():
        raise ValueError('scores contain NaN or inf')
    if k < 2:
        raise ValueError('k must be at least 2')
    keep = np.bincount(g)[g] >= k
    if not keep.any():
        raise ValueError(f'no item has {k} or more queries; consistency needs several queries per item')
    s, g = s[keep], group_index(g[keep])
    v = s if higher_is_better else -s
    order = np.lexsort((v, g)); v_sorted = v[order]
    bounds = np.r_[0, np.cumsum(np.bincount(g))]
    means, worst, best, sds = [], [], [], []
    for i in range(len(bounds) - 1):
        block = v_sorted[bounds[i]:bounds[i + 1]]
        lo, hi = _expected_extremes(block, k)
        means.append(block.mean()); worst.append(lo); best.append(hi); sds.append(block.std(ddof=1))
    sign = 1 if higher_is_better else -1
    mean, worst_k, best_k = (sign * float(np.mean(x)) for x in (means, worst, best))
    return Consistency(mean=mean, worst_of_k=worst_k, best_of_k=best_k, wording_gap=abs(mean - worst_k),
                       within_sd=float(np.mean(sds)), icc=icc1(s, g), k=k, n_items=len(bounds) - 1,
                       higher_is_better=higher_is_better)
