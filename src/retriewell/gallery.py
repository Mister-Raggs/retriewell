"""Bootstrap that resamples the retrieval pool (gallery) together with the queries.

The test images of COCO and Flickr30k are also the pool every query searches. The standard clustered interval treats
that pool as fixed: it asks how the score would move with new queries for the same items. Drawing a new test set
changes the distractors too. This bootstrap resamples items with replacement; each draw keeps the queries of the
drawn items and re-ranks them against the drawn pool (an item drawn twice appears twice as a distractor).

Read the result as a check, not a correction: in simulations where the pool has no effect, the resampled SE still
comes out about 5-15% larger than the true spread across new test sets (more for larger pools), so a ratio up to
about 1.1-1.2 is consistent with no pool effect. Ties count against the query, as in ``crossmodal_scores``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np

from .compare import compare
from .stats import Z95


@dataclass
class GalleryBootstrap:
    metric: str
    diff: float
    se_fixed: float           # clustered SE with the pool held fixed (what compare() reports)
    se_resampled: float       # bootstrap SE when items are resampled as queries AND as distractors
    ratio: float              # se_resampled / se_fixed (about 1.05-1.2 even with no pool effect; see module docs)
    ci: tuple[float, float]   # 95% interval using se_resampled (conservative)
    reps: int
    n_items: int

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in d.items()}

    def __str__(self) -> str:
        return (f'{self.metric}: gap {self.diff:+.2f}; SE {self.se_fixed:.3f} with the pool fixed vs '
                f'{self.se_resampled:.3f} with the pool resampled ({self.ratio:.2f}x); '
                f'95% CI [{self.ci[0]:+.2f}, {self.ci[1]:+.2f}] ({self.reps} draws, {self.n_items:,} items)')


def _beats(sim, own):
    s = np.asarray(sim)
    if s.ndim != 2 or not np.isfinite(s).all():
        raise ValueError('similarity matrices must be finite (queries x items) arrays')
    gold = s[np.arange(len(s)), own]
    return (s > gold[:, None]).astype(np.float32)          # 1 where a distractor outscores the query's own item


def gallery_bootstrap(sim_a, sim_b, item_of_query, *, k: int = 1, reps: int = 1000, seed: int = 0,
                      scale: float = 100.0, batch: int = 100) -> GalleryBootstrap:
    """Query-to-item hit@k gap between two systems, with items resampled as both queries and distractors.

    sim_a, sim_b: ONE (queries x items) similarity matrix per system (a single run each), over the same queries and
    items; query-to-item direction only. Cost: reps matrix products
    of size queries x items, and about 4 bytes x queries x items of memory per system (COCO 5k: about 0.5 GB each).
    """
    if isinstance(sim_a, (list, tuple)) or isinstance(sim_b, (list, tuple)):
        raise ValueError('gallery_bootstrap takes one similarity matrix per system (a single run), not a list of seeds')
    if not (isinstance(k, (int, np.integer)) and k >= 1):
        raise ValueError('k must be a positive integer')
    if reps < 2:
        raise ValueError('reps must be at least 2')
    own = np.asarray(item_of_query)
    if own.dtype.kind not in 'iu':
        raise ValueError('item_of_query must be integer column indices')
    shape_a, shape_b = np.shape(sim_a), np.shape(sim_b)
    if shape_a != shape_b or len(shape_a) != 2 or len(own) != shape_a[0]:
        raise ValueError('sim_a, sim_b and item_of_query must describe the same queries and items')
    ni = shape_a[1]
    if own.min() < 0 or own.max() >= ni:
        raise ValueError('item_of_query must index the columns of the similarity matrices')
    Ba, Bb = _beats(sim_a, own), _beats(sim_b, own)
    rng = np.random.default_rng(seed); diffs = []
    for start in range(0, reps, batch):
        m = min(batch, reps - start)
        counts = np.stack([np.bincount(rng.integers(0, ni, ni), minlength=ni) for _ in range(m)], 1).astype(np.float32)
        w = counts[own]                                    # each query appears as often as its item was drawn
        hit_a = (Ba @ counts) < k; hit_b = (Bb @ counts) < k
        diffs.append(((hit_a.astype(np.float32) - hit_b) * w).sum(0) / w.sum(0))
    diffs = np.concatenate(diffs) * scale
    hits = lambda B: ((B.sum(1) < k) * 1.0)
    fixed = compare(hits(Ba), hits(Bb), own, scale=scale)
    se_r = float(diffs.std(ddof=1))
    return GalleryBootstrap(metric=f'hit@{k} (query to item)', diff=fixed.diff, se_fixed=fixed.se_test,
                            se_resampled=se_r, ratio=se_r / fixed.se_test if fixed.se_test > 0 else float('nan'),
                            ci=(fixed.diff - Z95 * se_r, fixed.diff + Z95 * se_r), reps=reps, n_items=ni)
