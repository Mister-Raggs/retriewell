"""Illustrative noise floors measured on common benchmarks (Kachroo, "How Much of a Retrieval Gain Is Noise?", 2026).

These are medians over model pairs from single runs, test-set noise only. The gap a comparison can detect depends
on how often the two systems disagree, so do not use these as universal thresholds: run `retriewell check` on
your own pair.
"""
from __future__ import annotations

_FLOORS = [
    # benchmark, setting, metric, items, error bars vs naive (median), detectable gap: median (range)
    ('Flickr30k 1k test', 'zero-shot CLIP models, 120 pairs', 'T2I R@1', '1,000 images', 1.31, '2.3 (0.5-3.0)'),
    ('Flickr30k 1k test', 'fine-tuned ViT-B/16, 10 pairs', 'T2I R@1', '1,000 images', 1.19, '1.8 (1.6-1.9)'),
    ('COCO 5k test', 'zero-shot CLIP models, 120 pairs', 'T2I R@1', '5,000 images', 1.31, '1.1 (0.2-1.3)'),
    ('COCO 5k test', 'fine-tuned ViT-B/16, 10 pairs', 'T2I R@1', '5,000 images', 1.27, '1.0 (0.9-1.1)'),
    ('MSVD test', 'zero-shot CLIP models, 120 pairs', 'T2V R@1', '670 videos', 3.36, '2.4 (0.2-3.1)'),
    ('MSVD test', 'fine-tuned ViT-B/16, 10 pairs', 'T2V R@1', '670 videos', 3.35, '2.3 (2.1-2.7)'),
    ('CASCADE validation', 'frozen embedding systems, 3 pairs', 'R-Precision', '298 scenarios', 2.9,
     '0.010-0.011'),
]
_SEED_SD = [
    ('ViT-B/32 CLIP fine-tuning', 'Flickr30k T2I R@1', '0.22-0.44'),
    ('ViT-B/16 CLIP fine-tuning', 'Flickr30k T2I R@1', '0.18-0.22'),
    ('ViT-B/32 CLIP fine-tuning', 'COCO T2I R@1', '0.15-0.19'),
    ('ViT-B/16 CLIP fine-tuning', 'COCO T2I R@1', '0.12-0.28'),
    ('ViT-B/16 CLIP fine-tuning', 'MSVD T2V R@1', '0.27-0.44'),
]


def table() -> str:
    rows = ['Illustrative only: single runs, test-set noise, medians over model pairs. Your pair will differ.', '',
            f'{"benchmark":<20} {"setting":<35} {"metric":<12} {"items":<14} {"error bars":>10}  detectable gap']
    for b, s, m, items, ratio, gap in _FLOORS:
        rows.append(f'{b:<20} {s:<35} {m:<12} {items:<14} {ratio:>9.2f}x  {gap}')
    rows += ['', 'Seed SD of a mean score across training seeds (standard CLIP-style fine-tuning only):']
    rows += [f'  {a}, {b}: {c}' for a, b, c in _SEED_SD]
    return '\n'.join(rows)
