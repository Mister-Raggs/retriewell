"""Small public example data shipped with the package (Flickr30k 1k test, text-to-image ranks)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

_DATA = Path(__file__).parent / 'data'


def example_data() -> dict:
    """Per-caption hit@1 (0/1) on the Flickr30k 1k test set (5,000 captions, 1,000 images), for:

    'laion2b', 'openai'  two zero-shot OpenCLIP ViT-B/16 models, shape (5000,)
    'r0', 'r2'           ViT-B/32 fine-tuned 5 vs 10 epochs, 10 seeds each, shape (10, 5000); seed i of both
                         recipes shares its random seed and data order, so compare them with paired_seeds=True
    'image'              the image each caption describes, shape (5000,)
    """
    hit = lambda r: (np.asarray(r) < 1).astype(float)
    a = np.load(_DATA / 'flickr1k-t2i-ViT-B-16__laion2b_s34b_b88k.npz')
    b = np.load(_DATA / 'flickr1k-t2i-ViT-B-16__openai.npz')
    s = np.load(_DATA / 'flickr1k-t2i-B32-R0-R2-10seeds.npz')
    return {'laion2b': hit(a['t2i']), 'openai': hit(b['t2i']), 'r0': hit(s['R0']), 'r2': hit(s['R2']),
            'image': a['owner']}
