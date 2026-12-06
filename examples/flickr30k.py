"""Worked example on real data: two public OpenCLIP models on the Flickr30k 1k test set (text-to-image R@1).

The per-query ranks ship with the package, so this runs offline: python examples/flickr30k.py
"""
from pathlib import Path

import numpy as np

import retriewell as rw

DATA = Path(rw.__file__).parent / 'data'


def hits(model):
    z = np.load(DATA / f'flickr1k-t2i-{model}.npz')
    return rw.hits_from_ranks(z['t2i'], k=1), z['owner']   # 1 if the gold image ranks first; image id per caption


a, image = hits('ViT-B-16__laion2b_s34b_b88k')
b, _ = hits('ViT-B-16__openai')

# 1. Is the gap real?
result = rw.compare(a, b, groups=image, names=('LAION-2B ViT-B/16', 'OpenAI ViT-B/16'), unit='image', metric='R@1',
                    scale=100)
print(result, '\n\n' + result.sentence(), '\n')

# 2. The same question for two training recipes, one run vs ten seeds each
z = np.load(DATA / 'flickr1k-t2i-B32-R0-R2-10seeds.npz')
R0, R2 = rw.hits_from_ranks(z['R0']), rw.hits_from_ranks(z['R2'])
print(rw.compare(R0[3], R2[3], image, names=('5 epochs', '10 epochs'), unit='image', metric='R@1', scale=100), '\n')
ten = rw.compare(R0, R2, image, names=('5 epochs', '10 epochs'), unit='image', metric='R@1', scale=100,
                 paired_seeds=True)   # seed i of both recipes shares its random seed and data order
print(ten, '\n')

# 3. Planning from the 10-seed pilot: how many seeds to resolve a 0.5-point gap between recipes?
print(rw.plan(0.5, comparison=ten), '\n')

# 4. How robust is each model to the wording of a caption?
for name, scores in (('LAION-2B', a), ('OpenAI', b)):
    print(f'{name:<9}', rw.consistency(scores, image, scale=100))
