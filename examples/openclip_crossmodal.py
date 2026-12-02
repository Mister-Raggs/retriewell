"""Template: the cross-modal table for two OpenCLIP models on your own image-caption test set.

Needs `pip install open_clip_torch torch pillow` and your data; not run by the tests. Fill in `images` (PIL images)
and `captions` (list of (caption, image_index) pairs).
"""
import numpy as np
import open_clip
import torch

import retriewell as rw


@torch.no_grad()
def similarity(name, pretrained, images, captions):
    model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained)
    tok = open_clip.get_tokenizer(name); model.eval()
    img = torch.cat([model.encode_image(torch.stack([preprocess(im) for im in images[i:i + 64]]))
                     for i in range(0, len(images), 64)])
    txt = torch.cat([model.encode_text(tok([c for c, _ in captions[i:i + 256]])) for i in range(0, len(captions), 256)])
    img, txt = torch.nn.functional.normalize(img.float(), dim=-1), torch.nn.functional.normalize(txt.float(), dim=-1)
    return (txt @ img.T).numpy()                     # (captions x images)


images, captions = [], []                            # <- your test set
item_of_query = np.array([j for _, j in captions])
table = rw.compare_crossmodal({'ViT-B-16 laion2b': similarity('ViT-B-16', 'laion2b_s34b_b88k', images, captions),
                               'ViT-B-16 openai': similarity('ViT-B-16', 'openai', images, captions)},
                              item_of_query, unit='image')
print(table); print(table.to_latex())
