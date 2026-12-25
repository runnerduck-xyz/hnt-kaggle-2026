"""Class priors from training labels for post-hoc logit adjustment (S7).
Usage: python make_priors.py <train.csv> <out.safetensors>
Silent clips excluded by the pipeline are a negligible difference; all train rows are counted."""
import sys, csv, numpy as np, torch
from safetensors.torch import save_file
LANG = ['ar', 'en', 'es', 'fr', 'zu']
CATS = ['autos_vehicles', 'comedy', 'education', 'entertainment', 'film_animation', 'howto_style',
        'news_politics', 'nonprofits_activism', 'people_blogs', 'science_technology', 'sports', 'travel_events']
rows = list(csv.DictReader(open(sys.argv[1], encoding='utf-8-sig')))
l = np.bincount([LANG.index(r['language']) for r in rows], minlength=5).astype('f')
c = np.zeros(12, 'f')
for r in rows:
    for k in r['categories'].split('|'):
        c[CATS.index(k)] += 1
save_file({'log_prior_language': torch.from_numpy(np.log(l / l.sum())), 'log_prior_category': torch.from_numpy(np.log(c / c.sum()))}, sys.argv[2])
print('priors', l.astype(int).tolist(), c.astype(int).tolist())
