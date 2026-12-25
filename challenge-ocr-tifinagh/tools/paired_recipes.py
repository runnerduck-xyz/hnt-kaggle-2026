"""Paired bootstrap between (dumpdir, recipe) pairs on given sets.
Usage: python tools/paired_recipes.py CTRL_DIR CTRL_RECIPE CAND_DIR CAND_RECIPE [SET ...]"""
import sys,json,csv,random,statistics as st; sys.path[:0]=['.','tools']
from select_views import choose
from competition import image_score
from score_views import REFS, BASE, GATED, GATE
prof=json.load(open('runs/audit/validation_profiles.json'))
ca,ra,cb,rb=sys.argv[1:5]; sets=sys.argv[5:] or ['stress_dev','dev_hard','clean']
for key in sets:
    meta={r['image']:r for r in csv.DictReader(open(REFS[key],encoding='utf-8'))}
    asp={k:float(v['aspect']) if v.get('aspect') else prof[k][0] for k,v in meta.items()}
    def pick(d,rec):
        out={}
        for l in open(f'{d}/{key}_all.jsonl',encoding='utf-8'):
            r=json.loads(l); vs=GATED if rec=='R2' and asp[r['image']]<=GATE else BASE
            out[r['image']]=r[choose(r,vs,'conf_len:0.2')]['text']
        return out
    A,B=pick(ca,ra),pick(cb,rb); g={}
    for k,m in meta.items():
        g.setdefault(m.get('source',k).split('+')[0],[]).append(image_score(m['text'],B[k])[0]-image_score(m['text'],A[k])[0])
    keys=sorted(g); f=lambda ks:st.mean(x for k in ks for x in g[k]); rg=random.Random(0)
    bs=sorted(f([rg.choice(keys) for _ in keys]) for _ in range(2000)); allv=[x for v in g.values() for x in v]
    print(f"{key:<10} delta={f(keys):+.4f} ci95=[{bs[50]:+.4f},{bs[1949]:+.4f}] improved={sum(x<0 for x in allv)} regressed={sum(x>0 for x in allv)}")
