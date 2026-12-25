"""Paired bootstrap (by source) between two view dumps under the R1 rule.
Usage: python tools/paired_views.py CONTROL_DIR CAND_DIR   (dirs under runs/views/)"""
import sys,json,csv,random,statistics as st; sys.path[:0]=['.','tools']
from select_views import choose
from competition import image_score
a,b=sys.argv[1:3]
for key,rp in (('stress_dev','data/stress/dev.csv'),('dev_hard','data/stress/dev_hard.csv'),('clean','runs/audit/validation_reference.csv')):
    meta={r['image']:r for r in csv.DictReader(open(rp,encoding='utf-8'))}
    pick=lambda path:{(r:=json.loads(l))['image']:r[choose(r,['v0','v1','v3'],'conf_len:0.2')]['text'] for l in open(path,encoding='utf-8')}
    A,B=pick(f'{a}/{key}.jsonl'),pick(f'{b}/{key}.jsonl')
    groups={}
    for k,m in meta.items():
        d=image_score(m['text'],B[k])[0]-image_score(m['text'],A[k])[0]
        for src in m.get('source',k).split('+')[:1]: groups.setdefault(src,[]).append(d)
    keys=sorted(groups); f=lambda ks:st.mean(x for k in ks for x in groups[k]); rg=random.Random(0)
    bs=sorted(f([rg.choice(keys) for _ in keys]) for _ in range(2000))
    allv=[x for v in groups.values() for x in v]
    print(f"{key:<10} delta={f(keys):+.4f} ci95=[{bs[50]:+.4f},{bs[1949]:+.4f}] improved={sum(x<0 for x in allv)} regressed={sum(x>0 for x in allv)}")
