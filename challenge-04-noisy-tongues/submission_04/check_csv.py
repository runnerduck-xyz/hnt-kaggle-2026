"""Check a submission CSV: header, 1414 unique test IDs in test.csv order, allowed labels; optional comparison with a reference CSV and a half-set CSV.
Usage: python check_csv.py <csv> [reference.csv] [half.csv]"""
import json, sys, hashlib
import pandas as pd
lm = json.load(open('data/label_map.json'))
t = pd.read_csv('data/test.csv')
s = pd.read_csv(sys.argv[1], keep_default_na=False)
assert list(s.columns) == ['Id', 'language', 'categories'], s.columns
assert len(s) == 1414 and s.Id.is_unique and list(s.Id) == list(t.Id)
assert s.language.isin(lm['languages']).all()
assert all(c and set(c.split('|')) <= set(lm['categories']) for c in s.categories)
print(sys.argv[1], 'OK; sha256', hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest(), '| language', s.language.value_counts().to_dict())
if len(sys.argv) > 2:
    r = pd.read_csv(sys.argv[2], keep_default_na=False).set_index('Id').loc[s.Id]
    print('vs', sys.argv[2], 'language diffs', int((r.language.values != s.language.values).sum()), 'category diffs', int((r.categories.values != s.categories.values).sum()),
          'byte-identical', open(sys.argv[1], 'rb').read() == open(sys.argv[2], 'rb').read())
if len(sys.argv) > 3:
    h = pd.read_csv(sys.argv[3], keep_default_na=False)
    f = s.set_index('Id').loc[h.Id]
    print('half', len(h), 'mismatches', int(((f.language.values != h.language.values) | (f.categories.values != h.categories.values)).sum()))
