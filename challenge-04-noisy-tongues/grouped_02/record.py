from common import *
import pandas as pd
summary=pd.read_csv(R/'summary.csv').set_index('model')
cm=pd.read_csv(R/'confusions.csv')
details=pd.read_csv(R/'labels.csv')
assert 'Verified 7 models' in (R/'verify.log').read_text()
lines=['# grouped_02 held-out diagnostics','',
       'Pooled language confusion matrices use true languages in rows and predictions in columns. Big three refers to Arabic, English and French.','']
def render(table):
    lines.extend(['| '+' | '.join(table.columns)+' |','|'+'---|'*len(table.columns)])
    for row in table.values:
        lines.append('| '+' | '.join(str(v) for v in row)+' |')
    lines.append('')
for key,r in summary.iterrows():
    lines.extend(['## '+key,'',f"Weighted score {r.score_mean:.4f} ± {r.score_std:.4f} across folds. Pooled score {r.pooled_score:.4f}.",'',
        f"Big three F1 {r.pooled_big3:.4f}, Spanish {r.pooled_es:.4f}, Zulu {r.pooled_zu:.4f}.",''])
    render(cm[(cm.model==key)&(cm.fold=='pooled')].drop(columns=['model','fold']))
    render(details[details.model==key].drop(columns='model').round(4))
(R/'report.md').write_text('\n'.join(lines),encoding='utf8')
for key,r in summary.iterrows():
    print(f'| {key} | {r.language_mean:.4f} | {r.category_mean:.4f} | {r.score_mean:.4f} ± {r.score_std:.4f} | {r.pooled_score:.4f} | {r.pooled_big3:.4f} | {r.pooled_es:.4f} | {r.pooled_zu:.4f} |')
