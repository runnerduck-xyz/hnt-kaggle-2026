"""Augment the already-running evaluator's reports without restarting it."""
from evaluate import R,fold,ids,guard,log,add_fusions,summarize,np,pd
import tempfile,time

def update(folder):
    guard()
    old=pd.read_csv(folder/'summary.csv',index_col='model')
    models={}
    for key in old.index:
        with np.load(folder/(key+'.npz')) as saved:
            assert np.array_equal(saved['ids'],ids) and np.array_equal(saved['fold'],fold)
            models[key]=saved['logits']
    add_fusions(models,models['logmel_clip'],models['pcen_clip'],models['stack'])
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        fresh=summarize(Path(tmp),models)
        np.testing.assert_allclose(fresh.loc[old.index],old,atol=1e-10)
        for name in ['fusion_A.npz','fusion_B.npz','labels.csv','confusions.csv','scores.csv','report.md','summary.csv']:
            (Path(tmp)/name).replace(folder/name)
    log(folder.name,fresh.loc[['fusion_A','fusion_B'],'pooled_weighted'].to_dict())
    return fresh

from pathlib import Path
if __name__=='__main__':
    for stage in ('required','extended'):
        folder=R/stage
        log('waiting for',folder)
        while not (folder/'result.md').exists():
            if stage=='extended' and 'optional CNN skipped' in (R/'pipeline.log').read_text(errors='replace'):
                raise SystemExit(0)
            time.sleep(10)
        scores=update(folder)
        if stage=='required':
            with (R.parent/'comparisons.md').open('a',encoding='utf8') as out:
                out.write('\n### grouped_03 additional fusion results\n\n')
                for key in ['fusion_A','fusion_B']:
                    r=scores.loc[key]
                    out.write(f"- {key} pooled weighted F1 {r.pooled_weighted:.5f}, language {r.pooled_language:.5f}, category {r.pooled_category:.5f}, fold mean {r.weighted_mean:.5f} ± {r.weighted_std:.5f}.\n")
                out.write('\n[Full validation report](grouped_03/required/report.md)\n')
