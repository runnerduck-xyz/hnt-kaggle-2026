"""Run the NOW experiments in handoff order on Colab."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys
import pandas as pd

OUT = Path('results')
OPTIONS = '--oe 0.5 --size 224 --epochs 80 --splits 7'.split()

def run(run_id, loss, holdouts='std', seed=0, extra=()):
    tag = f'{run_id}_{holdouts}_s{seed}'
    score_file = OUT / f'rescore_{tag}.csv'
    if not (OUT / f'raw_{tag}.csv').is_file():
        cmd = [sys.executable, '-u', 'src/scratch_eval.py', '--run', run_id,
               '--loss', loss, '--holdouts', holdouts, '--seed', str(seed),
               *OPTIONS, *extra]
        print('Starting', *cmd, flush=True)
        with (OUT / f'log_colab_{run_id}.txt').open('a') as log:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) as child:
                for line in child.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                if child.wait():
                    raise subprocess.CalledProcessError(child.returncode, cmd)
    assert len(list(OUT.glob(f'{tag}_*.npz'))) == 7
    if not score_file.is_file():
        subprocess.run([sys.executable, '-u', 'src/rescore.py', tag], check=True)
    scores = pd.read_csv(score_file)
    summary = scores[~scores.method.str.startswith('knn')].groupby(
        ['policy', 'method', 'q'], as_index=False).agg(
        mean=('score', 'mean'), worst=('score', 'min'), K=('K', 'mean'),
        U=('U', 'mean'), auroc=('auroc','mean'), accuracy=('closed_acc','mean'),
        splits=('split','nunique'))
    assert (summary.splits == 7).all()
    summary.to_csv(OUT / f'summary_{tag}.csv', index=False)
    print('Completed', tag, flush=True)
    return summary

def report(summary, policy, method, q):
    selected = summary[(summary.policy == policy) & (summary.method == method)
                       & ((summary.q - q).abs() < 1e-8)]
    assert len(selected) == 1
    print(selected.to_string(index=False), flush=True)

if __name__ == '__main__':
    standard = run('cx_s13_cac_oe_224_e80', 'cac')
    # S8's 0.520 reference covers seven standard splits with val-policy rel_maha.
    matched = standard.query("policy == 'val' and method == 'rel_maha'").sort_values(
        ['mean', 'worst'], ascending=False).iloc[0]
    best_train = standard.query("policy == 'train'").sort_values(
        ['mean', 'worst', 'method', 'q'], ascending=[False,False,True,True]).iloc[0]
    report(standard, 'val', 'rel_maha', matched.q)
    report(standard, 'train', best_train.method, best_train.q)
    if matched['mean'] > 0.520:
        winner, method, q = 'S13', best_train.method, float(best_train.q)
        print('Fresh-pair selection', winner, method, q, flush=True)
        fresh = run('cx_s13f_cac_oe_224_e80', 'cac', 'fresh', 1)
    else:
        winner, method, q = 'S8', 'c_relmaha_ent', 0.92
        print('Fresh-pair selection', winner, method, q, flush=True)
        fresh = run('cx_s8f_oe_224_e80', 'ce', 'fresh', 1)
    report(fresh, 'train', method, q)
    if datetime.now(timezone.utc) + timedelta(hours=2) < datetime(2026, 12, 19, 11, tzinfo=timezone.utc):
        wide = run('cx_s12_oe_224_wide', 'ce', extra=('--widths', '40', '80', '160', '320'))
        matched = wide.query("policy == 'val' and method == 'rel_maha'").sort_values('mean', ascending=False)
        report(wide, 'val', 'rel_maha', matched.iloc[0].q)
        report(wide, 'train', 'c_relmaha_ent', 0.92)
    else:
        print('Wide run skipped because less than two hours remain.', flush=True)
