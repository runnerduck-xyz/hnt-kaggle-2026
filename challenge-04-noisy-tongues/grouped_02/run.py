"""Reproduce the complete experiment in a fresh directory beside grouped_01."""
from common import *
import subprocess

def run(script):
    guard()
    log('python -u grouped_02/'+script+'.py')
    with open(R/(script+'.log'),'w') as stream:
        return subprocess.Popen([sys.executable,'-u',str(R/(script+'.py'))],stdout=stream,stderr=subprocess.STDOUT)

if any(R.glob('*.npz')) or (R/'mel.bin').exists():
    raise SystemExit('Preserve existing results. Copy scripts to a fresh sibling folder first.')
if run('cache').wait(): raise RuntimeError('cache failed')
gpu=run('gpu')
sdc=run('sdc')
cpu_status=sdc.wait() or run('classical').wait()
gpu_status=gpu.wait()
log('exit codes',gpu_status,cpu_status)
if gpu_status or cpu_status: raise RuntimeError('Check logs before continuing')
if run('after').wait(): raise RuntimeError('See after.log and stage logs')
log('complete')
