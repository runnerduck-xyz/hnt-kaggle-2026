import subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent
for _ in range(300):
    if 'ready' in (root/'prepare.log').read_text(): break
    if (root/'prepare.err').stat().st_size: raise RuntimeError('check prepare.err')
    time.sleep(2)
else: raise TimeoutError()
for script in ['groups','mlp']:
    subprocess.run([sys.executable,'-u',str(root/(script+'.py'))],check=True)
