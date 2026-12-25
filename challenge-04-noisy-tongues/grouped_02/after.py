from common import *
import subprocess
for name in ['net','ivector','boau']:
    assert np.array_equal(np.load(R/(name+'.npz'))['ids'],ids)
for key in ['clicks','finish','verify']:
    guard()
    log('python -u grouped_02/'+key+'.py')
    with open(R/(key+'.log'),'w') as out:
        subprocess.run([sys.executable,'-u',str(R/(key+'.py'))],check=True,stdout=out,stderr=subprocess.STDOUT)
    log('done',key)
