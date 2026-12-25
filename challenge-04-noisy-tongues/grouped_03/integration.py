"""Exercise the pipeline in an isolated directory using synthetic network outputs."""
import category,evaluate,pipeline,stack,tempfile
from common import *
from safetensors.torch import save_file
import torch
with tempfile.TemporaryDirectory(dir=R) as workspace:
    root=Path(workspace)/'sim'
    root.mkdir()
    for mod in [category,evaluate,pipeline,stack]:
        mod.R=root
    dummy=np.random.default_rng(80)
    np.savez(root/'features.npz',ids=ids,x=dummy.normal(size=(n,915)).astype('f'))
    for arm in ['logmel','pcen','cnn']:
        for f in range(5):
            for s in [42,43]:
                key=f'{arm}_{f}_{s}'
                a=dict(ids=ids,language=dummy.normal(size=(n,5)))
                if key=='logmel_0_42':
                    a.update(embedding=dummy.normal(size=(n,768)).astype('f'),count=np.full(n,15))
                np.savez(root/(key+'.npz'),**a)
                if key=='logmel_0_42':
                    category.process(arm,f,s)
                else:
                    np.savez(root/('clip_'+key+'.npz'),ids=ids[fold==f],category=dummy.normal(size=((fold==f).sum(),12)))
    for ext in (False,True):
        # Replace the DSP comparison with random logits for this software check.
        evaluate.G=root
        np.savez(root/'DSP.npz',ids=ids,logits=dummy.normal(size=(3,n,17)))
        models,L,C=evaluate.collect(ext)
        summary=evaluate.evaluate(root/'reports',models,L,C)
        assert len(summary)==19+3*ext
        # Exercise the live updater against the original report layout.
        from live_fusions import update
        original=summary.drop(index=['fusion_A','fusion_B'])
        original.to_csv(root/'reports'/'summary.csv')
        revised=update(root/'reports')
        np.testing.assert_allclose(revised.loc[summary.index],summary)
    log('Isolated integration check passed')
