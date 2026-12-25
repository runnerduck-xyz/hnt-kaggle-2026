"""Short GPU integration checks. These do not write production outputs."""
import train as g
from common import *
import torch,tempfile
from category import fit
g.steps=30
stream=torch.cuda.Stream()
stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream), tempfile.TemporaryDirectory(dir=R) as tmp:
    g.R=Path(tmp)
    g.n=4
    for arm,cls in [('pcen',g.XVector),('cnn',g.SplitCNN)]:
        torch.manual_seed(43)
        net=cls().cuda()
        g.train(net,arm,0,43,'smoke_'+arm)
        g.embed(net,arm,arm)
        a=np.load(g.R/(arm+'.npz'))
        assert a['embedding'].shape==(4,768)
        a.close()
        log(arm,'ok')
x=np.load(R/'features.npz')['x']
z,_=fit(x,0,42,steps=5)
assert np.isfinite(z).all()
log('category ok')


