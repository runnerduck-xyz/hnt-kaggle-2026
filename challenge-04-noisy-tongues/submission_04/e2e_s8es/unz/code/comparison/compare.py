"""Paired out-of-fold comparison. Run features.py first."""
from features import ROOT, DATA, np, pd
import torch
from torch import nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
LANG = 'ar en es fr zu'.split()
CATS = ('autos_vehicles comedy education entertainment film_animation howto_style '
        'news_politics nonprofits_activism people_blogs science_technology sports travel_events').split()
N = len(LANG)

def model(width):
    return nn.Sequential(nn.Linear(width,256),nn.LayerNorm(256),nn.GELU(),
                         nn.Dropout(.35),nn.Linear(256,128),nn.GELU(),
                         nn.Dropout(.2),nn.Linear(128,N+len(CATS)))

def fit(x,y,seed):
    torch.manual_seed(seed)
    net = model(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(),lr=.002, weight_decay=.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,24)
    losses = [nn.CrossEntropyLoss(weight=torch.bincount(t,minlength=k).float().clamp(min=1)**(-.5))
              for t,k in zip(y.T,[N,len(CATS)])]
    for epoch in range(24):
        for ix in torch.randperm(len(x)).split(128):
            out = net(x[ix])
            loss = .4*losses[0](out[:,:N],y[ix,0])+.6*losses[1](out[:,N:],y[ix,1])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return net.eval()

def score(y,pred):
    lang = f1_score(y[:,0],pred[:,0],average='macro')
    cat = f1_score(y[:,1],pred[:,1],average='macro')
    return dict(language=lang,categories=cat,weighted=.4*lang+.6*cat)

def compare():
    df = pd.read_csv(DATA/'train.csv')
    cache = np.load(ROOT/'train_features.npz')
    assert np.array_equal(cache['ids'],df.Id) and df.Id.is_unique
    y = torch.tensor([[LANG.index(a),CATS.index(b)] for a,b in zip(df.language,df.categories)])
    folds = list(StratifiedKFold(5,shuffle=True,random_state=42).split(df,df.language))
    report,details = [],[]
    oof = df[['Id','language','categories']].copy()
    for mode,name in enumerate(['baseline','denoised']):
        x = torch.from_numpy(cache['X'][:,mode])
        preds = torch.empty_like(y)
        for i,(tr,va) in enumerate(folds):
            oof.loc[va,'fold'] = i
            z = ((x-x[tr].mean(0))/x[tr].std(0).clamp(min=1e-6)).clamp(-6,6)
            logits = []
            for seed in [42,43,44]:
                net = fit(z[tr],y[tr],seed)
                with torch.no_grad():
                    logits.append(net(z[va]))
            output = torch.stack(logits).mean(0)
            preds[va,0] = output[:,:N].argmax(1)
            preds[va,1] = output[:,N:].argmax(1)
            row = dict(mode=name,fold=i,**score(y[va],preds[va]))
            print(row,flush=True)
            report.append(row)
        row = dict(mode=name,fold='pooled',**score(y,preds))
        print(row,flush=True)
        report.append(row)
        for j,labels in enumerate([LANG,CATS]):
            oof[name+('_language' if j==0 else '_categories')] = [labels[idx] for idx in preds[:,j]]
            for k,label in enumerate(labels):
                details.append(dict(mode=name,label=label,support=int((y[:,j]==k).sum()),
                                    predicted=int((preds[:,j]==k).sum()),
                                    f1=f1_score(y[:,j]==k,preds[:,j]==k)))
    for filename,table in [('scores',report),('labels',details),('oof',oof)]:
        pd.DataFrame(table).to_csv(ROOT/(filename+'.csv'),index=False)

if __name__=='__main__':
    compare()
