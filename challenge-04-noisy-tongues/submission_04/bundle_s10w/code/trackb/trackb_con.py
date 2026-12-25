"""Contrastive topic fine-tune of Track B (fallback, pre-registered in comparisons.md 2026-12-19 ~06:25).

Starts from trackb/srcA_<fold>_42.safetensors (the pilot's arm A) and trains 2000 more steps.
  E0  control: continuation with the normal recipe only
  E1  same, plus an auxiliary supervised-contrastive loss (weight 0.1, temperature 0.1) on a
      projection of the clip vector. Each step draws one language from {ar, en, fr}, then up to
      4 distinct topics of that language with >= 2 training-fold proxy groups, then for each
      topic two clips from two different proxy groups. Positive = the pair partner (same topic,
      different log-mel cluster); negatives = the other clips of the step (different topic,
      same language). Labels are single, so every pair is unambiguous. es and zu are skipped
      (at most 2 eligible topics). The projection head is dropped at inference.
Both arms forward the same 8 main + 8 pair clips each step (identical batches, augmentation and
BatchNorm updates); only E1 adds the contrastive term. Main loss is unchanged (0.75 category CE +
0.25 language CE on the 8 main clips).

Usage: python trackb/trackb_con.py <E0|E1> <fold> [seed]
"""
import os, sys, time, math, json
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file, load_file

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R))
import trackb_src as S  # noqa: E402  (data, folds, groups, pool_u; no side effects beyond loading arrays)
from milnet import MIL, front, T, K, B  # noqa: E402

STEPS, WARM, PEAK, W_CON, TEMP = 2000, 100, 3e-4, 0.1, 0.1
dev = 'cuda'


def main():
    arm, which = sys.argv[1], int(sys.argv[2])
    assert arm in ('E0', 'E1')
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
    key = f'con{arm}_{which}_{seed}'
    torch.manual_seed(seed + 7)
    rng = np.random.default_rng(seed + 7)
    prng = np.random.default_rng(seed + 99)
    cache = np.memmap(S.G2 / 'mel.bin', mode='c', dtype='uint8').reshape(-1, 80)
    audio = torch.from_numpy(cache).to(dev)
    del cache
    t = torch.arange(T, device=dev)
    freq = torch.arange(80, device=dev)
    L = torch.tensor(S.length, device=dev)
    O = torch.tensor(S.offset, device=dev)
    fold, c, y, grp = S.fold, S.c, S.y, S.grp
    tr = np.flatnonzero(fold != which)
    counts = np.bincount(c[tr], minlength=12)
    prob = (counts.astype(float) ** -.5)[c[tr]]
    prob /= prob.sum()
    # eligible (language, topic) -> {group: clips}, training fold only
    elig = {}
    for li in (0, 1, 3):  # ar, en, fr
        for k in range(12):
            ix = tr[(y[tr] == li) & (c[tr] == k)]
            gd = {}
            for i in ix:
                gd.setdefault(grp[i], []).append(i)
            if len(gd) >= 2:
                elig.setdefault(li, {})[k] = {g: np.array(v) for g, v in gd.items()}
    elig = {li: d for li, d in elig.items() if len(d) >= 2}
    assert elig, 'no eligible pairs: skip'
    net = MIL().to(dev)
    net.load_state_dict(load_file(str(R / f'srcA_{which}_{seed}.safetensors'), device=dev))
    params = sum(p.numel() for p in net.parameters())
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed + 2000)
        proj = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 128)).to(dev)
    log = lambda *a: print(time.strftime('%H:%M:%S'), round(time.perf_counter() - start, 1), *a, flush=True)
    log(key, 'params', params, 'steps', STEPS, 'eligible', {S.LANG[li]: len(d) for li, d in elig.items()})
    opt = torch.optim.AdamW(net.parameters(), lr=PEAK, weight_decay=.03)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / WARM) * .5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)) + 1e-3)
    popt = torch.optim.AdamW(proj.parameters(), lr=1e-3, weight_decay=.03)
    Yc = torch.tensor(c, device=dev)
    Yl = torch.tensor(y, device=dev)

    def read(st):
        return audio[st[:, None] + t].transpose(1, 2).float() / 7 - 18.5

    def crop_starts(ix):
        ixt = torch.as_tensor(ix, device=dev)
        span = (L[ixt] - T + 1).clamp(min=1)
        return O[ixt] + (torch.rand(len(ix), device=dev) * span).long()

    def pairs():
        langs = sorted(elig)
        li = langs[prng.integers(len(langs))]
        topics = sorted(elig[li])
        pick = prng.choice(topics, min(4, len(topics)), replace=False)
        out, lab = [], []
        for k in pick:
            gs = sorted(elig[li][k])
            g1, g2 = prng.choice(gs, 2, replace=False)
            out += [prng.choice(elig[li][k][g1]), prng.choice(elig[li][k][g2])]
            lab += [k, k]
        while len(out) < 8:  # pad with unused slots (no contrastive role) to keep batch shape fixed
            out.append(out[-1]); lab.append(-1)
        return np.array(out), np.array(lab)

    def supcon(z, lab):
        z = F.normalize(z, dim=1)
        sim = z @ z.T / TEMP
        n = len(lab)
        lab_t = torch.as_tensor(lab, device=dev)
        valid = lab_t >= 0
        eye = torch.eye(n, dtype=torch.bool, device=dev)
        pos = (lab_t[:, None] == lab_t[None]) & ~eye & valid[:, None] & valid[None]
        cand = ~eye & valid[None]
        sim = sim.masked_fill(~cand, -1e9)
        logp = sim - sim.logsumexp(1, keepdim=True)
        rows = pos.any(1)
        return -(logp.masked_fill(~pos, 0).sum(1)[rows] / pos.sum(1)[rows]).mean()

    BB = 2 * B
    net.train()
    for step in range(STEPS):
        clips = rng.choice(tr, B, p=prob)
        pc, plab = pairs()
        allc = np.r_[clips, pc]
        flat = np.repeat(allc, K)
        noise = rng.choice(tr, BB * K)
        x = read(crop_starts(flat))
        nb = len(flat)
        rand = lambda: torch.rand(nb, 1, 1, device=dev)
        eqc = F.interpolate(torch.randn(BB, 1, 6, device=dev), size=80, mode='linear', align_corners=False).repeat_interleave(K, 0)
        gain = (torch.rand(BB, 1, 1, device=dev) * 3 - 1.5).repeat_interleave(K, 0)
        x = x + eqc.transpose(1, 2) * .65 + gain
        x = torch.logaddexp(x, read(crop_starts(noise)) - rand() * 4 - 2 - 20 * (rand() > .4))
        x = front(x)
        x = x.masked_fill((freq[None, :, None] - rand() * 80).abs() < rand() * 6, 0)
        x = x.masked_fill((t - rand() * T).abs() < rand() * 25, 0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            v = net.crops(x)
        zc, zl, u = S.pool_u(net, v.float(), [K] * BB)
        cl = torch.as_tensor(clips, device=dev)
        loss = .75 * F.cross_entropy(zc[:B], Yc[cl], label_smoothing=.05) + .25 * F.cross_entropy(zl[:B], Yl[cl], label_smoothing=.05)
        closs = supcon(proj(u[B:]), plab)
        if arm == 'E1':
            loss = loss + W_CON * closs
        opt.zero_grad(set_to_none=True)
        popt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if arm == 'E1':
            popt.step()
        if (step + 1) % 250 == 0:
            assert math.isfinite(loss.item())
            log(key, 'step', step + 1, 'loss', round(loss.item(), 4), 'supcon', round(closs.item(), 4))
    save_file(net.state_dict(), str(R / f'{key}.safetensors'))
    va = np.flatnonzero(fold == which)
    net.eval()
    out = np.zeros((len(va), 17), 'f')
    with torch.inference_mode():
        for j, i in enumerate(va):
            last = max(S.length[i] - T, 0)
            st = S.offset[i] + np.unique(np.r_[np.arange(0, last, 250), last])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                v = net.crops(front(read(torch.tensor(st, device=dev))))
            zc, zl, _ = S.pool_u(net, v.float(), [len(st)])
            out[j] = np.r_[zl[0].cpu().numpy(), zc[0].cpu().numpy()]
    np.savez(R / f'{key}.npz', ids=S.ids[va], logits=out)
    from sklearn.metrics import f1_score
    log(key, 'fold cat macroF1', round(f1_score(c[va], out[:, 5:].argmax(1), average='macro'), 4))
    (R / f'{key}.json').write_text(json.dumps(dict(key=key, arm=arm, fold=which, steps=STEPS, peak_lr=PEAK, w_con=W_CON,
                                                    temp=TEMP, init=f'srcA_{which}_{seed}', seconds=time.perf_counter() - start)))


start = time.perf_counter()
if __name__ == '__main__':
    main()
