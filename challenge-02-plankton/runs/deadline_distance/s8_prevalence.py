"""Frozen S8 score comparison with only true-label evaluation mass varied."""
from screen import C, HERE, ROOT, F, torch, np, pd, ku


def compare(path, pair):
    with np.load(path) as d:
        classes, ii = np.unique(d["y_fit"], return_inverse=True)
        fit = torch.from_numpy(ii).long()
        n = len(fit)
        y = d["y_eval"]
        f, l = [torch.tensor(np.concatenate([d[k+"_fit"], d[k+"_eval"]])).float()
                for k in ("f", "l")]
    C.N_CLS = len(classes)
    assert l.shape[1] == len(classes) == 12
    assert not set(pair).intersection(classes)
    assert set(y) == set(classes) | {C.UNK}
    st = C.fit_stats(f[:n], fit)
    raw = C.raw_scores(f, l, st)
    def ranks(s):
        ref = torch.quantile(s[:n], torch.linspace(0, 1, 201))
        return torch.searchsorted(ref, s.contiguous()).float() / len(ref)
    r, e = (ranks(raw[k]) for k in ("rel_maha", "entropy"))
    dz = F.normalize(f, dim=1)[:,None,:] - st["stat_means"][None]
    d2 = torch.einsum("bcd,de,bce->bc", dz, st["stat_prec"], dz)
    dist = d2[torch.arange(n),fit]
    radius = (torch.bincount(fit, weights=dist) + 64 * dist.mean()) / (fit.bincount() + 64)
    corrected = ranks((d2 / radius[None]).min(1).values)
    labels = classes[l[n:].argmax(1).numpy()]
    ix = np.append(classes, C.UNK)
    for method, score in [("v1", (r+e)/2), ("m64", (r+e+corrected)/3)]:
        cutoff = torch.quantile(score[:n], .92).item()
        pred = np.where(score[n:].numpy() > cutoff, C.UNK, labels)
        cm = np.bincount(y * 15 + pred, minlength=225).reshape(15, 15)[np.ix_(ix,ix)]
        observed = cm.sum(1) / cm.sum()
        conditional = cm / cm.sum(1, keepdims=True)
        for mix in ("natural", "uniform"):
            known = (observed[:-1] / observed[:-1].sum() if mix == "natural"
                     else np.full(len(classes), 1 / len(classes)))
            for index, p in enumerate((observed[-1], .15, .25, .35, .45)):
                target = np.append((1-p) * known, p)
                weighted = target[:,None] * conditional
                assert np.allclose(weighted.sum(1), target)
                f1 = 2 * weighted.diagonal() / (weighted.sum(0) + weighted.sum(1))
                k, u = f1[:-1].mean(), f1[-1]
                if p == observed[-1] and mix == "natural":
                    assert np.allclose((k,u), ku(y, pred, classes))
                yield dict(pair="%d_%d" % pair, mix=mix, method=method, cutoff=cutoff,
                           prevalence="observed" if index == 0 else f"{p:.2f}",
                           K=k, U=u, score=k*u)


def main():
    rows = []
    for pair in [(0,9), (1,12), (5,13), (6,8), (2,4), (3,10), (7,11)]:
        path = ROOT / "results" / ("cx_s8f_oe_224_e80_fresh_s1_%d_%d.npz" % pair)
        rows.extend(compare(path, pair))
    data = pd.DataFrame(rows)
    data.to_csv(HERE / "s8_prevalence_folds.csv", index=False)
    paired = data.pivot(index=["mix","prevalence","pair"], columns="method", values="score")
    paired["delta"] = paired.m64 - paired.v1
    paired["win"] = paired.delta > 0
    summary = paired.groupby(["mix","prevalence"]).agg(
        v1=("v1","mean"), m64=("m64","mean"), delta=("delta","mean"),
        wins=("win","sum"), worst_v1=("v1","min"), worst_m64=("m64","min"),
        min_delta=("delta","min"), max_delta=("delta","max"))
    summary.to_csv(HERE / "s8_prevalence_summary.csv")
    print(summary.to_string(float_format=lambda v: f"{v:.5f}"))
    print(paired.delta.unstack("pair").to_string(float_format=lambda v: f"{v:.5f}"))


if __name__ == "__main__":
    main()
