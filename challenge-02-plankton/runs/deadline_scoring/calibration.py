"""Novelty scores calibrated on training examples only."""
import torch
import torch.nn.functional as F


def fit_extra(feat, logits, labels, st, method, raw_scores):
    if method == "rel_maha+entropy+m64":
        diff = F.normalize(feat, dim=1) - st["stat_means"][labels]
        own = ((diff @ st["stat_prec"]) * diff).sum(1)
        # Pool each class's squared distances with 64 samples of the global mean.
        radii = [(own[labels == c].sum() + 64 * own.mean()) / ((labels == c).sum() + 64)
                 for c in range(len(st["stat_means"]))]
        st["stat_radii"] = torch.stack(radii).clamp_min(1e-8)
    elif method == "class10":
        levels = torch.linspace(0, 1, 201, device=feat.device)
        scores = raw_scores(feat, logits, st)
        for key in ("rel_maha", "entropy"):
            st["stat_class_" + key] = torch.stack([
                torch.quantile(scores[key][labels == c].float(), levels)
                for c in range(len(st["stat_means"]))])


def class10(logits, rs, ref, st):
    cls = logits.argmax(1)
    parts = []
    conditional = []
    for key in ("rel_maha", "entropy"):
        v = rs[key].contiguous()
        curves = st["stat_class_" + key][cls]
        parts.append(torch.searchsorted(ref[key], v).float() / len(ref[key]))
        conditional.append(torch.searchsorted(curves, v[:, None]).float().flatten() / curves.shape[1])
    base = torch.stack(parts).mean(0)
    return base + 0.1 * (torch.stack(conditional).mean(0) - base)
