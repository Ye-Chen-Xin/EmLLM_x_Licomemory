"""Project extension: joint scoring on one legal EM-LLM refinement window."""

import math

import torch

from .common import require, span


def options(cfg):
    raw = cfg.get("smc", {})
    require(isinstance(raw, dict) and set(raw) <= {"alpha", "epsilon"}, "invalid segment.smc")
    alpha, eps = raw.get("alpha", 0.5), raw.get("epsilon", 1e-8)
    for name, value in (("alpha", alpha), ("epsilon", eps)):
        require(type(value) in (float, int) and math.isfinite(value), f"invalid SMC {name}")
    require(0 <= alpha <= 1, "SMC alpha must be in [0, 1]")
    require(eps > 0, "SMC epsilon must be positive")
    return {"alpha": float(alpha), "epsilon": float(eps)}


def ratio_options(cfg):
    raw = cfg.get("smc_ratio", {})
    require(isinstance(raw, dict) and set(raw) <= {"epsilon"}, "SMC_RATIO only accepts epsilon")
    eps = options({"smc": raw})["epsilon"]
    require(math.isfinite(1.0 / eps), "SMC_RATIO epsilon too small for FP64")
    return {"epsilon": eps}


def _normalize(x, eps):
    x = x.double()
    low = x.min()
    width = x.max() - low
    if width < eps or width == 0:
        return torch.zeros_like(x)
    return ((x - low) / width).clamp(0, 1)


def _joint(m, c, alpha, epsilon):
    mn, cn = _normalize(m, epsilon), _normalize(c, epsilon)
    return mn, cn, alpha * torch.log1p(mn) - (1 - alpha) * torch.log1p(cn)


def smc_score(modularity, conductance, alpha=0.5, eps=1e-8):
    """Log score for one nonempty vector of valid candidate pairs."""
    params = options({"smc": {"alpha": alpha, "epsilon": eps}})
    require(
        modularity.ndim == 1 and modularity.numel() and modularity.shape == conductance.shape,
        "invalid SMC score shapes",
    )
    require(
        torch.isfinite(modularity).all() and torch.isfinite(conductance).all(),
        "non-finite SMC scores",
    )
    return _joint(modularity, conductance, **params)[2]


def choose(lib, local, initial, first, last, origin, params, *, native=False):
    """Block positions [first,last) map to local graph indices via position - origin."""
    ratio = "alpha" not in params
    with span(
        "smc_ratio_window" if ratio else "smc_window",
        initial=initial,
        first=first,
        last=last,
        side=len(local),
        **params,
    ) as log:
        raw = {"modularity": [], "conductance": []}
        errors = []
        valid = []
        for pos in range(first, last):
            split = pos - origin
            communities = (
                [list(range(split)), list(range(split, len(local)))]
                if 0 < split < len(local)
                else None
            )
            for name, values in raw.items():
                try:
                    if communities is None:
                        raise ValueError("empty community")
                    value = (
                        lib.modularity(local, communities)
                        if name == "modularity"
                        else lib.conductance(local, communities)[0]
                    )
                    value = float(value)
                    if not math.isfinite(value):
                        raise ValueError(f"nonfinite {value}")
                except Exception as exc:
                    errors.append(
                        {"position": pos, "metric": name, "reason": f"{type(exc).__name__}: {exc}"}
                    )
                    value = None
                values.append(value)
            if all(v[-1] is not None for v in raw.values()):
                valid.append(pos)
        size = last - first
        result = {
            "first": first,
            "last": last,
            "initial": initial,
            "side": len(local),
            "subgraph": [origin, origin + len(local)],
            **params,
            **raw,
            "modularity_norm": [None] * size,
            "conductance_norm": [None] * size,
            "scores": [None] * size,
            "invalid": errors,
            "fallback": None,
            "ties": [],
            "best_score": None,
            "original_score": None,
        }
        if ratio:
            result["objective"] = "M_norm/(C_norm+epsilon)"
        cut = initial
        if not valid:
            result["fallback"] = "no_valid_candidates"
        else:
            m, c = [
                torch.tensor([values[p - first] for p in valid], dtype=torch.float64)
                for values in raw.values()
            ]
            if ratio:
                eps = params["epsilon"]
                mn, cn = _normalize(m, eps), _normalize(c, eps)
                j = mn / (cn + eps)
            else:
                mn, cn, j = _joint(m, c, **params)
            for name, tensor in zip(("modularity_norm", "conductance_norm", "scores"), (mn, cn, j)):
                for p, v in zip(valid, tensor.tolist()):
                    result[name][p - first] = v
            if first <= initial < last:
                result["original_score"] = result["scores"][initial - first]
            # Exact endpoint ordering, including sub-epsilon raw differences.
            alpha = params.get("alpha")
            objective = m if alpha == 1 else -c if alpha == 0 else j
            ties = [valid[i] for i in torch.where(objective == objective.max())[0].tolist()]
            result["ties"] = ties
            if (ratio or 0 < alpha < 1) and not (mn.any() or cn.any()):
                result["fallback"] = "both_metrics_flat"
            else:
                cut = ties[0] if native else min(ties, key=lambda p: (abs(p - initial), p))
                result["best_score"] = result["scores"][cut - first]
        result.update(selected=cut, displacement=cut - initial)
        log.update(
            selected=cut, invalid=errors, fallback=result["fallback"], valid_count=len(valid)
        )
        return cut, result


def legacy(lib, graph, points, offset, minimum, shift, params):
    """Compatibility with the project's explicit native policy, in unshifted block coordinates."""
    previous = 0
    cuts, trace = [], []
    for i, t in enumerate(points):
        event = t + offset
        if (i and t - points[i - 1] < minimum) or (not i and offset + shift and event < minimum):
            continue
        gap = event - previous
        if gap > minimum and t - shift > minimum:
            half = gap // 2
            start, end = max(0, previous - half), min(len(graph), event + half)
            first = max(offset + shift, previous) + minimum - offset
            cut, record = choose(
                lib,
                graph[start:end, start:end].contiguous(),
                t,
                first,
                t,
                start - offset,
                params,
                native=True,
            )
            trace.append(record)
        else:
            cut = t
        cuts.append(cut)
        previous = cut + offset
    return cuts, trace
