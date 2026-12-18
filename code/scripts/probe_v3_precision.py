from lico_events.common import load
from lico_events.segment import forward, native, bidirectional
from lico_events.models import local
import torch
from collections import Counter

base = "artifacts/v3.0.0/c0/"
m = load(base + "segment/q25_7b_inst/SM")
c = m["config"]
model, tok = local(c["profiles"]["segment"], c["runtime"])
lib = native("../documents/EM-LLM-model-main")
stats = Counter()
for r in m["data"]:
    _, loss, k, _ = next(forward(model, [t["id"] for t in r["tokens"]], r["layers"], 2048, 4096))
    assert max(abs(t["nll"] - v) for t, v in zip(r["tokens"][1:], loss[1:])) < 1e-4

    def graph(keys):
        return torch.einsum("blhtd,blhTd->btT", keys, keys)[0].cpu()

    g = graph(k)
    f = graph(k.float())

    def search(a):
        return bidirectional(lib, a, r["initial"], 0, "modularity", 8, 16, 16)

    assert search(g)[0] == r["refined"]
    for j, d in enumerate(r["debug"][0]["search"]):
        a, b = d["subgraph"]
        lo = d["first"]
        hi = d["last"]
        t = d["initial"]
        stats["n"] += 1
        for key, A in [("bf", g), ("up", g.float()), ("fp", f)]:
            vals = lib.calc_adjacent_similarity_with_offset(
                A[a:b, a:b].contiguous(), lo - a, hi - a, lib.modularity
            )
            best = min(
                [lo + i for i in torch.where(vals == vals.max())[0].tolist()],
                key=lambda x: (abs(x - t), x),
            )
            stats[key + "changed"] += int(best != d["selected"])
            stats[key + "edge"] += int(best in (lo, hi - 1))
            stats[key + "negative"] += int(vals.max() < 0)
            stats[key + "tied"] += int((vals == vals.max()).sum() > 1)
            if r["sid"] == "D1":
                print(j, key, best, float(vals.max()), flush=True)
    if r["sid"] == "D1":
        print("fp32 sequential", search(f)[0], flush=True)
    print(r["sid"], stats, flush=True)
