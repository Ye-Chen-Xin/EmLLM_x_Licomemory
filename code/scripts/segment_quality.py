"""Small LoCoMo10 segmentation diagnostics. No gold QA or downstream model input."""

import math
import re
from bisect import bisect_right
from collections import Counter
from itertools import pairwise


def topic_distances(sources, path):
    """Use unit CLS vectors only in memory. Each gap needs two messages on each side."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True).eval().to("cuda")
    sessions = [s for conv in sources for s in conv]
    lines = [s["text"][slice(*m["content_span"])] for s in sessions for m in s["turns"]]
    vectors = []
    with torch.inference_mode():
        for i in range(0, len(lines), 48):
            x = tok(lines[i : i + 48], padding=True, return_tensors="pt").to("cuda")
            v = model(**x).last_hidden_state[:, 0]
            vectors.append(torch.nn.functional.normalize(v).cpu())
    v = torch.cat(vectors)
    out = {}
    for i, conv in enumerate(sources):
        out[str(i)] = {}
        for s in conv:
            n = len(s["turns"])
            pair = v[: n - 1] + v[1:n]
            dist = 1 - torch.cosine_similarity(pair[:-2], pair[2:])
            out[str(i)][s["sid"]] = [round(d, 7) for d in dist.tolist()]
            v = v[n:]
    assert not len(v)
    return out


def measure(s, row, distances, start):
    """Accumulate sufficient statistics for a within-session point-biserial correlation."""
    text, turns = s["text"], s["turns"]
    assert s["text_hash"] == row["text_hash"] and row["sid"] == s["sid"]
    assert row["bounds"][0] == 0 and row["bounds"][-1] == len(text)
    cuts = row["bounds"][1:-1]
    assert all(0 < c < len(text) for c in cuts) and cuts == sorted(set(cuts))
    edges = [0, *row["final_cuts"], row["token_count"]]
    lens = [b - a for a, b in pairwise(edges)]
    assert len(lens) == len(cuts) + 1 and all(0 < t <= 512 for t in lens)
    starts = {t["span"][0] for t in turns}
    spans = [t["content_span"] for t in turns]
    ids = [bisect_right(cuts, (a + b) / 2) for a, b in spans]
    labels = [int(l != r) for l, r in pairwise(ids[1:-1])]
    assert len(labels) == len(distances)
    k = len(labels)
    mean = sum(distances) / k if k else 0
    p = sum(labels) / k if k else 0
    loss = [t["nll"] for t in row["tokens"][max(1, 8192 - start) :]]
    return Counter(
        sessions=1,
        messages=len(turns),
        events=len(lens),
        tokens=row["token_count"],
        cuts=len(cuts),
        forced=len(row["forced_cuts"]),
        intact=sum(not any(a < c < b for c in cuts) for a, b in spans),
        turn=sum(c in starts for c in cuts),
        aligned=sum(text[c - 1] == "\n" or bool(re.search(r"[.!?]\s*$", text[:c])) for c in cuts),
        word=sum(text[c - 1].isalpha() and text[c].isalpha() for c in cuts),
        short=sum(t < 32 for t in lens),
        long=sum(t > 256 for t in lens),
        nll=row["nll_sum"],
        valid=row["valid_nll_count"],
        late_nll=sum(loss),
        late_valid=len(loss),
        extrapolated=int(row.get("rope_extrapolated", False)),
        gaps=k,
        breaks=sum(labels),
        d2=sum((d - mean) ** 2 for d in distances),
        b2=k * p * (1 - p),
        db=sum((d - mean) * (b - p) for d, b in zip(distances, labels)),
    )


def metrics(c):
    events, cuts = c["events"], c["cuts"]

    def pct(num, den):
        return 100 * num / den if den else 0.0

    def ppl(nll, valid):
        return math.exp(nll / valid) if valid else None

    return {
        "topic": c["db"] / math.sqrt(c["b2"] * c["d2"]) if c["b2"] and c["d2"] else None,
        "intact": pct(c["intact"], c["messages"]),
        "middle": pct(events - c["short"] - c["long"], events),
        "aligned": pct(c["aligned"], cuts),
        "turn": pct(c["turn"], cuts),
        "word": pct(c["word"], cuts),
        "short": pct(c["short"], events),
        "long": pct(c["long"], events),
        "forced": pct(c["forced"], cuts),
        "mean_tokens": c["tokens"] / events,
        "events": events,
        "sessions": c["sessions"],
        "tokens": c["tokens"],
        "extrapolated": c["extrapolated"],
        "ppl": ppl(c["nll"], c["valid"]),
        "early_ppl": ppl(c["nll"] - c["late_nll"], c["valid"] - c["late_valid"]),
        "late_ppl": ppl(c["late_nll"], c["late_valid"]),
    }
