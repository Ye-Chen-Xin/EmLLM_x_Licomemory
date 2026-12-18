"""Compare message_C before and after in-memory KV caching. No model or KV files needed."""

import json
from collections import Counter
from pathlib import Path

from lico_events.common import load, require
from lico_events.source import replay

ROOTS = [Path("artifacts") / v / "message_C" for v in ("v3.3.1", "v3.3.2")]
MODES = ("S", "SM", "SC", "SMC", "SMC_RATIO")


def compare():
    counts = Counter()
    cuts = [{mode: set() for mode in (*MODES, "initial")} for _ in ROOTS]
    for i in range(10):
        cid = f"c{i}"
        sources = [load(root / cid / "source", "source") for root in ROOTS]
        require(sources[0]["id"] == sources[1]["id"], "source mismatch")
        old_tokens = {}
        for n, root in enumerate(ROOTS):
            path = root / cid / "segment/llama3_8b_inst"
            for mode in MODES:
                obj = load(path / mode, "segments")
                conf = obj["config"]
                require(bool(conf["segment"].get("kv_cache")) == bool(n), "cache mode mismatch")
                replay(sources[n], obj)
                if not n and mode == "S":
                    ref = conf
                require(conf["profiles"] == ref["profiles"], "model mismatch")
                for key, value in ref["segment"].items():
                    require(conf["segment"][key] == value, f"changed parameter {key}")
                for r in obj["data"]:
                    sid = r["sid"]
                    cuts[n][mode].update((cid, sid, b) for b in r["bounds"][1:-1])
                    if mode != "S":
                        continue
                    cuts[n]["initial"].update((cid, sid, b) for b in r["initial"])
                    if not n:
                        old_tokens[sid] = r["tokens"]
                        continue
                    counts["sessions"] += 1
                    counts["tokens"] += len(r["tokens"])
                    for a, b in zip(old_tokens[sid], r["tokens"], strict=True):
                        require(a["id"] == b["id"] and a["offset"] == b["offset"], "token mismatch")
                        if a["nll"] is not None:
                            diff = abs(a["nll"] - b["nll"])
                            counts["abs_nll_change"] += diff
                            counts["max_nll_change"] = max(counts["max_nll_change"], diff)
            with (path / "trace.jsonl").open() as f:
                for line in f:
                    row = json.loads(line)
                    require(
                        row["status"] == "ok" and not row.get("cache_hit"), "failed or replayed"
                    )
                    if row["operation"] == "forward":
                        counts[f"processed_{n}"] += row["processed_tokens"]
                        if n:
                            require(
                                row["processed_tokens"] == row["unique_tokens"], "prefix recomputed"
                            )
                            counts["cold_starts"] += row["kv_tokens_before"] == 0
    require(
        counts["sessions"] == counts["cold_starts"] == 272
        and counts["tokens"] == counts["processed_1"],
        "incomplete",
    )
    print(dict(counts))
    print(
        "mean absolute NLL difference",
        counts["abs_nll_change"] / (counts["tokens"] - counts["sessions"]),
    )
    print("mode old new shared removed added Jaccard")
    for name in cuts[0]:
        a, b = [entry[name] for entry in cuts]
        print(
            name,
            len(a),
            len(b),
            len(a & b),
            len(a - b),
            len(b - a),
            round(len(a & b) / len(a | b), 6),
        )


if __name__ == "__main__":
    compare()
