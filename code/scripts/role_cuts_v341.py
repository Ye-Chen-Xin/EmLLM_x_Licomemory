"""Locate speaker-prefix cuts in 341, including how each cut was produced."""

import csv
from scripts.compare_v341 import KINDS, ROOT, PROFILE, GROUPS, read, require, metrics


def rows(group, mode):
    for i in range(10):
        cid = f"c{i}"
        path = ROOT / group / cid
        sessions = read(path / "source/manifest.json")["data"]["sessions"]
        results = read(path / "segment" / PROFILE / mode / "manifest.json")["data"]
        for s, r in zip(sessions, results, strict=True):
            search = {
                b["start"] + item["selected"]: item for b in r["debug"] for item in b["search"]
            }
            tokens = r["tokens"]
            cuts = {
                max(tokens[t]["offset"][0], tokens[t - 1]["offset"][1]): t for t in r["final_cuts"]
            }
            for turn in s["turns"]:
                start, colon = turn["speaker_span"]
                for p in range(start + 1, colon + 3):
                    if p not in cuts:
                        continue
                    t = cuts[p]
                    kind = KINDS[max(0, 1 + p - colon)]
                    reason = (
                        "forced"
                        if t in r["forced_cuts"]
                        else "searched"
                        if t in search
                        else "direct"
                    )
                    if reason == "direct":
                        require(t in r["initial"], "unknown cut")
                    yield dict(
                        group=group,
                        mode=mode,
                        cid=cid,
                        session=s["sid"],
                        message=turn["dia_id"],
                        char=p,
                        token=t,
                        kind=kind,
                        reason=reason,
                        preview=s["text"][start:p]
                        + "│"
                        + s["text"][p : min(turn["span"][1], p + 40)],
                    )


if __name__ == "__main__":
    records = []
    report = metrics(ROOT)
    for g in GROUPS:
        items = list(rows(g, "SM"))
        require(len(items) == int(report[g, "SM"]["role_splits"]), "missing SM prefix cuts")
        records.extend(items)
    with (ROOT / "sm_role_cuts.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
