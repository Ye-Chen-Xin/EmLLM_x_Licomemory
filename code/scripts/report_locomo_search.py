"""Select candidates on c1,c3,c9 only and report held-out estimates with raw diagnostics."""

import csv
import sys
from collections import Counter, defaultdict
from itertools import product

from lico_events import common as io
from scripts.locomo_search import (
    ARMS,
    DEV,
    GAMMAS,
    MODES,
    OUT,
    TEST,
    UNITS,
    get_cfg,
    read,
    screen_jobs,
    space,
    task_name,
)
from scripts.segment_quality import metrics

# Ranking is a heuristic. Fix it before inspecting the remaining seven conversations.
WEIGHTS = {"topic": 45, "intact": 25, "middle": 20, "aligned": 10}
BASE = ("message", "recall", "SM", 3.0)
KEYS = ("unit", "arm", "mode", "gamma")


def key(r):
    return tuple(r[k] for k in KEYS)


def gather(jobs, strict=True):
    rows = defaultdict(dict)
    missing = []
    sizes = {}
    for job in jobs:
        path = OUT / "jobs" / (task_name(job) + ".json")
        if not path.exists():
            missing.append(path.stem)
            continue
        obj = read(path)
        io.require(obj["job"] == list(job), "job mismatch")
        for r in obj["rows"]:
            i = r["cid"]
            c = r["counts"]
            shape = tuple(c[k] for k in ("sessions", "messages", "tokens", "gaps", "valid"))
            io.require(shape == sizes.setdefault(i, shape), "coverage differs")
            io.require(
                c["valid"] == c["tokens"] - c["sessions"]
                and c["events"] == c["cuts"] + c["sessions"],
                "count mismatch",
            )
            io.require(i == job[0] and i not in rows[key(r)], "duplicate")
            rows[key(r)][i] = c
    if strict:
        io.require(not missing, f"{len(missing)} unfinished jobs, first {missing[:2]}")
    return rows


def pooled(rows, ids):
    c = Counter()
    for i in ids:
        c.update(rows[i])
    return metrics(c)


def table(groups, ids):
    records = []
    for config, rows in sorted(groups.items()):
        m = pooled(rows, ids)
        stable = bool(m["topic"] is not None and m["late_ppl"] < 5 * m["early_ppl"])
        records.append({**dict(zip(KEYS, config)), "stable": stable, **m, "score": None})
    stable = [r for r in records if r["stable"]]
    for r in stable:
        # Percentile rank per objective, midranks for ties.
        score = 0
        for field, w in WEIGHTS.items():
            rank = sum((s[field] < r[field]) + 0.5 * (s[field] == r[field]) for s in stable) - 0.5
            score += w * rank / max(1, len(stable) - 1)
        r["score"] = score
    return sorted(records, key=lambda r: r["score"] if r["stable"] else -1, reverse=True)


def save(name, records):
    space()
    p = OUT / name
    with p.with_suffix(".tmp").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        for r in records:
            writer.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in r.items()})
    p.with_suffix(".tmp").replace(p)


def shortlist(table):
    # Cover the strongest alternatives in each stable arm and each boundary method.
    stable = [r for r in table if r["stable"]]
    chosen = {BASE}
    # Matched controls to distinguish the effect of growth from the threshold.
    for r in stable:
        if (
            r["arm"] == "recall"
            and r["mode"] == "SM"
            and (r["gamma"] in (3.0, 3.5) or r["unit"] == "fixed")
        ):
            chosen.add(key(r))
    for fields in (("unit", "arm"), ("mode",)):
        seen = set()
        for r in stable:
            pair = tuple(r[f] for f in fields)
            if pair not in seen:
                seen.add(pair)
                chosen.add(key(r))
    return sorted(chosen)


def plan():
    groups = gather(screen_jobs())
    io.require(set(groups) == set(product(UNITS, ARMS, MODES, GAMMAS)), "incomplete grid")
    rows = table(groups, DEV)
    chosen = shortlist(rows)
    jobs = [(i, *k) for i in TEST for k in chosen]
    save("screen.csv", rows)
    io.write(OUT / "validation.json", jobs)
    print("validation", len(jobs), "jobs", chosen)


def report():
    validation = read(OUT / "validation.json")
    training = gather(screen_jobs())
    heldout = gather(validation)
    io.require(sorted(heldout) == shortlist(table(training, DEV)), "shortlist mismatch")
    groups = {k: {**training[k], **heldout[k]} for k in heldout}
    for name, data, ids in (("heldout", heldout, TEST), ("all", groups, range(10))):
        rows = table(data, ids)
        save(name + ".csv", rows)
        print(name, len(rows), "configurations")
        for r in rows:
            print(*key(r), *[round(r[f], 4) for f in WEIGHTS], r["events"])
    save(
        "conversations.csv",
        [
            {"cid": i, **dict(zip(KEYS, k)), **metrics(group[i])}
            for k, group in sorted(groups.items())
            for i in range(10)
        ],
    )
    winner = table(heldout, TEST)[0]
    io.require(winner["stable"], "no stable finalists")
    unit, arm, mode, gamma = key(winner)
    cfg = get_cfg(unit, arm, gamma)
    cfg["segment"]["modes"] = [mode]
    cfg["output"] = "./artifacts/locomo-native-candidate"
    import yaml

    (OUT / "candidate.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    io.write(
        OUT / "complete.json", {"finished": io.now(), "weights": WEIGHTS, "candidate": key(winner)}
    )


def progress():
    for tag, jobs in [
        ("screen", screen_jobs()),
        ("validation", read(OUT / "validation.json") if (OUT / "validation.json").exists() else []),
    ]:
        if not jobs:
            continue
        groups = gather(jobs, strict=False)
        n = sum((OUT / "jobs" / (task_name(j) + ".json")).exists() for j in jobs)
        print(tag, n, "/", len(jobs), "jobs", sum(map(len, groups.values())), "evaluations")
    print("disk", sum(p.stat().st_blocks * 512 for p in OUT.rglob("*")) // 1024, "KiB")


if __name__ == "__main__":
    {"plan": plan, "report": report, "progress": progress}[sys.argv[1]]()
