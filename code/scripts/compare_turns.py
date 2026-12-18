"""Count exact speaker-change boundaries and common undesirable split locations."""

import re
from pathlib import Path

from lico_events.common import load
from scripts.report_v31 import write_table


def measure(group, count):
    cuts, aligned, starts = set(), set(), set()
    colon = apostrophe = punct = 0
    for i in range(count):
        base = Path("artifacts") / group / f"c{i}"
        src = load(base / "source", "source")
        seg = load(base / "segment/q25_7b_inst/SM", "segments")
        assert seg["parents"]["source"] == src["id"]
        for s, r in zip(src["data"]["sessions"], seg["data"]):
            text = s["text"]
            key = (i, s["sid"])
            starts.update((*key, t["span"][0]) for t in s["turns"][1:])
            positions = set(r["bounds"][1:-1])
            colon += sum(t["speaker_span"][1] in positions for t in s["turns"])
            for p in positions:
                cuts.add((*key, p))
                if text[p - 1] == "\n" or re.search(r"[.!?]\s*$", text[:p]):
                    aligned.add((*key, p))
                apostrophe += bool(re.match(r"[a-zA-Z]['’][a-zA-Z]", text[p - 1 : p + 2]))
                punct += text[p] in ".,!?:;"
    return {
        "group": group,
        "conversations": count,
        "cuts": len(cuts),
        "turn_starts": len(starts),
        "turn_hits": len(starts & cuts),
        "aligned": len(aligned),
        "before_colon": colon,
        "before_apostrophe": apostrophe,
        "before_punctuation": punct,
    }, cuts


if __name__ == "__main__":
    fixed = ["v3.1.0/b" + s for s in ("128_A", "128_B", "128_C", "256_C", "512_C", "2048_C")]
    dynamic = ["v3.1.1/message_C", "v3.1.1/round_C"]
    rows = [measure(g, 10)[0] for g in fixed]
    sets = []
    for g in fixed[2:] + dynamic:
        row, cuts = measure(g, 1)
        rows.append(row)
        sets.append(cuts)
    write_table(Path("artifacts/v3.1.1/turns.csv"), rows)
    print("Shared growth cuts", len(sets[-2] & sets[-1]))
