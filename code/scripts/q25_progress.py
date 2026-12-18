from pathlib import Path
from datetime import datetime

import sys

base = Path(__file__).resolve().parents[1] / (
    sys.argv[1] if len(sys.argv) > 1 else "artifacts/v1.0.0"
)
logs = base / "q25_logs"
print(datetime.now().astimezone().isoformat(timespec="seconds"))
for profile, label, first in [
    ("q25_7b_inst", "7B", 0),
    ("q25_15b_inst", "1.5B", 4),
    ("q25_05b_inst", "0.5B", 0),
]:
    roots = [base / f"c{i}" / "segment" / profile for i in range(10)]
    done = sum(len(list((p / "sessions").glob("*/row.json"))) for p in roots)
    complete = sum(all((p / m / "_SUCCESS").exists() for m in ("S", "SM", "SC")) for p in roots)
    print(f"{label:5}  Sessions {done:3}/272 ({done / 272:6.1%})   Conversations {complete}/10")
    for gpu in range(first, first + 4):
        stem = logs / f"{profile}-gpu{gpu}"
        status = stem.with_suffix(".status")
        if not status.exists():
            continue
        lines = stem.with_suffix(".log").read_text(errors="replace").splitlines()
        cid = next((s.split()[-1] for s in reversed(lines) if f" GPU{gpu} c" in s), None)
        rows = (
            list((base / cid / "segment" / profile / "sessions").glob("*/row.json")) if cid else []
        )
        print(
            f"  GPU{gpu}  {status.read_text().strip():10} {cid or 'loading'}   {len(rows)} sessions"
        )
        if status.read_text().startswith("exit=") and not status.read_text().startswith("exit=0 "):
            print("   ", lines[-1])
if (logs / "queue.log").exists():
    print((logs / "queue.log").read_text().splitlines()[-1])
