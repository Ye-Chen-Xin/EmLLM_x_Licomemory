"""Compare Qwen2.5-7B segmentation on a single conversation, without loading weights."""

import re
import sys
from pathlib import Path
from lico_events.common import load
from lico_events.source import replay

cid = sys.argv[1] if len(sys.argv) > 1 else "c0"
source = load(Path("artifacts/v1.0.0") / cid / "source", "source")
print("run mode events short_first_lt16 colon_before apostrophe_before min_first_tokens")
for base in ("artifacts/v1.0.0", "artifacts/v2.0.0"):
    for mode in ("S", "SM", "SC"):
        package = load(Path(base) / cid / "segment/q25_7b_inst" / mode, "segments")
        events = replay(source, package)["events"]
        first = []
        colon = apostrophe = 0
        for s, r in zip(source["data"]["sessions"], package["data"]):
            cuts = set(r["bounds"][1:-1])
            colon += sum(t["speaker_span"][1] in cuts for t in s["turns"])
            apostrophe += sum(
                m.start() in cuts for m in re.finditer(r"(?<=[A-Za-z])['’](?=[A-Za-z])", s["text"])
            )
            if r["token_count"] >= 16:
                first.append(min(r["refined"] + [r["token_count"], 128]))
        print(
            base,
            mode,
            len(events),
            sum(i < 16 for i in first),
            colon,
            apostrophe,
            min(first, default=None),
        )
