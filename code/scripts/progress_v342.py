from unittest.mock import patch
from scripts import progress_v337
from scripts.sweep_v342 import GROUPS, paths

if __name__ == "__main__":
    with patch.object(progress_v337, "GROUPS", GROUPS):
        for v in ("2", "3"):
            root, _ = paths(v)
            progress_v337.progress(root)
            checks = root / "verification.csv"
            if checks.exists():
                print("verified", len(checks.read_text().splitlines()) - 1, "/ 20")
