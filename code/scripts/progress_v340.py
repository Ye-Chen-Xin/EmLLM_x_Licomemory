from scripts.progress_v337 import progress
from scripts.sweep_v340 import ROOT

if __name__ == "__main__":
    progress(ROOT)
    checks = ROOT / "verification.csv"
    if checks.exists():
        print("verified", len(checks.read_text().splitlines()) - 1, "/ 50")
