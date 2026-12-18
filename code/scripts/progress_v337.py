"""Read-only progress for the local Llama 3 experiment."""

from pathlib import Path
from scripts.sweep_v337 import GROUPS, MODES, PROFILE


def progress(ROOT):
    print(ROOT)
    print("group        sessions  ", *MODES)
    for group in GROUPS:
        paths = list((ROOT / group).glob("c*/segment/" + PROFILE))
        rows = sum(1 for p in paths for _ in p.glob("smc_ratio_sessions/*/*/row.json"))
        counts = [sum((p / m / "_SUCCESS").exists() for p in paths) for m in MODES]
        print(f"{group:11} {rows:3}/272", *(f"{n:4}" for n in counts))
    errors = [f.name for f in ROOT.glob("*.status") if f.read_text().strip() != "0"]
    print("failed workers", errors)
    if (ROOT / "exit_status").exists():
        print("exit", (ROOT / "exit_status").read_text().strip())


if __name__ == "__main__":
    for version in ("7", "8", "9"):
        progress(Path("artifacts/v3.3." + version))
