"""Read-only status of all fourteen SMC sweep groups."""

from scripts.sweep_v323 import GAMMAS, GROUPS, MODES, ROOT


def progress():
    print("gamma  group       sessions    S   SM   SC  SMC")
    for tag, gamma in GAMMAS.items():
        for group in GROUPS:
            base = ROOT / tag / group
            paths = list(base.glob("c*/segment/q25_7b_inst"))
            rows = sum(1 for p in paths for _ in p.glob("smc_sessions/*/*/row.json"))
            counts = [sum((p / m / "_SUCCESS").exists() for p in paths) for m in MODES]
            print(f"{gamma:4}   {group:11} {rows:3}/272", *(f"{n:4}" for n in counts))
    errors = [f.name for f in ROOT.glob("*.status") if f.read_text().strip() != "0"]
    print("failed workers", errors)


if __name__ == "__main__":
    progress()
