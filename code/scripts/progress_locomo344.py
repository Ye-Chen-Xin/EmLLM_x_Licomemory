"""Read-only progress by test arm, including independently verified results."""

import json

from scripts.locomo344 import ARMS, MODES, ROOT, UNITS


def main():
    jobs = json.loads((ROOT / "jobs.json").read_text())
    total = [0] * 4
    print("unit    arm          SM  results  verified   running")
    for unit in UNITS:
        for arm in ARMS:
            sm = done = checked = active = 0
            for job in jobs:
                if job[:2] != [unit, arm]:
                    continue
                key = "_".join(job)
                claim = ROOT / "claims" / key
                n = len(MODES) if job[-1] == "all" else 1
                if claim.with_suffix(".done").exists():
                    done += n
                    sm += job[-1] in ("SM", "all")
                elif claim.exists():
                    active += 1
                if (ROOT / "checks" / (key + ".json")).exists():
                    checked += n
            print(f"{unit:7} {arm:11} {sm:2}  {done:3}/50    {checked:3}       {active:2}")
            total = [a + b for a, b in zip(total, [sm, done, checked, active])]
    size = len(UNITS) * len(ARMS) * 10 * len(MODES)
    print(f"total              {total[0]:3}  {total[1]:3}/{size}   {total[2]:3}       {total[3]:2}")
    for status in ROOT.glob("worker_*.status"):
        if status.read_text().strip() != "0":
            print("Check", status.with_suffix(".log"))
    if (ROOT / "exit_status").exists():
        print("Runner exit", (ROOT / "exit_status").read_text().strip())


if __name__ == "__main__":
    main()
