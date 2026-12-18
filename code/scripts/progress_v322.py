"""Read-only progress from committed session rows and manifests."""

from pathlib import Path

ROOT = Path("artifacts/v3.2.2")
GROUPS = ("b128_C", "b256_C", "b512_C", "b1024_C", "b2048_C", "round_C", "message_C")
MODES = ("S", "SM", "SC", "SMC")


def progress():
    print("group       sessions       S    SM    SC   SMC    status")
    for group in GROUPS:
        root = ROOT / group
        base = "c*/segment/q25_7b_inst/"
        rows = sum(1 for _ in root.glob(base + "smc_sessions/*/*/row.json*"))
        counts = [sum(1 for _ in root.glob(base + mode + "/_SUCCESS")) for mode in MODES]
        status = ROOT / (group + ".status")
        state = (
            ("done" if status.read_text().strip() == "0" else "failed")
            if status.exists()
            else "running"
        )
        print(f"{group:<12}{rows:3}/272  ", *(f"{n:5}" for n in counts), f"   {state}")


if __name__ == "__main__":
    progress()
