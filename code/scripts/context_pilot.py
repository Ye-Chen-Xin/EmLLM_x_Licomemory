"""Make three c0 controls from the no-role message baseline. Never copy KV."""

from pathlib import Path
import shutil
import yaml
from lico_events.common import load

ROOT = Path("artifacts/context_pilot")
BASE = Path("artifacts/v3.4.2/message_C")
ARMS = ("local", "recall", "full")


def setup(cid):
    source = BASE / cid / "source"
    load(source, "source")
    for name in ARMS:
        folder = ROOT / name
        cfg = yaml.safe_load((BASE / "server.yaml").read_text())
        cfg["output"] = str(folder)
        cfg["segment"].update(
            modes=["SM"],
            context_scope="full_conversation" if name == "full" else "conversation",
            allow_rope_extrapolation=True,
            event_kv={"enabled": name == "recall", "n_mem": 4096},
        )
        folder.mkdir(exist_ok=True, parents=True)
        shutil.copytree(source, folder / cid / "source")
        (folder / "server.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    setup("c0")
