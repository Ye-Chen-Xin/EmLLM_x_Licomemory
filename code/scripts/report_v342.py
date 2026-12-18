"""Validate the matching role/no-role controls with the native 340 checks."""

import sys
from unittest.mock import patch
from scripts import report_v340
from scripts.sweep_v342 import GROUPS, paths

if __name__ == "__main__":
    root, _ = paths(sys.argv[1])
    role = root.name == "v3.4.3"
    with patch.multiple(
        report_v340,
        ROOT=root,
        GROUPS=GROUPS,
        INCLUDE_ROLE=role,
        TOTAL_TOKENS=201335 if role else 186745,
    ):
        report_v340.main("--wait" in sys.argv)
