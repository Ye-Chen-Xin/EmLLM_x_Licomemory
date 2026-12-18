"""Run the 340 validator against the full speaker-prefixed inputs."""
import sys
from unittest.mock import patch
from scripts import report_v340
from scripts.sweep_v341 import ROOT

if __name__ == "__main__":
    with patch.multiple(report_v340, ROOT=ROOT, INCLUDE_ROLE=True, TOTAL_TOKENS=201335):
        report_v340.main("--wait" in sys.argv)
