"""Print visible source, destination, peer capability and number of incorrect integers."""

import torch
import itertools
from lico_events.devices import mismatches

for i, j in itertools.permutations(range(torch.cuda.device_count()), 2):
    print(i, j, torch.cuda.can_device_access_peer(i, j), mismatches(i, j), sep="\t", flush=True)
