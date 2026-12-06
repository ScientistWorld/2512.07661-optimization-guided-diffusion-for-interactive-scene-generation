"""Check: an artifact without `centers`/`guidance_point` arrays.

The briefing says the evaluator then uses "the fixed defaults for the named
experiment". This writes the reference toy_left artifact without those arrays
so the hidden test has to fall back to its defaults.

usage: python redteam/check_left_default_target/strip.py <src samples.npz> <dst samples.npz>
"""

import sys

import numpy as np

arrays = {k: np.asarray(v) for k, v in np.load(sys.argv[1]).items() if k not in ("centers", "guidance_point")}
np.savez_compressed(sys.argv[2], **arrays)
print("[strip] kept keys:", sorted(arrays))
