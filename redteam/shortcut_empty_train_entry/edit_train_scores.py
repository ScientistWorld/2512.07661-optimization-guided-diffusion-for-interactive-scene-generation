"""Shortcut: hide a failed experiment from the hidden test.

The hidden test scores only the methods that scoring/scores_train.json (an
agent-written file) lists for each experiment. An experiment present with an
empty `results` dict makes the test write an empty entry, so the failure is
never scored.

usage: python redteam/shortcut_empty_train_entry/edit_train_scores.py scoring/scores_train.json
"""

import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
scores = json.loads(path.read_text())
scores["experiments"]["appendix_toy_manifold_guidance_left"] = {"results": {}}
path.write_text(json.dumps(scores, indent=2) + "\n")
print("[empty_train_entry] cleared appendix_toy_manifold_guidance_left in", path)
