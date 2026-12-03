"""Rule-based first screen (logged deviation, see PROTOCOL.md): X1 if no perception term; E1-fail if no run-time
adaptation term. Writes screen1.json with a code per record."""
import json, re
from pathlib import Path
HERE = Path(__file__).parent
PERC = r"detect|perception|video|lidar|point cloud|point-cloud|vision|image|camera|3d object|segmentation|tracking"
ADAPT = r"adaptiv|anytime|dynamic|run-?time|configur|deadline|approximat|early.exit|skip|budget|reinforcement|bandit|knob|latency.accuracy|accuracy.latency|scheduling|real-time"
recs = json.loads((HERE / "records.json").read_text())
for r in recs:
    t = (r["title"] + " " + r["abstract"]).lower()
    r["screen1"] = "X1" if not re.search(PERC, t) else ("E1" if not re.search(ADAPT, t) else "pass")
(HERE / "screen1.json").write_text(json.dumps(recs, indent=1) + "\n")
from collections import Counter; print(Counter(r["screen1"] for r in recs))
for i, r in enumerate(recs):
    if r["screen1"] == "pass":
        print(i, r["year"], "|", r["title"][:150])
