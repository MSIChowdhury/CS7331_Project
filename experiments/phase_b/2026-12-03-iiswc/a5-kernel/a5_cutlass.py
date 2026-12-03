"""A5 (STATUS 2026-12-03): the A2 CUTLASS conv of every unique chain layer at its chosen tile, under Nsight Compute
(--profile-from-start off; the profiled region is the upstream run with one timed iteration, no reference check).
Rows come out in a2-cutlass/cutlass.json order of unique layers. bmq:cutlass49 with the CuTeDSL dirs on PYTHONPATH."""
import json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent.parent / "a2-cutlass"))
import a2_cutlass as a2

rows = json.loads((Path(__file__).parent.parent / "a2-cutlass/cutlass.json").read_text())["configs"]
seen = []
for config, layers in rows.items():
    for r in layers:
        l = {k: r[k] for k in ("c", "k", "h", "w", "stride", "pad")}
        if l in seen:
            continue
        seen.append(l)
        torch.cuda.synchronize(); torch.cuda.profiler.start()
        torch.cuda._sleep(1000)  # marker
        a2.up.run((1, l["c"], 1, l["h"], l["w"]), (l["k"], 1, 3, 3), (1, l["stride"], l["stride"]), (0, l["pad"], l["pad"]),
                  (0, l["pad"], l["pad"]), (1, 1, 1), tile_shape_mnk=eval(r["tile"]), warmup_iterations=0, iterations=1,
                  skip_ref_check=True, activation="relu", use_bias=True, bias_dtype=a2.cutlass.Float32)
        torch.cuda.synchronize(); torch.cuda.profiler.stop()
Path(sys.argv[1]).write_text(json.dumps(seen, indent=1) + "\n")
print("done", len(seen))
