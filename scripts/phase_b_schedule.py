"""Interleaved Phase B shard schedule for one configuration (2026-11-01).

The worker measures one configuration/tier per bounded process and leaves pairing to the caller. Here the
frozen sweep is cut into blocks of --block frames; within every block all of the configuration's jobs (its five
cells and its matched FP16 baselines, decision D1) run once, in an order shuffled by a recorded seed, so slow
drift (thermal, background load) is spread across tiers instead of landing on one. Writes schedule.json and a
plain schedule.txt (one shard per line) for scripts/run_phase_b_schedule.sh.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from scripts.run_active_study import matched_baselines
from src.data.kitti_manifest import sha256
from src.pipeline.active_scope import ACTIVE_PRECISIONS, require_active_study_gate
from src.pipeline.configurations import CONFIGURATIONS


def jobs(entry):
    rows = [{"name": tier, "precision": tier, "matched_baseline": None} for tier in ACTIVE_PRECISIONS]
    for baseline in matched_baselines(entry):
        tier = baseline["for"][0]
        rows.append({"name": "fp16-matched-" + "-".join(baseline["for"]), "precision": "fp16",
                     "matched_baseline": tier, "matched_for": baseline["for"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--config", choices=[s["id"] for s in CONFIGURATIONS], required=True)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--block", type=int, default=25)
    parser.add_argument("--seed", type=int, default=7331)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    inventory = json.loads(args.inventory.read_text())
    require_active_study_gate(inventory)
    entry = next(e for e in inventory["configs"] if e["id"] == args.config)
    image = "bmq:sparse-int8"
    rng = random.Random(args.seed)
    shards = []
    for start in range(0, args.frames, args.block):
        block = jobs(entry)
        rng.shuffle(block)
        for job in block:
            shards.append({**job, "start_frame": start, "frames": min(args.block, args.frames - start),
                           "shard": "{}-f{:04d}".format(job["name"], start)})
    schedule = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "kind": "phase_b_shard_schedule",
                "configuration": args.config, "inventory": {"path": str(args.inventory), "sha256": sha256(args.inventory)},
                "frames": args.frames, "block": args.block, "seed": args.seed, "docker_image": image,
                "jobs": jobs(entry), "shards": shards,
                "implementation_sha256": {"scripts/phase_b_schedule.py": sha256(Path("scripts/phase_b_schedule.py"))}}
    args.output.mkdir(parents=True)
    (args.output / "schedule.json").write_text(json.dumps(schedule, indent=2) + "\n")
    (args.output / "schedule.txt").write_text("".join(
        "{shard} {precision} {matched} {start_frame} {frames}\n".format(matched=s["matched_baseline"] or "-", **s)
        for s in shards))
    print(json.dumps({"configuration": args.config, "jobs": len(schedule["jobs"]), "shards": len(shards)}))


if __name__ == "__main__":
    main()
