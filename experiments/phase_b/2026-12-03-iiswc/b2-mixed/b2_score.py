"""Score B2 (STATUS 2026-12-04, pre-registered). Share of the FP4 accuracy gap (fp16_best - fp4_implicit) recovered by
each single FP16 group. P1 SECOND conv_input+conv1 recovers >= 80%; P2 the first-layer group recovers the largest
share on >= 3 of 4 configs; P3 every single-group mix is faster than fp16_best (frame, same session); P4 int8_best is at
least as accurate as and faster than every FP4 variant (mixes and fp4_implicit) on >= 3 of 4. Writes b2_results.json
with the latency-accuracy points. CPU.  python experiments/phase_b/2026-12-03-iiswc/b2-mixed/b2_score.py"""
import json
from pathlib import Path

HERE = Path(__file__).parent
PB = HERE.parent.parent
IMPL, BEST = PB / "2026-11-22-implicit-conv", PB / "2026-11-25-best-baselines"
GROUPS = {"pointpillars_kitti": ["backbone_2d.blocks.0", "backbone_2d.blocks.1", "backbone_2d.blocks.2", "backbone_2d.deblocks"],
          "second_kitti": ["backbone_3d.conv_input+backbone_3d.conv1", "backbone_2d.blocks.0", "backbone_2d.blocks.1", "backbone_2d.deblocks"],
          "pointpillars_nuscenes": ["backbone_2d.blocks.0", "backbone_2d.blocks.1", "backbone_2d.blocks.2", "backbone_2d.deblocks"],
          "dsvt_kitti": ["backbone_3d", "backbone_2d.blocks.0", "backbone_2d.blocks.1", "backbone_2d.deblocks"]}


def acc(path):
    r = json.loads(Path(path).read_text())
    return r["map"] if "map" in r else r["car_moderate_ap_r11"]


out, p2n, p3, p4n = {"configs": {}}, 0, True, 0
for c, groups in GROUPS.items():
    nus = c == "pointpillars_nuscenes"
    fp4 = acc((IMPL / "accuracy-qat" if nus else HERE.parent / "accuracy-qat-full-seed7331") / c / "accuracy.json")
    fp16 = acc(BEST / "accuracy-fp16_best" / c / "accuracy.json")
    int8 = acc((BEST / "accuracy-int8_best" if nus else HERE.parent / "accuracy-int8-full") / c / "accuracy.json")
    lat = json.loads((HERE / f"lat-{c}" / "summary.json").read_text())[c]["frame_ms"]
    gap = fp16 - fp4
    # DSVT backbone_3d has no latency: the FP16 transformer inside the FP4 harness fails the equivalence gate (STATUS)
    rows = {g: {"accuracy": acc(HERE / "acc" / c / g / "accuracy.json"), "frame_ms": lat.get(f"fp4_mixed:{g}")} for g in groups}
    for g, r in rows.items():
        r["gap_recovered"] = (r["accuracy"] - fp4) / gap if gap > 0 else None
    shares = {g: r["gap_recovered"] for g, r in rows.items() if r["gap_recovered"] is not None}
    first_best = bool(shares) and max(shares, key=shares.get) == groups[0]
    p2n += first_best
    p3 &= all(r["frame_ms"] < lat["fp16_best"] for r in rows.values() if r["frame_ms"] is not None)
    fp4_points = [(acc_, ms) for acc_, ms in [(fp4, lat["fp4_implicit"])] + [(r["accuracy"], r["frame_ms"]) for r in rows.values() if r["frame_ms"] is not None]]
    dominates = all(int8 >= a and lat["int8_best"] < ms for a, ms in fp4_points)
    p4n += dominates
    out["configs"][c] = {"fp4_implicit": {"accuracy": fp4, "frame_ms": lat["fp4_implicit"]},
                         "fp16_best": {"accuracy": fp16, "frame_ms": lat["fp16_best"]},
                         "int8_best": {"accuracy": int8, "frame_ms": lat["int8_best"]}, "gap": gap, "groups": rows,
                         "first_group_best": first_best, "int8_dominates_fp4": dominates}
sec = out["configs"]["second_kitti"]["groups"]["backbone_3d.conv_input+backbone_3d.conv1"]["gap_recovered"]
out.update(P1_holds=sec is not None and sec >= 0.8, P2_holds=p2n >= 3, P3_holds=p3, P4_holds=p4n >= 3)
(HERE / "b2_results.json").write_text(json.dumps(out, indent=1) + "\n")
for c, v in out["configs"].items():
    print(c, "gap", round(v["gap"], 2), {g: (round(r["accuracy"], 2), None if r["gap_recovered"] is None else round(r["gap_recovered"], 2),
                                             r["frame_ms"] and round(r["frame_ms"], 3)) for g, r in v["groups"].items()})
print({k: out[k] for k in ("P1_holds", "P2_holds", "P3_holds", "P4_holds")})
