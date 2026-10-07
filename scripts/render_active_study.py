"""Render only committed F1/F2/T2 from four complete measured config summaries."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.active_scope import ACTIVE_PRECISIONS as PRECISIONS, approved_scope, require_scope_identity
from src.pipeline.stage_harness import STAGES

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries",type=Path,nargs=4,required=True)
    args=parser.parse_args()
    _,scope=approved_scope()
    records={}
    for path in args.summaries:
        record=json.loads(path.read_text())
        require_scope_identity(record)
        if record.get("kind")!="phase_b_characterization_summary" or record.get("frames",0)<200:
            raise ValueError("Full measured configuration summary required")
        key=(record["pipeline"],record["dataset"])
        if key in records:raise ValueError("Duplicate configuration summary")
        if set(record["tiers"])!=set(PRECISIONS):raise ValueError("Missing measured precision tier")
        for source in record["sources"]:
            root=Path(source["run"])
            if sha256(root/"run.json")!=source["run_sha256"]:
                raise ValueError("Measured source changed since synthesis")
            run=json.loads((root/"run.json").read_text())
            require_scope_identity(run)
            if (run.get("status")!="passed" or not run.get("study_results")
                    or sha256(root/"results.csv")!=run["result_sha256"]
                    or sha256(root/"samples.csv")!=run["sample_sha256"]):
                raise ValueError("Unverified measured source")
        records[key]=record
    specs=list(CONFIGURATIONS)
    if set(records)!={(s["pipeline"],s["dataset"]) for s in specs}:
        raise ValueError("Committed four-config coverage is required")
    figure_root=Path("results/figures");table_root=Path("results/tables")
    figure_root.mkdir(parents=True,exist_ok=True);table_root.mkdir(parents=True,exist_ok=True)
    colors=("#64748b","#38bdf8","#f59e0b","#a78bfa","#cbd5e1")
    labels=("Preprocess + transfer","Encoder","Adjustable backbone","Head + NMS","Signed residual")
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for ax,spec in zip(axes.flat,specs):
        record=records[(spec["pipeline"],spec["dataset"])]
        positive=np.zeros(len(PRECISIONS));negative=np.zeros(len(PRECISIONS))
        for stage,label,color in zip((*STAGES,"residual"),labels,colors):
            values=np.array([record["tiers"][tier]["marginal_share_pct"][stage] if stage!="residual"
                else 100*record["tiers"][tier]["nonadditivity_residual_ms"]/record["tiers"][tier]["full_mean_frame_median_ms"]
                for tier in PRECISIONS])
            bottom=np.where(values>=0,positive,negative)
            ax.bar(range(len(PRECISIONS)),values,bottom=bottom,color=color,label=label)
            positive+=np.maximum(values,0);negative+=np.minimum(values,0)
        ax.axhline(100,color="#475569",ls=":",lw=1)
        ax.axhline(0,color="#475569",lw=.7)
        ax.set_title(spec["pipeline"].upper()+" / "+spec["dataset"].upper())
        ax.set_xticks(range(len(PRECISIONS)),[t.upper() for t in PRECISIONS])
        ax.set_ylabel("Signed marginal share of full latency (%)")
    axes[0,0].legend(fontsize=8)
    fig.tight_layout()
    for ext in ("pdf","png"):fig.savefig(figure_root/("stage_share_by_precision."+ext),dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for spec,color in zip(specs,colors):
        record=records[(spec["pipeline"],spec["dataset"])]
        ax.plot(range(len(PRECISIONS)),[record["tiers"][t]["measured_speedup"] for t in PRECISIONS],
                color=color,marker="o",label=spec["pipeline"]+"/"+spec["dataset"]+" measured")
        ax.plot(range(len(PRECISIONS)),[record["tiers"][t]["amdahl_predicted_speedup"] for t in PRECISIONS],
                color=color,ls="--",label=spec["pipeline"]+"/"+spec["dataset"]+" Amdahl")
    ax.set_xticks(range(len(PRECISIONS)),[t.upper() for t in PRECISIONS])
    ax.set_ylabel("Speedup relative to each configuration's FP16 baseline")
    ax.set_xlabel("Exogenous backbone precision tier")
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout()
    for ext in ("pdf","png"):fig.savefig(figure_root/("amdahl_predicted_vs_measured."+ext),dpi=180)
    plt.close(fig)
    rows=[]
    for spec in specs:
        r=records[(spec["pipeline"],spec["dataset"])]["observations"]
        outcome=lambda v:"Undetermined" if v is None else "Yes" if v else "No"
        rows.extend([
            [spec["pipeline"]+"/"+spec["dataset"],"E1",str(r["E1"]["gap_at_fp4_pct"]),"gap >15%",outcome(r["E1"]["confirmed"])],
            [spec["pipeline"]+"/"+spec["dataset"],"E2",r["E2"]["fp16"]+" -> "+r["E2"]["fp4"],"identity changes",outcome(r["E2"]["confirmed"])],
            [spec["pipeline"]+"/"+spec["dataset"],"E3",f"range/mean={r['E3']['nms_range_over_mean']:.3f}; share={r['E3']['fp4_minus_fp16_share_pp']:+.2f} pp",
             "range <10%; material share rise","Undetermined"]])
    rows.append(["All four configs","E4","See per-config E1-E3 results","report consistency","Per config"])
    headers=["Configuration","Observation","Measured","Threshold","Confirmed?"]
    esc=lambda value:str(value).replace("_",r"\_").replace("%",r"\%").replace("->",r"$\to$")
    tex=[r"\begin{tabular}{lllll}",r"\toprule"," & ".join(headers)+r" \\",r"\midrule"]
    tex+=[" & ".join(esc(x) for x in row)+r" \\" for row in rows]
    tex+=[r"\bottomrule",r"\end{tabular}"]
    (table_root/"master_observations_table.tex").write_text("\n".join(tex)+"\n")
    fig,ax=plt.subplots(figsize=(16,6));ax.axis("off")
    table=ax.table(cellText=rows,colLabels=headers,cellLoc="left",loc="center")
    table.auto_set_font_size(False);table.set_fontsize(8);table.scale(1,1.8);fig.tight_layout()
    for ext in ("pdf","png"):fig.savefig(figure_root/("master_observations_table."+ext),dpi=180)
    plt.close(fig)
    caption_path=figure_root/"captions.yaml"
    captions=yaml.safe_load(caption_path.read_text()) or {}
    captions["stage_share_by_precision"]=(
        "F1: five native tiers (FP16, BF16, FP8, INT8, FP4); signed mean per-frame full-minus-ablated median wall latency, divided by mean full latency; "
        "10 warmups/100 repeats on each frozen 200–500-frame sweep. Residuals are shown without normalization. "
        "For PointPillars, encoder includes BEV scatter; SECOND/DSVT BEV mapping is inside the adjustable-backbone stage. "
        "All kernels use the recorded precision coverage and fallbacks. Disk reads are excluded.")
    captions["amdahl_predicted_vs_measured"]=(
        "F2: five native tiers (FP16, BF16, FP8, INT8, FP4); Amdahl prediction using the FP16 marginal backbone fraction and each tier's measured marginal backbone speedup, "
        "versus measured full-pipeline speedup. Each configuration is normalized to its own FP16 baseline. "
        "Invalid marginal fractions are missing predictions. These are batch-mode measurements, not replay results.")
    captions["master_observations_table"]=(
        "T2: per-config E1-E3 and cross-config E4 synthesis. E1's FP4 cutoff remains >15%; E2 compares bottleneck identities. "
        "E3 reports NMS max-minus-min divided by mean latency and the FP4-minus-FP16 share change separately. "
        "The existing 'material share rise' criterion has no numeric cutoff, so an overall E3 confirmation is not invented. "
        "All measured Observation results require review before continuing experiments.")
    caption_path.write_text(yaml.safe_dump(captions,sort_keys=False,allow_unicode=True))
    print("Saved committed F1/F2/T2 PDF/PNG/TeX and captions; measured observations require review before continuing.")

if __name__=="__main__":
    main()
