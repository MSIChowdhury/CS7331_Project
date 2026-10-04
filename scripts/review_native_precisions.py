"""Freeze native feasibility, full-validation quality, and unresolved study cells."""
import json
from datetime import datetime, timezone
from pathlib import Path
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.study_engines import verified_study_engine
from scripts.validate_native_precisions import MANIFESTS, TIERS


def main():
    destination = Path('experiments/phase_a_setup/2026-10-04-native-precision-review')
    destination.mkdir(parents=True, exist_ok=True)
    root = Path('experiments/phase_a_setup/2026-10-04-native-full-validation')
    record = {'timestamp_utc': datetime.now(timezone.utc).isoformat(),
              'kind': 'native_precision_review', 'study_results': False, 'phase_b_ready': False,
              'scope': 'Native setup and full-validation accuracy; no pipeline speedup or E1-E4 observations',
              'authorization': 'User: Implement that and show me; native feasibility and real supported paths',
              'engines': [], 'accuracy': [], 'blockers': []}
    for dataset in ('kitti', 'nuscenes'):
        spec = next(s for s in CONFIGURATIONS if s['id'] == 'pointpillars_' + dataset)
        for tier in TIERS:
            evidence_path = Path('experiments/phase_a_setup') / ('2026-10-04-pp-' + dataset + '-native-calibrated') / tier / 'precision.json'
            _, evidence = verified_study_engine(evidence_path, spec, MANIFESTS[dataset], tier)
            record['engines'].append({'dataset': dataset, 'precision': tier, 'status': 'passed',
                'source': str(evidence_path), 'source_sha256': sha256(evidence_path),
                'calibration_frames': len(evidence['calibration']['ids']), 'method': evidence['calibration']['method'],
                'native_weighted_layers': evidence['coverage']['native_convolution_layers'],
                'total_weighted_layers': evidence['coverage']['convolution_layers'],
                'fp16_fallback_layers': evidence['coverage']['fallback_layers']})
            path = root / (dataset + '_' + tier) / 'accuracy.json'
            accuracy = json.loads(path.read_text()) if path.exists() else {}
            row = {'dataset': dataset, 'precision': tier, 'status': accuracy.get('status', 'pending'),
                   'source': str(path), 'frames': accuracy.get('frames'),
                   'completed_inference_frames': accuracy.get('completed_inference_frames')}
            if accuracy.get('status') == 'passed':
                if accuracy.get('engine_evidence_sha256') != sha256(evidence_path) or accuracy.get('engine_sha256') != evidence['engine_sha256'] or accuracy.get('manifest_sha256') != sha256(MANIFESTS[dataset]):
                    raise ValueError('Accuracy engine/dataset identity mismatch')
                if sha256(path.parent / 'results.csv') != accuracy['results_sha256']:
                    raise ValueError('Accuracy ResultRows changed')
                baseline = root / (dataset + '_fp16') / 'accuracy.json'
                reference = json.loads(baseline.read_text())
                if dataset == 'kitti':
                    value = accuracy['ap_r11_3d_strict']['Car']['moderate']
                    ref = reference['ap_r11_3d_strict']['Car']['moderate']
                    row.update(metric='KITTI Car moderate strict 3D AP_R11 (%)', value=value,
                               delta_vs_matched_fp16_pp=value-ref,
                               ap_r40=accuracy['ap_r40'],
                               ap_r40_3d_delta_pp={k:v-reference['ap_r40'][k] for k,v in accuracy['ap_r40'].items() if '_3d/' in k})
                    row['largest_ap_r40_3d_loss_pp'] = max(0., -min(row['ap_r40_3d_delta_pp'].values()))
                else:
                    row.update(metric='nuScenes center-distance mAP / NDS (%)', value=accuracy['map_metric'],
                        nds=accuracy['nds'], delta_vs_matched_fp16_pp=accuracy['map_metric']-reference['map_metric'],
                        nds_delta_vs_matched_fp16_pp=accuracy['nds']-reference['nds'])
                row.update(source_sha256=sha256(path), results_sha256=accuracy['results_sha256'])
            record['accuracy'].append(row)
    fp4 = Path('experiments/phase_a_setup/2026-10-04-dsvt-native-fp4-final/precision.json')
    proof = Path('experiments/phase_a_setup/2026-10-04-dsvt-native-fp4-final/kernel_capture.json')
    fp4_record = json.loads(fp4.read_text())
    proof_record = json.loads(proof.read_text())
    from src.pipeline.native_fp4 import source_identity
    if (fp4_record['status'] != 'passed' or proof_record['status'] != 'passed'
            or fp4_record['implementation_sha256'] != source_identity()
            or fp4_record['extension_sha256'] != proof_record['extension_sha256']
            or sha256(Path(fp4_record['extension_path'])) != fp4_record['extension_sha256']
            or sha256(Path(proof_record['capture_source'])) != proof_record['capture_sha256']):
        raise ValueError('Native FP4 source/binary/executed kernel identity changed')
    record['fp4_projection'] = {'source': str(fp4), 'source_sha256': sha256(fp4),
        'kernel_capture': str(proof), 'kernel_capture_sha256': sha256(proof),
        'status': 'passed', 'complete_backbone': False, 'speedup_measured': False}
    sparse = Path('experiments/phase_a_setup/2026-10-04-second-int8-probe/precision.json')
    record['second_int8_probe'] = {'source': str(sparse), 'source_sha256': sha256(sparse),
        'status': json.loads(sparse.read_text())['status'],
        'reason': 'Bundled cumm-cu126 NVRTC 12.6 rejects sm_120; three early sparse layers also violate upstream INT8 channel alignment'}
    inventory = Path('experiments/phase_a_setup/2026-10-04-native-validated-inventory/inventory.json')
    record['blockers'] = json.loads(inventory.read_text())['blockers']
    dsvt_path = Path('experiments/phase_a_setup/2026-10-04-dsvt-kitti-bf16-evaluated/accuracy.json')
    dsvt = json.loads(dsvt_path.read_text())
    dsvt_baseline = json.loads(Path('experiments/phase_a_setup/2026-10-04-dsvt-kitti-fp16-evaluated/accuracy.json').read_text())
    if dsvt['status'] != 'passed' or dsvt['frames'] != 3769 or dsvt['checkpoint_sha256'] != dsvt_baseline['checkpoint_sha256']:
        raise ValueError('DSVT BF16 full-validation identity failed')
    record['dsvt_bf16'] = {'status': 'passed', 'source': str(dsvt_path), 'source_sha256': sha256(dsvt_path),
        'car_moderate_ap_r11': dsvt['ap_r11_3d_strict']['Car']['moderate'],
        'delta_vs_fp16_pp': dsvt['ap_r11_3d_strict']['Car']['moderate'] - dsvt_baseline['ap_r11_3d_strict']['Car']['moderate'],
        'ap_r40': dsvt['ap_r40'], 'training_limitation': dsvt['training_limitation']}
    record['accuracy_complete'] = all(row['status'] == 'passed' for row in record['accuracy'])
    record['status'] = 'passed' if record['accuracy_complete'] else 'in_progress'
    record['status_meaning'] = 'Accuracy validation completed, not a certificate of accuracy preservation or Phase B completion'
    lines = ['# Native precision implementation review', '',
        'Native FP4 executed on one real DSVT projection. This does not establish a complete FP4 detector or pipeline speedup.', '',
        'NVIDIA CUTLASS 3.9.2 example 79a is pinned and reused. Packing, scale construction, conversions and bias are inside the projection callable.', '',
        '## Native PointPillars engine coverage', '',
        '| Dataset | Tier | Native weighted layers | Training calibration role |', '|---|---|---:|---|']
    for row in record['engines']:
        lines.append('| {dataset} | {precision} | {native_weighted_layers}/{total_weighted_layers} | 100 frozen training frames |'.format(**row))
    lines += ['', 'Transposed-convolution fallbacks stay FP16 and are explicitly listed in each engine record. Encoder/head remain FP32. All tiers use the same TensorRT version and fixed checkpoint within a dataset.', '',
              '## Full native validation accuracy', '', 'Status passed means evaluation completed; it does not certify accuracy preservation.', '',
              '| Dataset | Tier | Accuracy (%) | Change from matched FP16 (pp) | Status |', '|---|---|---:|---:|---|']
    for row in record['accuracy']:
        value = f"{row['value']:.4f}" if 'value' in row else 'Pending'
        delta = f"{row['delta_vs_matched_fp16_pp']:+.4f}" if 'value' in row else 'Pending'
        if 'nds' in row:
            value += f" / {row['nds']:.4f}"
            delta += f" / {row['nds_delta_vs_matched_fp16_pp']:+.4f}"
        lines.append(f"| {row['dataset']} | {row['precision']} | {value} | {delta} | {row['status']} |")
    lines += ['', 'KITTI: all 3,769 official validation frames, Car moderate strict IoU AP_R11; AP_R40 for every class/difficulty remains in the native ResultRows. nuScenes: all 6,019 official validation keyframes, native center-distance mAP/NDS. These dataset metrics use different definitions.', '',
              f"DSVT BF16 also passed full KITTI validation: Car moderate AP_R11 {record['dsvt_bf16']['car_moderate_ap_r11']:.4f}%, change from its FP16 baseline {record['dsvt_bf16']['delta_vs_fp16_pp']:+.4f} pp. The self-training BatchNorm recipe limitation remains.", '',
              'Across all nine KITTI class/difficulty strict 3D AP_R40 entries, the largest losses are 0.1180 pp for BF16, 0.8159 pp for FP8, and 46.3739 pp for INT8. Car alone does not summarize the full accuracy impact.', '',
              'The large KITTI INT8 accuracy loss is retained as a measured failure of this entropy-calibration recipe. A native engine is not automatically suitable for deployment. No controller exploration or safety lookup was trained from these held-out results.', '',
              '## Remaining issues', '',
              '- SECOND INT8: installed cumm-cu126 bundles NVRTC 12.6, which rejects the RTX 5080 target. The probe is saved as blocked; no INT8 backbone support is claimed.',
              '- FP4 projection: all three real DSVT inputs matched the reference computed from the same quantized values, with about 5.1–5.2% drift versus the original FP32 layer. This is feature drift, not detection AP loss.',
              '- TensorRT PointPillars FP4 convolution fallback remains unresolved. Native INT4 and the other unverified backbone paths remain unresolved.',
              '- Full Phase B remains gated. No partial result is substituted for its four-configuration, six-tier study.', '',
              '## Reproduce', '',
              'Build `bmq:latest` from Dockerfile. Mount this repository at `/workspace` and run all commands in Docker with GPU access.', '',
              '1. `python -m scripts.prepare_native_pointpillars --dataset kitti --output NEW_KITTI_DIR` (repeat with nuscenes).',
              '2. `python -m scripts.check_dsvt_native_fp4 --output NEW_FP4_DIR`.',
              '3. `python -m scripts.validate_native_precisions --output NEW_ACCURACY_DIR` (expects the frozen engine locations above). Each validation job is bounded below four hours; completed jobs can be resumed only with matching hashes.',
              '4. `python -m pytest -q` with GPU access.', '',
              'Primary sources: [NVIDIA SM120 CUTLASS example](https://github.com/NVIDIA/cutlass/blob/v3.9.2/examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu), [spconv INT8 guide](https://github.com/traveller59/spconv/blob/v2.3.8/docs/INT8_GUIDE.md). These are established implementations; this project claims measurement/application, not invention of quantization kernels.', '']
    (destination / 'review.json').write_text(json.dumps(record, indent=2) + '\n')
    (destination / 'README.md').write_text('\n'.join(lines))
    print(json.dumps({'engines': len(record['engines']), 'full_accuracy_passed': sum(r['status']=='passed' for r in record['accuracy']), 'phase_b_ready': False}))


if __name__ == '__main__':
    main()
