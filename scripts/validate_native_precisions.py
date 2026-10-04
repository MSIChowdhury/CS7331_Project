"""Bounded, resumable full-validation accuracy checks for matched native engines."""
import argparse
from datetime import datetime, timezone
import json
import os
import signal
from pathlib import Path
import shutil
import subprocess
import sys

from src.data.kitti_manifest import sha256
from src.pipeline.configurations import CONFIGURATIONS
from src.pipeline.study_engines import verified_study_engine

TIERS = ('fp16', 'bf16', 'fp8', 'int8')
MANIFESTS = {
    'kitti': Path('experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json'),
    'nuscenes': Path('experiments/phase_a_setup/2026-10-04-nuscenes-prepared/data_manifest.json'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=tuple(MANIFESTS), default=list(MANIFESTS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    state = {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'status': 'running',
             'scope': 'Native full-validation accuracy only; no E1-E4 or performance claims',
             'per_job_timeout_seconds': 14040, 'jobs': []}
    def save():
        (args.output / 'progress.json').write_text(json.dumps(state, indent=2) + '\n')
    save()
    for dataset in args.datasets:
        spec = next(s for s in CONFIGURATIONS if s['id'] == 'pointpillars_' + dataset)
        manifest = MANIFESTS[dataset]
        for tier in TIERS:
            evidence = Path('experiments/phase_a_setup') / ('2026-10-04-pp-' + dataset + '-native-calibrated') / tier / 'precision.json'
            engine, _ = verified_study_engine(evidence, spec, manifest, tier)
            output = args.output / (dataset + '_' + tier)
            job = {'dataset': dataset, 'pipeline': 'pointpillars', 'precision': tier, 'output': str(output), 'status': 'running'}
            state['jobs'].append(job)
            save()
            if not output.exists():
                command = [sys.executable, '-m', 'scripts.evaluate_' + dataset + '_baseline',
                           '--manifest', str(manifest), '--output', str(output),
                           '--backbone-precision', tier, '--engine-evidence', str(evidence)]
                with (args.output / (dataset + '_' + tier + '.log')).open('w') as stream:
                    try:
                        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                        job['exit_code'] = process.wait(timeout=14040)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                        job.update(status='blocked', reason='Stopped before the four-hour experiment boundary')
                        state['status'] = 'blocked'
                        save()
                        return 2
            record = json.loads((output / 'accuracy.json').read_text()) if (output / 'accuracy.json').exists() else {}
            expected = {'status': 'passed', 'pipeline': 'pointpillars', 'dataset': dataset,
                        'backbone_precision': tier, 'engine_sha256': sha256(engine),
                        'engine_evidence_sha256': sha256(evidence), 'manifest_sha256': sha256(manifest),
                        'checkpoint_sha256': spec['checkpoint_sha256'], 'config_sha256': spec['config_sha256'],
                        'frames': 3769 if dataset == 'kitti' else 6019}
            if any(record.get(k) != v for k, v in expected.items()) or not (output / 'results.csv').is_file() or sha256(output / 'results.csv') != record.get('results_sha256'):
                job.update(status='blocked', reason='Full-validation result or provenance failed', accuracy_status=record.get('status'))
                state['status'] = 'blocked'
                save()
                return 2
            destination = Path('results/csvs') / ('native_pointpillars_' + dataset + '_' + tier + '_accuracy.csv')
            shutil.copy2(output / 'results.csv', destination)
            job.update(status='passed', accuracy=str(output / 'accuracy.json'), results=str(destination),
                       results_sha256=sha256(destination))
            save()
            print(json.dumps(job), flush=True)
    state.update(status='passed', finished_utc=datetime.now(timezone.utc).isoformat())
    save()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
