"""Exercise native arithmetic tails/streams and reject stale study engine provenance."""
import json
from pathlib import Path
import pytest
import torch
from src.data.kitti_manifest import sha256
from src.pipeline.configurations import DATASET_CONFIG_HASHES, OPENPCDET_COMMIT
from src.pipeline.study_engines import verified_study_engine
from scripts.check_backbone_precision import convolution_coverage


@pytest.fixture(scope='module')
def native_extension():
    if not Path('/opt/cutlass').exists() or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip('Native SM120 CUTLASS image/GPU required')
    from src.pipeline.native_fp4 import load_extension
    return load_extension(Path('experiments/phase_a_setup/2026-10-04-native-nvfp4/cache/extension'))


@pytest.mark.parametrize('rows,zero', [(1, True), (129, False), (257, False)])
def test_native_fp4_padded_tiles_and_zero_scales(native_extension, rows, zero):
    torch.backends.cuda.matmul.allow_tf32 = False
    x = torch.zeros(rows, 192, device='cuda') if zero else torch.randn(rows, 192, device='cuda')
    w = torch.randn(384, 192, device='cuda')
    output, xq, wq = native_extension.forward(x, w, True)
    reference = (xq @ wq.T).bfloat16()
    torch.testing.assert_close(output, reference, rtol=.02, atol=.004)
    if zero:
        assert torch.count_nonzero(output) == 0


def test_native_fp4_uses_current_stream_and_handles_temporary_lifetimes(native_extension):
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    results = []
    for stream in streams:
        with torch.cuda.stream(stream):
            x, w = torch.randn(131, 192, device='cuda'), torch.randn(384, 192, device='cuda')
            output, xq, wq = native_extension.forward(x, w, True)
            results.append((output, (xq @ wq.T).bfloat16()))
            # Packing/workspace temporaries have already gone out of scope.
            torch.empty(1000000, device='cuda').fill_(7)
    for stream in streams:
        stream.synchronize()
    for output, reference in results:
        torch.testing.assert_close(output, reference, rtol=.02, atol=.004)


def test_native_fp4_rejects_cpu_dtype_and_alignment(native_extension):
    x, w = torch.randn(3, 192, device='cuda'), torch.randn(384, 192, device='cuda')
    with pytest.raises(RuntimeError, match='CUDA device'):
        native_extension.forward(x.cpu(), w.cpu(), False)
    with pytest.raises(RuntimeError, match='FP32'):
        native_extension.forward(x.half(), w.half(), False)
    with pytest.raises(RuntimeError, match='alignment'):
        native_extension.forward(x[:, :191].contiguous(), w[:, :191].contiguous(), False)


@pytest.fixture
def study_engine(tmp_path):
    manifest = tmp_path / 'manifest.json'
    ids = [str(i) for i in range(100)]
    manifest.write_text(json.dumps({'roles': {'calibration': ids, 'controller_train': ids}}))
    spec = {'pipeline': 'pointpillars', 'dataset': 'kitti', 'checkpoint_sha256': 'checkpoint',
            'config_sha256': 'config', 'dataset_config': 'kitti_dataset.yaml'}
    evidence = tmp_path / 'precision.json'
    (tmp_path / 'cache').mkdir()
    engine = tmp_path / 'cache/backbone_fp8.engine'
    engine.write_bytes(b'fixed-engine')
    inspector = tmp_path / 'layers_fp8.json'
    details = {'Layers': [{'Name': 'native', 'LayerType': 'CaskConvolution',
                          'Inputs': [{'Format/Datatype': 'FP8'}]}]}
    inspector.write_text(json.dumps(details))
    record = dict(spec, requested_precision='fp8', status='passed',
                  dataset_config_sha256=DATASET_CONFIG_HASHES[spec['dataset_config']],
                  openpcdet_commit=OPENPCDET_COMMIT, manifest_sha256=sha256(manifest),
                  calibration={'ids': ids}, engine_sha256=sha256(engine), inspector_sha256=sha256(inspector),
                  coverage=convolution_coverage(details, 'fp8'), execution={'finite_predictions': True})
    evidence.write_text(json.dumps(record))
    return evidence, spec, manifest, record


def test_study_engine_rejects_validation_calibration_and_modified_binary(study_engine):
    evidence, spec, manifest, record = study_engine
    engine, _ = verified_study_engine(evidence, spec, manifest, 'fp8')
    record['calibration']['ids'][0] = 'validation-frame'
    evidence.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='training calibration'):
        verified_study_engine(evidence, spec, manifest, 'fp8')
    record['calibration']['ids'][0] = '0'
    evidence.write_text(json.dumps(record))
    engine.write_bytes(b'changed')
    with pytest.raises(ValueError, match='engine changed'):
        verified_study_engine(evidence, spec, manifest, 'fp8')


def test_study_engine_rejects_missing_native_coverage_and_fp4_label(study_engine):
    evidence, spec, manifest, record = study_engine
    record['coverage']['native_convolution_layers'] = 0
    evidence.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='coverage'):
        verified_study_engine(evidence, spec, manifest, 'fp8')
    with pytest.raises(ValueError, match='native study tiers'):
        verified_study_engine(evidence, spec, manifest, 'fp4')


def test_inventory_requires_study_calibration_when_manifest_supplied(study_engine):
    from scripts.inventory_phase_a import precision_evidence
    evidence, spec, manifest, record = study_engine
    record['execution']['finite'] = True
    evidence.write_text(json.dumps(record))
    assert precision_evidence(evidence, spec, manifest)['status'] == 'passed'
    record['calibration']['ids'][0] = 'held-out'
    evidence.write_text(json.dumps(record))
    assert precision_evidence(evidence, spec, manifest)['status'] == 'blocked'


def test_nuscenes_calibration_reader_excludes_labels_and_preserves_validation_infos(tmp_path):
    import pickle
    from types import SimpleNamespace
    from src.pipeline.nuscenes import PointPillarsNuScenes
    class Reader:
        def get_lidar_with_sweeps(self, index, max_sweeps):
            assert self.infos[index]['token'] == 'training'
            assert max_sweeps == 10
            return 'points-only'
    info = tmp_path / 'train.pkl'
    info.write_bytes(pickle.dumps([{'token': 'training', 'gt_boxes': 'must-never-enter-inference'}]))
    wrapper = object.__new__(PointPillarsNuScenes)
    wrapper.dataset = Reader()
    wrapper.dataset.infos = [{'token': 'validation'}]
    wrapper.manifest = {'roles': {'calibration': ['training']},
                        'infos': {'train': {'path': str(info), 'sha256': sha256(info)}}}
    raw = wrapper.load_calibration_frame('training')
    assert set(raw) == {'points', 'frame_id', 'metadata'}
    assert wrapper.dataset.infos == [{'token': 'validation'}]
    with pytest.raises(ValueError, match='training calibration'):
        wrapper.load_calibration_frame('validation')


def test_study_engine_rejects_calibration_leaking_into_heldout_roles(study_engine):
    evidence, spec, manifest, record = study_engine
    data = json.loads(manifest.read_text())
    data['roles']['controller_test'] = ['0']
    manifest.write_text(json.dumps(data))
    record['manifest_sha256'] = sha256(manifest)
    evidence.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='training calibration'):
        verified_study_engine(evidence, spec, manifest, 'fp8')


def test_native_fp4_packing_matches_independent_e2m1_levels_and_scale_limits(native_extension):
    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device='cuda')
    x = levels.repeat(1, 12).contiguous()
    w = levels.repeat(384, 12).contiguous()
    _, xq, wq = native_extension.forward(x, w, True)
    # Each block has max(abs)=6, so its independently known scale is exactly 1.
    torch.testing.assert_close(xq, x, rtol=0, atol=0)
    torch.testing.assert_close(wq, w, rtol=0, atol=0)
    x = torch.full((1, 192), .5, device='cuda')
    _, xq, _ = native_extension.forward(x, w, True)
    # (.5/6) rounds to E4M3 .0859375; normalized 5.818... rounds to E2M1 6.
    torch.testing.assert_close(xq, torch.full_like(xq, .515625), rtol=0, atol=0)
    x.fill_(2880)
    _, xq, _ = native_extension.forward(x, w, True)
    # Explicitly disclosed maximum scale 448 times maximum E2M1 magnitude 6.
    torch.testing.assert_close(xq, torch.full_like(xq, 2688), rtol=0, atol=0)


def test_projection_only_fp4_proof_cannot_clear_backbone_precision_gate(tmp_path):
    from scripts.inventory_phase_a import native_precision_evidence
    from src.pipeline.configurations import CONFIGURATIONS
    spec = next(s for s in CONFIGURATIONS if s['id'] == 'dsvt_kitti')
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'roles': {'calibration': ['a', 'b', 'c']}}))
    proof = tmp_path / 'projection.json'
    proof.write_text(json.dumps({
        'pipeline': 'dsvt', 'dataset': 'kitti', 'requested_precision': 'fp4',
        'checkpoint_sha256': spec['checkpoint_sha256'], 'config_sha256': spec['config_sha256'],
        'dataset_config_sha256': spec['dataset_config_sha256'], 'openpcdet_commit': OPENPCDET_COMMIT,
        'manifest_sha256': sha256(manifest), 'status': 'passed',
        'frames': [{'frame': x, 'status': 'passed'} for x in ['a', 'b', 'c']],
        'native_instruction_count': 64, 'native_backbone_precision_verified': False,
    }))
    assert native_precision_evidence(proof, spec, manifest)['status'] == 'blocked'
