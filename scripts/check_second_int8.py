"""Probe upstream spconv INT8 on one real eligible SECOND layer; no backbone claim."""
import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import traceback
import torch
from src.data.kitti_manifest import frame_paths, sha256, verify_files
from src.pipeline.second import SecondKitti


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    record = {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'status': 'running',
              'kind': 'sparse_int8_layer_feasibility', 'pipeline': 'second', 'dataset': 'kitti',
              'scope': 'One eligible sparse convolution; no complete INT8 SECOND backbone',
              'frames': [], 'study_results': False, 'latency': 'not benchmarked',
              'accuracy': 'not evaluated', 'native_backbone_precision_verified': False}
    try:
        import importlib.metadata
        from src.pipeline.blackwell_runtime import nvrtc_identity
        record["compiler"] = nvrtc_identity() if __import__("os").environ.get("LD_PRELOAD") else {"override": False}
        record["implementation_sha256"] = {str(path): sha256(path) for path in
            (Path(__file__), Path("src/pipeline/blackwell_runtime.py"))}
        record["environment"] = {name: importlib.metadata.version(name) for name in ("torch", "spconv-cu126", "cumm-cu126")}
        from spconv.core import ConvAlgo
        from spconv.pytorch.conv import SparseConvolution
        from spconv.pytorch.quantization.quantized.conv import SparseConv
        manifest_path = Path('experiments/phase_a_setup/2026-10-03-kitti-full/data_manifest.json')
        manifest = json.loads(manifest_path.read_text())
        ids = manifest['roles']['calibration'][:3]
        required = {p for frame in ids for p in frame_paths(frame)}
        files = [p for p in manifest['files'] if p['path'] in required]
        integrity = verify_files(Path('data/kitti'), files)
        if len(files) != 12 or integrity['status'] != 'passed':
            raise ValueError('Training input integrity failed')
        torch.set_num_threads(1)
        torch.manual_seed(7331)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        wrapper = SecondKitti(Path('data/kitti').resolve(), 'fp32')
        layers = [(n, m) for n, m in wrapper.model.backbone_3d.named_modules() if isinstance(m, SparseConvolution)]
        record.update(manifest_sha256=sha256(manifest_path), checkpoint_sha256=sha256(wrapper.checkpoint),
                      spconv_version=__import__('spconv').__version__, gpu=torch.cuda.get_device_name(),
                      input_integrity=integrity,
                      ineligible_layers=[{'name': n, 'input_channels': m.in_channels, 'output_channels': m.out_channels}
                                         for n, m in layers if m.in_channels % 32 or m.out_channels % 32])
        name, layer = next((n, m) for n, m in layers if m.in_channels % 32 == 0 and m.out_channels % 32 == 0)
        record['layer'] = name
        record['weight_shape'] = list(layer.weight.shape)
        captured = {}
        handle = layer.register_forward_hook(lambda m, inputs, output: captured.update(input=inputs[0], output=output))
        samples = []
        with torch.inference_mode():
            for frame in ids:
                wrapper.run(wrapper.load_frame(frame))
                samples.append((frame, captured['input'], captured['output'].features.clone()))
        handle.remove()
        input_scale = max(float(x.features.abs().max()) for _, x, _ in samples) / 127
        output_scale = max(float(y.abs().max()) for _, _, y in samples) / 127
        input_scale, output_scale = max(input_scale, 1e-8), max(output_scale, 1e-8)
        weight = layer.weight.detach().float()
        scales = weight.flatten(1).abs().amax(1).clamp_min(1e-8) / 127
        qweight = torch.quantize_per_channel(weight, scales, torch.zeros_like(scales, dtype=torch.long), 0, torch.qint8)
        probe = SparseConv(layer.ndim, layer.in_channels, layer.out_channels, layer.kernel_size,
                           stride=layer.stride, padding=layer.padding, dilation=layer.dilation,
                           groups=layer.groups, bias=True, subm=layer.subm, output_padding=layer.output_padding,
                           transposed=layer.transposed, inverse=layer.inverse, indice_key=layer.indice_key,
                           algo=ConvAlgo.MaskImplicitGemm, device='cuda').eval()
        bias = layer.bias.detach().float() if layer.bias is not None else torch.zeros(layer.out_channels, device='cuda')
        probe.set_weight_bias(qweight, bias)
        probe.scale, probe.zero_point = output_scale, 0
        float_reference = copy.deepcopy(layer)
        with torch.no_grad():
            float_reference.weight.copy_(qweight.dequantize())
        record['calibration'] = {'frame_ids': ids, 'input_scale': input_scale, 'output_scale': output_scale,
                                 'method': 'Three frozen training frames for layer feasibility only; symmetric per-channel weights'}
        with torch.inference_mode():
            for frame, source, original in samples:
                qinput = source.replace_feature(torch.quantize_per_tensor(source.features, input_scale, 0, torch.qint8))
                # Finish native kernel selection before the profiled range.
                # This evidence must capture inference, not an autotuning candidate.
                if not record['frames']:
                    for _ in range(10):
                        probe(qinput)
                    torch.cuda.synchronize()
                    record['profiler_warmup_calls'] = 10
                with torch.cuda.nvtx.range('bmq_second_int8_probe'):
                    output = probe(qinput)
                values = output.features.dequantize()
                reference = float_reference(source.replace_feature(qinput.features.dequantize())).features
                if not torch.isfinite(values).all():
                    raise ValueError('Nonfinite quantized sparse output')
                if not torch.equal(output.indices, source.indices) and layer.subm:
                    raise ValueError('Sparse index mismatch')
                delta = values - reference
                maximum_steps = float(delta.abs().max()) / output_scale
                if maximum_steps > 2.01:
                    raise ValueError('Native output differs by more than the predeclared two quantization steps')
                record['frames'].append({'frame': frame, 'status': 'passed', 'input_rows': len(source.features),
                    'output_dtype': str(output.features.dtype), 'output_cuda': output.features.is_cuda,
                    'max_abs_vs_quantized_reference': float(delta.abs().max()),
                    'max_quantization_steps_vs_reference': maximum_steps,
                    'relative_l2_vs_original': float((values - original).norm() / original.norm())})
        record.update(status='passed', native_weighted_arithmetic='Requires captured INT8 kernel evidence',
                      finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        record.update(status='blocked', error={'type': type(exc).__name__, 'message': str(exc)})
        (args.output / 'error.log').write_text(traceback.format_exc())
    (args.output / 'precision.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2), flush=True)
    return 0 if record['status'] == 'passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
