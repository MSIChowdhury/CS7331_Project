"""Sparse 3D convolution as one gather-im2col GEMM per layer (2026-10-29 plan, W2).

spconv 2.3.8 has no BF16/FP8/FP4 kernels, so every tier of the lowered SECOND
family uses this path. Neighbour pairs come from spconv's own Native-algorithm
index generation; each output row gathers its kernel-volume neighbours (zero
row when absent) and a single MatrixOp applies the weights. Output voxel order
can differ from spconv's implicit-GEMM path; densification is order-free.
"""
import torch
from spconv.core import ConvAlgo
from spconv.pytorch import ops
from spconv.pytorch.conv import SparseConvolution
from spconv.pytorch.modules import SparseModule
from src.pipeline.matrix_lowering import MatrixOp

CACHE_PREFIX = "bmq_lowered:"


class LoweredSparseConv(SparseModule):
    def __init__(self, original, precision, name, extension=None):
        super().__init__()
        if (not isinstance(original, SparseConvolution) or original.groups != 1
                or original.transposed or original.inverse):
            raise ValueError("Only forward, ungrouped sparse convolutions are lowered")
        weight = original.weight.detach().float()
        if weight.shape[0] != original.out_channels or weight.shape[-1] != original.in_channels:
            raise ValueError("Expected upstream KRSC weight layout")
        self.subm, self.indice_key = original.subm, original.indice_key
        self.ndim, self.in_channels = original.ndim, original.in_channels
        self.kernel_size, self.stride = list(original.kernel_size), list(original.stride)
        self.padding, self.dilation = list(original.padding), list(original.dilation)
        self.output_padding = list(original.output_padding)
        self.volume = weight[0, ..., 0].numel()
        # Gathered rows are offset-major then input channel, matching KRSC flattening.
        matrix = weight.reshape(original.out_channels, self.volume * self.in_channels)
        self.op = MatrixOp(matrix, original.bias, precision, name, extension)

    def neighbours(self, source):
        key = CACHE_PREFIX + str(self.indice_key)
        if self.subm and self.indice_key is not None and key in source.indice_dict:
            return source.indice_dict[key]
        outputs, pairs, counts = ops.get_indice_pairs(
            source.indices, source.batch_size, source.spatial_shape, ConvAlgo.Native,
            self.kernel_size, self.stride, self.padding, self.dilation, self.output_padding,
            self.subm, False)
        if self.subm:
            outputs, shape = source.indices, source.spatial_shape
        else:
            shape = ops.get_conv_output_size(source.spatial_shape, self.kernel_size, self.stride,
                                             self.padding, self.dilation)
        rows = len(source.indices)
        counts = counts.reshape(-1).long().clone()
        center = self.volume // 2
        if self.subm:
            # Mirrors spconv's Native indice_conv: the centre offset is the identity
            # and offsets past it reuse the mirrored offset's pair count.
            counts[center + 1:] = counts[:center].flip(0)
            counts[center] = 0
        table = torch.full((len(outputs), self.volume), rows, dtype=torch.long, device=outputs.device)
        valid = torch.arange(pairs.shape[-1], device=pairs.device)[None, :] < counts[:, None]
        offset, slot = valid.nonzero(as_tuple=True)
        table[pairs[1, offset, slot].long(), offset] = pairs[0, offset, slot].long()
        if self.subm:
            table[:, center] = torch.arange(rows, device=table.device)
        cached = (outputs, list(shape), table)
        if self.subm and self.indice_key is not None:
            source.indice_dict[key] = cached
        return cached

    def forward(self, source):
        if source.features.ndim != 2 or source.features.shape[1] != self.in_channels:
            raise ValueError("Sparse input channel mismatch")
        indices, shape, table = self.neighbours(source)
        features = torch.cat([source.features.float(),
                              source.features.new_zeros((1, self.in_channels), dtype=torch.float32)])
        values = self.op(features[table].reshape(len(table), -1))
        output = source.replace_feature(values)
        output.indices, output.spatial_shape = indices, shape
        return output
