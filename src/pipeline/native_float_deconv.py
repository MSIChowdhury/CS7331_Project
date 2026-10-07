"""Native BF16, FP8 and NVFP4 lowering of existing non-overlapping deconvolutions.

Topology and checkpoints stay fixed. Packing, scaling and layout conversions
remain inside forward. This is an operator prerequisite, not a detector tier.
"""
import math
import torch
import torch.nn.functional as F
from src.pipeline.native_fp4 import projection
from src.pipeline.nonoverlap_deconv import NonOverlapDeconv


class NativeFloatDeconv(NonOverlapDeconv):
    def __init__(self, original, precision, input_scale=None, extension=None, name="deconv"):
        if precision not in ("bf16", "fp8", "fp4"):
            raise ValueError("Expected BF16, FP8 or FP4")
        if precision == "fp8" and (input_scale is None or not math.isfinite(input_scale) or input_scale <= 0):
            raise ValueError("FP8 requires a frozen positive training input scale")
        if precision == "fp4" and extension is None:
            raise ValueError("FP4 requires the pinned native CUTLASS extension")
        super().__init__(original, "fp16", name=name)
        self.precision, self.extension = precision, extension
        alignment = 32 if precision == "fp4" else 16
        self.padded_in = (self.in_channels + alignment - 1) // alignment * alignment
        columns = self.out_channels * math.prod(self.kernel_size)
        self.padded_columns = (columns + 15) // 16 * 16
        matrix = original.weight.detach().float().flatten(1)
        padded = F.pad(matrix, (0, self.padded_columns-columns, 0, self.padded_in-self.in_channels))
        if precision == "bf16":
            self.weight = padded.bfloat16()
        elif precision == "fp8":
            self.input_scale = float(input_scale)
            scale = matrix.abs().max().clamp_min(1e-8)/448
            self.register_buffer("weight_scale", scale)
            self.register_buffer("activation_scale", matrix.new_tensor(input_scale))
            self.weight = (padded/scale).clamp(-448,448).to(torch.float8_e4m3fn)
        else:
            # CUTLASS packs this original frozen FP32 matrix into E2M1 in forward.
            self.weight = padded.t().contiguous()

    def matrices(self, value):
        if value.ndim != 4 or value.shape[1] != self.in_channels or not value.is_cuda:
            raise ValueError("Expected CUDA NCHW input")
        matrix = value.permute(0,2,3,1).reshape(-1,self.in_channels).float()
        rows = matrix.shape[0]
        padded_rows = max(32, (rows+31)//32*32)
        return F.pad(matrix, (0,self.padded_in-self.in_channels,0,padded_rows-rows)).contiguous(), rows

    def unpack(self, output, shape, rows):
        n,_,h,w = shape
        kh,kw = self.kernel_size
        output = output[:rows,:self.out_channels*kh*kw].float()
        output = output.reshape(n,h,w,self.out_channels,kh,kw)
        output = output.permute(0,3,1,4,2,5).reshape(n,self.out_channels,h*kh,w*kw)
        return output+self.bias[None,:,None,None]

    def forward(self, value):
        matrix,rows = self.matrices(value)
        with torch.cuda.nvtx.range("bmq_native_float_deconv_"+self.precision+":"+self.layer_name):
            if self.precision == "bf16":
                output = torch.mm(matrix.bfloat16(),self.weight)
            elif self.precision == "fp8":
                packed = (matrix/self.activation_scale).clamp(-448,448).to(torch.float8_e4m3fn)
                # Column-major second operand; FP32 accumulation, BF16 result.
                output = torch._scaled_mm(packed,self.weight.t().contiguous().t(),
                    scale_a=self.activation_scale,scale_b=self.weight_scale,
                    out_dtype=torch.bfloat16,use_fast_accum=False)
            else:
                output,_,_ = projection(self.extension,matrix,self.weight)
        return self.unpack(output,value.shape,rows)

    def quantized_reference(self, value):
        """Setup-only restored-operand FP32 reference, never called by forward."""
        matrix,rows = self.matrices(value)
        if self.precision == "bf16":
            expected = matrix.bfloat16().float()@self.weight.float()
        elif self.precision == "fp8":
            x = (matrix/self.activation_scale).clamp(-448,448).to(torch.float8_e4m3fn).float()*self.activation_scale
            expected = x@(self.weight.float()*self.weight_scale)
        else:
            _,x,w = projection(self.extension,matrix,self.weight,reference=True)
            expected = x@w.t()
        return self.unpack(expected,value.shape,rows)
