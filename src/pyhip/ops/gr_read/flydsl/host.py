# SPDX-License-Identifier: MIT
"""Preparation and compiled decode/prefill calls; no test or model dependencies."""
from functools import cache, lru_cache
from threading import Lock
import warnings

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .common import select_prefill_config, validate_rows
from .shapes import QWEN38, QWEN4, decode_split_k, shape_from_width, shape_from_weights
from .down import make_down, make_decode_down
from .up import make_up, make_decode_up


def _prefill_rows_key(rows, shape):
    if shape == QWEN4:
        from .config_r256 import specialization_key
        return specialization_key(rows)
    return 0


@cache
def _launchers(config, shape=QWEN38, device_index=0, rows_key=0):
    dm, dw, dn, dk, um, un, swizzle = config
    down_options = dict(n_splits=dn, block_m=dm, num_waves=dw, block_k=dk,
                        swizzle_shift=swizzle, shape=shape)
    if shape == QWEN4:
        down_options['rows_hint'] = rows_key
    down_kernel = make_down(**down_options)
    up_kernel = make_up(n_splits=un, block_m=um, shape=shape)

    # A FlyDSL 0.5.5 JitFunction owns loaded HIP modules. Custom compile hints
    # do not separate its artifact cache by device. Give each device its own
    # launcher objects, including the individually compiled stage entry points.
    if shape == QWEN4:
        @flyc.jit
        def down(X: fx.Tensor, W: fx.Tensor, P: fx.Tensor, Workspace: fx.Tensor, rows: fx.Int64, stream: fx.Stream):
            down_kernel(X, W, P, Workspace, rows, stream)
    else:
        @flyc.jit
        def down(X: fx.Tensor, W: fx.Tensor, P: fx.Tensor, rows: fx.Int64, stream: fx.Stream):
            down_kernel(X, W, P, rows, stream)

    @flyc.jit
    def up(X: fx.Tensor, W: fx.Tensor, P: fx.Tensor, Y: fx.Tensor, rows: fx.Int64, stream: fx.Stream):
        up_kernel(X, W, P, Y, rows, stream)

    down.compile_hints.update(down_kernel.compile_hints)
    up.compile_hints.update(up_kernel.compile_hints)
    return down, up


@cache
def _prefill_pair_launcher(config, shape=QWEN38, device_index=0, rows_key=0):
    down, up = _launchers(config, shape, device_index, rows_key)

    if shape == QWEN4:
        @flyc.jit
        def launch(X: fx.Tensor, WD: fx.Tensor, WU: fx.Tensor, P: fx.Tensor,
                   Y: fx.Tensor, Workspace: fx.Tensor, rows: fx.Int64, stream: fx.Stream):
            down(X, WD, P, Workspace, rows, stream)
            up(X, WU, P, Y, rows, stream)
    else:
        @flyc.jit
        def launch(X: fx.Tensor, WD: fx.Tensor, WU: fx.Tensor, P: fx.Tensor,
                   Y: fx.Tensor, rows: fx.Int64, stream: fx.Stream):
            down(X, WD, P, rows, stream)
            up(X, WU, P, Y, rows, stream)

    launch.compile_hints['llvm_options'] = {'vectorize-slp': False}
    return launch


def _check_buffer(tensor, shape, dtype, device, name):
    if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype != dtype
            or tensor.device != device or not tensor.is_contiguous()):
        raise ValueError(f'{name} must be contiguous {dtype} {shape} on {device}')
    if tensor.numel() and tensor.data_ptr() % 16:
        raise ValueError(f'{name} must have a 16-byte-aligned base')


class GRReadPrefill:
    """Prepared BF16 GR read prefill on gfx942.

    Pass weights from prepare_weights(), once per original weight pair. Instances
    for different T share those tensors and own separate P/Y workspaces. Prepare
    before hot execution; each nonempty call submits Down and Up through one
    compiled host entry on the current stream. Qwen4 Down includes an
    ordered split-K reduction and owns FP32 partial workspace. The next call overwrites output.
    Concurrent streams need separate instances. Optional P/Y buffers must be
    independent of X and the weights.
    """

    def __init__(self, rows, packed_down, packed_up, *, partial=None, output=None):
        validate_rows(rows)
        if not packed_down.is_cuda or torch.version.hip is None:
            raise ValueError('GRReadPrefill requires packed weights on a ROCm device')
        self.shape = shape_from_weights(packed_down.shape, packed_up.shape, packed=True)
        H, K, R = self.shape.h, self.shape.k, self.shape.r
        self.rows, self.device = rows, packed_down.device
        for name, weight in (('packed_down', packed_down), ('packed_up', packed_up)):
            _check_buffer(weight, (K * R,), torch.bfloat16, self.device, name)
        props = torch.cuda.get_device_properties(self.device)
        if props.gcnArchName.split(':', 1)[0] != 'gfx942':
            warnings.warn(f"GR read prefill was tuned on gfx942; running on {props.gcnArchName}",
                          RuntimeWarning, stacklevel=2)
        self.w_down, self.w_up = packed_down, packed_up
        self.config = select_prefill_config(rows, props.multi_processor_count, self.shape)
        self.rows_key = _prefill_rows_key(rows, self.shape)
        self.down_config = self.config[:4]
        self.up_config = self.config[4:6]
        self.partial = partial if partial is not None else torch.empty(
            (rows, R), dtype=torch.bfloat16, device=self.device)
        self.output = output if output is not None else torch.empty(
            (rows, H), dtype=torch.bfloat16, device=self.device)
        _check_buffer(self.partial, (rows, R), torch.bfloat16, self.device, 'partial')
        _check_buffer(self.output, (rows, H), torch.bfloat16, self.device, 'output')
        self.down_workspace = None
        self.down_kernel_launches = 1 if rows else 0
        if self.shape == QWEN4:
            from .config_r256 import workspace_elements, kernel_launches
            self.down_kernel_launches = kernel_launches(rows)
            self.down_workspace = torch.empty(
                (workspace_elements(rows),), dtype=torch.float32, device=self.device)
        self.down = self.up = self.dispatch = None
        if rows:
            with torch.cuda.device(self.device):
                # compile() executes once: all example tensors have their full size.
                x = torch.zeros((rows, K), dtype=torch.bfloat16, device=self.device)
                stream = torch.cuda.current_stream(self.device)
                down, up = _launchers(self.config, self.shape, self.device.index, self.rows_key)
                down_args = (x, self.w_down, self.partial)
                pair_args = (x, self.w_down, self.w_up, self.partial, self.output)
                if self.down_workspace is not None:
                    down_args += (self.down_workspace,)
                    pair_args += (self.down_workspace,)
                self.down = flyc.compile(down, *down_args, rows, stream)
                self.up = flyc.compile(up, x, self.w_up, self.partial, self.output, rows, stream)
                self.dispatch = flyc.compile(_prefill_pair_launcher(self.config, self.shape, self.device.index, self.rows_key),
                                             *pair_args, rows, stream)

    def _check_input(self, x):
        K = self.shape.k
        if (x.shape != (self.rows, K) or x.dtype != torch.bfloat16 or x.device != self.device
                or not x.is_contiguous() or x.data_ptr() % 16):
            raise ValueError(f'input must match prepared rows/device, contiguous aligned BF16 [T,{K}]')

    def run_down(self, x):
        """Run Down only, for stage validation/timing."""
        self._check_input(x)
        if self.rows and torch.cuda.current_device() != self.device.index:
            with torch.cuda.device(self.device):
                return self.run_down(x)
        if self.rows:
            args = (x, self.w_down, self.partial)
            if self.down_workspace is not None:
                args += (self.down_workspace,)
            self.down(*args, self.rows, torch.cuda.current_stream(self.device))
        return self.partial

    def run_up(self, x):
        """Run Up using the P already produced for this input."""
        self._check_input(x)
        if self.rows and torch.cuda.current_device() != self.device.index:
            with torch.cuda.device(self.device):
                return self.run_up(x)
        if self.rows:
            self.up(x, self.w_up, self.partial, self.output, self.rows, torch.cuda.current_stream(self.device))
        return self.output

    def __call__(self, x):
        self._check_input(x)
        if self.rows and torch.cuda.current_device() != self.device.index:
            with torch.cuda.device(self.device):
                return self(x)
        if self.rows:
            stream = torch.cuda.current_stream(self.device)
            args = (x, self.w_down, self.w_up, self.partial, self.output)
            if self.down_workspace is not None:
                args += (self.down_workspace,)
            self.dispatch(*args, self.rows, stream)
        return self.output


# The split-K decode pair serves T1..64; the Down tile per row range is down.decode_down_tile.
DECODE_MAX_ROWS = 64


@cache
def _decode_pair_launcher(rows, shape=QWEN38, device_index=0):
    down, up = make_decode_down(rows, shape=shape), make_decode_up(rows, shape=shape)

    @flyc.jit
    def launch(X: fx.Tensor, WD: fx.Tensor, WU: fx.Tensor, P: fx.Tensor, Y: fx.Tensor, stream: fx.Stream):
        if fx.const_expr(rows > 0):
            down(X, WD, P, stream)
            up(X, WU, P, Y, stream)

    return launch


class GRReadDecode:
    """Prepared T1..64 decode with compact FP32 P[split,T,R]; weights are shared with prefill."""

    def __init__(self, rows, packed_down, packed_up):
        if not isinstance(rows, int) or isinstance(rows, bool) or not 1 <= rows <= DECODE_MAX_ROWS:
            raise ValueError(f"decode supports T=1..{DECODE_MAX_ROWS}")
        shape = shape_from_weights(packed_down.shape, packed_up.shape, packed=True)
        K, R = shape.k, shape.r
        for weight in (packed_down, packed_up):
            if weight.shape != (K * R,) or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
                raise ValueError("expected flat contiguous BF16 packed weights")
            if weight.data_ptr() % 16:
                raise ValueError("packed weight base must be 16-byte aligned")
        if not packed_down.is_cuda or packed_down.device != packed_up.device or torch.version.hip is None:
            raise ValueError("packed weights must share a ROCm device")
        self.shape = shape
        self.rows, self.device = rows, packed_down.device
        props = torch.cuda.get_device_properties(self.device)
        if props.gcnArchName.split(":")[0] != "gfx942":
            warnings.warn(f"GR read decode was tuned on gfx942; running on {props.gcnArchName}",
                          RuntimeWarning, stacklevel=2)
        self.w_down, self.w_up = packed_down, packed_up
        # rows 是输入 tensor / 捕获图的固定行数，不是 replay 时变化的 live token 数。
        self.split_k = decode_split_k(rows, shape)
        self.partial = torch.empty(self.split_k * rows * R, dtype=torch.float32, device=self.device)
        self.output = torch.empty((rows, shape.h), dtype=torch.bfloat16, device=self.device)
        with torch.cuda.device(self.device):
            # flyc.compile executes once: all example buffers must be valid.
            x = torch.zeros(rows * K, dtype=torch.bfloat16, device=self.device)
            self.dispatch = flyc.compile(
                _decode_pair_launcher(rows, self.shape, self.device.index), x, self.w_down, self.w_up, self.partial,
                self.output.view(-1), torch.cuda.current_stream(self.device),
            )

    def __call__(self, x):
        K = self.shape.k
        if x.shape != (self.rows, K) or x.dtype != torch.bfloat16 or x.device != self.device:
            raise ValueError("input must match the prepared rows, dtype and device")
        if not x.is_contiguous():
            raise ValueError("input must be contiguous")
        if torch.cuda.current_device() != self.device.index:
            with torch.cuda.device(self.device):
                return self(x)
        self.dispatch(x.view(-1), self.w_down, self.w_up, self.partial, self.output.view(-1),
                      torch.cuda.current_stream(self.device))
        return self.output


# Only compiled launch code is cached. Call tensors/workspaces never belong here.
_compiled_calls = {}
_compile_lock = Lock()


@cache
def _device_properties(device):
    props = torch.cuda.get_device_properties(device)
    if props.gcnArchName.split(':', 1)[0] != 'gfx942':
        warnings.warn(f'GR read was tuned on gfx942; running on {props.gcnArchName}',
                      RuntimeWarning, stacklevel=3)
    return props


@lru_cache(maxsize=128)
def _prefill_config(rows, compute_units, shape=QWEN38):
    """Cache the physical tile configuration; numerical row policy is separate."""
    return select_prefill_config(rows, compute_units, shape)


def _compile_call(rows, config, x, packed_down, packed_up, partial, output, stream, shape=QWEN38, *, workspace=None):
    # compile() executes the call once. Use the full, initialized caller inputs
    # and return that first result without launching a second time.
    # One compiled entry submits all stages, including any Qwen4 tail group.
    if rows <= DECODE_MAX_ROWS:
        return flyc.compile(_decode_pair_launcher(rows, shape, x.device.index), x.view(-1), packed_down,
                            packed_up, partial, output.view(-1), stream)
    args = (x, packed_down, packed_up, partial, output)
    if shape == QWEN4:
        args += (workspace,)
    return flyc.compile(_prefill_pair_launcher(config, shape, x.device.index, _prefill_rows_key(rows, shape)), *args, rows, stream)


def gr_read(x, packed_down, packed_up, *, output=None):
    """Run BF16 GR read with shared packed weights and per-call intermediate storage.

    X is contiguous, 16-byte-aligned [T,10240] (Qwen3.8) or [T,8192]
    (Qwen4) on a ROCm device; weights come from
    prepare_weights(). T1..64 uses exact-row decode. Prefill starts at T65, with
    actual-row configuration selection and runtime rows. Configurations share
    compiled code across compatible row policies. Qwen4 prefill uses BF16 MFMA,
    ordered FP32 split-K and the original BF16 D/P boundaries.
    No input rows are padded or copied.
    Every nonempty call uses one compiled host entry. Qwen4 prefill launches
    Down, reduction/SiLU, then Up. A partial final 1024-row group can require
    an additional Down/reduction pair; the other model retains two kernels.
    The result is [T,2560] or [T,2048], respectively; if output is supplied, it is written and returned.

    Warm the needed shapes/configurations on each device before Graph capture.
    Only code is cached: each call owns its P and, by default, its Y. Graph replay
    reuses captured buffers; live-token counts do not change their row strides.
    The caller manages normal Torch stream dependencies for inputs and outputs.
    """
    if not isinstance(x, torch.Tensor) or x.ndim != 2:
        raise ValueError('input must be a BF16 tensor with shape [T,K]')
    shape = shape_from_width(x.shape[1])
    H, K, R = shape.h, shape.k, shape.r
    rows, device = x.shape[0], x.device
    if not x.is_cuda or torch.version.hip is None:
        raise ValueError('gr_read requires inputs on a ROCm device')
    _check_buffer(x, (rows, K), torch.bfloat16, device, 'input')
    for name, weight in (('packed_down', packed_down), ('packed_up', packed_up)):
        _check_buffer(weight, (K * R,), torch.bfloat16, device, name)
    if output is not None:
        _check_buffer(output, (rows, H), torch.bfloat16, device, 'output')
        if rows:
            # Shapes, BF16 dtype and contiguity are already checked. Read each
            # pointer once instead of repeatedly querying tensor sizes/strides.
            begin = output.data_ptr()
            end = begin + rows * H * 2
            for tensor, elements in ((x, rows * K), (packed_down, K * R), (packed_up, K * R)):
                address = tensor.data_ptr()
                if begin < address + elements * 2 and address < end:
                    raise ValueError('output must not overlap the input or packed weights')
    if torch.is_grad_enabled() and any(t.requires_grad for t in
            (x, packed_down, packed_up) + (() if output is None else (output,))):
        raise ValueError('gr_read is inference-only; use torch.no_grad() or inference_mode()')
    if rows == 0:
        return output if output is not None else torch.empty((0, H), dtype=x.dtype, device=device)
    if torch.cuda.current_device() != device.index:
        with torch.cuda.device(device):
            return gr_read(x, packed_down, packed_up, output=output)

    props = _device_properties(device)
    config = rows if rows <= DECODE_MAX_ROWS else _prefill_config(rows, props.multi_processor_count, shape)
    cache_config = config
    if shape == QWEN4 and 65 <= rows <= 128:
        # The small-row dispatcher contains all three numerical schedules.
        cache_config = ('qwen4_small_prefill', config[4], config[5])
    key = (device.index, props.gcnArchName, cache_config, shape)
    if rows > DECODE_MAX_ROWS and shape == QWEN4:
        key += (_prefill_rows_key(rows, shape),)
    dispatch = _compiled_calls.get(key)
    if dispatch is None and torch.cuda.is_current_stream_capturing():
        raise RuntimeError('gr_read must be warmed on this device before Graph capture')

    if output is None:
        output = torch.empty((rows, H), dtype=x.dtype, device=device)
    partial = torch.empty((decode_split_k(rows, shape) * rows * R,) if rows <= DECODE_MAX_ROWS else (rows, R),
                          dtype=torch.float32 if rows <= DECODE_MAX_ROWS else torch.bfloat16, device=device)
    workspace = None
    if rows > DECODE_MAX_ROWS and shape == QWEN4:
        from .config_r256 import workspace_elements
        workspace = torch.empty((workspace_elements(rows),), dtype=torch.float32, device=device)
    stream = torch.cuda.current_stream(device)
    if dispatch is None:
        with _compile_lock:
            dispatch = _compiled_calls.get(key)
            if dispatch is None:
                args = (rows, config, x, packed_down, packed_up, partial, output, stream, shape)
                dispatch = (_compile_call(*args, workspace=workspace) if workspace is not None
                            else _compile_call(*args))
                _compiled_calls[key] = dispatch
                return output
    if rows <= DECODE_MAX_ROWS:
        dispatch(x.view(-1), packed_down, packed_up, partial, output.view(-1), stream)
    elif workspace is not None:
        dispatch(x, packed_down, packed_up, partial, output, workspace, rows, stream)
    else:
        dispatch(x, packed_down, packed_up, partial, output, rows, stream)
    return output
