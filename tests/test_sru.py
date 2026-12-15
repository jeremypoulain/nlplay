import copy
import gc
import logging
import sys
import warnings
import weakref

import pytest
import torch
import torch.utils.cpp_extension
from torch.utils.cpp_extension import CUDA_HOME

from nlplay.models.pytorch.classifiers.sru import sru_functional as sf
from nlplay.models.pytorch.classifiers.sru.sru_functional import SRUCell
from nlplay.models.pytorch.classifiers.sru.sru_model import SRUClassifier
from nlplay.models.pytorch.classifiers.sru.srupp_model import (
    SRUpp,
    SRUppAttention,
    SRUppClassifier,
    SRUppProjectedLinear,
)
from nlplay.models.pytorch.utils import last_token_state

pytestmark = [
    pytest.mark.filterwarnings("ignore:Running SRU on CPU"),
    pytest.mark.filterwarnings("ignore:.*kernel for SRU CPU inference was not loaded"),
]

cuda_extension_unavailable = not torch.cuda.is_available() or CUDA_HOME is None


def sru_compute_inputs(
    bidirectional, custom, pad, dropout, k, has_skip_term, dtype, device="cpu", length=6, batch=3, d=4
):
    """Raw arguments for SRU_Compute_{CPU,GPU}.apply, in the order the functions take them."""
    g = torch.Generator().manual_seed(0)
    nb = 2 if bidirectional else 1

    def randn(*size):
        return torch.randn(*size, generator=g, dtype=dtype).to(device)

    u = randn(length, batch, nb * d * k)
    x = randn(length, batch, nb * d)
    weight_c = randn(length, batch, nb * d * 2) if custom else randn(2 * nb * d)
    bias = randn(2 * nb * d)
    c0 = randn(batch, nb * d)
    scale_x = torch.tensor(0.5, dtype=dtype, device=device) if has_skip_term else None
    mask_c = (torch.rand(batch, nb * d, generator=g) > 0.3).to(dtype).to(device) / 0.7 if dropout else None
    mask_pad = None
    if pad:
        mask_pad = torch.zeros(length, batch, dtype=torch.bool)
        mask_pad[-2:, 0] = True
        mask_pad[0, 2] = True
        mask_pad = mask_pad.to(device)
    return [u, x, weight_c, bias, c0, 1, d, bidirectional, has_skip_term, scale_x, mask_c, mask_pad]


SRU_KERNEL_CASES = [
    pytest.param(bidir, custom, pad, k, skip, id=f"{'bi' if bidir else 'uni'}-{'custom' if custom else 'shared'}"
                 f"-{'pad' if pad else 'nopad'}-k{k}-{'skip' if skip else 'noskip'}")
    for bidir in (False, True)
    for custom in (False, True)
    for pad in (False, True)
    for k, skip in ((3, True), (3, False), (4, True), (4, False))
]


@pytest.mark.native_build
@pytest.mark.filterwarnings("ignore:.*kernel for SRU CPU inference was not loaded")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("bidirectional,custom,pad,k,has_skip_term", SRU_KERNEL_CASES)
def test_sru_cpu_kernel_matches_python(monkeypatch, dtype, bidirectional, custom, pad, k, has_skip_term):
    kernel = sf._lazy_load_cpu_kernel()
    if not kernel:
        pytest.skip("SRU CPU kernel could not be compiled")
    args = sru_compute_inputs(bidirectional, custom, pad, False, k, has_skip_term, dtype)

    with torch.no_grad():
        monkeypatch.setattr(sf, "SRU_CPU_kernel", False)
        expected = sf.SRU_Compute_CPU.apply(*args)
        monkeypatch.setattr(sf, "SRU_CPU_kernel", kernel)
        actual = sf.SRU_Compute_CPU.apply(*args)

    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])


@pytest.mark.gpu
@pytest.mark.native_build
@pytest.mark.skipif(cuda_extension_unavailable, reason="CUDA toolkit and GPU required")
@pytest.mark.parametrize("dropout", [False, True])
@pytest.mark.parametrize("bidirectional,custom,pad,k,has_skip_term", SRU_KERNEL_CASES)
def test_sru_cuda_kernel_matches_python_autograd(bidirectional, custom, pad, dropout, k, has_skip_term):
    SRU_Compute_GPU = sf._lazy_load_cuda_kernel()
    cpu_args = sru_compute_inputs(bidirectional, custom, pad, dropout, k, has_skip_term, torch.double)
    cuda_args = sru_compute_inputs(
        bidirectional, custom, pad, dropout, k, has_skip_term, torch.double, device="cuda"
    )
    differentiable = range(5)  # u, x, weight_c, bias, c0
    for i in differentiable:
        cpu_args[i].requires_grad_(True)
        cuda_args[i].requires_grad_(True)

    cpu_h, cpu_c = sf.SRU_Compute_CPU.apply(*cpu_args)
    cuda_h, cuda_c = SRU_Compute_GPU.apply(*cuda_args)
    g = torch.Generator().manual_seed(1)
    grad_h = torch.randn(cpu_h.shape, generator=g, dtype=torch.double)
    grad_c = torch.randn(cpu_c.shape, generator=g, dtype=torch.double)
    torch.autograd.backward((cpu_h, cpu_c), (grad_h, grad_c))
    torch.autograd.backward((cuda_h, cuda_c), (grad_h.cuda(), grad_c.cuda()))

    torch.testing.assert_close(cuda_h.cpu(), cpu_h)
    torch.testing.assert_close(cuda_c.cpu(), cpu_c)
    for i in differentiable:
        cpu_grad = cpu_args[i].grad
        if cpu_grad is None:  # e.g. x does not reach the output when the skip term comes from U
            cpu_grad = torch.zeros_like(cpu_args[i])
        cuda_grad = cuda_args[i].grad if cuda_args[i].grad is not None else torch.zeros_like(cuda_args[i])
        torch.testing.assert_close(cuda_grad.cpu(), cpu_grad)


def _poison_cuda_new_empty(monkeypatch):
    """Fill every floating-point CUDA tensor allocated with new_empty while a kernel runs with NaN.

    SRU_Compute_GPU allocates its outputs and gradients with new_empty inside apply/backward, so poisoning the
    allocations themselves guarantees that a kernel leaving an element unwritten leaves NaN there for the
    finiteness assertion, whatever the caching allocator would have reused.
    """
    new_empty = torch.Tensor.new_empty

    def poisoned(self, *args, **kwargs):
        result = new_empty(self, *args, **kwargs)
        if result.device.type == "cuda" and result.dtype.is_floating_point:
            result.fill_(float("nan"))
        return result

    monkeypatch.setattr(torch.Tensor, "new_empty", poisoned)


def _run_cuda_compute(args, differentiable, grad_seed=1):
    SRU_Compute_GPU = sf._lazy_load_cuda_kernel()
    h, c = SRU_Compute_GPU.apply(*args)
    g = torch.Generator().manual_seed(grad_seed)
    grad_h = torch.randn(h.shape, generator=g).to(h)
    grad_c = torch.randn(c.shape, generator=g).to(c)
    torch.autograd.backward((h, c), (grad_h, grad_c))
    return h, c, [args[i].grad for i in differentiable]


@pytest.mark.gpu
@pytest.mark.native_build
@pytest.mark.skipif(cuda_extension_unavailable, reason="CUDA toolkit and GPU required")
@pytest.mark.parametrize("bidirectional,custom,pad,k,has_skip_term", SRU_KERNEL_CASES)
def test_sru_cuda_writes_every_output_of_padded_steps(
    monkeypatch, bidirectional, custom, pad, k, has_skip_term
):
    # The outputs and gradients are allocated uninitialized: the kernels must write the pad steps too
    args = sru_compute_inputs(bidirectional, custom, pad, True, k, has_skip_term, torch.float32, device="cuda")
    differentiable = range(5)
    for i in differentiable:
        args[i].requires_grad_(True)
    _poison_cuda_new_empty(monkeypatch)
    h, c, grads = _run_cuda_compute(args, differentiable)
    for t in (h, c, *[grad for grad in grads if grad is not None]):
        assert torch.isfinite(t).all()
    if pad:
        mask_pad = args[11]
        assert (h[mask_pad] == 0).all()
        assert (grads[0][mask_pad] == 0).all()  # grad_u


@pytest.mark.gpu
@pytest.mark.native_build
@pytest.mark.skipif(cuda_extension_unavailable, reason="CUDA toolkit and GPU required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bidirectional,custom,pad,k,has_skip_term", SRU_KERNEL_CASES)
def test_sru_cuda_reads_reduced_precision_u_like_its_float_cast(bidirectional, custom, pad, k, has_skip_term, dtype):
    # Under autocast U is float16 / bfloat16 and the weights float32: the kernel reads U as is, which must give the
    # results of casting U to float32 first, with the gradient of U rounded to its dtype
    differentiable = range(5)
    runs = []
    for cast in (False, True):
        args = sru_compute_inputs(bidirectional, custom, pad, True, k, has_skip_term, torch.float32, device="cuda")
        u_low = args[0].to(dtype)
        args[0] = u_low
        for i in differentiable:
            args[i].requires_grad_(True)
        compute_args = list(args)
        if cast:
            compute_args[0] = u_low.float()
        h, c, _ = _run_cuda_compute(compute_args, [])
        assert h.dtype == c.dtype == torch.float32
        runs.append((h, c, [args[i].grad for i in differentiable]))

    (h, c, grads), (cast_h, cast_c, cast_grads) = runs
    torch.testing.assert_close(h, cast_h, atol=0, rtol=0)
    torch.testing.assert_close(c, cast_c, atol=0, rtol=0)
    assert grads[0].dtype == dtype
    for grad, cast_grad in zip(grads, cast_grads, strict=True):
        if cast_grad is None:
            assert grad is None
        else:
            torch.testing.assert_close(grad, cast_grad, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.native_build
@pytest.mark.skipif(cuda_extension_unavailable, reason="CUDA toolkit and GPU required")
def test_sru_cuda_backward_uses_accumulation_precision_state():
    # With float16 weights the forward recurrence keeps c in float32, so backward must read that unrounded state:
    # c1 = sigmoid(2^-11) rounds to 0.5 in float16, but the second reset gate is sigmoid(8192 * c1 - 4096), which
    # is 0.731 from the unrounded c1 and 0.5 from the rounded one.
    SRU_Compute_GPU = sf._lazy_load_cuda_kernel()
    u = torch.tensor(
        [[[0.0, 2**-11, 0.0]], [[1.0, -10.0, 0.0]]],
        dtype=torch.float16, device="cuda", requires_grad=True,
    )
    x = torch.zeros(2, 1, 1, dtype=torch.float16, device="cuda")
    weight_c = torch.tensor([0.0, 8192.0], dtype=torch.float16, device="cuda")
    bias = torch.tensor([0.0, -4096.0], dtype=torch.float16, device="cuda")
    c0 = torch.tensor([[1.0]], dtype=torch.float16, device="cuda")
    h, _ = SRU_Compute_GPU.apply(u, x, weight_c, bias, c0, 0, 1, False, False, None, None, None)
    h.backward(torch.tensor([[[0.0]], [[1.0]]], dtype=torch.float16, device="cuda"))

    c1 = torch.sigmoid(torch.tensor(2**-11))
    c2 = (c1 - 1.0) * torch.sigmoid(torch.tensor(-10.0)) + 1.0
    reset_gate = torch.sigmoid(8192.0 * c1 - 4096.0)
    expected = c2 * reset_gate * (1.0 - reset_gate)
    # The gradient itself is returned in float16 (the dtype of U); allow its rounding, not the gate's.
    torch.testing.assert_close(u.grad[1, 0, 2].float().cpu(), expected, atol=1e-3, rtol=1e-3)


@pytest.mark.gpu
@pytest.mark.native_build
@pytest.mark.skipif(cuda_extension_unavailable, reason="CUDA toolkit and GPU required")
def test_sru_cuda_rejects_mixed_dtypes_other_than_autocast():
    args = sru_compute_inputs(False, False, False, False, 3, True, torch.float32, device="cuda")
    args[1] = args[1].half()  # x must have the dtype of the weights
    with pytest.raises(RuntimeError, match="SRU CUDA kernel"):
        sf._lazy_load_cuda_kernel().apply(*args)
    args = sru_compute_inputs(False, False, False, False, 3, True, torch.float64, device="cuda")
    args[0] = args[0].half()  # a reduced precision U needs float32 weights
    with pytest.raises(RuntimeError, match="SRU CUDA kernel"):
        sf._lazy_load_cuda_kernel().apply(*args)


@pytest.mark.parametrize(
    "platform,env_value,expected_name,expected_cflags,expected_ldflags,native_debug",
    [
        ("linux", None, "sru_cpu_impl", ['-O3', '-fopenmp'], ['-fopenmp'], False),
        ("linux", "1", "sru_cpu_impl_native", ['-O3', '-fopenmp', '-march=native'], ['-fopenmp'], False),
        ("linux", "0", "sru_cpu_impl", ['-O3', '-fopenmp'], ['-fopenmp'], False),
        ("win32", None, "sru_cpu_impl", ['/O2', '/openmp'], [], False),
        ("win32", "1", "sru_cpu_impl", ['/O2', '/openmp'], [], True),
        ("win32", "0", "sru_cpu_impl", ['/O2', '/openmp'], [], False),
    ],
)
def test_sru_cpu_kernel_flags_by_platform(
        monkeypatch, caplog, platform, env_value, expected_name, expected_cflags, expected_ldflags,
        native_debug):
    calls = []
    monkeypatch.setattr(torch.utils.cpp_extension, "load", lambda **kwargs: calls.append(kwargs) or "kernel")
    monkeypatch.setattr(sf, "SRU_CPU_kernel", None)
    monkeypatch.setattr(sys, "platform", platform)
    if env_value is None:
        monkeypatch.delenv("NLPLAY_SRU_NATIVE", raising=False)
    else:
        monkeypatch.setenv("NLPLAY_SRU_NATIVE", env_value)

    with caplog.at_level(logging.DEBUG, logger=sf.logger.name):
        assert sf._lazy_load_cpu_kernel() == "kernel"
    assert len(calls) == 1
    assert calls[0]["name"] == expected_name
    assert calls[0]["sources"][0].endswith("sru_cpu_impl.cpp")
    assert calls[0]["extra_cflags"] == expected_cflags
    assert calls[0]["extra_ldflags"] == expected_ldflags
    native_records = [
        record for record in caplog.records
        if record.name == sf.logger.name and record.levelno == logging.DEBUG
        and "-march=native" in record.getMessage()
    ]
    assert bool(native_records) == native_debug


@pytest.mark.gpu
@pytest.mark.native_build
@pytest.mark.skipif(cuda_extension_unavailable, reason="CUDA toolkit and GPU required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("bidirectional,custom,pad,k,has_skip_term", SRU_KERNEL_CASES)
def test_sru_cuda_inference_matches_autograd_forward(bidirectional, custom, pad, k, has_skip_term, dtype):
    SRU_Compute_GPU = sf._lazy_load_cuda_kernel()
    args = sru_compute_inputs(bidirectional, custom, pad, False, k, has_skip_term, dtype, device="cuda")
    expected_h, expected_c = SRU_Compute_GPU.apply(*args)
    h, c = SRU_Compute_GPU.inference(*args)

    torch.testing.assert_close(h, expected_h, atol=0, rtol=0)
    torch.testing.assert_close(c, expected_c, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.native_build
@pytest.mark.skipif(cuda_extension_unavailable, reason="CUDA toolkit and GPU required")
def test_sru_cell_uses_cuda_inference_only_without_grad(monkeypatch):
    SRU_Compute_GPU = sf._lazy_load_cuda_kernel()
    calls = []
    inference = SRU_Compute_GPU.inference
    monkeypatch.setattr(
        SRU_Compute_GPU, "inference", staticmethod(lambda *args: calls.append(1) or inference(*args))
    )
    cell = sf.SRUCell(8, 8, bidirectional=True).cuda()
    input_ = torch.randn(5, 3, 8, device="cuda")

    h, c = cell(input_)
    assert calls == [] and h.requires_grad  # parameters require grad: keep the history for backward
    with torch.no_grad():
        no_grad_h, no_grad_c = cell(input_)
    assert calls == [1]
    torch.testing.assert_close(no_grad_h, h.detach())
    torch.testing.assert_close(no_grad_c, c.detach())


def tokens(batch=4, seq_len=12, vocab=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, vocab, (batch, seq_len), generator=g)


def test_sru_cell_runs_on_cpu(monkeypatch):
    monkeypatch.setattr(sf, "SRU_CPU_kernel", False)
    torch.manual_seed(0)
    cell = sf.SRUCell(8, 8, dropout=0.2)
    x = torch.randn(5, 3, 8, requires_grad=True)
    h, c = cell(x)
    h.sum().backward()
    assert h.shape == (5, 3, 8) and c.shape == (3, 8)
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_cpu_dropout_matches_cuda_kernel_formula(monkeypatch):
    monkeypatch.setattr(sf, "SRU_CPU_kernel", False)
    # One step from c0 = 0: c = (1 - f) u0 and h = x + (c - x) * mask * r, as in sru_cuda_kernel.cu
    torch.manual_seed(0)
    d, batch = 4, 2
    u = torch.randn(1, batch, d * 3)
    x = torch.randn(1, batch, d)
    weight_c = torch.randn(2 * d)
    bias = torch.randn(2 * d)
    mask_c = torch.bernoulli(torch.full((batch, d), 0.5)) * 2
    h, _ = sf.SRU_Compute_CPU.apply(u, x, weight_c, bias, x.new_zeros(batch, d), 0, d, False, True, None, mask_c)

    uk = u.view(batch, d, 3)
    f = torch.sigmoid(uk[..., 1] + bias[:d])
    r = torch.sigmoid(uk[..., 2] + bias[d:])
    c = (1 - f) * uk[..., 0]
    expected = x[0] + (c - x[0]) * mask_c * r
    torch.testing.assert_close(h[0], expected)


def test_bidirectional_final_state_is_per_sample(monkeypatch):
    monkeypatch.setattr(sf, "SRU_CPU_kernel", False)
    # The final state of a sample must not depend on the other samples of the batch
    torch.manual_seed(0)
    cell = sf.SRUCell(6, 3, bidirectional=True)
    x = torch.randn(5, 4, 6)
    _, c = cell(x)
    for i in range(4):
        _, c_i = cell(x[:, i : i + 1])
        torch.testing.assert_close(c[i : i + 1], c_i)


@pytest.mark.gpu
@pytest.mark.native_build
@pytest.mark.skipif(cuda_extension_unavailable, reason="CUDA toolkit and GPU required")
@pytest.mark.parametrize(
    "input_size,hidden_size,bidirectional,use_tanh,has_skip_term",
    [
        (4, 4, False, False, True),
        (4, 3, True, True, True),
        (5, 3, False, True, False),
    ],
)
def test_sru_cuda_matches_cpu_forward_and_backward(
    input_size, hidden_size, bidirectional, use_tanh, has_skip_term
):
    assert sf._cuda_kernel_or_fallback() is not None  # compiled kernel, not the GPU Python-loop fallback
    torch.manual_seed(0)
    cpu_cell = sf.SRUCell(
        input_size,
        hidden_size,
        bidirectional=bidirectional,
        use_tanh=use_tanh,
        has_skip_term=has_skip_term,
    ).double()
    cuda_cell = copy.deepcopy(cpu_cell).cuda()
    output_size = hidden_size * (2 if bidirectional else 1)

    cpu_input = torch.randn(5, 2, input_size, dtype=torch.double, requires_grad=True)
    cuda_input = cpu_input.detach().cuda().requires_grad_(True)
    cpu_c0 = torch.randn(2, output_size, dtype=torch.double, requires_grad=True)
    cuda_c0 = cpu_c0.detach().cuda().requires_grad_(True)

    cpu_h, cpu_c = cpu_cell(cpu_input, cpu_c0)
    cuda_h, cuda_c = cuda_cell(cuda_input, cuda_c0)
    grad_h = torch.randn_like(cpu_h)
    grad_c = torch.randn_like(cpu_c)
    (cpu_h * grad_h).sum().add((cpu_c * grad_c).sum()).backward()
    (cuda_h * grad_h.cuda()).sum().add((cuda_c * grad_c.cuda()).sum()).backward()

    torch.testing.assert_close(cuda_h.cpu(), cpu_h)
    torch.testing.assert_close(cuda_c.cpu(), cpu_c)
    torch.testing.assert_close(cuda_input.grad.cpu(), cpu_input.grad)
    torch.testing.assert_close(cuda_c0.grad.cpu(), cpu_c0.grad)
    for cpu_parameter, cuda_parameter in zip(cpu_cell.parameters(), cuda_cell.parameters(), strict=True):
        torch.testing.assert_close(cuda_parameter.grad.cpu(), cpu_parameter.grad)


@pytest.mark.gpu
@pytest.mark.native_build
@pytest.mark.skipif(cuda_extension_unavailable, reason="CUDA toolkit and GPU required")
@pytest.mark.parametrize("bidirectional", [False, True])
def test_sru_cuda_launches_on_current_stream(bidirectional):
    assert sf._cuda_kernel_or_fallback() is not None  # compiled kernel, not the GPU Python-loop fallback
    # A CUDA graph only records work issued to the capturing stream: kernels launched on the
    # default stream would run once during capture and be missing from replay.
    torch.manual_seed(0)
    cell = sf.SRUCell(8, 8, bidirectional=bidirectional, use_tanh=True).cuda()
    static_input = torch.randn(5, 3, 8, device="cuda", requires_grad=True)

    def step():
        h, c = cell(static_input)
        (h.square().mean() + c.square().mean()).backward()
        return h, c

    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        step()  # warm-up: builds the extension and initializes autograd outside the capture
    torch.cuda.current_stream().wait_stream(side_stream)

    static_input.grad = None
    cell.zero_grad(set_to_none=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_h, graph_c = step()

    new_input = torch.randn_like(static_input)
    with torch.no_grad():
        static_input.copy_(new_input)
    graph.replay()
    torch.cuda.synchronize()
    replay_h, replay_c = graph_h.clone(), graph_c.clone()
    replay_grad = static_input.grad.clone()

    # a copy keeps the eager backward away from the captured autograd graph
    eager_cell = copy.deepcopy(cell)
    eager_input = new_input.clone().requires_grad_(True)
    eager_h, eager_c = eager_cell(eager_input)
    (eager_h.square().mean() + eager_c.square().mean()).backward()

    torch.testing.assert_close(replay_h, eager_h)
    torch.testing.assert_close(replay_c, eager_c)
    torch.testing.assert_close(replay_grad, eager_input.grad)


@pytest.mark.gpu
@pytest.mark.native_build
@pytest.mark.skipif(cuda_extension_unavailable, reason="CUDA toolkit and GPU required")
@pytest.mark.parametrize(
    "dtype,atol,rtol",
    [(torch.float16, 1e-2, 1e-2), (torch.bfloat16, 5e-2, 5e-2)],
)
@pytest.mark.parametrize("bidirectional", [False, True])
def test_sru_cuda_reduced_precision_matches_float(bidirectional, dtype, atol, rtol):
    assert sf._cuda_kernel_or_fallback() is not None  # compiled kernel, not the GPU Python-loop fallback
    torch.manual_seed(0)
    float_cell = sf.SRUCell(8, 8, bidirectional=bidirectional, use_tanh=True).cuda()
    low_cell = copy.deepcopy(float_cell).to(dtype)
    float_input = torch.randn(20, 3, 8, device="cuda", requires_grad=True)
    low_input = float_input.detach().to(dtype).requires_grad_(True)

    float_h, float_c = float_cell(float_input)
    low_h, low_c = low_cell(low_input)
    (float_h.square().mean() + float_c.square().mean()).backward()
    (low_h.float().square().mean() + low_c.float().square().mean()).backward()

    torch.testing.assert_close(low_h.float(), float_h, atol=atol, rtol=rtol)
    torch.testing.assert_close(low_c.float(), float_c, atol=atol, rtol=rtol)
    torch.testing.assert_close(low_input.grad.float(), float_input.grad, atol=atol / 10, rtol=2 * rtol)
    for float_parameter, low_parameter in zip(float_cell.parameters(), low_cell.parameters(), strict=True):
        torch.testing.assert_close(
            low_parameter.grad.float(), float_parameter.grad, atol=atol / 10, rtol=2 * rtol
        )


@pytest.mark.gpu
@pytest.mark.native_build
@pytest.mark.skipif(cuda_extension_unavailable, reason="CUDA toolkit and GPU required")
def test_sru_cuda_empty_batch():
    assert sf._cuda_kernel_or_fallback() is not None  # compiled kernel, not the GPU Python-loop fallback
    cell = sf.SRUCell(8, 8, bidirectional=True).cuda()
    input_ = torch.randn(5, 0, 8, device="cuda", requires_grad=True)
    h, c = cell(input_)
    (h.sum() + c.sum()).backward()
    assert h.shape == (5, 0, 16)
    assert c.shape == (0, 16)


def test_srupp_layer_layout():
    enc = SRUpp(16, 8, 4, num_layers=4, attention_every_n_layers=2)
    kinds = [type(cell.custom_m) for cell in enc.rnn_lst]
    assert kinds == [SRUppProjectedLinear, SRUppAttention, SRUppProjectedLinear, SRUppAttention]
    # First layer projects the skip term since 16 != 8
    assert [cell.num_matrices for cell in enc.rnn_lst] == [4, 3, 3, 3]


@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("pooling", ["mean", "max", "mean_max"])
def test_srupp_classifier_shapes_and_grads(monkeypatch, bidirectional, pooling):
    monkeypatch.setattr(sf, "SRU_CPU_kernel", False)
    torch.manual_seed(0)
    model = SRUppClassifier(3, 50, 16, hidden_size=8, proj_size=8, num_heads=2,
                            bidirectional=bidirectional, pooling=pooling)
    out = model(tokens())
    assert out.shape == (4, 3)
    out.sum().backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing


@pytest.mark.parametrize("grad_enabled", [True, False])
@pytest.mark.parametrize("side", ["pre", "post"])
def test_srupp_ignores_padding(monkeypatch, grad_enabled, side):
    monkeypatch.setattr(sf, "SRU_CPU_kernel", False)
    torch.manual_seed(0)
    model = SRUppClassifier(2, 50, 16, hidden_size=8, proj_size=8).eval()
    with torch.no_grad():
        for cell in model.encoder.rnn_lst:
            cell.custom_m.alpha.fill_(1.0)
    x = tokens()
    pad = torch.zeros(4, 7, dtype=torch.long)
    padded = torch.cat([pad, x], 1) if side == "pre" else torch.cat([x, pad], 1)
    # The C++ CPU kernel is stubbed out above: both grad modes run the Python loop here (native
    # inference is covered by the native_build kernel tests)
    with torch.set_grad_enabled(grad_enabled):
        torch.testing.assert_close(model(x), model(padded))


@pytest.mark.parametrize("side", ["pre", "post"])
def test_srupp_negative_padding_idx_ignores_padding(monkeypatch, side):
    monkeypatch.setattr(sf, "SRU_CPU_kernel", False)
    torch.manual_seed(0)
    # padding_idx=-1: nn.Embedding uses token 49 (vocabulary_size - 1) as the padding token
    model = SRUppClassifier(2, 50, 16, hidden_size=8, proj_size=8, padding_idx=-1).eval()
    assert model.embedding.padding_idx == 49
    x = tokens()
    pad = torch.full((4, 7), 49, dtype=torch.long)
    padded = torch.cat([pad, x], 1) if side == "pre" else torch.cat([x, pad], 1)
    with torch.no_grad():
        torch.testing.assert_close(model(x), model(padded))


def test_srupp_fully_padded_text_is_finite(monkeypatch):
    monkeypatch.setattr(sf, "SRU_CPU_kernel", False)
    model = SRUppClassifier(2, 50, 16, hidden_size=8, proj_size=8)
    x = tokens()
    x[1] = 0
    out = model(x)
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_srupp_invalid_arguments():
    with pytest.raises(ValueError):
        SRUppClassifier(2, 50, 16, pooling="last")
    with pytest.raises(ValueError):
        SRUppAttention(8, 24, 6, num_heads=4)
    with pytest.raises(ValueError, match="num_heads"):
        SRUppAttention(8, 24, 6, num_heads=0)
    with pytest.raises(ValueError, match="num_heads"):
        SRUpp(16, 8, 4, num_heads=0)
    with pytest.raises(ValueError, match="attention_every_n_layers"):
        SRUpp(16, 8, 4, attention_every_n_layers=0)
    with pytest.raises(ValueError, match="num_heads"):
        SRUppClassifier(2, 50, 16, num_heads=0)
    with pytest.raises(ValueError, match="attention_every_n_layers"):
        SRUppClassifier(2, 50, 16, attention_every_n_layers=0)


@pytest.mark.gpu
@pytest.mark.native_build
@pytest.mark.skipif(cuda_extension_unavailable, reason="CUDA toolkit and GPU required")
@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("attention_every_n_layers", [1, 2])
def test_srupp_cuda_matches_cpu(bidirectional, attention_every_n_layers):
    assert sf._cuda_kernel_or_fallback() is not None  # compiled kernel, not the GPU Python-loop fallback
    torch.manual_seed(0)
    cpu_model = SRUppClassifier(3, 50, 16, hidden_size=8, proj_size=4, num_layers=3, num_heads=2,
                                attention_every_n_layers=attention_every_n_layers,
                                bidirectional=bidirectional, dropout=0.0, attn_dropout=0.0).double()
    # alpha starts at 0, so perturb every parameter to make the attention contribute
    with torch.no_grad():
        for p in cpu_model.parameters():
            p.add_(0.1 * torch.randn_like(p))
    cuda_model = copy.deepcopy(cpu_model).cuda()

    x = tokens()
    x[0, 8:] = 0
    x[1, :5] = 0
    x[2] = 0
    y = torch.tensor([0, 1, 2, 1])

    # training mode goes through the autograd CUDA kernel
    cpu_out = cpu_model(x)
    cuda_out = cuda_model(x.cuda())
    torch.nn.functional.cross_entropy(cpu_out, y).backward()
    torch.nn.functional.cross_entropy(cuda_out, y.cuda()).backward()
    torch.testing.assert_close(cuda_out.cpu(), cpu_out)
    for (name, cpu_parameter), cuda_parameter in zip(cpu_model.named_parameters(),
                                                      cuda_model.parameters(), strict=True):
        assert (cpu_parameter.grad is None) == (cuda_parameter.grad is None), name
        if cpu_parameter.grad is not None:
            torch.testing.assert_close(cuda_parameter.grad.cpu(), cpu_parameter.grad, msg=name)

    # eval without grad goes through the CUDA inference kernel
    cpu_model.eval()
    cuda_model.eval()
    with torch.no_grad():
        torch.testing.assert_close(cuda_model(x.cuda()).cpu(), cpu_model(x))


def test_last_token_state():
    x = torch.arange(2 * 4 * 1, dtype=torch.float).view(2, 4, 1) + 1
    mask = torch.tensor([[True, True, False, False], [False, True, True, True]])
    assert last_token_state(x, mask).flatten().tolist() == [2.0, 8.0]
    assert last_token_state(x, torch.zeros_like(mask)).flatten().tolist() == [0.0, 0.0]


@pytest.mark.parametrize("side", ["pre", "post"])
def test_sru_classifier_ignores_padding(monkeypatch, side):
    monkeypatch.setattr(sf, "SRU_CPU_kernel", False)
    torch.manual_seed(0)
    model = SRUClassifier(3, 50, 16, hidden_size=8).eval()
    x = tokens()
    pad = torch.zeros(4, 7, dtype=torch.long)
    padded = torch.cat([pad, x], 1) if side == "pre" else torch.cat([x, pad], 1)
    with torch.no_grad():
        torch.testing.assert_close(model(x), model(padded))


@pytest.mark.parametrize("grad", [True, False])
def test_sru_cell_on_an_empty_sequence(grad):
    cell = SRUCell(4, 4)
    c0 = torch.randn(2, 4)
    with torch.set_grad_enabled(grad):
        h, c = cell(torch.zeros(0, 2, 4), c0)
    assert h.shape == (0, 2, 4)
    assert torch.equal(c, c0)


def test_sru_rejects_activations_the_cuda_kernel_lacks():
    cell = SRUCell(4, 4)
    cell.activation_type = 2
    with pytest.raises(ValueError, match="activation_type"):
        cell(torch.zeros(3, 2, 4))


def test_sru_cuda_kernel_build_failure_is_actionable(monkeypatch):
    monkeypatch.setattr(sf, "SRU_GPU_kernel", None)
    monkeypatch.setitem(sys.modules, "nlplay.models.pytorch.classifiers.sru.cuda_functional", None)
    with pytest.raises(RuntimeError, match="nvcc") as raised:
        sf._lazy_load_cuda_kernel()
    # The root cause, e.g. ninja missing from the PATH, is part of the message and not only of the chain
    assert "Cause: ModuleNotFoundError" in str(raised.value)


def test_sru_cuda_fallback_logs_once_and_caches_the_build_failure(monkeypatch, caplog):
    monkeypatch.delenv("NLPLAY_SRU_PYTHON", raising=False)
    monkeypatch.setattr(sf, "SRU_GPU_kernel", None)
    monkeypatch.setattr(sf, "_cuda_kernel_error_message", None)
    monkeypatch.setitem(sys.modules, "nlplay.models.pytorch.classifiers.sru.cuda_functional", None)
    # Logged, not warned: with warnings as errors the first call must still return None and reach the loop
    with caplog.at_level(logging.WARNING, logger=sf.__name__):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert sf._cuda_kernel_or_fallback() is None
    assert "falls back to its pure-PyTorch recurrence" in caplog.text
    # The failed build is neither retried nor reported again
    monkeypatch.setattr(sf, "_lazy_load_cuda_kernel", lambda: pytest.fail("the build was retried"))
    caplog.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert sf._cuda_kernel_or_fallback() is None
    assert "falls back to its pure-PyTorch recurrence" not in caplog.text


def test_sru_cuda_fallback_does_not_retain_the_build_exception(monkeypatch):
    # Only the diagnostic string may be kept: retaining the exception would retain its traceback, and with it
    # the calling frame (the cell, its input and projected tensors) for the lifetime of the process.
    monkeypatch.delenv("NLPLAY_SRU_PYTHON", raising=False)
    monkeypatch.setattr(sf, "_cuda_kernel_error_message", None)

    class Payload:
        pass

    retained = {}

    def failing_loader():
        payload = Payload()
        retained["payload"] = weakref.ref(payload)
        raise RuntimeError("boom")

    monkeypatch.setattr(sf, "_lazy_load_cuda_kernel", failing_loader)
    # Discard the log record as a regular handler does: pytest's own capture would keep its records (and any
    # object passed as an argument) alive for the duration of the test, whatever the module stores.
    messages = []
    monkeypatch.setattr(
        sf.logger, "warning", lambda fmt, *args: messages.append(fmt % args if args else fmt)
    )
    assert sf._cuda_kernel_or_fallback() is None
    assert isinstance(sf._cuda_kernel_error_message, str)
    gc.collect()
    assert retained["payload"]() is None


def test_sru_cuda_fallback_can_be_forced(monkeypatch):
    monkeypatch.setenv("NLPLAY_SRU_PYTHON", "1")
    monkeypatch.setattr(sf, "_lazy_load_cuda_kernel", lambda: pytest.fail("the kernel was loaded"))
    assert sf._cuda_kernel_or_fallback() is None


def test_sru_python_path_never_runs_the_cpu_kernel_on_another_device(monkeypatch):
    # The C++ kernel reads host memory: tensors of another device (meta here, CUDA in the fallback) take the loop
    monkeypatch.setattr(sf, "_lazy_load_cpu_kernel", lambda: pytest.fail("the CPU kernel was used"))
    args = sru_compute_inputs(True, False, True, False, 3, True, torch.float32, device="meta")
    with torch.no_grad():
        h, c = sf.SRU_Compute_CPU.apply(*args)
    assert h.shape == (6, 3, 8) and c.shape == (3, 8)


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("k", [3, 4])
def test_sru_python_path_ignores_nonfinite_padded_inputs(monkeypatch, custom, k):
    # A padded projection may be non-finite: it must reach neither the carried state nor the gradients.
    # The zero run is the same inputs with the padded positions zeroed, so both must agree everywhere.
    monkeypatch.setattr(sf, "SRU_CPU_kernel", False)
    runs = []
    for padded_value in (float("nan"), 0.0):
        args = sru_compute_inputs(False, custom, True, False, k, True, torch.float32)
        mask_pad = args[11]
        args[0][mask_pad] = padded_value  # U
        args[1][mask_pad] = padded_value  # x, the skip term when k == 3
        if custom:
            args[2][mask_pad] = padded_value
        for i in range(5):
            args[i].requires_grad_(True)
        h, c = sf.SRU_Compute_CPU.apply(*args)
        assert torch.isfinite(h).all() and torch.isfinite(c).all()
        assert (h[mask_pad] == 0).all()
        torch.autograd.backward((h, c), (torch.ones_like(h), torch.ones_like(c)))
        grads = [
            args[i].grad if args[i].grad is not None else torch.zeros_like(args[i]) for i in range(5)
        ]
        assert all(torch.isfinite(grad).all() for grad in grads)
        runs.append((h.detach(), c.detach(), grads))

    (h, c, grads), (expected_h, expected_c, expected_grads) = runs
    torch.testing.assert_close(h, expected_h)
    torch.testing.assert_close(c, expected_c)
    for grad, expected_grad in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(grad, expected_grad)
    assert (grads[0][args[11]] == 0).all()  # no gradient flows into the padded projections


def test_sru_cpu_dispatch_uses_python_loop_for_a_cell_dropout_mask(monkeypatch):
    # A training-mode cell creates mask_c even under no_grad; the native CPU kernel takes no such mask, so the
    # dispatch must take the Python loop (which applies it) instead of asserting or dropping the dropout.
    class FailingKernel:
        def cpu_forward(self, *args):
            raise AssertionError("the native CPU kernel was called with a dropout mask")

        def cpu_bi_forward(self, *args):
            raise AssertionError("the native CPU kernel was called with a dropout mask")

    monkeypatch.setattr(sf, "SRU_CPU_kernel", FailingKernel())
    args = sru_compute_inputs(False, False, False, True, 3, True, torch.float32)
    assert args[10] is not None  # mask_c
    with torch.no_grad():
        h, c = sf.SRU_Compute_CPU.apply(*args)
    assert torch.isfinite(h).all() and torch.isfinite(c).all()


@pytest.mark.parametrize("shape", [(1, 3), (6, 2), (6, 3, 1)])
def test_sru_python_path_rejects_a_mask_pad_of_the_wrong_shape(monkeypatch, shape):
    monkeypatch.setattr(sf, "SRU_CPU_kernel", False)
    args = sru_compute_inputs(False, False, True, False, 3, True, torch.float32)
    args[11] = torch.zeros(shape, dtype=torch.bool)
    with pytest.raises(ValueError, match="mask_pad must have shape"):
        sf.SRU_Compute_CPU.apply(*args)


@pytest.mark.parametrize("native", [False, pytest.param(True, marks=pytest.mark.native_build)])
def test_single_step_accepts_a_batch_shaped_mask_pad(monkeypatch, native):
    if not native:
        monkeypatch.setattr(sf, "SRU_CPU_kernel", False)
    args = sru_compute_inputs(False, False, True, False, 3, True, torch.float64, length=1)
    args[11] = torch.tensor([[False, True, False]])
    with torch.no_grad():
        h_seq, _ = sf.SRU_Compute_CPU.apply(*args)
        step_args = list(args)
        step_args[0], step_args[1], step_args[11] = args[0][0], args[1][0], args[11][0]
        h_step, _ = sf.SRU_Compute_CPU.apply(*step_args)
    torch.testing.assert_close(h_step, h_seq[0])


def test_sru_python_path_returns_a_2d_state_for_a_single_step(monkeypatch):
    monkeypatch.setattr(sf, "SRU_CPU_kernel", False)
    args = sru_compute_inputs(False, False, False, False, 3, True, torch.float64, length=1)
    h_seq, c_seq = sf.SRU_Compute_CPU.apply(*args)
    step_args = list(args)
    step_args[0], step_args[1] = args[0][0], args[1][0]
    h_step, c_step = sf.SRU_Compute_CPU.apply(*step_args)
    assert h_step.shape == (3, 4)
    torch.testing.assert_close(h_step, h_seq[0])
    torch.testing.assert_close(c_step, c_seq)


@pytest.mark.native_build
@pytest.mark.filterwarnings("ignore:.*kernel for SRU CPU inference was not loaded")
def test_sru_cpu_kernel_returns_a_2d_state_for_a_single_step(monkeypatch):
    kernel = sf._lazy_load_cpu_kernel()
    if not kernel:
        pytest.skip("SRU CPU kernel could not be compiled")
    args = sru_compute_inputs(False, False, False, False, 3, True, torch.float64, length=1)
    step_args = list(args)
    step_args[0], step_args[1] = args[0][0], args[1][0]
    with torch.no_grad():
        monkeypatch.setattr(sf, "SRU_CPU_kernel", False)
        expected_h, expected_c = sf.SRU_Compute_CPU.apply(*step_args)
        monkeypatch.setattr(sf, "SRU_CPU_kernel", kernel)
        actual_h, actual_c = sf.SRU_Compute_CPU.apply(*step_args)
        seq_h, seq_c = sf.SRU_Compute_CPU.apply(*args)
    assert actual_h.shape == (3, 4)  # 2-D input: no length axis, as the Python path
    assert seq_h.shape == (1, 3, 4)  # explicitly 3-D one-step input keeps it
    torch.testing.assert_close(actual_h, expected_h)
    torch.testing.assert_close(actual_c, expected_c)
    torch.testing.assert_close(seq_h[0], expected_h)
    torch.testing.assert_close(seq_c, expected_c)


@pytest.mark.native_build
def test_sru_cpu_kernel_rejects_a_mask_pad_of_the_wrong_shape():
    kernel = sf._lazy_load_cpu_kernel()
    if not kernel:
        pytest.skip("SRU CPU kernel could not be compiled")
    length, batch, d, k = 3, 2, 4, 3
    u = torch.randn(length, batch, d * k)
    x = torch.randn(length, batch, d)
    weight_c = torch.randn(2 * d)
    bias = torch.randn(2 * d)
    c_init = torch.zeros(batch, d)
    short_mask = torch.zeros(1, batch, dtype=torch.bool)
    with pytest.raises(RuntimeError, match="mask_pad"):
        kernel.cpu_forward(
            u, x, weight_c, bias, c_init, short_mask, length, batch, d, k, 0, True, 1.0, False
        )


@pytest.mark.parametrize("bidirectional", [False, True])
def test_sru_python_path_empty_batch(monkeypatch, bidirectional):
    monkeypatch.setattr(sf, "SRU_CPU_kernel", False)
    args = sru_compute_inputs(bidirectional, False, False, False, 3, True, torch.float64, length=5, batch=0)
    with torch.no_grad():
        h, c = sf.SRU_Compute_CPU.apply(*args)
    width = 8 if bidirectional else 4
    assert h.shape == (5, 0, width)
    assert c.shape == (0, width)


@pytest.mark.gpu
@pytest.mark.native_build
@pytest.mark.skipif(cuda_extension_unavailable, reason="CUDA toolkit and GPU required")
@pytest.mark.parametrize("model_cls", [SRUClassifier, SRUppClassifier])
def test_sru_cuda_fallback_matches_the_kernel(monkeypatch, model_cls):
    torch.manual_seed(0)
    model = model_cls(2, 50, 16, hidden_size=16, num_layers=2).cuda().double()
    x = torch.randint(1, 50, (4, 12), device="cuda")
    x[0, 9:] = 0  # padding

    def run():
        torch.manual_seed(1)  # same dropout masks in both runs
        model.zero_grad()
        logits = model(x)
        logits.sum().backward()
        return logits.detach(), [p.grad.clone() for p in model.parameters() if p.grad is not None]

    monkeypatch.delenv("NLPLAY_SRU_PYTHON", raising=False)
    monkeypatch.setattr(sf, "_cuda_kernel_error_message", None)
    # Require a real native load: a failed build must fail here, not silently compare fallback with itself
    assert sf._lazy_load_cuda_kernel() is not None
    assert sf._cuda_kernel_or_fallback() is not None
    kernel_logits, kernel_grads = run()
    monkeypatch.setenv("NLPLAY_SRU_PYTHON", "1")
    assert sf._cuda_kernel_or_fallback() is None
    fallback_logits, fallback_grads = run()
    torch.testing.assert_close(fallback_logits, kernel_logits)
    assert len(fallback_grads) == len(kernel_grads)
    for fallback_grad, kernel_grad in zip(fallback_grads, kernel_grads, strict=True):
        torch.testing.assert_close(fallback_grad, kernel_grad)


@pytest.mark.gpu
@pytest.mark.native_build
@pytest.mark.skipif(cuda_extension_unavailable, reason="CUDA toolkit and GPU required")
@pytest.mark.parametrize("model_cls", [SRUClassifier, SRUppClassifier])
def test_sru_trains_under_autocast(model_cls):
    assert sf._cuda_kernel_or_fallback() is not None  # compiled kernel, not the GPU Python-loop fallback
    # bfloat16 on GPUs that support it, float16 otherwise (e.g. Pascal): the recurrence runs in float32
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    torch.manual_seed(0)
    model = model_cls(2, 50, 16, hidden_size=16, num_layers=2).cuda()
    x = torch.randint(1, 50, (4, 12), device="cuda")
    x[0, 8:] = 0
    with torch.no_grad():  # eval mode: no dropout, the outputs are comparable
        reference = model.eval()(x).float()
        with torch.autocast("cuda", dtype=dtype):
            out = model(x).float()
    torch.testing.assert_close(out, reference, atol=5e-2, rtol=5e-2)
    with torch.autocast("cuda", dtype=dtype):
        loss = model.train()(x).float().logsumexp(dim=1).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
