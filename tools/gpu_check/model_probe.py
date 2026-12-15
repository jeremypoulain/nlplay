"""
Measurements on the GPU that no training script makes, for the report of run_gpu_checks.sh --extras:

- the SRU / SRU++ CUDA kernel against their pure-PyTorch fallback (NLPLAY_SRU_PYTHON=1), which the
  docs describe as "much slower";
- whether torch.compile works on the models (nlplay does not use it yet: this informs a later opt-in),
  and what it gains;
- a training step under each mixed-precision dtype, checking the loss stays finite;
- whether SRU++ attention (scaled_dot_product_attention) gives the same output twice in float32, and how far
  the default kernel is from the reference "math" one: another project found the default SDPA kernel
  non-deterministic in float32 on an RTX 5080 (up to 1.8e-2 between calls), which the math kernel fixed.

Random token ids, no download. Prints one JSON object per measurement and never stops at a failure.
"""
import json
import os
import sys
import time

import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from nlplay.models.pytorch.classifiers.dan import DAN3L
from nlplay.models.pytorch.classifiers.mingru import MinGRUClassifier
from nlplay.models.pytorch.classifiers.sru.sru_model import SRUClassifier
from nlplay.models.pytorch.classifiers.sru.srupp_model import SRUppClassifier

VOCAB, BATCH, SEQ, STEPS = 20000, 32, 400, 20
MODELS = {
    "DAN3L": lambda: DAN3L(num_classes=2, vocabulary_size=VOCAB, embedding_size=100),
    "MinGRU": lambda: MinGRUClassifier(num_classes=2, vocabulary_size=VOCAB, embedding_size=100),
    "SRU": lambda: SRUClassifier(num_classes=2, vocabulary_size=VOCAB, embedding_size=100),
    "SRU++": lambda: SRUppClassifier(num_classes=2, vocabulary_size=VOCAB, embedding_size=100),
}


def report(**fields):
    print(json.dumps(fields), flush=True)


def step_time(model, dtype=None, steps=STEPS):
    """Mean seconds of a forward and backward pass, after two warm-up steps; and the last loss."""
    model = model.cuda().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    x = torch.randint(1, VOCAB, (BATCH, SEQ), device="cuda")
    y = torch.randint(0, 2, (BATCH,), device="cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=dtype is torch.float16)
    loss = None
    for i in range(steps + 2):
        if i == 2:
            torch.cuda.synchronize()
            start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype or torch.float32, enabled=dtype is not None):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / steps, loss.item()


def measure(name, label, make, **kwargs):
    try:
        torch.manual_seed(0)
        seconds, loss = step_time(make(), **kwargs)
        report(model=name, case=label, ms_per_step=round(seconds * 1000, 2), loss=round(loss, 4),
               finite=bool(torch.isfinite(torch.tensor(loss))))
    except Exception as error:  # the report records every failure, the probe goes on
        report(model=name, case=label, error=f"{type(error).__name__}: {error}"[:500])


def sdpa_determinism():
    """SRU++ in eval mode on the same batch: run-to-run spread with the default SDPA kernel, and its distance
    to the math kernel."""
    try:
        torch.manual_seed(0)
        model = SRUppClassifier(num_classes=2, vocabulary_size=VOCAB, embedding_size=100).cuda().eval()
        x = torch.randint(1, VOCAB, (BATCH, SEQ), device="cuda")
        with torch.no_grad():
            runs = [model(x) for _ in range(5)]
            with sdpa_kernel(SDPBackend.MATH):
                reference = model(x)
        spread = max((run - runs[0]).abs().max().item() for run in runs[1:])
        report(model="SRU++", case="SDPA determinism float32",
               default_kernel_max_spread=spread, default_vs_math_max_diff=(runs[0] - reference).abs().max().item())
    except Exception as error:  # the report records every failure, the probe goes on
        report(model="SRU++", case="SDPA determinism float32", error=f"{type(error).__name__}: {error}"[:500])


def main():
    if not torch.cuda.is_available():
        sys.exit("needs a CUDA GPU")
    report(device=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
           torch=torch.__version__, cuda=torch.version.cuda)
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    for name, make in MODELS.items():
        measure(name, "float32", make)
        measure(name, "fp16", make, dtype=torch.float16)
        if bf16:
            measure(name, "bf16", make, dtype=torch.bfloat16)
        measure(name, "torch.compile float32", lambda make=make: torch.compile(make()))
    sdpa_determinism()
    # The SRU kernels against the fallback recurrence, read from the environment at each call
    for name in ("SRU", "SRU++"):
        os.environ["NLPLAY_SRU_PYTHON"] = "1"
        measure(name, "pure-PyTorch fallback float32", MODELS[name], steps=5)
        del os.environ["NLPLAY_SRU_PYTHON"]


if __name__ == "__main__":
    main()
