#!/usr/bin/env bash
# Checks of nlplay on a recent GPU (Ampere, Ada, Hopper, Blackwell), meant for a rented machine that is
# destroyed afterwards. Runs the GPU and native-build tests, the full suite, a mixed-precision comparison and
# (unless --quick) a few reference training scripts, then writes a report archive to fetch.
#
# Run it on the machine, inside tmux, from any folder (see tools/gpu_check/README.md):
#   bash run_gpu_checks.sh --ref v0.1.1                 # tests and scripts of a tag, library installed from it
#   bash run_gpu_checks.sh --ref v0.1.1 --release 0.1.1 # library from PyPI, tests and scripts of the tag
#   bash run_gpu_checks.sh --ref <commit> --quick       # tests and the mixed-precision comparison only
#   bash run_gpu_checks.sh --ref v0.1.1 --extras        # also the checks of section 'Extras' in the README
#   bash run_gpu_checks.sh --repo ~/nlplay.bundle --ref <branch>  # unpushed work, sent as a git bundle
# Options: --torch-index cu130 (PyTorch wheel index; cu130 is what a plain pip install gives on Turing and
#          newer, it needs a CUDA 13 devel image for the kernel build; cu128 with a CUDA 12.8 image), --torch 2.14.0,
#          --python 3.12, --report-dir DIR.
#
# Nothing secret is needed or used: the repository is public, the datasets and models are downloaded
# anonymously, and no token or credential must be put on the machine.
set -uo pipefail

REF="master"
RELEASE=""
TORCH_INDEX="cu130"
TORCH_VERSION="2.14.0"
PYTHON_VERSION="3.12"
QUICK=0
EXTRAS=0
REPORT_DIR="$HOME/nlplay-gpu-report-$(date +%Y%m%d_%H%M%S)"
REPO_URL="https://github.com/jeremypoulain/nlplay.git"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

while [ $# -gt 0 ]; do
    case "$1" in
        --ref) REF="$2"; shift 2 ;;
        --repo) REPO_URL="$2"; shift 2 ;;
        --release) RELEASE="$2"; shift 2 ;;
        --torch-index) TORCH_INDEX="$2"; shift 2 ;;
        --torch) TORCH_VERSION="$2"; shift 2 ;;
        --python) PYTHON_VERSION="$2"; shift 2 ;;
        --quick) QUICK=1; shift ;;
        --extras) EXTRAS=1; shift ;;
        --report-dir) REPORT_DIR="$2"; shift 2 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "$REPORT_DIR"
SUMMARY="$REPORT_DIR/summary.md"
WORK="$HOME/nlplay-gpu-check"
SRC="$WORK/nlplay"
VENV="$WORK/venv"
OVERALL=0

# Runs one named step, logs its output and records its exit code and duration in the summary; a failed
# step does not stop the later ones, so one report shows everything.
step() {
    local name="$1"; shift
    local log="$REPORT_DIR/$name.log"
    local start end rc
    echo "=== $name" | tee -a "$REPORT_DIR/progress.log"
    start=$(date +%s)
    "$@" > "$log" 2>&1
    rc=$?
    end=$(date +%s)
    [ $rc -ne 0 ] && OVERALL=1
    printf '| %s | %s | %ss | %s |\n' "$name" "$([ $rc -eq 0 ] && echo ok || echo "FAILED ($rc)")" \
        "$((end - start))" "$(tail -n 1 "$log" | tr '|' '/' | cut -c1-120)" >> "$SUMMARY"
    return 0
}

{
    echo "# nlplay GPU checks"
    echo
    echo "- Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "- Ref: $REF, library: ${RELEASE:+nlplay-ml==$RELEASE from PyPI}${RELEASE:-installed from the ref}"
    echo "- PyTorch: $TORCH_VERSION from $TORCH_INDEX, Python $PYTHON_VERSION, quick: $QUICK, extras: $EXTRAS"
    echo
    echo "| Step | Result | Time | Last line |"
    echo "|---|---|---|---|"
} > "$SUMMARY"

machine_info() {
    nvidia-smi
    # A host can cap the GPU's power below its default limit, which makes it slower than its model (an RTX 4090
    # capped at 330 W of 450 W in another project). The timings of this report then understate the GPU, the
    # tests are unaffected: a cap is recorded, and this step fails below 90 % of the default.
    nvidia-smi --query-gpu=power.limit,power.default_limit,power.max_limit,clocks.max.sm,clocks.sm,pcie.link.gen.current,pcie.link.width.current --format=csv
    local limit default
    limit=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -n 1 | cut -d. -f1)
    default=$(nvidia-smi --query-gpu=power.default_limit --format=csv,noheader,nounits | head -n 1 | cut -d. -f1)
    if [ -n "$limit" ] && [ -n "$default" ] && [ "$limit" -lt "$default" ]; then
        echo "POWER CAPPED: limit ${limit} W below the default ${default} W, timings understate this GPU"
        [ $((limit * 10)) -lt $((default * 9)) ] && machine_power_capped=1
    fi
    nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv
    command -v nvcc && nvcc --version || echo "nvcc not found: the SRU CUDA kernel cannot be built (use a -devel image)"
    nproc; free -h; df -h "$HOME"
    lscpu | grep -E "Model name|^CPU\(s\)|MHz" || true
    # Host CPUs can be several times slower than a desktop one (3 to 4.5x in another project), which slows
    # the CPU-bound parts (tokenization, scikit-learn) of the timings: compare with the same line run locally.
    python3 -c "import time; t=time.time(); sum(i*i for i in range(30_000_000)); print('cpu speed test', round(time.time()-t, 1), 's')"
    uname -a; cat /etc/os-release
    [ -z "${machine_power_capped:-}" ]
}

# Power, use, clocks and throttle reasons every 2 s for the whole run, to see the power actually drawn under
# load (a cap below the default shows here as a median at the limit) and whether the GPU was throttled
start_power_log() {
    nvidia-smi --query-gpu=timestamp,power.draw,power.limit,utilization.gpu,clocks.sm,temperature.gpu,clocks_throttle_reasons.active \
        --format=csv -l 2 >> "$REPORT_DIR/gpu_power.csv" 2>/dev/null &
    POWER_LOG_PID=$!
}

power_summary() {
    # Median power while the GPU is more than 80 % busy
    python3 - "$REPORT_DIR/gpu_power.csv" <<'PYEOF'
import csv, statistics, sys
rows = [r for r in csv.reader(open(sys.argv[1])) if r and not r[0].startswith("timestamp")]
busy = []
for r in rows:
    try:
        draw, limit, util = float(r[1].split()[0]), float(r[2].split()[0]), float(r[3].split()[0])
    except (ValueError, IndexError):
        continue
    if util > 80:
        busy.append((draw, limit))
if busy:
    print(f"- GPU power under load (>80 % busy, {len(busy)} samples): median {statistics.median(d for d, _ in busy):.0f} W, limit {busy[0][1]:.0f} W")
else:
    print("- GPU power under load: no sample above 80 % use")
PYEOF
}

# A subshell, so that set -e stops the installation at its first error without leaking into the steps
install() (
    set -e
    export PATH="$HOME/.local/bin:$PATH"
    # Ubuntu 24.04 refuses pip installs outside a virtual environment (PEP 668); on a throwaway machine,
    # installing uv for the user is harmless
    command -v uv >/dev/null || python3 -m pip install --user --break-system-packages uv
    rm -rf "$WORK"; mkdir -p "$WORK"
    git clone --quiet "$REPO_URL" "$SRC"
    git -C "$SRC" checkout --quiet "$REF"
    git -C "$SRC" log -1 --format='%H %s'
    uv venv --quiet -p "$PYTHON_VERSION" "$VENV"
    uv pip install --quiet -p "$VENV/bin/python" "torch==$TORCH_VERSION" \
        --index-url "https://download.pytorch.org/whl/$TORCH_INDEX"
    if [ -n "$RELEASE" ]; then
        # The released wheel, with the test tools of the dev extra; torch stays the one installed above
        uv pip install --quiet -p "$VENV/bin/python" "nlplay-ml[hf,tuning,sru]==$RELEASE" \
            "pytest>=8.0" "pytest-xdist>=3.5"
    else
        uv pip install --quiet -p "$VENV/bin/python" -e "$SRC[dev,hf,tuning,sru]"
    fi
    "$VENV/bin/python" -c "import nlplay, torch; print('nlplay', nlplay.__version__, nlplay.__file__); print('torch', torch.__version__, torch.version.cuda)"
)

torch_info() {
    "$VENV/bin/python" - <<'EOF'
import torch
assert torch.cuda.is_available(), "CUDA is not available to PyTorch"
cap = torch.cuda.get_device_capability()
arch = f"sm_{cap[0]}{cap[1]}"
print("device", torch.cuda.get_device_name(), "capability", cap, "arch list", torch.cuda.get_arch_list())
print("bf16 native", torch.cuda.is_bf16_supported(including_emulation=False))
# Kernels built for sm_XY run on any later GPU of the same major version (sm_60 on a GTX 1080, sm_61), and
# PTX (compute_XY) is compiled at load time for any later GPU
def usable(entry):
    kind, _, digits = entry.partition("_")
    major, minor = int(digits[:-1]), int(digits[-1])
    if kind == "sm":
        return major == cap[0] and minor <= cap[1]
    return (major, minor) <= cap
assert any(usable(entry) for entry in torch.cuda.get_arch_list()), \
    f"this PyTorch build has no kernels for {arch}: pick a newer --torch-index"
# TF32 and bf16 matrix products agree with float32 within their precision
a, b = torch.randn(2048, 2048, device="cuda"), torch.randn(2048, 2048, device="cuda")
exact = a @ b
torch.backends.cuda.matmul.allow_tf32 = True
print("tf32 max rel err", ((a @ b - exact).abs().max() / exact.abs().max()).item())
print("bf16 max rel err", ((a.bfloat16() @ b.bfloat16()).float() - exact).abs().max().item() / exact.abs().max().item())
EOF
}

# Tests run from the checkout with the pytest executable, not python -m pytest, so that in --release mode
# the installed package is imported, not the checkout's nlplay folder.
run_pytest() {
    local name="$1"; shift
    (cd "$SRC" && "$VENV/bin/pytest" -q -rfEs -p no:cacheprovider --junitxml="$REPORT_DIR/$name.xml" "$@")
}

check_import_source() {
    # In --release mode the tests must exercise the installed wheel
    (cd "$SRC/tests" && "$VENV/bin/python" -c "import nlplay; print(nlplay.__file__)")
    if [ -n "$RELEASE" ]; then
        (cd "$SRC/tests" && "$VENV/bin/python" -c "import nlplay, sys; sys.exit('site-packages' not in nlplay.__file__)")
    fi
}

# Mixed precision on real data: the same models with float32, auto (bf16 on Ampere and newer) and fp16.
# Accuracy should match float32 within about a point, with a speed-up from the Tensor Cores.
amp_run() {
    local mode="$1" out results
    out="$REPORT_DIR/amp_$mode.out"
    (cd "$SRC" && "$VENV/bin/python" scripts/benchmark_script.py --models QRNN MinGRU SRU SRU++ \
        --tokenizers word-20k --seeds 0 --epochs 2 --mixed-precision "$mode") 2>&1 | tee "$out"
    [ "${PIPESTATUS[0]}" -eq 0 ] || return 1
    # The script prints its own results folder; other folders (ettin, optuna) sit next to it
    results=$(sed -n 's/.*Results in //p' "$out" | tail -n 1)
    [ -f "$results/results.csv" ] || { echo "no results.csv in '$results'"; return 1; }
    cp "$results/results.csv" "$REPORT_DIR/amp_$mode.csv"
    tail -n 20 "$REPORT_DIR/amp_$mode.csv"
}

# Compile-only check of the SRU CUDA kernel for every architecture nlplay should support, from this one machine:
# a build error on an architecture this GPU is not (Volta, Hopper, Blackwell) shows here even without running
# it. A fresh extensions folder forces the build; cuobjdump lists the architectures actually embedded.
build_all_archs() (
    set -e
    local archs="6.1;7.0;7.5;8.0;8.6;8.9;9.0"
    local nvcc_major
    nvcc_major=$(nvcc --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1 \2/p')
    read -r major minor <<< "$nvcc_major"
    # sm_120 needs CUDA 12.8 or newer; CUDA 13 no longer targets sm_61 (nor 7.0)
    if [ "$major" -gt 12 ] || { [ "$major" -eq 12 ] && [ "$minor" -ge 8 ]; }; then archs="$archs;12.0"; fi
    if [ "$major" -ge 13 ]; then archs="7.5;8.0;8.6;8.9;9.0;12.0"; fi
    echo "nvcc $major.$minor, building for $archs"
    export TORCH_CUDA_ARCH_LIST="$archs"
    export TORCH_EXTENSIONS_DIR="$WORK/extensions-all-archs"
    rm -rf "$TORCH_EXTENSIONS_DIR"
    "$VENV/bin/python" -c "import nlplay.models.pytorch.classifiers.sru.cuda_functional; print('built')"
    find "$TORCH_EXTENSIONS_DIR" -name '*.so' -exec cuobjdump --list-elf {} \;
)

# --- Extras ---------------------------------------------------------------------------------------------

# What a user gets: plain "pip install torch" (no index URL) and the latest nlplay-ml from PyPI in a new
# environment, tested with the GPU tests and the readme quickstart of that release's tag.
extra_user_install() (
    set -e
    local venv="$WORK/venv-user" version
    uv venv --quiet -p "$PYTHON_VERSION" "$venv"
    uv pip install --quiet -p "$venv/bin/python" torch "nlplay-ml[hf,sru]" "pytest>=8.0"
    version=$("$venv/bin/python" -c "import importlib.metadata as m; print(m.version('nlplay-ml'))")
    "$venv/bin/python" -c "import torch, nlplay; print('torch', torch.__version__, torch.version.cuda, 'nlplay', nlplay.__version__, nlplay.__file__)"
    rm -rf "$WORK/release-src"
    git -C "$SRC" worktree add --quiet --force "$WORK/release-src" "v$version"
    cd "$WORK/release-src"
    "$venv/bin/pytest" -q -rfEs -p no:cacheprovider -m "gpu or native_build" tests/test_readme_quickstart.py tests
)

# The newest supported Python (CI runs it on CPU only) with the GPU and native-build tests
extra_python313() (
    set -e
    local venv="$WORK/venv-py313"
    uv venv --quiet -p 3.13 "$venv"
    uv pip install --quiet -p "$venv/bin/python" "torch==$TORCH_VERSION" \
        --index-url "https://download.pytorch.org/whl/$TORCH_INDEX"
    uv pip install --quiet -p "$venv/bin/python" -e "$SRC[dev,hf,tuning,sru]"
    cd "$SRC"
    "$venv/bin/pytest" -q -rfEs -p no:cacheprovider -m "gpu or native_build"
)

# docs/fasttext.md's installation, followed literally on a fresh machine, then the fastText tests, which must
# run instead of being skipped
extra_fasttext_docs() (
    set -e
    uv pip install --quiet -p "$VENV/bin/python" pybind11 setuptools wheel numpy
    CXXFLAGS="-include cstdint" uv pip install -p "$VENV/bin/python" --no-build-isolation fasttext==0.9.2
    cd "$SRC"
    local out
    out=$("$VENV/bin/pytest" -q -rs -p no:cacheprovider tests/test_skl_fasttext.py tests/test_fasttext_dataset_generator.py)
    echo "$out"
    if grep -q "skipped" <<< "$out"; then
        echo "fastText tests were skipped: the installation did not work"
        exit 1
    fi
)

# The embedding script's claim: "--dtype bfloat16 encodes about twice as fast" on Ampere and newer
extra_embedding_dtypes() (
    set -e
    cd "$SRC"
    for dtype in float32 bfloat16; do
        echo "== $dtype"
        local start=$SECONDS
        "$VENV/bin/python" scripts/embedding_search_script.py --model LEAF-MT \
            --dtype "$dtype" --n-trials 3 --cv 3 --cache-dir "$WORK/embedding-cache-$dtype"
        echo "$dtype: $((SECONDS - start))s in all (encoding plus 3 trials)"
    done
)

# Two Optuna workers sharing one SQLite study (the documented way to use a big GPU), mixed precision on,
# then the final seeds from a single process
extra_optuna_workers() (
    set -e
    cd "$SRC"
    local storage="sqlite:///$WORK/optuna-check.db"
    rm -f "$WORK/optuna-check.db"
    for worker in 0 1; do
        "$VENV/bin/python" scripts/optuna_search_script.py --model SRU --n-trials 3 --epochs 2 --final-seeds \
            --study-name gpu-check --storage "$storage" --mixed-precision auto --worker-id "$worker" &
    done
    wait
    "$VENV/bin/python" scripts/optuna_search_script.py --model SRU --n-trials 0 --epochs 2 --final-seeds 0 \
        --study-name gpu-check --storage "$storage" --mixed-precision auto
)

# Kernel against fallback, torch.compile, and a step under each dtype, on random ids (tools/gpu_check)
extra_model_probe() {
    # The ref's copy, or the one downloaded next to this script when the ref predates it
    local probe="$SRC/tools/gpu_check/model_probe.py"
    [ -f "$probe" ] || probe="$SCRIPT_DIR/model_probe.py"
    (cd "$SRC" && "$VENV/bin/python" "$probe")
}

run_script() {
    (cd "$SRC" && "$VENV/bin/python" "scripts/$1_train_script.py")
}

step 00_machine machine_info
start_power_log
step 01_install install
if [ ! -x "$VENV/bin/python" ]; then
    echo "Install failed, see 01_install.log" | tee -a "$SUMMARY"
    exit 1
fi
CAP=$("$VENV/bin/python" -c "import torch; print('%d.%d' % torch.cuda.get_device_capability())" 2>/dev/null || echo "")
export TORCH_CUDA_ARCH_LIST="$CAP"
export PATH="$VENV/bin:$HOME/.local/bin:$PATH"
# Bare nvidia/cuda images ship a "compat" libcuda that ldconfig may load before the host's driver library,
# which fails with CUDA error 804; the host's library lives in /lib/x86_64-linux-gnu (seen in another project)
if [ -d /lib/x86_64-linux-gnu ]; then
    export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# CUDA images usually put nvcc on the PATH; some only install it under /usr/local/cuda
if ! command -v nvcc >/dev/null && [ -x /usr/local/cuda/bin/nvcc ]; then
    export PATH="$PATH:/usr/local/cuda/bin"
fi
if [ -z "${CUDA_HOME:-}" ] && command -v nvcc >/dev/null; then
    CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
    export CUDA_HOME
fi
echo "- TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST, CUDA_HOME=${CUDA_HOME:-unset}" >> "$REPORT_DIR/progress.log"

step 02_torch torch_info
step 03_import_source check_import_source
step 04_tests_gpu run_pytest tests_gpu -m gpu
step 05_tests_native_build run_pytest tests_native_build -m native_build
step 06_tests_full run_pytest tests_full -n 4
step 06b_build_all_archs build_all_archs
step 07_amp_off amp_run off
step 08_amp_auto amp_run auto
step 09_amp_fp16 amp_run fp16
if [ "$QUICK" -eq 0 ]; then
    # Reference scripts: compare their logged time and test accuracy with the GTX 1080 result in each
    # script's closing comment (same defaults, float32)
    for script in dan textcnn mingru qrnn sru srupp ettin; do
        step "10_script_$script" run_script "$script"
    done
fi

if [ "$EXTRAS" -eq 1 ]; then
    step 20_extra_user_install extra_user_install
    step 21_extra_python313 extra_python313
    step 22_extra_fasttext_docs extra_fasttext_docs
    step 23_extra_embedding_dtypes extra_embedding_dtypes
    step 24_extra_optuna_workers extra_optuna_workers
    step 25_extra_model_probe extra_model_probe
fi

kill "$POWER_LOG_PID" 2>/dev/null
power_summary >> "$SUMMARY"

{
    echo
    echo "Overall: $([ $OVERALL -eq 0 ] && echo "all steps passed" || echo "some steps FAILED")"
    echo
    echo "## Test results"
    for name in 04_tests_gpu 05_tests_native_build 06_tests_full; do
        [ -f "$REPORT_DIR/$name.log" ] && echo "- $name: $(grep -E '[0-9]+ (passed|failed)' "$REPORT_DIR/$name.log" | tail -n 1)"
    done
    echo
    echo "## Script results (last lines of each log)"
    for log in "$REPORT_DIR"/10_script_*.log; do
        [ -f "$log" ] || continue
        echo "### $(basename "$log" .log)"
        echo '```'
        grep -E "Total Training Time|Best Epoch|Test metrics|accuracy" "$log" | tail -n 6
        echo '```'
    done
} >> "$SUMMARY"

ARCHIVE="$REPORT_DIR.tar.gz"
tar -czf "$ARCHIVE" -C "$(dirname "$REPORT_DIR")" "$(basename "$REPORT_DIR")"
cat "$SUMMARY"
echo
echo "Report archive: $ARCHIVE"
exit $OVERALL
