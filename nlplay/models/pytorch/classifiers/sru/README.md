# SRU CUDA requirements

The SRU CUDA implementation is compiled on first use with PyTorch's C++/CUDA extension loader. GPU execution therefore
requires more than a CUDA-enabled PyTorch wheel: the matching CUDA toolkit, including `nvcc` and the development
headers, must also be installed. PyTorch's extension loader also requires `ninja` in the Python environment (the
`sru` extra, `pip install "nlplay-ml[sru]"`, and `requirements.txt` both install it):

```bash
python -m pip install ninja
```

The `ninja` executable must also be on the `PATH`: installing it in a virtual environment is not enough when that
environment's `bin` directory is not on the `PATH` (for example when its Python is run by absolute path without
activating it). Prepend it, e.g. `export PATH=/path/to/venv/bin:$PATH`.

Without `ninja`, the CUDA extension fails to load, and the CPU inference kernel (`sru_cpu_impl.cpp`, also compiled on
first use) silently falls back to the much slower pure-Python implementation.

## GPU fallback without the CUDA toolkit

When the CUDA kernel cannot be built (no `nvcc`, no toolkit headers matching `torch.version.cuda`, or no `ninja`), SRU
and SRU++ log a warning once, with the build error, and run the recurrence with the pure-PyTorch loop of the CPU path on the
GPU instead. Results and gradients are the same as with the kernel, but it is about 100x slower: a training step of
`scripts/sru_train_script.py` (batch 32, 400 tokens, hidden size 192, 3 layers) takes about 11 ms with the kernel and
1.25 s with the loop on a GTX 1080, so one IMDB epoch goes from seconds to about 15 minutes. It is meant for inference
and small experiments; install the toolkit to train. The build is not retried in the same process.
`NLPLAY_SRU_PYTHON=1` forces this loop on the GPU, e.g. to compare it with the kernel.

## CPU execution

On CPU, the C++ kernel (`sru_cpu_impl.cpp`) only covers inference without gradients. Training with gradients enabled
always runs the pure-Python loop over the time steps, with a warning, and is far slower than on a GPU: use a GPU for
training and the CPU for inference. Only the identity and tanh activations (`use_tanh`) are supported, the only ones
the CUDA kernel implements.

## Rebuilding after source changes

Compiled extensions are cached in `~/.cache/torch_extensions` (or `$TORCH_EXTENSIONS_DIR`). PyTorch rebuilds them when
the sources change, but if that rebuild fails, later loads in the same process can pick up the previously built library.
After editing `sru_cuda_kernel.cu`, `sru_cuda_impl.cpp` or `sru_cpu_impl.cpp`, make sure the first load actually
rebuilt, or point `TORCH_EXTENSIONS_DIR` to an empty directory so no stale build can be used:

```bash
TORCH_EXTENSIONS_DIR=$(mktemp -d) python -m pytest tests/test_sru.py
```

## WSL2 with Ubuntu

WSL2 obtains GPU access from the NVIDIA driver installed on Windows. Do **not** install a Linux NVIDIA display driver
inside WSL. In particular, avoid the `cuda`, `cuda-12-6`, and `cuda-drivers` packages, because they include or depend on
Linux driver packages. Install only the toolkit package from NVIDIA's WSL repository.

For a PyTorch build reporting CUDA 12.6 (`python -c "import torch; print(torch.version.cuda)"`), run:

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-6
```

The version in `cuda-toolkit-<major>-<minor>` should normally match the CUDA version used by the installed PyTorch
wheel. After installation, CUDA 12.6 is located at `/usr/local/cuda-12.6`, with the compiler at
`/usr/local/cuda-12.6/bin/nvcc`.

Verify the installation:

```bash
/usr/local/cuda-12.6/bin/nvcc --version
nvidia-smi
```

If `/usr/local/cuda` does not point to that toolkit, set `CUDA_HOME` when running the application. Setting
`TORCH_CUDA_ARCH_LIST` to the GPU's compute capability also avoids compiling kernels for unnecessary architectures.
For example, a GTX 1080 has compute capability 6.1:

```bash
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=6.1
```

The Windows NVIDIA driver must support the selected toolkit version. `nvidia-smi` inside WSL reports the driver and the
maximum CUDA version it supports; it does not confirm that `nvcc` is installed. See NVIDIA's
[CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/) for the driver model and current installation notes.

## Faster CPU inference with `NLPLAY_SRU_NATIVE`

The CPU inference kernel is compiled for the baseline x86-64 instruction set by default, so the cached build runs on any
x86-64 machine. Setting `NLPLAY_SRU_NATIVE=1` compiles it with `-march=native` instead (for example AVX2/FMA), which
made inference about 3x faster single-threaded and 1.5x faster on 8 threads in our benchmarks:

```bash
NLPLAY_SRU_NATIVE=1 python your_script.py
```

The native build is cached separately as `sru_cpu_impl_native` and only runs on CPUs supporting the same instructions
as the one that compiled it. If `~/.cache/torch_extensions` (or `$TORCH_EXTENSIONS_DIR`) is shared between machines
with different CPUs, for example a home directory mounted on a heterogeneous cluster, either leave the option off or
give each machine its own `TORCH_EXTENSIONS_DIR`; otherwise the process can crash with an illegal instruction.
