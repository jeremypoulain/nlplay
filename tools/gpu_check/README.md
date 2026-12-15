# Checks on a recent GPU

The maintainer's GPU is a GTX 1080 (Pascal, sm_61): it never runs bfloat16, TF32 or the Tensor Core
float16 path, and the SRU CUDA kernel is only ever compiled for sm_61 there. `run_gpu_checks.sh` runs those
paths on a rented machine (Vast.ai or any other host) and writes a report to fetch before the machine is
destroyed.

## What it checks

| Step | What it shows |
|---|---|
| `00_machine` | GPU, compute capability, driver, `nvcc`, CPU, memory, disk |
| `01_install` | a clean install: the ref's checkout in editable mode, or with `--release` the PyPI wheel |
| `02_torch` | PyTorch has kernels for this GPU (`sm_XX` in its arch list), native bf16, TF32 and bf16 matmul error |
| `03_import_source` | with `--release`, the tests import the installed wheel, not the checkout |
| `04_tests_gpu` | `pytest -m gpu`: SRU / SRU++ CUDA kernels (NaN-filled outputs, bf16 / fp16), mixed precision with the real `auto` choice (bf16 here), CUDA embeddings |
| `05_tests_native_build` | `pytest -m native_build`: the SRU C++ and CUDA kernels compiled for this architecture (`TORCH_CUDA_ARCH_LIST` set to it) |
| `06_tests_full` | the whole suite with the GPU visible, `-n 4` |
| `06b_build_all_archs` | the SRU CUDA kernel compiled (not run) for every architecture from Pascal to Blackwell that the machine's `nvcc` supports, with `cuobjdump` listing what was embedded |
| `07`–`09_amp_*` | `scripts/benchmark_script.py` on IMDB, QRNN, MinGRU, SRU and SRU++, 1 seed, 2 epochs, with `--mixed-precision off`, `auto` and `fp16`: accuracy should match float32 within about a point, time should drop |
| `10_script_*` | reference scripts (dan, textcnn, mingru, qrnn, sru, srupp, ettin) with their defaults, to compare with the GTX 1080 results in their closing comments; skipped with `--quick` |

A failed step does not stop the later ones; the summary lists each step's result, time and last log line.

## Extras (`--extras`)

Worth running on the same machine, about one more hour:

| Step | What it shows |
|---|---|
| `20_extra_user_install` | what a user gets: plain `pip install torch` (no index URL) and the latest `nlplay-ml` from PyPI in a new environment, with the GPU tests and the readme quickstart of that release's tag |
| `21_extra_python313` | the newest supported Python, which CI runs on CPU only, with the GPU and native-build tests |
| `22_extra_fasttext_docs` | the installation of `docs/fasttext.md` followed literally on a fresh machine (a build from PyPI failed on the earlier rented machine), then the fastText tests, which must not be skipped |
| `23_extra_embedding_dtypes` | the claim of `embedding_search_script.py` that `--dtype bfloat16` encodes about twice as fast on Ampere and newer |
| `24_extra_optuna_workers` | two Optuna workers sharing one SQLite study with mixed precision, then the final seeds from one process |
| `25_extra_model_probe` | `model_probe.py`: the SRU / SRU++ CUDA kernels against their pure-PyTorch fallback, whether `torch.compile` works on the models and what it gains (input for a later opt-in), a training step in each dtype with a finite loss, and whether SRU++ attention gives the same output twice in float32 (the default SDPA kernel was non-deterministic on an RTX 5080 in another project) |

## Machines

One machine runs every step. It *runs* the code on its own architecture only, but step `06b` compiles the
SRU CUDA kernel for the others too, so a build error on another architecture shows on any of them.

With one machine, take a Blackwell GPU (sm_120): it has bf16, TF32 and Tensor Cores like every GPU since
Ampere, plus the newest architecture, which no test has run on yet. The smallest one is enough, the checks
need speed only for the reference scripts:

- RTX 5060 Ti 16 GB: the cheapest Blackwell (about $0.11/h on 2026-12-15, so well under $1 for a full run).
  Take the 16 GB variant, not the 8 GB one, and a host with at least 8 CPU cores (the suite runs with `-n 4`
  and the kernel builds use the CPU). Slower than a 5090: count about 2 to 3 hours for a full run.
- RTX 5090: the same architecture, about 4 to 5 times the price; only useful for faster reference scripts.

Ada (sm_89) is partly covered already: an RTX 4080 SUPER ran the tuning, ESIM and the embedding models in
FP32/TF32 on 2026-12-14, with the SRU kernel built for sm_89, but not the tests or mixed precision. Ampere
(RTX 3090, sm_86) and Hopper (H100, sm_90) are covered only by the compile step.

Image: a CUDA *devel* image, which has `nvcc` for the SRU kernel build, with a toolkit of the same major
version as the PyTorch wheel: `nvidia/cuda:13.0.2-devel-ubuntu24.04` with the default `--torch-index cu130`
(the build a plain `pip install torch` gives on these GPUs), or a 12.8 image with `--torch-index cu128`. The
host's driver must support it: check the offer's maximum CUDA version (`cuda_vers>=13.0` in the search).
Disk: 60 GB (the image, three environments with PyTorch, IMDB, GloVe, the pretrained models). Python is installed by `uv`.
A bare `nvidia/cuda` image can fail with CUDA error 804 (its "compat" libcuda loaded before the host's driver
library): the script puts `/lib/x86_64-linux-gnu` first in `LD_LIBRARY_PATH` to avoid it. Images of 10 GB or more
unpack faster on hosts with `disk_bw>=2000`.

## Cost: GPU, storage and bandwidth

The hourly GPU price is not the whole bill. Each offer also charges:

- storage per GB and month, prorated, for as long as the instance exists, running or stopped;
- each GB downloaded and uploaded, the image pull included.

On 2026-12-15 the RTX 5060 Ti 16 GB offers charged $0.107 to $0.195 an hour for the GPU, $0.17 to $0.27 per
GB-month for storage, and $0.7 to $39 per TB downloaded. A run with `--extras` takes about 4 hours, 60 GB of disk,
about 30 GB downloaded and well under 1 GB uploaded. The bill is then about $0.60 on a cheap host, the GPU being
most of it, but $1.20 or more of bandwidth alone on the most expensive ones. The search below excludes those:
at most $4 per TB downloaded, $6 per TB uploaded and $0.30 per GB-month of storage.

Compare offers on `dph_total` with `--storage 60` in the search, which adds the disk to the hourly price (an
offer shown at $0.229/h came to $0.254/h in another project). Before renting, read the chosen offer's prices
once more in the output of the full search with `--raw` (`dph_total`, `storage_cost` in $/GB/month,
`inet_down_cost` and `inet_up_cost` in $/GB): on 2026-12-15 a search by `id=<offer-id>` returned nothing,
even for offers the full search listed. Note the credit (`vastai show user`). The GPU is not billed
while the instance is loading, only its disk and traffic.

## Power cap

A host can limit the GPU's power below its reference board power, which leaves the GPU slower than its model
suggests; the offer's `dlperf` score does not show it (in another project an RTX 4090 was capped at 330 W of
450 W, with a median of 290 W under load, about 5 to 15 % slower). Filter on `gpu_max_power` at the reference
value of the model (RTX 5060 Ti 180 W, 5070 Ti 300 W, 5080 360 W, 5090 575 W, 4080 SUPER 320 W, 4090 450 W,
3090 350 W): on 2026-12-15 one RTX 5060 Ti offer in twelve was capped at 150 W. The host can still change the
limit after the offer is listed, so check it as soon as the machine is up:

```bash
nvidia-smi -q -d POWER | grep -E "Current Power Limit|Default Power Limit"
```

The tests are not affected by a cap, only the timings. The rule, fixed before renting: below 90 % of the
default limit, destroy the machine and take the next offer; between 90 % and 100 %, keep it and note it.
Step `00_machine` of the script records the limits and fails below 90 %; `gpu_power.csv` logs the power drawn
every 2 s for the whole run, and the summary gives its median under load.

## Running it

Fix the budget first (a full run with `--extras` is about $0.60 on a 5060 Ti). From your own computer, with
the `vastai` CLI and your API key kept locally:

```bash
keep-awake on                          # the safety net below runs on this computer
vastai show user                       # credit before
vastai search offers 'gpu_name=RTX_5060_Ti gpu_ram>=15 cpu_cores_effective>=8 num_gpus=1 disk_space>=60
  reliability>0.99 inet_down>=500 cuda_vers>=13.0 inet_down_cost<=0.004 inet_up_cost<=0.006 storage_cost<=0.3
  gpu_max_power>=180' --storage 60 -o 'dph_total'
vastai create instance <offer-id> --image nvidia/cuda:13.0.2-devel-ubuntu24.04 --disk 60 --ssh --direct
vastai show instances --raw            # the create output can say success: False while the instance exists
```

Right after creation, start the safety net, which destroys the instance after 6 hours whatever happens. The
`-y` is required: without it the CLI asks for a confirmation and, in a background job, silently destroys
nothing.

```bash
nohup bash -c 'sleep 21600; vastai destroy instance <instance-id> -y' > safety-net.log 2>&1 &
echo $! > safety-net.pid
```

While it loads, read `status_msg` every minute (`vastai show instances --raw`):

- `intended_status: stopped`, or an error such as `failed to inject CDI devices`: it will never start, destroy it
  and take the next offer;
- the image download makes no progress for 10 minutes, or `status_msg` stays frozen for 5 minutes once the
  downloads are done: destroy it and take the next offer.

Connect with the direct address that `vastai ssh-url <instance-id>` gives, not the `sshN.vast.ai` relay, which can
be several times slower. First, the power limit (above); then, on the machine:

```bash
apt-get update && apt-get install -y git python3-pip tmux   # the script installs uv itself
for f in run_gpu_checks.sh model_probe.py; do
    curl -fsSLO https://raw.githubusercontent.com/jeremypoulain/nlplay/master/tools/gpu_check/$f
done
tmux new -s check
bash run_gpu_checks.sh --ref <ref> --extras  # --quick for a short run, without --extras for the core checks
```

To test work that is not pushed, send it as a git bundle instead of letting the script clone GitHub, with the
release tag the extras need, and copy the script from your checkout:

```bash
git bundle create nlplay.bundle <branch> v0.1.0
scp -P <port> nlplay.bundle tools/gpu_check/run_gpu_checks.sh tools/gpu_check/model_probe.py root@<ip>:~/
# then on the machine: bash run_gpu_checks.sh --repo ~/nlplay.bundle --ref <branch> --extras
```

Every 30 minutes, copy the report folder home, so a host failure does not lose it:
`rsync -a -e "ssh -p <port>" root@<ip>:'~/nlplay-gpu-report-*' ./gpu-report-partial/`.

At the end, fetch the archive printed by the script, destroy the instance, stop the safety net, and check:

```bash
scp -P <port> root@<ip>:'~/nlplay-gpu-report-*.tar.gz' .
vastai destroy instance <instance-id> -y
kill "$(cat safety-net.pid)"          # check first that this PID is the safety net: ps -o args= -p <PID>
vastai show instances                  # must list nothing
vastai show user                       # credit after; vastai show invoices for the detail
keep-awake off
```

Note the date, the GPU, the cost and the report in `todo.md` or the pull request that uses the results.

## Safety

- Put no token on the machine: no GitHub or Hugging Face credential, no PyPI token, no SSH agent forwarding.
  Everything the script downloads is public. The Vast.ai API key stays on your computer.
- Destroy the instance as soon as the report is fetched; stopping it keeps the disk, and its cost.
- Treat the fetched archive as untrusted data: extract it into a new empty folder and read the logs; do not
  run anything from it.
