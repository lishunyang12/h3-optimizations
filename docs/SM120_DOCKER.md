# Docker reproduction for the two SM120 workloads

[PRO 5000 reference data](../benchmark/SM120/README.md) ·
[Intermediate stages](../benchmark/SM120/TRADEOFFS.md) ·
[Dockerfile](../docker/SM120/Dockerfile) · [Full protocol](CROSS_SKU_REPRO.md)

The image contains Python, the pinned core packages, CUDA 13.2 JIT tools,
FlashInfer headers and both reconstructed historical runtimes. Model weights,
AdaLN caches and results live in mounted directories. It runs exactly the
deployed 5s avatar and the selected 15s FastH3 reference.

Build the current image to use the public reproduction entry points. Both
runtimes are included, and the container generates its asset configuration
from the downloaded model metadata. Prepare or mount model assets and caches
before running the benchmark. See the
[PRO 5500 Docker walkthrough](PRO5500.md#docker-image-recommended).

## Host requirements

Use Linux x86-64, Docker, a compatible NVIDIA driver and
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
Installing Docker alone does not provide GPU access. Check `nvidia-smi` on the
host and GPU access from a container before preparing model assets.

Both measured recipes require **8 idle, identical SM120 GPUs and an operational
RDMA path**. Expose `/dev/infiniband`. The conservative VRAM guards are 60000 MiB
for the avatar and 65147 MiB for FastH3; the avatar also requires 400 GiB available
host RAM. These are package guards, not established minimum requirements.

**Without an RDMA-capable NIC/path, these profiles cannot run as released.**
Their custom FlashInfer communicator requires RDMA and the launcher audits that
transport. Setting `NCCL_IB_DISABLE=1` does not disable the custom requirement.
A separately qualified NCCL/P2P configuration would be needed; this package
does not claim no-NIC support. The absence of Internet access is a different
issue: build the image and download the weights first, then transfer them.

## Get the prebuilt image

The October image is retained through the
[Docker image release](https://github.com/lishunyang12/h3-optimizations/releases/tag/sm120-docker-20261027).
Download its `download-image.sh`, then run `bash download-image.sh` to fetch and
verify every archive part and load the image. Parts remain below GitHub's
per-asset size limit. The script prints the expected Docker image ID and rejects
checksum mismatches. It needs `curl`, `sha256sum`, `gzip` and Docker.

```bash
curl -fL -o download-image.sh \
  https://github.com/lishunyang12/h3-optimizations/releases/download/sm120-docker-20261027/download-image.sh
bash download-image.sh
# Optional CPU/package validation; this does not generate a video:
docker run --rm h3-sm120:20261027 check
```

`h3-sm120:20261027` is the tag loaded by that archive, not a registry address
for `docker pull`. Model weights are downloaded separately. The base is pinned by
digest; the core workload packages and separately installed CUDA JIT toolchain
are pinned by version. `/opt/h3-image-packages.txt` records the resolved complete
environment. Use the same built image on both machines for comparison; rebuilding
later can resolve different transitive packages. The October image predates
the FastH3 compatibility fixes and workload selection flags used below.

## Build from source

Build this image for the commands below, including the single-workload
FastH3 benchmark:

```bash
git clone https://github.com/lishunyang12/h3-optimizations.git
cd h3-optimizations
docker build -f docker/SM120/Dockerfile -t h3-sm120:repro .
docker run --rm h3-sm120:repro check
```

## Run only 15s FastH3 on PRO 6000

Use eight idle RTX PRO 6000 Blackwell Server Edition GPUs on one node with RDMA.
Mount an existing prepared FastH3 model directory and AdaLN cache, or create them
once:

```bash
mkdir -p h3-models h3-results
case_name=15s-4step-mxfp8-sage-nvfp4
docker run --rm -v "$PWD/h3-models:/models" h3-sm120:repro download --case "$case_name"
docker run --rm --gpus '"device=0"' --ipc=host -v "$PWD/h3-models:/models" \
  h3-sm120:repro caches --case "$case_name"
```

Launch from a CPU allocation with the affinity you intend to measure. For
example, request 64 logical CPUs per task in Slurm. The following passes the
current process's allowed CPU list to Docker and records the effective list
in `result.json`:

```bash
cpu_set=$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
docker run --rm --cpuset-cpus "$cpu_set" --gpus all --pid=host --ipc=host --network=host \
  --device=/dev/infiniband --ulimit memlock=-1 --cap-add IPC_LOCK --cap-add SYS_NICE \
  -v "$PWD/h3-models:/models:ro" -v "$PWD/h3-results:/results" \
  h3-sm120:repro run --cases 15s-4step-mxfp8-sage-nvfp4 \
  --gpus 0,1,2,3,4,5,6,7 --output /results/pro6000
```

Use a new output directory for each run. The benchmark replays one warmup
and three timed requests and validates the resulting 1280×704, 362-frame MP4s.
The tested host recorded 10.340 s with 64 logical CPUs and 10.011 s with
256. These are measurements of the tested affinities and NUMA placements.
[PRO 6000 results](../benchmark/SM120/pro6000-fasth3.html)

## Download models and prepare caches

Skip this preparation if you already have the complete prepared model directory
from the reference machine, including both `model-assets.json` files and AdaLN
sidecars. Copy that directory and keep it mounted at `/models` on the target.

Choose an absolute host directory with enough space for both large checkpoints:

**Avatar download update, 2026-10-28:** the image's `download` command still
requests the historical MiniMax revision that now returns `RevisionNotFound`.
Use the existing image's `exec` command below to download the verified
original-compatible Ref2VA files and prepare both asset directories. Keep both
avatar `--revision` arguments; omitting them selects the moving `main` branch.
The [avatar asset instructions](CROSS_SKU_REPRO.md#5s-avatar-verified-download-instructions)
record file sizes, verification scope and the separate original AdaLN cache.
No image rebuild is required for this download workaround.

```bash
mkdir -p "$PWD/h3-models" "$PWD/h3-results"
docker run --rm -i \
  --mount type=bind,src="$PWD/h3-models",dst=/models \
  h3-sm120:repro exec bash -se <<'SH'
hf download MiniMaxAI/MiniMax-H3 \
  --revision 42ed227ee7df40d41602854ae760620d6eb651fe \
  --include "Ref2VA/*" \
  --local-dir /models/avatar-downloads/MiniMax-H3
hf download lightx2v/Minimax-h3-Turbo \
  minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors \
  --revision 3ec17a324ced54151364f24f8b5fb6bf7e26414f \
  --local-dir /models/avatar-downloads/adapter
python3 scripts/sku_models.py --case 5s-avatar-ref2va-4step \
  --base /models/avatar-downloads/MiniMax-H3 \
  --adapter /models/avatar-downloads/adapter/minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors \
  --output /models/avatar-assets
python3 scripts/sku_models.py --case 15s-4step-mxfp8-sage-nvfp4 \
  --download --output /models/fasth3-assets
SH
```

The preparation scripts verify the adapter hashes and refuse to overwrite an
existing output directory. The 15s download path retains its historical pins;
the Ref2VA equivalence check does not qualify a replacement for that checkpoint.
Weights remain subject to their upstream terms. For an interrupted download,
inspect the partial directory before choosing a new output or resuming with the
underlying Hugging Face downloader; the wrapper does not silently overwrite it.

For the original avatar cache, obtain `guide-adaln.safetensors` separately and
place it in the host's `h3-models` directory. Check its SHA-256 against the
[recorded value](CROSS_SKU_REPRO.md#5s-avatar-verified-download-instructions).
There is no public URL for that file as of 2026-10-28.

If neither cache is available, build both sidecars once on an idle GPU. This
preparation loads model weights and is outside benchmark timing. A newly
generated avatar sidecar is not assumed byte-identical to the retained cache:

```bash
docker run --rm --gpus '"device=0"' --ipc=host \
  --mount type=bind,src="$PWD/h3-models",dst=/models \
  h3-sm120:repro caches
```

To build only the missing FastH3 sidecar, select the FastH3 case:

```bash
docker run --rm --gpus '"device=0"' --ipc=host \
  --mount type=bind,src="$PWD/h3-models",dst=/models \
  h3-sm120:repro caches --case 15s-4step-mxfp8-sage-nvfp4
```

Copy the complete model directory, including both sidecars, to the
other machine. Include `avatar-downloads`, `avatar-assets` and `fasth3-assets`.
Keep it mounted at `/models` on both machines: model views contain
absolute symlinks inside that mount. Do not build independent sidecars and assume
byte equality.

## Custom prompts (persistent inference server)

The `run` command replays historical benchmark requests. To supply your own
text, use `serve` and `generate` from this source revision. Rebuild the image
to include these commands; existing released archives do not include them.
Only the selected case's model assets and AdaLN sidecar are needed for serving.

```bash
docker run --rm --gpus all --network host --ipc=host \
  --device=/dev/infiniband --ulimit memlock=-1 --cap-add IPC_LOCK --cap-add SYS_NICE \
  --mount type=bind,src="$PWD/h3-models",dst=/models \
  --mount type=bind,src="$PWD/h3-results",dst=/results \
  h3-sm120:repro serve --gpus 0,1,2,3,4,5,6,7 --output /results/serve
```

Wait for the server to report ready. In another terminal, save your prompt as
UTF-8 text in `h3-results/prompt.txt`, then submit it:

```bash
docker run --rm --network host \
  --mount type=bind,src="$PWD/h3-results",dst=/results \
  h3-sm120:repro generate --prompt-file /results/prompt.txt \
  --seed 2026 --output /results/custom.mp4
```

The default is FastH3 T2VA with the original 15-second, four-step media settings.
Each call reads your text without substituting the benchmark prompt. Use a new
output filename per call. For Ref2VA, pass `--case 5s-avatar-ref2va-4step` to
both commands and supply `--reference /results/reference.png` to `generate`.
This sends one independent request; it does not replay the avatar continuation
sequence. The API remains available at `http://127.0.0.1:18126/v1/videos/sync`.

For manual host setup, use:

```bash
python3 scripts/sku_inference.py serve --assets /tmp/h3-assets.json \
  --gpus 0,1,2,3,4,5,6,7 --dry-run
# Remove --dry-run after reviewing paths; it starts the persistent server.
python3 scripts/sku_inference.py generate --prompt-file /tmp/prompt.txt \
  --seed 2026 --output /tmp/custom.mp4
```

The experimental static E4M3 QKV transport sidecar is bound to a prompt hash,
seed, schedule and media geometry. Its runtime checks intentionally reject other
workloads. Custom-prompt serving disables that transport and removes only its
binding fields, using the existing BF16 QKV transport instead. AdaLN caching,
MXFP8/SwiGLU, attention, VAE and overlap settings remain as configured for the
selected case. The shipped benchmark configurations already disable E4M3 QKV
transport; an error mentioning `prompt_sha256` indicates a different enabled
experimental configuration. Do not delete the hash check while keeping its
calibrated scales active.

This removes the static calibration's text restriction, not every model or kernel
constraint: eight SM120 GPUs, memory/RDMA requirements, adapter schedules,
supported media shapes and context limits still apply. A longer prompt within
an existing rolling-continuation session can also exceed its fixed media origin;
restart that session rather than changing its positional origin mid-generation.
The historical timing and quality samples cover their recorded prompts only.
Custom prompts and this serving entry point require GPU validation on the target
machine; CPU launcher tests do not establish R6000D performance or output quality.

## Run and compare

```bash
docker run --rm --gpus all --pid=host --ipc=host --network=host \
  --device=/dev/infiniband --ulimit memlock=-1 --cap-add IPC_LOCK --cap-add SYS_NICE \
  --mount type=bind,src="$PWD/h3-models",dst=/models,readonly \
  --mount type=bind,src="$PWD/h3-results",dst=/results \
  h3-sm120:repro run \
  --gpus 0,1,2,3,4,5,6,7 --output /results/pro5000
```

Use a new output directory for every run. On the target machine, change the output
to `/results/pro5500`, keeping the same image, assets and workload. Add `--dry-run`
to preview resolved commands without model execution. The launcher refuses GPUs
occupied by other jobs; it never stops another service to make space. Host PID
visibility lets its GPU ownership checks resolve the process IDs reported by
the NVIDIA driver. `SYS_NICE` permits the recorded 15s launcher's
`numactl --interleave=all`; Docker's default capability set rejects that NUMA
policy. The capability was checked with a CPU-only command in the released image.

Copy both result directories onto one machine and run the strict comparator:

```bash
docker run --rm \
  --mount type=bind,src="$PWD/h3-results",dst=/results \
  h3-sm120:repro exec python3 scripts/sku_benchmark.py compare \
  /results/pro5000/5s-avatar-ref2va-4step/result.json \
  /results/pro5500/5s-avatar-ref2va-4step/result.json \
  --output /results/avatar-comparison.json
# Repeat with the case directory 15s-4step-mxfp8-sage-nvfp4.
```

For an offline target, transfer the identical local image:

```bash
docker save h3-sm120:repro | gzip > h3-sm120-repro.tar.gz
# On the target, after transferring this archive and h3-models:
gzip -dc h3-sm120-repro.tar.gz | docker load
```

The [PRO 6000 results](../benchmark/SM120/pro6000-fasth3.html) cover the 15s
FastH3 case. The published PRO 5000 numbers remain historical measurements.
