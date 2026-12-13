# Two RTX PRO 6000 GPUs · FastH3 and CPU x264 throughput

Give this page to an agent with access to a Linux Docker host. Run the
FastH3 test on two idle RTX PRO 6000 Blackwell GPUs and the x264 test on each
CPU host being compared. Use the same repository commit, logical CPU count,
socket placement, SMT policy, encoder threads per stream, and concurrency
on both hosts.

The FastH3 workload uses the pinned FL2VA checkpoint, four-step FastH3 LoRA,
AdaLN cache, fixed reference prompt and seed. Its output is **1280×704,
362 frames, 24 fps, 15.083 s**, with audio. This two-card recipe uses BF16
DiT and FlashInfer block-sparse attention, TP1/SP2, NCCL shared-memory
transport, and CPU MP4 encoding. The [eight-card report](../benchmark/SM120/pro6000-fasth3.html)
covers the separate MXFP8 and RDMA workload.

Validated on two RTX PRO 6000 Blackwell Server Edition GPUs with 24 logical
CPUs. The warmup and all three measured videos passed full audio and video
decode. The CPU-only command completed all three samples at each of 1, 2,
and 4 concurrent streams.

## 1. Build and choose the CPU placement

The GPU host needs an NVIDIA driver and NVIDIA Container Toolkit compatible
with the [pinned Docker image](SM120_DOCKER.md#build-from-source), plus space
for roughly 140 GiB of model assets. CPU throughput testing uses only the
built image and the video preview shipped in the repository.

```bash
git clone https://github.com/lishunyang12/h3-optimizations.git
cd h3-optimizations
git rev-parse HEAD
docker build -f docker/SM120/Dockerfile -t h3-sm120:2gpu .
mkdir -p h3-models h3-results
cpu_set=$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
gpu_request='"device=0,1"'
```

Run the commands from the assigned CPU affinity. On Slurm, launch this shell
with the requested CPUs per task and read the CPU list inside the job step.
On a dedicated host, set `cpu_set` explicitly when testing a subset. If a
container scheduler already restricts the job to two GPUs, set
`gpu_request=all`. Both report formats record the effective CPU affinity and
the host topology. Put model and result directories on node-local storage
when available.

## 2. FastH3 inference on two GPUs

Prepare the weights and the AdaLN cache once. Skip each preparation command
when its output already exists in `h3-models`.

```bash
case_name=15s-4step-mxfp8-sage-nvfp4
docker run --rm -v "$PWD/h3-models:/models" \
  h3-sm120:2gpu download --case "$case_name"
docker run --rm --gpus "$gpu_request" --ipc=host \
  -v "$PWD/h3-models:/models" h3-sm120:2gpu caches --case "$case_name"

docker run --rm --gpus "$gpu_request" --cpuset-cpus "$cpu_set" \
  --ipc=host --cap-add SYS_NICE \
  -v "$PWD/h3-models:/models:ro" -v "$PWD/h3-results:/results" \
  h3-sm120:2gpu exec python3 scripts/pro6000_2gpu.py run \
  --output /results/fasth3-2gpu-$(date +%s)
```

The launcher runs one warmup and three serial requests, checks every MP4
by decoding both streams, and writes `result.json`, `server.log` and the
videos. The first request also warms the attention kernels. Report the
three measured HTTP latencies, their median, and the
per-request server MP4 encoding time when present. HTTP time ends after the
complete MP4 has arrived.

## 3. CPU x264 single-stream and concurrent throughput

Run this on each CPU host with the same image and fixed preview. It needs
about 1 GiB of free scratch space for the decoded clip. Docker on a CPU-only
host can run this command after loading the same image.

```bash
docker run --rm --cpuset-cpus "$cpu_set" -v "$PWD/h3-results:/results" \
  h3-sm120:2gpu exec python3 scripts/pro6000_2gpu.py encode \
  --streams 1 2 4 --threads 4 --samples 3 \
  --output /results/x264-$(date +%s)
```

This path decodes the bundled FastH3 clip once before timing. Concurrent
encoders then read the same RGB24 frames, convert to YUV420p, and encode
with libx264 `ultrafast`, CRF 18. The output goes to a null sink. Model
execution, input decode, audio and MP4 mux are outside this CPU throughput
measurement. Each concurrency has one warmup and three measured trials.
Report **aggregate fps** by concurrency, the CPU set, encoder threads per
stream, and the FFmpeg build from `result.json`.
