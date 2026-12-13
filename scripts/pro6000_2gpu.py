#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the two-GPU FastH3 recipe or replay its CPU x264 workload."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import os
from pathlib import Path
import re
import signal
from statistics import median
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen

import sku_benchmark as benchmark

CASE = "15s-4step-mxfp8-sage-nvfp4"
MODELS = Path("/models")


def two_gpu_case():
    case = benchmark.get_case(CASE)
    argv = case["server_args"]
    for flag in ("--num-gpus", "--usp", "--text-encoder-tp-size", "--vae-patch-parallel-size"):
        argv[argv.index(flag) + 1] = "2"
    argv.remove("--ulysses-a2a-permute")
    # Keep the checkpoint, request, AdaLN binding and offline/runtime settings.
    # The original profile also contains experiments that require exactly eight ranks.
    keep = ("CUDA_DEVICE_ORDER", "CUTE_DSL_ARCH", "FLASHINFER_CUDA_ARCH_LIST",
            "HF_HUB_OFFLINE", "MAX_JOBS", "MINIMAX_H3_REBUILD_ADALN_CACHE",
            "TORCH_CUDA_ARCH_LIST", "TRANSFORMERS_OFFLINE", "VLLM_PLUGINS",
            "VLLM_USE_DEEP_GEMM", "VLLM_WORKER_MULTIPROC_METHOD",
            "VLLM_OMNI_UPLOAD_VIDEOS", "VLLM_OMNI_VIDEO_SYNC_TIMEOUT",
            "VLLM_OMNI_MINIMAX_H3_VAE_EXACT_OPS_SM120")
    case["environment"] = {key: case["environment"][key] for key in keep}
    case["environment"].update({
        "NCCL_IB_DISABLE": "1",
        "NCCL_P2P_DISABLE": "1",
        "VLLM_OMNI_H3_VSA_SAGE": "bf16",
        "VLLM_OMNI_MINIMAX_H3_GPU_UINT8_OUTPUT": "1",
    })
    return case


def run_h3(args):
    case = two_gpu_case()
    output = args.output.resolve()
    assets = benchmark.load(MODELS / "fasth3-assets/model-assets.json")
    assets.update(runtime="/opt/h3-runtime-15s", python=sys.executable,
                  cuda="/opt/h3-cuda/nvidia/cu13", adaln=str(MODELS / "fasth3-adaln.safetensors"))
    gpus = benchmark.gpu_snapshot()
    if len(gpus) != 2:
        raise RuntimeError("Expose exactly two GPUs to the container")
    gpus = benchmark.select_gpus(gpus, ",".join(g["uuid"] for g in gpus), 2)
    if any("RTX PRO 6000" not in g["name"] or g["compute_cap"] != "12.0" for g in gpus):
        raise RuntimeError("This recipe requires two RTX PRO 6000 Blackwell GPUs")
    if any(int(g["memory.used"]) > 256 or int(g["utilization.gpu"]) > 5 for g in gpus):
        raise RuntimeError("The two GPUs must be idle")
    if benchmark.digest(assets["adapter"]) != case["model"]["adapter_sha256"]:
        raise RuntimeError("FastH3 adapter checksum mismatch")
    affinity = sorted(os.sched_getaffinity(0))
    case["environment"]["OMP_NUM_THREADS"] = str(min(28, len(affinity)))
    launch = benchmark.resolve_case(case, assets, output, ",".join(g["uuid"] for g in gpus), args.port)
    output.mkdir(parents=True, exist_ok=False)
    for path in launch["environment"].values():
        if path.startswith(str(output / "cache") + "/"):
            Path(path).mkdir(parents=True, exist_ok=True)
    report = {"status": "running", "profile": "FastH3 BF16 TP1/SP2, NCCL shared memory, CPU MP4",
              "gpu_names": [g["name"] for g in gpus], "cpu_affinity": affinity,
              "lscpu": benchmark.command(["lscpu"]), "requests": []}
    benchmark.save(output / "launch.json", launch)
    server_log = output / "server.log"
    server = None
    try:
        with server_log.open("w") as log:
            server = subprocess.Popen(launch["command"], cwd=assets["runtime"],
                                      env=launch["environment"], stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
        url = f"http://127.0.0.1:{args.port}"
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"FastH3 server exited. See {server_log}")
            try:
                with urlopen(url + "/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except (URLError, TimeoutError):
                pass
            time.sleep(2)
        else:
            raise TimeoutError(f"FastH3 did not become ready. See {server_log}")
        for index in range(args.samples + 1):
            phase = "warmup" if index == 0 else "measured"
            video = output / f"{index:02d}-{phase}.mp4"
            offset = server_log.stat().st_size
            result = benchmark.one_request(case, url, video, launch)
            with server_log.open("rb") as log:
                log.seek(offset)
                match = re.search(rb"Video response encoding .*?: ([\d.]+) ms", log.read())
            result.update(phase=phase, output=video.name,
                          media=benchmark.validate_media(video, case["media"]),
                          server_encode_ms=float(match[1]) if match else None)
            report["requests"].append(result)
            benchmark.save(output / "result.json", report)
            print(f"{phase}: {result['client_seconds']:.3f} s, media validated", flush=True)
        report["http_median_seconds"] = median(r["client_seconds"] for r in report["requests"][1:])
        report["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="failed", error=str(exc))
        if server_log.is_file():
            errors = [line for line in server_log.read_text(errors="replace").splitlines()
                      if "Error:" in line or "out of memory" in line.lower()]
            print("\n".join(dict.fromkeys(errors[-30:])), file=sys.stderr)
        raise
    finally:
        if server is not None and server.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(server.pid, signal.SIGKILL)
                server.wait()
        benchmark.save(output / "result.json", report)


def run_encode(args):
    case = benchmark.get_case(CASE)
    media = case["media"]
    frames = media["frames"]
    size = f"{media['width']}x{media['height']}"
    source = args.input.resolve(strict=True)
    benchmark.validate_media(source, media)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "profile": "RGB24 to H.264, video only",
              "input_sha256": benchmark.digest(source), "frames_per_stream": frames,
              "cpu_affinity": sorted(os.sched_getaffinity(0)), "lscpu": benchmark.command(["lscpu"]),
              "ffmpeg": benchmark.command(["ffmpeg", "-version"]).splitlines()[0],
              "preset": "ultrafast", "crf": 18, "encoder_threads_per_stream": args.threads,
              "runs": []}
    try:
        with tempfile.TemporaryDirectory(prefix="fasth3-rgb-") as tmp:
            raw = Path(tmp) / "clip.rgb"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "2", "-i", str(source),
                            "-map", "0:v:0", "-pix_fmt", "rgb24", "-f", "rawvideo", str(raw)], check=True)
            if raw.stat().st_size != frames * media["width"] * media["height"] * 3:
                raise RuntimeError("Decoded raw input has an unexpected frame count")
            command = ["ffmpeg", "-nostdin", "-v", "error", "-progress", "pipe:1",
                       "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", size,
                       "-framerate", media["fps"], "-i", str(raw), "-c:v", "libx264",
                       "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-crf", "18",
                       "-threads", str(args.threads), "-frames:v", str(frames), "-f", "null", "-"]

            def encode(_):
                done = subprocess.run(command, capture_output=True, text=True)
                if done.returncode:
                    raise RuntimeError(f"x264 exited {done.returncode}: {done.stderr[-2000:]}")
                frame_counts = re.findall(r"^frame=(\d+)$", done.stdout, re.M)
                if not frame_counts or int(frame_counts[-1]) != frames:
                    raise RuntimeError(f"Encoder did not process {frames} frames")

            for streams in args.streams:
                samples = []
                with ThreadPoolExecutor(max_workers=streams) as pool:
                    for index in range(args.samples + 1):
                        start = time.perf_counter()
                        list(pool.map(encode, range(streams)))
                        elapsed = time.perf_counter() - start
                        if index:
                            samples.append(frames * streams / elapsed)
                report["runs"].append({"concurrent_streams": streams,
                                       "aggregate_fps_samples": samples,
                                       "aggregate_fps_median": median(samples)})
                print(f"{streams} stream(s): {median(samples):.1f} aggregate fps", flush=True)
        report["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        benchmark.save(output / "result.json", report)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    h3 = commands.add_parser("run", help="Generate and measure the fixed 15s FastH3 workload")
    h3.add_argument("--port", type=int, default=18126)
    encoder = commands.add_parser("encode", help="Measure CPU x264 throughput without loading the model")
    encoder.add_argument("--input", type=Path, default=benchmark.ROOT /
                         "benchmark/SM120/pro6000-media/moon-teahouse.mp4")
    encoder.add_argument("--threads", type=positive, default=4)
    encoder.add_argument("--streams", type=positive, nargs="+", default=[1, 2, 4])
    for command in (h3, encoder):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--samples", type=positive, default=3)
    args = parser.parse_args()
    if args.command == "run":
        run_h3(args)
    else:
        run_encode(args)


if __name__ == "__main__":
    main()
