#!/usr/bin/env python3
"""Measure Liveify transformer parameter counts, latency, and memory.

Uses synthetic Encodec-shaped latents. Does not download datasets or Encodec
weights. Default configs match ``src/train.py`` after CLI wiring, plus the
smaller ``EncodecLatentModel`` constructor defaults.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models import EncodecLatentModel  # noqa: E402


# Encodec 24 kHz hop is 320 samples. 0.5 s at 24 kHz is 12_000 samples.
# Causal encoder output length is measured below if Encodec is importable
# without pretrained weights; otherwise this fallback is used.
DEFAULT_SEGMENT_SECONDS = 0.5
DEFAULT_SAMPLE_RATE = 24000
ENCODEC_HOP = 320


def latent_frames(segment_seconds: float, sample_rate: int) -> int:
    samples = int(segment_seconds * sample_rate)
    try:
        from encodec import EncodecModel

        model = EncodecModel.encodec_model_24khz(pretrained=False)
        model.eval()
        wav = torch.zeros(1, 1, samples)
        with torch.no_grad():
            latent = model.encoder(wav)
        return int(latent.shape[-1])
    except Exception:
        return max(1, (samples + ENCODEC_HOP - 1) // ENCODEC_HOP)


def count_parameters(model: torch.nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    bytes_ = sum(p.numel() * p.element_size() for p in model.parameters())
    return {
        "total": total,
        "trainable": trainable,
        "memory_mb": bytes_ / (1024 ** 2),
    }


def percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("no values")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    idx = (len(ordered) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def process_rss_mb() -> float:
    # Linux: ru_maxrss is kilobytes.
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def hardware_metadata(device: torch.device, dtype: torch.dtype) -> dict:
    gpu_name = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
    cpu_name = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu_name = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "platform": platform.platform(),
        "cpu": cpu_name,
        "cpu_count": os.cpu_count(),
        "gpu": gpu_name,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
    }


def time_iterations(fn, device: torch.device, warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
        synchronize(device)
    samples = []
    for _ in range(iters):
        synchronize(device)
        start = time.perf_counter()
        fn()
        synchronize(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    return samples


def benchmark_config(
    name: str,
    model_kwargs: dict,
    batch_size: int,
    time_frames: int,
    segment_seconds: float,
    device: torch.device,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
    seed: int,
) -> dict:
    torch.manual_seed(seed)
    model = EncodecLatentModel(**model_kwargs).to(device=device, dtype=dtype)
    params = count_parameters(model)

    slots = (
        model_kwargs["context_length"] + model_kwargs["forward_context_length"] + 1
    )
    latent_dim = model_kwargs.get("latent_dim", 128)
    x = torch.randn(
        batch_size, slots, latent_dim, time_frames, device=device, dtype=dtype
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()

    model.eval()

    def forward_only():
        with torch.no_grad():
            model(x)

    fwd_ms = time_iterations(forward_only, device, warmup, iters)

    model.train()

    def forward_backward():
        model.zero_grad(set_to_none=True)
        y = model(x)
        y.pow(2).mean().backward()

    fwdbwd_ms = time_iterations(forward_backward, device, warmup, iters)

    if device.type == "cuda":
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_mem_kind = "cuda_peak_allocated_mb"
    else:
        peak_mem_mb = process_rss_mb()
        peak_mem_kind = "process_rss_mb"

    audio_seconds = batch_size * segment_seconds
    fwd_median = statistics.median(fwd_ms)
    fwdbwd_median = statistics.median(fwdbwd_ms)

    return {
        "name": name,
        "config": model_kwargs,
        "batch_size": batch_size,
        "slots": slots,
        "latent_frames": time_frames,
        "tokens": slots * time_frames,
        "segment_seconds": segment_seconds,
        "parameters": params,
        "forward_ms": {
            "median": fwd_median,
            "p95": percentile(fwd_ms, 0.95),
            "mean": statistics.mean(fwd_ms),
        },
        "forward_backward_ms": {
            "median": fwdbwd_median,
            "p95": percentile(fwdbwd_ms, 0.95),
            "mean": statistics.mean(fwdbwd_ms),
        },
        "throughput_audio_seconds_per_wall_second": {
            "forward": audio_seconds / (fwd_median / 1000.0),
            "forward_backward": audio_seconds / (fwdbwd_median / 1000.0),
        },
        "peak_memory_mb": peak_mem_mb,
        "peak_memory_kind": peak_mem_kind,
    }


def default_configs() -> list[tuple[str, dict, int]]:
    train_default = dict(
        latent_dim=128,
        context_length=12,
        forward_context_length=24,
        d_model=512,
        num_heads=8,
        num_layers=8,
        ff_mult=4,
        dropout=0.2,
        drop_path=0.05,
    )
    class_default = dict(
        latent_dim=128,
        context_length=4,
        forward_context_length=4,
        d_model=384,
        num_heads=6,
        num_layers=8,
        ff_mult=4,
        dropout=0.2,
        drop_path=0.05,
    )
    # Batch sizes chosen to fit a CPU VM; GPU runs can raise them.
    return [
        ("train_default", train_default, 1),
        ("class_default", class_default, 1),
    ]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--segment-seconds", type=float, default=DEFAULT_SEGMENT_SECONDS)
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--json-out", type=str, default=None)
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Run a single named config in-process. Used by the parent harness.",
    )
    parser.add_argument("--latent-frames", type=int, default=None)
    return parser.parse_args()


def print_row(row: dict) -> None:
    params = row["parameters"]
    print(
        f"params total={params['total']:,} trainable={params['trainable']:,} "
        f"memory_mb={params['memory_mb']:.3f}",
        flush=True,
    )
    print(
        f"forward median={row['forward_ms']['median']:.3f} ms "
        f"p95={row['forward_ms']['p95']:.3f} ms "
        f"rtf={row['throughput_audio_seconds_per_wall_second']['forward']:.3f}",
        flush=True,
    )
    print(
        f"forward+backward median={row['forward_backward_ms']['median']:.3f} ms "
        f"p95={row['forward_backward_ms']['p95']:.3f} ms "
        f"rtf={row['throughput_audio_seconds_per_wall_second']['forward_backward']:.3f}",
        flush=True,
    )
    print(
        f"peak_memory {row['peak_memory_kind']}={row['peak_memory_mb']:.2f}",
        flush=True,
    )


def run_named_config(args, name: str, kwargs: dict, default_batch: int, time_frames: int):
    device = torch.device(args.device)
    dtype = torch.float32
    batch = args.batch_size if args.batch_size is not None else default_batch
    print(f"\n=== {name} batch={batch} ===", flush=True)
    row = benchmark_config(
        name=name,
        model_kwargs=kwargs,
        batch_size=batch,
        time_frames=time_frames,
        segment_seconds=args.segment_seconds,
        device=device,
        dtype=dtype,
        warmup=args.warmup,
        iters=args.iters,
        seed=args.seed,
    )
    print_row(row)
    return row


def main():
    args = parse_args()
    device = torch.device(args.device)
    dtype = torch.float32
    torch.manual_seed(args.seed)

    time_frames = (
        args.latent_frames
        if args.latent_frames is not None
        else latent_frames(args.segment_seconds, args.sample_rate)
    )
    configs = {name: (kwargs, batch) for name, kwargs, batch in default_configs()}

    if args.config is not None:
        if args.config not in configs:
            raise SystemExit(f"unknown config {args.config}")
        kwargs, default_batch = configs[args.config]
        row = run_named_config(args, args.config, kwargs, default_batch, time_frames)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(row) + "\n", encoding="utf-8")
        return row

    meta = hardware_metadata(device, dtype)
    results = {
        "metadata": meta,
        "seed": args.seed,
        "warmup": args.warmup,
        "iters": args.iters,
        "segment_seconds": args.segment_seconds,
        "sample_rate": args.sample_rate,
        "latent_frames": time_frames,
        "throughput_definition": (
            "audio seconds per wall-clock second, counting only the target "
            "segment (batch_size * segment_seconds), not the full context window"
        ),
        "benchmarks": [],
    }

    print("Liveify benchmark", flush=True)
    print(json.dumps(meta, indent=2), flush=True)
    print(
        f"latent_frames={time_frames} segment_seconds={args.segment_seconds} "
        f"sample_rate={args.sample_rate} seed={args.seed} "
        f"warmup={args.warmup} iters={args.iters}",
        flush=True,
    )

    with tempfile.TemporaryDirectory() as tmp:
        for name, kwargs, default_batch in default_configs():
            worker_json = Path(tmp) / f"{name}.json"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--seed",
                str(args.seed),
                "--warmup",
                str(args.warmup),
                "--iters",
                str(args.iters),
                "--segment-seconds",
                str(args.segment_seconds),
                "--sample-rate",
                str(args.sample_rate),
                "--device",
                str(device),
                "--config",
                name,
                "--latent-frames",
                str(time_frames),
                "--json-out",
                str(worker_json),
            ]
            if args.batch_size is not None:
                cmd.extend(["--batch-size", str(args.batch_size)])
            subprocess.run(cmd, check=True)
            row = json.loads(worker_json.read_text(encoding="utf-8"))
            results["benchmarks"].append(row)

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {out}", flush=True)

    return results


if __name__ == "__main__":
    main()
