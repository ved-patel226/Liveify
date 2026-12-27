# Liveify

Liveify maps studio audio onto live-performance audio. The current model, `EncodecLatentModel`, is a residual transformer over Encodec 24 kHz latents. Training consumes paired studio/live files, encodes hop-grid segments with Encodec, and predicts the live latent for a target segment from past live context plus studio lookahead.

No trained checkpoint is included in this repository.

## Architecture

`EncodecLatentModel` (`src/models.py`):

1. Project 128-d Encodec latents to `d_model`.
2. Add slot-type embeddings: past live (`0`), target (`1`), future studio (`2`).
3. Apply rotary positional encoding.
4. Run `num_layers` pre-norm self-attention blocks (`SelfAttentionBlock`).
5. Read the last slot, project back to 128-d, add the residual studio target, clamp to `[-10, 10]`.

Input shape: `(batch, slots, 128, latent_frames)`.
Output shape: `(batch, 128, latent_frames)`.

Slot layout:

```
[past live × context_length | future studio × forward_context_length | studio target]
```

`src/train.py` defaults:

| Parameter | Default |
|---|---|
| `latent_dim` | 128 |
| `d_model` | 512 |
| `num_heads` | 8 |
| `latent_layers` | 8 |
| `ff_mult` | 4 |
| `dropout` | 0.2 |
| `drop_path` | 0.05 |
| `context_length` | 12 |
| `forward_context_length` | 24 |
| slots | 37 |

Constructor defaults on `EncodecLatentModel` (smaller): `d_model=384`, `num_heads=6`, `num_layers=8`, `context_length=4`, `forward_context_length=4` (9 slots).

The output projection is zero-initialized, so an untrained model returns the clamped studio target.

## Data pipeline

Implemented in `src/dataset_utils/dataset.py` and `src/train.py`:

1. Load paired files with matching names from `studio_dir` and `live_dir`.
2. Resample to `--sample_rate` (default 24000 Hz), mono.
3. Align each pair with chroma-CQT DTW.
4. Slice 0.5 s segments with 0.75 overlap (hop = 0.125 s).
5. Encode each hop-grid segment with Encodec 24 kHz at bandwidth 6.0 after peak normalization.
6. Assemble context windows from the cached latent grids.

Training mix: past slots are live latents; future and target slots are studio latents. The loss is L1 plus cosine distance on the predicted live target latent. Optional decode loss adds multi-scale STFT after Encodec decoding.

The first training run downloads Encodec weights and encodes the dataset. Later runs still rebuild latents in memory; this code does not persist a latent cache to disk.

## Installation

Python 3.9+ and `ffmpeg` on `PATH`.

```bash
git clone https://github.com/ved-patel226/Liveify.git
cd Liveify
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins `torch==2.10.0`. For CUDA 12.8:

```bash
pip install torch==2.10.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Dataset

Place paired files with identical names:

```
datasetv2/
├── studio/
│   └── song.wav
└── live/
    └── song.wav
```

Default training paths are `../datasetv2/studio` and `../datasetv2/live`, relative to the process working directory.

Download helpers live in `src/dataset_utils/`. They use `yt-dlp` and are not required for tests or the benchmark.

## Training

```bash
python src/train.py \
  --studio_dir ./datasetv2/studio \
  --live_dir ./datasetv2/live \
  --logger tensorboard \
  --batch_size 32 \
  --segment_duration 0.5 \
  --context_length 12 \
  --forward_context_length 24 \
  --max_epochs 100 \
  --learning_rate 3e-4
```

`--logger` defaults to `wandb`. Use `--logger tensorboard` to log locally:

```bash
tensorboard --logdir ./logs
```

### CLI flags

Values below are `src/train.py` defaults.

**Data**

- `--studio_dir` (default: `../datasetv2/studio`)
- `--live_dir` (default: `../datasetv2/live`)
- `--sample_rate` (default: 24000)
- `--segment_duration` (default: 0.5)
- `--segment_overlap` (default: 0.75)
- `--context_length` (default: 12)
- `--forward_context_length` (default: 24)
- `--train_split` (default: 0.85)
- `--encodec_bandwidth` (default: 6.0)
- `--num_workers` (default: 10)

**Optimization**

- `--batch_size` (default: 32)
- `--learning_rate` (default: 3e-4)
- `--max_epochs` (default: -1, Lightning unlimited)
- `--accumulate_grad_batches` (default: 32)
- `--precision` (default: `bf16-mixed`; choices: `32`, `16`, `bf16`, `16-mixed`, `bf16-mixed`)
- `--patience` (default: 1000) is parsed and unused. Early stopping is not implemented.

**Model**

- `--d_model` (default: 512)
- `--num_heads` (default: 8)
- `--latent_layers` (default: 8)
- `--ff_mult` (default: 4)
- `--dropout` (default: 0.2)
- `--drop_path` (default: 0.05)

**Logging / checkpoints**

- `--checkpoint_dir` (default: `./checkpoints`)
- `--log_dir` (default: `./logs`)
- `--logger` (default: `wandb`)
- `--wandb_project` (default: `liveify`)
- `--wandb_run_name` (default: none)
- `--resume_from` (default: none)

`src/sweep.py` starts a Weights & Biases sweep over a subset of these flags.

## Inference

`EncodecLatentModel.generate_autoregressive` rebuilds the training window at each step and calls `forward`. Decoding is deterministic. There is no checkpoint loader CLI in the current tree.

`EncodecLatentLightningModule.generate` accepts studio latents `(B, S, C, T)` or segmented audio `(B, S, L)`.

## Testing

Tests use synthetic tensors and WAV files. They do not download datasets, Encodec weights, or Whisper models.

```bash
python -m pytest
```

Verified on this branch: **22 passed**.

Coverage:

- Forward/backward shapes, `[-10, 10]` output range, finite non-zero gradients
- Zero-init residual equals the clamped target slot
- Slot flatten/unflatten roundtrip and slot-type labels
- Autoregressive generation shapes
- Peak-normalization invariants
- `PrecomputedLatentDataset` slot layout
- `StudioLiveDataset` load of synthetic WAV pairs
- Rotary encoding shape and multi-scale STFT identity loss
- `src/train.py` CLI defaults

`test.py` in the repository root is an unrelated combinatorial script, not the test suite.

## Verified Specs & Benchmarks

Measured with:

```bash
python benchmarks/benchmark.py --seed 0 --warmup 5 --iters 20
```

The harness builds `EncodecLatentModel` only. Inputs are synthetic latents with the Encodec 24 kHz frame count for a 0.5 s segment (**38 frames**, measured with `EncodecModel.encodec_model_24khz(pretrained=False)`). Batch size is 1. Each config runs in a fresh process so peak RSS is not inherited.

Throughput is target-segment audio seconds per wall-clock second: `batch_size * 0.5 / latency_seconds`. It does not count the full context window.

### Environment

| Item | Value |
|---|---|
| CPU | Intel(R) Xeon(R) Processor, 4 cores |
| GPU | none (`torch.cuda.is_available() == False`) |
| Python | 3.12.3 |
| PyTorch | 2.10.0+cpu |
| Device / dtype | CPU / float32 |
| OS | Linux 6.12.120+ x86_64 |

### Results

| Config | Params (total / trainable) | Param memory | Tokens | Forward median / p95 | Forward+backward median / p95 | Forward audio s / wall s | Peak RSS |
|---|---|---|---|---|---|---|---|
| `train.py` defaults | 25,353,344 / 25,353,344 | 96.715 MB | 1406 | 12626.766 / 22679.904 ms | 35978.699 / 48357.006 ms | 0.040 | 2652.75 MB |
| `EncodecLatentModel()` defaults | 14,296,448 / 14,296,448 | 54.537 MB | 342 | 1720.197 / 3484.207 ms | 3436.976 / 10386.647 ms | 0.291 | 653.09 MB |

`train.py` defaults: `d_model=512`, 8 heads, 8 layers, 37 slots × 38 frames.
Constructor defaults: `d_model=384`, 6 heads, 8 layers, 9 slots × 38 frames.

These timings are CPU float32 on this VM. They are not GPU numbers, and they are not audio-quality scores.

## Limitations

- No trained checkpoint is in the repository, so reconstruction quality is unmeasured.
- Tests and the benchmark do not run Encodec encode/decode or Whisper.
- `--patience` has no effect.
- Default `--logger wandb` requires a W&B login.
- Default training batch size 32 was not timed here; the CPU VM ran batch size 1.

## Acknowledgments

- [Encodec](https://github.com/facebookresearch/encodec) for the 24 kHz neural codec
- [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/) for training
- [librosa](https://librosa.org/) for audio I/O and alignment features
