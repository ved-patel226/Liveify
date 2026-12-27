import numpy as np
import pytest
import soundfile as sf
import torch

from dataset_utils.dataset import PrecomputedLatentDataset, StudioLiveDataset
from model_utils import MultiScaleSTFTLoss, RotaryPositionalEncoding, peak_normalize


def test_peak_normalize_unit_peak_and_silence():
    wav = torch.tensor([[0.0, -0.25, 0.5, -0.1], [0.0, 0.0, 0.0, 0.0]])
    normed = peak_normalize(wav)
    assert normed.shape == wav.shape
    torch.testing.assert_close(normed[0].abs().max(), torch.tensor(1.0))
    torch.testing.assert_close(normed[1], torch.zeros(4))
    torch.testing.assert_close(normed[0, 2], torch.tensor(1.0))


def test_peak_normalize_preserves_sign_and_is_scale_invariant():
    wav = torch.linspace(-2.0, 2.0, 16).unsqueeze(0)
    a = peak_normalize(wav)
    b = peak_normalize(wav * 3.7)
    torch.testing.assert_close(a, b)
    assert torch.equal(a.sign(), wav.sign())


def test_precomputed_latent_slot_layout():
    context_length = 2
    forward_context_length = 2
    n_grid, channels, time = 8, 4, 3
    studio = torch.arange(n_grid * channels * time, dtype=torch.float32).reshape(
        n_grid, channels, time
    )
    live = studio + 1000
    ds = PrecomputedLatentDataset(
        pairs=[("studio.wav", "live.wav")],
        studio_grids=[studio],
        live_grids=[live],
        context_length=context_length,
        forward_context_length=forward_context_length,
        segments_per_song=n_grid,
    )

    # Target grid index 3: past live/studio at 1,2; future studio at 4,5; target at 3.
    item = ds[3]
    s = item["studio_latents"]
    l = item["live_latents"]
    total = context_length + forward_context_length + 1
    assert s.shape == (total, channels, time)
    assert l.shape == (total, channels, time)

    torch.testing.assert_close(s[0], studio[1])
    torch.testing.assert_close(s[1], studio[2])
    torch.testing.assert_close(l[0], live[1])
    torch.testing.assert_close(l[1], live[2])
    torch.testing.assert_close(s[2], studio[4])
    torch.testing.assert_close(s[3], studio[5])
    torch.testing.assert_close(l[2], torch.zeros(channels, time))
    torch.testing.assert_close(l[3], torch.zeros(channels, time))
    torch.testing.assert_close(s[-1], studio[3])
    torch.testing.assert_close(l[-1], live[3])


def test_studio_live_dataset_loads_synthetic_wavs(tmp_path):
    sr = 24000
    duration = 0.25
    n_samples = int(sr * 1.5)
    t = np.arange(n_samples) / sr
    studio_audio = 0.4 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    live_audio = 0.3 * np.sin(2 * np.pi * 220 * t + 0.2).astype(np.float32)

    studio_dir = tmp_path / "studio"
    live_dir = tmp_path / "live"
    studio_dir.mkdir()
    live_dir.mkdir()
    sf.write(studio_dir / "pair.wav", studio_audio, sr)
    sf.write(live_dir / "pair.wav", live_audio, sr)

    ds = StudioLiveDataset(
        studio_dir=str(studio_dir),
        live_dir=str(live_dir),
        segment_duration=duration,
        context_length=1,
        forward_context_length=1,
        sr=sr,
        segment_overlap=0.0,
    )
    assert len(ds.pairs) == 1
    assert len(ds) >= 1

    item = ds[0]
    total_slots = 1 + 1 + 1
    segment_samples = int(duration * sr)
    assert item["studio_audio"].shape == (total_slots, segment_samples)
    assert item["live_audio"].shape == (total_slots, segment_samples)
    assert torch.isfinite(item["studio_audio"]).all()
    assert torch.isfinite(item["live_audio"]).all()
    assert item["studio_audio"].abs().max() <= 1.0 + 1e-4
    assert item["live_audio"].abs().max() <= 1.0 + 1e-4


def test_rotary_positional_encoding_preserves_shape():
    enc = RotaryPositionalEncoding(d_model=16, max_len=64)
    x = torch.randn(2, 11, 16)
    y = enc(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_multiscale_stft_loss_zero_for_identical_audio():
    loss_fn = MultiScaleSTFTLoss(fft_sizes=(64, 128), hop_divisor=4)
    audio = torch.randn(2, 1, 512)
    loss = loss_fn(audio, audio)
    assert torch.isfinite(loss)
    assert float(loss) == pytest.approx(0.0, abs=1e-6)
