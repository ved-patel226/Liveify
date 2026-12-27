import pytest
import torch
from einops import rearrange

from models import EncodecLatentModel


CONFIGS = [
    dict(
        latent_dim=128,
        context_length=2,
        forward_context_length=2,
        d_model=32,
        num_heads=4,
        num_layers=2,
        ff_mult=2,
        dropout=0.0,
        drop_path=0.0,
    ),
    dict(
        latent_dim=128,
        context_length=4,
        forward_context_length=4,
        d_model=64,
        num_heads=4,
        num_layers=2,
        ff_mult=2,
        dropout=0.0,
        drop_path=0.0,
    ),
    dict(
        latent_dim=128,
        context_length=3,
        forward_context_length=1,
        d_model=48,
        num_heads=6,
        num_layers=1,
        ff_mult=2,
        dropout=0.0,
        drop_path=0.0,
    ),
]


def _slots(cfg):
    return cfg["context_length"] + cfg["forward_context_length"] + 1


def _input(cfg, batch=2, time=8):
    return torch.randn(batch, _slots(cfg), cfg["latent_dim"], time)


@pytest.mark.parametrize("cfg", CONFIGS)
def test_forward_shape_and_range(cfg):
    model = EncodecLatentModel(**cfg)
    model.eval()
    x = _input(cfg)
    y = model(x)
    assert y.shape == (x.shape[0], cfg["latent_dim"], x.shape[-1])
    assert torch.isfinite(y).all()
    assert y.min() >= -10.0
    assert y.max() <= 10.0


@pytest.mark.parametrize("cfg", CONFIGS)
def test_zero_init_residual_matches_clamped_target(cfg):
    """Output projection is zero-initialized, so a fresh model returns the target slot."""
    model = EncodecLatentModel(**cfg)
    model.eval()
    x = _input(cfg)
    y = model(x)
    expected = x[:, -1].clamp(-10.0, 10.0)
    torch.testing.assert_close(y, expected)


@pytest.mark.parametrize("cfg", CONFIGS)
def test_backward_gradient_flow(cfg):
    model = EncodecLatentModel(**cfg)
    model.train()
    x = _input(cfg)
    y = model(x)
    loss = y.pow(2).mean()
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads, "model has no trainable parameters"
    assert all(g is not None for g in grads)
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


@pytest.mark.parametrize("cfg", CONFIGS)
def test_slot_flatten_roundtrip(cfg):
    x = _input(cfg, batch=3, time=7)
    tokens = rearrange(x, "b s c t -> b (s t) c")
    restored = rearrange(tokens, "b (s t) c -> b s c t", s=x.shape[1], t=x.shape[-1])
    torch.testing.assert_close(restored, x)
    assert tokens.shape == (3, x.shape[1] * x.shape[-1], cfg["latent_dim"])


def test_slot_types_mark_past_future_and_target():
    model = EncodecLatentModel(
        context_length=3,
        forward_context_length=2,
        d_model=32,
        num_heads=4,
        num_layers=1,
    )
    types = model._build_slot_types(batch_size=2, S=6, device=torch.device("cpu"))
    assert types.shape == (2, 6)
    assert torch.equal(types[0], torch.tensor([0, 0, 0, 2, 2, 1]))


def test_generate_autoregressive_shape():
    cfg = CONFIGS[0]
    model = EncodecLatentModel(**cfg)
    model.eval()
    n_steps = 3
    studio = torch.randn(
        2,
        n_steps + cfg["forward_context_length"],
        cfg["latent_dim"],
        8,
    )
    generated = model.generate_autoregressive(studio, n_steps=n_steps)
    assert generated.shape == (2, n_steps, cfg["latent_dim"], 8)
    assert torch.isfinite(generated).all()
    assert generated.min() >= -10.0
    assert generated.max() <= 10.0


def test_invalid_head_config_raises():
    with pytest.raises(ValueError, match="divisible"):
        EncodecLatentModel(d_model=30, num_heads=8)
