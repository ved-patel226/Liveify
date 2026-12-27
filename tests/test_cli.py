import sys

from train import parse_args


def test_train_cli_defaults_match_wired_model(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train.py"])
    args = parse_args()
    assert args.sample_rate == 24000
    assert args.segment_duration == 0.5
    assert args.segment_overlap == 0.75
    assert args.context_length == 12
    assert args.forward_context_length == 24
    assert args.train_split == 0.85
    assert args.encodec_bandwidth == 6.0
    assert args.batch_size == 32
    assert args.learning_rate == 3e-4
    assert args.max_epochs == -1
    assert args.accumulate_grad_batches == 32
    assert args.precision == "bf16-mixed"
    assert args.d_model == 512
    assert args.num_heads == 8
    assert args.ff_mult == 4
    assert args.drop_path == 0.05
    assert args.dropout == 0.2
    assert args.latent_layers == 8
    assert args.logger == "wandb"
