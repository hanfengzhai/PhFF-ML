"""Shared helpers for Seq2One benchmark backbones."""

import torch


def align_hidden(hidden, x_enc):
    if hidden is None:
        return torch.zeros_like(x_enc)
    if hidden.shape != x_enc.shape:
        raise ValueError(
            f"Hidden state shape {tuple(hidden.shape)} does not match encoder "
            f"output shape {tuple(x_enc.shape)}; pass hidden=None to auto-initialise.")
    return hidden


def validate_seq_input(x_seq, in_channels):
    B, T, C, H, W = x_seq.shape
    assert C == in_channels, f"Input must have {in_channels} channel(s), got {C}"
    assert H % 2 == 0 and W % 2 == 0, (
        f"Spatial dims must be even (got H={H}, W={W}); encoder uses stride-2 conv.")
    return B, T, H, W
