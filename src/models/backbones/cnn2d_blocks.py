"""Shared CNN2D encoder/decoder blocks (matches production CNN2D_ConvGRU)."""

import torch.nn as nn


def build_cnn2d_encoder(in_channels, c_hid):
    return nn.Sequential(
        nn.Conv2d(in_channels, 32, 3, 1, 1), nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
        nn.Conv2d(32, c_hid, 3, 2, 1), nn.GroupNorm(8, c_hid), nn.ReLU(inplace=True),
        nn.Conv2d(c_hid, c_hid, 3, 1, 1), nn.GroupNorm(8, c_hid), nn.ReLU(inplace=True),
    )


def build_cnn2d_decoder(c_hid, out_channels):
    return nn.Sequential(
        nn.ConvTranspose2d(c_hid, 32, 2, 2), nn.GroupNorm(8, 32), nn.ReLU(inplace=True),
        nn.Conv2d(32, 16, 3, padding=1), nn.GroupNorm(8, 16), nn.ReLU(inplace=True),
        nn.Conv2d(16, out_channels, 3, padding=1),
    )
