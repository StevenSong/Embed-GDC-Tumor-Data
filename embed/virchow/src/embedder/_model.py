"""Virchow tile encoder.

Normalization and Virchow's embedding step (concat of the class token with the mean of
the patch tokens) are baked into the module, so it takes uint8 tiles and returns
(B, 2560) float32 embeddings. The wrapper itself stays eager -- only `self.virchow` is
compiled, by `_pipeline.compile_model` -- and the caller runs it under autocast.

An optional per-slide stain transform (`_stain`) is applied first, in float32 with
autocast off, so the colour maths never runs at half precision.

Source: https://huggingface.co/paige-ai/Virchow
"""

import timm
import torch
import torch.nn as nn
from timm.layers.mlp import SwiGLUPacked

from ._stain import apply_torch

HF_HUB_ID = "hf-hub:paige-ai/Virchow"
TILE_PX = 224
TILE_UM = 112  # Virchow works at 20x i.e. 0.5 MPP
TARGET_MPP = TILE_UM / TILE_PX
EMBED_DIM = 2560
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class WrappedVirchow(nn.Module):
    """
    Expects 224x224 px (20x @ 0.5MPP) RGB input images as uint8 Tensor of shape (B, C, H, W),
    where B is batch size, C = 3 channels (ordered RGB), and H = W = 224.
    """

    def __init__(self):
        super().__init__()
        self.virchow = timm.create_model(
            HF_HUB_ID,
            pretrained=True,
            mlp_layer=SwiGLUPacked,
            act_layer=torch.nn.SiLU,
        )

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x, stain: tuple[torch.Tensor, ...] | None = None):
        x = x.float()
        if stain is not None:
            # `_stain` works over a trailing channel axis. The pipeline's input is
            # a channels_last (B, H, W, C) buffer viewed as (B, C, H, W), so both
            # permutes are free views and the result comes back with the same
            # strides -- which matters, since dynamo guards the compiled graph on
            # them and a mismatch would compile a second one
            with torch.autocast(device_type=x.device.type, enabled=False):
                x = apply_torch(x.permute(0, 2, 3, 1), stain).permute(0, 3, 1, 2)
        x = (x / 255.0 - self.mean) / self.std  # (B, 3, 224, 224)
        x = self.virchow(x)  # (B, 257, 1280)

        cls_emb = x[:, 0]  # (B, 1280)
        patch_embs = x[:, 1:]  # (B, 256, 1280)

        # concatenate class token and average pool of patch tokens
        x = torch.cat([cls_emb, patch_embs.mean(1)], dim=-1)  # (B, 2560)

        return x
