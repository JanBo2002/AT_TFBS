"""Shared model and model components for every configuration."""
from __future__ import annotations

import math
import csv
import hashlib
import json
import re
from dataclasses import dataclass, fields
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


SCRIPT_VERSION = '5.14.0-random-head'

if torch.version.hip is not None:
    print("ROCm detected: forcing mathematical SDPA backend")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


# Model components
# ----------------

ActivationName = Literal["relu", "gelu", "silu"]
NormalizationName = Literal["rmsbatch", "group"]
PoolingName = Literal["max", "avg", "attention"]


def make_activation(name: ActivationName) -> nn.Module:
    """Create a fresh activation module for one network location."""
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unknown activation: {name}")


class DropPath(nn.Module):
    """Stochastic depth: drops a whole residual branch per sample during training.

    Kept branches are rescaled by 1/(1 - rate). At rate 0 (the default) the
    module is a pure pass-through and consumes no random numbers.
    """

    def __init__(self, rate: float = 0.0) -> None:
        super().__init__()
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0.0 <= rate < 1.0:
            raise ValueError("stochastic_depth must be a number in [0, 1)")
        self.rate = float(rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rate == 0.0 or not self.training:
            return x
        keep = 1.0 - self.rate
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep).div_(keep)
        return x * mask

    def extra_repr(self) -> str:
        return f"rate={self.rate}"


class RMSBatchNorm1d(nn.Module):
    """Channel-wise RMS normalization without mean subtraction.

    This follows the high-level behavior described for AlphaGenome: trainable
    scale/offset and an exponential moving average of per-channel variance used
    during inference. Input shape is [B, C, L].
    """

    def __init__(self, channels: int, eps: float = 1e-5, ema_decay: float = 0.9) -> None:
        super().__init__()
        self.eps = eps
        self.ema_decay = ema_decay
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.register_buffer("running_mean_square", torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"RMSBatchNorm1d expects [B,C,L], got {tuple(x.shape)}")
        if self.training:
            mean_square = x.float().pow(2).mean(dim=(0, 2))
            with torch.no_grad():
                self.running_mean_square.mul_(self.ema_decay).add_(
                    mean_square.detach(), alpha=1.0 - self.ema_decay
                )
        else:
            mean_square = self.running_mean_square
        normalized = x / torch.sqrt(mean_square.to(dtype=x.dtype)[None, :, None] + self.eps)
        return normalized * self.weight[None, :, None] + self.bias[None, :, None]


class RMSNormChannels(nn.Module):
    """Per-position RMS normalization across channels for [B,C,L] tensors."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.float().pow(2).mean(dim=1, keepdim=True) + self.eps)
        normalized = x / rms.to(dtype=x.dtype)
        return normalized * self.weight[None, :, None] + self.bias[None, :, None]


class WSConv1d(nn.Conv1d):
    """1D convolution with per-output-channel weight standardization."""

    def __init__(self, *args: Any, ws_eps: float = 1e-5, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.ws_eps = ws_eps
        self.gain = nn.Parameter(torch.ones(self.out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        reduce_dims = tuple(range(1, weight.ndim))
        mean = weight.mean(dim=reduce_dims, keepdim=True)
        variance = weight.var(dim=reduce_dims, unbiased=False, keepdim=True)
        standardized = (weight - mean) / torch.sqrt(variance + self.ws_eps)
        fan_in = (self.in_channels // self.groups) * self.kernel_size[0]
        standardized = standardized * (self.gain[:, None, None] / math.sqrt(fan_in))
        return F.conv1d(
            x,
            standardized,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


def make_norm(kind: NormalizationName, channels: int, groups: int = 8) -> nn.Module:
    """Channel normalization for ConvBlock: batch/EMA RMS statistics or per-sequence GroupNorm."""
    if kind == "rmsbatch":
        return RMSBatchNorm1d(channels)
    if kind == "group":
        if type(groups) is not int or groups < 1 or channels % groups:
            raise ValueError(f"norm_groups={groups!r} must be a positive divisor of every channel count ({channels} channels)")
        return nn.GroupNorm(groups, channels)
    raise ValueError(f"Unknown normalization: {kind}")


class ConvBlock(nn.Module):
    """Norm -> activation -> standardized Conv1D (or pointwise Linear).

    The default normalization is the original RMSBatchNorm1d (batch statistics in
    training, EMA statistics in evaluation); "group" uses nn.GroupNorm, i.e.
    statistics of the sequence itself in both modes.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        groups: int = 1,
        activation: ActivationName = "relu",
        norm: NormalizationName = "rmsbatch",
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("Only odd kernel sizes are supported for same padding")
        self.norm = make_norm(norm, in_channels, norm_groups)
        self.activation = make_activation(activation)
        padding = dilation * (kernel_size - 1) // 2
        if kernel_size == 1:
            self.conv: nn.Module = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.conv = WSConv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                dilation=dilation,
                padding=padding,
                groups=groups,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.activation(self.norm(x)))


def pad_or_crop_channels(x: torch.Tensor, channels: int) -> torch.Tensor:
    current = x.shape[1]
    if current == channels:
        return x
    if current > channels:
        return x[:, :channels, :]
    return F.pad(x, (0, 0, 0, channels - current), mode="constant", value=0.0)


MotifActivation = Literal["none", "exp"]

# Upper bound of the pre-activation for the exponential first layer. exp(10)
# stays finite in float16 under AMP; the bound only acts as a safety net.
MOTIF_EXP_CLAMP = 10.0


class MotifConv1d(nn.Module):
    """Parallel 9-/12-bp input filters with a shared output length and channel budget.

    activation="exp" applies an exponential activation to the first-layer output
    (Koo & Ploenzke 2021), which favours complete PWM-like motifs per filter.
    rc_sharing=True learns half of each branch's filters and derives the other
    half as their reverse complements, so the first-layer feature set is strand
    symmetric by construction. Both options are off by default and then leave
    the original computation untouched.
    """

    def __init__(
        self, out_channels: int = 64, kernels: Sequence[int] = (9, 12),
        activation: MotifActivation = "none", rc_sharing: bool = False,
    ) -> None:
        super().__init__()
        self.kernels = tuple(kernels)
        if not self.kernels or any(not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in self.kernels):
            raise ValueError("Input kernels must be a nonempty tuple of positive integers")
        if out_channels < len(self.kernels):
            raise ValueError("At least one output channel per motif branch is required")
        if activation not in ("none", "exp"):
            raise ValueError(f"Unknown motif activation: {activation}")
        if type(rc_sharing) is not bool:
            raise ValueError("rc_sharing must be true or false")
        self.activation = activation
        self.rc_sharing = rc_sharing
        base, remainder = divmod(out_channels, len(self.kernels))
        widths = [base + int(i < remainder) for i in range(len(self.kernels))]
        if rc_sharing and any(width % 2 for width in widths):
            raise ValueError("rc_sharing needs an even channel budget per motif branch")
        self.branches = nn.ModuleList([
            nn.Conv1d(4, width // 2 if rc_sharing else width, kernel_size=kernel)
            for width, kernel in zip(widths, self.kernels)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        for kernel, conv in zip(self.kernels, self.branches, strict=True):
            # Same output length, also for the even kernel: 12 bp -> 5 left, 6 right.
            left = (kernel - 1) // 2
            padded = F.pad(x, (left, kernel - 1 - left))
            if self.rc_sharing:
                # A<->T, C<->G and reversed positions: the reverse-complement filter.
                reverse = conv.weight.flip(dims=(1, 2))
                outputs.append(F.conv1d(padded, conv.weight, conv.bias))
                outputs.append(F.conv1d(padded, reverse, conv.bias))
            else:
                outputs.append(conv(padded))
        out = torch.cat(outputs, dim=1)
        if self.activation == "exp":
            out = torch.exp(out.float().clamp(max=MOTIF_EXP_CLAMP)).to(out.dtype)
        return out


class DNAEmbedder(nn.Module):
    """Parallel input filters followed by configurable 5-bp residual refinements."""

    def __init__(
        self, out_channels: int = 64, activation: ActivationName = "relu",
        kernels: Sequence[int] = (9, 12),
        residual_blocks: int = 1,
        motif_activation: MotifActivation = "none", motif_rc_sharing: bool = False,
        norm: NormalizationName = "rmsbatch", norm_groups: int = 8, drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        if type(residual_blocks) is not int or residual_blocks < 0:
            raise ValueError("residual_blocks must be a nonnegative integer")
        self.residual_blocks = residual_blocks
        self.initial = MotifConv1d(out_channels, kernels, motif_activation, motif_rc_sharing)
        # Preserve the original parameter names and initialization order at depth 1.
        self.residual = ConvBlock(
            out_channels, out_channels, kernel_size=5, activation=activation, norm=norm, norm_groups=norm_groups,
        ) if residual_blocks else nn.Identity()
        self.additional_residuals = nn.ModuleList([
            ConvBlock(out_channels, out_channels, kernel_size=5, activation=activation, norm=norm, norm_groups=norm_groups)
            for _ in range(max(0, residual_blocks - 1))
        ])
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.initial(x)
        if self.residual_blocks:
            out = out + self.drop_path(self.residual(out))
        for block in self.additional_residuals:
            out = out + self.drop_path(block(out))
        return out


class DownresBlock(nn.Module):
    """AlphaGenome-style two-stage residual block with channel expansion."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: ActivationName = "relu",
        norm: NormalizationName = "rmsbatch",
        norm_groups: int = 8,
        drop_path: float = 0.0,
        kernel_size: int = 5,
        dilation: int = 1,
        blocks: int = 2,
        depthwise: bool = False,
    ) -> None:
        super().__init__()
        self.first = ConvBlock(
            in_channels, out_channels, kernel_size=kernel_size, dilation=dilation, activation=activation,
            norm=norm, norm_groups=norm_groups,
            groups=in_channels if depthwise and in_channels == out_channels else 1,
        )
        self.second = ConvBlock(
            out_channels, out_channels, kernel_size=kernel_size, dilation=dilation, activation=activation,
            norm=norm, norm_groups=norm_groups,
            groups=out_channels if depthwise else 1,
        ) if blocks == 2 else None
        self.out_channels = out_channels
        # Stochastic depth only on true identity residuals: the channel-changing
        # first branch has no identity to fall back to and is never dropped.
        self.drop_path = DropPath(drop_path)
        self.drop_first = in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        first = self.first(x)
        if self.drop_first:
            first = self.drop_path(first)
        out = first + pad_or_crop_channels(x, self.out_channels)
        if self.second is None:
            return out
        return out + self.drop_path(self.second(out))


class ConvNeXtBlock(nn.Module):
    """1D ConvNeXt block: depthwise conv 7 -> LayerNorm -> MLP (x4, GELU) -> layer scale, residual."""

    def __init__(self, channels: int, kernel_size: int = 7, dilation: int = 1, drop_path: float = 0.0) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(channels, channels, kernel_size, padding=dilation * (kernel_size - 1) // 2,
                                   dilation=dilation, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.expand = nn.Linear(channels, 4 * channels)
        self.project = nn.Linear(4 * channels, channels)
        self.gamma = nn.Parameter(torch.full((channels,), 1e-6))
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.project(F.gelu(self.expand(self.norm(self.depthwise(x).transpose(1, 2)))))
        return x + self.drop_path((self.gamma * y).transpose(1, 2))


class ConvNeXtDownBlock(nn.Module):
    """Encoder stage of ConvNeXt blocks; a 1x1 projection adapts the width where it changes."""

    def __init__(self, in_channels: int, out_channels: int, blocks: int = 2, dilation: int = 1,
                 drop_path: float = 0.0) -> None:
        super().__init__()
        self.projection = nn.Conv1d(in_channels, out_channels, kernel_size=1) \
            if in_channels != out_channels else nn.Identity()
        self.blocks = nn.ModuleList([ConvNeXtBlock(out_channels, dilation=dilation, drop_path=drop_path)
                                     for _ in range(blocks)])
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.projection(x)
        for block in self.blocks:
            x = block(x)
        return x


class UpresBlock(nn.Module):
    """MAA decoder block with optional nearest-repeat upsampling and U-Net skip."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: ActivationName = "relu",
        upsample: bool = True,
        norm: NormalizationName = "rmsbatch",
        norm_groups: int = 8,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.reduce = ConvBlock(
            in_channels, out_channels, kernel_size=5, activation=activation, norm=norm, norm_groups=norm_groups,
        )
        self.skip_projection = ConvBlock(
            out_channels, out_channels, kernel_size=1, activation=activation, norm=norm, norm_groups=norm_groups,
        )
        self.refine = ConvBlock(
            out_channels, out_channels, kernel_size=5, activation=activation, norm=norm, norm_groups=norm_groups,
        )
        self.out_channels = out_channels
        self.upsample = bool(upsample)
        self.residual_scale = nn.Parameter(torch.tensor(0.9, dtype=torch.float32))
        # As in DownresBlock: only same-width residual branches are dropped.
        self.drop_path = DropPath(drop_path)
        self.drop_reduce = in_channels == out_channels

    def forward(self, x: torch.Tensor, unet_skip: torch.Tensor) -> torch.Tensor:
        reduced = self.reduce(x)
        if self.drop_reduce:
            reduced = self.drop_path(reduced)
        out = reduced + pad_or_crop_channels(x, self.out_channels)
        if self.upsample:
            out = F.interpolate(out, scale_factor=2, mode="nearest")
        out = out * self.residual_scale
        if out.shape[-1] != unet_skip.shape[-1]:
            raise ValueError(
                f"Decoder/skip length mismatch: {out.shape[-1]} vs {unet_skip.shape[-1]}"
            )
        out = out + self.skip_projection(unet_skip)
        return out + self.drop_path(self.refine(out))


class SwiGLU(nn.Module):
    """Gated FFN W2(SiLU(W1 x) * W3 x) over the channel axis."""

    def __init__(self, channels: int, hidden: int, dropout: float, channels_last: bool) -> None:
        super().__init__()
        if channels_last:
            self.gate = nn.Linear(channels, 2 * hidden)
            self.out = nn.Linear(hidden, channels)
        else:
            self.gate = nn.Conv1d(channels, 2 * hidden, kernel_size=1)
            self.out = nn.Conv1d(hidden, channels, kernel_size=1)
        self.dropout_hidden = nn.Dropout(dropout)
        self.dropout_out = nn.Dropout(dropout)
        self.axis = -1 if channels_last else 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = self.gate(x).chunk(2, dim=self.axis)
        return self.dropout_out(self.out(self.dropout_hidden(F.silu(gate) * value)))


class RecurrentBlock(nn.Module):
    """Bidirectional LSTM over the bottleneck tokens, pre-norm and residual."""

    def __init__(self, channels: int, dropout: float = 0.1, drop_path: float = 0.0) -> None:
        super().__init__()
        if channels % 2:
            raise ValueError("channels must be even for the bidirectional LSTM")
        self.norm = nn.LayerNorm(channels)
        self.lstm = nn.LSTM(channels, channels // 2, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence = x.transpose(1, 2)
        # The LSTM always runs in float32 (64 tokens are cheap); some backends lack half-precision LSTM kernels.
        with torch.autocast(device_type=x.device.type, enabled=False):
            recurrent, _ = self.lstm(self.norm(sequence.float()).contiguous())
        sequence = sequence + self.drop_path(self.dropout(recurrent.to(sequence.dtype)))
        return sequence.transpose(1, 2)


class DilatedConvBlock(nn.Module):
    """Pre-norm residual block with one full dilated convolution (kernel 3)."""

    def __init__(self, channels: int, dilation: int, dropout: float = 0.1, activation: ActivationName = "relu",
                 drop_path: float = 0.0, kernel_size: int = 3) -> None:
        super().__init__()
        self.norm = RMSNormChannels(channels)
        self.activation = make_activation(activation)
        self.conv = WSConv1d(channels, channels, kernel_size=kernel_size,
                             padding=dilation * (kernel_size - 1) // 2, dilation=dilation)
        self.dropout = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop_path(self.dropout(self.conv(self.activation(self.norm(x)))))


class QueryReadout(nn.Module):
    """Learnable queries cross-attend to the bottleneck tokens; the logit is the LogSumExp of per-query scores.

    Set keep_attention to True (e.g. via query_attention_maps) to keep the head-averaged attention weights
    [B, queries, tokens] and the per-query scores of the last forward pass.
    """

    def __init__(self, channels: int, queries: int = 8, num_heads: int = 4, ffn_channels: int = 256,
                 dropout: float = 0.1, activation: ActivationName = "relu") -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(1, queries, channels))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.norm_tokens = nn.LayerNorm(channels)
        self.norm_queries = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, num_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, ffn_channels),
            make_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(ffn_channels, channels),
            nn.Dropout(dropout),
        )
        self.norm_out = nn.LayerNorm(channels)
        self.score = nn.Linear(channels, 1)
        self.keep_attention = False
        self.last_attention = None
        self.last_scores = None

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        keys = self.norm_tokens(tokens.transpose(1, 2))
        queries = self.queries.expand(tokens.shape[0], -1, -1)
        attended, weights = self.attention(self.norm_queries(queries), keys, keys,
                                           need_weights=self.keep_attention, average_attn_weights=True)
        queries = queries + attended
        queries = queries + self.ffn(self.norm_ffn(queries))
        scores = self.score(self.norm_out(queries)).squeeze(-1)
        if self.keep_attention:
            self.last_attention, self.last_scores = weights, scores
        return torch.logsumexp(scores, dim=1) - math.log(scores.shape[1])


def query_attention_maps(model: nn.Module, sequence: torch.Tensor, center_indices: torch.Tensor):
    """Attention maps [B, queries, tokens], per-query scores [B, queries] and logits of a query-readout model."""
    readout = getattr(model, "query_readout", None)
    if readout is None:
        raise ValueError("The model has no query readout")
    was_training = model.training
    model.eval()
    readout.keep_attention = True
    try:
        with torch.no_grad():
            logits = model(sequence, center_indices)["classification_logit"]
        return readout.last_attention, readout.last_scores, logits
    finally:
        readout.keep_attention = False
        model.train(was_training)


class DilatedMetaFormerBlock(nn.Module):
    """Depthwise dilated token mixer plus channel MLP, both residual."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        expansion: int = 2,
        dropout: float = 0.1,
        activation: ActivationName = "relu",
        drop_path: float = 0.0,
        swiglu: bool = False,
        token_mixing: str = "depthwise",
    ) -> None:
        super().__init__()
        if token_mixing not in ("depthwise", "full"):
            raise ValueError(f"Unknown metaformer_token_mixing: {token_mixing!r}")
        padding = dilation * (kernel_size - 1) // 2
        self.token_norm = RMSNormChannels(channels)
        self.token_activation = make_activation(activation)
        self.token_mixer = WSConv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels if token_mixing == "depthwise" else 1,
        )
        self.channel_norm = RMSNormChannels(channels)
        if swiglu:
            # Two thirds of the hidden width keep the parameter count of the plain MLP.
            self.channel_mlp = SwiGLU(channels, round(2 * expansion * channels / 3), dropout, channels_last=False)
        else:
            self.channel_mlp = nn.Sequential(
                nn.Conv1d(channels, expansion * channels, kernel_size=1),
                make_activation(activation),
                nn.Dropout(dropout),
                nn.Conv1d(expansion * channels, channels, kernel_size=1),
                nn.Dropout(dropout),
            )
        self.dropout = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.dropout(self.token_mixer(self.token_activation(self.token_norm(x)))))
        x = x + self.drop_path(self.channel_mlp(self.channel_norm(x)))
        return x


def apply_rotary(t: torch.Tensor) -> torch.Tensor:
    """Rotary position embedding (RoPE, base 10000) on [B, heads, L, head_dim], computed in float32.

    Channel i of the first half and channel i of the second half of every head form a pair that is rotated
    by the angle position * 10000^(-2i/head_dim); the product of query and key then depends only on the
    distance between the two positions (and its sign).
    """
    length, dim = t.shape[-2], t.shape[-1]
    with torch.autocast(device_type=t.device.type, enabled=False):
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, device=t.device, dtype=torch.float32) / dim))
        angles = torch.arange(length, device=t.device, dtype=torch.float32)[:, None] * inv_freq[None, :]
        cos, sin = angles.cos(), angles.sin()
        first, second = t.float().chunk(2, dim=-1)
        rotated = torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)
    return rotated.to(t.dtype)


class TransformerBlock(nn.Module):
    """4-head transformer block with selectable FFN activation."""

    def __init__(
        self,
        channels: int = 128,
        num_heads: int = 4,
        ffn_channels: int = 256,
        dropout: float = 0.1,
        activation: ActivationName = "relu",
        drop_path: float = 0.0,
        alibi: bool = False,
        window: int = 0,
        swiglu: bool = False,
        relative_positions: int = 0,
        rope: bool = False,
    ) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        if rope and (channels // num_heads) % 2:
            raise ValueError("rope needs an even channel number per attention head")
        self.norm1 = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(channels)
        if swiglu:
            self.ffn = SwiGLU(channels, round(2 * ffn_channels / 3), dropout, channels_last=True)
        else:
            self.ffn = nn.Sequential(
                nn.Linear(channels, ffn_channels),
                make_activation(activation),
                nn.Dropout(dropout),
                nn.Linear(ffn_channels, channels),
                nn.Dropout(dropout),
            )
        self.drop_path = DropPath(drop_path)
        self.num_heads = num_heads
        self.window = window
        self.rope = rope
        if alibi:
            # ALiBi slopes 2^(-8(h+1)/H), symmetric distance penalty (no causal mask).
            slopes = torch.tensor([2.0 ** (-8.0 * (head + 1) / num_heads) for head in range(num_heads)])
            self.register_buffer("alibi_slopes", slopes, persistent=False)
        else:
            self.alibi_slopes = None
        if relative_positions:
            # Learned bias per head and distance |i - j| (0 .. L-1). It starts with the ALiBi values (exactly as the
            # alibi option) and is then trained: the model starts from the linear decay and learns its own profile.
            slopes = torch.tensor([2.0 ** (-8.0 * (head + 1) / num_heads) for head in range(num_heads)])
            distances = torch.arange(relative_positions, dtype=torch.float32)
            self.relative_bias = nn.Parameter(-slopes[:, None] * distances[None])
        else:
            self.relative_bias = None

    def attention_bias(self, length: int, device: torch.device) -> torch.Tensor | None:
        """Additive attention bias [heads or 1, L, L] for ALiBi, the learned relative bias and/or the local
        window; None if none of them is on."""
        if self.alibi_slopes is None and self.relative_bias is None and not self.window:
            return None
        positions = torch.arange(length, device=device)
        distance_index = (positions[None, :] - positions[:, None]).abs()
        distance = distance_index.to(torch.float32)
        if self.relative_bias is not None:
            if length > self.relative_bias.shape[1]:
                raise ValueError(f"The relative bias covers {self.relative_bias.shape[1]} positions, got {length}")
            # Table lookup as a product with a one-hot matrix: float32, and the gradient needs no atomic additions.
            one_hot = F.one_hot(distance_index, self.relative_bias.shape[1]).to(torch.float32)
            with torch.autocast(device_type=device.type, enabled=False):
                bias = torch.einsum("hd,ijd->hij", self.relative_bias.float(), one_hot)
        elif self.alibi_slopes is not None:
            bias = -self.alibi_slopes.to(device=device, dtype=torch.float32)[:, None, None] * distance[None]
        else:
            bias = torch.zeros(1, length, length, device=device)
        if self.window:
            bias = bias.masked_fill(distance[None] > self.window, float("-inf"))
        return bias

    def masked_attention(self, x: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        """Self-attention with the weights of self.attention plus an additive bias (or None) and, with rope,
        rotated queries and keys.

        The bias is cast to the dtype of the projected queries, so it also fits under mixed precision.
        """
        batch, length, channels = x.shape
        heads = self.num_heads
        q, k, v = F.linear(x, self.attention.in_proj_weight, self.attention.in_proj_bias).chunk(3, dim=-1)
        q, k, v = (t.reshape(batch, length, heads, channels // heads).transpose(1, 2) for t in (q, k, v))
        if self.rope:
            q, k = apply_rotary(q), apply_rotary(k)
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None if bias is None else bias[None].to(q.dtype),
            dropout_p=self.attention.dropout if self.training else 0.0,
        )
        return self.attention.out_proj(attended.transpose(1, 2).reshape(batch, length, channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B,C,L] -> [B,L,C] for nn.MultiheadAttention
        sequence = x.transpose(1, 2)
        normalized = self.norm1(sequence)
        bias = self.attention_bias(sequence.shape[1], sequence.device)
        if bias is None and not self.rope:
            attended, _ = self.attention(
                normalized,
                normalized,
                normalized,
                need_weights=False,
            )
        else:
            attended = self.masked_attention(normalized, bias)
        sequence = sequence + self.drop_path(attended)
        sequence = sequence + self.drop_path(self.ffn(self.norm2(sequence)))
        return sequence.transpose(1, 2)


class AttentionPool1d(nn.Module):
    """Enformer-style attention pooling over non-overlapping windows.

    Per channel, the positions of a window are weighted by a softmax over
    learned logits (1x1 convolution, initialized to 2 * identity, so that the
    initial behaviour is a soft maximum of the activations themselves).
    """

    def __init__(self, channels: int, window: int = 2) -> None:
        super().__init__()
        self.window = window
        self.logits = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        with torch.no_grad():
            self.logits.weight.copy_(2.0 * torch.eye(channels)[:, :, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, length = x.shape
        if length % self.window:
            raise ValueError(f"Length {length} is not divisible by the pooling window {self.window}")
        logits = self.logits(x).reshape(batch, channels, length // self.window, self.window)
        weights = torch.softmax(logits.float(), dim=-1).to(x.dtype)
        return (x.reshape(batch, channels, length // self.window, self.window) * weights).sum(dim=-1)


class SqueezeExcite(nn.Module):
    """Squeeze-and-excitation: each sequence reweights its own channels.

    The squeeze is a global maximum over positions by default (LegNet-Max
    style), optionally the mean; the excitation is a two-layer bottleneck MLP
    with a sigmoid gate. With window > 0 the squeeze and the gate are computed
    per channel and per segment of `window` positions (windowed SE as in
    LegNet-WE); the same MLP serves every segment.
    """

    def __init__(self, channels: int, reduction: int = 4, pool: str = "max",
                 activation: ActivationName = "relu", window: int = 0) -> None:
        super().__init__()
        if type(reduction) is not int or reduction < 1:
            raise ValueError("se_reduction must be a positive integer")
        if pool not in ("max", "mean"):
            raise ValueError(f"Unknown SE squeeze: {pool}")
        self.pool = pool
        self.window = window
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Conv1d(channels, hidden, kernel_size=1)
        self.activation = make_activation(activation)
        self.fc2 = nn.Conv1d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.window:
            batch, channels, length = x.shape
            if length % self.window:
                raise ValueError(f"se_window {self.window} does not divide the SE stage length {length}")
            segments = x.reshape(batch, channels, length // self.window, self.window)
            squeezed = segments.amax(dim=-1) if self.pool == "max" else segments.mean(dim=-1)
            gate = torch.sigmoid(self.fc2(self.activation(self.fc1(squeezed))))
            return x * gate.repeat_interleave(self.window, dim=-1)
        squeezed = x.amax(dim=-1, keepdim=True) if self.pool == "max" else x.mean(dim=-1, keepdim=True)
        gate = torch.sigmoid(self.fc2(self.activation(self.fc1(squeezed))))
        return x * gate


# Model configuration and forward pass
# ------------------------------------

@dataclass
class ModelConfig:
    sequence_length: int = 256
    embed_channels: int = 64
    encoder_channels: tuple[int, int, int] = (80, 96, 128)
    bottleneck_length: int = 64
    motif_kernels: tuple[int, ...] = (9, 12)
    transformer_heads: int = 4
    transformer_ffn: int = 256
    dropout: float = 0.1
    channel_dropout: float = 0.0
    activation: ActivationName = "relu"
    classification_readout: str = "center"
    regression_nonnegative: bool = True
    embedder_residual_blocks: int = 1
    motif_activation: MotifActivation = "none"
    motif_rc_sharing: bool = False
    decoder: bool = True
    normalization: NormalizationName = "rmsbatch"
    norm_groups: int = 8
    pooling: PoolingName = "max"
    pooling_stages: int = 2               # 1, 2 or 3: bottleneck tokens of 2, 4 or 8 bp
    se_blocks: bool = False
    se_reduction: int = 4
    se_pool: str = "max"
    stochastic_depth: float = 0.0
    # Block C options; the defaults reproduce the earlier model exactly.
    encoder_kernel: int = 5
    encoder_blocks: int = 2
    encoder_block: str = "downres"
    encoder_depthwise: bool = False   # True: every encoder convolution with equal in/out channels gets groups = channels
    dilated_encoder: bool = False
    multiscale_readout: bool = False
    deep_supervision_weight: float = 0.0
    # Bottleneck options (block C of the experiment plan); the defaults reproduce the earlier model exactly.
    bottleneck_layout: str = "MMTTM"      # M dilated MetaFormer, T transformer, R biLSTM, C dilated convolution
    positional_encoding: str = "learned"  # learned | none | alibi | relative (learned bias per head over |i - j|) | rope
    attention_window: int = 0             # 0: global attention; n: every token attends to +/- n tokens
    metaformer_kernel: int = 5
    metaformer_dilated: bool = True       # False: no dilation progression (every MetaFormer at the base dilation)
    metaformer_token_mixing: str = "depthwise"  # depthwise: groups = channels; full: groups = 1 (dense token mixer)
    ffn: str = "standard"                 # standard | swiglu
    query_readout: int = 0                # 0: off; n: n learnable queries read the bottleneck and give the logit
    bottleneck_skip: float = 0.0          # training only: per sequence, probability of skipping the whole bottleneck
    se_window: int = 0                    # 0: one SE gate per channel for the whole length; n: per segment of n positions
    se_stages: str = "all"                # all: SE after the 3 encoder and 3 decoder blocks; encoder: only the encoder
    random_head: bool = False             # Y01: second classification head (own weights, same features and readout)


class HumanTFBindingModel(nn.Module):
    def __init__(self, config: ModelConfig, *, pwm_matrices=None, pwm_manifest=None, pwm_target=None) -> None:
        super().__init__()
        if config.pooling_stages not in (1, 2, 3) or type(config.pooling_stages) is not int:
            raise ValueError("pooling_stages must be 1, 2 or 3")
        stride = 2 ** config.pooling_stages
        if config.sequence_length % stride != 0:
            raise ValueError(f"sequence_length must be divisible by {stride} for {config.pooling_stages} pool stage(s)")
        if config.sequence_length // stride != config.bottleneck_length:
            raise ValueError(
                f"bottleneck_length must equal sequence_length / {stride} for {config.pooling_stages} pool stage(s)"
            )
        if config.pooling not in ("max", "avg", "attention"):
            raise ValueError(f"Unknown pooling: {config.pooling}")
        if type(config.decoder) is not bool or type(config.se_blocks) is not bool:
            raise ValueError("decoder and se_blocks must be true or false")
        if pwm_target is not None and not config.decoder:
            raise ValueError("The PWM auxiliary target needs the decoder (base-resolution features)")
        if type(config.encoder_kernel) is not int or config.encoder_kernel < 1 or config.encoder_kernel % 2 == 0:
            raise ValueError("encoder_kernel must be a positive odd integer")
        if config.encoder_blocks not in (1, 2) or type(config.encoder_blocks) is not int:
            raise ValueError("encoder_blocks must be 1 or 2")
        if config.encoder_block not in ("downres", "convnext"):
            raise ValueError("encoder_block must be 'downres' or 'convnext'")
        if type(config.dilated_encoder) is not bool or (config.dilated_encoder and config.pooling_stages != 1):
            raise ValueError("dilated_encoder replaces the second pooling stage and needs pooling_stages 1")
        if type(config.multiscale_readout) is not bool or (config.multiscale_readout and not config.decoder):
            raise ValueError("multiscale_readout reads bottleneck and decoder and needs the decoder")
        if not isinstance(config.bottleneck_layout, str) or set(config.bottleneck_layout) - set("MTRC"):
            raise ValueError("bottleneck_layout may only contain M, T, R and C")
        if config.positional_encoding not in ("learned", "none", "alibi", "relative", "rope"):
            raise ValueError("positional_encoding must be 'learned', 'none', 'alibi', 'relative' or 'rope'")
        if type(config.attention_window) is not int or config.attention_window < 0:
            raise ValueError("attention_window must be a nonnegative integer")
        if (config.positional_encoding in ("alibi", "relative", "rope") or config.attention_window) \
                and "T" not in config.bottleneck_layout:
            raise ValueError("alibi, relative, rope and attention_window need a transformer block (T) in "
                             "bottleneck_layout")
        if config.positional_encoding == "rope" and (config.encoder_channels[2] // config.transformer_heads) % 2:
            raise ValueError("rope needs an even channel number per attention head")
        if type(config.se_window) is not int or config.se_window < 0:
            raise ValueError("se_window must be a nonnegative integer")
        if type(config.random_head) is not bool:
            raise ValueError("random_head must be true or false")
        if config.random_head and (config.query_readout or config.multiscale_readout):
            raise ValueError("random_head reads the track of the classification head; it does not combine with "
                             "query_readout or multiscale_readout")
        if config.se_stages not in ("all", "encoder"):
            raise ValueError("se_stages must be 'all' or 'encoder'")
        if (config.se_window or config.se_stages != "all") and not config.se_blocks:
            raise ValueError("se_window and se_stages need se_blocks")
        if config.se_window:
            # Lengths at the SE positions: after down1, down2, down3 and (with the decoder) after up1, up2, up3.
            lengths = [config.sequence_length // 2 ** stage
                       for stage in (1, min(2, config.pooling_stages), config.pooling_stages)]
            if config.decoder and config.se_stages == "all":
                lengths += [lengths[1], lengths[0], config.sequence_length]
            if any(length % config.se_window for length in lengths):
                raise ValueError(f"se_window {config.se_window} must divide every SE stage length {lengths}")
        skip = config.bottleneck_skip
        if isinstance(skip, bool) or not isinstance(skip, (int, float)) or not 0.0 <= skip < 1.0:
            raise ValueError("bottleneck_skip must be a number in [0, 1)")
        if skip and not config.bottleneck_layout:
            raise ValueError("bottleneck_skip needs at least one bottleneck block")
        if type(config.metaformer_kernel) is not int or config.metaformer_kernel < 1 or config.metaformer_kernel % 2 == 0:
            raise ValueError("metaformer_kernel must be a positive odd integer")
        if type(config.metaformer_dilated) is not bool:
            raise ValueError("metaformer_dilated must be true or false")
        if config.ffn not in ("standard", "swiglu"):
            raise ValueError("ffn must be 'standard' or 'swiglu'")
        if type(config.query_readout) is not int or config.query_readout < 0:
            raise ValueError("query_readout must be a nonnegative integer")
        if config.query_readout and (config.classification_readout != "center" or config.multiscale_readout):
            raise ValueError("query_readout replaces the classification readout; keep classification_readout "
                             "'center' and multiscale_readout off")
        weight = config.deep_supervision_weight
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight < 0:
            raise ValueError("deep_supervision_weight must be a nonnegative number")
        if config.classification_readout not in ("center", "local-logsumexp", "max", "mean", "logsumexp") \
                and re.fullmatch(r"center-logsumexp-([1-9][0-9]*)", config.classification_readout) is None \
                and re.fullmatch(r"center-gauss-([1-9][0-9]*)-([1-9][0-9]*)", config.classification_readout) is None \
                and re.fullmatch(r"center-max-([1-9][0-9]*)", config.classification_readout) is None:
            raise ValueError(f"Unknown classification readout: {config.classification_readout}")
        self.config = config
        self.readout_stride = 1 if config.decoder else stride
        if not 0.0 <= config.channel_dropout < 1.0:
            raise ValueError("channel_dropout must be in [0, 1)")
        c0 = config.embed_channels + (len(pwm_matrices) if pwm_matrices is not None else 0)
        self.feature_channels = c0
        c1, c2, c4 = config.encoder_channels
        # Settings shared by every convolutional/residual block.
        block = dict(activation=config.activation, norm=config.normalization,
                     norm_groups=config.norm_groups, drop_path=config.stochastic_depth)

        if pwm_matrices is None:
            self.embedder = DNAEmbedder(
                c0, kernels=config.motif_kernels,
                residual_blocks=config.embedder_residual_blocks,
                motif_activation=config.motif_activation, motif_rc_sharing=config.motif_rc_sharing,
                **block,
            )
        else:
            if type(config.embedder_residual_blocks) is not int or config.embedder_residual_blocks != 1:
                raise ValueError("Variable embedder residual depth requires a model without PWM channels")
            self.embedder = PWMDNAEmbedder(
                config.embed_channels, config.motif_kernels, config.activation,
                pwm_matrices, pwm_manifest,
                motif_activation=config.motif_activation, motif_rc_sharing=config.motif_rc_sharing,
                norm=config.normalization, norm_groups=config.norm_groups, drop_path=config.stochastic_depth,
            )
        # Drop complete channels across all sequence positions, during training.
        # Identity preserves the original computation and RNG stream at p=0.
        self.channel_dropout = (
            nn.Dropout1d(config.channel_dropout) if config.channel_dropout else nn.Identity()
        )
        if config.pooling == "max":
            self.pool: nn.Module = nn.MaxPool1d(kernel_size=2, stride=2)
        elif config.pooling == "avg":
            self.pool = nn.AvgPool1d(kernel_size=2, stride=2)
        else:
            # One learned pooling module per stage (channel counts differ).
            self.pool = nn.ModuleList([AttentionPool1d(channels) for channels in (c0, c1, c2)[:config.pooling_stages]])
        # dilated_encoder: without the second pooling stage, dilation 2 keeps the receptive field in bp.
        dilation = 2 if config.dilated_encoder else 1

        def encoder_stage(cin: int, cout: int, stage_dilation: int) -> nn.Module:
            if config.encoder_block == "convnext":
                return ConvNeXtDownBlock(cin, cout, blocks=config.encoder_blocks, dilation=stage_dilation,
                                         drop_path=config.stochastic_depth)
            return DownresBlock(cin, cout, **block, kernel_size=config.encoder_kernel, dilation=stage_dilation,
                                blocks=config.encoder_blocks, depthwise=config.encoder_depthwise)

        self.down1 = encoder_stage(c0, c1, 1)
        self.down2 = encoder_stage(c1, c2, dilation)
        self.down3 = encoder_stage(c2, c4, dilation)
        self.se_down = None
        if config.se_blocks:
            self.se_down = nn.ModuleList([
                SqueezeExcite(channels, config.se_reduction, config.se_pool, config.activation, config.se_window)
                for channels in (c1, c2, c4)
            ])

        if config.positional_encoding == "learned":
            self.position_embedding = nn.Parameter(
                torch.zeros(1, c4, config.bottleneck_length)
            )
            nn.init.trunc_normal_(self.position_embedding, std=0.02)
        else:
            # The same random draws as the learned embedding, discarded: every later weight and the random
            # stream of the training start exactly as in the baseline.
            nn.init.trunc_normal_(torch.empty(1, c4, config.bottleneck_length), std=0.02)
            self.position_embedding = None

        # Default layout MMTTM: MetaFormer (dilation 1, 2), two transformers, MetaFormer (dilation 4).
        blocks, metaformers, convolutions = [], 0, 0
        swiglu = config.ffn == "swiglu"
        for kind in config.bottleneck_layout:
            if kind == "M":
                mixer_dilation = (2 ** metaformers if config.metaformer_dilated else 1) * dilation
                blocks.append(DilatedMetaFormerBlock(
                    c4, kernel_size=config.metaformer_kernel, dilation=mixer_dilation, dropout=config.dropout,
                    activation=config.activation, drop_path=config.stochastic_depth, swiglu=swiglu,
                    token_mixing=config.metaformer_token_mixing,
                ))
                metaformers += 1
            elif kind == "T":
                blocks.append(TransformerBlock(
                    channels=c4,
                    num_heads=config.transformer_heads,
                    ffn_channels=config.transformer_ffn,
                    dropout=config.dropout,
                    activation=config.activation,
                    drop_path=config.stochastic_depth,
                    alibi=config.positional_encoding == "alibi",
                    window=config.attention_window,
                    swiglu=swiglu,
                    relative_positions=config.bottleneck_length if config.positional_encoding == "relative" else 0,
                    rope=config.positional_encoding == "rope",
                ))
            elif kind == "R":
                blocks.append(RecurrentBlock(c4, dropout=config.dropout, drop_path=config.stochastic_depth))
            else:
                blocks.append(DilatedConvBlock(
                    c4, dilation=(2 ** convolutions) * dilation, dropout=config.dropout, activation=config.activation,
                    drop_path=config.stochastic_depth,
                ))
                convolutions += 1
        self.bottleneck = nn.ModuleList(blocks)

        self.se_up = None
        if config.decoder:
            # The first decoder block upsamples only after a third pooling stage (8 bp tokens). With a single
            # pooling stage the second block stays at the bottleneck resolution; the last returns to 256 bp.
            self.up1 = UpresBlock(c4, c2, upsample=(config.pooling_stages == 3), **block)
            self.up2 = UpresBlock(c2, c1, upsample=(config.pooling_stages >= 2), **block)
            self.up3 = UpresBlock(c1, c0, **block)
            if config.se_blocks and config.se_stages == "all":
                self.se_up = nn.ModuleList([
                    SqueezeExcite(channels, config.se_reduction, config.se_pool, config.activation, config.se_window)
                    for channels in (c2, c1, c0)
                ])
            elif config.se_blocks:
                # SE only in the encoder: the same random draws as the decoder SE, discarded, so every later
                # weight starts exactly as with SE after all six blocks.
                for channels in (c2, c1, c0):
                    SqueezeExcite(channels, config.se_reduction, config.se_pool, config.activation, config.se_window)
            head_channels = c0
        else:
            # No decoder: the heads read the bottleneck directly (stride 4 or 2
            # base pairs per position); the regression track is repeated back
            # to base resolution so that consumers see the usual length.
            head_channels = c4

        self.classification_head = nn.Conv1d(head_channels, 1, kernel_size=1)
        self.regression_head = nn.Conv1d(head_channels, 1, kernel_size=1)
        # Optional auxiliary target: predict fixed PWM score tracks from the
        # decoder output. Registered last, so every existing parameter keeps its
        # name, shape and initialization order when the option is off.
        self.pwm_target = None
        self.pwm_target_weight = 0.0
        if pwm_target is not None:
            matrices, manifest, weight = pwm_target
            if not isinstance(weight, (int, float)) or isinstance(weight, bool) or weight <= 0:
                raise ValueError("pwm_target_weight must be a positive number")
            self.pwm_target = PWMTargetHead(c0, matrices, manifest)
            self.pwm_target_weight = float(weight)
        # Block C heads on the bottleneck, registered last (earlier parameters keep their order).
        self.bottleneck_head = nn.Conv1d(c4, 1, kernel_size=1) if config.multiscale_readout else None
        self.deep_supervision_head = (nn.Conv1d(c4, 1, kernel_size=1)
                                      if config.deep_supervision_weight > 0 else None)
        # Query readout (C13), registered last: replaces the classification readout when on.
        self.query_readout = (QueryReadout(c4, config.query_readout, config.transformer_heads, config.transformer_ffn,
                                           config.dropout, config.activation)
                              if config.query_readout else None)
        # Second classification head (Y01), registered last: built like classification_head, own weights, same
        # features and readout. Its initial weights come from an own generator and the global random state is put
        # back, so every other parameter starts as without it and the random stream of sampler and dropout does
        # not move. active_head "random" makes forward() return its logit as classification_logit (evaluation).
        self.random_head = None
        self.active_head = None
        if config.random_head:
            state = torch.random.get_rng_state()
            self.random_head = nn.Conv1d(head_channels, 1, kernel_size=1)
            torch.random.set_rng_state(state)
            generator = torch.Generator().manual_seed(
                int.from_bytes(hashlib.sha256(b"random_head" + state.numpy().tobytes()).digest()[:7], "little"))
            bound = 1.0 / math.sqrt(head_channels)       # the default bound of nn.Conv1d for weight and bias
            with torch.no_grad():
                for parameter in (self.random_head.weight, self.random_head.bias):
                    parameter.copy_((torch.rand(parameter.shape, generator=generator) * 2.0 - 1.0) * bound)

    def _pool(self, x: torch.Tensor, stage: int) -> torch.Tensor:
        if isinstance(self.pool, nn.ModuleList):
            return self.pool[stage](x)
        return self.pool(x)

    @staticmethod
    def gather_positions(track: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        if track.ndim != 2:
            raise ValueError(f"Expected [B,L] track, got {tuple(track.shape)}")
        indices = indices.clamp(min=0, max=track.shape[1] - 1)
        return track.gather(1, indices[:, None]).squeeze(1)

    def classify_track(
        self, track: torch.Tensor, center_indices: torch.Tensor
    ) -> torch.Tensor:
        mode = self.config.classification_readout
        if mode == "center":
            return self.gather_positions(track, center_indices)
        if mode == "local-logsumexp":
            width = 64
            if track.shape[1] < width:
                raise ValueError("Local readout requires at least 64 positions")
            start = (track.shape[1] - width) // 2
            return torch.logsumexp(track[:, start:start + width], dim=1) - math.log(width)
        match = re.fullmatch(r"center-logsumexp-([1-9][0-9]*)", mode)
        if match:
            # LogSumExp over +/-radius positions around the readout centre.
            radius = int(match.group(1))
            offsets = torch.arange(-radius, radius + 1, device=track.device)
            positions = (center_indices[:, None] + offsets[None, :]).clamp(0, track.shape[1] - 1)
            return torch.logsumexp(track.gather(1, positions), dim=1) - math.log(2 * radius + 1)
        match = re.fullmatch(r"center-max-([1-9][0-9]*)", mode)
        if match:
            # Hard maximum over +/-radius positions around the readout centre.
            radius = int(match.group(1))
            offsets = torch.arange(-radius, radius + 1, device=track.device)
            positions = (center_indices[:, None] + offsets[None, :]).clamp(0, track.shape[1] - 1)
            return track.gather(1, positions).amax(dim=1)
        match = re.fullmatch(r"center-gauss-([1-9][0-9]*)-([1-9][0-9]*)", mode)
        if match:
            # LogSumExp over +/-radius positions with fixed Gaussian weights (sum 1): a small sigma approaches
            # the centre readout, a large sigma the uniform window of center-logsumexp-<radius>.
            radius, sigma = int(match.group(1)), float(match.group(2))
            offsets = torch.arange(-radius, radius + 1, device=track.device)
            positions = (center_indices[:, None] + offsets[None, :]).clamp(0, track.shape[1] - 1)
            log_weights = torch.log_softmax(-(offsets.to(track.dtype) ** 2) / (2.0 * sigma ** 2), dim=0)
            return torch.logsumexp(track.gather(1, positions) + log_weights[None, :], dim=1)
        if mode == "max":
            return track.max(dim=1).values
        if mode == "mean":
            return track.mean(dim=1)
        if mode == "logsumexp":
            return torch.logsumexp(track, dim=1) - math.log(track.shape[1])
        raise ValueError(f"Unknown classification readout: {mode}")

    def forward(
        self, sequence: torch.Tensor, center_indices: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        if sequence.ndim != 3 or sequence.shape[1] != 4:
            raise ValueError(f"Expected input [B,4,L], got {tuple(sequence.shape)}")
        if sequence.shape[-1] != self.config.sequence_length:
            raise ValueError(
                f"Expected sequence length {self.config.sequence_length}, got {sequence.shape[-1]}"
            )

        skip0 = self.channel_dropout(self.embedder(sequence))  # [B, c0, 256]
        x = self.down1(self._pool(skip0, 0))             # [B, 80,128]
        if self.se_down is not None:
            x = self.se_down[0](x)
        skip1 = x
        x = self.down2(self._pool(x, 1) if self.config.pooling_stages >= 2 else x)  # [B, 96, 64] (or 128)
        if self.se_down is not None:
            x = self.se_down[1](x)
        skip2 = x
        x = self.down3(self._pool(x, 2) if self.config.pooling_stages == 3 else x)  # [B,128, 64] (or 32)
        if self.se_down is not None:
            x = self.se_down[2](x)

        bottleneck_input = x
        if self.position_embedding is not None:
            x = x + self.position_embedding
        else:
            # Same dtype as after adding the embedding: under autocast float32, as in the baseline.
            x = x.to(torch.promote_types(x.dtype, self.classification_head.weight.dtype))
        for block in self.bottleneck:
            x = block(x)
        if self.config.bottleneck_skip and self.training:
            # Per sequence, with probability bottleneck_skip, the decoder gets the encoder output itself (no
            # position embedding, no bottleneck block, as without a bottleneck). No rescaling: training sees
            # exactly "with" and "without" the bottleneck, evaluation always uses it.
            skipped = torch.rand(x.shape[0], 1, 1, device=x.device) < self.config.bottleneck_skip
            x = torch.where(skipped, bottleneck_input.to(x.dtype), x)
        bottleneck_features = x

        if self.config.decoder:
            x = self.up1(x, skip2)                       # [B, 96, 64]
            if self.se_up is not None:
                x = self.se_up[0](x)
            x = self.up2(x, skip1)                       # [B, 80,128]
            if self.se_up is not None:
                x = self.se_up[1](x)
            x = self.up3(x, skip0)                       # [B, c0, 256]
            if self.se_up is not None:
                x = self.se_up[2](x)

        classification_track = self.classification_head(x).squeeze(1)
        regression_track_raw = self.regression_head(x).squeeze(1)
        regression_track = (
            F.softplus(regression_track_raw)
            if self.config.regression_nonnegative
            else regression_track_raw
        )
        if self.readout_stride > 1:
            regression_track = F.interpolate(
                regression_track[:, None], scale_factor=self.readout_stride, mode="nearest"
            ).squeeze(1)
        if self.query_readout is not None:
            classification_logit = self.query_readout(bottleneck_features)
        else:
            classification_logit = self.classify_track(
                classification_track, center_indices // self.readout_stride
            )
        bottleneck_centers = center_indices // (2 ** self.config.pooling_stages)
        if self.bottleneck_head is not None:
            # Multi-scale readout: bottleneck and decoder logits are added (a linear head on both).
            classification_logit = classification_logit + self.gather_positions(
                self.bottleneck_head(bottleneck_features).squeeze(1), bottleneck_centers)
        result = {
            "classification_track": classification_track,
            "classification_logit": classification_logit,
            "regression_track": regression_track,
            "embedding": x,
        }
        if self.pwm_target is not None:
            result["auxiliary_loss"] = self.pwm_target_weight * self.pwm_target(x, sequence)
        if self.deep_supervision_head is not None and self.training:
            result["auxiliary_logit"] = self.gather_positions(
                self.deep_supervision_head(bottleneck_features).squeeze(1), bottleneck_centers)
            result["auxiliary_logit_weight"] = float(self.config.deep_supervision_weight)
        if self.random_head is not None:
            random_logit = self.classify_track(
                self.random_head(x).squeeze(1), center_indices // self.readout_stride)
            if self.active_head == "random":
                result["classification_logit"] = random_logit
            elif self.active_head is None:
                result["random_classification_logit"] = random_logit
            else:
                raise ValueError(f"Unknown active_head {self.active_head!r}")
        return result


# Model builder and parameter count
# ---------------------------------

def _maa_config(model_config, params):
    unknown = set(params) - {f.name for f in fields(ModelConfig)}
    if unknown:
        raise ValueError(f"Unknown MAA predictor settings: {sorted(unknown)}")
    if model_config is None:
        params = dict(params)
        for key in ("motif_kernels", "encoder_channels"):
            if key in params:
                params[key] = tuple(params[key])
        model_config = ModelConfig(**params)
    return model_config


def maa(context, model_config=None, **params):
    """Build the original MAA model with configurable parallel input kernels."""
    return HumanTFBindingModel(_maa_config(model_config, params))


# Optional fixed PWM features after the learned input kernels.
# ------------------------------------------------------------------------

def _pwm_file(path: Path) -> tuple[str, list[list[float]], str]:
    """Read original position x A/C/G/T ln-log-odds; never re-log or rescale."""
    content = path.read_bytes()
    rows, header = [], ""
    for line_number, line in enumerate(content.decode("utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if rows or header:
                raise ValueError(f"{path}:{line_number}: expected one PWM per file")
            header = line[1:].strip()
            continue
        try:
            numbers = [Decimal(token) for token in line.split()]
        except InvalidOperation as error:
            raise ValueError(f"{path}:{line_number}: invalid PWM row") from error
        if len(numbers) != 4 or any(not value.is_finite() for value in numbers):
            raise ValueError(f"{path}:{line_number}: four finite A/C/G/T scores required")
        row = [float(value) for value in numbers]
        # Validate the same file convention as PWM_Auswahl v1.1.0. This check
        # changes no values: the scanner uses the four original scores below.
        try:
            restored = [0.25 * math.exp(value) - 1e-5 for value in row]
        except OverflowError as error:
            raise ValueError(f"{path}:{line_number}: not supported ln-log-odds") from error
        if (any(not math.isfinite(value) or value < -1e-9 for value in restored)
                or abs(sum(max(0.0, value) for value in restored) - 1.0) > 0.0021):
            raise ValueError(
                f"{path}:{line_number}: expected ln((p + 1e-5) / 0.25), "
                "with row rounding tolerance 0.0021; refusing another PWM format"
            )
        rows.append(row)
    if not rows:
        raise ValueError(f"Empty PWM: {path}")
    return header, rows, hashlib.sha256(content).hexdigest()


def _load_pwm_bank(context, pwm_root: str, pwm_count: int, sequence_length: int, learned_channels: int):
    """Use the first K selected representatives, ordered by the stored rank."""
    if type(pwm_count) is not int or pwm_count < 1:
        raise ValueError("pwm_count must be a positive integer")
    tf = context.tf
    if not isinstance(tf, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", tf):
        raise ValueError("maa_pwm requires a single-TF run with a valid context.tf")
    assay_map = {"CHIP": "CHS", "CHS": "CHS", "GHTS": "GHTS"}
    if context.train_assay not in assay_map:
        raise ValueError(f"No PWM assay mapping for {context.train_assay!r}")
    assay = assay_map[context.train_assay]
    root = Path(pwm_root).expanduser().resolve()
    from data import validate_pwm_split_provenance
    split_provenance = validate_pwm_split_provenance(context, root, assay)
    identity = (str(root), tf, assay, pwm_count, sequence_length, learned_channels)
    if split_provenance is not None:
        identity += (split_provenance["sha256"],)
    artifacts = getattr(context, "artifacts", None)
    cached = artifacts.get("_maa_pwm_bank") if artifacts is not None else None
    if cached is not None:
        if cached[0] != identity:
            raise ValueError("The PWM bank cannot change within a training/evaluation run")
        return cached[1], cached[2]

    table = root / "selected.tsv"
    table_bytes = table.read_bytes()
    reader = csv.DictReader(table_bytes.decode("utf-8-sig").splitlines(), delimiter="\t")
    required = {"TF", "Assay", "Matrix_ID", "Status", "Approved", "Eligible",
                "Selected_order", "MEX_overall_rank", "Rank_motif_ID", "Width", "Copied_to"}
    if required - set(reader.fieldnames or []):
        raise ValueError(f"{table}: missing columns {sorted(required - set(reader.fieldnames or []))}")
    records = [row for row in reader if row["TF"] == tf and row["Assay"] == assay]
    if len(records) < pwm_count:
        raise ValueError(f"{tf}/{assay}: requested {pwm_count} ranked PWMs, found {len(records)}")
    try:
        records.sort(key=lambda row: int(row["Selected_order"]))
        orders = [int(row["Selected_order"]) for row in records]
        ranks = [int(row["MEX_overall_rank"]) for row in records]
    except (ValueError, TypeError) as error:
        raise ValueError(f"{table}: noninteger selection order or MEX rank for {tf}/{assay}") from error
    if orders != list(range(1, len(records) + 1)) or ranks != sorted(ranks) or min(ranks) < 1:
        raise ValueError(f"{table}: inconsistent selection order or MEX ranking for {tf}/{assay}")

    matrices, channels, seen = [], [], set()
    for channel, row in enumerate(records[:pwm_count]):
        if (row["Status"] != "selected" or row["Approved"].strip().lower() != "yes"
                or row["Eligible"].strip().lower() != "true"):
            raise ValueError(f"{tf}/{assay}: PWM {row['Matrix_ID']} is not approved and eligible")
        name = Path(row["Copied_to"]).name
        if not name.endswith(".pwm"):
            raise ValueError(f"Unexpected selected PWM filename: {name}")
        path = root / tf / assay / "selected" / name
        header, matrix, sha256 = _pwm_file(path)
        if len(matrix) != int(row["Width"]) or len(matrix) > sequence_length:
            raise ValueError(f"Invalid PWM width for input length {sequence_length}: {path}")
        numeric_key = tuple(tuple(position) for position in matrix)
        if numeric_key in seen:
            raise ValueError(f"Duplicate numeric PWM in selected inputs: {path}")
        seen.add(numeric_key)
        matrices.append(matrix)
        channels.append({
            "pwm_channel": channel + 1, "feature_channel_zero_based": channel + learned_channels,
            "selected_order": int(row["Selected_order"]), "matrix_id": row["Matrix_ID"],
            "mex_overall_rank": int(row["MEX_overall_rank"]),
            "rank_motif_id": row["Rank_motif_ID"], "original_header": header,
            "width": len(matrix), "file": str(path), "sha256": sha256,
        })
    manifest = {
        "schema_version": "2.0", "tf": tf, "train_assay": context.train_assay,
        "pwm_assay": assay, "pwm_count": pwm_count, "dna_input_channels": 4,
        "learned_channels": learned_channels, "fused_channels": learned_channels + pwm_count,
        "fusion_stage": "after_learned_motif_convolution_before_residual",
        "pwm_root": str(root), "selected_tsv_sha256": hashlib.sha256(table_bytes).hexdigest(),
        "format": "original_ln_log_odds_ACGT", "scoring": "sum_original_scores",
        "strands": "maximum_forward_reverse_complement_per_window",
        "alignment": "anchor_at_start_plus_floor((width-1)/2)",
        "invalid_windows": "sum_of_per_position_minimum_scores",
        "unknown_bases": "mask_any_window_containing_N",
        "trainable_pwm_weights": False, "channels": channels,
    }
    if split_provenance is not None:
        manifest["split_provenance"] = split_provenance
    if artifacts is not None:
        # Inference reuses this source-assay bank even when evaluating a
        # different target assay. File changes mid-run cannot replace it.
        artifacts["_maa_pwm_bank"] = (identity, matrices, manifest)
    return matrices, manifest


class FixedPWMScanner(nn.Module):
    """Exactly one fixed, both-strand score channel per original PWM."""

    def __init__(self, matrices, manifest) -> None:
        super().__init__()
        self.manifest = json.loads(json.dumps(manifest))
        self.pwm_count = len(matrices)
        grouped = {}
        for index, matrix in enumerate(matrices):
            weight = torch.tensor(matrix, dtype=torch.float32).transpose(0, 1).contiguous()
            grouped.setdefault(len(matrix), []).append((index, weight))
        self.widths = tuple(sorted(grouped))
        for width, entries in grouped.items():
            forward = torch.stack([weight for _, weight in entries])
            reverse = forward.flip(dims=(1, 2))  # A,C,G,T -> T,G,C,A and reverse positions.
            self.register_buffer(f"weights_{width}", torch.cat([forward, reverse], dim=0))
            self.register_buffer(f"indices_{width}", torch.tensor([i for i, _ in entries]))
            self.register_buffer(f"floor_{width}", forward.min(dim=1).values.sum(dim=1))
            self.register_buffer(f"mask_{width}", torch.ones(1, 1, width))

    def get_extra_state(self):
        # Plain JSON types remain compatible with torch.load(weights_only=True).
        return json.loads(json.dumps(self.manifest))

    def set_extra_state(self, state):
        if state != self.manifest:
            raise RuntimeError("Checkpoint PWM identities/ranks/checksums differ from this source PWM bank")

    @torch.no_grad()
    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        return self.score_with_mask(sequence)[0]

    @torch.no_grad()
    def score_with_mask(self, sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Scores as in forward plus a [B,K,L] mask of positions whose window is complete and N-free."""
        if sequence.ndim != 3 or sequence.shape[1] != 4:
            raise ValueError("FixedPWMScanner expects one-hot [B,4,L] in A,C,G,T order")
        # Score in float32 even in an AMP training/inference context.
        with torch.autocast(device_type=sequence.device.type, enabled=False):
            x = sequence.float()
            known = (x.sum(dim=1, keepdim=True) == 1).float()
            result = x.new_empty(x.shape[0], self.pwm_count, x.shape[-1])
            result_mask = torch.zeros(x.shape[0], self.pwm_count, x.shape[-1], dtype=torch.bool, device=x.device)
            for width in self.widths:
                if width > x.shape[-1]:
                    raise ValueError(f"PWM width {width} exceeds sequence length {x.shape[-1]}")
                weights = getattr(self, f"weights_{width}")
                indices = getattr(self, f"indices_{width}")
                floor = getattr(self, f"floor_{width}")[None, :, None]
                count = indices.numel()
                matches = F.conv1d(x, weights)
                scores = torch.maximum(matches[:, :count], matches[:, count:])
                valid = F.conv1d(known, getattr(self, f"mask_{width}")) == width
                scores = torch.where(valid, scores, floor)
                full = floor.expand(x.shape[0], count, x.shape[-1]).clone()
                left = (width - 1) // 2
                full[:, :, left:left + scores.shape[-1]] = scores
                result.index_copy_(1, indices, full)
                full_mask = torch.zeros(x.shape[0], count, x.shape[-1], dtype=torch.bool, device=x.device)
                full_mask[:, :, left:left + scores.shape[-1]] = valid.expand(-1, count, -1)
                result_mask.index_copy_(1, indices, full_mask)
            return result, result_mask


class PWMDNAEmbedder(nn.Module):
    """Concatenate learned kernel outputs and fixed PWM tracks, then refine."""

    def __init__(self, out_channels, kernels, activation, matrices, manifest,
                 motif_activation: MotifActivation = "none", motif_rc_sharing: bool = False,
                 norm: NormalizationName = "rmsbatch", norm_groups: int = 8, drop_path: float = 0.0) -> None:
        super().__init__()
        self.initial = MotifConv1d(out_channels, kernels, motif_activation, motif_rc_sharing)
        self.scanner = FixedPWMScanner(matrices, manifest)
        channels = out_channels + len(matrices)
        self.residual = ConvBlock(channels, channels, kernel_size=5, activation=activation, norm=norm, norm_groups=norm_groups)
        self.drop_path = DropPath(drop_path)

    def features(self, sequence: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.initial(sequence), self.scanner(sequence)], dim=1)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        out = self.features(sequence)
        return out + self.drop_path(self.residual(out))


def _record_pwm_manifest(context, manifest, filename, key):
    recorder = getattr(context, "recorder", None)
    if recorder is not None:
        recorder.update(**{key: manifest})
    run_dir = getattr(context, "run_dir", None)
    if run_dir is not None:
        path = Path(run_dir) / filename
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError(f"Refusing to replace a different PWM manifest: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def maa_pwm(context, model_config=None, *, pwm_root: str, pwm_count: int, **params):
    """MAA with K PWM tracks after the learned kernels; unchanged fit interface."""
    config = _maa_config(model_config, params)
    matrices, manifest = _load_pwm_bank(
        context, pwm_root, pwm_count, config.sequence_length, config.embed_channels
    )
    model = HumanTFBindingModel(config, pwm_matrices=matrices, pwm_manifest=manifest)
    _record_pwm_manifest(context, manifest, "pwm_channels.json", "pwm_channels")
    print(f"PWM features: {context.tf}/{manifest['pwm_assay']}, "
          f"{config.embed_channels} learned kernel channels + {pwm_count} fixed PWM "
          f"channels = {model.feature_channels}; maximum over both strands.")
    return model


class PWMTargetHead(nn.Module):
    """Auxiliary regression of fixed PWM score tracks from the decoder output.

    The input stays the plain one-hot sequence; the network only receives the
    PWM scores as a training target. Each PWM's two-strand window score is
    standardized with its expected mean and standard deviation under a uniform
    base background (single-strand moments from the matrix, then the maximum of
    two approximately independent normal strands: mean + std/sqrt(pi), std *
    sqrt(1 - 1/pi)), so random windows score about N(0, 1) and motif hits stand
    out at several standard deviations; the loss is therefore on the same scale
    as the classification loss. Positions whose window leaves the sequence or
    contains N are excluded from the loss.
    """

    def __init__(self, channels: int, matrices, manifest) -> None:
        super().__init__()
        self.scanner = FixedPWMScanner(matrices, manifest)
        means, stds = [], []
        for matrix in matrices:
            position_means = [sum(row) / 4.0 for row in matrix]
            position_variances = [sum((value - mean) ** 2 for value in row) / 4.0 for row, mean in zip(matrix, position_means)]
            strand_mean, strand_std = sum(position_means), math.sqrt(sum(position_variances))
            means.append(strand_mean + strand_std / math.sqrt(math.pi))
            stds.append(strand_std * math.sqrt(1.0 - 1.0 / math.pi))
        self.register_buffer("target_mean", torch.tensor(means, dtype=torch.float32))
        self.register_buffer("target_std", torch.tensor(stds, dtype=torch.float32).clamp_min(1e-6))
        self.head = nn.Conv1d(channels, len(matrices), kernel_size=1)

    def forward(self, features: torch.Tensor, sequence: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            scores, valid = self.scanner.score_with_mask(sequence)
            target = (scores - self.target_mean[None, :, None]) / self.target_std[None, :, None]
            mask = valid.to(torch.float32)
        with torch.autocast(device_type=features.device.type, enabled=False):
            prediction = self.head(features.float())
            squared = (prediction - target) ** 2
            return (squared * mask).sum() / mask.sum().clamp_min(1.0)


def maa_pwm_target(context, model_config=None, *, pwm_root: str, pwm_count: int,
                   pwm_target_weight: float = 1.0, **params):
    """MAA with the K PWM score tracks as an auxiliary training target only.

    Unlike maa_pwm, the PWM scores never enter the input; the model must encode
    motif hits itself and is pulled towards motif dependence by the auxiliary
    loss (weight * MSE on the scaled tracks), which is added to the training
    objective. Inference is unchanged: the auxiliary head is ignored.
    """
    config = _maa_config(model_config, params)
    matrices, manifest = _load_pwm_bank(
        context, pwm_root, pwm_count, config.sequence_length, config.embed_channels
    )
    manifest = dict(manifest, usage="auxiliary_regression_target", target_weight=float(pwm_target_weight),
                    target_scaling="two_strand_max_standardized_by_uniform_background_moments_per_pwm",
                    masked_positions="incomplete_windows_and_windows_with_N",
                    fusion_stage="none_input_is_one_hot_only")
    model = HumanTFBindingModel(config, pwm_target=(matrices, manifest, pwm_target_weight))
    _record_pwm_manifest(context, manifest, "pwm_target.json", "pwm_target")
    print(f"PWM auxiliary target: {context.tf}/{manifest['pwm_assay']}, {pwm_count} fixed PWM tracks, "
          f"loss weight {float(pwm_target_weight)}; input stays one-hot only.")
    return model


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


# D17c: single-layer CNN baseline (one convolution, global max over positions, linear output).
# ------------------------------------------------------------------------

class SingleLayerCNN(nn.Module):
    """Conv1d(4 -> filters, kernel_width) without padding, ReLU, global max over positions, Linear(filters -> 1)."""

    def __init__(self, config: ModelConfig, filters: int, kernel_width: int) -> None:
        super().__init__()
        if kernel_width > config.sequence_length:
            raise ValueError("cnn1: kernel_width exceeds the input length")
        self.config = config
        self.conv = nn.Conv1d(4, filters, kernel_width)
        self.output = nn.Linear(filters, 1)

    def forward(self, x: torch.Tensor, center_indices: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if x.ndim != 3 or x.shape[1] != 4:
            raise ValueError("cnn1 expects one-hot [B,4,L] in A,C,G,T order")
        hidden = F.relu(self.conv(x)).amax(dim=-1)
        return {"classification_logit": self.output(hidden).squeeze(-1)}


def cnn1(context, model_config=None, *, filters: int = 128, kernel_width: int = 15, **params):
    """D17c baseline model; the input length comes from sequence_length as for maa, the rest of the recipe is 01's."""
    if type(filters) is not int or filters < 1 or type(kernel_width) is not int or kernel_width < 1:
        raise ValueError("cnn1: filters and kernel_width must be positive integers")
    return SingleLayerCNN(_maa_config(model_config, params), filters, kernel_width)
