"""The separation around the ONNX network, in NumPy: the reference that the browser code (TypeScript) follows step by step.

It matches demucs 4.0.1: `HTDemucs._spec` / `_ispec` (torch.stft / istft, n_fft 4096, hop 1024, normalized, reflect
padding), `apply_model` with split=True, overlap=0.25, shifts=0, and the mixture normalization of `demucs.separate`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable

import numpy as np
from numpy.typing import NDArray

F32 = NDArray[np.float32]
C64 = NDArray[np.complex64]

NFFT = 4096
HOP = 1024


def hann(n: int) -> NDArray[np.float64]:
    """torch.hann_window(n), periodic."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def reflect(x: NDArray[np.float64], left: int, right: int) -> NDArray[np.float64]:
    return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(left, right)], mode="reflect")


def spec(x: F32) -> C64:
    """[C, L] -> [C, 2048, ceil(L / 1024)], as HTDemucs._spec."""
    length = x.shape[-1]
    le = math.ceil(length / HOP)
    pad = HOP // 2 * 3
    y = reflect(x.astype(np.float64), pad, pad + le * HOP - length)
    y = reflect(y, NFFT // 2, NFFT // 2)  # torch.stft center=True
    w = hann(NFFT)
    frames = np.stack([y[..., (t + 2) * HOP:(t + 2) * HOP + NFFT] for t in range(le)], axis=-2)  # [C, le, NFFT]
    z = np.fft.rfft(frames * w, axis=-1)[..., :NFFT // 2] / math.sqrt(NFFT)
    return np.swapaxes(z, -1, -2).astype(np.complex64)


def ispec(z: C64, length: int) -> F32:
    """[..., 2048, T] -> [..., length], as HTDemucs._ispec."""
    *lead, _, le = z.shape
    full = np.zeros((*lead, NFFT // 2 + 1, le + 4), dtype=np.complex128)
    full[..., :NFFT // 2, 2:2 + le] = z
    frames = np.fft.irfft(np.swapaxes(full, -1, -2), n=NFFT, axis=-1) * math.sqrt(NFFT)  # [..., T+4, NFFT]
    w = hann(NFFT)
    n = le + 4
    total = NFFT + HOP * (n - 1)
    out = np.zeros((*lead, total))
    env = np.zeros(total)
    for t in range(n):
        out[..., t * HOP:t * HOP + NFFT] += frames[..., t, :] * w
        env[t * HOP:t * HOP + NFFT] += w * w
    pad = HOP // 2 * 3
    start = NFFT // 2 + pad
    return (out[..., start:start + length] / env[start:start + length]).astype(np.float32)


def to_channels(z: C64) -> F32:
    """Complex [C, F, T] -> [2C, F, T] as (re0, im0, re1, im1)."""
    c, f, t = z.shape
    return np.stack([z.real, z.imag], axis=1).reshape(c * 2, f, t).astype(np.float32)


def from_channels(x: F32) -> C64:
    """[S, 2C, F, T] -> complex [S, C, F, T]."""
    s, c2, f, t = x.shape
    x = x.reshape(s, c2 // 2, 2, f, t)
    return (x[:, :, 0] + 1j * x[:, :, 1]).astype(np.complex64)


Net = Callable[[F32, F32], tuple[F32, F32]]  # (mix [1,2,L], spec [1,4,F,T]) -> (zout [1,S,4,F,T], xt [1,S,2,L])


def run_segment(net: Net, seg: F32) -> F32:
    """[C, L] -> [S, C, L]: one network call with the STFT and iSTFT around it."""
    zout, xt = net(seg[None], to_channels(spec(seg))[None])
    return ispec(from_channels(zout[0]), seg.shape[-1]) + xt[0]


def separate(nets: Iterable[tuple[Net, list[float]]], mix: F32, segment: int, overlap: float = 0.25) -> F32:
    """[C, L] -> [S, C, L], as demucs.separate (shifts=0)."""
    ref = mix.mean(0)
    mean, std = float(ref.mean()), float(ref.std(ddof=1))
    x = (mix - mean) / std
    channels, length = x.shape
    stride = int((1 - overlap) * segment)
    half = segment // 2
    weight = np.concatenate([np.arange(1, half + 1), np.arange(segment - half, 0, -1)]).astype(np.float64)
    weight /= weight.max()
    total: NDArray[np.float64] | None = None
    totals: NDArray[np.float64] | None = None
    for net, weights in nets:
        out: NDArray[np.float64] | None = None
        sum_w = np.zeros(length)
        for offset in range(0, length, stride):
            cl = min(segment, length - offset)
            delta = segment - cl
            start = offset - delta // 2
            seg = np.zeros((channels, segment), dtype=np.float32)
            a, b = max(0, start), min(length, start + segment)
            seg[:, a - start:b - start] = x[:, a:b]
            y = run_segment(net, seg)[..., delta // 2:delta // 2 + cl]
            if out is None:
                out = np.zeros((y.shape[0], channels, length))
            out[..., offset:offset + cl] += weight[:cl] * y
            sum_w[offset:offset + cl] += weight[:cl]
        assert out is not None
        w = np.asarray(weights)[:, None, None]
        total = out / sum_w * w if total is None else total + out / sum_w * w
        totals = w if totals is None else totals + w
    assert total is not None and totals is not None
    return (total / totals * std + mean).astype(np.float32)
