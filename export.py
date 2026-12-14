"""Export the HTDemucs networks to ONNX, without their STFT and iSTFT.

The browser computes the spectrogram of each segment itself (complex-as-channels, see `spec.py`), feeds the mixture
waveform and that spectrogram to the network, and turns the network's spectrogram output back into audio. ONNX has no
portable iSTFT and onnxruntime-web runs STFT poorly, so only the convolutions and the transformer are in the graph.

Graph inputs:  mix  float32 [1, 2, L]          one segment of the (normalized) stereo mixture, L = segment samples
               spec float32 [1, 4, 2048, T]    its spectrogram: channels (re0, im0, re1, im1), T = ceil(L / 1024)
Graph outputs: zout float32 [1, S, 4, 2048, T] each source's spectrogram, same channel layout
               xt   float32 [1, S, 2, L]       each source's time-branch waveform

source = istft(zout) + xt. Weights are kept as exported by PyTorch (fp32), and also converted to fp16 with fp32 inputs
and outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import onnx
import torch
from demucs.htdemucs import HTDemucs
from demucs.pretrained import get_model
from einops import rearrange
from torch import nn

MODELS = ("htdemucs", "htdemucs_6s", "htdemucs_ft")


def unbiased_std(x: torch.Tensor, mean: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
    """torch.std, with the element count as a constant: torch.std exports it as a computed count that overflows fp16."""
    n = math.prod(x.shape[d] for d in dims)
    return (((x - mean) ** 2).mean(dim=dims, keepdim=True) * (n / (n - 1))).sqrt()


class Core(nn.Module):
    """HTDemucs.forward from the spectrogram to the denormalized outputs, with the STFT and iSTFT left out."""

    def __init__(self, model: HTDemucs) -> None:
        super().__init__()
        self.m = model

    def forward(self, mix: torch.Tensor, spec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m: Any = self.m
        x = spec
        B, C, Fq, T = x.shape
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        std = unbiased_std(x, mean, (1, 2, 3))
        x = (x - mean) / (1e-5 + std)
        xt = mix
        meant = xt.mean(dim=(1, 2), keepdim=True)
        stdt = unbiased_std(xt, meant, (1, 2))
        xt = (xt - meant) / (1e-5 + stdt)

        saved: list[torch.Tensor] = []
        saved_t: list[torch.Tensor] = []
        lengths: list[int] = []
        lengths_t: list[int] = []
        for idx, encode in enumerate(m.encoder):
            lengths.append(x.shape[-1])
            inject = None
            if idx < len(m.tencoder):
                lengths_t.append(xt.shape[-1])
                tenc = m.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and m.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + m.freq_emb_scale * emb
            saved.append(x)
        if m.crosstransformer:
            if m.bottom_channels:
                b, c, f, t = x.shape
                x = rearrange(x, "b c f t-> b c (f t)")
                x = m.channel_upsampler(x)
                x = rearrange(x, "b c (f t)-> b c f t", f=f)
                xt = m.channel_upsampler_t(xt)
            x, xt = m.crosstransformer(x, xt)
            if m.bottom_channels:
                x = rearrange(x, "b c f t-> b c (f t)")
                x = m.channel_downsampler(x)
                x = rearrange(x, "b c (f t)-> b c f t", f=f)
                xt = m.channel_downsampler_t(xt)
        for idx, decode in enumerate(m.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, lengths.pop(-1))
            offset = m.depth - len(m.tdecoder)
            if idx >= offset:
                tdec = m.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    xt, _ = tdec(xt, saved_t.pop(-1), length_t)
        S = len(m.sources)
        x = x.view(B, S, -1, Fq, T)
        x = x * std[:, None] + mean[:, None]
        xt = xt.view(B, S, -1, mix.shape[-1])
        xt = xt * stdt[:, None] + meant[:, None]
        return x, xt


def segment_length(model: HTDemucs) -> int:
    return int(model.segment * model.samplerate)


def export_one(model: HTDemucs, path: Path) -> None:
    model.eval()
    length = segment_length(model)
    frames = math.ceil(length / model.hop_length)
    mix = torch.randn(1, model.audio_channels, length)
    spec = torch.randn(1, model.audio_channels * 2, model.nfft // 2, frames)
    # The fused attention kernel PyTorch picks in eval mode has no ONNX export.
    torch.backends.mha.set_fastpath_enabled(False)
    with torch.no_grad():
        torch.onnx.export(
            Core(model), (mix, spec), str(path), input_names=["mix", "spec"], output_names=["zout", "xt"],
            opset_version=17, dynamo=False, do_constant_folding=True,
        )
    onnx.checker.check_model(str(path))


def to_fp16(src: Path, dst: Path, block: list[str]) -> None:
    from onnxruntime.transformers import float16

    m = onnx.load(str(src))
    # Core.forward's own ops (named "/Op_n", no module path): the input normalization counts 2.7M elements, more than
    # fp16 holds, and the output scaling is cheap.
    nodes = [n.name for n in m.graph.node if n.name.count("/") == 1]
    m16 = float16.convert_float_to_float16(m, keep_io_types=True, op_block_list=block, node_block_list=nodes)
    onnx.save(m16, str(dst))


# Ops kept in fp32 in the fp16 models (see verify.py for the accuracy this gives).
FP16_BLOCK = ["ReduceMean", "Pow", "Sqrt"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("models", nargs="*", default=list(MODELS))
    args = ap.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"models": {}, "files": {}}
    for name in args.models:
        bag: Any = get_model(name)
        subs: list[HTDemucs] = list(bag.models)
        first = subs[0]
        entry: dict[str, Any] = {
            "sources": list(bag.sources),
            "samplerate": first.samplerate,
            "channels": first.audio_channels,
            "segment": segment_length(first),
            "nfft": first.nfft,
            "hop": first.hop_length,
            "parts": [],
        }
        for i, (sub, weights) in enumerate(zip(subs, bag.weights)):
            base = name if len(subs) == 1 else f"{name}.{i}"
            f32 = out / f"{base}.onnx"
            f16 = out / f"{base}.fp16.onnx"
            print(f"exporting {base}", flush=True)
            export_one(sub, f32)
            to_fp16(f32, f16, FP16_BLOCK)
            entry["parts"].append({"name": base, "weights": [float(w) for w in weights]})
            for f in (f32, f16):
                manifest["files"][f.name] = {"bytes": f.stat().st_size, "sha256": sha256(f)}
        manifest["models"][name] = entry
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
