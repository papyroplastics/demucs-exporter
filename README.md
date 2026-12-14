# demucs-exporter

Exports [Demucs v4](https://github.com/facebookresearch/demucs) (HTDemucs) to ONNX for in-browser source separation in
name-it-utils (onnxruntime-web, WebGPU or WASM). The files are attached to this repository's releases.

Only the network is exported: the STFT and iSTFT around it, the segment overlap-add and the mixture normalization run
in the browser. `pipeline.py` is the NumPy reference for that code; `verify.py` checks it, with the exported networks,
against PyTorch demucs.

| Model | Stems | Files |
|---|---|---|
| `htdemucs` | drums, bass, other, vocals | `htdemucs.onnx` (fp32), `htdemucs.fp16.onnx` |
| `htdemucs_6s` | + guitar, piano | `htdemucs_6s.onnx`, `htdemucs_6s.fp16.onnx` |
| `htdemucs_ft` | 4, one fine-tuned network per stem | `htdemucs_ft.{0..3}.onnx`, `.fp16.onnx` |

Graph: inputs `mix` [1, 2, 343980] (7.8 s at 44.1 kHz) and `spec` [1, 4, 2048, 336] (its spectrogram, channels re0, im0,
re1, im1); outputs `zout` [1, S, 4, 2048, 336] and `xt` [1, S, 2, 343980]. Each source is `istft(zout) + xt`.
The fp16 files keep fp32 inputs, outputs and normalization statistics.

```sh
uv sync
uv run python export.py            # all models into out/, with out/manifest.json (sizes, SHA-256)
uv run python verify.py htdemucs   # accuracy against PyTorch, in dB
uv run pyrefly check
```

Releases: run the `release` workflow with a new tag, or `gh release create <tag> out/*.onnx out/manifest.json`.
