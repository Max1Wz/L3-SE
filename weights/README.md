# L3-SE · model checkpoint

[Project](../README.md) · [CLI and Python API](../code/README.md) · [Four-example comparison](../examples/README.md)

## Model layout

```text
weights/l3se/
├── config.json         # L3-SE format v1, architecture and 16 kHz sample rate
└── model.safetensors   # Complete inference weights, 3.47 GB
```

Keep the two files from the same model together. The loader builds all components from JSON and strictly loads one local tensor file. No tokenizer, separate backbone weights or internet connection are needed for inference. This is a Hugging Face-style directory for the project's own `L3SE.from_pretrained()` loader, not a Transformers `AutoModel` or a Hub ID.

| Tensor prefix | Contents | Tensors |
| --- | --- | ---: |
| `encoder.` | Shared WavLM backbone and acoustic and semantic heads | 668 |
| `lm.` | Conditioning projections, Qwen3 transformer, acoustic embeddings and prediction head | 318 |
| `codec.` | RVQ decoding, upsampling, waveform decoder and ISTFT head | 337 |
| **Total** | **1,011 FP32 and 312 BF16 tensors** | **1,323** |

## Verify a local copy

Run one of these commands from the project root. The checker streams both files and compares them with [SHA256SUMS](SHA256SUMS). It needs only Python 3.10+ and does not load the network. A mismatch means the file is not byte-identical to the reference; check the file pair and transfer before running inference.

```bash
python -I code/check_model.py
python -I code/check_model.py --model /path/to/l3se
python -I code/check_model.py --model /path/to/l3se/model.safetensors
```

The checksum check is optional and specific to the reference files. Normal inference checks the configuration and loads the state dictionary strictly without hashing the entire model on every invocation.

## Verified inference checkpoint

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `config.json` | 1,999 | `96c95085056a54da66ad7b55253db6ee2c8b3525035268a3c0d92aeb0077338b` |
| `model.safetensors` | 3,472,259,678 | `31bff77bbfe402cb083a3895d31094264488d719c923693bebb190dff056330a` |

The reference run with this checkpoint matched all four `L3-SE(ours)` demo WAV files byte for byte. It used an RTX 4090, Python 3.10.19, PyTorch 2.9.1+cu128, Transformers 4.57.3, safetensors 0.7.0, librosa 0.11.0 and SoundFile 0.13.1. Other environments can change greedy token predictions; use the [demo comparison](../examples/README.md) to check your run.
