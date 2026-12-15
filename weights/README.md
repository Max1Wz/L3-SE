# L3-SE · model checkpoint

[Project](../README.md) · [CLI and Python API](../code/README.md)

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

## Download

The model is hosted at [🤗 MaxWz/L3-SE](https://huggingface.co/MaxWz/L3-SE). From the project root:

```bash
hf download MaxWz/L3-SE --local-dir weights/l3se
```

## Files and checksums

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `config.json` | 1,999 | `96c95085056a54da66ad7b55253db6ee2c8b3525035268a3c0d92aeb0077338b` |
| `model.safetensors` | 3,472,259,678 | `31bff77bbfe402cb083a3895d31094264488d719c923693bebb190dff056330a` |

The same hashes are listed in [SHA256SUMS](SHA256SUMS). `python -I code/check_model.py` compares the local files with them using only the Python standard library; add `--model /path/to/l3se` to check a copy in another directory.
