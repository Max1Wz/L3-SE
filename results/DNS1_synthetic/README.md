# DNS1 synthetic · L3-SE

[Project](../../README.md) · [Paper, Table 4](https://arxiv.org/pdf/2605.08608v1#page=8) · [Audio demos](https://max1wz.github.io/L3-SE-Demo-Page/) · [Model on 🤗 Hugging Face](https://huggingface.co/MaxWz/L3-SE) · [Model setup](../../weights/README.md) · [Inference options](../../code/README.md)

The evaluation covers **300 utterances**: 150 without reverberation and 150 with reverberation. The result layout is for enhanced audio only. It excludes noisy inputs, clean references, metric caches and the four separate listening examples. The 300 enhanced WAVs are stored in this directory, one per file ID, together with [`manifest.csv`](manifest.csv), which lists the size and SHA-256 hash of each file.

## Paper results

Selected rows from **Table 4**, not scores recomputed from the files in this directory. Higher is better except for dWER.

| Condition | System | DNSMOS ↑ | UTMOS ↑ | SBS ↑ | LPS ↑ | SIM ↑ | dWER ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| No reverb | Noisy | 2.48 | 2.37 | 0.797 | 0.898 | 0.980 | 3.55 |
| No reverb | **L3-SE** | 3.44 | 3.86 | 0.910 | 0.961 | 0.985 | **3.45** |
| With reverb | Noisy | 1.39 | 1.30 | 0.608 | 0.633 | 0.924 | 10.1 |
| With reverb | **L3-SE** | 3.43 | 3.59 | 0.846 | 0.917 | 0.956 | **8.42** |

DNSMOS and UTMOS estimate perceptual quality. SpeechBERTScore (SBS) and Levenshtein phoneme similarity (LPS) measure content consistency. SIM measures speaker similarity. Because DNS1 does not provide manual transcripts, the paper uses the clean speech transcription as a pseudo-label for dWER (Section 4.3).

## Run both splits

From the project root, use the **synthetic root**, not an individual `noisy/` folder. Both splits share one loaded model. Choose a fresh destination, separate from archived results. The default is `weights/l3se/`; to use a different location, append `--model /path/to/l3se` to both commands.

```bash
python -I code/check_model.py
python -I code/enhance.py /datasets/DNS1/synthetic outputs-dns1 --dns1
```

The 300 enhanced clips included in this directory are archived outputs and were not regenerated for this release. Use the [four demo examples](../../examples/README.md) to check a local run against the reference results.

| Inputs under `synthetic/` | Outputs under `outputs-dns1/` | Expected |
| :--- | :--- | ---: |
| `no_reverb/noisy/*.wav` | `no_reverb/fileid_N.wav` | 150 |
| `with_reverb/noisy/*.wav` | `with_reverb/fileid_N.wav` | 150 |

Use **`(split, file_id)`** as the key. IDs are not contiguous and can repeat across splits. For example, `with_reverb/noisy/*_fileid_268.wav` maps to `with_reverb/fileid_268.wav` and pairs with `with_reverb/clean/clean_fileid_268.wav`. Never pair files by their sorted positions.

## Archive format

Outputs are mono, 16 kHz, 16-bit PCM WAVs. The decoder output is cropped or zero-padded to match the resampled input length without peak normalization.

To check a completed output directory and create a manifest without reloading the model, run:

```bash
python -I results/DNS1_synthetic/manifest.py outputs-dns1
```

The [manifest tool](manifest.py) requires 150 unique file IDs per split, checks the WAV format and frame data, and writes `outputs-dns1/manifest.csv` without overwriting an existing file. Each row contains `split`, `file_id`, `path`, `sample_rate`, `frames`, `bytes` and `sha256`. Paths are relative to the output directory. Duration in seconds is `frames / sample_rate`.
