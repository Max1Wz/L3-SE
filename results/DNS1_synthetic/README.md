# DNS1 synthetic · L3-SE

[Project](../../README.md) · [Paper, Table 4](https://arxiv.org/pdf/2605.08608v1#page=8) · [Audio demos](https://max1wz.github.io/L3-SE-Demo-Page/) · [Model on 🤗 Hugging Face](https://huggingface.co/MaxWz/L3-SE) · [Inference options](../../code/README.md)

The DNS1 synthetic test set covers **300 utterances**: 150 without reverberation and 150 with reverberation. This directory stores the enhanced audio for every utterance, one WAV per file ID, together with [`manifest.csv`](manifest.csv), which lists the size and SHA-256 hash of each file. Noisy inputs and clean references are not included.

| Directory | Contents | Files |
| :--- | :--- | ---: |
| `no_reverb/` | Enhanced audio without reverberation | 150 |
| `with_reverb/` | Enhanced audio with reverberation | 150 |

## Paper results

Selected rows from **Table 4** of the paper. Higher is better except for dWER.

| Condition | System | DNSMOS ↑ | UTMOS ↑ | SBS ↑ | LPS ↑ | SIM ↑ | dWER ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| No reverb | Noisy | 2.48 | 2.37 | 0.797 | 0.898 | 0.980 | 3.55 |
| No reverb | **L3-SE** | 3.44 | 3.86 | 0.910 | 0.961 | 0.985 | **3.45** |
| With reverb | Noisy | 1.39 | 1.30 | 0.608 | 0.633 | 0.924 | 10.1 |
| With reverb | **L3-SE** | 3.43 | 3.59 | 0.846 | 0.917 | 0.956 | **8.42** |

DNSMOS and UTMOS estimate perceptual quality. SpeechBERTScore (SBS) and Levenshtein phoneme similarity (LPS) measure content consistency. SIM measures speaker similarity. Because DNS1 does not provide manual transcripts, the paper uses the clean speech transcription as a pseudo-label for dWER (Section 4.3).

## Run both splits

From the project root, pass the parent directory of `no_reverb/` and `with_reverb/` as the input. Both splits share one loaded model. The default model location is `weights/l3se/`; append `--model /path/to/l3se` to use another directory.

```bash
python -I code/enhance.py /datasets/DNS1/synthetic outputs-dns1 --dns1
```

| Inputs under `synthetic/` | Outputs under `outputs-dns1/` | Expected |
| :--- | :--- | ---: |
| `no_reverb/noisy/*.wav` | `no_reverb/fileid_N.wav` | 150 |
| `with_reverb/noisy/*.wav` | `with_reverb/fileid_N.wav` | 150 |

Use **(split, file_id)** as the key. IDs are not contiguous and can repeat across splits. For example, `with_reverb/noisy/*_fileid_268.wav` maps to `with_reverb/fileid_268.wav` and pairs with `with_reverb/clean/clean_fileid_268.wav`. Never pair files by their sorted positions.

## File format

Outputs are mono, 16 kHz, 16-bit PCM WAVs. The decoder output is cropped or zero-padded to match the resampled input length without peak normalization. [`manifest.py`](manifest.py) writes a `manifest.csv` for an output directory with the columns `split`, `file_id`, `path`, `sample_rate`, `frames`, `bytes` and `sha256`; paths are relative to the output directory and duration in seconds is `frames / sample_rate`.
