# Reproduce the four audio examples

[Project](../README.md) · [Listen online](https://max1wz.github.io/L3-SE-Demo-Page/) · [Inference setup](../code/README.md) · [Example script](example.py)

The [demo collection](https://max1wz.github.io/L3-SE-Demo-Page/) contains multiple systems for each utterance. Use the **noisy** recording as input and **L3-SE(ours)** as the reproduction target. The clean recording is a listening reference, not an expected byte-for-byte match.

| Example | Noisy input | L3-SE reference | Clean speech |
| :--- | :--- | :--- | :--- |
| 01 | [Listen](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_1_noisy.wav) | [Listen](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_1_L3-SE%28ours%29.wav) | [Listen](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_1_clean.wav) |
| 02 | [Listen](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_2_noisy.wav) | [Listen](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_2_L3-SE%28ours%29.wav) | [Listen](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_2_clean.wav) |
| 03 · Figure 6 | [Listen](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_3_noisy.wav) | [Listen](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_3_L3-SE%28ours%29.wav) | [Listen](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_3_clean.wav) |
| 04 | [Listen](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_4_noisy.wav) | [Listen](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_4_L3-SE%28ours%29.wav) | [Listen](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_4_clean.wav) |

## Run and compare

Use the [model files](../weights/README.md) and a new output directory. Run from the project root with a local `audio/` folder containing the four noisy WAVs and four `L3-SE(ours)` references. The script does not download them. To override `weights/l3se/`, append `--model /path/to/l3se` or `--model /path/to/l3se/model.safetensors`; the matching `config.json` must be in the same directory.

```bash
python -I code/check_model.py
python -I examples/example.py /path/to/demo/audio outputs-demo --strict-wav
```

The script stages only `sample_1_noisy.wav` through `sample_4_noisy.wav` in a temporary directory, calls `code/enhance.py` once and runs the comparison. The original demo files are not modified. The output keeps each input basename: `outputs-demo/sample_3_noisy.wav` is **enhanced** audio.

## Compare existing results without a GPU

```bash
python -I code/check_demo.py /path/to/demo/audio outputs-demo --strict-wav
```

`same PCM` checks sample rate, channel count, sample width, frame count and every decoded PCM byte. `identical WAV bytes` also compares the container and metadata. Both scripts require all four PCM comparisons to pass by default. `--strict-wav` also requires all four complete files to match. The [reference run](../weights/README.md#verified-inference-checkpoint) passed both checks. A mismatch is not a speech quality score.
