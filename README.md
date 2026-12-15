<div align="center">
  <h1>L3-SE: Reducing Linguistic Hallucination in LM-Based Speech Enhancement via Noise-Invariant Acoustic-Semantic Distillation</h1>

  <p>
    <a href="https://max1wz.github.io/L3-SE-Demo-Page/"><img src="https://img.shields.io/badge/🌐%20Demo-Page-brightgreen" alt="Audio demo page"></a>
    <a href="https://arxiv.org/abs/2605.08608"><img src="https://img.shields.io/badge/arXiv-2605.08608-blueviolet?logo=arxiv&amp;logoColor=white" alt="arXiv: 2605.08608"></a>
    <a href="https://huggingface.co/MaxWz/L3-SE"><img src="https://img.shields.io/badge/Hugging%20Face-Private-FFD21E?logo=huggingface&amp;logoColor=black" alt="Hugging Face · private model repository"></a>
  </p>

  <p>
    Zheng Wang<sup>1</sup>, Xiaobin Rong<sup>1</sup>, Hang Su<sup>2</sup>, Tianyi Tan<sup>1</sup>, Junnan Wu<sup>2</sup>,<br>
    Lichun Fan<sup>2,*</sup>, Zhenbo Luo<sup>2</sup>, Jian Luan<sup>2</sup>, Jing Lu<sup>1,*</sup>
  </p>
  <p>
    <sup>1</sup> Nanjing University, China &nbsp;&nbsp; <sup>2</sup> MiLM Plus, Xiaomi Inc., China<br>
    <sup>*</sup> Corresponding authors
  </p>

  <p><i>L3-SE learns to suppress noise while preserving the speaker’s words. At inference, it needs only the noisy recording.</i></p>

  <p>
    <a href="2605.08608v1.pdf">Paper PDF</a> ·
    <a href="#usage">Quick start</a> ·
    <a href="#model">Model</a> ·
    <a href="#highlights">Method</a> ·
    <a href="#results">Results</a> ·
    <a href="#citation">Citation</a> ·
    <a href="README_zh.md">简体中文</a>
  </p>
</div>

<a name="usage"></a>

## 🛠️ Environment Setup

This repository provides **inference and reproduction scripts**. Run the commands below from the project root. We recommend a CUDA GPU with BF16 support.

```bash
conda create -n l3se python=3.10 -y
conda activate l3se
python -m pip install -r code/requirements.txt
```

If your driver requires a specific PyTorch build, install it before the last command. See the [reference environment](weights/README.md#verified-inference-checkpoint) for the versions used to reproduce the demos.

<a name="model"></a>

## 🧩 Model Checkpoint

| Model | Hugging Face | Sample rate | Acoustic token rate | Format | Size |
| :---: | :---: | :---: | :---: | :---: | :---: |
| L3-SE | [🤗 MaxWz/L3-SE](https://huggingface.co/MaxWz/L3-SE) | 16 kHz | 100 tokens/s | safetensors | 3.47 GB |

**Availability:** The Hugging Face repository is private. The weights have not been uploaded. The following instructions assume you have a local copy of the [two model files](weights/README.md).

```text
weights/l3se/
├── config.json
└── model.safetensors
```

The checkpoint contains the NI-Encoder, acoustic LM and WavCodec decoder. Inference runs offline without separate WavLM or Qwen downloads. To verify both files against the [reference checksums](weights/SHA256SUMS) without a GPU, run:

```bash
python -I code/check_model.py
```

## 🎧 Inference

```bash
# One recording → outputs/noisy.wav
python -I code/enhance.py noisy.wav outputs

# A flat directory of WAVs, loading the model once
python -I code/enhance.py noisy-folder outputs-folder --device cuda:0
```

The CLI converts each clip to mono 16 kHz and accepts **40 ms to 10 seconds** of audio. It writes PCM-16 WAVs with the same sample count as the resampled input and never overwrites existing files.

To use a different location, append `--model /path/to/l3se` or `--model /path/to/l3se/model.safetensors` to the check or inference command. Keep `config.json` next to the weights. See [CLI options and Python API](code/README.md).

## 🧪 Reproduction

**[Four audio demos](examples/README.md).** Put the noisy inputs and `L3-SE(ours)` references in a local `audio/` directory. The reference run matched all four WAV files byte for byte. To check your own run, including WAV headers:

```bash
python -I examples/example.py /path/to/demo/audio outputs-demo --strict-wav
```

**[DNS1 synthetic](results/DNS1_synthetic/README.md).** Pass the parent directory of `no_reverb/` and `with_reverb/`. The second command checks 150 enhanced WAVs per split and writes a SHA-256 manifest. It does not compute the paper’s metrics. The archived outputs are stored in [`results/DNS1_synthetic/`](results/DNS1_synthetic/), one WAV per file ID, with a [`manifest.csv`](results/DNS1_synthetic/manifest.csv) of SHA-256 hashes.

```bash
python -I code/enhance.py /datasets/DNS1/synthetic outputs-dns1 --dns1
python -I results/DNS1_synthetic/manifest.py outputs-dns1
```

<a name="highlights"></a>

## 🔍 How L3-SE Works

<p align="center">
  <a href="assets/inference.svg"><img src="assets/inference.svg" width="100%" alt="NI-Encoder extracts acoustic and semantic features from noisy speech. Qwen3 predicts acoustic tokens. WavCodec decodes enhanced speech."></a>
  <br><em>Inference path, adapted from Figure 1. The two clean-speech teachers are used only during training.</em>
</p>

- **Noise-invariant distillation.** The NI-Encoder learns to predict two sets of clean-speech features from noisy audio. WavCodec provides acoustic targets and WavS2T provides linguistic targets.
- **Acoustic and semantic conditioning.** A ConvNeXt acoustic head and a Transformer semantic head share a WavLM backbone. Their combined features form the prefix for a fine-tuned Qwen3-0.6B acoustic LM.
- **Waveform reconstruction.** The LM predicts acoustic tokens for WavCodec. Each of the 12.5 codec frames per second uses eight codebooks of 1,024 entries, giving 100 serialized tokens per second.

### Listen for the words

In [demo sample 3](https://max1wz.github.io/L3-SE-Demo-Page/), listen for the phrase after *“make psychology”*. The ASR transcripts in [Figure 6](https://arxiv.org/pdf/2605.08608v1#page=13) show how the recognized words change. These WER values describe one utterance, not the test set.

| Listen | Transcript excerpt | WER ↓ |
| :--- | :--- | ---: |
| [Noisy](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_3_noisy.wav) | … make psychology **directly visible** has to trust his memory … | 35.0% |
| [L3-SE](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_3_L3-SE%28ours%29.wav) | … make psychology **a record of behavior** has to trust his memory … | **0.0%** |
| [Clean](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_3_clean.wav) | … make psychology **a record of behavior** has to trust his memory … | 0.0% |

<a name="results"></a>

## 📊 Experimental Results

On simulated LibriSpeech, L3-SE had the lowest WER among the enhancement systems in [Table 5](https://arxiv.org/pdf/2605.08608v1#page=8). On DNS1 with reverberation, it had the lowest dWER among the **generative** systems in [Table 4](results/DNS1_synthetic/README.md#paper-results).

| Test set | Condition | Metric ↓ | Noisy | L3-SE |
| :--- | :--- | :--- | ---: | ---: |
| DNS1 | No reverb | dWER | 3.55 | **3.45** |
| DNS1 | With reverb | dWER | 10.1 | **8.42** |
| Simulated LibriSpeech | General SNR (−5 to 15 dB) | WER | 7.68% | **4.96%** |
| Simulated LibriSpeech | Low SNR (−5 to 5 dB) | WER | 12.0% | **7.13%** |

These scores come from the paper. DNS1 lacks manual transcripts, so **dWER** uses clean-speech transcriptions as pseudo-labels. Simulated LibriSpeech has reference transcripts for **WER**.

## 🙏 Acknowledgments

We thank the authors of [WavLM](https://github.com/microsoft/unilm/tree/master/wavlm), [Qwen3](https://github.com/QwenLM/Qwen3), [WavTokenizer](https://github.com/jishengpeng/WavTokenizer), [Vocos](https://github.com/gemelo-ai/vocos) and [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec), and the organizers of the [DNS Challenge](https://github.com/microsoft/DNS-Challenge). See the [source notes](code/NOTICE.md) for attribution and licensing considerations.

<a name="citation"></a>

## 🔖 Citation

If you use L3-SE in your research, please cite the [paper](https://arxiv.org/abs/2605.08608). Machine-readable metadata is available in [CITATION.cff](CITATION.cff).

```bibtex
@article{wang2026l3se,
  title   = {Reducing Linguistic Hallucination in {LM}-Based Speech Enhancement via Noise-Invariant Acoustic-Semantic Distillation},
  author  = {Wang, Zheng and Rong, Xiaobin and Su, Hang and Tan, Tianyi and Wu, Junnan and Fan, Lichun and Luo, Zhenbo and Luan, Jian and Lu, Jing},
  journal = {arXiv preprint arXiv:2605.08608},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.08608}
}
```
