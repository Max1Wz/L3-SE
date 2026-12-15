---
pipeline_tag: audio-to-audio
base_model: Qwen/Qwen3-0.6B
tags:
  - speech-enhancement
  - qwen3
  - wavlm
  - arxiv:2605.08608
---

# L3-SE: Reducing Linguistic Hallucination in LM-Based Speech Enhancement via Noise-Invariant Acoustic-Semantic Distillation

<p>
  Zheng Wang<sup>1</sup>, Xiaobin Rong<sup>1</sup>, Hang Su<sup>2</sup>, Tianyi Tan<sup>1</sup>, Junnan Wu<sup>2</sup>,<br>
  Lichun Fan<sup>2,*</sup>, Zhenbo Luo<sup>2</sup>, Jian Luan<sup>2</sup>, Jing Lu<sup>1,*</sup>
</p>
<p>
  <sup>1</sup> Nanjing University, China &nbsp;&nbsp; <sup>2</sup> MiLM Plus, Xiaomi Inc., China &nbsp;&nbsp; <sup>*</sup> Corresponding authors
</p>

[📄 Paper (arXiv:2605.08608)](https://arxiv.org/abs/2605.08608) · [🌐 Audio demos](https://max1wz.github.io/L3-SE-Demo-Page/) · [💻 Code](https://github.com/Max1Wz/L3-SE)

L3-SE is a generative speech enhancement model. A noise-invariant encoder extracts acoustic and semantic features from noisy speech, a fine-tuned Qwen3-0.6B predicts WavCodec acoustic tokens from these features, and the WavCodec decoder reconstructs the enhanced waveform. At inference, the model needs only the noisy recording; no transcript or clean reference is required.

## Files

| File | Description |
| :--- | :--- |
| `config.json` | Architecture and 16 kHz sample rate |
| `model.safetensors` | NI-Encoder, acoustic LM and WavCodec decoder, 3.47 GB |

The model is loaded with `L3SE.from_pretrained()` from the L3-SE repository. It is not a Transformers `AutoModel`.

## Quick start

```bash
git clone https://github.com/Max1Wz/L3-SE.git
cd L3-SE
conda create -n l3se python=3.10 -y
conda activate l3se
python -m pip install -r code/requirements.txt
hf download MaxWz/L3-SE --local-dir weights/l3se
python -I code/enhance.py noisy.wav outputs
```

Input: one mono utterance at 16 kHz, 40 ms to 10 seconds. Output: enhanced speech as a mono 16 kHz PCM-16 WAV with the same number of samples as the input.

## Results

Scores from the paper; lower is better.

| Test set | Condition | Metric | Noisy | L3-SE |
| :--- | :--- | :--- | ---: | ---: |
| DNS1 | No reverb | dWER | 3.55 | **3.45** |
| DNS1 | With reverb | dWER | 10.1 | **8.42** |
| Simulated LibriSpeech | General SNR (−5 to 15 dB) | WER | 7.68% | **4.96%** |
| Simulated LibriSpeech | Low SNR (−5 to 5 dB) | WER | 12.0% | **7.13%** |

The enhanced audio for the 300 DNS1 synthetic utterances is available in the [GitHub repository](https://github.com/Max1Wz/L3-SE/tree/main/results/DNS1_synthetic).

## Citation

If you use L3-SE in your research, please cite the paper:

```bibtex
@article{wang2026l3se,
  title   = {Reducing Linguistic Hallucination in {LM}-Based Speech Enhancement via Noise-Invariant Acoustic-Semantic Distillation},
  author  = {Wang, Zheng and Rong, Xiaobin and Su, Hang and Tan, Tianyi and Wu, Junnan and Fan, Lichun and Luo, Zhenbo and Luan, Jian and Lu, Jing},
  journal = {arXiv preprint arXiv:2605.08608},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.08608}
}
```
