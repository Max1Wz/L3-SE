# Source notes

The L3-SE inference model combines a WavLM-based NI-Encoder, a Qwen3-based acoustic LM and the decoding part of WavCodec in one safetensors checkpoint. The source files in `models/` construct these modules from the local JSON configuration. They do not fetch separate pretrained weights. Keep the original file headers when copying or modifying these modules.

| Source | Use |
| --- | --- |
| [Microsoft WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) and [fairseq](https://github.com/facebookresearch/fairseq) | `WavLM.py` and `modules.py` |
| [WavTokenizer](https://github.com/jishengpeng/WavTokenizer) | backbone, convolution blocks and ISTFT head |
| [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec) | residual vector quantization |
| [ConvNeXt](https://github.com/facebookresearch/ConvNeXt) and [HiFi-GAN](https://github.com/jik876/hifi-gan) | building blocks referenced in `conv.py` |
| Qwen3-0.6B via Transformers | acoustic language model backbone |
| [Spark-TTS](https://github.com/SparkAudio/Spark-TTS) | `SamplingBlock` in `sampler.py` (Apache-2.0) |
| [SAC](https://github.com/Soul-AILab/SAC) | sampling wrappers in `sampler.py` (Apache-2.0) |

This is a source inventory, not a license grant. The original notices and applicable terms for code, pretrained weights and audio are separate. Verify full license texts and redistribution rights before sharing.
