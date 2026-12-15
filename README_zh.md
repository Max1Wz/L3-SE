<div align="center">
  <h1>L3-SE：通过噪声不变的声学与语义联合蒸馏，减少基于语言模型的语音增强中的语言幻觉</h1>

  <p>
    <a href="https://max1wz.github.io/L3-SE-Demo-Page/"><img src="https://img.shields.io/badge/🌐%20Demo-Page-brightgreen" alt="在线试听"></a>
    <a href="https://arxiv.org/abs/2605.08608"><img src="https://img.shields.io/badge/arXiv-2605.08608-blueviolet?logo=arxiv&amp;logoColor=white" alt="arXiv: 2605.08608"></a>
    <a href="https://huggingface.co/MaxWz/L3-SE"><img src="https://img.shields.io/badge/Hugging%20Face-Private-FFD21E?logo=huggingface&amp;logoColor=black" alt="Hugging Face · 私有模型仓库"></a>
  </p>

  <p>
    Zheng Wang<sup>1</sup>, Xiaobin Rong<sup>1</sup>, Hang Su<sup>2</sup>, Tianyi Tan<sup>1</sup>, Junnan Wu<sup>2</sup>,<br>
    Lichun Fan<sup>2,*</sup>, Zhenbo Luo<sup>2</sup>, Jian Luan<sup>2</sup>, Jing Lu<sup>1,*</sup>
  </p>
  <p>
    <sup>1</sup> 南京大学 &nbsp;&nbsp; <sup>2</sup> MiLM Plus, Xiaomi Inc.<br>
    <sup>*</sup> 通讯作者
  </p>

  <p><i>L3-SE 在抑制噪声的同时，尽可能保留说话人的原话。推理只需含噪录音，无需文本或干净语音。</i></p>

  <p>
    <a href="2605.08608v1.pdf">论文 PDF</a> ·
    <a href="#usage">快速上手</a> ·
    <a href="#model">模型权重</a> ·
    <a href="#highlights">方法介绍</a> ·
    <a href="#results">实验结果</a> ·
    <a href="#citation">引用</a> ·
    <a href="README.md">English</a>
  </p>
</div>

<a name="usage"></a>

## 🛠️ 环境安装

本仓库提供**推理与复现脚本**。以下命令均在项目根目录执行，建议使用支持 BF16 的 CUDA 显卡。

```bash
conda create -n l3se python=3.10 -y
conda activate l3se
python -m pip install -r code/requirements.txt
```

如果显卡驱动需要特定版本的 PyTorch，请在执行最后一条命令前先安装对应版本。[参考环境](weights/README.md#verified-inference-checkpoint)列出了复现四条 Demo 时使用的软件版本。

<a name="model"></a>

## 🧩 模型权重

| 模型 | Hugging Face | 采样率 | 声学 token 速率 | 格式 | 权重大小 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| L3-SE | [🤗 MaxWz/L3-SE](https://huggingface.co/MaxWz/L3-SE) | 16 kHz | 100 tokens/s | safetensors | 3.47 GB |

**发布状态：** Hugging Face 仓库目前为私有，权重尚未上传。以下步骤适用于已在本地备好[配套文件](weights/README.md)的用户。

```text
weights/l3se/
├── config.json
└── model.safetensors
```

权重文件包含 NI-Encoder、声学语言模型和 WavCodec 解码器。推理可离线运行，无需另行下载 WavLM 或 Qwen 权重。首次使用时可运行以下命令，核对两个文件的 [SHA-256 校验值](weights/SHA256SUMS)，无需 GPU：

```bash
python -I code/check_model.py
```

## 🎧 语音增强

```bash
# 单条录音，结果写入 outputs/noisy.wav
python -I code/enhance.py noisy.wav outputs

# 批量处理目录下的 WAV，不递归，只加载一次模型
python -I code/enhance.py noisy-folder outputs-folder --device cuda:0
```

脚本将输入转换为 16 kHz 单声道音频，按整句处理，支持 **40 毫秒至 10 秒**的片段。输出为 PCM-16 WAV，采样点数与重采样后的输入一致，不覆盖已有文件。

如果模型放在其他位置，可在校验或推理命令后追加 `--model /path/to/l3se` 或 `--model /path/to/l3se/model.safetensors`。两种写法都需要同目录的 `config.json`。详见[命令行参数与 Python API](code/README.md)。

## 🧪 复现与验证

**[四条音频 Demo](examples/README.md)**：将含噪输入和对应的 `L3-SE(ours)` 参考音频放入本地 `audio/` 目录。参考运行中，四条输出均与对应 WAV 文件逐字节一致。使用以下命令可对自己的推理结果做同样的检查，包括 WAV 文件头：

```bash
python -I examples/example.py /path/to/demo/audio outputs-demo --strict-wav
```

**[DNS1 synthetic](results/DNS1_synthetic/README.md)**：输入路径指向 `no_reverb/` 和 `with_reverb/` 的父目录。第二条命令检查两个子集各 150 条增强音频，并生成 SHA-256 清单，不计算论文中的评测指标。历史输出已收录在 [`results/DNS1_synthetic/`](results/DNS1_synthetic/) 目录，每条音频以 file ID 命名，并附带记录 SHA-256 的 [`manifest.csv`](results/DNS1_synthetic/manifest.csv)。

```bash
python -I code/enhance.py /datasets/DNS1/synthetic outputs-dns1 --dns1
python -I results/DNS1_synthetic/manifest.py outputs-dns1
```

<a name="highlights"></a>

## 🔍 方法介绍

<p align="center">
  <a href="assets/inference.svg"><img src="assets/inference.svg" width="100%" alt="NI-Encoder 从含噪语音提取声学与语义特征，Qwen3 预测声学 token，WavCodec 解码为增强语音。"></a>
  <br><em>根据论文图 1 简化的推理流程。两个教师模型仅在训练阶段提供监督。</em>
</p>

- **噪声不变蒸馏。** NI-Encoder 从含噪语音中预测两位教师在干净语音上提取的特征。WavCodec 提供声学重建目标，WavS2T 提供语义目标。
- **声学与语义双分支。** ConvNeXt 声学分支和 Transformer 语义分支共享 WavLM 主干。两路特征经投影、拼接后，作为微调后的 Qwen3-0.6B 声学语言模型的条件前缀。
- **波形重建。** 语言模型依次预测声学 token，WavCodec 将其解码为语音。每秒 12.5 帧，每帧使用 8 个码本，每个码本有 1,024 个条目，串行化后每秒共 100 个 token。

### 听听哪些词发生了变化

打开 [Demo 第 3 条](https://max1wz.github.io/L3-SE-Demo-Page/)，留意 *make psychology* 之后的词。下表展示[论文图 6](https://arxiv.org/pdf/2605.08608v1#page=13) 中的 ASR 转写片段，WER 只针对这一条语音，不代表测试集平均值。

| 音频 | ASR 转写片段 | WER ↓ |
| :--- | :--- | ---: |
| [含噪输入](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_3_noisy.wav) | … make psychology **directly visible** has to trust his memory … | 35.0% |
| [L3-SE](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_3_L3-SE%28ours%29.wav) | … make psychology **a record of behavior** has to trust his memory … | **0.0%** |
| [干净参考](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_3_clean.wav) | … make psychology **a record of behavior** has to trust his memory … | 0.0% |

<a name="results"></a>

## 📊 实验结果

在模拟 LibriSpeech 上，L3-SE 的 WER 在[论文表 5](https://arxiv.org/pdf/2605.08608v1#page=8) 列出的增强系统中最低。在 DNS1 有混响子集上，L3-SE 的 dWER 在[表 4](results/DNS1_synthetic/README.md#paper-results) 的**生成式**系统中最低。

| 测试集 | 条件 | 指标 ↓ | 含噪输入 | L3-SE |
| :--- | :--- | :--- | ---: | ---: |
| DNS1 | 无混响 | dWER | 3.55 | **3.45** |
| DNS1 | 有混响 | dWER | 10.1 | **8.42** |
| 模拟 LibriSpeech | 常规信噪比（−5 至 15 dB） | WER | 7.68% | **4.96%** |
| 模拟 LibriSpeech | 低信噪比（−5 至 5 dB） | WER | 12.0% | **7.13%** |

以上分数摘自论文。DNS1 没有人工参考文本，使用干净语音的转写作为伪标签，报告 **dWER**；模拟 LibriSpeech 有参考文本，报告 **WER**。

## 🙏 致谢

感谢 [WavLM](https://github.com/microsoft/unilm/tree/master/wavlm)、[Qwen3](https://github.com/QwenLM/Qwen3)、[WavTokenizer](https://github.com/jishengpeng/WavTokenizer)、[Vocos](https://github.com/gemelo-ai/vocos)、[Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec) 的作者和 [DNS Challenge](https://github.com/microsoft/DNS-Challenge) 的组织者。详见[上游来源说明](code/NOTICE.md)。

<a name="citation"></a>

## 🔖 引用

如果在研究中使用 L3-SE，请引用[论文](https://arxiv.org/abs/2605.08608)。可直接复制[英文首页的 BibTeX](README.md#citation)，或使用 [CITATION.cff](CITATION.cff)。
