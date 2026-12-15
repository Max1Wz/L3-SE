# L3-SE inference

[Project](../README.md) · [Model and checksums](../weights/README.md) · [Four examples](../examples/README.md) · [DNS1](../results/DNS1_synthetic/README.md)

Run from the project root after [installing dependencies](../README.md#usage). All model definitions are included under `code/models/`. Keep `config.json` and `model.safetensors` together in `weights/l3se/`, or specify another local path with `--model`.

## Command line

```bash
# Optional integrity check; Python standard library only
python -I code/check_model.py

# Single WAV, flat WAV folder, or both DNS1 synthetic splits
python -I code/enhance.py noisy.wav outputs
python -I code/enhance.py noisy-folder outputs-folder --model weights/l3se/model.safetensors
python -I code/enhance.py /datasets/DNS1/synthetic outputs-dns1 --dns1
```

| Argument | Meaning | Default |
| --- | --- | --- |
| `input` | WAV file, flat directory of WAVs, or DNS1 synthetic root | Required |
| `output` | Destination **directory** | Required |
| `--model` | Local model directory or its `model.safetensors` file; both require `config.json` next to the weights | Project `weights/l3se/` |
| `--device` | PyTorch device; a BF16-capable CUDA GPU is recommended | `cuda:0` |
| `--dns1` | Read both `noisy/` folders and preserve split names | Off |

The CLI rejects duplicate destinations and existing files before loading the model. It loads the model once and processes one utterance at a time. A file called `noisy.wav` produces `outputs/noisy.wav`. For a folder containing references and competing systems, use the [demo runner](../examples/example.py) instead.

## Python API

Run this example from the project root. The `code/` directory must be on the Python import path. Pass a single float32 waveform of shape `[1, samples]` at 16 kHz on the model's device.

```python
import sys
from pathlib import Path
import librosa
import soundfile as sf
import torch

sys.path.insert(0, str(Path('code').resolve()))
from l3se import L3SE

device = 'cuda:0'
model = L3SE.from_pretrained('weights/l3se', device=device)
samples, _ = librosa.load('noisy.wav', sr=16000, mono=True)
wav = torch.from_numpy(samples).unsqueeze(0).to(device)
enhanced = model(wav)[0].cpu().numpy()
with Path('enhanced.wav').open('x+b') as stream:
    sf.write(stream, enhanced, 16000, format='WAV', subtype='PCM_16')
```

`L3SE.from_pretrained()` defaults to the project model directory and CPU. A direct path to `model.safetensors` also works. The loader runs in evaluation mode and does not download files. `model.save_pretrained(new_directory)` writes the same two-file format without replacing existing model files.

## Signal path

1. The NI-Encoder shares one WavLM backbone between the acoustic and semantic heads. Its output determines the frame count.
2. The acoustic LM greedily generates up to 1,024 tokens and stops on EOS.
3. The WavCodec decoder reconstructs speech from eight codebooks. Output is cropped or zero-padded to the resampled input length without peak normalization.

The CLI converts audio to mono 16 kHz, accepts finite inputs from 40 ms to 10 seconds and writes PCM-16 WAV. Very short clips may not yield a complete codec frame. For reference results and software versions, see [verification](../weights/README.md#verified-inference-checkpoint) and [source notes](NOTICE.md).
