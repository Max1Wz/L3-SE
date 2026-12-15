"""Inference-only L3-SE. No pretrained model downloads or training archives."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_model, save_model
from torch import nn
from torch.nn import functional as F

from check_model import CONFIG, DEFAULT_MODEL, TENSORS, model_directory
from models.qwen.acoustic_lm_3 import AcousticLM
from models.wavlm_codec.backbone import VocosBackbone
from models.wavlm_codec.head import ISTFTHead
from models.wavlm_codec.sampler import Decoder_with_upsample
from models.wavlm_codec.vq import ResidualVectorQuantizer
from models.wavlm_codec.wavlm_feature_encoder_v2 import WavLM_Encoder


class WavCodecDecoder(nn.Module):
    """Only the modules used by WavLM_Codec.token2wav, with original key names."""

    def __init__(self, cfg):
        super().__init__()
        self.quantizer = ResidualVectorQuantizer(**cfg['quantizer'])
        for book in self.quantizer.quantizers:
            del book.in_proj  # from_codes only looks up embeddings and applies out_proj
        self.up_sampler = Decoder_with_upsample(**cfg['up_sampler'])
        self.decoder = VocosBackbone(**cfg['decoder'])
        self.head = ISTFTHead(**cfg['head'])
        # A periodic Hann window can be a view of N+1 values. Safetensors
        # requires the registered buffer to own its entire storage.
        self.head.istft.window = self.head.istft.window.clone()

    def forward(self, codes):
        z, _, _ = self.quantizer.from_codes(codes)
        return self.head(self.decoder(self.up_sampler(z)))


class L3SE(nn.Module):
    def __init__(self, config):
        super().__init__()
        if not isinstance(config, dict) or (config.get('model_type'), config.get('format_version'),
                                            config.get('sampling_rate')) != ('l3se', 1, 16000):
            raise ValueError('Expected L3-SE format v1 (16 kHz)')
        for section in ('encoder', 'qwen3', 'codec'):
            if not isinstance(config.get(section), dict):
                raise ValueError(f'Missing or invalid config.json section: {section}')
        self.config = config
        self.encoder = WavLM_Encoder(config['encoder'])
        books = config['codec']['quantizer']
        self.lm = AcousticLM(backbone_config=config['qwen3'], num_codebooks=books['n_codebooks'],
                             codebook_size=books['codebook_size'])
        self.codec = WavCodecDecoder(config['codec'])

    def save_pretrained(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        weights = directory / TENSORS
        config = directory / CONFIG
        if weights.exists() or config.exists():
            raise FileExistsError(f'Refusing to overwrite a model in {directory}')
        save_model(self, str(weights), metadata={'format': 'pt'})
        config.write_text(json.dumps(self.config, indent=2) + '\n', encoding='utf-8', newline='\n')

    @classmethod
    def from_pretrained(cls, directory=DEFAULT_MODEL, device='cpu'):
        """Load a local L3-SE directory or its model.safetensors; no network or pickle fallback."""
        directory = model_directory(directory)
        config = json.loads((directory / CONFIG).read_text(encoding='utf-8'))
        model = cls(config)
        load_model(model, str(directory / TENSORS), strict=True, device='cpu')
        return model.eval().to(device)

    @torch.no_grad()
    def forward(self, wav):
        """A single 16 kHz mono utterance, shape [1, samples] in and out."""
        # InstanceNorm needs at least two frames at the 320-sample encoder stride.
        if wav.ndim != 2 or wav.size(0) != 1 or not 640 <= wav.size(1) <= 160000:
            raise ValueError('Expected one mono utterance of 40 ms to 10 s: [1, samples]')
        # Both encoders used the same WavLM stride. No need to encode a second time
        # just to count frames. NI-Encoder does not mask a single unpadded clip.
        acoustic, semantic = self.encoder(wav, torch.zeros_like(wav))
        if acoustic.size(-1) != semantic.size(-1):
            raise RuntimeError('Acoustic and semantic frame counts differ')
        lengths = torch.tensor([acoustic.size(-1)], device=wav.device)
        tokens = self.lm.generate(acoustic_embs=acoustic, semantic_embs=semantic,
                                  frame_lengths=lengths, max_steps=1024)
        codes = self.lm.unflatten_and_unshift_delay_tokens(tokens)
        if not codes.size(-1):
            raise RuntimeError('No complete audio tokens generated')
        output = self.codec(codes).reshape(1, -1)
        length = wav.size(-1)
        return F.pad(output, (0, length - output.size(-1))) if output.size(-1) < length else output[:, :length]
