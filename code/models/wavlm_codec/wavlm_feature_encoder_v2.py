"""Dual-head NI-Encoder for one unpadded utterance, configured by config.json."""
import torch
import torch.nn as nn

from models.wavlm_codec.mirrored_backbone import MirroredVocosBackbone as Encoder
from models.wavlm_codec.mirrored_backbone import Feature_Extractor_v1 as Feature_Extractor


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model=1024, nhead=16, num_layers=6, dim_feedforward=4096,
                 dropout=0.1, activation='gelu', batch_first=True, norm_first=True):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation=activation, batch_first=batch_first, norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class WavLM_Encoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.feature_extractor = Feature_Extractor(**cfg['feature_extractor'])
        self.encoder = Encoder(**cfg['encoder'])
        self.transformer = TransformerEncoderBlock(**cfg['transformers'])

    def forward(self, audio_data: torch.Tensor, attention_mask=None):
        acoustic, semantic = self.feature_extractor(audio_data, padding_mask=attention_mask)
        acoustic = self.encoder(acoustic)
        semantic = self.transformer(semantic.transpose(1, 2)).transpose(1, 2)
        return acoustic, semantic
