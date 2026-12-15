import sys
import torch
import torch.nn as nn
from typing import Union, List
from models.wavlm_codec.WavLM import WavLMConfig, WavLM


class WavLM_feat(nn.Module):
    def __init__(
        self,
        wavlm_config=None,
        output_layer: Union[int, List[int]] = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24],
    ):
        super().__init__()
        self.cfg = WavLMConfig(dict(wavlm_config))
        self.wavlm = WavLM(self.cfg)
        self.wavlm.eval()
        for p in self.wavlm.parameters():
            p.requires_grad = False

        self.output_layer = output_layer

    @staticmethod
    def pad(x):
        if x.shape[1] % 320 != 80:
            pad_points = x.shape[1]//320 * 320 + 80 - x.shape[1]
            x = nn.functional.pad(x, [0, pad_points])
        return x

    def forward(self, wav, padding_mask=None, mask=False, mask_indices=None):
        """wav: (B, 1, L)"""
        if wav.ndim == 3:
            wav = wav.squeeze(1)

        wav = self.pad(wav)

        L = self.output_layer if isinstance(self.output_layer, int) else max(self.output_layer)
        if padding_mask is None:
            res = self.wavlm.extract_features(wav, output_layer=L, mask=mask, mask_indices=mask_indices)[0]
        else:
            res = self.wavlm.extract_features(wav, output_layer=L, padding_mask=padding_mask, mask=mask, mask_indices=mask_indices)[0]
        layer_reps = res["layer_reps"]

        if isinstance(self.output_layer, int) or len(self.output_layer) == 1:
            feat = layer_reps[L]
            feat = torch.nn.functional.layer_norm(feat, feat.shape, eps=1e-6)
            feat = feat.transpose(1,2)  # (B, D, T)
        else:
            feat = []
            for i in range(len(self.output_layer)):
                feat_i = layer_reps[self.output_layer[i]]
                feat_i = torch.nn.functional.layer_norm(feat_i, feat_i.shape, eps=1e-6)
                feat_i = feat_i.transpose(1,2)  # (B, D, T)
                feat.append(feat_i)

        return feat
