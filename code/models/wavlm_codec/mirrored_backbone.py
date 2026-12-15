"""mirrored vocosbackbone"""

from typing import Optional, Union, List
import torch
from torch import nn
from torch.nn.utils import weight_norm
from models.wavlm_codec.WavLM_feat import WavLM_feat
import torch.nn.functional as F
from models.wavlm_codec.conv import ConvNeXtBlock, ResBlock1, AdaLayerNorm


def nonlinearity(x):
    # swish
    return x * torch.sigmoid(x)


def Normalize(in_channels, num_groups=32):
    return torch.nn.GroupNorm(num_groups=num_groups, num_channels=in_channels, eps=1e-6, affine=True)


class ResnetBlock(nn.Module):
    def __init__(self, *, in_channels, out_channels=None, conv_shortcut=False,
                 dropout, temb_channels=1024):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.norm1 = Normalize(in_channels)
        self.conv1 = torch.nn.Conv1d(in_channels,
                                     out_channels,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1)
        if temb_channels > 0:
            self.temb_proj = torch.nn.Linear(temb_channels,
                                             out_channels)
        self.norm2 = Normalize(out_channels)

        self.dropout = torch.nn.Dropout(dropout)
        self.conv2 = torch.nn.Conv1d(out_channels,
                                     out_channels,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1)
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = torch.nn.Conv1d(in_channels,
                                                     out_channels,
                                                     kernel_size=3,
                                                     stride=1,
                                                     padding=1)
            else:
                self.nin_shortcut = torch.nn.Conv1d(in_channels,
                                                    out_channels,
                                                    kernel_size=1,
                                                    stride=1,
                                                    padding=0)

    def forward(self, x, temb=None):
        h = x
        h = self.norm1(h)
        h = nonlinearity(h)
        h = self.conv1(h)

        if temb is not None:
            h = h + self.temb_proj(nonlinearity(temb))[:, :, None, None]

        h = self.norm2(h)
        h = nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)

        return x + h


class AttnBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

        self.norm = Normalize(in_channels)
        self.q = torch.nn.Conv1d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.k = torch.nn.Conv1d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.v = torch.nn.Conv1d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.proj_out = torch.nn.Conv1d(in_channels,
                                        in_channels,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0)

    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        # compute attention
        b, c, h = q.shape
        q = q.permute(0, 2, 1)  # b,hw,c
        w_ = torch.bmm(q, k)  # b,hw,hw    w[b,i,j]=sum_c q[b,i,c]k[b,c,j]
        w_ = w_ * (int(c) ** (-0.5))
        w_ = torch.nn.functional.softmax(w_, dim=2)

        # attend to values
        w_ = w_.permute(0, 2, 1)  # b,hw,hw (first hw of k, second of q)
        h_ = torch.bmm(v, w_)  # b, c,hw (hw of q) h_[b,c,j] = sum_i v[b,c,i] w_[b,i,j]

        h_ = self.proj_out(h_)

        return x + h_

class Feature_Extractor(nn.Module):
    def __init__(
        self,
        feat_dim=1024,
        wavlm_config=None,
        output_layer: Union[int, List[int]] = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24],
    ):
        super(Feature_Extractor, self).__init__()
        self.wavlm_feat = WavLM_feat(wavlm_config=wavlm_config, output_layer = output_layer)
        self.feature_weight = nn.Parameter(torch.zeros(len(output_layer)))
        self.instance_norm = nn.InstanceNorm1d(feat_dim)
    def forward(self, x, padding_mask = None):
        if padding_mask is None:
            x = self.wavlm_feat(x)
        else:
            x = self.wavlm_feat(x, padding_mask = padding_mask)
        if isinstance(x, (list, tuple)):
            x = torch.stack(x, dim=0)
        x = x.transpose(-1, -2)
        norm_weights = F.softmax(self.feature_weight, dim=-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        x = (norm_weights * x).sum(dim=0)
        x = torch.transpose(x, 1, 2) + 1e-6

        x = self.instance_norm(x)
        return x

class Feature_Extractor_v1(nn.Module):
    def __init__(
        self,
        feat_dim=1024,
        wavlm_config=None,
        output_layer: Union[int, List[int]] = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24],
    ):
        super(Feature_Extractor_v1, self).__init__()
        self.wavlm_feat = WavLM_feat(wavlm_config=wavlm_config, output_layer = output_layer)
        self.feature_weight_1 = nn.Parameter(torch.zeros(len(output_layer)))
        self.feature_weight_2 = nn.Parameter(torch.zeros(len(output_layer)))
        self.instance_norm_1 = nn.InstanceNorm1d(feat_dim)
        self.instance_norm_2 = nn.InstanceNorm1d(feat_dim)
    def forward(self, x, padding_mask = None):
        if padding_mask is None:
            x = self.wavlm_feat(x)
        else:
            x = self.wavlm_feat(x, padding_mask = padding_mask)
        if isinstance(x, (list, tuple)):
            x = torch.stack(x, dim=0)
        x = x.transpose(-1, -2)
        norm_weights_1 = F.softmax(self.feature_weight_1, dim=-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        norm_weights_2 = F.softmax(self.feature_weight_2, dim=-1).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        x_1 = (norm_weights_1 * x).sum(dim=0)
        x_1 = torch.transpose(x_1, 1, 2) + 1e-6

        x_2 = (norm_weights_2 * x).sum(dim=0)
        x_2 = torch.transpose(x_2, 1, 2) + 1e-6

        x_1 = self.instance_norm_1(x_1)
        x_2 = self.instance_norm_2(x_2)
        return x_1, x_2


class MirroredVocosBackbone(nn.Module):
    def __init__(
            self,
            input_channels: int = 1024,
            output_channels: int = 1024,
            dim: int = 1024,
            intermediate_dim: int = 2048,
            num_layers: int=12,
            layer_scale_init_value: Optional[float] = None,
            adanorm_num_embeddings: Optional[int] = None,
    ):
        super(MirroredVocosBackbone, self).__init__()
        self.proj = nn.Linear(in_features=input_channels, out_features=dim, bias=True)
        self.first_layer_norm = nn.LayerNorm(dim, eps=1e-6)

        layer_scale_init_value = layer_scale_init_value or 1 / num_layers
        self.convnext = nn.ModuleList(
            [
                ConvNeXtBlock(
                    dim=dim,
                    intermediate_dim=intermediate_dim,
                    layer_scale_init_value=layer_scale_init_value,
                    adanorm_num_embeddings=adanorm_num_embeddings,
                )
                for _ in range(num_layers)
            ]
        )

        self.adanorm = adanorm_num_embeddings is not None
        if adanorm_num_embeddings:
            self.norm = AdaLayerNorm(adanorm_num_embeddings, dim, eps=1e-6)
        else:
            self.norm = nn.LayerNorm(dim, eps=1e-6)

        self.temb_ch = 0
        block_in = dim
        dropout = 0.1

        pos_net = [
            ResnetBlock(in_channels=block_in,out_channels=block_in,
                        temb_channels=self.temb_ch,dropout=dropout),
            ResnetBlock(in_channels=block_in,out_channels=block_in,
                        temb_channels=self.temb_ch,dropout=dropout),
            AttnBlock(block_in),
            ResnetBlock(in_channels=block_in,out_channels=block_in,
                    temb_channels=self.temb_ch,dropout=dropout),
            ResnetBlock(in_channels=block_in,out_channels=block_in,
                        temb_channels=self.temb_ch,dropout=dropout),
            Normalize(block_in)
        ]

        self.pos_net = nn.Sequential(*pos_net)

        self.embed = nn.Conv1d(dim, output_channels, kernel_size=7, padding=3)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor, bandwidth_id: Optional[torch.tensor] = None) -> torch.Tensor:
        x = x.transpose(1,2)
        x = self.proj(x)

        x = self.first_layer_norm(x)
        x = x.transpose(1,2)

        for conv_block in self.convnext:
            x = conv_block(x, cond_embedding_id=bandwidth_id)

        x = x.transpose(1,2)
        if self.adanorm:
            assert bandwidth_id is not None
            x = self.norm(x, cond_embedding_id=bandwidth_id)
        else:
            x = self.norm(x)

        x = x.transpose(1,2)
        x = self.pos_net(x)
        x = self.embed(x)

        return x
