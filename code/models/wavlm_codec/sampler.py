# The SamplingBlock implementation is adapted from Spark-TTS
# (https://github.com/SparkAudio/Spark-TTS, sparktts/modules/blocks/samper.py),
# Copyright (c) 2025 SparkAudio and Xinsheng Wang, licensed under the
# Apache License, Version 2.0.
#
# The Decoder_* and Encoder_* sampling wrappers follow SAC
# (https://github.com/Soul-AILab/SAC, models/codec/sac/modules),
# licensed under the Apache License, Version 2.0.

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.wavlm_codec.backbone import VocosBackbone
from models.wavlm_codec.mirrored_backbone import MirroredVocosBackbone
from models.wavlm_codec.vocos import VocosResLSTMBackbone, MirroredVocosResLSTMBackbone


class SamplingBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        groups: int = 1,
        upsample_scale: int = 1,
        downsample_scale: int = 1,
    ) -> None:
        super(SamplingBlock, self).__init__()

        self.upsample_scale = upsample_scale
        self.downsample_scale = downsample_scale

        if self.upsample_scale > 1:
            self.de_conv_upsampler = nn.Sequential(
                nn.LeakyReLU(0.2),
                nn.ConvTranspose1d(
                    dim,
                    dim,
                    kernel_size=upsample_scale * 2,
                    stride=upsample_scale,
                    padding=upsample_scale // 2 + upsample_scale % 2,
                    output_padding=upsample_scale % 2,
                    groups=groups,
                ),
            )

        if self.downsample_scale > 1:
            self.conv_downsampler = nn.Sequential(
                nn.LeakyReLU(0.2),
                nn.Conv1d(
                    dim,
                    dim,
                    kernel_size=2 * downsample_scale,
                    stride=downsample_scale,
                    padding=downsample_scale // 2 + downsample_scale % 2,
                    groups=groups,
                ),
            )

    @staticmethod
    def repeat_upsampler(x, upsample_scale):
        return x.repeat_interleave(upsample_scale, dim=2)

    @staticmethod
    def skip_downsampler(x, downsample_scale):
        return F.avg_pool1d(x, kernel_size=downsample_scale, stride=downsample_scale)

    def forward(self, x):
        if self.upsample_scale > 1:
            repeat_res = self.repeat_upsampler(x, self.upsample_scale)
            deconv_res = self.de_conv_upsampler(x)
            upmerge_res = repeat_res + deconv_res
        else:
            upmerge_res = x
            repeat_res = x

        if self.downsample_scale > 1:
            conv_res = self.conv_downsampler(upmerge_res)
            skip2_res = self.skip_downsampler(upmerge_res, self.downsample_scale)
            skip1_res = self.skip_downsampler(repeat_res, self.downsample_scale)
        else:
            conv_res = upmerge_res
            skip2_res = upmerge_res
            skip1_res = repeat_res

        final_res = conv_res + skip1_res + skip2_res

        return final_res

class Decoder_with_upsample(nn.Module):
    """ Decoder module with convnext
    """
    def __init__(
        self,
        input_channels: int = 1024,
        vocos_dim: int = 1024,
        vocos_intermediate_dim: int = 2048,
        out_channels: int = 1024,
        sample_ratios: tuple = [2,2],
    ):
        super().__init__()

        self.linear_pre = nn.Linear(input_channels, vocos_dim)
        modules = [
                nn.Sequential(
                    SamplingBlock(
                        dim=vocos_dim,
                        groups=vocos_dim,
                        upsample_scale=ratio,
                    ),
                VocosBackbone(
                    input_channels=vocos_dim,
                    dim=vocos_dim,
                    intermediate_dim=vocos_intermediate_dim,
                    num_layers=2,
                )
            ) for ratio in sample_ratios
            ]

        self.upsample = nn.Sequential(*modules)
        self.linear = nn.Linear(vocos_dim, out_channels)


    def forward(self, x: torch.Tensor, c: torch.Tensor = None):
        """encoder forward.

        Args:
            x (torch.Tensor): (batch_size, input_channels, length)

        Returns:
            x (torch.Tensor): (batch_size, encode_channels, length)
        """
        x = self.linear_pre(x.transpose(1,2))
        x = self.upsample(x.transpose(1,2))
        x = self.linear(x.transpose(1,2))

        return x.transpose(1,2)

class Decoder_with_upsample_block(nn.Module):
    """ Decoder module with convnext
    """
    def __init__(
        self,
        input_channels: int = 1024,
        vocos_dim: int = 1024,
        vocos_intermediate_dim: int = 2048,
        out_channels: int = 1024,
        sample_ratios: tuple = [2,2],
    ):
        super().__init__()

        self.linear_pre = nn.Linear(input_channels, vocos_dim)
        modules = [
                nn.Sequential(
                    SamplingBlock(
                        dim=vocos_dim,
                        groups=vocos_dim,
                        upsample_scale=ratio,
                    ),
                MirroredVocosResLSTMBackbone(
                    input_channels=vocos_dim,
                    dim=vocos_dim,
                    intermediate_dim=vocos_intermediate_dim,
                    num_layers=2,
                )
            ) for ratio in sample_ratios
            ]

        self.upsample = nn.Sequential(*modules)
        self.linear = nn.Linear(vocos_dim, out_channels)


    def forward(self, x: torch.Tensor, c: torch.Tensor = None):
        """encoder forward.

        Args:
            x (torch.Tensor): (batch_size, input_channels, length)

        Returns:
            x (torch.Tensor): (batch_size, encode_channels, length)
        """
        x = self.linear_pre(x.transpose(1,2))
        x = self.upsample(x.transpose(1,2))
        x = self.linear(x.transpose(1,2))

        return x.transpose(1,2)

class Encoder_with_downsample(nn.Module):
    """ Encoder module with convnext
    """
    def __init__(
        self,
        input_channels: int = 1024,
        vocos_dim: int = 1024,
        vocos_intermediate_dim: int = 2048,
        out_channels: int = 1024,
        sample_ratios: tuple = [2, 2],
    ):
        super().__init__()

        self.linear_pre = nn.Linear(input_channels, vocos_dim)

        modules = [
                    nn.Sequential(
                        SamplingBlock(
                            dim=vocos_dim,
                            groups=vocos_dim,
                            downsample_scale=ratio,
                        ),
                        VocosBackbone(
                            input_channels=vocos_dim,
                            dim=vocos_dim,
                            intermediate_dim=vocos_intermediate_dim,
                            num_layers=2,
                        )
                    ) for ratio in sample_ratios
                ]

        self.downsample = nn.Sequential(*modules)

        self.project = nn.Linear(vocos_dim, out_channels)

    def forward(self, x: torch.Tensor, *args):
        """encoder forward.

        Args:
            x (torch.Tensor): (batch_size, input_channels, length)

        Returns:
            x (torch.Tensor): (batch_size, encode_channels, length)
        """
        x = self.linear_pre(x.transpose(1,2))
        x = self.downsample(x.transpose(1,2))
        x = self.project(x.transpose(1,2))
        return x.transpose(1,2)

class Encoder_with_downsample_block(nn.Module):
    """ Encoder module with convnext
    """
    def __init__(
        self,
        input_channels: int = 1024,
        vocos_dim: int = 1024,
        vocos_intermediate_dim: int = 2048,
        out_channels: int = 1024,
        sample_ratios: tuple = [2, 2],
    ):
        super().__init__()

        self.linear_pre = nn.Linear(input_channels, vocos_dim)

        modules = [
                    nn.Sequential(
                        SamplingBlock(
                            dim=vocos_dim,
                            groups=vocos_dim,
                            downsample_scale=ratio,
                        ),
                        VocosResLSTMBackbone(
                            input_channels=vocos_dim,
                            dim=vocos_dim,
                            intermediate_dim=vocos_intermediate_dim,
                            num_layers=2,
                        )
                    ) for ratio in sample_ratios
                ]

        self.downsample = nn.Sequential(*modules)

        self.project = nn.Linear(vocos_dim, out_channels)

    def forward(self, x: torch.Tensor, *args):
        """encoder forward.

        Args:
            x (torch.Tensor): (batch_size, input_channels, length)

        Returns:
            x (torch.Tensor): (batch_size, encode_channels, length)
        """
        x = self.linear_pre(x.transpose(1,2))
        x = self.downsample(x.transpose(1,2))
        x = self.project(x.transpose(1,2))
        return x.transpose(1,2)
