import torch
import torch.nn as nn

from networks.unet import (
    Dropout,
    Encoder,
    FeatureDropout,
    FeatureNoise,
    UpBlock,
)


class BoundaryHead(nn.Module):
    def __init__(self, in_channels):
        super(BoundaryHead, self).__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(in_channels, 1, kernel_size=1),
        )

    def forward(self, x):
        return self.layers(x)


class BoundaryAwareURPCDecoder(nn.Module):
    def __init__(self, params):
        super(BoundaryAwareURPCDecoder, self).__init__()
        self.ft_chns = params['feature_chns']
        self.n_class = params['class_num']
        assert len(self.ft_chns) == 5

        self.up1 = UpBlock(
            self.ft_chns[4], self.ft_chns[3], self.ft_chns[3], dropout_p=0.0)
        self.up2 = UpBlock(
            self.ft_chns[3], self.ft_chns[2], self.ft_chns[2], dropout_p=0.0)
        self.up3 = UpBlock(
            self.ft_chns[2], self.ft_chns[1], self.ft_chns[1], dropout_p=0.0)
        self.up4 = UpBlock(
            self.ft_chns[1], self.ft_chns[0], self.ft_chns[0], dropout_p=0.0)

        self.out_conv = nn.Conv2d(self.ft_chns[0], self.n_class, kernel_size=3, padding=1)
        self.out_conv_dp3 = nn.Conv2d(self.ft_chns[3], self.n_class, kernel_size=3, padding=1)
        self.out_conv_dp2 = nn.Conv2d(self.ft_chns[2], self.n_class, kernel_size=3, padding=1)
        self.out_conv_dp1 = nn.Conv2d(self.ft_chns[1], self.n_class, kernel_size=3, padding=1)
        self.boundary_head = BoundaryHead(self.ft_chns[0])
        self.feature_noise = FeatureNoise()

    def forward(self, feature, shape):
        x0, x1, x2, x3, x4 = feature
        x = self.up1(x4, x3)
        if self.training:
            aux3_logits = self.out_conv_dp3(Dropout(x, p=0.5))
        else:
            aux3_logits = self.out_conv_dp3(x)
        aux3_logits = torch.nn.functional.interpolate(aux3_logits, shape)

        x = self.up2(x, x2)
        if self.training:
            aux2_logits = self.out_conv_dp2(FeatureDropout(x))
        else:
            aux2_logits = self.out_conv_dp2(x)
        aux2_logits = torch.nn.functional.interpolate(aux2_logits, shape)

        x = self.up3(x, x1)
        if self.training:
            aux1_logits = self.out_conv_dp1(self.feature_noise(x))
        else:
            aux1_logits = self.out_conv_dp1(x)
        aux1_logits = torch.nn.functional.interpolate(aux1_logits, shape)

        x = self.up4(x, x0)
        main_logits = self.out_conv(x)
        boundary_logits = self.boundary_head(x)
        return main_logits, aux1_logits, aux2_logits, aux3_logits, boundary_logits


class BoundaryAwareURPCUNet(nn.Module):
    def __init__(self, in_chns, class_num):
        super(BoundaryAwareURPCUNet, self).__init__()

        params = {'in_chns': in_chns,
                  'feature_chns': [16, 32, 64, 128, 256],
                  'dropout': [0.05, 0.1, 0.2, 0.3, 0.5],
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu'}

        self.encoder = Encoder(params)
        self.decoder = BoundaryAwareURPCDecoder(params)

    def _forward_impl(self, x):
        shape = x.shape[2:]
        feature = self.encoder(x)
        return self.decoder(feature, shape)

    def forward(self, x):
        main_logits, aux1_logits, aux2_logits, aux3_logits, _ = self._forward_impl(x)
        return main_logits, aux1_logits, aux2_logits, aux3_logits

    def forward_with_boundary(self, x):
        return self._forward_impl(x)
