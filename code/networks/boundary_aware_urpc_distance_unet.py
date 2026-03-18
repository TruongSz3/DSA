import torch.nn as nn
import torch.nn.functional as F

from networks.unet import Dropout, Encoder, FeatureDropout, FeatureNoise, UpBlock


class GeometryHead(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GeometryHead, self).__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1),
        )

    def forward(self, x):
        return self.layers(x)


class BoundaryAwareURPCDistanceDecoder(nn.Module):
    def __init__(self, params):
        super(BoundaryAwareURPCDistanceDecoder, self).__init__()
        self.ft_chns = params['feature_chns']
        self.n_class = params['class_num']
        assert len(self.ft_chns) == 5

        self.up1 = UpBlock(self.ft_chns[4], self.ft_chns[3], self.ft_chns[3], dropout_p=0.0)
        self.up2 = UpBlock(self.ft_chns[3], self.ft_chns[2], self.ft_chns[2], dropout_p=0.0)
        self.up3 = UpBlock(self.ft_chns[2], self.ft_chns[1], self.ft_chns[1], dropout_p=0.0)
        self.up4 = UpBlock(self.ft_chns[1], self.ft_chns[0], self.ft_chns[0], dropout_p=0.0)

        self.main_head = nn.Conv2d(self.ft_chns[0], self.n_class, kernel_size=3, padding=1)
        self.aux_head_3 = nn.Conv2d(self.ft_chns[3], self.n_class, kernel_size=3, padding=1)
        self.aux_head_2 = nn.Conv2d(self.ft_chns[2], self.n_class, kernel_size=3, padding=1)
        self.aux_head_1 = nn.Conv2d(self.ft_chns[1], self.n_class, kernel_size=3, padding=1)
        self.boundary_head = GeometryHead(self.ft_chns[0], 1)
        self.distance_head = GeometryHead(self.ft_chns[0], self.n_class)
        self.feature_noise = FeatureNoise()

    def forward(self, feature, shape):
        x0, x1, x2, x3, x4 = feature
        x = self.up1(x4, x3)
        aux3_logits = self.aux_head_3(Dropout(x, p=0.5) if self.training else x)
        aux3_logits = F.interpolate(aux3_logits, shape, mode='bilinear', align_corners=True)

        x = self.up2(x, x2)
        aux2_logits = self.aux_head_2(FeatureDropout(x) if self.training else x)
        aux2_logits = F.interpolate(aux2_logits, shape, mode='bilinear', align_corners=True)

        x = self.up3(x, x1)
        aux1_logits = self.aux_head_1(self.feature_noise(x) if self.training else x)
        aux1_logits = F.interpolate(aux1_logits, shape, mode='bilinear', align_corners=True)

        x = self.up4(x, x0)
        main_logits = self.main_head(x)
        boundary_logits = self.boundary_head(x)
        distance_logits = self.distance_head(x)
        return main_logits, aux1_logits, aux2_logits, aux3_logits, boundary_logits, distance_logits


class BoundaryAwareURPCDistanceUNet(nn.Module):
    def __init__(self, in_chns, class_num):
        super(BoundaryAwareURPCDistanceUNet, self).__init__()
        params = {
            'in_chns': in_chns,
            'feature_chns': [16, 32, 64, 128, 256],
            'dropout': [0.05, 0.1, 0.2, 0.3, 0.5],
            'class_num': class_num,
            'bilinear': False,
            'acti_func': 'relu',
        }
        self.encoder = Encoder(params)
        self.decoder = BoundaryAwareURPCDistanceDecoder(params)

    def _forward_impl(self, x):
        feature = self.encoder(x)
        return self.decoder(feature, x.shape[2:])

    def forward(self, x):
        main_logits, aux1_logits, aux2_logits, aux3_logits, _, _ = self._forward_impl(x)
        return main_logits, aux1_logits, aux2_logits, aux3_logits

    def forward_with_geometry(self, x):
        return self._forward_impl(x)
