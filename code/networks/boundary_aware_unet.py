import torch.nn as nn

from networks.unet import Encoder, UpBlock


class BoundaryAwareDecoder(nn.Module):
    def __init__(self, params):
        super(BoundaryAwareDecoder, self).__init__()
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
        self.out_conv = nn.Conv2d(
            self.ft_chns[0], self.n_class, kernel_size=3, padding=1)

    def forward(self, feature):
        x0, x1, x2, x3, x4 = feature
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        decoded_feature = self.up4(x, x0)
        seg_logits = self.out_conv(decoded_feature)
        return seg_logits, decoded_feature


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
            nn.Conv2d(in_channels, 1, kernel_size=1)
        )

    def forward(self, x):
        return self.layers(x)


class BoundaryAwareUNet(nn.Module):
    def __init__(self, in_chns, class_num):
        super(BoundaryAwareUNet, self).__init__()

        params = {'in_chns': in_chns,
                  'feature_chns': [16, 32, 64, 128, 256],
                  'dropout': [0.05, 0.1, 0.2, 0.3, 0.5],
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu'}

        self.encoder = Encoder(params)
        self.decoder = BoundaryAwareDecoder(params)
        self.boundary_head = BoundaryHead(params['feature_chns'][0])

    def _forward_impl(self, x):
        feature = self.encoder(x)
        seg_logits, decoded_feature = self.decoder(feature)
        boundary_logits = self.boundary_head(decoded_feature)
        return seg_logits, boundary_logits

    def forward(self, x):
        seg_logits, _ = self._forward_impl(x)
        return seg_logits

    def forward_with_boundary(self, x):
        return self._forward_impl(x)
