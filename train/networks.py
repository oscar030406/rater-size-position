"""The six segmentation networks. All take images of three channels and return one map of logits per structure."""
import timm
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights
from torchvision.models.segmentation import deeplabv3_resnet50
from transformers import SegformerConfig, SegformerForSemanticSegmentation


def resize(x, like):
    return F.interpolate(x, size=like.shape[-2:], mode="bilinear", align_corners=False)


def conv(c_in, c_out):
    return nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)


def double_conv(c_in, c_out):
    return nn.Sequential(*conv(c_in, c_out), *conv(c_out, c_out))


class ScratchUNet(nn.Module):
    def __init__(self, structures, pretrained=False):
        super().__init__()
        w = 32
        self.e1 = double_conv(3, w)
        self.e2 = double_conv(w, w * 2)
        self.e3 = double_conv(w * 2, w * 4)
        self.e4 = double_conv(w * 4, w * 8)
        self.bot = double_conv(w * 8, w * 16)
        self.u4 = nn.ConvTranspose2d(w * 16, w * 8, 2, stride=2)
        self.d4 = double_conv(w * 16, w * 8)
        self.u3 = nn.ConvTranspose2d(w * 8, w * 4, 2, stride=2)
        self.d3 = double_conv(w * 8, w * 4)
        self.u2 = nn.ConvTranspose2d(w * 4, w * 2, 2, stride=2)
        self.d2 = double_conv(w * 4, w * 2)
        self.u1 = nn.ConvTranspose2d(w * 2, w, 2, stride=2)
        self.d1 = double_conv(w * 2, w)
        self.head = nn.Conv2d(w, structures, 1)

    def forward(self, x):
        x1 = self.e1(x)
        x2 = self.e2(F.max_pool2d(x1, 2))
        x3 = self.e3(F.max_pool2d(x2, 2))
        x4 = self.e4(F.max_pool2d(x3, 2))
        y = self.bot(F.max_pool2d(x4, 2))
        y = self.d4(torch.cat([self.u4(y), x4], dim=1))
        y = self.d3(torch.cat([self.u3(y), x3], dim=1))
        y = self.d2(torch.cat([self.u2(y), x2], dim=1))
        y = self.d1(torch.cat([self.u1(y), x1], dim=1))
        return self.head(y)


class ResNet34UNet(nn.Module):
    def __init__(self, structures, pretrained=True):
        super().__init__()
        self.enc = timm.create_model("resnet34", pretrained=pretrained, features_only=True)
        c0, c1, c2, c3, c4 = self.enc.feature_info.channels()
        self.d4 = double_conv(c4 + c3, 256)
        self.d3 = double_conv(256 + c2, 128)
        self.d2 = double_conv(128 + c1, 64)
        self.d1 = double_conv(64 + c0, 64)
        self.head = nn.Sequential(*conv(64, 32), nn.Conv2d(32, structures, 1))

    def forward(self, x):
        *skips, y = self.enc(x)
        for block, skip in zip((self.d4, self.d3, self.d2, self.d1), reversed(skips)):
            y = block(torch.cat([resize(y, skip), skip], dim=1))
        return self.head(resize(y, x))


class DeepLabV3(nn.Module):
    def __init__(self, structures, pretrained=True):
        super().__init__()
        backbone = ResNet50_Weights.DEFAULT if pretrained else None
        self.net = deeplabv3_resnet50(weights=None, weights_backbone=backbone, num_classes=structures)

    def forward(self, x):
        return self.net(x)["out"]


class ConvNeXtFPN(nn.Module):
    def __init__(self, structures, pretrained=True):
        super().__init__()
        self.enc = timm.create_model("convnext_tiny", pretrained=pretrained, features_only=True)
        channels = self.enc.feature_info.channels()
        self.lat = nn.ModuleList([nn.Conv2d(c, 128, 1) for c in channels])
        self.smooth = nn.ModuleList([nn.Sequential(*conv(128, 128)) for _ in channels])
        self.fuse = nn.Sequential(*conv(128 * 4, 128), nn.Conv2d(128, structures, 1))

    def forward(self, x):
        levels = [lateral(f) for lateral, f in zip(self.lat, self.enc(x))]
        for i in (2, 1, 0):
            levels[i] = levels[i] + resize(levels[i + 1], levels[i])
        levels = [smooth(level) for smooth, level in zip(self.smooth, levels)]
        return resize(self.fuse(torch.cat([resize(level, levels[0]) for level in levels], dim=1)), x)


class SegFormerB0(nn.Module):
    def __init__(self, structures, pretrained=True):
        super().__init__()
        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b0", num_labels=structures, ignore_mismatched_sizes=True)
        else:
            self.net = SegformerForSemanticSegmentation(SegformerConfig(num_labels=structures))     # the sizes of B0 are the default

    def forward(self, x):
        return resize(self.net(pixel_values=x).logits, x)


def instance_conv(c_in, c_out, stride=1):
    return (nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1), nn.InstanceNorm2d(c_out, affine=True),
            nn.LeakyReLU(0.01, inplace=True))


class NNUNet2D(nn.Module):
    """The plain convolutional U-Net that nnU-Net v2 sets up for images of 256 x 256 pixels.

    In training it returns the logits at full, half, quarter and eighth resolution.
    """

    def __init__(self, structures, pretrained=False):
        super().__init__()
        widths = [32, 64, 128, 256, 512, 512]
        self.enc = nn.ModuleList([nn.Sequential(*instance_conv(c_in, c, stride=1 if i == 0 else 2), *instance_conv(c, c))
                                  for i, (c_in, c) in enumerate(zip([3, *widths], widths))])
        self.ups, self.dec = nn.ModuleList(), nn.ModuleList()
        for below, c in zip(widths[:0:-1], widths[-2::-1]):
            self.ups.append(nn.ConvTranspose2d(below, c, 2, stride=2, bias=False))
            self.dec.append(nn.Sequential(*instance_conv(2 * c, c), *instance_conv(c, c)))
        self.ds_heads = nn.ModuleList([nn.Conv2d(c, structures, 1) for c in widths[:4]])
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(module.weight, a=0.01, mode="fan_out", nonlinearity="leaky_relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        skips = []
        for stage in self.enc:
            x = stage(x)
            skips.append(x)
        outputs = []
        for up, block, skip in zip(self.ups, self.dec, skips[-2::-1]):
            x = block(torch.cat([up(x), skip], dim=1))
            outputs.append(x)
        if self.training:
            return [head(y) for head, y in zip(self.ds_heads, reversed(outputs))]
        return self.ds_heads[0](outputs[-1])


NETWORKS = {"nnunet_2d": NNUNet2D, "deeplabv3_r50": DeepLabV3, "fpn_convnext": ConvNeXtFPN, "unet_r34": ResNet34UNet,
            "segformer_b0": SegFormerB0, "unet_scratch": ScratchUNet}
# Parameters of the encoder, by the start of their names. Encoders come with ImageNet weights, except in nnunet_2d and unet_scratch.
ENCODERS = {"nnunet_2d": ("enc.",), "deeplabv3_r50": ("net.backbone.",), "fpn_convnext": ("enc.",), "unet_r34": ("enc.",),
            "segformer_b0": ("net.segformer.",), "unet_scratch": ("e1.", "e2.", "e3.", "e4.", "bot.")}
