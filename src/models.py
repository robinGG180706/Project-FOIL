from typing import Optional
import random
import numpy as np
import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, Subset

"""
Usage:
    from models import get_model, get_optimizer, WEIGHT_DECAY
    model = get_model("inception").to(DEVICE)
    optimizer = get_optimizer("inception", model)                             # no weight decay
    optimizer = get_optimizer("inception", model, weight_decay=WEIGHT_DECAY)  # weight decay
"""

def init_weights(module): # Xavier initialization
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


# -------------------------------------------------------------------------- #
#                                INCEPTION                                   #
# -------------------------------------------------------------------------- #
class ConvModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, use_batchnorm=True):
        super().__init__()
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                            padding=kernel_size // 2, bias=not use_batchnorm)]
        if use_batchnorm:
            bn = nn.BatchNorm2d(out_channels)
            bn.weight.requires_grad_(False)
            layers.append(bn)
        layers.append(nn.ReLU())
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class InceptionModule(nn.Module):
    """1x1 and 3x3 convolutions in parallel, concatenated along the channels."""

    def __init__(self, in_channels, ch1, ch3, use_batchnorm=True):
        super().__init__()
        self.conv1 = ConvModule(in_channels, ch1, 1, use_batchnorm=use_batchnorm)
        self.conv3 = ConvModule(in_channels, ch3, 3, use_batchnorm=use_batchnorm)

    def forward(self, x):
        return torch.cat([self.conv1(x), self.conv3(x)], dim=1)  # ch1 + ch3 channels


class DownsampleModule(nn.Module):
    """Strided 3x3 convolution and max-pool in parallel. Halves height and width."""

    def __init__(self, in_channels, ch3, use_batchnorm=True):
        super().__init__()
        self.conv = ConvModule(in_channels, ch3, 3, stride=2, use_batchnorm=use_batchnorm)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return torch.cat([self.conv(x), self.pool(x)], dim=1)  # ch3 + in_channels


class SmallInception(nn.Module):
    def __init__(self, use_batchnorm=True, num_classes=10):
        super().__init__()
        bn = use_batchnorm
        self.features = nn.Sequential(
            ConvModule(3, 96, 3, use_batchnorm=bn),   # 28x28,  96 channels
            InceptionModule(96, 32, 32, bn),          # 28x28,  64
            InceptionModule(64, 32, 48, bn),          # 28x28,  80
            DownsampleModule(80, 80, bn),             # 14x14, 160
            InceptionModule(160, 112, 48, bn),        # 14x14, 160
            InceptionModule(160, 96, 64, bn),         # 14x14, 160
            InceptionModule(160, 80, 80, bn),         # 14x14, 160
            InceptionModule(160, 48, 96, bn),         # 14x14, 144
            DownsampleModule(144, 96, bn),            #  7x7,  240
            InceptionModule(240, 176, 160, bn),       #  7x7,  336
            InceptionModule(336, 176, 160, bn),       #  7x7,  336
        )
        self.pool = nn.AvgPool2d(kernel_size=7)       #  1x1,  336
        self.out = nn.Linear(336, num_classes)
        self.apply(init_weights)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.out(x)


# -------------------------------------------------------------------------- #
#                                 ALEXNET                                    #
# -------------------------------------------------------------------------- #
class SmallAlexNet(nn.Module): # Two (conv 5x5 -> max-pool 3x3 -> LRN) blocks, then 384, 192 and 10 units.
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),  # 28x28 -> 14x14
            nn.LocalResponseNorm(size=9, alpha=0.001, beta=0.75, k=1.0),
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),  # 14x14 -> 7x7
            nn.LocalResponseNorm(size=9, alpha=0.001, beta=0.75, k=1.0),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 384),
            nn.ReLU(),
            nn.Linear(384, 192),
            nn.ReLU(),
            nn.Linear(192, num_classes),
        )
        self.apply(init_weights)

    def forward(self, x):
        return self.fc(self.conv(x))


# -------------------------------------------------------------------------- #
#                                    MLP                                     #
# -------------------------------------------------------------------------- #
class MLP(nn.Module):  # change num_hidden from 1 to 3 if running 3x512 model
    def __init__(self, num_hidden=1, hidden_dim=512, dim_in=3 * 28 * 28, num_classes=10):
        super().__init__()
        layers = [nn.Flatten()]
        for _ in range(num_hidden):
            layers += [nn.Linear(dim_in, hidden_dim), nn.ReLU()]
            dim_in = hidden_dim
        layers.append(nn.Linear(hidden_dim, num_classes))
        self.net = nn.Sequential(*layers)
        self.apply(init_weights)

    def forward(self, x):
        return self.net(x)



# -------------------------------------------------------------------------- #
#                            SHARED FUNCTIONS                                #
# -------------------------------------------------------------------------- #
MODELS = {
    "inception": lambda: SmallInception(use_batchnorm=True),
    "inception_no_bn": lambda: SmallInception(use_batchnorm=False),
    "alexnet": lambda: SmallAlexNet(),
    "mlp_3x512": lambda: MLP(num_hidden=3),
    "mlp_1x512": lambda: MLP(num_hidden=1),
}

# Initial learning rates from Appendix A
LEARNING_RATES = {
    "inception": 0.1,
    "inception_no_bn": 0.1,
    "alexnet": 0.01,
    "mlp_3x512": 0.01,
    "mlp_1x512": 0.01,
}

MOMENTUM = 0.9       # from Appendix A
WEIGHT_DECAY = 5e-4  # our choice (same as HW2): the paper does not give its value


def get_model(name):
    """Create a new, untrained model from its name."""
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODELS)}")
    return MODELS[name]()


def get_optimizer(name, model, weight_decay=0.0):
    """SGD with the paper's settings. Weight decay is off by default.

    Without weight decay: get_optimizer("inception", model)
    With weight decay:    get_optimizer("inception", model, weight_decay=WEIGHT_DECAY)
    """
    return torch.optim.SGD(model.parameters(), lr=LEARNING_RATES[name],
                           momentum=MOMENTUM, weight_decay=weight_decay)


def count_parameters(model):
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    PAPER_COUNTS = {  # Table 1
        "inception": 1_649_402,
        "inception_no_bn": 1_649_402,
        "alexnet": 1_387_786,
        "mlp_3x512": 1_735_178,
        "mlp_1x512": 1_209_866,
    }
    x = torch.randn(2, 3, 28, 28)
    for name, expected in PAPER_COUNTS.items():
        model = get_model(name)
        n = count_parameters(model)
        assert model(x).shape == (2, 10), name
        assert n == expected, f"{name}: {n} parameters, paper has {expected}"
        print(f"{name:16s} {n:>9,} parameters, same as the paper")