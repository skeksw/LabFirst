
import math
from collections import OrderedDict

import torch
import torch.nn as nn


NUM_CLASSES = 120

# Официальные веса RegNetY-400MF, ImageNet V2
WEIGHTS_URL = (
    "https://download.pytorch.org/models/"
    "regnet_y_400mf-e6988f5f.pth"
)


# Свёртка + BatchNorm + ReLU
class ConvBNAct(nn.Sequential):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        groups=1,
        activation=True
    ):
        padding = (kernel_size - 1) // 2

        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False
            ),
            nn.BatchNorm2d(out_channels)
        ]

        if activation:
            layers.append(nn.ReLU(inplace=True))

        super().__init__(*layers)


# Блок Squeeze-and-Excitation
class SEBlock(nn.Module):
    def __init__(self, input_channels, squeeze_channels):
        super().__init__()

        self.avgpool = nn.AdaptiveAvgPool2d(1)

        self.fc1 = nn.Conv2d(
            input_channels,
            squeeze_channels,
            kernel_size=1
        )

        self.fc2 = nn.Conv2d(
            squeeze_channels,
            input_channels,
            kernel_size=1
        )

        self.activation = nn.ReLU(inplace=True)
        self.scale_activation = nn.Sigmoid()

    def forward(self, x):
        scale = self.avgpool(x)
        scale = self.fc1(scale)
        scale = self.activation(scale)
        scale = self.fc2(scale)
        scale = self.scale_activation(scale)

        return x * scale


# Преобразование признаков внутри блока
class BottleneckTransform(nn.Sequential):
    def __init__(
        self,
        width_in,
        width_out,
        stride,
        group_width,
        se_ratio
    ):
        layers = OrderedDict()

        bottleneck_width = width_out
        groups = bottleneck_width // group_width

        # Свёртка 1x1
        layers["a"] = ConvBNAct(
            width_in,
            bottleneck_width,
            kernel_size=1
        )

        # Групповая свёртка 3x3
        layers["b"] = ConvBNAct(
            bottleneck_width,
            bottleneck_width,
            kernel_size=3,
            stride=stride,
            groups=groups
        )

        # SE использует число каналов на входе блока
        squeeze_channels = int(round(se_ratio * width_in))

        layers["se"] = SEBlock(
            bottleneck_width,
            squeeze_channels
        )

        # Финальная свёртка 1x1
        layers["c"] = ConvBNAct(
            bottleneck_width,
            width_out,
            kernel_size=1,
            activation=False
        )

        super().__init__(layers)


# Остаточный блок RegNetY
class RegNetBlock(nn.Module):
    def __init__(
        self,
        width_in,
        width_out,
        stride,
        group_width=8,
        se_ratio=0.25
    ):
        super().__init__()

        # Проекция для согласования размеров
        if width_in != width_out or stride != 1:
            self.proj = ConvBNAct(
                width_in,
                width_out,
                kernel_size=1,
                stride=stride,
                activation=False
            )
        else:
            self.proj = None

        self.f = BottleneckTransform(
            width_in,
            width_out,
            stride,
            group_width,
            se_ratio
        )

        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        if self.proj is not None:
            shortcut = self.proj(x)
        else:
            shortcut = x

        out = self.f(x)
        out = shortcut + out

        return self.activation(out)


# Этап сети, содержащий несколько блоков
class RegNetStage(nn.Sequential):
    def __init__(
        self,
        width_in,
        width_out,
        stride,
        depth,
        stage_index
    ):
        super().__init__()

        for i in range(depth):
            block = RegNetBlock(
                width_in if i == 0 else width_out,
                width_out,
                stride if i == 0 else 1
            )

            self.add_module(
                f"block{stage_index}-{i}",
                block
            )


# Полная архитектура RegNetY-400MF
class RegNetY400MF(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        # Начальный слой
        self.stem = ConvBNAct(
            3,
            32,
            kernel_size=3,
            stride=2
        )

        # Параметры этапов RegNetY-400MF
        stage_widths = [48, 104, 208, 440]
        stage_depths = [1, 3, 6, 6]

        stages = OrderedDict()
        width_in = 32

        for i, (width_out, depth) in enumerate(
            zip(stage_widths, stage_depths),
            start=1
        ):
            stages[f"block{i}"] = RegNetStage(
                width_in=width_in,
                width_out=width_out,
                stride=2,
                depth=depth,
                stage_index=i
            )

            width_in = width_out

        self.trunk_output = nn.Sequential(stages)

        # Усреднение признаков
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Классификатор на 120 пород
        self.fc = nn.Linear(440, num_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                fan_out = (
                    module.kernel_size[0]
                    * module.kernel_size[1]
                    * module.out_channels
                )

                nn.init.normal_(
                    module.weight,
                    mean=0.0,
                    std=math.sqrt(2.0 / fan_out)
                )

            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.trunk_output(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


# Создание модели и загрузка весов ImageNet
def create_model(pretrained=True):
    model = RegNetY400MF()

    if pretrained:
        state_dict = torch.hub.load_state_dict_from_url(
            WEIGHTS_URL,
            map_location="cpu",
            progress=True,
            check_hash=True
        )

        # Удаляем классификатор ImageNet на 1000 классов
        state_dict.pop("fc.weight")
        state_dict.pop("fc.bias")

        # Загружаем остальные предобученные параметры
        result = model.load_state_dict(
            state_dict,
            strict=False
        )

        # Допускается отсутствие только нового классификатора
        assert set(result.missing_keys) == {
            "fc.weight",
            "fc.bias"
        }, result.missing_keys

        assert not result.unexpected_keys, result.unexpected_keys

        print("Веса ImageNet успешно загружены.")

    return model
