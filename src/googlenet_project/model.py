import torch
from torch import nn


def scale_channels(channels, width_multiplier):
    return max(1, int(round(channels * width_multiplier)))


class InceptionBlock(nn.Module):
    def __init__(self, in_channels, ch1, ch3_reduce, ch3,ch5_reduce, ch5, pool_proj):
        super().__init__()

        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, ch1, kernel_size=1),
            nn.ReLU(inplace=True)
        )

        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, ch3_reduce, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch3_reduce, ch3, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.branch5 = nn.Sequential(
            nn.Conv2d(in_channels, ch5_reduce, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch5_reduce, ch5, kernel_size=5, padding=2),
            nn.ReLU(inplace=True)
        )

        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return torch.cat([
            self.branch1(x),
            self.branch3(x),
            self.branch5(x),
            self.branch_pool(x)
        ], dim=1)


class AuxiliaryClassifier(nn.Module):
    def __init__(self, in_channels, num_classes, width_multiplier):
        super().__init__()

        hidden_channels = scale_channels(128, width_multiplier)
        hidden_features = scale_channels(1024, width_multiplier)

        self.layers = nn.Sequential(
            nn.AvgPool2d(kernel_size=5, stride=3),
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(hidden_channels * 4 * 4, hidden_features),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.7),
            nn.Linear(hidden_features, num_classes)
        )

    def forward(self, x):
        return self.layers(x)


class GoogLeNet(nn.Module):
    def __init__(
        self,
        num_classes=6,
        use_aux=True,
        normalization="lrn",
        width_multiplier=1.0,
        extra_inception_blocks=0,
        extra_inception_positions=None
    ):
        super().__init__()
        self.num_classes = num_classes

        if width_multiplier <= 0:
            raise ValueError("width_multiplier must be positive")

        self.use_aux = use_aux
        self.width_multiplier = width_multiplier

        # Масштабирование каналов 
        c = lambda channels: scale_channels(channels, width_multiplier)

        # Дополнительные блоки можно вставлять ПОСЛЕ любого стандартного Inception
        valid_positions = {
            "3a", "3b",
            "4a", "4b", "4c", "4d", "4e",
            "5a", "5b"
        }

        if extra_inception_positions is None:
            # Если позиции не указаны явно, добавляем блоки после последнего Inception
            extra_inception_positions = (
                ["5b"] * extra_inception_blocks
            )

        if len(extra_inception_positions) != extra_inception_blocks:
            raise ValueError("Number of extra positions must match extra_inception_blocks")

        for position in extra_inception_positions:
            if position not in valid_positions:
                raise ValueError(f"Invalid extra Inception position: {position}")

        # Для доп блоков
        output_channels = {
            "3a": c(256),
            "3b": c(480),
            "4a": c(512),
            "4b": c(512),
            "4c": c(512),
            "4d": c(528),
            "4e": c(832),
            "5a": c(832),
            "5b": c(1024)
        }

        self.extra_inceptions = nn.ModuleDict()

        for index, position in enumerate(extra_inception_positions):
            in_channels = output_channels[position]

            # Новый Inception сохраняет количество каналов
            branch_channels = in_channels // 4
            remaining_channels = (in_channels - 3 * branch_channels)

            extra_block = InceptionBlock(
                in_channels=in_channels,
                ch1=branch_channels,
                ch3_reduce=max(1, in_channels // 8),
                ch3=branch_channels,
                ch5_reduce=max(1, in_channels // 16),
                ch5=branch_channels,
                pool_proj=remaining_channels
            )

            self.extra_inceptions[f"extra_{index}_{position}"] = extra_block

        if normalization == "lrn":
            norm1 = nn.LocalResponseNorm(
                size=5, alpha=0.0001, beta=0.75, k=2
            )
            norm2 = nn.LocalResponseNorm(
                size=5, alpha=0.0001, beta=0.75, k=2
            )

        elif normalization == "batchnorm":
            norm1 = nn.BatchNorm2d(c(64))
            norm2 = nn.BatchNorm2d(c(192))

        else:
            raise ValueError(f"Unknown normalization: {normalization}")

        # Начало сети
        self.stem = nn.Sequential(
            nn.Conv2d(3, c(64), kernel_size=7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            norm1,
            nn.Conv2d(c(64), c(64), kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c(64), c(192), kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            norm2,
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)
        )

        # Inception 3
        self.inception3a = InceptionBlock(
                                        in_channels=c(192),
                                        ch1=c(64),
                                        ch3_reduce=c(96),
                                        ch3=c(128),
                                        ch5_reduce=c(16),
                                        ch5=c(32),
                                        pool_proj=c(32)
                                        )
        self.inception3b = InceptionBlock(
                                        in_channels=c(256),
                                        ch1=c(128),
                                        ch3_reduce=c(128),
                                        ch3=c(192),
                                        ch5_reduce=c(32),
                                        ch5=c(96),
                                        pool_proj=c(64)
                                        )
        self.pool3 = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)

        # Inception 4
        self.inception4a = InceptionBlock(
                                        in_channels=c(480),
                                        ch1=c(192),
                                        ch3_reduce=c(96),
                                        ch3=c(208),
                                        ch5_reduce=c(16),
                                        ch5=c(48),
                                        pool_proj=c(64)
                                        )
        self.inception4b = InceptionBlock(
                                        in_channels=c(512),
                                        ch1=c(160),
                                        ch3_reduce=c(112),
                                        ch3=c(224),
                                        ch5_reduce=c(24),
                                        ch5=c(64),
                                        pool_proj=c(64)
                                        )
        self.inception4c = InceptionBlock(
                                        in_channels=c(512),
                                        ch1=c(128),
                                        ch3_reduce=c(128),
                                        ch3=c(256),
                                        ch5_reduce=c(24),
                                        ch5=c(64),
                                        pool_proj=c(64)
                                        )
        self.inception4d = InceptionBlock(
                                        in_channels=c(512),
                                        ch1=c(112),
                                        ch3_reduce=c(144),
                                        ch3=c(288),
                                        ch5_reduce=c(32),
                                        ch5=c(64),
                                        pool_proj=c(64)
                                        )
        self.inception4e = InceptionBlock(
                                        in_channels=c(528),
                                        ch1=c(256),
                                        ch3_reduce=c(160),
                                        ch3=c(320),
                                        ch5_reduce=c(32),
                                        ch5=c(128),
                                        pool_proj=c(128)
                                        )
        self.pool4 = nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)

        # Вспомогательные классификаторы
        self.aux1 = AuxiliaryClassifier(c(512), num_classes, width_multiplier)

        self.aux2 = AuxiliaryClassifier(c(528), num_classes, width_multiplier)

        # Inception 5
        self.inception5a = InceptionBlock(
                                        in_channels=c(832),
                                        ch1=c(256),
                                        ch3_reduce=c(160),
                                        ch3=c(320),
                                        ch5_reduce=c(32),
                                        ch5=c(128),
                                        pool_proj=c(128)
                                        )
        self.inception5b = InceptionBlock(
                                        in_channels=c(832),
                                        ch1=c(384),
                                        ch3_reduce=c(192),
                                        ch3=c(384),
                                        ch5_reduce=c(48),
                                        ch5=c(128),
                                        pool_proj=c(128)
                                        )

        # Основной крассификатор
        self.classifier = nn.Sequential(
            nn.AvgPool2d(kernel_size=7, stride=1),
            nn.Dropout(p=0.4),
            nn.Flatten(),
            nn.Linear(c(1024), num_classes)
        )

        self._initialize_weights()

    def _apply_extra_inception(self, x, position):
        # Если для этой позиции нет дополнительных блоков, x остаётся без изменений
        for name, block in self.extra_inceptions.items():
            if name.endswith(f"_{position}"):
                x = block(x)

        return x

    def _initialize_weights(self):
        for module in self.modules():

            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.Linear):
                if module.out_features == self.num_classes:
                    nn.init.normal_(module.weight, mean=0.0, std=0.01)
                else:
                    nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.stem(x)

        x = self.inception3a(x)
        x = self._apply_extra_inception(x, "3a")

        x = self.inception3b(x)
        x = self._apply_extra_inception(x, "3b")

        x = self.pool3(x)

        x = self.inception4a(x)
        x = self._apply_extra_inception(x, "4a")
        aux1 = self.aux1(x) if self.use_aux and self.training else None

        x = self.inception4b(x)
        x = self._apply_extra_inception(x, "4b")

        x = self.inception4c(x)
        x = self._apply_extra_inception(x, "4c")

        x = self.inception4d(x)
        x = self._apply_extra_inception(x, "4d")
        aux2 = self.aux2(x) if self.use_aux and self.training else None

        x = self.inception4e(x)
        x = self._apply_extra_inception(x, "4e")

        x = self.pool4(x)

        x = self.inception5a(x)
        x = self._apply_extra_inception(x, "5a")

        x = self.inception5b(x)
        x = self._apply_extra_inception(x, "5b")

        main = self.classifier(x)

        if self.training and self.use_aux:
            return main, aux1, aux2

        return main