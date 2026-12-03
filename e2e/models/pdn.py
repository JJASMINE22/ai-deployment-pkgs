from torch import nn


class PDN(nn.Sequential):
    def __init__(
            self,
            in_channels: int = 3,
            out_channels: int = 384,
            padding: bool = False
    ):
        pad_mult = 1 if padding else 0

        args = (
            nn.Conv2d(in_channels=in_channels, out_channels=256, kernel_size=4,
                      padding=3 * pad_mult),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=4,
                      padding=3 * pad_mult),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * pad_mult),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3,
                      padding=1 * pad_mult),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=512, out_channels=out_channels, kernel_size=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=out_channels, out_channels=out_channels,
                      kernel_size=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_channels, 10),
            nn.Softmax(dim=-1)
        )

        super().__init__(*args)
