from torch import nn

from torchvision.transforms import (
    Resize,
    ToTensor,
    Normalize,
    Compose
)

def load_model():

    return nn.Sequential(
        nn.Conv2d(
            3, 32, 3, 1, 1
        ),
        nn.ReLU(),
        nn.Conv2d(
            32, 32, 3, 1, 1
        ),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(1, -1),
        nn.Linear(32, 5),
    ).eval()

compose = Compose(
    [
        Resize((32, 32)),
        ToTensor(),
        Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5],
        ),
    ]
)
