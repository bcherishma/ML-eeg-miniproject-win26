import torch
import torch.nn as nn


class EEGNet(nn.Module):
    """EEGNet (Lawhern et al., 2018), adapted to 160 Hz.

    Input:  (batch, n_chans, n_times)
    Output: (batch, n_classes) logits
    """

    def __init__(self, n_chans=64, n_times=640, n_classes=2,
                 F1=8, D=2, kernel_length=80, sep_kernel=16, dropout=0.5):
        super().__init__()
        F2 = F1 * D

        # Block 1: temporal filters, then spatial filters across all channels
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel_length), padding="same", bias=False),   # temporal
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_chans, 1), groups=F1, bias=False),         # depthwise spatial
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )

        # Block 2: separable convolution (depthwise temporal + pointwise)
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, sep_kernel), padding="same",
                      groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )

        # time axis is shortened by 4 and then by 8 -> n_times // 32
        self.classifier = nn.Linear(F2 * (n_times // 32), n_classes)

    def forward(self, x):
        x = x.unsqueeze(1)                    # (B, C, T) -> (B, 1, C, T)
        x = self.block2(self.block1(x))
        return self.classifier(x.flatten(1))

    @torch.no_grad()
    def apply_max_norm(self):
        """Max-norm constraints from the paper. Called after every optimizer step."""
        w = self.block1[2].weight             # depthwise spatial filters
        w.copy_(torch.renorm(w, p=2, dim=0, maxnorm=1.0))
        w = self.classifier.weight
        w.copy_(torch.renorm(w, p=2, dim=0, maxnorm=0.25))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = EEGNet()
    out = m(torch.randn(4, 64, 640))
    print("output:", out.shape, "| trainable parameters:", count_parameters(m))