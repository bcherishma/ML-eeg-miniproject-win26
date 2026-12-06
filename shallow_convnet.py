import torch
import torch.nn as nn


class ShallowConvNet(nn.Module):
    """Shallow ConvNet (Schirrmeister et al., 2017), adapted to 160 Hz.

    Input:  (batch, n_chans, n_times)
    Output: (batch, n_classes) logits

    The paper used 250 Hz data with a 25-sample temporal kernel and 75/15 pooling.
    EEGMMIDB is sampled at 160 Hz, so these lengths are scaled by 160/250 = 0.64
    (25 -> 16, 75 -> 48, 15 -> 10).
    """

    def __init__(self, n_chans=64, n_times=640, n_classes=2,
                 n_filters=40, kernel_length=16, pool_length=48, pool_stride=10,
                 dropout=0.5):
        super().__init__()

        # Temporal convolution, then spatial convolution across all channels
        self.temporal = nn.Conv2d(1, n_filters, (1, kernel_length), bias=False)
        self.spatial = nn.Conv2d(n_filters, n_filters, (n_chans, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filters)
        self.pool = nn.AvgPool2d((1, pool_length), stride=(1, pool_stride))
        self.dropout = nn.Dropout(dropout)

        # length of the time axis after the temporal conv and the pooling
        n_out = (n_times - kernel_length + 1 - pool_length) // pool_stride + 1
        self.classifier = nn.Linear(n_filters * n_out, n_classes)

    def forward(self, x):
        x = x.unsqueeze(1)                    # (B, C, T) -> (B, 1, C, T)
        x = self.spatial(self.temporal(x))    # (B, F, 1, T')
        x = self.bn(x)
        x = x ** 2                            # square nonlinearity
        x = self.pool(x)
        x = torch.log(torch.clamp(x, min=1e-6))   # log of the band power
        x = self.dropout(x)
        return self.classifier(x.flatten(1))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = ShallowConvNet()
    out = m(torch.randn(4, 64, 640))
    print("output:", out.shape, "| trainable parameters:", count_parameters(m))
