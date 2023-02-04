import torch
import torch.nn as nn


def conv3x3(in_channels, out_channels, stride=1, padding=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3,
                     stride=stride, padding=padding)


def conv1x1(in_channels, out_channels, stride=1, padding=0):
    return nn.Conv2d(in_channels, out_channels, kernel_size=1,
                     stride=stride, padding=padding)


# Conv3x3 + PReLU
class conv3x3_f(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(conv3x3_f, self).__init__()
        self.conv = conv3x3(in_channels, out_channels, stride)
        self.relu = nn.PReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        return x


# Conv1x1 + PReLU
class conv1x1_f(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(conv1x1_f, self).__init__()
        self.conv = conv1x1(in_channels, out_channels, stride)
        self.relu = nn.PReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        return x


# Residual Block
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = conv3x3(in_channels, out_channels)
        self.relu = nn.PReLU()
        self.conv2 = conv3x3(out_channels, out_channels)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        return out


class ConditionalNet(nn.Module):
    def __init__(self, f, rbn):
        super(ConditionalNet, self).__init__()
        self.rbn = rbn
        self.convRec = conv3x3_f(1, f)
        self.convPred = conv3x3_f(1, f)
        self.convTemp = conv3x3_f(2, f)
        self.convQp = conv3x3_f(1, f)
        self.fuse = conv1x1_f(4 * f, f)
        self.transitionH = conv3x3_f(f, f, 2)
        self.backbone = nn.ModuleList([ResidualBlock(f, f)])
        for _ in range(self.rbn - 1):
            self.backbone.append(ResidualBlock(f, f))
        self.last_layer = nn.Sequential(
            nn.Conv2d(
                in_channels=f,
                out_channels=f,
                kernel_size=3,
                stride=1,
                padding=1),
            nn.PReLU(),
            nn.Conv2d(
                in_channels=f,
                out_channels=4,
                kernel_size=3,
                stride=1,
                padding=1),
            # nn.PixelShuffle(2)
        )

    def forward(self, rec, pred, forw, bacw, qp):
        rec_f = self.convRec(rec)
        pred_f = self.convPred(pred)
        temp_f = self.convTemp(torch.cat((forw, bacw), 1))
        qp_f = self.convQp(qp)
        xh = torch.cat((rec_f, pred_f, temp_f, qp_f), 1)
        xh = self.fuse(xh)
        x = self.transitionH(xh)
        for i in range(self.rbn):
            x = self.backbone[i](x) + x
        # output
        x = self.last_layer(x)
        # x = x + rec
        return x
