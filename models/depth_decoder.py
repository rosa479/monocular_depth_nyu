import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.act = nn.ELU(inplace=True)

    def forward(self, x):
        return self.act(self.conv(x))


class DepthDecoder(nn.Module):
    """
    U-Net depth decoder. Outputs a single full-resolution disparity map
    in [0, 1] (sigmoid).
    """
    def __init__(self, num_ch_enc):
        super().__init__()
        num_ch_dec = [16, 32, 64, 128, 256]

        self.upconvs = nn.ModuleDict()
        self.iconvs = nn.ModuleDict()

        for i in range(4, -1, -1):
            in_ch = num_ch_enc[-1] if i == 4 else num_ch_dec[i + 1]
            self.upconvs[str(i)] = ConvBlock(in_ch, num_ch_dec[i])

            skip_ch = num_ch_enc[i - 1] if i > 0 else 0
            self.iconvs[str(i)] = ConvBlock(num_ch_dec[i] + skip_ch, num_ch_dec[i])

        self.disp_conv = nn.Conv2d(num_ch_dec[0], 1, 3, padding=1)

    def forward(self, feats):
        x = feats[-1]
        for i in range(4, -1, -1):
            x = F.interpolate(self.upconvs[str(i)](x), scale_factor=2, mode='nearest')
            if i > 0:
                x = torch.cat([x, feats[i - 1]], dim=1)
            x = self.iconvs[str(i)](x)
        return torch.sigmoid(self.disp_conv(x))
