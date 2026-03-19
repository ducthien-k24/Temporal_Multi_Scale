import torch
import torch.nn as nn


# ===================== SE BLOCK =====================
class SEBlock(nn.Module):

    def __init__(self, channels, reduction=8):
        super().__init__()

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.GELU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):

        b, c, _, _ = x.shape

        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)

        return x * w


# ===================== CONV BLOCK =====================
class ConvBlock(nn.Module):

    def __init__(self, in_ch, out_ch, pool=True):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(in_ch, out_ch, kernel_size=(3,5), padding=(1,2)),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),

            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),

            SEBlock(out_ch)   # 🔥 added
        )

        if pool:
            self.pool = nn.MaxPool2d((1,2))
        else:
            self.pool = nn.Identity()

    def forward(self, x):

        x = self.block(x)
        x = self.pool(x)

        return x


# ===================== RANGE ATTENTION =====================
class RangeAttentionPool(nn.Module):

    def __init__(self, channels):

        super().__init__()

        self.attn = nn.Sequential(

            nn.Conv1d(channels, channels//4, 1),
            nn.GELU(),
            nn.Conv1d(channels//4, channels, 1)

        )

    def forward(self, x):

        B, C, T, R = x.shape

        x = x.permute(0,2,1,3)
        x = x.reshape(B*T, C, R)

        w = self.attn(x)
        w = torch.softmax(w, dim=-1)

        pooled = (x * w).sum(-1)

        pooled = pooled.reshape(B, T, C)
        pooled = pooled.permute(0,2,1)

        return pooled


# ===================== TEMPORAL POOL =====================
class TemporalAttentionPool(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.attn = nn.Linear(dim, 1)

    def forward(self, x):

        w = self.attn(x)
        w = torch.softmax(w, dim=1)

        x = (x * w).sum(1)

        return x


# ===================== MODEL =====================
class RadarModel(nn.Module):

    def __init__(self, num_classes=126, in_channels=15, T=64):

        super().__init__()

        # Wider + deeper CNN + SE
        self.backbone = nn.Sequential(

            ConvBlock(in_channels,64,pool=False),
            ConvBlock(64,128),
            ConvBlock(128,256),
            ConvBlock(256,512),
            ConvBlock(512,512)

        )

        self.range_pool = RangeAttentionPool(512)

        self.pos = nn.Parameter(torch.randn(1,T,512) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(

            d_model=512,
            nhead=8,
            dim_feedforward=1024,
            dropout=0.2,
            batch_first=True

        )

        self.temporal = nn.TransformerEncoder(

            encoder_layer,
            num_layers=6

        )

        self.temporal_pool = TemporalAttentionPool(512)

        self.cls = nn.Linear(512, num_classes)


    def forward(self, x):

        feat = self.backbone(x)

        feat = self.range_pool(feat)

        feat = feat.transpose(1,2)

        feat = feat + self.pos[:, :feat.size(1)]

        feat = self.temporal(feat)

        feat = self.temporal_pool(feat)

        out = self.cls(feat)

        return out