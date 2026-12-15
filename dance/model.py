"""A small spatio-temporal graph convolutional network (ST-GCN) for dance clips.

Input:  (batch, channels, frames, joints), e.g. positions + velocities = 6 channels.
Output: one embedding vector per clip.

Each block mixes information between connected joints (graph convolution over
the skeleton), then along time (a 1D convolution over frames for every joint).

Based on: Yan, Xiong and Lin, "Spatial Temporal Graph Convolutional Networks
for Skeleton-Based Action Recognition", AAAI 2018.
"""
import torch
import torch.nn as nn

from dance.graph import N_JOINTS, normalized_adjacency


class GraphConv(nn.Module):
    """Graph convolution over joints with a learnable weight per edge."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.register_buffer("A", torch.from_numpy(normalized_adjacency()))
        # Learnable edge importance: lets the model strengthen or weaken bones.
        self.edge_importance = nn.Parameter(torch.ones(N_JOINTS, N_JOINTS))
        self.linear = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):  # x: (batch, channels, frames, joints)
        x = self.linear(x)
        return torch.einsum("bctv,vw->bctw", x, self.A * self.edge_importance)


class STGCNBlock(nn.Module):
    """Graph conv over joints, then temporal conv over frames, with a residual."""

    def __init__(self, in_channels, out_channels, stride=1, kernel_t=9, dropout=0.1):
        super().__init__()
        self.gcn = GraphConv(in_channels, out_channels)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=(kernel_t, 1),
                      stride=(stride, 1), padding=((kernel_t - 1) // 2, 0)),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout),
        )
        if in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.tcn(self.gcn(x)) + self.residual(x))


class MotionEncoder(nn.Module):
    """Turns a clip (batch, channels, frames, joints) into a (batch, embed_dim) vector."""

    def __init__(self, in_channels=6, embed_dim=128, widths=(32, 64, 128)):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(in_channels * N_JOINTS)
        layers, c = [], in_channels
        for i, w in enumerate(widths):
            layers.append(STGCNBlock(c, w, stride=1))
            layers.append(STGCNBlock(w, w, stride=2 if i > 0 else 1))
            c = w
        self.blocks = nn.Sequential(*layers)
        self.proj = nn.Linear(c, embed_dim)

    def forward(self, x):
        b, c, t, v = x.shape
        # Normalise each (channel, joint) input over the batch and frames.
        x = x.permute(0, 1, 3, 2).reshape(b, c * v, t)
        x = self.input_norm(x).reshape(b, c, v, t).permute(0, 1, 3, 2)
        x = self.blocks(x)
        x = x.mean(dim=(2, 3))  # average over frames and joints
        return self.proj(x)


class GenreClassifier(nn.Module):
    """Motion encoder + a linear layer over the genres."""

    def __init__(self, n_classes=10, **encoder_kwargs):
        super().__init__()
        self.encoder = MotionEncoder(**encoder_kwargs)
        self.head = nn.Linear(self.encoder.proj.out_features, n_classes)

    def forward(self, x):
        return self.head(torch.relu(self.encoder(x)))
