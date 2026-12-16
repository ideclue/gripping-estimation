"""Graph neural network that maps a pin graph to a contact force (Fx, Fy, Fz).

Pipeline for one frame:
    pin features --linear--> hidden vectors
    --(message passing x L)--> each pin's vector now mixes in information from
                               its neighbours (and their neighbours, ...)
    --mean+max pool over pins--> one vector for the whole sensor
    --MLP--> (Fx, Fy, Fz), standardised; train.py converts back to newtons.

conv selects the message-passing layer, so architectures can be compared:
    gcn       Graph Convolutional Network (Kipf & Welling, 2017): neighbour average.
    gat       GATv2 attention (Brody et al., 2022): learns how much each neighbour
              matters; sees relative position + relative displacement on each edge.
    edgeconv  EdgeConv (Wang et al., 2019): an MLP on (own features, neighbour - own).
    mlp       no message passing at all: an ablation that tests whether the
              graph structure helps, or whether independent pins are enough.
"""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import EdgeConv, GATv2Conv, GCNConv, global_max_pool, global_mean_pool

from .pin_graph import DISP, NUM_FEATURES, POS

CONV_TYPES = ("gcn", "gat", "edgeconv", "mlp")
EDGE_DIM = 4   # relative rest position (2) + relative displacement (2)


class PinGNN(nn.Module):
    def __init__(self, conv: str = "gat", hidden: int = 64, layers: int = 3,
                 heads: int = 4, dropout: float = 0.1, in_dim: int = NUM_FEATURES):
        super().__init__()
        if conv not in CONV_TYPES:
            raise ValueError(f"conv must be one of {CONV_TYPES}")
        self.conv_type = conv
        self.encoder = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        self.convs = nn.ModuleList(self._make_conv(conv, hidden, heads) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))

    @staticmethod
    def _make_conv(conv, hidden, heads):
        if conv == "gcn":
            return GCNConv(hidden, hidden)
        if conv == "gat":
            return GATv2Conv(hidden, hidden // heads, heads=heads, edge_dim=EDGE_DIM)
        if conv == "edgeconv":
            return EdgeConv(nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                          nn.Linear(hidden, hidden)), aggr="max")
        return nn.Linear(hidden, hidden)

    def forward(self, x, edge_index, batch):
        src, dst = edge_index
        # Edge features are computed from node features (not stored), so the
        # explainability gradients also flow through the edges back to the pins.
        edge_attr = torch.cat([x[src, POS] - x[dst, POS], x[src, DISP] - x[dst, DISP]], dim=-1)
        h = self.encoder(x)
        for conv, norm in zip(self.convs, self.norms):
            if self.conv_type == "gat":
                m = conv(h, edge_index, edge_attr)
            elif self.conv_type == "mlp":
                m = conv(h)
            else:
                m = conv(h, edge_index)
            h = h + self.dropout(torch.relu(norm(m)))    # residual connection
        pooled = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)
        return self.head(pooled)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
