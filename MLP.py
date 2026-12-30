import torch.nn as nn
import torch
class Sim(nn.Module):
    def __init__(self, dim):
        super(Sim, self).__init__()
        self.dim = dim
        if dim > 128:
            self.node_encoder = nn.Linear(dim, 128)
            h_dim = 128
        else:
            h_dim = dim
        self.MLP = nn.Sequential(
            nn.Linear(h_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, node_features, edge_indices):
        if self.dim > 128:
            node_feat_low = self.node_encoder(node_features)
        else:
            node_feat_low = node_features
        edge_feat = torch.cat([
            node_feat_low[edge_indices[:, 0]],
            node_feat_low[edge_indices[:, 1]]
        ], dim=1)
        edge_weight = torch.tanh(self.MLP(edge_feat))
        return edge_weight