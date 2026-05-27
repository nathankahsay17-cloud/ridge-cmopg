import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HGTConv, Linear


class CMOPGEncoder(nn.Module):
    """
    Heterogeneous graph encoder.
    This is still the GNN part of C-MOPG.
    It learns node embeddings from:
      cell_line nodes
      gene nodes
      pathway nodes
      STRING edges
      pathway edges
    """

    def __init__(self, metadata, hidden_dim=128, num_layers=2, heads=2):
        super().__init__()
        node_types, edge_types = metadata

        self.lin_dict = nn.ModuleDict()
        for node_type in node_types:
            self.lin_dict[node_type] = Linear(-1, hidden_dim)

        self.convs = nn.ModuleList([
            HGTConv(
                in_channels=hidden_dim,
                out_channels=hidden_dim,
                metadata=metadata,
                heads=heads,
            )
            for _ in range(num_layers)
        ])

    def forward(self, x_dict, edge_index_dict):
        x_dict = {
            node_type: F.relu(self.lin_dict[node_type](x))
            for node_type, x in x_dict.items()
        }

        for conv in self.convs:
            prev_x_dict = x_dict
            out_dict = conv(x_dict, edge_index_dict)

            # HGTConv returns only node types that receive messages.
            # Preserve node types that did not receive incoming messages.
            x_dict = {}
            for node_type, prev_x in prev_x_dict.items():
                if node_type in out_dict and out_dict[node_type] is not None:
                    x_dict[node_type] = F.relu(out_dict[node_type])
                else:
                    x_dict[node_type] = prev_x

        return x_dict


class DependencyPredictor(nn.Module):
    """
    Hybrid graph + tabular C-MOPG dependency predictor.

    Graph branch:
      cell embedding + gene embedding from HGT graph encoder

    Tabular branch:
      rich pair-level molecular features:
        target expression
        target mutation
        target copy number
        cell expression mean
        cell mutation burden
        cell copy-number mean
        gene expression mean
        gene mutation frequency
        gene copy-number mean
        STRING degree
        pathway count
    """

    def __init__(self, metadata, hidden_dim=128, pair_feat_dim=11, tab_hidden=128):
        super().__init__()

        self.encoder = CMOPGEncoder(
            metadata=metadata,
            hidden_dim=hidden_dim,
            num_layers=2,
            heads=2,
        )

        self.graph_branch = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.tabular_branch = nn.Sequential(
            nn.Linear(pair_feat_dim, tab_hidden),
            nn.LayerNorm(tab_hidden),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(tab_hidden, tab_hidden // 2),
            nn.ReLU(),
        )

        self.fusion_head = nn.Sequential(
            nn.Linear(hidden_dim + tab_hidden // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, data, cell_idx, gene_idx, pair_features=None, perturb_flag=None):
        z = self.encoder(data.x_dict, data.edge_index_dict)

        cell_z = z["cell_line"][cell_idx]
        gene_z = z["gene"][gene_idx]

        if perturb_flag is None:
            perturb_flag = torch.ones((cell_z.size(0), 1), device=cell_z.device)

        if pair_features is None:
            pair_features = torch.zeros((cell_z.size(0), 11), device=cell_z.device)
        else:
            pair_features = pair_features.to(cell_z.device).float()
            pair_features = torch.nan_to_num(pair_features, nan=0.0, posinf=0.0, neginf=0.0)

        graph_input = torch.cat([cell_z, gene_z, perturb_flag], dim=-1)
        graph_repr = self.graph_branch(graph_input)

        tab_repr = self.tabular_branch(pair_features)

        fused = torch.cat([graph_repr, tab_repr], dim=-1)
        return self.fusion_head(fused).squeeze(-1)
