"""
Step 4 - Model: Heterogeneous Graph Attention Network (GAT)

Implements the architecture described in Chapter III-E:
  - Per-node-type input projection to a shared hidden size
  - GATConv message passing per relation (implements the paper's
    Fig. 4 raw-attention-score / Fig. 5 softmax-normalization /
    Fig. 6 embedding-aggregation formulas -- GATConv is PyG's
    standard implementation of exactly that mechanism)
  - Aggregated into updated Guardian / Pet embeddings h'_A, h'_P
  - Compatibility score = cosine similarity between h'_A and h'_P
    (Fig. 9 in the paper)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATConv, Linear


class PetGuardianGAT(nn.Module):
    def __init__(self, in_dims, hidden_dim=64, out_dim=32, heads=4, num_layers=2, dropout=0.3):
        """
        in_dims: dict {node_type: input_feature_dim}
        """
        super().__init__()
        self.dropout = dropout

        # Per-node-type input projections -> common hidden_dim
        self.input_proj = nn.ModuleDict({
            ntype: Linear(dim, hidden_dim) for ntype, dim in in_dims.items()
        })

        self.convs = nn.ModuleList()
        dim_in = hidden_dim  # uniform across node types after input_proj
        for layer in range(num_layers):
            last = layer == num_layers - 1
            conv_out = out_dim if last else hidden_dim
            conv_heads = 1 if last else heads
            concat = False if last else True
            conv = HeteroConv({
                ("provider", "owns", "pet"): GATConv(
                    dim_in, conv_out, heads=conv_heads, concat=concat,
                    dropout=dropout, add_self_loops=False),
                ("pet", "owned_by", "provider"): GATConv(
                    dim_in, conv_out, heads=conv_heads, concat=concat,
                    dropout=dropout, add_self_loops=False),
                ("pet", "similar_to", "pet"): GATConv(
                    dim_in, conv_out, heads=conv_heads, concat=concat,
                    dropout=dropout, add_self_loops=True, edge_dim=1),
                ("guardian", "self", "guardian"): GATConv(
                    dim_in, conv_out, heads=conv_heads, concat=concat,
                    dropout=dropout, add_self_loops=False),
            }, aggr="sum")
            self.convs.append(conv)
            dim_in = conv_out * conv_heads if concat else conv_out

    def forward(self, x_dict, edge_index_dict, edge_attr_dict=None):
        h_dict = {ntype: self.input_proj[ntype](x) for ntype, x in x_dict.items()}
        for i, conv in enumerate(self.convs):
            kwargs = {}
            if edge_attr_dict is not None:
                kwargs["edge_attr_dict"] = edge_attr_dict
            h_dict_new = conv(h_dict, edge_index_dict, **kwargs) if edge_attr_dict else conv(h_dict, edge_index_dict)
            h_dict_new = {k: F.elu(v) if i < len(self.convs) - 1 else v for k, v in h_dict_new.items()}
            h_dict_new = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in h_dict_new.items()}
            h_dict = h_dict_new
        return h_dict

    @staticmethod
    def compatibility_scores(h_guardian, h_pet):
        """Cosine similarity matrix, Fig. 9: Q(s_t,a_j) = Sim(h'_A, h_Pj)."""
        g = F.normalize(h_guardian, dim=-1)
        p = F.normalize(h_pet, dim=-1)
        return g @ p.t()
