"""
Step 4b - Model: Relational Graph Convolutional Network (RGCN)

A drop-in replacement for PetGuardianGAT (model.py) so the two architectures can
be trained and compared on exactly the same graph, labels and split.

What is the same as the GAT model:
  - per-node-type input projection to a shared hidden size
  - the same relations (provider-owns->pet, pet-owned_by->provider,
    pet-similar_to->pet, guardian-self->guardian)
  - the same forward() signature and the same cosine-similarity scorer, so
    train / evaluate / app.py code only has to swap the class

What is different (this is the point of the comparison):
  - RGCN (Schlichtkrull et al., 2018) has NO attention. Every relation has its own
    weight matrix, and a node averages its neighbours per relation:
        h_i' = act( W_0 h_i  +  sum_r  1/|N_i^r| * sum_{j in N_i^r} W_r h_j )
    GAT instead learns how much to listen to each neighbour.
  - RGCNConv ignores edge features, so the pet-pet similarity weights
    (edge_attr) that the GAT uses are NOT used here.

Usage (same arguments as the GAT, extra ones are ignored):
    model = PetGuardianRGCN(in_dims, hidden_dim=64, out_dim=32, num_layers=2, dropout=0.3)
    h_dict = model(x_dict, edge_index_dict, edge_attr_dict)   # edge_attr_dict is ignored
    scores = PetGuardianRGCN.compatibility_scores(h_dict["guardian"], h_dict["pet"])
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, Linear

# The relation ids are fixed so a checkpoint always means the same thing
RELATIONS = [
    ("provider", "owns", "pet"),
    ("pet", "owned_by", "provider"),
    ("pet", "similar_to", "pet"),
    ("guardian", "self", "guardian"),
]
NODE_ORDER = ["guardian", "pet", "provider"]


class PetGuardianRGCN(nn.Module):
    def __init__(self, in_dims, hidden_dim=64, out_dim=32, num_layers=2, dropout=0.3,
                 num_bases=None, **_ignored):
        """
        in_dims:    dict {node_type: input_feature_dim}  (same as the GAT)
        num_bases:  optional basis decomposition for the per-relation weights
                    (fewer parameters; None = one full weight matrix per relation)
        **_ignored: lets you pass the GAT's `heads=...` without changing the caller
        """
        super().__init__()
        self.dropout = dropout

        self.input_proj = nn.ModuleDict({
            ntype: Linear(dim, hidden_dim) for ntype, dim in in_dims.items()
        })

        self.convs = nn.ModuleList()
        dim_in = hidden_dim
        for layer in range(num_layers):
            dim_out = out_dim if layer == num_layers - 1 else hidden_dim
            self.convs.append(
                RGCNConv(dim_in, dim_out, num_relations=len(RELATIONS),
                         num_bases=num_bases, aggr="mean")
            )
            dim_in = dim_out

    def forward(self, x_dict, edge_index_dict, edge_attr_dict=None):
        # 1) project every node type to the shared hidden size
        h = {nt: self.input_proj[nt](x) for nt, x in x_dict.items()}

        # 2) put all nodes in one tensor; offsets are computed on every call, so a
        #    guardian node appended at request time (see app.py) just works
        types = [nt for nt in NODE_ORDER if nt in h]
        offsets, start = {}, 0
        for nt in types:
            offsets[nt] = start
            start += h[nt].shape[0]
        x = torch.cat([h[nt] for nt in types], dim=0)

        # 3) one edge list, each edge tagged with its relation id
        sources, targets, kinds = [], [], []
        for rel_id, rel in enumerate(RELATIONS):
            if rel not in edge_index_dict:
                continue
            src_type, _, dst_type = rel
            edge_index = edge_index_dict[rel]
            sources.append(edge_index[0] + offsets[src_type])
            targets.append(edge_index[1] + offsets[dst_type])
            kinds.append(torch.full((edge_index.shape[1],), rel_id,
                                    dtype=torch.long, device=edge_index.device))
        edge_index = torch.stack([torch.cat(sources), torch.cat(targets)])
        edge_type = torch.cat(kinds)

        # 4) relational message passing
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index, edge_type)
            if i < len(self.convs) - 1:
                x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # 5) back to one tensor per node type
        return {nt: x[offsets[nt]: offsets[nt] + h[nt].shape[0]] for nt in types}

    @staticmethod
    def compatibility_scores(h_guardian, h_pet):
        """Cosine similarity matrix, identical to the GAT's scorer."""
        g = F.normalize(h_guardian, dim=-1)
        p = F.normalize(h_pet, dim=-1)
        return g @ p.t()


if __name__ == "__main__":
    # Smoke test: run from the pipeline folder (needs data/graph.pt).
    # Confirms the RGCN accepts the real graph and prints parameter counts so the
    # two models can be compared at a similar size.
    import pathlib
    from model import PetGuardianGAT

    graph = torch.load(pathlib.Path(__file__).resolve().parent / "data" / "graph.pt", weights_only=False)
    data = graph["data"]
    in_dims = {nt: int(data[nt].x.shape[1]) for nt in data.node_types}
    edge_attr_dict = {("pet", "similar_to", "pet"): data["pet", "similar_to", "pet"].edge_attr}

    def n_params(m):
        return sum(p.numel() for p in m.parameters())

    gat = PetGuardianGAT(in_dims, hidden_dim=64, out_dim=32, heads=4, num_layers=2, dropout=0.1)
    rgcn = PetGuardianRGCN(in_dims, hidden_dim=64, out_dim=32, num_layers=2, dropout=0.1)
    gat.eval()
    rgcn.eval()

    with torch.no_grad():
        out = rgcn(data.x_dict, data.edge_index_dict, edge_attr_dict)
        scores = rgcn.compatibility_scores(out["guardian"], out["pet"])

    print("RGCN embeddings:", {k: tuple(v.shape) for k, v in out.items()})
    print("RGCN score matrix:", tuple(scores.shape),
          "(expected", (data["guardian"].num_nodes, data["pet"].num_nodes), ")")
    print(f"Parameters  GAT: {n_params(gat):,}   RGCN: {n_params(rgcn):,}")