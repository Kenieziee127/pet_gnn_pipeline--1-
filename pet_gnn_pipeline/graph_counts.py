import torch
import pandas as pd

obj = torch.load("data/graph.pt", weights_only=False)
d = obj["data"]

total_nodes = 0
print("NODES")
for nt in d.node_types:
    n = d[nt].num_nodes
    total_nodes += n
    print(f"  {nt}: {n}")
print("  total:", total_nodes)

total_edges = 0
print("EDGES")
for et in d.edge_types:
    e = d[et].edge_index.shape[1]
    total_edges += e
    print(f"  {et}: {e}")
print("  total:", total_edges)

pets = pd.read_csv("data/providers_pets_clean.csv")
print("UNIQUE PROVIDERS:", pets["provider_id"].nunique())