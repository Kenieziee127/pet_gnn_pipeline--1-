"""
Run from the pet_gnn_pipeline folder:  python collect_results.py
Prints counts for Chapter IV (Table 2.1) and saves them to results_summary.txt.
It only READS your files. Nothing is changed.
"""
import json
import os
import sys

out = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    out.append(s)


# ---------- 1. CSV datasets ----------
try:
    import pandas as pd
except ImportError:
    pd = None
    log("pandas not installed: pip install pandas")

if pd is not None:
    for name in ["data/guardians_clean.csv", "data/providers_pets_clean.csv"]:
        log("=" * 60)
        log(name)
        if not os.path.exists(name):
            log("  NOT FOUND")
            continue
        df = pd.read_csv(name)
        log("  rows:", len(df), " columns:", len(df.columns))
        log("  columns:", list(df.columns))
        log("  duplicate rows:", int(df.duplicated().sum()))
        missing = df.isna().sum()
        missing = missing[missing > 0]
        log("  columns with missing values:", missing.to_dict() if len(missing) else "none")
        for c in df.columns:
            if c.lower() in ("pet_type", "species", "provider_type", "area", "pet_sex"):
                log(f"  {c}:", df[c].value_counts().to_dict())

# ---------- 2. Raw survey files (counts only, no personal data printed) ----------
if pd is not None:
    log("=" * 60)
    log("raw_uploads (row counts only)")
    if os.path.isdir("raw_uploads"):
        for f in os.listdir("raw_uploads"):
            p = os.path.join("raw_uploads", f)
            try:
                d = pd.read_csv(p) if f.lower().endswith(".csv") else pd.read_excel(p)
                log("  ", f, "-> rows:", len(d))
            except Exception as e:
                log("  ", f, "could not read:", e)

# ---------- 3. Graph ----------
log("=" * 60)
log("data/graph.pt")
try:
    import torch

    g = torch.load("data/graph.pt", weights_only=False)
    log("  type:", type(g).__name__)
    if isinstance(g, dict):
        for k, v in g.items():
            shape = getattr(v, "shape", None)
            log("  key:", k, "| type:", type(v).__name__, "| shape:", shape)
    else:
        if hasattr(g, "node_types"):  # HeteroData
            for nt in g.node_types:
                log("  node type:", nt, "count:", g[nt].num_nodes)
            for et in g.edge_types:
                log("  edge type:", et, "count:", g[et].edge_index.shape[1])
            log("  total nodes:", g.num_nodes, " total edges:", g.num_edges)
        else:
            log("  nodes:", getattr(g, "num_nodes", "?"), " edges:", getattr(g, "num_edges", "?"))
            log("  repr:", g)
except Exception as e:
    log("  could not load graph.pt:", e)

# ---------- 4. Features and schema ----------
log("=" * 60)
log("data/features.npz")
try:
    import numpy as np

    z = np.load("data/features.npz", allow_pickle=True)
    for k in z.files:
        log("  ", k, z[k].shape)
except Exception as e:
    log("  could not load features.npz:", e)

log("=" * 60)
log("data/feature_schema.json (top-level keys)")
try:
    with open("data/feature_schema.json", encoding="utf-8") as f:
        sch = json.load(f)
    if isinstance(sch, dict):
        for k, v in sch.items():
            size = len(v) if hasattr(v, "__len__") else v
            log("  ", k, "->", size)
    else:
        log("  list of", len(sch))
except Exception as e:
    log("  could not read schema:", e)

with open("results_summary.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("\nSaved to results_summary.txt")