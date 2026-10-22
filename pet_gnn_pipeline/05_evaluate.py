"""
Step 6 - Evaluation & Sample Recommendations
Computes Precision@K, Recall@K, F1@K, and overall ranking accuracy exactly as
named in Chapter III-E's Evaluation Metrics -- benchmarked against the
rule-based compatibility ranking (weak-supervision ground truth) described
in 03_build_graph.py, since no real adoption outcomes exist yet.
"""
import numpy as np
import pandas as pd
import torch
from model import PetGuardianGAT

import pathlib
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = str(SCRIPT_DIR / "data")
K = 5


def precision_recall_f1_at_k(pred_rank, true_top_k_set, k):
    pred_top_k = set(pred_rank[:k])
    hits = len(pred_top_k & true_top_k_set)
    precision = hits / k
    recall = hits / len(true_top_k_set) if true_top_k_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def main():
    obj = torch.load(f"{DATA_DIR}/graph.pt", weights_only=False)
    data, compat = obj["data"], obj["compat"]
    guardian_ids, pet_ids = obj["guardian_ids"], obj["pet_ids"]

    ckpt = torch.load(f"{DATA_DIR}/best_model.pt", weights_only=False)
    model = PetGuardianGAT(ckpt["in_dims"], hidden_dim=64, out_dim=32, heads=4, num_layers=2, dropout=0.1)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    x_dict = data.x_dict
    edge_index_dict = data.edge_index_dict
    edge_attr_dict = {("pet", "similar_to", "pet"): data["pet", "similar_to", "pet"].edge_attr}

    with torch.no_grad():
        h_dict = model(x_dict, edge_index_dict, edge_attr_dict)
        scores = model.compatibility_scores(h_dict["guardian"], h_dict["pet"]).numpy()

    n_g, n_p = scores.shape
    precisions, recalls, f1s, top1_hits = [], [], [], []
    for g in range(n_g):
        pred_rank = np.argsort(-scores[g])
        true_rank = np.argsort(-compat[g])
        true_top_k = set(true_rank[:K].tolist())
        p, r, f = precision_recall_f1_at_k(pred_rank.tolist(), true_top_k, K)
        precisions.append(p); recalls.append(r); f1s.append(f)
        top1_hits.append(1 if pred_rank[0] == true_rank[0] else 0)

    print("=" * 60)
    print(f"Evaluation over {n_g} guardians x {n_p} pets (K={K})")
    print("(benchmarked against rule-based compatibility ranking --")
    print(" a stand-in ground truth until real adoption logs exist)")
    print("=" * 60)
    print(f"Precision@{K}: {np.mean(precisions):.3f}")
    print(f"Recall@{K}:    {np.mean(recalls):.3f}")
    print(f"F1@{K}:        {np.mean(f1s):.3f}")
    print(f"Top-1 match rate: {np.mean(top1_hits):.3f}")

    # Sample recommendations for the first 3 guardians
    guardians_df = pd.read_csv(f"{DATA_DIR}/guardians_clean.csv")
    pets_df = pd.read_csv(f"{DATA_DIR}/providers_pets_clean.csv")
    print("\n" + "=" * 60)
    print("SAMPLE RECOMMENDATIONS (top-3 pets per guardian)")
    print("=" * 60)
    for g in range(3):
        row = guardians_df.iloc[g]
        print(f"\nGuardian {guardian_ids[g]}  (wants: {row['pref_pet_type']}, "
              f"{row['pref_breed']}, {row['pref_age']}, temperament pref: '{row['pref_temperament'][:40]}...')")
        top3 = np.argsort(-scores[g])[:3]
        for rank, p in enumerate(top3, 1):
            prow = pets_df.iloc[p]
            print(f"  #{rank} {pet_ids[p]} - {prow['pet_name']} ({prow['pet_type']}, {prow['pet_breed']}, "
                  f"{prow['pet_age']})  score={scores[g,p]:.3f}")

    return {"precision@k": float(np.mean(precisions)), "recall@k": float(np.mean(recalls)),
            "f1@k": float(np.mean(f1s)), "top1_match_rate": float(np.mean(top1_hits))}


if __name__ == "__main__":
    main()
