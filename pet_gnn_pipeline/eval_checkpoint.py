"""
Quick check, no retraining: loads the saved tuned model (data/best_model_<model>_tuned.pt, seed 42)
and prints every test metric, including Hit Rate@K, on the 91 fixed test guardians.

Use it to get a Hit Rate number right away. It is ONE model (seed 42), so there is no across-seed
standard deviation. Instead, each value gets a "+-" that is a BOOTSTRAP standard deviation: the 91 test
guardians are re-drawn with replacement (500 times) and every metric is recomputed, which shows how much
the number would move with a different set of test guardians. It is NOT the same thing as the
+- over 5 seeds in tune_models.py; do not mix the two in one table. For mean +- std over 5 seeds,
re-run tune_models.py (it reports Hit Rate too).
The seed-42 numbers should match the "seed 42" line of the tuned setting in your earlier run
(P@5 strict 0.842, ties-ok 0.952, MAP@5 0.948, NDCG@10 0.881). If they do, this script is reading
the model correctly.

Run from the pipeline folder (next to tune_models.py and data/):
    python eval_checkpoint.py
    python eval_checkpoint.py --model rgcn --tag ""      # --tag matches the --tag used in tune_models.py
"""
import argparse

import numpy as np
import torch

import tune_models as tm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="rgcn")
    parser.add_argument("--tag", default="", help="same --tag you used when training (empty if none)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--tol", type=float, default=0.03)
    parser.add_argument("--boot", type=int, default=500, help="bootstrap resamples of the test guardians (0 = no +-)")
    args = parser.parse_args()
    tag = f"_{args.tag}" if args.tag else ""

    ckpt = torch.load(tm.DATA_DIR / f"best_model_{args.model}_tuned{tag}.pt", weights_only=False)
    obj = torch.load(tm.DATA_DIR / "graph.pt", weights_only=False)
    data, compat = obj["data"], obj["compat"]
    n_g = compat.shape[0]
    compat_t = torch.as_tensor(compat, dtype=torch.float32)
    test_g = tm.split_guardians(n_g, 42)[2]

    cfg = ckpt["config"]
    model = tm.build_model(ckpt["kind"], ckpt["in_dims"], cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    x_dict = dict(data.x_dict)
    edge_index_dict = dict(data.edge_index_dict)
    edge_attr_dict = {("pet", "similar_to", "pet"): data["pet", "similar_to", "pet"].edge_attr}
    with torch.no_grad():
        h = model(x_dict, edge_index_dict, edge_attr_dict)
        scores = model.compatibility_scores(h["guardian"], h["pet"])[:n_g]

    m = tm.test_metrics(scores, compat, compat_t, test_g, args.k, args.tol, cfg["t_pred"])
    print(f"Saved {ckpt['kind'].upper()} model (best epoch {ckpt['epoch']}), config: {cfg}")
    print(f"Test guardians: {len(test_g)}, K = {args.k}\n")
    rows = [
        (f"P@{args.k} strict", "p_strict"), (f"P@{args.k} ties-ok", "p_ties"), (f"P@{args.k} tol {args.tol}", "p_tol"),
        ("Top-1 strict", "top1_strict"), ("Top-1 ties-ok", "top1_ties"), (f"Hit Rate@{args.k}", "hit_ties"),
        (f"Recall@{args.k}", "recall_ties"), (f"F1@{args.k}", "f1_ties"), (f"MAP@{args.k}", "map_ties"),
        ("NDCG@10", "ndcg10"), ("Precision error strict", "perr_strict"), ("Precision error ties-ok", "perr_ties"),
        ("K-likelihood (t_pred)", "klik_prob"), ("K-likelihood (t=0.05)", "klik05_prob"),
    ]
    spread = {}
    if args.boot > 0:
        rng = np.random.RandomState(0)
        draws = []
        for _ in range(args.boot):
            sample = rng.choice(test_g, size=len(test_g), replace=True)
            draws.append(tm.test_metrics(scores, compat, compat_t, sample, args.k, args.tol, cfg["t_pred"]))
        spread = {key: float(np.std([d[key] for d in draws], ddof=1)) for key, _ in [(k2, 0) for k2 in m]}
        print(f"(+- = bootstrap standard deviation over {args.boot} re-draws of the test guardians)\n")
    for label, key in rows:
        extra = f" +- {spread[key]:.3f}" if spread else ""
        print(f"  {label:<26}{m[key]:.3f}{extra}")


if __name__ == "__main__":
    main()