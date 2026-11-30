"""
Hit Rate@K and MAP@K for the tuned model -- a separate script you can run on its own.

It reads data/graph.pt and the saved tuned model (data/best_model_<model>_tuned.pt), scores the 91 fixed test
guardians and prints Hit Rate and MAP for K = 1, 3, 5, 10 (change with --ks). Results go to the screen and to
results/hitrate_map.csv, results/hitrate_map.txt and (if matplotlib is installed) results/hitrate_map.png.

Definitions (same as in tune_models.py)
  relevant pet   a pet whose rule-based score is at least the rule's K-th best score for that guardian
                 (ties count as relevant, so there can be more than K relevant pets). The relevant set is
                 recomputed for every K.
  Hit Rate@K     share of guardians with at least one relevant pet among the K recommended. Ceiling 1.0.
  MAP@K          mean over guardians of average precision at K:
                 AP@K = (1/K) * sum over ranks i <= K of Precision@i * [pet at rank i is relevant]. Ceiling 1.0.
  "tol" columns  the same, but a pet within --tol (default 0.03) of the K-th best rule score also counts.

The "+-" next to each value
  Default (fast, seconds): the saved model is ONE training run (seed 42), so there is no across-seed standard
  deviation. Each "+-" is a BOOTSTRAP standard deviation: the test guardians are re-drawn with replacement
  (--boot, default 500) and the metric recomputed. It shows how much the number depends on which test guardians
  were used. Do not mix it with the across-seed +- of tune_models.py in one table.

  --retrain-seeds N (slow, about 5 min per seed): trains the tuned configuration again for N seeds
  (42, 43, ...) exactly as tune_models.py does and reports mean +- std ACROSS SEEDS for Hit Rate@K and MAP@K at
  the single K given by --k. This is the same kind of +- as the other tables in the paper.

Run from the pipeline folder (next to tune_models.py and data/):
    python hitrate_map.py
    python hitrate_map.py --ks 1 3 5 10 --boot 1000
    python hitrate_map.py --retrain-seeds 5 --k 5
    python hitrate_map.py --model rgcn --tag ""      # --tag = the --tag you used in tune_models.py
"""
import argparse
import csv

import numpy as np
import pandas as pd
import torch

import tune_models as tm

K_DEFAULT = (1, 3, 5, 10)


# ---------------------------------------------------------------------------
# Metrics for several K, with a bootstrap standard deviation
# ---------------------------------------------------------------------------
def metrics_at_k(scores, compat, guardians, k, tol):
    return {
        "hit": tm.hit_rate_ties(scores, compat, guardians, k, 1e-6),
        "map": tm.map_at_k_ties(scores, compat, guardians, k, 1e-6),
        "hit_tol": tm.hit_rate_ties(scores, compat, guardians, k, tol),
        "map_tol": tm.map_at_k_ties(scores, compat, guardians, k, tol),
    }


def compute_table(scores, compat, test_g, ks, tol, boot, seed=0):
    """One row per K: value and bootstrap standard deviation of each metric."""
    rng = np.random.RandomState(seed)
    rows = []
    for k in ks:
        point = metrics_at_k(scores, compat, test_g, k, tol)
        draws = {name: [] for name in point}
        for _ in range(boot):
            sample = rng.choice(test_g, size=len(test_g), replace=True)
            m = metrics_at_k(scores, compat, sample, k, tol)
            for name in point:
                draws[name].append(m[name])
        row = {"k": k}
        for name, value in point.items():
            row[name] = value
            row[name + "_sd"] = float(np.std(draws[name], ddof=1)) if boot > 1 else 0.0
        rows.append(row)
    return rows


def format_table(rows, n_test, boot, tol):
    lines = [
        f"Hit Rate@K and MAP@K on the {n_test} test guardians "
        f"(+- = bootstrap standard deviation, {boot} re-draws of the test guardians)",
        "=" * 98,
        f"{'K':>3}  {'Hit Rate (ties-ok)':>20}  {'MAP (ties-ok)':>18}  {f'Hit Rate (tol {tol})':>20}  {f'MAP (tol {tol})':>18}",
    ]
    for r in rows:
        lines.append(
            f"{r['k']:>3}  {r['hit']:>12.3f} +- {r['hit_sd']:.3f}  {r['map']:>9.3f} +- {r['map_sd']:.3f}  "
            f"{r['hit_tol']:>12.3f} +- {r['hit_tol_sd']:.3f}  {r['map_tol']:>9.3f} +- {r['map_tol_sd']:.3f}"
        )
    lines += [
        "",
        "Hit Rate@K = share of guardians with at least one relevant pet among the K recommended.",
        "MAP@K = mean average precision at K. Both have a ceiling of 1.0.",
        "Relevant = rule-based score at least as high as the rule's K-th best score (ties count).",
        "Single saved model (seed 42). For an across-seed +- use --retrain-seeds.",
    ]
    return "\n".join(lines)


def save_outputs(rows, text, tag):
    tm.RESULTS_DIR.mkdir(exist_ok=True)
    stem = tm.RESULTS_DIR / f"hitrate_map{tag}"
    with open(f"{stem}.csv", "w", newline="") as f:
        cols = ["k"] + [c for r in rows[:1] for c in r if c != "k"]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            writer.writerow({key: (round(v, 4) if isinstance(v, float) else v) for key, v in r.items()})
    with open(f"{stem}.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed, so no chart; run: pip install matplotlib)")
        return stem
    ks = [r["k"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    ax.errorbar(ks, [r["hit"] for r in rows], yerr=[r["hit_sd"] for r in rows], marker="o", capsize=3, label="Hit Rate@K")
    ax.errorbar(ks, [r["map"] for r in rows], yerr=[r["map_sd"] for r in rows], marker="s", capsize=3, label="MAP@K")
    ax.set_xticks(ks)
    ax.set_xlabel("K (number of recommended pets)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.set_title("Hit Rate and MAP at different K (test guardians)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)
    return stem


# ---------------------------------------------------------------------------
# Mode 1: saved model (fast)
# ---------------------------------------------------------------------------
def run_checkpoint(args, tag):
    ckpt = torch.load(tm.DATA_DIR / f"best_model_{args.model}_tuned{tag}.pt", weights_only=False)
    obj = torch.load(tm.DATA_DIR / "graph.pt", weights_only=False)
    data, compat = obj["data"], obj["compat"]
    n_g = compat.shape[0]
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
        scores = model.compatibility_scores(h["guardian"], h["pet"])[:n_g].numpy()

    print(f"Saved {ckpt['kind'].upper()} model (best epoch {ckpt['epoch']}), config: {cfg}\n")
    rows = compute_table(scores, compat, test_g, args.ks, args.tol, args.boot)
    text = format_table(rows, len(test_g), args.boot, args.tol)
    print(text)
    stem = save_outputs(rows, text, tag)
    print(f"\nSaved {stem}.csv / .txt (and .png if matplotlib is installed)")


# ---------------------------------------------------------------------------
# Mode 2: retrain the tuned configuration for several seeds (slow) -> across-seed std
# ---------------------------------------------------------------------------
def build_ctx(synthetic, sex_no_pref=0.2):
    obj = torch.load(tm.DATA_DIR / "graph.pt", weights_only=False)
    data, compat = obj["data"], obj["compat"]
    n_g, n_p = compat.shape
    compat_t = torch.as_tensor(compat, dtype=torch.float32)
    guardians_df = pd.read_csv(tm.DATA_DIR / "guardians_clean.csv")
    in_dims = {nt: int(data[nt].x.shape[1]) for nt in data.node_types}
    fe = tm.load_module("feature_engineering", "02_feature_engineering.py")
    bg = tm.load_module("build_graph", "03_build_graph.py")
    pet_shared = data["pet"].x.numpy()[:, :-tm.AUX_DIM]
    cache = {}

    def get_syn(seed):
        if seed not in cache:
            train_g = tm.split_guardians(n_g, seed)[0]
            df = tm.make_synthetic_guardians(guardians_df.iloc[train_g], synthetic, seed * 7 + 1, sex_no_pref)
            shared, aux = tm.encode_guardians(df, fe)
            cache[seed] = (np.concatenate([shared, aux], axis=1),
                           bg.rule_based_compatibility(shared, pet_shared, None, None))
        return cache[seed]

    return {"data": data, "compat": compat, "compat_t": compat_t, "n_g": n_g, "in_dims": in_dims, "get_syn": get_syn}


def run_retrain(args, tag):
    ckpt = torch.load(tm.DATA_DIR / f"best_model_{args.model}_tuned{tag}.pt", weights_only=False)
    cfg, kind = ckpt["config"], ckpt["kind"]
    ctx = build_ctx(args.synthetic)
    seeds = [42 + i for i in range(args.retrain_seeds)]
    print(f"Retraining the tuned {kind.upper()} configuration for seeds {seeds} "
          f"({args.epochs} epochs, {args.synthetic} synthetic guardians). Config: {cfg}\n")
    hits, maps, hits_tol, maps_tol = [], [], [], []
    for seed in seeds:
        res = tm.run_one(kind, cfg, args.epochs, seed, ctx, use_syn=args.synthetic > 0, with_test=True,
                         eval_every=10, k=args.k, tol=args.tol)
        hits.append(res["hit_ties"])
        maps.append(res["map_ties"])
        print(f"  seed {seed}: Hit Rate@{args.k} {res['hit_ties']:.3f} | MAP@{args.k} {res['map_ties']:.3f} | "
              f"P@{args.k} ties-ok {res['p_ties']:.3f} | best epoch {res['best_epoch']} | {res['seconds']:.0f}s")
    hm, hs = tm.mean_std(hits)
    mm, ms = tm.mean_std(maps)
    text = "\n".join([
        f"Tuned {kind.upper()}, test guardians, K={args.k}, mean +- std over {len(seeds)} seeds",
        "=" * 70,
        f"Hit Rate@{args.k}   {hm:.3f} +- {hs:.3f}",
        f"MAP@{args.k}        {mm:.3f} +- {ms:.3f}",
        "",
        "+- is the sample standard deviation across seeds (same as the tables from tune_models.py).",
    ])
    print("\n" + text)
    tm.RESULTS_DIR.mkdir(exist_ok=True)
    with open(tm.RESULTS_DIR / f"hitrate_map_seeds{tag}.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(tm.RESULTS_DIR / f"hitrate_map_seeds{tag}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", f"hit_rate_at_{args.k}", f"map_at_{args.k}"])
        for s, h, m in zip(seeds, hits, maps):
            writer.writerow([s, round(h, 4), round(m, 4)])
        writer.writerow(["mean", round(hm, 4), round(mm, 4)])
        writer.writerow(["std", round(hs, 4), round(ms, 4)])
    print(f"\nSaved results/hitrate_map_seeds{tag}.txt and .csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="rgcn")
    parser.add_argument("--tag", default="", help="the --tag used in tune_models.py (empty if none)")
    parser.add_argument("--ks", type=int, nargs="+", default=list(K_DEFAULT), help="values of K to report")
    parser.add_argument("--tol", type=float, default=0.03)
    parser.add_argument("--boot", type=int, default=500, help="bootstrap re-draws for the +- (fast mode)")
    parser.add_argument("--retrain-seeds", type=int, default=0, help="0 = use the saved model; N = retrain N seeds")
    parser.add_argument("--k", type=int, default=5, help="K for the retrain mode")
    parser.add_argument("--epochs", type=int, default=5000, help="epochs for the retrain mode")
    parser.add_argument("--synthetic", type=int, default=8000, help="synthetic guardians for the retrain mode")
    args = parser.parse_args()
    tag = f"_{args.tag}" if args.tag else ""
    if args.retrain_seeds > 0:
        run_retrain(args, tag)
    else:
        run_checkpoint(args, tag)


if __name__ == "__main__":
    main()