"""
Quick evaluation: pairwise accuracy, Top-1 match, Precision / Recall / F1 @K
for the BASELINE (default config, no augmentation, 800 epochs) and the saved TUNED model.

Does NOT redo the random search or the long final training. It
  * loads data/best_model_<model>_tuned<tag>.pt  (written by tune_models.py), and
  * trains only the small baseline (a few minutes per seed),
  * adds a random-ranking sanity baseline.
All numbers are measured on the fixed test guardians (seed-42 test group).

Run next to tune_models.py:
    python eval_baseline_vs_tuned.py                       # rgcn, 5 baseline seeds
    python eval_baseline_vs_tuned.py --models rgcn,gat,mlp
    python eval_baseline_vs_tuned.py --seeds 3 --baseline-epochs 800
    python eval_baseline_vs_tuned.py --skip-tuned          # baseline only
    python eval_baseline_vs_tuned.py --tag noaug           # match the tag used in tune_models.py
Output: results/eval_baseline_vs_tuned<tag>.csv
"""
import argparse
import csv
import sys

import numpy as np
import torch

import tune_models as tm


class Tee:
    """Print to the console and also write everything to a text file (opens in Notepad)."""
    def __init__(self, path):
        self.console, self.file = sys.stdout, open(path, "w", encoding="utf-8")

    def write(self, text):
        self.console.write(text)
        self.file.write(text)

    def flush(self):
        self.console.flush()
        self.file.flush()


def pairwise_accuracy(scores, compat, guardians, tol=1e-6):
    """For every test guardian, over all pet pairs (i, j) where the rule says i is strictly better
    than j (difference > tol), the share of pairs the model orders the same way. Averaged over
    guardians. Random ranking gives about 0.5, a perfect model 1.0."""
    s = np.asarray(scores)[guardians]
    c = np.asarray(compat)[guardians]
    accs = []
    for sg, cg in zip(s, c):
        better = (cg[:, None] - cg[None, :]) > tol
        n_pairs = better.sum()
        if n_pairs == 0:
            continue
        correct = (sg[:, None] > sg[None, :]) & better
        accs.append(correct.sum() / n_pairs)
    return float(np.mean(accs))


def scores_from_state(kind, cfg, state, ctx):
    """Rebuild the model, load the weights, score every guardian x pet on the real graph."""
    data, n_g = ctx["data"], ctx["n_g"]
    model = tm.build_model(kind, ctx["in_dims"], cfg)
    model.load_state_dict(state)
    model.eval()
    edge_attr_dict = {("pet", "similar_to", "pet"): data["pet", "similar_to", "pet"].edge_attr}
    with torch.no_grad():
        h = model(dict(data.x_dict), dict(data.edge_index_dict), edge_attr_dict)
        return model.compatibility_scores(h["guardian"], h["pet"])[:n_g]


def evaluate(scores, cfg, ctx, test_g, k, tol):
    m = tm.test_metrics(scores, ctx["compat"], ctx["compat_t"], test_g, k, tol, cfg["t_pred"])
    m["pairwise_acc"] = pairwise_accuracy(scores.numpy(), ctx["compat"], test_g)
    # only pairs whose rule scores differ clearly (near-ties are not counted)
    m["pairwise_m05"] = pairwise_accuracy(scores.numpy(), ctx["compat"], test_g, tol=0.05)
    m["pairwise_m10"] = pairwise_accuracy(scores.numpy(), ctx["compat"], test_g, tol=0.10)
    return m


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def stats_block(name, scores, ctx, guardians, k):
    """Thesis-style statistics for one model: per-guardian Precision@k (mean, SD, 95% CI with the
    t distribution), exact binomial test of the Top-1 match against 1/n_pets, one-sample t-test of
    Precision@k against the random expectation k/n_pets, and the pairwise-ranking proportions."""
    from scipy import stats
    s, compat = scores.numpy(), ctx["compat"]
    n_pets = compat.shape[1]
    p_strict, p_ties, top1 = [], [], []
    for g in guardians:   # one guardian at a time, using the same topk_metrics as the main tables
        m = tm.topk_metrics(s, compat, np.array([g]), k, 1e-6)
        p_strict.append(m["precision"])
        p_ties.append(m["precision_tol"])
        top1.append(m["top1"])
    p_strict, p_ties, top1 = np.array(p_strict), np.array(p_ties), np.array(top1)
    n = len(guardians)

    def mean_sd_ci(x):
        mean, sd = float(x.mean()), float(x.std(ddof=1))
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        return mean, sd, mean - half, mean + half

    rand_p = k / n_pets
    t_res = stats.ttest_1samp(p_strict, rand_p, alternative="greater")
    matched = int((top1 > 0.5).sum())
    b_res = stats.binomtest(matched, n, 1.0 / n_pets, alternative="greater")
    out = {"model": name, "n": n,
           "pairwise_all": pairwise_accuracy(s, compat, guardians),
           "pairwise_m05": pairwise_accuracy(s, compat, guardians, tol=0.05),
           "pairwise_m10": pairwise_accuracy(s, compat, guardians, tol=0.10),
           "top1_matched": matched, "top1_rate": matched / n, "top1_p": float(b_res.pvalue),
           "p5_t": float(t_res.statistic), "p5_df": n - 1, "p5_p": float(t_res.pvalue), "p5_random": rand_p}
    for label, arr in (("p5_strict", p_strict), ("p5_ties", p_ties)):
        out[label], out[label + "_sd"], out[label + "_lo"], out[label + "_hi"] = mean_sd_ci(arr)
    print(f"\n{name}  (n = {n} guardians, {n_pets} pets)")
    print(f"  Precision@{k} strict, per guardian : mean {out['p5_strict']:.3f}, SD {out['p5_strict_sd']:.3f}, "
          f"95% CI [{out['p5_strict_lo']:.3f}, {out['p5_strict_hi']:.3f}]  (~{out['p5_strict'] * k:.1f}/{k} pets)")
    print(f"  Precision@{k} ties-ok, per guardian: mean {out['p5_ties']:.3f}, SD {out['p5_ties_sd']:.3f}, "
          f"95% CI [{out['p5_ties_lo']:.3f}, {out['p5_ties_hi']:.3f}]")
    print(f"  Top-1 match vs random (exact binomial vs 1/{n_pets}): {matched}/{n} = {out['top1_rate'] * 100:.1f}%, "
          f"{fmt_p(out['top1_p'])}")
    print(f"  Precision@{k} vs random (one-sample t-test vs {rand_p:.3f}): t({n - 1}) = {out['p5_t']:.2f}, "
          f"{fmt_p(out['p5_p'])}")
    print(f"  Pairwise ranking accuracy (descriptive proportion): all pairs {out['pairwise_all']:.4f} | "
          f"gap>0.05 {out['pairwise_m05']:.4f} | gap>0.10 {out['pairwise_m10']:.4f}")
    return out


COLS = ["pairwise_acc", "pairwise_m05", "pairwise_m10", "p_strict", "p_ties", "recall_ties", "f1_ties", "top1_strict", "top1_ties"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="rgcn")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--baseline-epochs", type=int, default=800)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--tol", type=float, default=0.03)
    ap.add_argument("--tag", default="")
    ap.add_argument("--skip-tuned", action="store_true")
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--variant", default="tuned", help="checkpoint to load: tuned, or pairwise (after finetune_pairwise.py)")
    ap.add_argument("--stats-on", choices=["test", "val", "all"], default="test",
                    help="guardians for the statistics block (all = 601 like the thesis table, but it includes training guardians)")
    args = ap.parse_args()
    k, tol = args.k, args.tol
    tag = f"_{args.tag}" if args.tag else ""
    kinds = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    seeds = [42 + i for i in range(args.seeds)]
    tm.RESULTS_DIR.mkdir(exist_ok=True)
    txt_path = tm.RESULTS_DIR / f"eval_output_{args.variant}_{args.stats_on}{tag}.txt"
    sys.stdout = Tee(txt_path)

    obj = torch.load(tm.DATA_DIR / "graph.pt", weights_only=False)
    data, compat = obj["data"], obj["compat"]
    n_g, n_p = compat.shape
    compat_t = torch.as_tensor(compat, dtype=torch.float32)
    in_dims = {nt: int(data[nt].x.shape[1]) for nt in data.node_types}
    ctx = {"data": data, "compat": compat, "compat_t": compat_t, "n_g": n_g,
           "in_dims": in_dims, "get_syn": None}
    test_g = tm.split_guardians(n_g, 42)[2]
    print(f"{n_g} guardians x {n_p} pets | {len(test_g)} fixed test guardians | K={k}\n")

    rows = []
    stat_items = []   # (name, scores) for the statistics block

    def add_row(name, runs):
        row = {"setting": name, "runs": len(runs)}
        for c in COLS:
            row[c], row[c + "_std"] = tm.mean_std([r[c] for r in runs])
        rows.append(row)

    # random-ranking sanity baseline
    rnd_runs = []
    for sd in range(10):
        g = torch.Generator().manual_seed(sd)
        rnd_runs.append(evaluate(torch.rand(n_g, n_p, generator=g), tm.DEFAULT_CONFIG, ctx, test_g, k, tol))
    add_row("Random ranking", rnd_runs)

    for kind in kinds:
        if not args.skip_baseline:
            runs = []
            for seed in seeds:
                res = tm.run_one(kind, tm.DEFAULT_CONFIG, args.baseline_epochs, seed, ctx,
                                 use_syn=False, k=k, tol=tol)
                sc = scores_from_state(kind, tm.DEFAULT_CONFIG, res["state"], ctx)
                m = evaluate(sc, tm.DEFAULT_CONFIG, ctx, tm.split_guardians(n_g, seed)[2] if False else test_g, k, tol)
                runs.append(m)
                if seed == seeds[0]:
                    stat_items.append((f"{kind.upper()} baseline (seed {seed})", sc))
                print(f"  {kind.upper()} baseline seed {seed}: pairwise {m['pairwise_acc']:.3f} | "
                      f"P@{k} {m['p_ties']:.3f} | R@{k} {m['recall_ties']:.3f} | "
                      f"F1@{k} {m['f1_ties']:.3f} | Top-1 {m['top1_strict']:.3f}/{m['top1_ties']:.3f}")
            add_row(f"{kind.upper()} baseline (default, no aug, {args.baseline_epochs} ep)", runs)

        if not args.skip_tuned:
            path = tm.DATA_DIR / f"best_model_{kind}_{args.variant}{tag}.pt"
            if not path.exists():
                print(f"  (no checkpoint at {path.name}, skipping tuned {kind.upper()})")
                continue
            ck = torch.load(path, weights_only=False)
            cfg = ck["config"]
            sc = scores_from_state(kind, cfg, ck["model_state"], ctx)
            m = evaluate(sc, cfg, ctx, test_g, k, tol)
            print(f"  {kind.upper()} tuned (checkpoint, 1 seed): pairwise {m['pairwise_acc']:.3f} | "
                  f"P@{k} {m['p_ties']:.3f} | R@{k} {m['recall_ties']:.3f} | F1@{k} {m['f1_ties']:.3f}")
            add_row(f"{kind.upper()} {args.variant} + augmentation (saved checkpoint)", [m])
            stat_items.append((f"{kind.upper()} {args.variant} (saved checkpoint)", sc))

    ceil = tm.test_metrics(compat_t, compat, compat_t, test_g, k, tol, 0.05)
    print("\n" + "=" * 118)
    print(f"Test guardians, K={k}, mean +- std over seeds (tuned = single saved checkpoint, so no std)")
    print("=" * 118)
    print(f"{'setting':<60}{'Pairwise':>10}{'Pw gap>.05':>11}{'Pw gap>.10':>11}{f'P@{k} strict':>13}{f'P@{k} ties':>12}"
          f"{f'Recall@{k}':>11}{f'F1@{k}':>9}{'Top1 strict':>13}{'Top1 ties':>11}")
    for r in rows:
        print(f"{r['setting']:<60}{r['pairwise_acc']:>10.3f}{r['pairwise_m05']:>11.3f}{r['pairwise_m10']:>11.3f}{r['p_strict']:>13.3f}{r['p_ties']:>12.3f}"
              f"{r['recall_ties']:>11.3f}{r['f1_ties']:>9.3f}{r['top1_strict']:>13.3f}{r['top1_ties']:>11.3f}")
    print(f"\nCeilings: P@{k} ties-ok {ceil['p_ties']:.3f} | Recall@{k} {ceil['recall_ceiling']:.3f} | "
          f"F1@{k} {ceil['f1_ceiling']:.3f} | Top-1 ties-ok {ceil['top1_ties']:.3f} | pairwise 1.000")
    print("Precision/Recall/F1 are tie-aware (a pet as good as the rule's 5th-best counts as relevant).")

    # ---- statistics block (thesis table) -------------------------------------------------
    stats_g = {"test": test_g, "val": tm.split_guardians(n_g, 42)[1], "all": np.arange(n_g)}[args.stats_on]
    print("\n" + "=" * 118)
    print(f"Statistical analysis on {len(stats_g)} guardians ({args.stats_on})")
    if args.stats_on == "all":
        print("NOTE: 'all' includes guardians the models were trained on, so those numbers are optimistic.")
    print("=" * 118)
    stat_rows = [stats_block(name, sc, ctx, stats_g, k) for name, sc in stat_items]
    tm.RESULTS_DIR.mkdir(exist_ok=True)
    if stat_rows:
        with open(tm.RESULTS_DIR / f"eval_stats_{args.variant}{tag}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(stat_rows[0].keys()))
            w.writeheader()
            for r in stat_rows:
                w.writerow({kk: (round(v, 6) if isinstance(v, float) else v) for kk, v in r.items()})

    out = tm.RESULTS_DIR / f"eval_baseline_vs_tuned{tag}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()})
    print(f"\nSaved -> {out}")
    print(f"Text copy of this output (open in Notepad) -> {txt_path}")


if __name__ == "__main__":
    main()