"""
Paper-ready graph figures (cleaner than graph_sample.png).

Writes to results/:
  paper_graph_schema.png   the graph at a glance: Provider, Pet and Guardian nodes, the edge types between
                           them with real counts, and the model's guardian-to-pet compatibility score
  paper_graph_example.png  ONE combined figure (use this one): node counts in the column headings, edge counts in the
                           legend, plus a small readable example: one pet, its two most similar pets, their providers and
                           one guardian, with the real benchmark compatibility scores on the dashed lines.
                           Nodes are numbered 1-3 in the figure; the real ids are printed in the console.

Edge types it expects (the ones in your graph): provider-owns->pet, pet-owned_by->provider,
pet-similar_to->pet, guardian-self->guardian.

Run from the pipeline folder (next to graph_figures.py and data/):
    python graph_figures_paper.py
    python graph_figures_paper.py --seed 3        # a different example
Needs matplotlib (pip install matplotlib).
"""
import argparse
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from graph_figures import node_info, edge_info

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "results"

COL = {"guardian": "#4C78A8", "pet": "#F58518", "provider": "#9D755D"}
C_OWN, C_SIM, C_SELF, C_PRED = "#2CA02C", "#7F7F7F", "#9467BD", "#222222"

ET_OWNS = ("provider", "owns", "pet")
ET_OWNED = ("pet", "owned_by", "provider")
ET_SIM = ("pet", "similar_to", "pet")
ET_SELF = ("guardian", "self", "guardian")


def box(ax, x, y, name, info, w=2.3, h=1.2):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.16",
                                facecolor=COL[name], edgecolor="black", linewidth=1.2, alpha=0.95))
    ax.text(x, y + 0.2, name.capitalize(), ha="center", va="center", fontsize=15, fontweight="bold", color="white")
    ax.text(x, y - 0.22, f"{info['count']:,} nodes\n{info['features']} features", ha="center", va="center",
            fontsize=10.5, color="white")


def self_loop(ax, x, y, h, color, label):
    top = y + h / 2 + 0.04
    ax.add_patch(FancyArrowPatch((x - 0.5, top), (x + 0.5, top), connectionstyle="arc3,rad=-1.6",
                                 arrowstyle="-|>", mutation_scale=17, color=color, linewidth=2.2))
    ax.text(x, top + 1.3, label, ha="center", va="center", fontsize=10.5, color=color, fontweight="bold")


# ---------------------------------------------------------------------------
# Figure 1: schema
# ---------------------------------------------------------------------------
def draw_schema(nodes, edges, path):
    pos = {"provider": (-4.6, 0.0), "pet": (0.0, 0.0), "guardian": (4.6, 0.0)}
    w, h = 2.3, 1.2
    fig, ax = plt.subplots(figsize=(11, 5.6))
    for nt, (x, y) in pos.items():
        box(ax, x, y, nt, nodes[nt], w, h)

    # provider <-> pet (owns / owned_by are the two directions of the same link)
    n_own, n_owned = edges[ET_OWNS]["count"], edges[ET_OWNED]["count"]
    x1, x2 = pos["provider"][0] + w / 2 + 0.1, pos["pet"][0] - w / 2 - 0.1
    ax.add_patch(FancyArrowPatch((x1, 0), (x2, 0), arrowstyle="<|-|>", mutation_scale=20, color=C_OWN, linewidth=2.4))
    ax.text((x1 + x2) / 2, 0.42, f"owns  /  owned_by\n{n_own:,} + {n_owned:,} edges", ha="center", va="center",
            fontsize=10.5, color=C_OWN, fontweight="bold")

    # self loops
    self_loop(ax, pos["pet"][0], 0, h, C_SIM, f"similar_to\n{edges[ET_SIM]['count']:,} edges")
    self_loop(ax, pos["guardian"][0], 0, h, C_SELF, f"self\n{edges[ET_SELF]['count']:,} edges")

    # guardian -> pet: the model's score, NOT an edge in the graph
    gx, px = pos["guardian"][0] - w / 2 - 0.1, pos["pet"][0] + w / 2 + 0.1
    ax.add_patch(FancyArrowPatch((gx, -0.15), (px, -0.15), connectionstyle="arc3,rad=-0.28", arrowstyle="-|>",
                                 mutation_scale=20, color=C_PRED, linewidth=2.2, linestyle=(0, (5, 4))))
    ax.text((gx + px) / 2, -1.25, "compatibility score\n(predicted by the model)", ha="center", va="center",
            fontsize=10.5, color=C_PRED, fontweight="bold")

    ax.text(0, -3.1, "Solid arrows are edges of the graph. The dashed arrow is not an edge: guardians have no edges to pets,\n"
                     "and the model scores every guardian-pet pair from the embeddings it learns for each.",
            ha="center", va="center", fontsize=9.5, color="#444444")
    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(-3.6, 3.3)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: a small readable example (one pet, its two most similar pets, their providers, one guardian)
# ---------------------------------------------------------------------------
def draw_example(data, compat, path, seed=0, nodes=None, edges=None):
    rng = np.random.RandomState(seed)
    sim = np.asarray(data[ET_SIM].edge_index).T
    sim = sim[sim[:, 0] != sim[:, 1]]
    neigh = {}
    for a, b in sim:
        neigh.setdefault(int(a), set()).add(int(b))
        neigh.setdefault(int(b), set()).add(int(a))
    candidates = sorted(p for p, nb in neigh.items() if len(nb) >= 2)
    center = int(rng.choice(candidates))
    others = [int(v) for v in rng.permutation(sorted(neigh[center]))[:2]]
    pets = [others[0], center, others[1]]            # top, middle, bottom
    owner = {int(p): int(v) for p, v in np.asarray(data[ET_OWNED].edge_index).T}
    n_g = int(data["guardian"].x.shape[0])
    # Pick a guardian whose three scores are clearly above zero and clearly different from each other, so the
    # figure shows something readable (a random guardian often scores 0.00 for all three pets).
    sub = np.asarray(compat)[:, pets]
    spread = sub.max(axis=1) - sub.min(axis=1)
    good = np.where((sub.min(axis=1) >= 0.15) & (spread >= 0.1))[0]
    if len(good) == 0:
        good = np.where(sub.min(axis=1) > 0)[0]
    if len(good) == 0:
        good = np.argsort(-sub.sum(axis=1))[:10]
    guardian = int(rng.choice(good))
    scores = np.asarray(compat)[guardian]

    ys = [3.3, 0.0, -3.3]
    X_G, X_P, X_V = -7.2, 0.0, 6.6
    R = 0.8
    fig, ax = plt.subplots(figsize=(10.5, 7.4))

    def node(x, y, name, label):
        ax.add_patch(Circle((x, y), R, facecolor=COL[name], edgecolor="black", linewidth=1.3, zorder=3))
        ax.text(x, y, label, ha="center", va="center", fontsize=11, color="white", fontweight="bold", zorder=4,
                linespacing=1.0)

    # provider <-> pet (horizontal)
    for y in ys:
        ax.add_patch(FancyArrowPatch((X_P + R, y), (X_V - R, y), arrowstyle="<|-|>", mutation_scale=16,
                                     color=C_OWN, linewidth=2.4, zorder=1, shrinkA=2, shrinkB=2))
    ax.text((X_P + X_V) / 2, ys[0] + 0.45, "owns / owned_by", ha="center", va="center", fontsize=10.5,
            color=C_OWN, fontweight="bold")
    # pet <-> pet (the middle pet and its two most similar pets), straight vertical lines
    for ya, yb in ((ys[1], ys[0]), (ys[1], ys[2])):
        sign = 1 if yb > ya else -1
        ax.add_patch(FancyArrowPatch((X_P, ya + sign * R), (X_P, yb - sign * R), arrowstyle="<|-|>",
                                     mutation_scale=16, color=C_SIM, linewidth=2.6, zorder=1, shrinkA=2, shrinkB=2))
        ax.text(X_P + 0.25, (ya + yb) / 2, "similar_to", ha="left", va="center", fontsize=10.5, color=C_SIM,
                fontweight="bold")
    best_pet = max(pets, key=lambda q: scores[q])
    # guardian -> pets (dashed) with the benchmark score printed on each line
    for p, y in zip(pets, ys):
        ax.add_patch(FancyArrowPatch((X_G + R, 0.0), (X_P - R, y), arrowstyle="-|>", mutation_scale=15,
                                     color=C_PRED, linewidth=1.7, linestyle=(0, (5, 4)), zorder=1,
                                     shrinkA=2, shrinkB=2))
        t = 0.58
        lx, ly = (X_G + R) + t * ((X_P - R) - (X_G + R)), t * y
        is_best = p == best_pet
        ax.text(lx, ly, f"{scores[p]:.2f}" + ("  highest of these 3" if is_best else ""), ha="center", va="center",
                fontsize=11 if is_best else 10.5, color="#1B7F1B" if is_best else C_PRED, fontweight="bold",
                bbox=dict(facecolor="#E8F5E8" if is_best else "white", edgecolor="#1B7F1B" if is_best else "none",
                          boxstyle="round,pad=0.35", linewidth=1.2), zorder=4)
    # guardian self loop (attached to the node)
    top = R + 0.03
    ax.add_patch(FancyArrowPatch((X_G - 0.4, top), (X_G + 0.4, top), connectionstyle="arc3,rad=-1.7",
                                 arrowstyle="-|>", mutation_scale=15, color=C_SELF, linewidth=2.4, zorder=2))
    ax.text(X_G, top + 1.05, "self", ha="center", va="center", fontsize=10.5, color=C_SELF, fontweight="bold")

    for i, (p, y) in enumerate(zip(pets, ys), start=1):
        node(X_P, y, "pet", f"Pet\n{i}")
        node(X_V, y, "provider", f"Provider\n{i}")
    node(X_G, 0.0, "guardian", "Guardian\n1")

    for x, name, label in ((X_G, "guardian", "Guardians"), (X_P, "pet", "Pets"), (X_V, "provider", "Providers")):
        ax.text(x, ys[0] + 2.05, label, ha="center", va="center", fontsize=15, fontweight="bold", color=COL[name])
        if nodes:
            ax.text(x, ys[0] + 1.45, f"{nodes[name]['count']:,} nodes in the graph", ha="center", va="center",
                    fontsize=10.5, color="#444444")

    def cnt(et):
        return f" - {edges[et]['count']:,} edges in the graph" if edges else ""
    own_cnt = f" - {edges[ET_OWNS]['count']:,} + {edges[ET_OWNED]['count']:,} edges in the graph" if edges else ""
    handles = [
        plt.Line2D([0], [0], color=C_OWN, linewidth=2.6, label="owns / owned_by: provider <-> pet" + own_cnt),
        plt.Line2D([0], [0], color=C_SIM, linewidth=2.6, label="similar_to: pet <-> pet" + cnt(ET_SIM)),
        plt.Line2D([0], [0], color=C_SELF, linewidth=2.6, label="self: guardian -> itself" + cnt(ET_SELF)),
        plt.Line2D([0], [0], color=C_PRED, linewidth=1.8, linestyle=(0, (5, 4)),
                   label="compatibility score: not a graph edge; the model predicts it for every guardian-pet pair\n"
                         "(value shown = rule-based benchmark score the model is trained to reproduce)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1, frameon=False, fontsize=10)
    ax.text(0.5 * (X_G + X_V), -4.45, "Example: 1 guardian, 3 pets and their 3 providers (a sample of the whole graph).",
            ha="center", va="center", fontsize=10, color="#444444", style="italic")
    ax.set_xlim(-9.0, 8.4)
    ax.set_ylim(-4.9, 6.3)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"guardian 1": guardian, "pets 1-3 (top to bottom)": pets,
            "providers 1-3": [owner.get(p) for p in pets],
            "scores shown (pet 1, 2, 3)": [round(float(scores[p]), 2) for p in pets]}


def make_all(data, compat, out_dir, seed=0):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    nodes, edges = node_info(data), edge_info(data)
    missing = [e for e in (ET_OWNS, ET_OWNED, ET_SIM, ET_SELF) if e not in edges]
    if missing or any(n not in nodes for n in ("guardian", "pet", "provider")):
        raise SystemExit(f"This script expects node types guardian/pet/provider and edge types {ET_OWNS}, {ET_OWNED}, "
                         f"{ET_SIM}, {ET_SELF}. Found nodes {list(nodes)} and edges {list(edges)}. "
                         f"Use graph_figures.py instead (it adapts to any graph).")
    draw_schema(nodes, edges, out_dir / "paper_graph_schema.png")
    return draw_example(data, compat, out_dir / "paper_graph_example.png", seed, nodes, edges)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", default=str(DATA_DIR / "graph.pt"))
    parser.add_argument("--seed", type=int, default=0, help="changes which example is drawn")
    args = parser.parse_args()
    import torch
    obj = torch.load(args.graph, weights_only=False)
    ids = make_all(obj["data"], obj["compat"], RESULTS_DIR, args.seed)
    print(f"Saved paper_graph_schema.png and paper_graph_example.png in {RESULTS_DIR}")
    print("Node ids used in the example (as numbered in graph.pt):")
    for k, v in ids.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()