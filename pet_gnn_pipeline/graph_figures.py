"""
Graph figures and counts for the paper: what the nodes and edges are.

Reads data/graph.pt (the graph the models are trained on) and writes, to results/:
  graph_schema.png          schematic: one box per node type (with its count and feature size) and
                            one arrow per edge type (with its edge count)
  graph_sample.png          a small sample of real nodes and edges, colored by edge type
  graph_summary.txt / .csv  node and edge counts in table form, ready to paste into the paper

Nothing here assumes which edge types exist: it reads them from the graph, so the figures always
match the graph that was really used.

Run from the pipeline folder (next to tune_models.py and data/):
    python graph_figures.py
    python graph_figures.py --edges-per-type 10 --seed 1
Needs matplotlib (pip install matplotlib).
"""
import argparse
import csv
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "results"

NODE_COLORS = {"guardian": "#4C78A8", "pet": "#F58518"}
FALLBACK_NODE_COLORS = ["#54A24B", "#B279A2", "#9D755D", "#BAB0AC"]
EDGE_COLORS = ["#E45756", "#2CA02C", "#7F7F7F", "#9467BD", "#17BECF", "#8C564B", "#BCBD22", "#D62728"]


def node_color(name, order):
    return NODE_COLORS.get(name, FALLBACK_NODE_COLORS[order % len(FALLBACK_NODE_COLORS)])


def pretty_edge(et):
    src, rel, dst = et
    return f"{src} -[{rel}]-> {dst}"


# ---------------------------------------------------------------------------
# Reading the graph
# ---------------------------------------------------------------------------
def ordered_node_types(data):
    types = list(data.node_types)
    # guardian first, then pet, then anything else
    rank = {"guardian": 0, "pet": 1}
    return sorted(types, key=lambda t: (rank.get(t, 2), types.index(t)))


def node_info(data):
    info = {}
    for nt in ordered_node_types(data):
        x = data[nt].x
        info[nt] = {"count": int(x.shape[0]), "features": int(x.shape[1]) if len(x.shape) > 1 else 1}
    return info


def edge_info(data):
    info = {}
    for et in data.edge_types:
        store = data[et]
        ei = np.asarray(store.edge_index)
        try:
            attr = store.edge_attr
            attr_dim = 0 if attr is None else (int(attr.shape[1]) if len(attr.shape) > 1 else 1)
        except (AttributeError, KeyError):
            attr_dim = 0
        info[et] = {"count": int(ei.shape[1]), "edge_attr_dim": attr_dim,
                    "self_loops": int((ei[0] == ei[1]).sum()) if et[0] == et[2] else 0}
    return info


# ---------------------------------------------------------------------------
# Summary table (text + csv)
# ---------------------------------------------------------------------------
def write_summary(nodes, edges, out_stem):
    lines = ["GRAPH SUMMARY", "=" * 70, "", "Node types", "-" * 70,
             f"{'type':<14}{'count':>10}{'feature size':>16}"]
    for nt, d in nodes.items():
        lines.append(f"{nt:<14}{d['count']:>10,}{d['features']:>16}")
    lines.append(f"{'total':<14}{sum(d['count'] for d in nodes.values()):>10,}")
    lines += ["", "Edge types", "-" * 70, f"{'edge type':<40}{'edges':>10}{'edge features':>14}"]
    for et, d in edges.items():
        note = "  (all self-loops)" if d["self_loops"] and d["self_loops"] == d["count"] else ""
        lines.append(f"{pretty_edge(et):<40}{d['count']:>10,}{d['edge_attr_dim']:>14}{note}")
    lines.append(f"{'total':<40}{sum(d['count'] for d in edges.values()):>10,}")
    text = "\n".join(lines) + "\n"
    out_stem.with_suffix(".txt").write_text(text, encoding="utf-8")
    with open(out_stem.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "name", "source", "target", "count", "feature_size_or_edge_features"])
        for nt, d in nodes.items():
            w.writerow(["node", nt, "", "", d["count"], d["features"]])
        for et, d in edges.items():
            w.writerow(["edge", et[1], et[0], et[2], d["count"], d["edge_attr_dim"]])
    return text


# ---------------------------------------------------------------------------
# Figure 1: schema
# ---------------------------------------------------------------------------
def draw_schema(nodes, edges, path):
    names = list(nodes)
    n = len(names)
    if n == 1:
        pos = {names[0]: (0.0, 0.0)}
    elif n == 2:
        pos = {names[0]: (-2.2, 0.0), names[1]: (2.2, 0.0)}
    else:
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi
        pos = {nt: (2.6 * np.cos(a), 2.0 * np.sin(a)) for nt, a in zip(names, ang)}
    bw, bh = 1.9, 1.0

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    for i, nt in enumerate(names):
        x, y = pos[nt]
        ax.add_patch(FancyBboxPatch((x - bw / 2, y - bh / 2), bw, bh, boxstyle="round,pad=0.04,rounding_size=0.15",
                                    facecolor=node_color(nt, i), edgecolor="black", linewidth=1.2, alpha=0.92))
        ax.text(x, y + 0.18, nt.capitalize(), ha="center", va="center", fontsize=14, fontweight="bold", color="white")
        ax.text(x, y - 0.2, f"{nodes[nt]['count']:,} nodes\n{nodes[nt]['features']} features",
                ha="center", va="center", fontsize=10, color="white")

    color_of = {et: EDGE_COLORS[i % len(EDGE_COLORS)] for i, et in enumerate(edges)}
    pair_seen = {}
    for et, d in edges.items():
        src, rel, dst = et
        label = f"{rel}\n{d['count']:,} edges"
        c = color_of[et]
        if src == dst:
            x, y = pos[src]
            # sign: put the loop on the outer side of the box
            up = 1 if y >= 0 else -1
            top = y + up * (bh / 2 + 0.04)
            arrow = FancyArrowPatch((x - 0.45, top), (x + 0.45, top), connectionstyle=f"arc3,rad={-1.6 * up}",
                                    arrowstyle="-|>", mutation_scale=16, color=c, linewidth=2)
            ax.add_patch(arrow)
            ax.text(x, top + up * 1.25, label, ha="center", va="center", fontsize=9.5, color=c, fontweight="bold")
        else:
            (x1, y1), (x2, y2) = pos[src], pos[dst]
            key = frozenset((src, dst))
            k = pair_seen.get(key, 0)
            pair_seen[key] = k + 1
            # several edge types between the same two node types: curve each one the same way relative
            # to its own direction, so opposite directions end up on opposite sides
            rad = 0.0 if sum(1 for e in edges if frozenset((e[0], e[2])) == key) == 1 else 0.3
            dx, dy = x2 - x1, y2 - y1
            dist = np.hypot(dx, dy)
            ux, uy = dx / dist, dy / dist
            sx, sy = x1 + ux * (bw / 2 + 0.08), y1 + uy * (bh / 2 + 0.08)
            ex, ey = x2 - ux * (bw / 2 + 0.08), y2 - uy * (bh / 2 + 0.08)
            ax.add_patch(FancyArrowPatch((sx, sy), (ex, ey), connectionstyle=f"arc3,rad={rad}",
                                         arrowstyle="-|>", mutation_scale=18, color=c, linewidth=2))
            mx, my = (sx + ex) / 2, (sy + ey) / 2
            off = (uy * rad * dist * 0.5, -ux * rad * dist * 0.5)
            ax.text(mx + off[0], my + off[1] + (0.25 if rad == 0 else 0), label, ha="center", va="center",
                    fontsize=9.5, color=c, fontweight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85))
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 2.0, max(xs) + 2.0)
    ax.set_ylim(min(ys) - 2.1, max(ys) + 2.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Heterogeneous graph: node types and edge types", fontsize=13, pad=8)
    fig.tight_layout()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: a small sample of real nodes and edges
# ---------------------------------------------------------------------------
def draw_sample(data, nodes, edges, path, edges_per_type=10, seed=0):
    rng = np.random.RandomState(seed)
    names = list(nodes)
    chosen = {}      # edge type -> array of (src, dst)
    used = {nt: set() for nt in names}
    for et in edges:
        ei = np.asarray(data[et].edge_index)
        pairs = ei.T
        non_loop = pairs[pairs[:, 0] != pairs[:, 1]] if et[0] == et[2] else pairs
        if len(non_loop) == 0:          # e.g. only self-loops: show a few of them
            non_loop = pairs
        take = rng.choice(len(non_loop), size=min(edges_per_type, len(non_loop)), replace=False)
        chosen[et] = non_loop[take]
        for s, t in chosen[et]:
            used[et[0]].add(int(s))
            used[et[2]].add(int(t))

    # one column per node type, nodes spread evenly
    col_x = {nt: i * 3.2 for i, nt in enumerate(names)}
    pos = {}
    for nt in names:
        ids = sorted(used[nt])
        ys = np.linspace(0, 1, len(ids) + 2)[1:-1][::-1] if ids else []
        for i, y in zip(ids, ys):
            pos[(nt, i)] = (col_x[nt], y * 10)

    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    color_of = {et: EDGE_COLORS[i % len(EDGE_COLORS)] for i, et in enumerate(edges)}
    for et, pairs in chosen.items():
        c = color_of[et]
        for s, t in pairs:
            (x1, y1), (x2, y2) = pos[(et[0], int(s))], pos[(et[2], int(t))]
            if s == t and et[0] == et[2]:
                ax.add_patch(Circle((x1 - 0.18, y1), 0.16, fill=False, edgecolor=c, linewidth=1.6, zorder=1))
            elif et[0] == et[2]:
                bend = 0.35 if x1 == col_x[names[-1]] else -0.35
                ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={bend}",
                                             arrowstyle="-|>", mutation_scale=9, color=c, linewidth=1.3, alpha=0.85, zorder=1))
            else:
                ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9,
                                             color=c, linewidth=1.3, alpha=0.85, zorder=1))
    n_max = max(1, max(len(v) for v in used.values()))
    node_size = min(330, 3600 / n_max)     # smaller dots when many nodes share a column
    for i, nt in enumerate(names):
        pts = [(k[1], v) for k, v in pos.items() if k[0] == nt]
        ax.scatter([p[1][0] for p in pts], [p[1][1] for p in pts], s=node_size, color=node_color(nt, i),
                   edgecolor="black", linewidth=0.8, zorder=3)
        for idx, (x, y) in pts:
            ax.text(x, y, str(idx), ha="center", va="center", fontsize=6 if n_max > 20 else 7, color="white", zorder=4)
        ax.text(col_x[nt], 10.9, f"{nt.capitalize()} nodes", ha="center", fontsize=12, fontweight="bold", color=node_color(nt, i))
    handles = [plt.Line2D([0], [0], color=color_of[et], linewidth=2.5,
                          label=f"{et[1]}  ({et[0]} -> {et[2]}, {edges[et]['count']:,} edges in total)") for et in edges]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False, fontsize=9)
    ax.set_xlim(-1.2, col_x[names[-1]] + 1.2 if len(names) > 1 else 1.2)
    ax.set_ylim(-0.6, 11.6)
    ax.axis("off")
    ax.set_title(f"Sample of the graph ({edges_per_type} random edges per edge type; numbers are node ids)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_all(data, out_dir, edges_per_type=10, seed=0):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    nodes, edges = node_info(data), edge_info(data)
    text = write_summary(nodes, edges, out_dir / "graph_summary")
    draw_schema(nodes, edges, out_dir / "graph_schema.png")
    draw_sample(data, nodes, edges, out_dir / "graph_sample.png", edges_per_type, seed)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", default=str(DATA_DIR / "graph.pt"))
    parser.add_argument("--edges-per-type", type=int, default=10, help="edges drawn per edge type in the sample figure")
    parser.add_argument("--seed", type=int, default=0, help="changes which edges are sampled")
    args = parser.parse_args()
    import torch
    obj = torch.load(args.graph, weights_only=False)
    data = obj["data"]
    print(make_all(data, RESULTS_DIR, args.edges_per_type, args.seed))
    print(f"Saved graph_schema.png, graph_sample.png, graph_summary.txt and graph_summary.csv in {RESULTS_DIR}")


if __name__ == "__main__":
    main()