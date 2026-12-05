"""
System architecture diagram for Furpect Match.

Draws one figure with four parts:
  - the users and the web app (React + Vite on Vercel)
  - Supabase (auth, PostgreSQL with row-level security, storage, triggers + realtime)
  - the recommender API (FastAPI on Render) that runs the tuned RGCN
  - the offline ML pipeline that trains the model and produces the files the API loads

Run:   python system_architecture.py
Saves: system_architecture.png (300 dpi, for Word / the paper) and system_architecture.svg (editable)
Needs: matplotlib (pip install matplotlib)

To change a label, edit the text in the build() function below and run it again.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

matplotlib.rcParams["svg.fonttype"] = "none"   # keep text as text in the SVG, so it can be edited

BROWN, GOLD = "#683B0D", "#CEA74E"
GREEN, GREEN_BG = "#2E9E6B", "#E6F5EE"
BLUE, BLUE_BG = "#3B5BA9", "#E9EEF9"
PURPLE, PURPLE_BG = "#7A5BA6", "#F1ECF7"
GOLD_BG = "#FBF4E2"
INK = "#2B2B2B"
GREY = "#6B6B6B"


def container(ax, x0, y0, x1, y1, title, subtitle, face, edge):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.6",
                                facecolor=face, edgecolor=edge, linewidth=2.2, zorder=1))
    ax.text(x0 + 2, y1 - 2.4, title, ha="left", va="center", fontsize=13, fontweight="bold", color=edge, zorder=3)
    if subtitle:
        ax.text(x0 + 2, y1 - 5.6, subtitle, ha="left", va="center", fontsize=8.5, color=GREY, zorder=3)


def box(ax, x0, y0, x1, y1, text, face="white", edge=INK, fs=8.2, bold_first=True, color=INK):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor=face, edgecolor=edge, linewidth=1.3, zorder=2))
    lines = text.split("\n")
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    n = len(lines)
    step = 2.5
    top = cy + (n - 1) * step / 2
    for i, line in enumerate(lines):
        ax.text(cx, top - i * step, line, ha="center", va="center", fontsize=fs + (0.6 if i == 0 and bold_first else 0),
                fontweight="bold" if i == 0 and bold_first else "normal", color=color, zorder=3)


def arrow(ax, p0, p1, color=INK, style="-|>", ls="-", lw=1.8, rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=16, color=color, linewidth=lw,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", zorder=4, shrinkA=0, shrinkB=0))


def badge(ax, x, y, n, color=BROWN):
    ax.add_patch(Circle((x, y), 1.7, facecolor=color, edgecolor="white", linewidth=1.5, zorder=6))
    ax.text(x, y, str(n), ha="center", va="center", fontsize=9.5, fontweight="bold", color="white", zorder=7)


def label(ax, x, y, text, ha="center", fs=7.6, color=INK, style="normal"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=color, style=style, zorder=5,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.92))


def build():
    fig, ax = plt.subplots(figsize=(16, 10.6))
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 106)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(80, 103.2, "Furpect Match - system architecture", ha="center", va="center", fontsize=16,
            fontweight="bold", color=BROWN)

    # ---- users -------------------------------------------------------------------------------
    ax.text(14, 94.5, "Users", ha="center", va="center", fontsize=13, fontweight="bold", color=BROWN)
    box(ax, 3, 72, 25, 90, "Pet guardian\nbrowses pets, sets\npreferences, sends\nadoption requests", BROWN, BROWN, color="white")
    box(ax, 3, 46, 25, 64, "Pet provider\nlists pets, reviews\nrequests, chats with\nguardians", BROWN, BROWN, color="white")

    # ---- web app -----------------------------------------------------------------------------
    container(ax, 36, 38, 82, 98, "Web application", "React + Vite single-page app, hosted on Vercel", GOLD_BG, GOLD)
    box(ax, 39, 76, 79, 90, "Pages\nHome - Login / Register\nGuardian dashboard - Provider dashboard", fs=8)
    box(ax, 39, 56, 79, 72, "Data layer\nAccounts - Listings - Requests\nFavorites - Messages\nNotifications", fs=8)
    box(ax, 39, 41, 79, 52, "Recommender client\n(api/recommender.js)", fs=8)

    # ---- Supabase ----------------------------------------------------------------------------
    container(ax, 98, 70, 156, 98, "Supabase", "backend as a service (database, login, files)", GREEN_BG, GREEN)
    box(ax, 101, 83, 125, 91, "Auth\nemail + password, sessions", fs=7.6)
    box(ax, 129, 83, 153, 91, "Storage\npet photos (bucket)", fs=7.6)
    box(ax, 101, 72, 125, 81, "PostgreSQL + Row-Level Security\nprofiles - pets - requests - favorites\nmessages - preferences", fs=7.2)
    box(ax, 129, 72, 153, 81, "Triggers + Realtime\nnew request, answer, adoption\n-> notification", fs=7.2)

    # ---- recommender API ---------------------------------------------------------------------
    container(ax, 98, 34, 156, 62, "Recommender API", "FastAPI (Python), hosted on Render", BLUE_BG, BLUE)
    box(ax, 101, 42, 119, 55, "REST endpoints\nPOST /recommend/\npreferences\nGET /health", fs=7.2)
    box(ax, 121, 42, 137, 55, "Encoders\nnew_guardian.py\nprovider_pets.py", fs=7.2)
    box(ax, 139, 42, 153, 55, "RGCN\ntuned model\n+ graph\n-> ranked pets", fs=7.2)
    ax.text(127, 38, "reads Available pets from Supabase every few seconds, adds them to the graph",
            ha="center", va="center", fontsize=7.4, color=BLUE, style="italic", zorder=3)

    # ---- offline pipeline --------------------------------------------------------------------
    container(ax, 2, 2, 118, 31, "Offline ML pipeline", "Python, run locally; produces the files the API loads", PURPLE_BG, PURPLE)
    steps = [
        "Survey data\nreal + synthetic\nguardians and pets",
        "01 Clean data\nduplicates, text,\nmissing values",
        "02 Features\nencode answers\nand pet details",
        "03 Build graph\nguardian - pet -\nprovider nodes",
        "Train and tune\nlistwise loss,\naugmentation",
        "Artifacts\nbest_model_rgcn_\ntuned.pt + graph.pt",
    ]
    x = 4
    centers = []
    for i, text in enumerate(steps):
        last = i == len(steps) - 1
        box(ax, x, 5, x + 17, 20, text, face="#EFE6D5" if last else "white", edge=PURPLE, fs=7.2)
        centers.append((x, x + 17))
        x += 19
    for (a0, a1), (b0, b1) in zip(centers, centers[1:]):
        arrow(ax, (a1, 12.5), (b0, 12.5), color=PURPLE, lw=1.6)

    # ---- arrows ------------------------------------------------------------------------------
    # 1: users -> web app
    arrow(ax, (25, 81), (36, 81), style="<|-|>")
    arrow(ax, (25, 55), (36, 55), style="<|-|>")
    badge(ax, 30.5, 85, 1)
    label(ax, 30.5, 76.5, "HTTPS", fs=7.4)
    # 2: web app <-> Supabase (data, auth, photos)
    arrow(ax, (82, 66), (98, 77), style="<|-|>", color=GREEN, lw=2.2)
    badge(ax, 90, 74.5, 2, GREEN)
    label(ax, 88, 64.2, "login, data, photos\n(user session, RLS)", fs=7.2, color=GREEN)
    # 5: Supabase -> web app (realtime notifications), dashed
    arrow(ax, (98, 94.5), (82, 94.5), color=GREEN, ls=(0, (4, 3)), lw=1.8)
    badge(ax, 90, 97.5, 5, GREEN)
    label(ax, 90, 91.6, "live notifications", fs=7.2, color=GREEN)
    # 3: web app <-> API
    arrow(ax, (82, 46.5), (98, 46.5), style="<|-|>", color=BLUE, lw=2.2)
    badge(ax, 90, 50.5, 3, BLUE)
    label(ax, 90, 43, "answers  ->\n<-  ranked pets", fs=7.2, color=BLUE)
    # 4: API <-> Supabase
    arrow(ax, (127, 62), (127, 70), style="<|-|>", color=BLUE, lw=2.0)
    badge(ax, 120.5, 66, 4, BLUE)
    label(ax, 140, 66, "Available pets (secret key,\nread only)", fs=7.2, color=BLUE)
    # 6: pipeline artifacts -> API
    arrow(ax, (112.5, 20), (112.5, 34), color=PURPLE, lw=2.0)
    badge(ax, 107, 27.5, 6, PURPLE)
    label(ax, 135, 27.5, "model + graph are deployed with the API (git push)", fs=7.4, color=PURPLE)

    # ---- legend ------------------------------------------------------------------------------
    notes = [
        "1  Guardians and providers use the web app over HTTPS.",
        "2  The app talks to Supabase with the user's login: accounts, pets, requests,",
        "    favorites, messages, preferences and photos, protected by row-level security.",
        "3  The guardian's preference answers go to the recommender API;",
        "    it returns the pets ranked best match first, with match %.",
        "4  The API reads the Available provider pets from Supabase, so new listings are scored.",
        "5  Database triggers create notifications; Realtime pushes them to the app.",
        "6  The offline pipeline trains the RGCN; its checkpoint and graph ship with the API.",
    ]
    ax.text(122, 21.5, "\n".join(notes), ha="left", va="top", fontsize=6.7, color=INK, zorder=5, linespacing=1.55)
    return fig


if __name__ == "__main__":
    fig = build()
    fig.savefig("system_architecture.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig("system_architecture.svg", bbox_inches="tight", facecolor="white")
    print("Saved system_architecture.png and system_architecture.svg")