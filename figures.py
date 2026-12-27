"""Figures drawn from the tables that analyze.py writes. Usage: python figures.py <folder with tab_*.tex>

fig_model.pdf  the looped model and what each exit rule costs (layer counts only, no data)
fig_tasks.pdf  Turkish accuracy by task and passes, and the gain from one to three passes
fig_exit.pdf   early-exit rules against fixed pass counts of equal cost
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, MUTED, RULE, GREY = "#191919", "#666666", "#d5d5d5", "#a8a8a8"
plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
PRELUDE, CORE, CODA = 6, 12, 6


def rows(path):
    with open(path) as f:
        lines = [l for l in f if "&" in l]
    return [[c.replace("\\\\", "").replace("$", "").strip() for c in l.split("&")] for l in lines[1:]]


def interval(cell):
    """'+10.1 [+7.1, +13.2]' -> (10.1, 7.1, 13.2)"""
    return tuple(float(x) for x in re.findall(r"[-+]?\d+\.\d+", cell))


def model(path):
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    colour = {"Prelude": GREY, "Core": BLUE, "Coda": ORANGE}

    def block(x, y, w, name, label, h=1.0):
        ax.add_patch(Rectangle((x + 0.15, y), w - 0.3, h, facecolor=colour[name], edgecolor="none"))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=6.8,
                color="white" if name == "Core" else INK)

    def arrow(a, b, **kw):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=MUTED, lw=1, **kw))

    # (a) the architecture
    y = 8.0
    ax.text(-13, y + 2.4, "(a) Model", fontweight="bold")
    ax.text(-2.6, y + 0.65, "Prompt", ha="right", va="center")
    arrow((-2.3, y + 0.65), (0.1, y + 0.65))
    block(0, y, 13, "Prelude", "Prelude\nlayers 0–5, once", 1.3)
    arrow((12.9, y + 0.65), (15.6, y + 0.65))
    block(15.5, y, 19, "Core", "Core\nlayers 6–17, $T$ passes", 1.3)
    arrow((34.4, y + 0.65), (37.1, y + 0.65))
    block(37, y, 14, "Coda", "Coda\nlayers 18–23, once", 1.3)
    arrow((50.9, y + 0.65), (53.3, y + 0.65))
    ax.text(53.6, y + 0.65, "Answer", va="center")
    arrow((33, y + 1.35), (17, y + 1.35), connectionstyle="arc3,rad=0.28")
    ax.text(25, y + 2.72, "message to the next pass", ha="center", color=MUTED, fontsize=7)

    # (b) layers visited when stopping after three passes, drawn to scale
    ax.text(-13, 6.35, "(b) Layers visited per token when stopping after three passes", fontweight="bold")
    plans = [("Fixed count", "PCCCD"), ("Hidden-state rule", "PCCCD"), ("Output rule", "PCDCDCD")]
    for (name, plan), y in zip(plans, (4.7, 2.9, 1.1)):
        x = 0
        ax.text(-1, y + 0.5, name, ha="right", va="center")
        passes = 0
        for s in plan:
            kind, w = {"P": ("Prelude", PRELUDE), "C": ("Core", CORE), "D": ("Coda", CODA)}[s]
            passes += s == "C"
            block(x, y, w, kind, {"P": "Prel.", "C": f"Pass {passes}", "D": "Coda"}[s])
            x += w
            if (name == "Hidden-state rule" and s == "C" and passes > 1) or (name == "Output rule" and s == "D"):
                ax.plot([x], [y - 0.28], marker="^", ms=4.5, color=INK, clip_on=False)
        ax.text(x + 0.8, y + 0.5, str(x), va="center", fontweight="bold")
    ax.plot([0.6], [-0.25], marker="^", ms=4.5, color=INK)
    ax.text(1.6, -0.25, "the rule checks whether to stop", va="center", color=MUTED, fontsize=7)
    ax.set(xlim=(-13.5, 64), ylim=(-0.7, 11.1))
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)


def tasks(table, path):
    tr = {r[0]: r for r in rows(table) if r[1] == "TR"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
    for key, name, col, mark, dy in [("reading", "Reading", AQUA, "D", 3.2), ("lookup, 2 hop", "Lookup, 2 hops", BLUE, "o", -3.2),
                                     ("knowledge", "Knowledge", ORANGE, "s", 0), ("math", "Mathematics", VIOLET, "^", 0)]:
        acc = [float(v) for v in tr[key][3:8]]
        a.plot(range(1, 6), acc, marker=mark, color=col, lw=1.8, ms=5, mec="white", mew=0.6, clip_on=False, zorder=3)
        a.text(5.2, acc[-1] + dy, name, va="center", fontsize=7.5)
    a.axhline(20, color=MUTED, lw=0.8, ls=":")
    a.text(1, 22, "chance", color=MUTED, fontsize=7)
    a.set(xlabel="Loop passes", ylabel="Accuracy (%)", xticks=range(1, 6), xlim=(0.8, 5.1), ylim=(10, 104))
    a.set_title("(a) Accuracy by passes", loc="left", fontsize=8, fontweight="bold")

    order = [(f"lookup, {h} hop", f"Lookup, {h} hop" + "s" * (h > 1)) for h in range(1, 6)]
    order += [("knowledge", "Knowledge"), ("math", "Mathematics"), ("reading", "Reading")]
    for i, (key, _) in enumerate(order):
        m, lo, hi = interval(tr[key][8])
        b.plot([lo, hi], [i, i], color=BLUE, lw=1.8, solid_capstyle="round")
        b.plot([m], [i], "o", color=BLUE, ms=5.5, mec="white", mew=0.6)
    b.axvline(0, color=MUTED, lw=0.8)
    b.set(yticks=range(len(order)), yticklabels=[n for _, n in order], xlabel="Gain from 1 to 3 passes (points)", xlim=(-5, 62))
    b.tick_params(axis="y", length=0, labelcolor=INK)
    b.spines["left"].set_visible(False)
    b.invert_yaxis()
    b.set_title("(b) Gain with 95% interval", loc="left", fontsize=8, fontweight="bold")
    fig.tight_layout(w_pad=2.2)
    fig.savefig(path)


def early_exit(table, path):
    r = rows(table)
    fixed = [(float(x[4]), float(x[2])) for x in r if x[0].startswith("Fixed")]
    names = {"margin": "Margin", "kl": "KL", "agree": "Agreement", "hidden": "Hidden"}
    rules = [(names[x[0]], x[1], float(x[4]), float(x[2]), x[5]) for x in r if x[0] in names]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 3.0), gridspec_kw={"width_ratios": [1.6, 1]})
    a.plot(*zip(*fixed), "-", color=GREY, lw=1.6, zorder=1)
    a.plot(*zip(*fixed), "o", color=MUTED, ms=5, mec="white", mew=0.6, zorder=2)
    for t, (x, y) in enumerate(fixed, 1):
        if t >= 3:
            shift = {3: (6, -4), 4: (0, 7), 5: (6, -4)}[t]
            a.annotate(f"{t} passes", (x, y), shift, textcoords="offset points", ha="center" if t == 4 else "left",
                       color=MUTED, fontsize=7)
    place = {("Margin", "TR"): (4, -12), ("Margin", "EN"): (-3, -12), ("KL", "TR"): (0, 7), ("KL", "EN"): (0, 7),
             ("Agreement", "none"): (7, -2), ("Hidden", "TR"): (0, 8), ("Hidden", "EN"): (-3, 7)}
    for name, cal, x, y, _ in rules:
        col = BLUE if name == "Hidden" else ORANGE
        a.plot([x], [y], "D" if name == "Hidden" else "s", ms=5.5, mfc="white" if cal == "EN" else col, mec=col, mew=1.3, zorder=3)
        dx, dy = place[name, cal]
        ha = "left" if dx > 3 else "right" if dx < 0 and name == "Margin" else "center"
        a.annotate(name + (f" ({cal})" if cal != "none" else ""), (x, y), (dx, dy), textcoords="offset points", ha=ha, fontsize=7)
    a.set(xlabel="Layer visits per token", ylabel="Accuracy (%)", xlim=(45, 84), ylim=(66.3, 75))
    a.set_title("(a) Accuracy and cost", loc="left", fontsize=8, fontweight="bold")

    rules = [x for x in rules if x[4] != "--"]
    for i, (name, cal, _, _, cell) in enumerate(rules):
        m, lo, hi = interval(cell)
        col = BLUE if name == "Hidden" else ORANGE
        b.plot([lo, hi], [i, i], color=col, lw=1.8, solid_capstyle="round")
        b.plot([m], [i], "D" if name == "Hidden" else "s", ms=5.5, mfc="white" if cal == "EN" else col, mec=col, mew=1.3)
    b.axvline(0, color=MUTED, lw=0.8)
    b.set(yticks=range(len(rules)), yticklabels=[n + (f" ({c})" if c != "none" else "") for n, c, *_ in rules],
          xlabel="Difference from fixed mix (points)", xlim=(-6, 2.5))
    b.tick_params(axis="y", length=0, labelcolor=INK)
    b.spines["left"].set_visible(False)
    b.invert_yaxis()
    b.set_title("(b) Against a mix of equal cost", loc="left", fontsize=8, fontweight="bold")
    fig.tight_layout(w_pad=2)
    fig.savefig(path)


if __name__ == "__main__":
    d = sys.argv[1]
    model(os.path.join(d, "fig_model.pdf"))
    tasks(os.path.join(d, "tab_passes.tex"), os.path.join(d, "fig_tasks.pdf"))
    early_exit(os.path.join(d, "tab_exit.tex"), os.path.join(d, "fig_exit.pdf"))
