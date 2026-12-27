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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, MUTED, GREY = "#191919", "#666666", "#a8a8a8"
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
    """Schematic of the looped model and the two kinds of exit rule. Only layer counts, no measured data."""
    fig, ax = plt.subplots(figsize=(6.4, 5.5))
    ax.set(xlim=(0, 128), ylim=(0, 110))
    ax.set_position([0, 0, 1, 1])
    ax.axis("off")
    line = "#3d4454"
    fill = {"Prelude": "#d9dce3", "Core": "#cfe0f8", "Coda": "#fcd9c2"}
    bar = {"Prelude": "#8b92a3", "Core": BLUE, "Coda": ORANGE}

    def box(x, y, w, h, face, edge=line, lw=1.0, r=2, z=1, **kw):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                    facecolor=face, edgecolor=edge, lw=lw, zorder=z, **kw))

    def text(x, y, s, size=7, **kw):
        kw = {"ha": "center", "va": "center", "zorder": 6, **kw}
        ax.text(x, y, s, fontsize=size, **kw)

    def arrow(*points, color=line, lw=1.5):
        """Right-angled path with a head on the last segment."""
        xs, ys = zip(*points)
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=4)
        ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=9, color=color, lw=lw,
                                     shrinkA=0, shrinkB=0, zorder=4))

    def layers(x, y, n, kind, w=1.5, h=9):
        for i in range(n):
            box(x + i * (w + 0.7), y, w, h, bar[kind], edge="none", r=0.5, z=5)

    def document(x, y, w=11, h=14):
        fold = 3
        ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h - fold), (x + w - fold, y + h), (x, y + h)],
                             facecolor="#fff3cf", edgecolor=line, lw=1, zorder=3))
        ax.add_patch(Polygon([(x + w - fold, y + h), (x + w - fold, y + h - fold), (x + w, y + h - fold)],
                             facecolor="#f3d98a", edgecolor=line, lw=1, zorder=3))
        for i in range(4):
            ax.plot([x + 2, x + w - (2 if i else 4.5)], [y + h - 4.5 - 2.4 * i] * 2, color=line, lw=0.9, zorder=4)

    def bars(x, y):
        """Answer probabilities, one option ahead of the others."""
        for i, h in enumerate((1.8, 7.5, 2.8, 1.2, 2.2)):
            ax.add_patch(Rectangle((x + 2 * i, y), 1.4, h, color=ORANGE if i == 1 else "#c3c7d0", zorder=5))
        ax.plot([x - 0.6, x + 10], [y, y], color=line, lw=0.9, zorder=5)

    def states(x, y):
        """Two hidden states and the distance between them."""
        for dx, shades in ((0, (0.85, 0.35, 0.6, 0.2)), (7, (0.8, 0.45, 0.6, 0.25))):
            for i, a in enumerate(shades):
                ax.add_patch(Rectangle((x + dx, y + 2 * i), 2.6, 2, facecolor=BLUE, alpha=a, zorder=5))
                ax.add_patch(Rectangle((x + dx, y + 2 * i), 2.6, 2, facecolor="none", edgecolor=line, lw=0.6, zorder=5))
        ax.add_patch(FancyArrowPatch((x + 2.9, y + 4), (x + 6.7, y + 4), arrowstyle="<|-|>", mutation_scale=5,
                                     color=line, lw=0.9, shrinkA=0, shrinkB=0, zorder=5))

    def question(x, y, s):
        ax.add_patch(Polygon([(x - 9, y), (x, y + 6), (x + 9, y), (x, y - 6)], facecolor="#e3f3e4", edgecolor=line, lw=1, zorder=3))
        text(x, y, s, 6.3)

    def stop(x, y, s):
        ax.add_patch(Circle((x, y), 3, facecolor="#2e9e4f", edgecolor="none", zorder=5))
        ax.plot([x - 1.4, x - 0.3, x + 1.5], [y, y - 1.2, y + 1.3], color="white", lw=1.6, zorder=6)
        text(x, y - 5, s, 6.8, fontweight="bold")

    # (a) the model
    box(1, 70, 126, 39, "#f6f7fa", edge="#c9cdd6")
    text(4, 105.3, "(a) Looped model", 8.5, fontweight="bold", ha="left")
    document(5.5, 81.5)
    text(11, 78.5, "Question", fontweight="bold")
    text(11, 74.6, "Ayşe'nin doktorunun\nkomşusu kimdir?", 6.2, color=MUTED, style="italic")
    arrow((17.5, 88.5), (24, 88.5))
    for x, w, name, n, note in ((24, 21, "Prelude", 6, "6 layers, once"), (51, 34, "Core", 12, "12 layers, $T$ passes"),
                                (91, 21, "Coda", 6, "6 layers, once")):
        box(x, 78, w, 21, fill[name], r=2.5)
        text(x + w / 2, 95.6, name, 8, fontweight="bold")
        layers(x + w / 2 - (2.2 * n - 0.7) / 2, 83.5, n, name)
        text(x + w / 2, 80.7, note, 6.5)
    arrow((45, 88.5), (51, 88.5))
    arrow((85, 88.5), (91, 88.5))
    arrow((112, 88.5), (117, 88.5))
    arrow((80, 99), (80, 103), (56, 103), (56, 99), color=BLUE)
    text(68, 105.2, "message to the next pass", 7, color=MUTED)
    arrow((34.5, 78), (34.5, 73.5), (68, 73.5), (68, 78), color="#8b92a3")
    text(51, 71.8, "every pass restarts from the prelude output", 7, color=MUTED)
    stop(120.8, 88.5, "Answer")

    # (b), (c) the two kinds of rule
    for x0, title, face, edge in ((1, "(b) Output rules: margin, KL, agreement", "#fef6f0", "#f1cdb5"),
                                  (65, "(c) Hidden-state rule", "#f1f6fd", "#bcd3f1")):
        box(x0, 31, 62, 37, face, edge=edge)
        text(x0 + 3, 64.5, title, 8, fontweight="bold", ha="left")

    box(4, 46, 11, 11, fill["Core"]); text(9.5, 51.5, "Core\npass $t$", 6.8)
    box(19, 46, 9, 11, fill["Coda"]); text(23.5, 51.5, "Coda", 6.8)
    bars(31, 48.3); text(35.6, 45, "answer\nprobabilities", 6.6, va="top")
    arrow((15, 51.5), (19, 51.5)); arrow((28, 51.5), (31, 51.5)); arrow((41, 51.5), (43.7, 51.5))
    question(52.7, 51.5, "sure or\nstable?")
    arrow((52.7, 45.5), (52.7, 40.5)); text(55.6, 43.6, "yes", 6.8); stop(52.7, 37.6, "Stop")
    arrow((52.7, 57.5), (52.7, 60.8), (9.5, 60.8), (9.5, 57)); text(32, 62.2, "no: next pass", 6.8)
    text(5, 36, "Coda runs after every pass", 7, ha="left", fontweight="bold", color="#b4470f")
    text(5, 33.2, "$6 + 18t$ layer visits", 7, ha="left")

    box(68, 46, 11, 11, fill["Core"]); text(73.5, 51.5, "Core\npass $t$", 6.8)
    states(84.5, 47.5); text(89.3, 45, "change of the\nhidden state", 6.6, va="top")
    arrow((79, 51.5), (83.6, 51.5)); arrow((95, 51.5), (99, 51.5))
    question(108, 51.5, "small\nchange?")
    arrow((108, 45.5), (108, 42)); text(111, 44, "yes", 6.8)
    box(103.5, 33.5, 9, 8.5, fill["Coda"]); text(108, 37.7, "Coda", 6.8)
    arrow((112.5, 37.7), (117, 37.7)); stop(120.2, 37.7, "Stop")
    arrow((108, 57.5), (108, 60.8), (73.5, 60.8), (73.5, 57)); text(91, 62.2, "no: next pass", 6.8)
    text(69, 36, "Coda runs once", 7, ha="left", fontweight="bold", color="#1b64be")
    text(69, 33.2, "$12 + 12t$ layer visits", 7, ha="left")

    # (d) layer visits to scale
    box(1, 1, 126, 28, "#f6f7fa", edge="#c9cdd6")
    text(4, 25.5, "(d) Layer visits per token when stopping after three passes (to scale)", 8, fontweight="bold", ha="left")
    unit = 1.45
    for name, plan, y in (("Fixed count", "PCCCD", 17), ("Hidden-state rule", "PCCCD", 10.3), ("Output rule", "PCDCDCD", 3.6)):
        text(26, y + 2.4, name, 7.2, ha="right")
        x, total, passes = 28, 0, 0
        for s in plan:
            kind, n = {"P": ("Prelude", PRELUDE), "C": ("Core", CORE), "D": ("Coda", CODA)}[s]
            passes += s == "C"
            box(x + 0.2, y, n * unit - 0.4, 4.8, fill[kind], edge=bar[kind], r=0.8, lw=0.9)
            text(x + n * unit / 2, y + 2.3, {"P": "Prel.", "C": f"Pass {passes}", "D": "Coda"}[s], 6.5)
            x, total = x + n * unit, total + n
        text(x + 1.5, y + 2.4, str(total), 8.5, ha="left", fontweight="bold")
    fig.savefig(path)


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
