"""Solve the three models, print the key results and save the figures."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dsge import nk_spread, rbc, soe_copper  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})
BLUE, RED, GREEN, GREY = "#1f4e79", "#c0392b", "#2e7d32", "#555555"


def panel(ax, series, title, ylabel="% dev. from s.s."):
    for y, label, color, style in series:
        ax.plot(np.arange(len(y)), y, style, color=color, lw=1.8, label=label)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title(title)
    ax.set_xlabel("Quarters")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel(ylabel)
    if len(series) > 1:
        ax.legend(frameon=False)


def rbc_figure():
    p = rbc.RBCParams()
    sol = rbc.solve(p)
    print("RBC — transition matrix M (E X' = M X, X = (a, k, c)):")
    print(np.round(rbc.transition_matrix(p), 4))
    print("eigenvalues:", np.round(sol.eigenvalues.real, 4),
          f"| unstable roots = {sol.n_unstable}, jump variables = 1 -> unique saddle path")
    print(f"policy:  c = {sol.F[0, 0]:.4f} a + {sol.F[0, 1]:.4f} k")
    print(f"capital: k' = {sol.P[1, 0]:.4f} a + {sol.P[1, 1]:.4f} k\n")

    r = rbc.irf(p, shock=1.0, horizon=60)
    fig, ax = plt.subplots(2, 2, figsize=(9, 6))
    panel(ax[0, 0], [(r["a"], "TFP", GREY, "-")], "TFP shock (+1%, ρ = 0.979)")
    panel(ax[0, 1], [(r["y"], "Output", BLUE, "-"), (r["c"], "Consumption", GREEN, "-")], "Output and consumption")
    panel(ax[1, 0], [(r["i"], "Investment", RED, "-")], "Investment")
    panel(ax[1, 1], [(r["n"], "Hours", BLUE, "-"), (r["k"], "Capital", GREY, "--")], "Hours and capital")
    fig.suptitle("RBC model: responses to a 1% TFP shock (Blanchard–Kahn solution)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "rbc_tfp_irf.png")
    plt.close(fig)


def soe_figures():
    p = soe_copper.SOEParams()
    sol = soe_copper.solve(p)
    print("Copper SOE — consumption policy:",
          f"c = {sol.F[0, 1]:.3f} p + {sol.F[0, 0]:.3f} a + {sol.F[0, 2]:.3f} b,",
          f"NFA root = {sol.P[2, 2]:.4f}")
    rows = [("Domestic employment N_Y", "nY"), ("Mining employment N_X", "nX"),
            ("Domestic output Y", "y"), ("Copper output X", "x"), ("Wage w", "w"),
            ("Consumption C", "c"), ("GDP, current prices", "gdp"), ("GDP, constant prices", "gdp_real")]
    cu = soe_copper.irf(p, "copper", 10.0)
    tf = soe_copper.irf(p, "tfp", 1.0)
    print(f"{'Impact response':28s}{'Copper +10%':>12s}{'TFP +1%':>10s}")
    for label, key in rows:
        print(f"{label:28s}{cu[key][0]:12.2f}{tf[key][0]:10.2f}")
    print(f"{'Current account (% GDP)':28s}{cu['ca'][0]:12.2f}{tf['ca'][0]:10.2f}\n")

    for name, r, title, shock_label in [
        ("soe_copper_irf.png", cu, "+10% copper-price shock (ρ = 0.9)", "Copper price p"),
        ("soe_tfp_irf.png", tf, "+1% domestic TFP shock (ρ = 0.9)", "Domestic TFP A"),
    ]:
        fig, ax = plt.subplots(2, 3, figsize=(11, 6))
        panel(ax[0, 0], [(r["p"] if "copper" in name else r["a"], shock_label, GREY, "-")], shock_label + " (shock)")
        panel(ax[0, 1], [(r["c"], "C", GREEN, "-")], "Consumption C")
        panel(ax[0, 2], [(r["ca"], "CA", BLUE, "-")], "Current account", "% of s.s. GDP")
        panel(ax[1, 0], [(r["y"], "Y", BLUE, "-")], "Domestic output Y")
        panel(ax[1, 1], [(r["x"], "X", RED, "-")], "Copper output X")
        panel(ax[1, 2], [(r["nY"], "N_Y (domestic)", BLUE, "-"), (r["nX"], "N_X (mining)", RED, "--")], "Sectoral labor")
        fig.suptitle(f"Copper-exporting small open economy: {title}", fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIG / name)
        plt.close(fig)


def nk_figure():
    p = nk_spread.NKParams()
    sol = nk_spread.solve(p)
    print("NK with credit spread — eigenvalues (modulus):", np.round(np.abs(sol.eigenvalues), 3),
          f"| determinacy condition = {nk_spread.determinacy_condition(p):.3f} > 0")
    print(f"policy per unit of spread: x = {sol.F[0, 0]:.3f} s, pi = {sol.F[1, 0]:.3f} s")
    r = nk_spread.irf(p, horizon=20)
    print("quarter    s       x      pi       i       r      r^b")
    for h in (0, 1, 2, 4, 8, 12):
        print(f"{h:5d} " + " ".join(f"{r[k][h]:7.3f}" for k in ("s", "x", "pi", "i", "r", "rb")))

    fig, ax = plt.subplots(2, 2, figsize=(9, 6))
    pp = "percentage points"
    panel(ax[0, 0], [(r["x"], "x", BLUE, "-")], "Output gap x", pp)
    panel(ax[0, 1], [(r["pi"], "π", RED, "-")], "Inflation π", pp)
    panel(ax[1, 0], [(r["i"], "Policy rate i", BLUE, "-"), (-r["s"], "−spread", GREY, ":")], "Nominal policy rate i", pp)
    panel(ax[1, 1], [(r["r"], "Policy real rate r", GREEN, "-"), (r["rb"], "Borrowing rate r + s", RED, "--")], "Real rates", pp)
    fig.suptitle("New Keynesian model: +25 bp credit-spread shock (ρ = 0.9)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "nk_spread_irf.png")
    plt.close(fig)


if __name__ == "__main__":
    rbc_figure()
    soe_figures()
    nk_figure()
    print(f"\nFigures saved in {FIG}")
