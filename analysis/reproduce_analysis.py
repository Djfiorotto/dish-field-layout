"""Reproduce the performance indicators, statistical tests, tables and figures of
Section 5 of the paper from the saved results of the 440 executions.

Usage (from the repository root or any folder):
    python analysis/reproduce_analysis.py

Requires: numpy, pandas, scipy, matplotlib, openpyxl.
Outputs are written to analysis/tables and analysis/figures.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "metaheuristics"
TABLES = ROOT / "analysis" / "tables"
FIGURES = ROOT / "analysis" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

INSTANCES = ["Inst2_15", "Inst3_30", "Inst4_50", "Inst5_100", "Inst6_20", "Inst7_30",
             "Inst8_40", "Inst10_60", "Inst11_70", "Inst12_80", "Inst13_100"]
# Final non-dominated candidates: NSGA-II final population, SPEA2 external archive
SHEET = {"NSGA-II": "objetives", "SPEA2": "arch_objetives"}
RUNS = range(1, 21)
METRICS = ["HV", "IGD", "EPS", "SP", "DELTA", "NND"]
SENSE = {"HV": 1, "NND": 1, "IGD": -1, "EPS": -1, "SP": -1, "DELTA": -1}  # +1: higher is better
HV_REF = np.array([1.1, 1.1])


def pareto_front_min(F):
    """Non-dominated points of a bi-objective minimization set, sorted by the first objective."""
    F = np.asarray(F, float).reshape(-1, 2)
    F = F[np.isfinite(F).all(1)]
    if len(F) == 0:
        return np.empty((0, 2))
    F = np.unique(F, axis=0)
    F = F[np.lexsort((F[:, 1], F[:, 0]))]
    keep, best = [], np.inf
    for i, (_, y) in enumerate(F):
        if y < best:
            keep.append(i)
            best = y
    return F[keep]


def hypervolume(F):
    """Normalized hypervolume with reference point (1.1, 1.1), divided by 1.21."""
    prev, area = HV_REF[1], 0.0
    for x, y in pareto_front_min(F):
        if x <= HV_REF[0] and y < prev:
            area += (HV_REF[0] - x) * (prev - y)
            prev = y
    return area / np.prod(HV_REF)


def dist(A, B):
    return np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)


def indicators(A, ref):
    A = pareto_front_min(A)
    n = len(A)
    v = {"NND": n, "HV": hypervolume(A), "IGD": dist(ref, A).min(1).mean(),
         "EPS": np.max(np.min(np.max(A[:, None, :] - ref[None, :, :], axis=2), axis=0)),
         "SP": np.nan, "DELTA": np.nan}
    if n >= 2:
        D = dist(A, A)
        np.fill_diagonal(D, np.inf)
        v["SP"] = np.std(D.min(1), ddof=1)
        first = np.linalg.norm(A[0] - ref[0])
        last = np.linalg.norm(A[-1] - ref[-1])
        gaps = np.linalg.norm(np.diff(A, axis=0), axis=1)
        den = first + last + gaps.sum()
        if den > 0:
            v["DELTA"] = (first + last + np.abs(gaps - gaps.mean()).sum()) / den
    return v


def load_fronts():
    fronts, times = {}, []
    for alg, sheet in SHEET.items():
        for inst in INSTANCES:
            for k in RUNS:
                f = RESULTS / alg / inst / f"run_{k:02d}.xlsx"
                raw = pd.read_excel(f, sheet_name=sheet)
                if raw.shape[1] > 2 and str(raw.columns[0]).lower().startswith("unnamed"):
                    raw = raw.iloc[:, 1:]
                fronts[(inst, alg, k)] = pareto_front_min(raw.apply(pd.to_numeric, errors="coerce").to_numpy())
                t = pd.read_excel(f, sheet_name="start_time")
                td = dict(zip(t.iloc[:, 0], t.iloc[:, 1]))
                times.append({"instance": inst, "algorithm": alg, "run": k,
                              "time_s": td["time_total"], "seed": td["semilla"]})
    return fronts, pd.DataFrame(times)


def evaluate(fronts):
    rows, refs = [], {}
    for inst in INSTANCES:
        keys = [k for k in fronts if k[0] == inst]
        U = np.vstack([fronts[k] for k in keys])
        lo, hi = U.min(0), U.max(0)
        sc = np.where(hi - lo == 0, 1, hi - lo)
        ref = pareto_front_min((U - lo) / sc)
        refs[inst] = (ref, lo, sc)
        for k in keys:
            rows.append({"instance": inst, "algorithm": k[1], "run": k[2],
                         **indicators((fronts[k] - lo) / sc, ref)})
    return pd.DataFrame(rows), refs


def tests(run):
    rows = []
    for inst in INSTANCES:
        for m in METRICS:
            a = run[(run.instance == inst) & (run.algorithm == "NSGA-II")][m].dropna().to_numpy() * SENSE[m]
            b = run[(run.instance == inst) & (run.algorithm == "SPEA2")][m].dropna().to_numpy() * SENSE[m]
            r = stats.mannwhitneyu(np.round(a, 12), np.round(b, 12), alternative="two-sided", method="asymptotic")
            rows.append({"instance": inst, "metric": m, "U": r.statistic, "p": r.pvalue,
                         "cliff_delta": 2 * r.statistic / (len(a) * len(b)) - 1})  # > 0 favors NSGA-II
    T = pd.DataFrame(rows)
    p = T.p.to_numpy()
    o = np.argsort(p, kind="stable")
    adj = np.empty_like(p)
    adj[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[o]))
    T["p_holm"] = adj
    T["favored"] = np.where(T.p_holm < 0.05, np.where(T.cliff_delta > 0, "NSGA-II", "SPEA2"), "")
    med = run.groupby(["instance", "algorithm"])[METRICS].median().unstack("algorithm")
    W = []
    for m in METRICS:
        x = med[(m, "NSGA-II")].to_numpy() * SENSE[m]
        y = med[(m, "SPEA2")].to_numpy() * SENSE[m]
        w = stats.wilcoxon(x, y, alternative="two-sided")
        W.append({"metric": m, "W": w.statistic, "p": w.pvalue})
    return T, pd.DataFrame(W)


def figures(fronts, run, T):
    col = {"NSGA-II": "#1F5FBF", "SPEA2": "#D9822B"}
    mk = {"NSGA-II": "o", "SPEA2": "^"}
    # Pooled fronts
    fig, axs = plt.subplots(4, 3, figsize=(7.2, 8.6))
    for k, (ax, inst) in enumerate(zip(axs.flat, INSTANCES)):
        for a in col:
            P = pareto_front_min(np.vstack([fronts[(inst, a, r)] for r in RUNS]))
            ax.plot(P[:, 0], P[:, 1], marker=mk[a], ms=3.5, lw=0.8, color=col[a], label=a,
                    mfc="white" if a == "SPEA2" else col[a])
        ax.set_title(inst, loc="left", fontsize=9)
        ax.margins(0.06)
        if k % 3 == 0:
            ax.set_ylabel("Shading proxy $z_2$")
        if k >= 7:
            ax.set_xlabel("Field radius $z_1$ (m)")
    axs.flat[11].axis("off")
    h, l = axs.flat[0].get_legend_handles_labels()
    axs.flat[11].legend(h, [x + " (union of 20 runs)" for x in l], loc="center", frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "pooled_fronts.png", dpi=400)
    plt.close(fig)
    # Box plots
    lab = {"HV": "Normalized hypervolume", "IGD": "IGD", "EPS": "Additive $\\epsilon$",
           "SP": "Spacing", "DELTA": "Spread $\\Delta$", "NND": "Non-dominated points"}
    sig = set(zip(T[T.p_holm < 0.05].instance, T[T.p_holm < 0.05].metric))
    short = [i.replace("Inst", "I") for i in INSTANCES]
    fig, axs = plt.subplots(3, 2, figsize=(7.2, 8.2))
    for ax, m in zip(axs.flat, METRICS):
        allv = []
        for j, a in enumerate(col):
            data = [run[(run.instance == i) & (run.algorithm == a)][m].dropna().to_numpy() for i in INSTANCES]
            allv += list(np.concatenate(data))
            pos = np.arange(len(INSTANCES)) + (-0.2 if j == 0 else 0.2)
            bp = ax.boxplot(data, positions=pos, widths=0.34, patch_artist=True, showfliers=False,
                            medianprops=dict(color="black", lw=1))
            for b in bp["boxes"]:
                b.set_facecolor(col[a])
                b.set_alpha(0.55)
        lo, hi = min(allv), max(allv)
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.14 * (hi - lo))
        for k, i in enumerate(INSTANCES):
            if (i, m) in sig:
                ax.text(k, hi + 0.04 * (hi - lo), "*", ha="center", va="bottom")
        ax.set_xticks(range(len(INSTANCES)))
        ax.set_xticklabels(short, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel(lab[m])
    fig.legend(handles=[Patch(facecolor=col[a], alpha=0.55, label=a) for a in col],
               loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIGURES / "indicator_boxplots.png", dpi=400)
    plt.close(fig)


def main():
    fronts, times = load_fronts()
    run, refs = evaluate(fronts)
    T, W = tests(run)
    run.to_csv(TABLES / "run_level_indicators.csv", index=False)
    run.groupby(["instance", "algorithm"])[METRICS].agg(["mean", "std", "median"]).to_csv(TABLES / "descriptive_statistics.csv")
    T.to_csv(TABLES / "mann_whitney_tests.csv", index=False)
    W.to_csv(TABLES / "wilcoxon_across_instances.csv", index=False)
    times.to_csv(TABLES / "run_times.csv", index=False)
    pd.DataFrame([{"instance": i, "reference_points": len(refs[i][0])} for i in INSTANCES]).to_csv(
        TABLES / "reference_front_sizes.csv", index=False)
    figures(fronts, run, T)
    print("Significant comparisons (Holm-adjusted p < 0.05):")
    print(T[T.p_holm < 0.05][["instance", "metric", "p_holm", "cliff_delta", "favored"]].to_string(index=False))


if __name__ == "__main__":
    main()
