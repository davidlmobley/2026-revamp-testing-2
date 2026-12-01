"""Fit a 4-parameter logistic (Hill) model to dose-response data.

Usage: python fit_ic50.py [data.csv] [--free-bottom]
By default the bottom plateau is fixed at 0%; --free-bottom fits it.
"""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

args = [a for a in sys.argv[1:] if not a.startswith("--")]
FIX_BOTTOM = "--free-bottom" not in sys.argv  # default: bottom fixed at 0
data_file = args[0] if args else "ic50_compound_A.csv"
df = pd.read_csv(data_file)
x = df["concentration_uM"].to_numpy()
y = df["percent_activity"].to_numpy()


def four_pl(c, bottom, top, log_ic50, hill):
    """Activity falls from top to bottom as concentration c rises."""
    return bottom + (top - bottom) / (1 + 10 ** (hill * (np.log10(c) - log_ic50)))


if FIX_BOTTOM:
    def model(c, top, log_ic50, hill):
        return four_pl(c, 0.0, top, log_ic50, hill)
    p0 = [y.max(), np.log10(np.median(x)), 1.0]
    p, cov = curve_fit(model, x, y, p0=p0, maxfev=10000)
    popt = np.concatenate([[0.0], p])
    perr = np.concatenate([[np.nan], np.sqrt(np.diag(cov))])
else:
    p0 = [y.min(), y.max(), np.log10(np.median(x)), 1.0]
    popt, pcov = curve_fit(four_pl, x, y, p0=p0, maxfev=10000)
    perr = np.sqrt(np.diag(pcov))
n_free = 3 if FIX_BOTTOM else 4
dof = len(x) - n_free
t = stats.t.ppf(0.975, dof)

resid = y - four_pl(x, *popt)
ss_res = np.sum(resid ** 2)
r2 = 1 - ss_res / np.sum((y - y.mean()) ** 2)
rmse = np.sqrt(ss_res / dof)

bottom, top, log_ic50, hill = popt
rows = [
    ("bottom", bottom, perr[0], bottom - t * perr[0], bottom + t * perr[0], "% (fixed)" if FIX_BOTTOM else "%"),
    ("top", top, perr[1], top - t * perr[1], top + t * perr[1], "%"),
    ("log10_IC50", log_ic50, perr[2], log_ic50 - t * perr[2], log_ic50 + t * perr[2], "log10(uM)"),
    ("IC50", 10 ** log_ic50, np.nan, 10 ** (log_ic50 - t * perr[2]), 10 ** (log_ic50 + t * perr[2]), "uM"),
    ("hill_slope", hill, perr[3], hill - t * perr[3], hill + t * perr[3], ""),
    ("R2", r2, np.nan, np.nan, np.nan, ""),
    ("RMSE", rmse, np.nan, np.nan, np.nan, "%"),
    ("n_points", len(x), np.nan, np.nan, np.nan, ""),
]
res = pd.DataFrame(rows, columns=["parameter", "value", "std_error", "ci95_low", "ci95_high", "units"])
res.to_csv("results.csv", index=False, float_format="%.6g")
print(res.to_string(index=False))

# Plot
fig, ax = plt.subplots(figsize=(6, 4.5))
g = df.groupby("concentration_uM")["percent_activity"]
mean, sd = g.mean(), g.std()
ax.scatter(x, y, s=14, color="0.6", alpha=0.7, label="Replicates", zorder=2)
ax.errorbar(mean.index, mean, yerr=sd, fmt="o", color="#1f4e79", ms=6,
            capsize=3, label="Mean ± SD", zorder=3)
xf = np.logspace(np.log10(x.min()) - 0.3, np.log10(x.max()) + 0.3, 300)
ax.plot(xf, four_pl(xf, *popt), color="#c0392b", lw=2, label="4PL fit (bottom = 0)" if FIX_BOTTOM else "4PL fit", zorder=1)
ic50 = 10 ** log_ic50
ax.axvline(ic50, color="#c0392b", ls=":", lw=1)
ax.set_xscale("log")
ax.set_xlabel("Concentration (µM)")
ax.set_ylabel("Activity (%)")
ax.set_title("Compound A dose-response")
ax.text(0.97, 0.97,
        f"IC$_{{50}}$ = {ic50:.3f} µM\n95% CI [{10**(log_ic50 - t*perr[2]):.3f}, {10**(log_ic50 + t*perr[2]):.3f}]\n"
        f"Hill = {hill:.2f} ± {perr[3]:.2f}\n$R^2$ = {r2:.4f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="round", fc="white", ec="0.8"))
ax.legend(loc="lower left", fontsize=9, frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figure1.png", dpi=300)
