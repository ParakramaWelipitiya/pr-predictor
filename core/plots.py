import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 110})


def hist_merge(df):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    h = df["merge_hours"]
    ax[0].hist(h.clip(upper=h.quantile(0.99)), bins=50, color="#4c78a8")
    ax[0].set(title="Merge time in hours (clipped at 99%)", xlabel="hours", ylabel="PRs")
    ax[1].hist(np.log1p(h), bins=50, color="#f58518")
    ax[1].set(title="log(1 + hours)  - the training target", xlabel="log1p(hours)")
    fig.tight_layout()
    return fig


def repo_counts(df):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    c = df["repo"].value_counts()
    ax[0].barh(c.index[::-1], c.values[::-1], color="#4c78a8")
    ax[0].set(title="PRs per repo", xlabel="PRs")
    m = df.groupby("repo")["merge_hours"].median().reindex(c.index)
    ax[1].barh(m.index[::-1], m.values[::-1], color="#54a24b")
    ax[1].set(title="Median merge time per repo", xlabel="hours")
    fig.tight_layout()
    return fig


def mae_vs_snapshot(res, model="XGB", metric="MAE_h"):
    fig, ax = plt.subplots(figsize=(7, 4))
    for g, gg in res[res.model == model].groupby("features"):
        ax.plot(gg.snapshot, gg[metric], marker="o", label=g)
    b = res[res.model == "Median"]
    if len(b):
        ax.plot(b.snapshot, b[metric], "k--", marker="x", label="Median baseline")
    ax.set(xlabel="Snapshot (hours after PR opened)", ylabel=metric, title=f"{metric} by snapshot ({model})")
    ax.legend()
    fig.tight_layout()
    return fig


def model_compare(res, t, metric="MAE_h"):
    r = res[res.snapshot == t]
    best = r.sort_values(metric).groupby("model").first().sort_values(metric)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(best.index, best[metric], color="#4c78a8")
    ax.set(title=f"Model comparison at {t}h ({metric}, best feature set)", ylabel=metric)
    fig.tight_layout()
    return fig


def ablation_bar(res, model="XGB", metric="MAE_h"):
    r = res[res.model == model].pivot(index="snapshot", columns="features", values=metric)
    fig, ax = plt.subplots(figsize=(7, 4))
    r.plot(kind="bar", ax=ax, rot=0)
    ax.set(title=f"Ablation: feature groups ({model})", xlabel="Snapshot (h)", ylabel=metric)
    fig.tight_layout()
    return fig


def pred_vs_actual(preds, t, model="XGB", group="Tech+Socio+NLP"):
    d = preds[(preds.snapshot == t) & (preds.model == model) & (preds.features == group)]
    fig, ax = plt.subplots(figsize=(5.2, 5))
    y, p = np.expm1(d["y"]), np.expm1(d["pred"])
    ax.scatter(y, p, s=10, alpha=0.5)
    lim = [max(1, min(y.min(), p.min())), max(y.max(), p.max())]
    ax.plot(lim, lim, "r--")
    ax.set(xscale="log", yscale="log", xlabel="Actual hours", ylabel="Predicted hours",
           title=f"Predicted vs actual ({model}, {t}h, {group})")
    fig.tight_layout()
    return fig


def corr_heatmap(feat, cols):
    c = feat[cols].astype(float).corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(c, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cols)), cols, fontsize=7)
    ax.grid(False)
    fig.colorbar(im)
    ax.set_title("Feature correlation")
    fig.tight_layout()
    return fig


def importance_bar(bundle):
    m = bundle["model"]
    imp = getattr(m, "feature_importances_", None)
    fig, ax = plt.subplots(figsize=(6, 5))
    if imp is not None:
        s = pd.Series(imp, index=bundle["cols"]).sort_values()
        ax.barh(s.index, s.values, color="#4c78a8")
        ax.set(title=f"XGBoost feature importance ({bundle['snapshot']}h)")
    fig.tight_layout()
    return fig


def shap_fig(bundle, Xdf, max_rows=800):
    import shap
    Xs = Xdf.sample(min(len(Xdf), max_rows), random_state=1)
    sv = shap.TreeExplainer(bundle["model"]).shap_values(Xs)
    plt.figure(figsize=(8, 6))
    shap.summary_plot(sv, Xs, show=False)
    fig = plt.gcf()
    fig.tight_layout()
    return fig


def predictions_bar(df):
    d = df.sort_values("remaining_h").tail(25)
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(d))))
    lab = [f"#{n}" for n in d["number"]]
    err = [d["pred_total_h"] - d["low_h"], d["high_h"] - d["pred_total_h"]]
    ax.barh(lab, d["remaining_h"], color="#4c78a8")
    ax.set(xlabel="Expected remaining hours until merge", title="Open PRs: expected time to merge")
    fig.tight_layout()
    return fig
