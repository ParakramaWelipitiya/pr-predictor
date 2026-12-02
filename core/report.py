import io, zipfile
import pandas as pd
from . import plots as pl
from .config import REPORTS, FEATURE_INFO, MODELS
import matplotlib.pyplot as plt


def to_md(df, nd=2):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.{nd}f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


def export_all(df, feat, res, preds, stats, meta):
    (REPORTS / "figures").mkdir(exist_ok=True)
    (REPORTS / "tables").mkdir(exist_ok=True)
    ft = pd.DataFrame(FEATURE_INFO, columns=["feature", "category", "available_at", "meaning"])
    ft.to_csv(REPORTS / "tables" / "feature_table.csv", index=False)
    per_repo = df.groupby("repo").agg(prs=("number", "count"), median_h=("merge_hours", "median"),
                                      p90_h=("merge_hours", lambda s: s.quantile(.9))).reset_index()
    per_repo.to_csv(REPORTS / "tables" / "dataset_per_repo.csv", index=False)
    res.to_csv(REPORTS / "tables" / "results_all.csv", index=False)

    figs = {"merge_time_hist": pl.hist_merge(df), "repo_counts": pl.repo_counts(df),
            "mae_vs_snapshot": pl.mae_vs_snapshot(res), "ablation": pl.ablation_bar(res)}
    t_mid = int(res.snapshot.max()) if 24 not in set(res.snapshot) else 24
    figs["pred_vs_actual"] = pl.pred_vs_actual(preds, t_mid)
    figs["model_compare"] = pl.model_compare(res, t_mid)
    try:
        from .model import load_bundle, final_cols, X
        b = load_bundle(t_mid)
        d = feat[feat.snapshot == t_mid]
        figs["feature_importance"] = pl.importance_bar(b)
        figs["shap_summary"] = pl.shap_fig(b, X(d, b["cols"]))
    except Exception:
        pass
    for k, f in figs.items():
        f.savefig(REPORTS / "figures" / f"{k}.png", bbox_inches="tight", dpi=200)
        plt.close(f)

    x = res[res.model == "XGB"].pivot(index="snapshot", columns="features", values="MAE_h").reset_index()
    findings = []
    if {"Tech+Socio", "Tech+Socio+NLP"} <= set(x.columns):
        for _, r in x.dropna().iterrows():
            d = (r["Tech+Socio"] - r["Tech+Socio+NLP"]) / r["Tech+Socio"] * 100
            findings.append(f"- At {int(r['snapshot'])}h, adding NLP sentiment changed MAE by {d:+.1f}% "
                            f"({r['Tech+Socio']:.1f}h -> {r['Tech+Socio+NLP']:.1f}h).")
    best = res.sort_values("MAE_h").groupby("snapshot").first().reset_index()[
        ["snapshot", "model", "features", "MAE_h", "MedAE_h", "RMSE_h", "within_24h"]]
    md = f"""# Results draft (auto-generated - rewrite in your own words)

## Dataset
- Repositories: {stats['repos']}  |  Merged PRs after cleaning: {stats['final_prs']} (raw {stats['raw_prs']})
- Bots removed: {stats['raw_prs'] - stats['after_removing_bots']}  |  Zero/negative time removed: {stats['after_removing_bots'] - stats['after_removing_zero_or_negative_time']}
- Period: {stats['date_from']} to {stats['date_to']}
- Merge time: median {stats['median_merge_hours']:.1f}h, mean {stats['mean_merge_hours']:.1f}h, 90th percentile {stats['p90_merge_hours']:.1f}h
- Sentiment tool: {meta.get('method')}  |  Snapshots (h): {meta.get('snapshots')}

{to_md(per_repo, 1)}

## Feature table (Objective 1)
{to_md(ft)}

## Best result per snapshot (Objective 3)
{to_md(best)}

## Ablation: does NLP help? (Objective 2)
{chr(10).join(findings) if findings else '- Not enough data for ablation.'}

## Notes for threats to validity
- The test PRs differ per snapshot (only PRs still open at that time), so compare snapshots with care.
- Only merged PRs are used. Additions/deletions/files are final values (approximation at early snapshots).
- Python repositories only. Sentiment tools can make mistakes on software text.

## All results
{to_md(res.round(2))}
"""
    (REPORTS / "report_draft.md").write_text(md, encoding="utf-8")
    return md


def zip_bytes():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in REPORTS.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(REPORTS))
    return buf.getvalue()
