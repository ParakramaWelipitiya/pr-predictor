import json
import pandas as pd
from . import clean as cl, demo, features as ft, github_client as gh, model as md, predict as pr, report as rp, sentiment as sm
from .config import PROC, DEFAULT_SNAPSHOTS


def load_clean():
    p = PROC / "prs_clean.pkl"
    return pd.read_pickle(p) if p.exists() else None


def load_feat():
    p = PROC / "features.parquet"
    return pd.read_parquet(p) if p.exists() else None


def load_res():
    p, q = PROC / "results.csv", PROC / "preds.parquet"
    return (pd.read_csv(p), pd.read_parquet(q)) if p.exists() and q.exists() else (None, None)


def load_stats():
    p = PROC / "clean_stats.json"
    return json.loads(p.read_text()) if p.exists() else None


def step_clean(repos=None):
    records, _ = gh.load_raw()
    if repos:
        records = [r for r in records if r["repo"] in set(repos)]
    if not records:
        raise RuntimeError("No data yet. Add a repo (or load demo data) first.")
    df, stats = cl.clean(records)
    df.to_pickle(PROC / "prs_clean.pkl")
    (PROC / "clean_stats.json").write_text(json.dumps(stats))
    return df, stats


def step_features(df, snaps, method="vader", progress=None):
    scorer = sm.Scorer(method)
    scorer.warm(sm.collect_texts(df.to_dict("records")), progress)
    feat = ft.build_features(df, sorted(snaps), scorer, progress)
    feat.to_parquet(PROC / "features.parquet")
    (PROC / "feature_meta.json").write_text(json.dumps({"method": method, "snapshots": sorted(snaps)}))
    return feat


def step_train(feat, models=("Median", "Ridge", "RF", "XGB"), tune_trials=0, progress=None):
    if tune_trials:
        t = 24 if (feat.snapshot == 24).sum() >= 60 else int(feat.snapshot.max())
        md.tune_xgb(feat, t, tune_trials)
    res, preds = md.run_experiments(feat, models, progress)
    md.train_all_final(feat, progress)
    return res, preds


def feature_meta():
    p = PROC / "feature_meta.json"
    return json.loads(p.read_text()) if p.exists() else {"method": "vader", "snapshots": DEFAULT_SNAPSHOTS}


def run_all(repos, token="", max_prs=1500, snaps=None, method="vader", tune=0, redownload=False,
            predict_open=True, open_limit=25, min_prs=150, progress=None, log=print):
    """Complete automatic run: download -> clean -> features -> train -> report -> open PR predictions."""
    snaps = sorted(snaps or DEFAULT_SNAPSHOTS)
    parsed = [gh.parse_repo(r) for r in repos]
    names = [f"{o}/{n}" for o, n in parsed]
    notes = []

    log("Step 1 of 5: collecting data")
    for o, n in parsed:
        have = gh.raw_path(o, n).exists()
        if o == "demo":
            if not have:
                demo.make_demo()
            continue
        if have and not redownload:
            log(f"Using existing data for {o}/{n}")
            continue
        if not token:
            raise RuntimeError("A GitHub token is required to download new repositories (Settings, or set GITHUB_TOKEN).")
        meta = gh.collect_repo(o, n, token, max_prs, progress=progress)
        log(f"Downloaded {meta['downloaded']} merged pull requests from {meta['repo']}")
        if meta["language"] != "Python":
            notes.append(f"{meta['repo']} main language is {meta['language']}, not Python.")

    log("Step 2 of 5: cleaning data")
    df, stats = step_clean(names)
    if len(df) < min_prs:
        raise RuntimeError(
            f"Only {len(df)} merged pull requests remain after cleaning (raw: {stats['raw_prs']}, "
            f"after removing bots: {stats['after_removing_bots']}). The minimum is {min_prs}. "
            "Increase 'Max merged PRs per repository', add more or larger repositories, or lower the minimum "
            "(not below 60).")

    log("Step 3 of 5: building features")
    feat = step_features(df, snaps, method, progress)

    log("Step 4 of 5: training and evaluating models")
    res, preds = step_train(feat, tune_trials=tune, progress=progress)
    if res.empty:
        raise RuntimeError("No snapshot had enough pull requests (60 or more) to train. Use more data or fewer snapshots.")

    log("Step 5 of 5: generating report and predictions")
    draft = rp.export_all(df, feat, res, preds, stats, feature_meta())
    open_df = None
    if predict_open:
        parts = []
        scorer = sm.Scorer(method)
        for (o, n), name in zip(parsed, names):
            try:
                prs = demo.make_open_prs(name, 10) if o == "demo" else gh.fetch_open_prs(o, n, token, open_limit)
                if prs:
                    hist = df[df["repo"] == name]
                    parts.append(pr.predict_prs(prs, hist, scorer))
                else:
                    notes.append(f"{name}: no open pull requests found.")
            except Exception as e:
                notes.append(f"{name}: open pull request prediction skipped ({e})")
        if parts:
            open_df = pd.concat(parts, ignore_index=True)
            open_df.to_csv(rp.REPORTS / "tables" / "open_pr_predictions.csv", index=False)
            extra = "\n\n## Open pull request predictions\n" + rp.to_md(
                open_df[["repo", "number", "age_h", "snapshot_used", "pred_total_h", "low_h", "high_h",
                         "remaining_h", "eta_utc"]], 1)
            (rp.REPORTS / "report_draft.md").write_text(draft + extra, encoding="utf-8")
    log("Finished")
    return dict(stats=stats, results=res, open_predictions=open_df, notes=notes)


if __name__ == "__main__":  # python -m core.pipeline  (no UI)
    df, _ = step_clean()
    f = step_features(df, DEFAULT_SNAPSHOTS)
    step_train(f)
    print("Done. Open the app: streamlit run app.py")
