import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from core import (config as C, demo, github_client as gh, model as md, pipeline as pp,
                  plots as pl, predict as pr, report as rp, sentiment as sm)

st.set_page_config(page_title="PR Merge-Time Predictor", layout="wide")

PAGES = ["Start Process", "Data", "Clean and Explore", "Features", "Sentiment",
         "Models", "Explain", "Predict", "Report"]

# ---------------- sidebar ----------------
st.sidebar.title("PR Merge-Time Predictor")
page = st.sidebar.radio("Go to", PAGES, label_visibility="collapsed")
with st.sidebar.expander("Settings", expanded=False):
    token = st.text_input("GitHub token", value=os.environ.get("GITHUB_TOKEN", ""), type="password",
                          help="Needed to download real repos. Not needed for demo data.")
    max_prs = st.number_input("Max merged PRs per repo", 100, 10000, 1500, 100)
    snaps = st.multiselect("Snapshots (hours after PR opened)", [0, 3, 6, 12, 24, 48, 72, 168],
                           default=C.DEFAULT_SNAPSHOTS)
    sent_method = st.selectbox("Sentiment tool", ["vader", "transformer"],
                               help="'transformer' needs: pip install torch transformers")

df_clean, feat = pp.load_clean(), pp.load_feat()
res, preds = pp.load_res()
raw_prs_meta = gh.load_raw()[1]
st.sidebar.markdown("**Status**")
for ok, label in [(bool(raw_prs_meta), "Data downloaded"), (df_clean is not None, "Data cleaned"),
                  (feat is not None, "Features built"), (res is not None, "Models trained")]:
    st.sidebar.write(("[done] " if ok else "[pending] ") + label)


def progress_bar(text="Working..."):
    bar = st.progress(0.0, text=text)
    return lambda f, m: bar.progress(float(min(max(f, 0), 1)), text=m)


def need(obj, msg):
    if obj is None:
        st.info(msg)
        st.stop()


# ---------------- pages ----------------
def render_final():
    draft = C.REPORTS / "report_draft.md"
    if not draft.exists() or res is None:
        st.info("No results yet. Enter repositories and press Start Process.")
        return
    stats = pp.load_stats()
    st.subheader("Final output")
    c = st.columns(5)
    c[0].metric("Repositories", stats["repos"]); c[1].metric("Pull requests used", stats["final_prs"])
    c[2].metric("Median merge time (h)", f"{stats['median_merge_hours']:.1f}")
    c[3].metric("Mean merge time (h)", f"{stats['mean_merge_hours']:.1f}")
    c[4].metric("90th percentile (h)", f"{stats['p90_merge_hours']:.0f}")
    st.markdown("**Best result per snapshot** (lower MAE is better)")
    best = res.sort_values("MAE_h").groupby("snapshot").first().reset_index()[
        ["snapshot", "model", "features", "MAE_h", "MedAE_h", "RMSE_h", "within_24h", "n_test"]]
    st.dataframe(best.round(2), hide_index=True, width="stretch")
    op = C.REPORTS / "tables" / "open_pr_predictions.csv"
    if op.exists():
        st.markdown("**Open pull request predictions**")
        odf = pd.read_csv(op)
        st.dataframe(odf, hide_index=True, width="stretch",
                     column_config={"url": st.column_config.LinkColumn("link")})
        if (odf.status == "open").any():
            st.pyplot(pl.predictions_bar(odf[odf.status == "open"]))
    for name in ["merge_time_hist", "mae_vs_snapshot", "ablation", "pred_vs_actual", "feature_importance", "shap_summary"]:
        f = C.REPORTS / "figures" / f"{name}.png"
        if f.exists():
            st.image(str(f), caption=name.replace("_", " "))
    st.download_button("Download all output files (ZIP)", rp.zip_bytes(), "pr_predictor_output.zip")
    with st.expander("Report draft (Markdown)"):
        st.markdown(draft.read_text(encoding="utf-8"))


def page_overview():
    st.title("Pull Request Merge-Time Predictor")
    st.caption("Enter repositories and press Start Process. The system downloads, cleans, builds features, "
               "trains, evaluates, predicts open pull requests and writes the report. "
               "The other pages in the sidebar run each step separately.")
    txt = st.text_area("Repositories (owner/name or GitHub link, one per line)", height=110,
                       placeholder="psf/requests\nhttps://github.com/pallets/flask")
    c = st.columns(4)
    redownload = c[0].checkbox("Download again if already collected", value=False)
    predict_open = c[1].checkbox("Predict open pull requests at the end", value=True)
    tune = c[2].number_input("XGBoost tuning trials (0 = skip)", 0, 100, 0, 5)
    min_prs = c[3].number_input("Minimum pull requests required", 60, 5000, 150, 10)
    st.caption(f"Current settings: max {int(max_prs)} pull requests per repository, snapshots {snaps}, "
               f"sentiment tool {sent_method}. Change them in Settings (sidebar). "
               "Keep this browser tab open while the process runs. For very long runs use: python cli.py run owner/name")
    if st.button("Start Process", type="primary"):
        repos = [x.strip() for x in txt.splitlines() if x.strip()]
        if not repos:
            st.error("Enter at least one repository.")
        elif not snaps:
            st.error("Select at least one snapshot in Settings.")
        else:
            try:
                with st.status("Process running", expanded=True) as s:
                    cb = progress_bar()
                    out = pp.run_all(repos, token, int(max_prs), snaps, sent_method, int(tune), redownload,
                                     predict_open, min_prs=int(min_prs), progress=cb, log=st.write)
                    for n in out["notes"]:
                        st.warning(n)
                    s.update(label="Process finished", state="complete")
                st.session_state["just_ran"] = True
                st.rerun()
            except Exception as e:
                st.error(f"Process stopped: {e}")
    if st.session_state.pop("just_ran", False):
        st.success("Process finished. Final output is shown below.")
    render_final()
    with st.expander("Test without a GitHub token"):
        st.write("Creates two synthetic repositories. Use them to check that the system works. "
                 "Do not use these numbers in the research report.")
        if st.button("Load demo data"):
            demo.make_demo()
            st.success("Demo data created. Enter demo/alpha-py and press Start Process.")


def page_data():
    st.header("Data collection")
    txt = st.text_area("Add repositories (owner/name or GitHub URL, one per line)",
                       placeholder="django/django\npandas-dev/pandas", height=110)
    if st.button("Download merged PRs", type="primary"):
        if not token:
            st.error("Paste your GitHub token in Settings (sidebar). Or use the demo data on the Start Process page.")
        else:
            cb = progress_bar()
            for line in [x for x in txt.splitlines() if x.strip()]:
                try:
                    o, n = gh.parse_repo(line)
                    meta = gh.collect_repo(o, n, token, int(max_prs), progress=cb)
                    if meta["language"] != "Python":
                        st.warning(f"{meta['repo']} main language is {meta['language']}, not Python.")
                    else:
                        st.success(f"{meta['repo']}: {meta['downloaded']} PRs")
                except Exception as e:
                    st.error(f"{line}: {e}")
            st.rerun()
    st.subheader("Collected repositories")
    if raw_prs_meta:
        st.dataframe(pd.DataFrame(raw_prs_meta), width="stretch")
        r = st.selectbox("Remove a repo", [m["repo"] for m in raw_prs_meta])
        if st.button("Remove selected repo"):
            gh.delete_repo(r)
            st.rerun()
    else:
        st.info("Nothing yet.")
    st.caption("Tip: download 1 small repo first to test, then add the rest. A stopped download resumes next time.")


def page_clean():
    st.header("Clean and explore")
    if st.button("Clean data", type="primary", disabled=not raw_prs_meta):
        pp.step_clean()
        st.rerun()
    need(df_clean, "Download data first, then click 'Clean data'.")
    s = pp.load_stats()
    c = st.columns(5)
    c[0].metric("Raw PRs", s["raw_prs"]); c[1].metric("Final PRs", s["final_prs"])
    c[2].metric("Median hours", f"{s['median_merge_hours']:.1f}")
    c[3].metric("Mean hours", f"{s['mean_merge_hours']:.1f}"); c[4].metric("90th pct hours", f"{s['p90_merge_hours']:.0f}")
    st.write(pd.DataFrame({"step": ["Raw", "After removing bots", "After removing zero/negative time"],
                           "PRs": [s["raw_prs"], s["after_removing_bots"], s["after_removing_zero_or_negative_time"]]}))
    st.pyplot(pl.hist_merge(df_clean)); st.pyplot(pl.repo_counts(df_clean))
    show = df_clean[["repo", "number", "title", "author_login", "created", "merged", "merge_hours",
                     "additions", "deletions", "changedFiles"]]
    st.dataframe(show.head(500), width="stretch")
    st.download_button("Download cleaned table (CSV)", show.to_csv(index=False), "clean_prs.csv")


def page_features():
    st.header("Features (Objective 1)")
    info = pd.DataFrame(C.FEATURE_INFO, columns=["feature", "category", "available_at", "meaning"])
    st.subheader("Feature table: when does each feature become available?")
    st.dataframe(info, width="stretch", hide_index=True)
    st.download_button("Download feature table (CSV)", info.to_csv(index=False), "feature_table.csv")
    st.info("Leakage rule: at snapshot T, a feature may only use events with timestamp ≤ opened_time + T hours. "
            "Author history and repo history use only PRs merged BEFORE this PR was opened. "
            "A PR is used at snapshot T only if it was still open at T.")
    if st.button("Build features", type="primary", disabled=df_clean is None):
        if not snaps:
            st.error("Choose at least one snapshot in Settings.")
        else:
            pp.step_features(df_clean, snaps, sent_method, progress_bar())
            st.rerun()
    need(feat, "Clean the data first, then click 'Build features'.")
    st.write(feat.groupby("snapshot").size().rename("PRs usable").to_frame().T)
    t = st.selectbox("Preview snapshot", sorted(feat.snapshot.unique()))
    st.dataframe(feat[feat.snapshot == t].head(300), width="stretch")
    st.pyplot(pl.corr_heatmap(feat[feat.snapshot == t], C.TECH + C.SOCIO + C.NLP if t > 0 else C.TECH + C.SOCIO))
    st.download_button("Download features (CSV)", feat.to_csv(index=False), "features.csv")


def page_sentiment():
    st.header("Sentiment tools (Objective 2)")
    need(df_clean, "Clean the data first.")
    st.write("Compare sentiment tools against your own labels. Papers [17], [18] say general tools can be weak on software text, so check it.")
    recs = df_clean.to_dict("records")
    texts = sorted({sm.clean_text(t) for t in sm.collect_texts(recs)} - {""})
    st.write(f"{len(texts)} distinct human comments found.")
    n = st.number_input("Sample size", 50, 1000, 300, 50)
    if st.button("Create labeling sample"):
        smp = pd.Series(texts).sample(min(int(n), len(texts)), random_state=1).reset_index(drop=True)
        st.session_state["sample"] = pd.DataFrame({"text": smp, "label": ""})
    if "sample" in st.session_state:
        st.download_button("Download sample CSV", st.session_state["sample"].to_csv(index=False), "sample_comments.csv")
        st.caption("Open it, fill the 'label' column with positive / neutral / negative, save, then upload below.")
    up = st.file_uploader("Upload your labeled CSV", type="csv")
    if up:
        from sklearn.metrics import accuracy_score, f1_score, classification_report
        lab = pd.read_csv(up).dropna(subset=["label"])
        lab["label"] = lab["label"].str.strip().str.lower()
        rows = []
        for m in ["vader", "transformer"]:
            try:
                sc = sm.Scorer(m)
                pred = [sm.label(sc.score(t) or 0.0, m) for t in lab["text"]]
                sc.save()
                rows.append(dict(tool=m, accuracy=accuracy_score(lab["label"], pred),
                                 macro_F1=f1_score(lab["label"], pred, average="macro")))
                with st.expander(f"Details: {m}"):
                    st.dataframe(pd.DataFrame(classification_report(lab["label"], pred, output_dict=True,
                                                                    zero_division=0)).T)
            except RuntimeError as e:
                st.warning(f"{m}: {e}")
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.success("Use the best tool in Settings to Sentiment tool, then rebuild features.")


def page_models():
    st.header("Models and evaluation (Objective 3)")
    need(feat, "Build features first.")
    c = st.columns(3)
    models = c[0].multiselect("Models", ["Median", "Ridge", "RF", "XGB"], default=["Median", "Ridge", "RF", "XGB"])
    trials = c[1].number_input("Tune XGBoost (Optuna trials, 0 = skip)", 0, 100, 0, 5)
    if c[2].button("Train and evaluate", type="primary"):
        pp.step_train(feat, models, int(trials), progress_bar())
        st.rerun()
    need(res, "Click 'Train & evaluate'.")
    st.caption("Split is by TIME (older to train, newest 15% to test). Test PRs differ per snapshot (only PRs still open), so compare snapshots with care.")
    st.subheader("All results")
    st.dataframe(res.round(2), width="stretch")
    a, b = st.columns(2)
    metric = st.radio("Metric", ["MAE_h", "MedAE_h", "RMSE_h", "within_24h"], horizontal=True)
    avail = sorted(res.model.unique())
    mm = st.selectbox("Model for charts", [m for m in avail if m != "Median"] or avail, index=0)
    a.pyplot(pl.mae_vs_snapshot(res, mm, metric)); b.pyplot(pl.ablation_bar(res, mm, metric))
    t = st.selectbox("Snapshot for details", sorted(res.snapshot.unique()), index=min(2, res.snapshot.nunique() - 1))
    a, b = st.columns(2)
    a.pyplot(pl.model_compare(res, t, metric if metric != "within_24h" else "MAE_h"))
    if "Tech+Socio+NLP" in set(res[res.snapshot == t].features):
        b.pyplot(pl.pred_vs_actual(preds, t, mm))
    st.subheader("Does NLP help? (Wilcoxon signed-rank test on per-PR errors)")
    r = md.wilcoxon_test(preds, t, mm, "Tech+Socio", "Tech+Socio+NLP")
    if r:
        st.write(f"n={r['n']}  |  median error without NLP: {r['median_error_1']:.2f}h  |  with NLP: {r['median_error_2']:.2f}h  |  p-value: {r['p_value']:.4f}")
        st.caption("p < 0.05 means the difference is unlikely by chance. No difference is still a valid finding.")
    else:
        st.info("Not available for this snapshot.")
    st.subheader("Does it work on unseen repos? (leave-one-repo-out)")
    if st.button("Run leave-one-repo-out"):
        out = md.leave_one_repo_out(feat, int(t))
        st.dataframe(out.round(2)) if len(out) else st.info("Need 2+ repos with enough PRs.")


def page_explain():
    st.header("Explain the model")
    need(res, "Train models first.")
    snaps_av = pr.available_snapshots()
    t = st.selectbox("Snapshot", snaps_av, index=min(2, len(snaps_av) - 1))
    b = md.load_bundle(t)
    d = feat[feat.snapshot == t]
    a, c = st.columns(2)
    a.pyplot(pl.importance_bar(b))
    if c.button("Compute SHAP plot"):
        c.pyplot(pl.shap_fig(b, md.X(d, b["cols"])))
    st.caption("SHAP shows which features push the predicted merge time up (right) or down (left).")


def page_predict():
    st.header("Predict merge time")
    need(res, "Train models first.")
    repos = [m["repo"] for m in raw_prs_meta]
    c = st.columns([3, 1, 1])
    repo = c[0].text_input("Repo (owner/name)", value=repos[0] if repos else "")
    snap = c[1].selectbox("Snapshot", ["auto"] + pr.available_snapshots())
    use_now = c[2].checkbox("Use data up to now", help="Experimental: uses newest events, not only up to the snapshot hour.")
    scorer = sm.Scorer(pp.feature_meta()["method"])
    mode = st.radio("What to predict", ["Open PRs (about to merge)", "One PR by number"], horizontal=True)
    prs = None
    if mode.startswith("Open"):
        limit = st.slider("How many open PRs", 5, 60, 25)
        if st.button("Fetch open PRs and predict", type="primary"):
            try:
                o, n = gh.parse_repo(repo)
                if o == "demo":
                    prs = demo.make_open_prs(repo, 12)
                else:
                    need(token or None, "Paste your GitHub token in Settings.")
                    prs = gh.fetch_open_prs(o, n, token, limit)
            except Exception as e:
                st.error(str(e))
    else:
        num = st.number_input("PR number", 1, 10_000_000, 1)
        if st.button("Predict this PR", type="primary"):
            try:
                o, n = gh.parse_repo(repo)
                need(token or None, "Paste your GitHub token in Settings.")
                prs = [gh.fetch_pr(o, n, num, token)]
            except Exception as e:
                st.error(str(e))
    if prs is not None:
        if not prs:
            st.info("No open PRs found.")
        else:
            hist = df_clean[df_clean.repo == repo] if repo in set(df_clean.repo) else df_clean
            out = pr.predict_prs(prs, hist, scorer, snap, use_now)
            st.dataframe(out, width="stretch", hide_index=True,
                         column_config={"url": st.column_config.LinkColumn("link")})
            op = out[out.status == "open"]
            if len(op):
                st.pyplot(pl.predictions_bar(op))
            st.download_button("Download predictions (CSV)", out.to_csv(index=False), "predictions.csv")
            if (out.status == "merged").any():
                st.caption("Merged PR: the model uses the chosen snapshot only, then compares to the real time.")
    st.caption("Low/High = 80% range from validation errors. Remaining = predicted total − current age (0 means 'overdue / soon').")


def page_report():
    st.header("Report package")
    need(res, "Train models first.")
    if st.button("Generate tables, figures and draft", type="primary"):
        md_text = rp.export_all(df_clean, feat, res, preds, pp.load_stats(), pp.feature_meta())
        st.session_state["draft"] = md_text
    if "draft" in st.session_state:
        st.download_button("Download everything (ZIP)", rp.zip_bytes(), "pr_predictor_report_files.zip")
        for f in sorted((C.REPORTS / "figures").glob("*.png")):
            st.image(str(f), caption=f.stem)
        st.markdown(st.session_state["draft"])


{"Start Process": page_overview, "Data": page_data, "Clean and Explore": page_clean,
 "Features": page_features, "Sentiment": page_sentiment, "Models": page_models,
 "Explain": page_explain, "Predict": page_predict, "Report": page_report}[page]()
