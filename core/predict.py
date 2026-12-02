import joblib
import numpy as np
import pandas as pd
from . import features as ft
from .config import MODELS


def available_snapshots():
    return sorted(int(p.stem.split("_t")[1]) for p in MODELS.glob("final_t*.joblib"))


def predict_prs(prs, hist_df, scorer, snapshot="auto", use_now=False):
    snaps = available_snapshots()
    if not snaps:
        raise RuntimeError("No trained models yet. Go to the Models page and train first.")
    bundles = {t: joblib.load(MODELS / f"final_t{t}.joblib") for t in snaps}
    hist = ft.History(hist_df)
    now = pd.Timestamp.now(tz="UTC")
    rows = []
    for pr in prs:
        p = ft.prep(pr, hist)
        actual = p["merge_hours"]
        merged = not np.isnan(actual)
        age = actual if merged else (now - p["created"]).total_seconds() / 3600
        if snapshot == "auto":
            t = snaps[0] if merged else max([s for s in snaps if s <= age], default=snaps[0])
        else:
            t = int(snapshot)
        b = bundles[t]
        f = ft.snapshot_features(p, t, scorer, cutoff=now if (use_now and not merged) else None)
        Xr = pd.DataFrame([f])[b["cols"]].astype(float)
        pl = float(b["model"].predict(Xr)[0])
        total = float(np.expm1(pl))
        rows.append(dict(
            repo=pr["repo"], number=pr["number"], title=p["title"], author=p["author"], url=p["url"],
            status="merged" if merged else "open", age_h=round(age, 1), snapshot_used=t,
            pred_total_h=round(total, 1),
            low_h=round(float(np.expm1(pl + b["q_lo"])), 1), high_h=round(float(np.expm1(pl + b["q_hi"])), 1),
            remaining_h=None if merged else round(max(0.0, total - age), 1),
            eta_utc=None if merged else (p["created"] + pd.Timedelta(hours=total)).strftime("%Y-%m-%d %H:%M"),
            actual_h=round(actual, 1) if merged else None,
            abs_error_h=round(abs(total - actual), 1) if merged else None))
    return pd.DataFrame(rows)
