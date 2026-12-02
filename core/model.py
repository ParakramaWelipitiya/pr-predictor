import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import json
import joblib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from .config import MODELS, PROC, TECH, SOCIO, NLP

PARAMS_FILE = MODELS / "xgb_params.json"


def xgb_params():
    base = dict(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
                colsample_bytree=0.8, min_child_weight=3)
    if PARAMS_FILE.exists():
        base.update(json.loads(PARAMS_FILE.read_text()))
    return base


def make_model(name):
    if name == "Ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))
    if name == "RF":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=1))
    if name == "XGB":
        return XGBRegressor(**xgb_params(), random_state=1, n_jobs=-1)
    raise ValueError(name)


def groups_for(t):
    g = {"Tech": TECH, "Tech+Socio": TECH + SOCIO}
    if t > 0:
        g["Tech+Socio+NLP"] = TECH + SOCIO + NLP
    return g


def final_cols(t):
    return TECH + SOCIO + (NLP if t > 0 else [])


def X(d, cols):
    return d[cols].astype(float)


def time_split(d, tr=0.70, va=0.15):
    d = d.sort_values("created")
    n = len(d)
    a, b = int(n * tr), int(n * (tr + va))
    return d.iloc[:a], d.iloc[a:b], d.iloc[b:]


def metrics(y_log, p_log):
    y, p = np.expm1(np.asarray(y_log)), np.expm1(np.asarray(p_log))
    err = np.abs(y - p)
    return dict(MAE_h=float(err.mean()), MedAE_h=float(np.median(err)),
                RMSE_h=float(np.sqrt(np.mean((y - p) ** 2))), R2_log=float(r2_score(y_log, p_log)),
                within_6h=float((err <= 6).mean() * 100), within_24h=float((err <= 24).mean() * 100),
                n_test=int(len(y)))


def run_experiments(feat, models=("Median", "Ridge", "RF", "XGB"), progress=None):
    results, preds = [], []
    snaps = sorted(feat["snapshot"].unique())
    for si, t in enumerate(snaps):
        d = feat[feat["snapshot"] == t]
        if len(d) < 60:
            continue
        tr, va, te = time_split(d)
        trva = pd.concat([tr, va])
        for m in models:
            gs = {"(none)": None} if m == "Median" else groups_for(t)
            for g, cols in gs.items():
                if m == "Median":
                    p = np.full(len(te), trva["y"].median())
                else:
                    mdl = make_model(m)
                    mdl.fit(X(trva, cols), trva["y"])
                    p = mdl.predict(X(te, cols))
                results.append(dict(snapshot=t, model=m, features=g, n_train=len(trva), **metrics(te["y"], p)))
                preds.append(pd.DataFrame(dict(snapshot=t, model=m, features=g, repo=te["repo"].values,
                                               number=te["number"].values, y=te["y"].values, pred=p)))
        if progress:
            progress((si + 1) / len(snaps), f"Training models: snapshot {t}h done")
    res, pr = pd.DataFrame(results), pd.concat(preds, ignore_index=True)
    res.to_csv(PROC / "results.csv", index=False)
    pr.to_parquet(PROC / "preds.parquet")
    return res, pr


def train_final(feat, t, model_name="XGB"):
    d = feat[feat["snapshot"] == t]
    cols = final_cols(t)
    tr, va, te = time_split(d)
    m = make_model(model_name).fit(X(tr, cols), tr["y"])
    resid = va["y"].values - m.predict(X(va, cols))
    q_lo, q_hi = np.quantile(resid, [0.1, 0.9])
    trva = pd.concat([tr, va])
    m = make_model(model_name).fit(X(trva, cols), trva["y"])
    bundle = dict(model=m, cols=cols, q_lo=float(q_lo), q_hi=float(q_hi), snapshot=int(t),
                  n_train=len(trva), model_name=model_name)
    joblib.dump(bundle, MODELS / f"final_t{t}.joblib")
    return bundle


def train_all_final(feat, progress=None):
    for old in MODELS.glob("final_t*.joblib"):
        old.unlink()
    snaps = [int(s) for s in sorted(feat["snapshot"].unique()) if (feat["snapshot"] == s).sum() >= 60]
    for i, t in enumerate(snaps):
        train_final(feat, t)
        if progress:
            progress((i + 1) / len(snaps), f"Saving final model for {t}h snapshot")
    return snaps


def tune_xgb(feat, t, n_trials=25):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    d = feat[feat["snapshot"] == t]
    cols = final_cols(t)
    tr, va, _ = time_split(d)

    def obj(trial):
        p = dict(n_estimators=trial.suggest_int("n_estimators", 200, 800, step=100),
                 learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                 max_depth=trial.suggest_int("max_depth", 3, 8),
                 subsample=trial.suggest_float("subsample", 0.6, 1.0),
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                 min_child_weight=trial.suggest_int("min_child_weight", 1, 10))
        m = XGBRegressor(**p, random_state=1, n_jobs=-1).fit(X(tr, cols), tr["y"])
        return float(np.mean(np.abs(va["y"].values - m.predict(X(va, cols)))))

    study = optuna.create_study(direction="minimize")
    study.optimize(obj, n_trials=n_trials)
    PARAMS_FILE.write_text(json.dumps(study.best_params))
    return study.best_params, study.best_value


def leave_one_repo_out(feat, t, model_name="XGB"):
    d = feat[feat["snapshot"] == t]
    cols = final_cols(t)
    rows = []
    for repo in d["repo"].unique():
        te, tr = d[d["repo"] == repo], d[d["repo"] != repo]
        if len(te) < 20 or len(tr) < 60:
            continue
        m = make_model(model_name).fit(X(tr, cols), tr["y"])
        rows.append(dict(held_out_repo=repo, **metrics(te["y"], m.predict(X(te, cols)))))
    return pd.DataFrame(rows)


def wilcoxon_test(preds, t, model, g1, g2):
    a = preds[(preds.snapshot == t) & (preds.model == model) & (preds.features == g1)]
    b = preds[(preds.snapshot == t) & (preds.model == model) & (preds.features == g2)]
    j = a.merge(b, on=["repo", "number"], suffixes=("_1", "_2"))
    if len(j) < 10:
        return None
    e1 = np.abs(np.expm1(j["y_1"]) - np.expm1(j["pred_1"]))
    e2 = np.abs(np.expm1(j["y_2"]) - np.expm1(j["pred_2"]))
    try:
        stat, p = wilcoxon(e1, e2)
    except ValueError:
        return dict(n=len(j), p_value=1.0, median_error_1=float(e1.median()), median_error_2=float(e2.median()))
    return dict(n=len(j), p_value=float(p), median_error_1=float(e1.median()), median_error_2=float(e2.median()))


def load_bundle(t):
    return joblib.load(MODELS / f"final_t{t}.joblib")
