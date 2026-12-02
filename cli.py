"""Run the whole pipeline from the terminal (no browser).

Examples (run inside the pr-predictor folder, venv active):
  python cli.py demo
  python cli.py collect django/django pandas-dev/pandas --max-prs 1500
  python cli.py clean
  python cli.py features --snapshots 0 6 24 72 --sentiment vader
  python cli.py train --tune 20
  python cli.py predict django/django --limit 20
  python cli.py report
  python cli.py all            (clean -> features -> train -> report)
  python cli.py run django/django pandas-dev/pandas     (complete run: everything, final output)
"""
import argparse, os, sys
from core import demo, github_client as gh, pipeline as pp, predict as pr, report as rp, sentiment as sm
from core.config import DEFAULT_SNAPSHOTS, REPORTS


def token_or_exit():
    t = os.environ.get("GITHUB_TOKEN")
    if not t:
        sys.exit('Set your token first.  PowerShell:  $env:GITHUB_TOKEN="your_token"   |  Mac/Linux:  export GITHUB_TOKEN="your_token"')
    return t


def log(frac, msg):
    print(f"  [{frac*100:3.0f}%] {msg}", end="\r", flush=True)


def do_clean():
    df, s = pp.step_clean()
    print(f"Cleaned: {s['raw_prs']} -> {s['final_prs']} PRs, {s['repos']} repos, median {s['median_merge_hours']:.1f}h")


def do_features(snaps, method):
    pp.step_features(pp.load_clean(), snaps, method, log)
    print("\nFeatures saved to data/processed/features.parquet")


def do_train(tune):
    res, _ = pp.step_train(pp.load_feat(), tune_trials=tune, progress=log)
    print("\n", res[res.model != "Median"].sort_values(["snapshot", "MAE_h"]).round(2)
          [["snapshot", "model", "features", "MAE_h", "MedAE_h", "within_24h", "n_test"]].to_string(index=False))


def do_report():
    res, preds = pp.load_res()
    rp.export_all(pp.load_clean(), pp.load_feat(), res, preds, pp.load_stats(), pp.feature_meta())
    print(f"Report files written to {REPORTS}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    c = sub.add_parser("collect"); c.add_argument("repos", nargs="+"); c.add_argument("--max-prs", type=int, default=1500)
    sub.add_parser("clean")
    f = sub.add_parser("features"); f.add_argument("--snapshots", type=int, nargs="+", default=DEFAULT_SNAPSHOTS)
    f.add_argument("--sentiment", choices=["vader", "transformer"], default="vader")
    t = sub.add_parser("train"); t.add_argument("--tune", type=int, default=0)
    p = sub.add_parser("predict"); p.add_argument("repo"); p.add_argument("--limit", type=int, default=25)
    p.add_argument("--snapshot", default="auto")
    sub.add_parser("report")
    a = sub.add_parser("all"); a.add_argument("--snapshots", type=int, nargs="+", default=DEFAULT_SNAPSHOTS)
    a.add_argument("--sentiment", choices=["vader", "transformer"], default="vader")
    a.add_argument("--tune", type=int, default=0)
    r = sub.add_parser("run", help="complete automatic run for the given repositories")
    r.add_argument("repos", nargs="+"); r.add_argument("--max-prs", type=int, default=1500)
    r.add_argument("--snapshots", type=int, nargs="+", default=DEFAULT_SNAPSHOTS)
    r.add_argument("--sentiment", choices=["vader", "transformer"], default="vader")
    r.add_argument("--tune", type=int, default=0)
    r.add_argument("--min-prs", type=int, default=150); r.add_argument("--redownload", action="store_true"); r.add_argument("--no-predict", action="store_true")
    args = ap.parse_args()

    if args.cmd == "demo":
        demo.make_demo(); print("Demo data created. Next: python cli.py all")
    elif args.cmd == "collect":
        tok = token_or_exit()
        for r in args.repos:
            o, n = gh.parse_repo(r)
            m = gh.collect_repo(o, n, tok, args.max_prs, progress=log)
            print(f"\n{m['repo']}: {m['downloaded']} PRs ({m['language']})")
    elif args.cmd == "clean": do_clean()
    elif args.cmd == "features": do_features(args.snapshots, args.sentiment)
    elif args.cmd == "train": do_train(args.tune)
    elif args.cmd == "predict":
        o, n = gh.parse_repo(args.repo)
        prs = demo.make_open_prs(args.repo, 10) if o == "demo" else gh.fetch_open_prs(o, n, token_or_exit(), args.limit)
        df = pp.load_clean()
        hist = df[df.repo == args.repo] if args.repo in set(df.repo) else df
        out = pr.predict_prs(prs, hist, sm.Scorer(pp.feature_meta()["method"]), args.snapshot)
        out.to_csv("predictions.csv", index=False)
        print(out[["number", "title", "age_h", "pred_total_h", "low_h", "high_h", "remaining_h", "eta_utc"]].to_string(index=False))
        print("Saved predictions.csv")
    elif args.cmd == "report": do_report()
    elif args.cmd == "run":
        out = pp.run_all(args.repos, os.environ.get("GITHUB_TOKEN", ""), args.max_prs, args.snapshots,
                         args.sentiment, args.tune, args.redownload, not args.no_predict,
                         min_prs=args.min_prs, progress=log, log=lambda m: print("\n" + m))
        s = out["stats"]
        print(f"\nDataset: {s['final_prs']} pull requests, {s['repos']} repositories, median {s['median_merge_hours']:.1f} h")
        best = out["results"].sort_values("MAE_h").groupby("snapshot").first().reset_index()
        print(best[["snapshot", "model", "features", "MAE_h", "MedAE_h", "within_24h"]].round(2).to_string(index=False))
        if out["open_predictions"] is not None:
            print("\nOpen pull requests:")
            print(out["open_predictions"][["repo", "number", "age_h", "pred_total_h", "remaining_h", "eta_utc"]].to_string(index=False))
        for n in out["notes"]:
            print("Note:", n)
        print(f"\nAll output files: {REPORTS}")
    elif args.cmd == "all":
        do_clean(); do_features(args.snapshots, args.sentiment); do_train(args.tune); do_report()


if __name__ == "__main__":
    main()
