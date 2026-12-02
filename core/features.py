import numpy as np
import pandas as pd
from .utils import is_bot, np_time

FAIL = {"FAILURE", "TIMED_OUT", "CANCELLED", "ACTION_REQUIRED", "STARTUP_FAILURE"}
MEMBER = {"MEMBER", "OWNER", "COLLABORATOR"}


class History:
    """Past information only. Every query is 'what was known BEFORE time t'."""

    def __init__(self, df):
        self.repo = {}
        self.author = {}
        for repo, g in df.groupby("repo"):
            g = g.sort_values("merged")
            self.repo[repo] = (g["merged"].dt.tz_convert("UTC").dt.tz_localize(None).values,
                               g["merge_hours"].values)
        for (repo, a), g in df.groupby(["repo", "author_login"]):
            self.author[(repo, a)] = np.sort(g["merged"].dt.tz_convert("UTC").dt.tz_localize(None).values)

    def author_prior(self, repo, author, t):
        times = self.author.get((repo, author))
        return 0 if times is None else int(np.searchsorted(times, np_time(t), side="left"))

    def repo_recent_median(self, repo, t, k=50):
        if repo not in self.repo:
            return np.nan
        times, hrs = self.repo[repo]
        i = int(np.searchsorted(times, np_time(t), side="left"))
        return float(np.median(hrs[max(0, i - k):i])) if i > 0 else np.nan


def prep(pr, hist):
    """Parse one PR once: all events with their timestamps."""
    author = (pr.get("author") or {}).get("login") or "ghost"
    created = pd.Timestamp(pr["createdAt"])
    merged = pd.Timestamp(pr["mergedAt"]) if pr.get("mergedAt") else None
    mh = (merged - created).total_seconds() / 3600 if merged is not None else np.nan
    repo = pr["repo"]

    commits = [pd.Timestamp(c["commit"]["committedDate"])
               for c in (pr.get("commitList") or {}).get("nodes", []) if c and c.get("commit")]
    ci = []
    try:
        roll = pr["lastCommit"]["nodes"][0]["commit"]["statusCheckRollup"] or {}
        for c in (roll.get("contexts") or {}).get("nodes", []):
            if not c:
                continue
            if c.get("__typename") == "CheckRun" and c.get("completedAt"):
                ci.append((pd.Timestamp(c["completedAt"]), c.get("conclusion") in FAIL))
            elif c.get("__typename") == "StatusContext" and c.get("createdAt"):
                ci.append((pd.Timestamp(c["createdAt"]), c.get("state") in ("FAILURE", "ERROR")))
    except (KeyError, IndexError, TypeError):
        pass

    reviews, comments, inline = [], [], []
    for r in (pr.get("reviews") or {}).get("nodes", []):
        if not r:
            continue
        rts = pd.Timestamp(r["createdAt"])
        ra = r.get("author")
        if not is_bot(ra) and (ra or {}).get("login") != author:
            reviews.append((rts, r.get("state"), (ra or {}).get("login") or "ghost", r.get("body") or ""))
        for c in (r.get("comments") or {}).get("nodes", []):
            if c and not is_bot(c.get("author")):
                inline.append((max(rts, pd.Timestamp(c["createdAt"])),
                               (c.get("author") or {}).get("login") or "ghost", c.get("body") or ""))
    for c in (pr.get("comments") or {}).get("nodes", []):
        if c and not is_bot(c.get("author")):
            comments.append((pd.Timestamp(c["createdAt"]),
                             (c.get("author") or {}).get("login") or "ghost", c.get("body") or ""))

    static = dict(
        repo=repo, number=pr["number"], created=created, merge_hours=mh,
        y=float(np.log1p(mh)) if mh == mh else np.nan,
        additions=pr.get("additions") or 0, deletions=pr.get("deletions") or 0,
        changed_files=pr.get("changedFiles") or 0,
        title_len=len(pr.get("title") or ""), body_len=len(pr.get("body") or ""),
        created_hour=created.hour, created_weekday=created.weekday(),
        assoc_member=int(pr.get("authorAssociation") in MEMBER),
        author_prior_merged=hist.author_prior(repo, author, created),
        repo_recent_median_h=hist.repo_recent_median(repo, created),
    )
    return dict(static=static, created=created, author=author, commits=commits, ci=ci,
                reviews=reviews, comments=comments, inline=inline, merge_hours=mh,
                title=pr.get("title"), url=pr.get("url"))


def snapshot_features(p, t, scorer, cutoff=None):
    """Features using ONLY data with timestamp <= cutoff (cutoff = created + t hours by default)."""
    if cutoff is None:
        cutoff = p["created"] + pd.Timedelta(hours=t)
    f = dict(p["static"])
    f["snapshot"] = t
    f["n_commits"] = max(1, sum(c <= cutoff for c in p["commits"]))
    done = [fail for ts, fail in p["ci"] if ts <= cutoff] if t > 0 else []
    f["ci_done"], f["ci_fail"] = len(done), int(sum(done))
    rv = [r for r in p["reviews"] if r[0] <= cutoff]
    cm = [c for c in p["comments"] if c[0] <= cutoff]
    il = [c for c in p["inline"] if c[0] <= cutoff]
    f["n_reviews"] = len(rv)
    f["n_reviewers"] = len({r[2] for r in rv})
    f["n_changes_requested"] = sum(r[1] == "CHANGES_REQUESTED" for r in rv)
    f["n_approvals"] = sum(r[1] == "APPROVED" for r in rv)
    f["n_comments"], f["n_inline_comments"] = len(cm), len(il)
    others = [r[0] for r in rv] + [c[0] for c in cm + il if c[1] != p["author"]]
    first = min(others) if others else None
    f["has_response"] = int(first is not None)
    f["first_response_h"] = (first - p["created"]).total_seconds() / 3600 if first is not None else np.nan
    texts = [r[3] for r in rv if r[3]] + [c[2] for c in cm + il if c[2]]
    sc = [s for s in (scorer.score(x) for x in texts) if s is not None]
    f["sent_mean"] = float(np.mean(sc)) if sc else np.nan
    f["sent_min"] = float(np.min(sc)) if sc else np.nan
    f["sent_max"] = float(np.max(sc)) if sc else np.nan
    f["sent_neg_count"] = int(sum(s < -0.05 for s in sc))
    return f


def build_features(df, snapshots, scorer, progress=None):
    hist = History(df)
    recs = df.to_dict("records")
    rows = []
    for i, rec in enumerate(recs):
        p = prep(rec, hist)
        for t in snapshots:
            if p["merge_hours"] > t:  # PR must still be open at the snapshot
                rows.append(snapshot_features(p, t, scorer))
        if progress and i % 50 == 0:
            progress(i / len(recs), f"Building features: {i}/{len(recs)} PRs")
    return pd.DataFrame(rows)
