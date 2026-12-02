import json
from datetime import datetime, timedelta, timezone
import numpy as np
from .config import RAW

POS = ["Looks good to me, thanks!", "Great work, LGTM", "Nice improvement, thank you", "Awesome, this is clean"]
NEG = ["This is wrong and breaks the tests", "I don't like this approach, please redo it",
       "Unfortunately this fails again", "This is confusing and bad design"]
NEU = ["Can you add a test for this?", "Please rebase on main", "Could you explain this change?",
       "Updated the docstring"]


def _iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _user(rng, prefix="rev", n=8):
    return {"login": f"{prefix}{int(rng.integers(1, n))}", "__typename": "User"}


def _pr(i, repo, rng, created, open_age=None):
    adds = int(rng.lognormal(4.5, 1.3)); dels = int(rng.lognormal(3.3, 1.3))
    files = max(1, int(rng.lognormal(1.4, .8)))
    n_rev = int(rng.poisson(1.2 + (adds > 300)))
    neg = rng.random() < 0.3
    hours = float(np.exp(1.6 + 0.3 * np.log1p(adds + dels) + 0.15 * np.log1p(files)
                         + 0.5 * neg + 0.25 * n_rev + rng.normal(0, .8)))
    if open_age is not None:
        hours = max(hours, open_age + 1)
    merged = created + timedelta(hours=hours)
    now_limit = created + timedelta(hours=open_age) if open_age is not None else None
    first = created + timedelta(hours=hours * float(rng.uniform(.05, .5)))
    reviews = []
    for k in range(n_rev):
        ts = first + timedelta(hours=hours * 0.15 * k)
        if ts >= merged or (now_limit and ts > now_limit):
            break
        last = k == n_rev - 1
        pool = NEG if (neg and k == 0) else POS if last else NEU
        state = "APPROVED" if last else "CHANGES_REQUESTED" if (neg and k == 0) else "COMMENTED"
        reviews.append({"createdAt": _iso(ts), "state": state, "body": str(rng.choice(pool)),
                        "author": _user(rng),
                        "comments": {"nodes": [{"createdAt": _iso(ts), "body": str(rng.choice(pool)),
                                                "author": _user(rng)}]}})
    ci_nodes = [{"__typename": "CheckRun",
                 "completedAt": _iso(created + timedelta(hours=float(rng.uniform(.2, 1)))),
                 "conclusion": "FAILURE" if rng.random() < .2 else "SUCCESS"} for _ in range(3)]
    comments = [{"createdAt": _iso(created + timedelta(hours=hours * .3)), "body": str(rng.choice(NEU)),
                 "author": _user(rng)}] if rng.random() < .5 and (not now_limit or
                 created + timedelta(hours=hours * .3) <= now_limit) else []
    return {"number": i, "title": f"Fix issue {i}", "body": "Demo PR " * int(rng.integers(1, 30)),
            "createdAt": _iso(created), "mergedAt": None if open_age is not None else _iso(merged),
            "closedAt": None, "isDraft": False, "url": f"https://github.com/{repo}/pull/{i}",
            "additions": adds, "deletions": dels, "changedFiles": files,
            "authorAssociation": str(rng.choice(["MEMBER", "CONTRIBUTOR", "NONE"])),
            "author": _user(rng, "author", 15),
            "commitList": {"totalCount": 2, "nodes": [{"commit": {"committedDate": _iso(created - timedelta(hours=1))}}]},
            "lastCommit": {"nodes": [{"commit": {"statusCheckRollup": {"state": "SUCCESS", "contexts": {"nodes": ci_nodes}}}}]},
            "reviews": {"nodes": reviews}, "comments": {"nodes": comments}, "repo": repo}


def make_demo(n_per_repo=450, seed=1):
    rng = np.random.default_rng(seed)
    end = datetime.now(timezone.utc) - timedelta(days=10)
    metas = []
    for repo in ("demo/alpha-py", "demo/beta-py"):
        prs = [_pr(i + 1, repo, rng, end - timedelta(hours=float(rng.uniform(0, 24 * 700)))) for i in range(n_per_repo)]
        meta = {"repo": repo, "language": "Python", "total_merged_on_github": n_per_repo,
                "downloaded": n_per_repo, "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        o, n = repo.split("/")
        (RAW / f"{o}__{n}.json").write_text(json.dumps({"meta": meta, "prs": prs}))
        metas.append(meta)
    return metas


def make_open_prs(repo, n=10, seed=7):
    rng = np.random.default_rng(seed)
    now = datetime.now(timezone.utc)
    out = []
    for k in range(n):
        age = float(rng.uniform(1, 150))
        out.append(_pr(9000 + k, repo, rng, now - timedelta(hours=age), open_age=age))
    return out
