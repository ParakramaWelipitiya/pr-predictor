import json, re, time
from datetime import datetime, timezone
import requests
from .config import RAW

API = "https://api.github.com/graphql"

PR_FIELDS = """
number title body createdAt mergedAt closedAt isDraft url
additions deletions changedFiles authorAssociation
author{login __typename}
commitList: commits(first:100){totalCount nodes{commit{committedDate}}}
lastCommit: commits(last:1){nodes{commit{statusCheckRollup{state
  contexts(first:50){nodes{__typename
    ... on CheckRun{completedAt conclusion}
    ... on StatusContext{createdAt state}}}}}}}
reviews(first:50){nodes{createdAt state body author{login __typename}
  comments(first:20){nodes{createdAt body author{login __typename}}}}}
comments(first:50){nodes{createdAt body author{login __typename}}}
"""


def parse_repo(text):
    t = text.strip().rstrip("/")
    t = re.sub(r"^https?://(www\.)?github\.com/", "", t)
    t = re.sub(r"\.git$", "", t)
    parts = t.split("/")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Cannot read repo from '{text}'. Use owner/name or a GitHub URL.")
    return parts[0], parts[1]


def _post(query, variables, token):
    headers = {"Authorization": f"Bearer {token}"}
    for attempt in range(6):
        try:
            r = requests.post(API, headers=headers, timeout=90,
                              json={"query": query, "variables": variables})
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code == 401:
            raise RuntimeError("GitHub says the token is wrong (401). Check your token.")
        if r.status_code in (403, 502, 503, 504):
            time.sleep(20 * (attempt + 1))
            continue
        data = r.json()
        if data.get("data") is None:
            msg = str(data.get("errors"))
            if "Could not resolve" in msg:
                raise RuntimeError("Repository or PR not found.")
            time.sleep(60 if "RATE_LIMITED" in msg else 10 * (attempt + 1))
            continue
        return data["data"]
    raise RuntimeError("GitHub API failed after several retries. Try again later or lower page size.")


def raw_path(owner, name):
    return RAW / f"{owner}__{name}.json"


def collect_repo(owner, name, token, max_prs=1500, page_size=20, progress=None):
    q = """query($owner:String!,$name:String!,$cursor:String,$n:Int!){
      repository(owner:$owner,name:$name){
        primaryLanguage{name}
        pullRequests(states:MERGED,first:$n,after:$cursor,orderBy:{field:CREATED_AT,direction:DESC}){
          totalCount pageInfo{hasNextPage endCursor} nodes{""" + PR_FIELDS + """}}}}"""
    partial = RAW / f"{owner}__{name}.partial.json"
    prs, cursor, lang, total = [], None, None, None
    if partial.exists():
        st = json.loads(partial.read_text())
        prs, cursor = st["prs"], st["cursor"]
    pages = 0
    try:
        while len(prs) < max_prs:
            d = _post(q, {"owner": owner, "name": name, "cursor": cursor, "n": page_size}, token)
            repo = d["repository"]
            lang = (repo.get("primaryLanguage") or {}).get("name")
            conn = repo["pullRequests"]
            total = conn["totalCount"]
            for n in conn["nodes"]:
                if n:
                    n["repo"] = f"{owner}/{name}"
                    prs.append(n)
            pages += 1
            if progress:
                progress(min(1.0, len(prs) / max_prs), f"{owner}/{name}: {len(prs)} PRs downloaded")
            if not conn["pageInfo"]["hasNextPage"]:
                break
            cursor = conn["pageInfo"]["endCursor"]
            if pages % 10 == 0:
                partial.write_text(json.dumps({"cursor": cursor, "prs": prs}))
            time.sleep(0.5)
    except Exception:
        partial.write_text(json.dumps({"cursor": cursor, "prs": prs}))  # resume next time
        raise
    prs = prs[:max_prs]
    meta = {"repo": f"{owner}/{name}", "language": lang, "total_merged_on_github": total,
            "downloaded": len(prs), "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    raw_path(owner, name).write_text(json.dumps({"meta": meta, "prs": prs}))
    partial.unlink(missing_ok=True)
    return meta


def fetch_open_prs(owner, name, token, limit=40):
    q = """query($owner:String!,$name:String!,$cursor:String,$n:Int!){
      repository(owner:$owner,name:$name){
        pullRequests(states:OPEN,first:$n,after:$cursor,orderBy:{field:CREATED_AT,direction:DESC}){
          pageInfo{hasNextPage endCursor} nodes{""" + PR_FIELDS + """}}}}"""
    out, cursor = [], None
    while len(out) < limit:
        d = _post(q, {"owner": owner, "name": name, "cursor": cursor, "n": min(20, limit)}, token)
        conn = d["repository"]["pullRequests"]
        for n in conn["nodes"]:
            if n and not n.get("isDraft"):
                n["repo"] = f"{owner}/{name}"
                out.append(n)
        if not conn["pageInfo"]["hasNextPage"]:
            break
        cursor = conn["pageInfo"]["endCursor"]
    return out[:limit]


def fetch_pr(owner, name, number, token):
    q = """query($owner:String!,$name:String!,$num:Int!){
      repository(owner:$owner,name:$name){pullRequest(number:$num){""" + PR_FIELDS + """}}}"""
    d = _post(q, {"owner": owner, "name": name, "num": int(number)}, token)
    pr = d["repository"]["pullRequest"]
    pr["repo"] = f"{owner}/{name}"
    return pr


def load_raw():
    prs, metas = [], []
    for f in sorted(RAW.glob("*.json")):
        if f.name.endswith(".partial.json"):
            continue
        d = json.loads(f.read_text())
        prs += d["prs"]
        metas.append(d["meta"])
    return prs, metas


def delete_repo(full_name):
    owner, name = full_name.split("/")
    raw_path(owner, name).unlink(missing_ok=True)
