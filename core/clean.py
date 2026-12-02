import numpy as np
import pandas as pd
from .utils import is_bot


def clean(records):
    df = pd.DataFrame(records)
    stats = {"raw_prs": len(df)}
    df = df.drop_duplicates(subset=["repo", "number"])
    df["created"] = pd.to_datetime(df["createdAt"], utc=True)
    df["merged"] = pd.to_datetime(df["mergedAt"], utc=True)
    df = df[df["merged"].notna()]
    df["merge_hours"] = (df["merged"] - df["created"]).dt.total_seconds() / 3600
    df["author_login"] = df["author"].apply(lambda a: (a or {}).get("login") or "ghost")
    df["author_bot"] = df["author"].apply(is_bot)
    df = df[~df["author_bot"]]
    stats["after_removing_bots"] = len(df)
    df = df[df["merge_hours"] > 0]
    stats["after_removing_zero_or_negative_time"] = len(df)
    df["y"] = np.log1p(df["merge_hours"])
    df = df.sort_values("created").reset_index(drop=True)
    stats["final_prs"] = len(df)
    stats["repos"] = int(df["repo"].nunique())
    stats["median_merge_hours"] = float(df["merge_hours"].median())
    stats["mean_merge_hours"] = float(df["merge_hours"].mean())
    stats["p90_merge_hours"] = float(df["merge_hours"].quantile(0.9))
    stats["date_from"] = str(df["created"].min().date())
    stats["date_to"] = str(df["created"].max().date())
    return df, stats
