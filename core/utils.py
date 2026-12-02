import numpy as np
import pandas as pd

BOT_NAMES = {"dependabot", "pre-commit-ci", "github-actions", "codecov", "codecov-commenter",
             "renovate", "sonarcloud", "netlify", "vercel", "coveralls", "stale", "ghost-bot"}


def is_bot(a):
    """a = {'login':..., '__typename':...} from GitHub. Deleted users (None) are treated as humans."""
    if not a:
        return False
    login = (a.get("login") or "").lower()
    return (a.get("__typename") == "Bot" or login.endswith("[bot]") or login.endswith("-bot")
            or login in BOT_NAMES)


def np_time(ts):
    return pd.Timestamp(ts).tz_convert("UTC").tz_localize(None).to_datetime64()
