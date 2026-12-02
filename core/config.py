from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW, PROC, MODELS, REPORTS = (DATA / d for d in ("raw", "processed", "models", "reports"))
for _p in (RAW, PROC, MODELS, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)

DEFAULT_SNAPSHOTS = [0, 6, 24, 72]  # hours after the PR was opened

# name, category, first available, meaning   (this table is your Objective 1 result)
FEATURE_INFO = [
    ("additions", "Technical", "T0", "Lines added (final value, small approximation at T0)"),
    ("deletions", "Technical", "T0", "Lines deleted (final value, small approximation at T0)"),
    ("changed_files", "Technical", "T0", "Number of files changed (final value)"),
    ("title_len", "Technical", "T0", "Characters in PR title"),
    ("body_len", "Technical", "T0", "Characters in PR description"),
    ("n_commits", "Technical", "T0", "Commits made up to the snapshot"),
    ("created_hour", "Technical", "T0", "Hour of day the PR was opened (UTC)"),
    ("created_weekday", "Technical", "T0", "Day of week the PR was opened (0=Mon)"),
    ("assoc_member", "Socio-technical", "T0", "Author is member/owner/collaborator"),
    ("author_prior_merged", "Socio-technical", "T0", "Author's merged PRs in this repo BEFORE this PR was opened"),
    ("repo_recent_median_h", "Socio-technical", "T0", "Median merge hours of the last 50 PRs merged BEFORE this PR was opened"),
    ("ci_done", "Socio-technical", "After CI (>0h)", "CI checks finished up to the snapshot"),
    ("ci_fail", "Socio-technical", "After CI (>0h)", "CI checks failed up to the snapshot"),
    ("n_reviews", "Socio-technical", "After first review", "Reviews by other people up to the snapshot"),
    ("n_reviewers", "Socio-technical", "After first review", "Distinct reviewers up to the snapshot"),
    ("n_changes_requested", "Socio-technical", "After first review", "'Changes requested' reviews"),
    ("n_approvals", "Socio-technical", "After first review", "Approving reviews"),
    ("n_comments", "Socio-technical", "After first review", "Human discussion comments"),
    ("n_inline_comments", "Socio-technical", "After first review", "Inline code review comments"),
    ("has_response", "Socio-technical", "After first review", "1 if someone else already responded"),
    ("first_response_h", "Socio-technical", "After first review", "Hours until first response by someone else"),
    ("sent_mean", "NLP", "After first review", "Mean sentiment of comments so far"),
    ("sent_min", "NLP", "After first review", "Most negative comment so far"),
    ("sent_max", "NLP", "After first review", "Most positive comment so far"),
    ("sent_neg_count", "NLP", "After first review", "Number of negative comments so far"),
]


def _cols(cat):
    return [n for n, c, _, _ in FEATURE_INFO if c == cat]


TECH, SOCIO, NLP = _cols("Technical"), _cols("Socio-technical"), _cols("NLP")
