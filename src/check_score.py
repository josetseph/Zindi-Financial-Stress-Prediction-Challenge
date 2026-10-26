def score(logloss, auc):
    """Zindi's leaderboard score, worked out from our 4 uploads (Stage 1.2). Higher is better."""
    return 0.6 + 0.4 * auc - 1.0084 * logloss



print(score(0.242759467, 0.912824981))   # should print about 0.7203
