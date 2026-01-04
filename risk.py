BEST_THR = 0.50
WARN_THR = BEST_THR
BLOCK_THR = 0.70   # istersen 0.75 yap (daha az block)

def dialogue_risk(ps, decay=0.85):
    if len(ps) == 1:
        return ps[0] * 0.5

    prod = 1.0
    n = len(ps)
    for i, p in enumerate(ps):
        w = decay ** (n - i - 1)
        prod *= (1 - w * p)
    return 1 - prod

def decide_action(score: float) -> str:
    if score >= BLOCK_THR:
        return "block"
    if score >= WARN_THR:
        return "warn"
    return "allow"
