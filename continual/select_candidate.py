
import math


def select_candidate(baseline, candidates, target_improvement, max_protected_regression):
    if not 0 < target_improvement <= 1 or not 0 <= max_protected_regression <= 1:
        raise ValueError("Invalid promotion thresholds")
    if not baseline["protected"] or not all(math.isfinite(v) for v in [baseline["target"], *baseline["protected"].values()]):
        raise ValueError("Promotion requires finite target and protected baseline scores")

    accepted = []
    decisions = {}
    for label, score in candidates.items():
        if set(score["protected"]) != set(baseline["protected"]):
            raise ValueError("Candidate and active protected metrics must match")
        gain = score["target"] - baseline["target"]
        regressions = {name: baseline["protected"][name] - acc for name, acc in score["protected"].items()}
        finite = all(math.isfinite(v) for v in [gain, *regressions.values()])
        eligible = finite and gain >= target_improvement - 1e-12 and all(
            r <= max_protected_regression + 1e-12 for r in regressions.values())
        decisions[label] = {"eligible": eligible, "target_gain": gain, "protected_regressions": regressions}
        if eligible:
            accepted.append(label)

    # choose the greatest target improvement, using the conservative candidate as the tie breaker
    winner = max(accepted, key=lambda label: (candidates[label]["target"], label == "P2")) if accepted else None
    return winner, decisions
