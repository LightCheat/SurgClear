"""Quality gates on completed episodes. Success and training eligibility are different."""


def quality(metrics, expert):
    reasons = []
    if not metrics["success"]:
        reasons.append("below_threshold_or_unsafe")
    if not metrics["visual_clear"]:
        reasons.append("not_visually_confirmed")
    if metrics["protection"]:
        reasons.append("protection_triggered")
    if not metrics["suction_count"] or not metrics["first_view"]["predicted_pixels"]:
        reasons.append("no_visible_demonstration")
    if expert == "oracle":
        reasons.append("privileged_policy")
    if metrics["hidden_oracle_target"]:
        reasons.append("hidden_target")
    return dict(eligible=not reasons, exclusions=reasons)
