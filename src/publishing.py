"""Publish a cleaned dataset. Used by both the web app and the command line."""

from __future__ import annotations

from . import connectors
from .approval import apply_decisions
from .drift_detection import create_baseline, load_baseline
from .quality_metrics import calculate_quality_metrics
from .recipes import learn_recipe, new_recipe_name


def publish(raw_df, result, groups, comparison, source_name, output_dir, stem, approved_by="reviewer"):
    """Apply the review decisions, save the files and record what happened.

    approved_by: "reviewer" when a person agreed, otherwise the name of the
    setting that allowed it, so the history never claims a review that did not
    take place. Returns (final dataframe, output paths).
    """
    if not result["validation"]["passed"]:
        raise ValueError("The data failed its checks: " + " ".join(result["validation"]["errors"]))

    audit = result["cleaning_audit"]
    summary = audit["steps"][-1]
    final, effect = apply_decisions(result["cleaned_df"], result["anomalies"], groups)
    if final.empty:
        raise ValueError("Your review decisions would remove every row.")

    # Positions of filled rows only still apply if no row was removed.
    filled = () if effect["rows_removed"] else audit.get("filled_rows", ())
    score = calculate_quality_metrics(final, result["quality_rules"], filled)["quality_score"]
    by_person = approved_by == "reviewer"
    flagged = int(groups["count"].sum())
    recalled = int(groups.loc[groups["remembered"], "count"].sum()) if "remembered" in groups else 0

    report = {
        **result["report"],
        "human_approval": {
            "approved": by_person, "approved_by": approved_by, **effect,
            "decisions": groups.to_dict(orient="records"),
        },
        "quality_comparison": comparison,
    }
    outputs = connectors.save_outputs(final, report, str(output_dir), stem, result.get("changes"))
    connectors.save_audit_record({
        "dataset_name": source_name,
        "original_rows": len(raw_df), "cleaned_rows": len(final),
        "original_columns": len(raw_df.columns), "cleaned_columns": len(final.columns),
        "quality_score_before": comparison["before"]["quality_score"],
        "quality_score_after": score,
        "values_recovered": summary.get("recovered", 0),
        "values_estimated": summary.get("estimated", 0),
        "planned_by": result.get("planner", {}).get("used", "rules"),
        "anomalies_detected": flagged,
        "validation_status": "Passed",
        "human_approval_status": "Approved" if by_person else f"Not reviewed ({approved_by})",
        "reviewed_records": flagged - recalled if by_person else 0,
        "decided_by_recipe": recalled,
        "output_files": outputs, "publication_status": "Published",
    })
    return final, outputs


def remember(raw_df, result, groups, final, config, source_name) -> str:
    """Save what a person approved as a recipe, and return the recipe's name.

    The first approved version also becomes the baseline for spotting change.
    """
    name = config.get("recipe") or new_recipe_name(source_name)
    recipe = learn_recipe(name, source_name, raw_df, result, groups, config)
    try:
        load_baseline(recipe["name"])
    except FileNotFoundError:
        create_baseline(final, recipe["name"])
    return recipe["name"]
