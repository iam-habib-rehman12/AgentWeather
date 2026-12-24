"""Readable, portable comparison of the evaluated candidates and saved choices."""

from html import escape

from agentweather.metrics import METRIC_SPECS, Metric
from agentweather.training.report import _criterion, _table


REPORT_VERSION = 2
FAMILIES = {
    "classical_random_forest": ("Random Forest", "classical"),
    "statistical_sarimax": ("SARIMAX", "statistical"),
    "deep_lstm": ("LSTM", "lstm"),
}
DECISIONS = {
    "bootstrapped_over_baseline": "Beat daily persistence",
    "promoted_over_baseline_and_incumbent": "Beat persistence and the previous model",
    "retained_incumbent_uncomparable": "Could not compare the previous model",
    "retained_incumbent_no_strict_improvement": "No eligible model improved both scores",
    "no_candidate_improves_baseline": "No eligible model beat persistence",
}


def _score(item):
    if item is None:
        return None
    if item["status"] != "compared":
        return item["status"].replace("_", " ")
    return item["model_score"]


def selection_report(audit):
    selection = audit["selection"]
    scores, choices, links = [], [], []
    for metric in Metric:
        item = selection["outputs"][metric.value]
        ref, proof = item["reference"], item["comparison"]
        candidates = {entry["reference"]["family"]: entry for entry in proof["candidates"]}
        family = FAMILIES[ref["family"]][0] if ref else "Persistence"
        label = METRIC_SPECS[metric].label
        scores.append([label, _criterion(proof["criterion"]), proof["n_pairs"],
                       proof["candidates"][0]["baseline_score"],
                       *(_score(candidates[key]) for key in FAMILIES),
                       _score(proof["incumbent"]), family])
        choices.append([label, family, ref["training_id"][:12] if ref else None, DECISIONS[item["decision"]]])
    for candidate in audit["candidates"]:
        name, folder = FAMILIES[candidate["family"]]
        training_id = escape(candidate["training_id"])
        href = f'../../../{folder}/{escape(audit["mode"])}/{training_id}/report.html'
        links.append(f'<li><a href="{href}">{name} validation report</a> · <code>{training_id[:12]}</code></li>')
    counts = audit["split"]["counts"]
    revision = audit["champion_revision"]
    change = "updated" if audit["champion_changed"] else "unchanged"
    notice = ('<p class="notice"><strong>Synthetic demonstration.</strong> These scores come from artificial observations. '
              'Real Karachi forecast accuracy remains unmeasured.</p>') if audit["synthetic"] else ""
    headings = ["Output", "Error", "Pairs", "Persistence", *(name for name, _ in FAMILIES.values()),
                "Previous model", "Selected"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AgentWeather · {escape(audit['city'])} model selection</title>
<style>
body{{font:16px/1.55 system-ui,sans-serif;color:#183b4e;background:#f3f6f7;margin:0}}
main{{max-width:1180px;margin:auto;padding:32px 24px}}h1,h2{{line-height:1.2}}
h2{{margin-top:1.6em}}h1{{margin:.3em 0}}a{{color:#086477}}
.notice{{padding:14px 18px;background:#fff1d9;border-left:5px solid #d66b2f}}
.table-scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;background:white;font-size:14px}}
th,td{{padding:10px;border-bottom:1px solid #dce5e9;text-align:left}}
th{{background:#e3edf0}}td{{font-variant-numeric:tabular-nums}}.scores td:last-child{{font-weight:650;color:#075a55;background:#e3f3ef}}
.scores :is(td,th):nth-child(n+3):nth-child(-n+8){{text-align:right}}
@media(max-width:640px){{main{{padding:16px}}}}@media print{{main{{padding:0}}table{{font-size:10px}}th,td{{padding:4px}}}}
</style></head><body><main>
<header>AgentWeather · Module 9 · {escape(audit['registry_backend'])} registry · Revision {revision} ({change})</header>
<h1>{escape(audit['city'])} model selection</h1>{notice}
<p>The split contains {counts['train']} training hours and {counts['validation']} validation hours.
It excludes {counts['purged']} hours near the validation boundary and reserves {counts['forecast_only']} hours for forecasts.</p>
<h2>Validation errors by output</h2>
<p>Lower is better within each row. Each model must cover every measured pair available to daily persistence,
with a minimum of {selection['min_pairs']} pairs. The previous model column uses the same validation hours.
A dash means no score is available.</p>
<section class="scores">{_table(headings, scores)}</section>
<h2>Why each model was selected</h2>
<p>A candidate must beat persistence and any previous model. A tie or an unavailable comparison keeps the previous model.
Wind speed and direction must improve together. Speed error ranks eligible wind models first, then direction error.</p>
{_table(["Output", "Selected", "Training ID", "Decision"], choices)}
<h2>Validation reports and data</h2>
<ul>{''.join(links)}<li><a href="promotion.json">Full comparison and decision record</a></li></ul>
<p>Family reports include RMSE, MAE, R² and coverage. The decision record contains the exact paired observations,
predictions, full model identifiers and reasons for any unavailable comparisons.</p>
</main></body></html>"""
