"""Standalone classical-training report and a common-pair comparison figure."""

import base64
from html import escape
from math import isfinite
from pathlib import Path

from agentweather.metrics import METRIC_SPECS, Metric
from agentweather.training.models import TrainingError


def _number(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value)


def _table(headers, rows):
    heading = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(_number(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f'<div class="table-scroll"><table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table></div>'


def _criterion(name):
    return {"rmse": "RMSE", "brier_score": "Brier score", "circular_rmse": "Circular RMSE"}.get(name, name)


def render_classical_report(document: dict, directory: Path) -> list[str]:
    """Render full coverage separately from comparisons on identical row IDs.

    The scientific figure divides each output's matched model criterion by its
    matched baseline criterion. A zero denominator or unavailable score remains
    explicitly undefined; it is never replaced with a fabricated ratio.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise TrainingError("missing_dependency", "Install plotting dependencies with pip install -e '.[analytics]'.") from None
    directory = Path(directory)
    metrics = document["evaluation"]["metrics"]
    chart_name = "model_vs_baseline.png"
    title = "Validation errors on common model and baseline pairs"
    if document["synthetic"]:
        title += " · synthetic demonstration"
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titlesize": 11, "axes.labelsize": 9,
                         "figure.facecolor": "white", "axes.spines.top": False,
                         "axes.spines.right": False}):
        figure, axes = plt.subplots(4, 2, figsize=(12.8, 11.6))
        try:
            for metric, axis in zip(Metric, axes.flat):
                paired = metrics[metric.value]["matched_baseline"]
                criterion = paired["criterion"]
                model, baseline = paired["model"][criterion], paired["baseline"][criterion]
                label = METRIC_SPECS[metric].label
                axis.set_title(f"{label} · {_criterion(criterion)} · n = {paired['n_pairs']}\n"
                               f"Matched model: {_number(model)} · matched baseline: {_number(baseline)}")
                ratio = model / baseline if (model is not None and baseline is not None and baseline > 0) else None
                if ratio is not None and isfinite(ratio):
                    color = "#126c85" if ratio < 1 else "#d66b2f"
                    axis.barh([0, 1], [ratio, 1], height=.5, color=[color, "#8da2ad"])
                    axis.set_yticks([0, 1], ["Random forest", "Daily baseline"])
                    axis.invert_yaxis()
                    axis.set_xlim(0, max(1.3, ratio * 1.25))
                    axis.axvline(1, color="#526a75", linewidth=.8, linestyle="--")
                    axis.text(ratio + axis.get_xlim()[1] * .025, 0, f"{ratio:.3g}×", va="center")
                    axis.text(1 + axis.get_xlim()[1] * .025, 1, "1×", va="center")
                    axis.set_xlabel("Matched error / daily-baseline error · lower is better")
                    axis.grid(axis="x", alpha=.18)
                    axis.set_axisbelow(True)
                else:
                    if baseline == 0 and model == 0:
                        note = "Both errors are zero; ratio undefined."
                    elif baseline == 0 and model is not None:
                        note = "Baseline error is zero; ratio undefined."
                    elif ratio is not None:
                        note = "Ratio cannot be represented as a finite number."
                    else:
                        note = "No usable comparison on common pairs."
                    axis.text(.5, .55, note, ha="center", va="center", transform=axis.transAxes)
                    axis.set_xticks([])
                    axis.set_yticks([])
                    axis.set_xlabel("Undefined ratios are not plotted")
            figure.suptitle(title, fontsize=15, color="#183b4e", y=.995)
            figure.tight_layout(rect=(0, .015, 1, .975), h_pad=3)
            figure.savefig(directory / chart_name, dpi=140, facecolor="white",
                           metadata={"Software": "AgentWeather Module 7"})
        finally:
            plt.close(figure)

    full_rows, matched_rows, auxiliary_rows, training_rows = [], [], [], []
    for metric in Metric:
        item = metrics[metric.value]
        full, paired = item["full_validation"], item["matched_baseline"]
        trained = document["training"][metric.value]
        label = METRIC_SPECS[metric].label
        full_rows.append([label, trained["training_count"], full["n_pairs"], full["rmse"], full["mae"],
                          full["r2"], full["r2_reason"] or "", full["missing_label_count"],
                          full["missing_prediction_count"]])
        better = "Yes" if paired["beats_baseline"] is True else "No" if paired["beats_baseline"] is False else "Unavailable"
        matched_rows.append([label, paired["n_pairs"], _criterion(paired["criterion"]),
                             paired["model"][paired["criterion"]], paired["baseline"][paired["criterion"]],
                             paired["score_delta"], better, paired["status"]])
        if metric == Metric.RAIN_PROBABILITY:
            auxiliary_rows.append([label, full["n_pairs"], "Brier score", full["brier_score"]])
        elif metric == Metric.WIND_DIRECTION:
            auxiliary_rows.extend([[label, full["n_pairs"], "Circular RMSE (degrees)", full["circular_rmse"]],
                                   [label, full["n_pairs"], "Circular MAE (degrees)", full["circular_mae"]]])
        preprocessing = trained["preprocessing"]
        training_rows.append([label, trained["status"], trained["eligible_label_count"],
                              trained["training_count"],
                              len(preprocessing["all_missing_columns"]) if preprocessing else None,
                              len(preprocessing["missing_indicator_columns"]) if preprocessing else None])
    counts = document["split"]["counts"]
    readiness = document["readiness"]
    warnings = "".join(f"<li>{escape(str(message))}</li>" for message in document["warnings"])
    synthetic = ('<p class="notice">Synthetic demonstration. Every observation is artificial. '
                 'These scores and fitted models do not establish real Karachi forecast performance '
                 'and must not be used to issue real weather forecasts.</p>') if document["synthetic"] else ""
    image_data = base64.b64encode((directory / chart_name).read_bytes()).decode("ascii")
    config_rows = [[name, value] for name, value in document["config"].items()]
    dependency_rows = [[name, value] for name, value in document["dependencies"].items()]
    html = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AgentWeather · {escape(document['city'])} classical model</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;background:#f3f6f7;color:#183b4e;margin:0}}main{{max-width:1180px;margin:auto;padding:32px 24px}}h1{{font-size:34px;line-height:1.2}}h2{{margin-top:36px}}.meta{{font-size:14px;color:#526a75;overflow-wrap:anywhere}}.notice{{padding:18px;background:#fff1d9;border-left:5px solid #d66b2f}}.table-scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;background:white}}th,td{{padding:10px 12px;border-bottom:1px solid #dce5e9;text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{background:#e3edf0}}figure{{padding:12px;background:white;margin:24px 0}}img{{width:100%;height:auto}}figcaption{{font-size:14px;color:#526a75}}li{{margin:8px 0}}a{{color:#126c85}}code{{font-size:13px}}</style>
</head><body><main>
<p class="meta">AgentWeather · Module 7 · {escape(document['mode'])}</p>
<h1>{escape(document['city'])}: classical model validation</h1>{synthetic}
<p class="meta">Dataset <code>{escape(document['dataset_id'])}</code><br>Feature run <code>{escape(document['feature_run_id'])}</code><br>Cutoff: {escape(document['as_of'])} · Display timezone: {escape(document['timezone'])}</p>
<p>Random forests predict the measured observation exactly 24 hours after each origin. The split has {counts['train']} training origins, {counts['purged']} purged origins, {counts['validation']} validation origins and {counts['forecast_only']} forecasting-only origins. {readiness['trained_output_count']} of eight output models were fitted.</p>
<p>Features are rebuilt from complete causal hourly context. Each output's median imputer and missingness indicators are fitted only on its eligible purged training rows. Missing target values remain missing. Parameters are fixed before validation, and the saved models retain the training fit.</p>
<h2>Full validation coverage and scores</h2>
<p>These scores include every eligible measured label with an available model prediction. Baseline availability does not determine this coverage. Errors use the canonical units for each output; rain-probability errors use the 0–1 scale.</p>
{_table(['Output','Training n','Full pairs','RMSE','MAE','R²','Undefined R² reason','Missing labels','Missing predictions'], full_rows)}
{_table(['Output','Full pairs','Additional score','Value'], auxiliary_rows)}
<p>Scalar wind errors cross the 0°/360° seam; circular errors respect wraparound. Direction requires positive measured target speed and positive predicted speed. Rain probabilities are uncalibrated forest vote probabilities, scored against observed rain/no-rain outcomes.</p>
<h2>Comparison on identical baseline pairs</h2>
<p>Both predictors are rescored on the intersection of available predictions and the saved daily-baseline pair IDs. The criterion is RMSE for scalar outputs, Brier score for rain probability and circular RMSE for direction. Delta means model minus baseline; a negative error delta favors the model.</p>
{_table(['Output','Common pairs','Criterion','Random forest','Daily persistence','Delta','Beats baseline','Comparison status'], matched_rows)}
<figure><img src="data:image/png;base64,{image_data}" alt="{escape(title)}"><figcaption>{escape(title)}. Each panel uses its own ratio scale; ratios are undefined when baseline error is zero. No aggregate model score is calculated.</figcaption></figure>
<h2>Fitted preprocessing</h2>
{_table(['Output','Training status','Eligible labels','Fitted rows','All-missing input columns','Missingness indicators'], training_rows)}
<p>All-missing training columns use a zero placeholder with an indicator. Input schemas, fitted fill values, transformed column names and exact training row IDs are recorded in <a href="training.json">training.json</a>. The common split is in <a href="split.json">split.json</a>; full and matched scores, predictions, exclusions and label provenance are in <a href="evaluation.json">evaluation.json</a>, with the original persistence report in <a href="baseline.json">baseline.json</a>.</p>
<h2>Fixed model configuration</h2>{_table(['Parameter','Value'], config_rows)}
<h2>Runtime versions</h2>{_table(['Dependency','Version'], dependency_rows)}
<h2>Limits and next checkpoint</h2>
<p>No model-registry promotion was performed. Comparisons describe this holdout; registry selection and promotion arrive in Module 9.</p>
<ul>{warnings}</ul>
</main></body></html>'''
    (directory / "report.html").write_text(html, encoding="utf-8")
    return ["report.html", chart_name]
