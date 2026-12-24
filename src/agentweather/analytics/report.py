"""Standalone HTML and scientific plots for a reproducible analysis artifact."""

import base64
from datetime import datetime, timedelta
from html import escape
from pathlib import Path

from agentweather.analytics.models import AnalyticsError
from agentweather.metrics import METRIC_SPECS, Metric


def _number(value):
    return "—" if value is None else f"{value:.4g}" if isinstance(value, float) else str(value)


def _table(headers, rows) -> str:
    heading = "".join(f"<th>{escape(str(item))}</th>" for item in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(_number(item))}</td>" for item in row) + "</tr>" for row in rows)
    return f'<div class="table-scroll"><table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table></div>'


def render_report(analysis: dict, directory: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.dates as dates
        import numpy as np
    except ImportError:
        raise AnalyticsError("missing_dependency", "Install plotting dependencies with pip install -e '.[analytics]'.") from None
    eda, evaluation = analysis["eda"], analysis["baseline"]
    series, pictures = eda["series"], []
    hours = [datetime.fromisoformat(row["hour"]) for row in series]
    colors = {"truth": "#126c85", "baseline": "#d66b2f"}
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.labelsize": 9,
                         "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False})

    def with_gaps(times, values):
        x, y = [], []
        for index, (time, value) in enumerate(zip(times, values)):
            if index and time - times[index - 1] > timedelta(hours=1):
                x.append(times[index - 1] + timedelta(hours=1))
                y.append(np.nan)
            x.append(time)
            y.append(np.nan if value is None else value)
        return x, y

    def save(figure, name, title):
        if analysis["synthetic"]:
            title += " · synthetic demonstration"
        figure.suptitle(title, fontsize=16, color="#183b4e", y=.995)
        figure.tight_layout(rect=(0, 0, 1, .975))
        figure.savefig(directory / name, dpi=140, facecolor="white")
        plt.close(figure)
        pictures.append((name, title))

    figure, axes = plt.subplots(4, 2, figsize=(13, 12))
    for metric, axis in zip(Metric, axes.flat):
        values = [row["values"][metric.value] for row in series]
        known = [(hour, value) for hour, value in zip(hours, values) if value is not None]
        if known:
            x, y = zip(*known)
            if metric == Metric.WIND_DIRECTION:
                axis.scatter(x, y, s=9, color=colors["truth"])
                axis.set_ylim(0, 360)
            elif metric in {Metric.PRECIPITATION, Metric.RAIN_PROBABILITY}:
                axis.bar(x, y, width=.032, color=colors["truth"])
            else:
                # None creates a visible gap instead of connecting missing hours.
                axis.plot(*with_gaps(hours, values), lw=1.2, color=colors["truth"])
        else:
            axis.text(.5, .5, "No measured observations", ha="center", va="center", transform=axis.transAxes)
        axis.set_title(METRIC_SPECS[metric].label if metric != Metric.RAIN_PROBABILITY else "Observed rain event")
        axis.set_ylabel("0 / 1" if metric == Metric.RAIN_PROBABILITY else METRIC_SPECS[metric].unit)
        axis.xaxis.set_major_formatter(dates.DateFormatter("%d %b"))
        axis.grid(alpha=.18)
    save(figure, "observations.png", "Measured observations · UTC")

    figure = plt.figure(figsize=(13, 12))
    for index, metric in enumerate(Metric):
        axis = figure.add_subplot(4, 2, index + 1, projection="polar" if metric == Metric.WIND_DIRECTION else None)
        values = [row["values"][metric.value] for row in series if row["values"][metric.value] is not None]
        if values:
            if metric == Metric.WIND_DIRECTION:
                axis.hist(np.radians(values), bins=np.linspace(0, 2 * np.pi, 17), color=colors["truth"], rwidth=.9)
                axis.set_theta_zero_location("N")
                axis.set_theta_direction(-1)
            else:
                bins = [-.5, .5, 1.5] if metric == Metric.RAIN_PROBABILITY else min(24, max(1, int(len(values) ** .5)))
                axis.hist(values, bins=bins, color=colors["truth"], edgecolor="white")
                if metric == Metric.RAIN_PROBABILITY:
                    axis.set_xticks([0, 1], ["Dry (0)", "Rain (1)"])
                    axis.set_xlabel("Observed outcome")
                else:
                    axis.set_xlabel(METRIC_SPECS[metric].unit)
                axis.set_ylabel("Measured hours")
        else:
            axis.text(.5, .5, "No measured observations", ha="center", transform=axis.transAxes)
        axis.set_title(METRIC_SPECS[metric].label if metric != Metric.RAIN_PROBABILITY else "Observed rain event")
    save(figure, "distributions.png", "Distributions · measured values only")

    figure, axes = plt.subplots(4, 2, figsize=(13, 12))
    for metric, axis in zip(Metric, axes.flat):
        buckets = eda["seasonality"][metric.value]["local_hour"]
        x = [item["bucket"] for item in buckets]
        y = [item["distribution"]["mean"] for item in buckets]
        axis.scatter(x, y, color=colors["truth"], s=25)
        if metric != Metric.WIND_DIRECTION:
            axis.plot(x, [np.nan if value is None else value for value in y], color=colors["truth"], lw=1)
        else:
            axis.set_ylim(0, 360)
        axis.set_xlim(-.5, 23.5)
        axis.set_xticks(range(0, 24, 3))
        axis.set_xlabel("Local hour")
        axis.set_ylabel(METRIC_SPECS[metric].unit)
        axis.set_title(METRIC_SPECS[metric].label if metric != Metric.RAIN_PROBABILITY else "Observed rain event")
        axis.grid(alpha=.18)
    save(figure, "hourly_profiles.png", f"Local hourly profiles · {eda['timezone']} · descriptive sample means")

    correlation = eda["correlations"]
    columns = correlation["columns"]
    figure, axis = plt.subplots(figsize=(10, 9))
    if columns:
        values = np.array([[np.nan if correlation["matrix"][left][right] is None else correlation["matrix"][left][right]
                            for right in columns] for left in columns])
        chart = axis.imshow(np.ma.masked_invalid(values), cmap="RdBu_r", vmin=-1, vmax=1)
        axis.set_xticks(range(len(columns)), columns, rotation=45, ha="right")
        axis.set_yticks(range(len(columns)), columns)
        for i, left in enumerate(columns):
            for j, right in enumerate(columns):
                value = correlation["matrix"][left][right]
                label = "—" if value is None else f"{value:.2f}"
                axis.text(j, i, label, ha="center", va="center", color="white" if value is not None and abs(value) > .65 else "#233b48", fontsize=8)
        figure.colorbar(chart, ax=axis, shrink=.8, label="Pearson correlation")
    save(figure, "correlations.png", "Measured correlations · direction encoded as sine / cosine")

    figure, axes = plt.subplots(4, 2, figsize=(13, 12))
    for metric, axis in zip(Metric, axes.flat):
        pairs = [pair for pair in evaluation["pairs"] if pair["metric"] == metric.value]
        if pairs:
            valid = [datetime.fromisoformat(pair["valid_at"]) for pair in pairs]
            for key, color in colors.items():
                values = [pair["truth" if key == "truth" else "prediction"] for pair in pairs]
                if metric == Metric.WIND_DIRECTION:
                    axis.scatter(valid, values, s=12, label="Measured" if key == "truth" else "Daily baseline", color=color)
                else:
                    axis.plot(*with_gaps(valid, values), lw=1.3, label="Measured" if key == "truth" else "Daily baseline", color=color)
            axis.legend(fontsize=8, loc="best")
            axis.xaxis.set_major_formatter(dates.DateFormatter("%d %b %Hh"))
            axis.tick_params(axis="x", rotation=20)
        else:
            axis.text(.5, .5, "No eligible baseline pairs", ha="center", transform=axis.transAxes)
        axis.set_title(METRIC_SPECS[metric].label if metric != Metric.RAIN_PROBABILITY else "Rain event persistence")
        axis.set_ylabel(METRIC_SPECS[metric].unit)
        axis.grid(alpha=.18)
    save(figure, "baseline.png", "Validation · exact daily persistence versus measured truth · UTC")

    coverage = []
    for metric in Metric:
        summary = eda["metrics"][metric.value]
        coverage.append([METRIC_SPECS[metric].label, summary["distribution"]["count"],
                         summary["input_coverage"]["quality_counts"]["observed"], summary["input_coverage"]["quality_counts"]["carried"],
                         summary["input_coverage"]["missing_count"], summary["label_coverage"]["available_count"]])
    scores = [[METRIC_SPECS[metric].label, evaluation["metrics"][metric.value]["n_pairs"],
               evaluation["metrics"][metric.value]["rmse"], evaluation["metrics"][metric.value]["mae"],
               evaluation["metrics"][metric.value]["r2"], evaluation["metrics"][metric.value]["r2_reason"] or ""] for metric in Metric]
    distribution_rows = []
    for metric in Metric:
        item = eda["metrics"][metric.value]["distribution"]
        distribution_rows.append([METRIC_SPECS[metric].label, item["count"], item["mean"], item["std"],
                                  item["min"], item["q25"], item["median"], item["q75"], item["max"]])
    seasonal_rows = []
    for metric in Metric:
        for group in ("dayofweek", "month"):
            for item in eda["seasonality"][metric.value][group]:
                seasonal_rows.append([METRIC_SPECS[metric].label, group, item["bucket"], item["distribution"]["count"], item["distribution"]["mean"]])
    warnings = "".join(f"<li>{escape(message)}</li>" for message in analysis["warnings"])
    images = "".join(f'<figure><img alt="{escape(title)}" src="data:image/png;base64,{base64.b64encode((directory / name).read_bytes()).decode()}"/><figcaption>{escape(title)}</figcaption></figure>' for name, title in pictures)
    synthetic = '<p class="notice">Synthetic demonstration. Every value and pattern is artificial; these scores do not measure real Karachi forecasting performance.</p>' if analysis["synthetic"] else ""
    counts = analysis["split"]["counts"]
    stats = eda["feature_missingness"]
    wind = evaluation["metrics"][Metric.WIND_DIRECTION.value]
    rain = evaluation["metrics"][Metric.RAIN_PROBABILITY.value]
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>AgentWeather · {escape(analysis['city'])} analysis</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;background:#f3f6f7;color:#183b4e;margin:0}}main{{max-width:1100px;margin:auto;padding:32px 24px}}h1{{font-size:34px;line-height:1.2}}h2{{margin-top:40px}}.notice{{background:#fff1d9;border-left:5px solid #d66b2f;padding:18px}}.meta{{color:#526a75;font-size:14px;overflow-wrap:anywhere}}table{{border-collapse:collapse;width:100%;background:white;font-size:14px}}th,td{{padding:10px 12px;border-bottom:1px solid #dce5e9;text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{background:#e3edf0}}.table-scroll{{overflow:auto}}figure{{background:white;padding:12px;margin:26px 0;border-radius:8px}}img{{width:100%;height:auto}}figcaption{{color:#526a75;font-size:14px;padding:8px}}li{{margin:8px 0}}code{{font-size:13px}}a{{color:#126c85}}</style></head><body><main>
<p class="meta">AgentWeather · Module 6 · {escape(analysis['mode'])}</p><h1>{escape(analysis['city'])}: data inspection and daily baseline</h1>{synthetic}
<p class="meta">Dataset <code>{escape(analysis['dataset_id'])}</code><br>Cutoff: {escape(analysis['as_of'])} · Display timezone: {escape(eda['timezone'])}</p>
<p>{len(series)} hourly rows. Split: {counts['train']} training origins, {counts['purged']} purged origins, {counts['validation']} validation origins and {counts['forecast_only']} forecasting-only origins.</p>
<p>The baseline at valid time t + 24 hours uses a measured value available at hour t. Missing, carried and late inputs are excluded. Training labels must precede the validation window and be available before it starts.</p>
<h2>Coverage</h2>{_table(['Output','Measured hours','Input observed','Input carried','Input missing','Known labels'],coverage)}
<p>Rain-event measured coverage is derived from accumulation. Its input column can still be missing. Missingness views have different meanings and denominators.</p>
<h2>Baseline validation</h2>{_table(['Output','Scored pairs','RMSE','MAE','R²','Undefined R² reason'],scores)}
<p>Wind circular MAE: {_number(wind.get('circular_mae'))}°; circular RMSE: {_number(wind.get('circular_rmse'))}°. Scalar wind errors cross the 0°/360° seam. Rain-event Brier score: {_number(rain.get('brier_score'))}; this baseline predicts 0 or 1 and is not a calibrated probability model.</p>
<h2>Measured distributions</h2>{_table(['Output','n','Mean','Std','Min','Q25','Median','Q75','Max'],distribution_rows)}
<p>Wind mean and standard deviation are circular. Its degree percentiles are linear summaries and depend on the 0° seam.</p>
<h2>Feature missingness</h2><p>{stats['column_count']} numeric columns; {stats['all_missing_count']} entirely missing; {stats['constant_count']} constant among available values. Complete column counts, label reasons, correlations and scored pair IDs are in <a href="analysis.json">analysis.json</a>.</p>
<h2>Limits and interpretation</h2><ul>{warnings}</ul>
<h2>Plots</h2>{images}<h2>Weekly and monthly sample summaries</h2>{_table(['Output','Group','Bucket','Measured n','Mean'],seasonal_rows)}
<p>Day-of-week buckets use Monday = 0. The sample summaries describe the supplied period; month coverage cannot establish annual seasonality.</p>
</main></body></html>'''
    (directory / "report.html").write_text(html, encoding="utf-8")
    return [name for name, _ in pictures]
