"""Standalone LSTM report without claiming calibration or real fixture skill."""

import base64
from html import escape

from agentweather.metrics import METRIC_SPECS, Metric
from agentweather.training.report import _table
from agentweather.training.statistical_report import _comparison_figure


def render_lstm_report(document, directory):
    title = _comparison_figure(document, directory, "model_vs_baseline.png", model_name="LSTM", module_number=9)
    full, comparisons, trained = [], [], []
    for metric in Metric:
        name, item = METRIC_SPECS[metric].label, document["evaluation"]["metrics"][metric.value]
        training = document["training"][metric.value]
        pre = training["preprocessing"] or {}
        matched = item["matched_baseline"]
        full.append([name, training["training_count"], item["n_pairs"], item["rmse"], item["mae"], item["r2"],
                     item.get("brier_score"), item.get("circular_rmse"), item.get("circular_mae")])
        comparisons.append([name, matched["n_pairs"], matched["criterion"], matched["model"][matched["criterion"]],
                            matched["baseline"][matched["criterion"]], matched["score_delta"], matched["beats_baseline"]])
        trace = pre.get("training_loss_trace", [])
        trained.append([name, training["status"], training["eligible_label_count"], training["training_count"],
                        pre.get("training_context_hour_count"), trace[0] if trace else None, trace[-1] if trace else None])
    synthetic = '<p class="notice">Synthetic observations and scores. These weights do not establish real Karachi forecast performance.</p>' if document["synthetic"] else ""
    image = base64.b64encode((directory / "model_vs_baseline.png").read_bytes()).decode("ascii")
    warnings = "".join(f"<li>{escape(str(item))}</li>" for item in document["warnings"])
    html = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>AgentWeather LSTM validation</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;background:#f3f6f7;color:#183b4e;margin:0}}main{{max-width:1180px;margin:auto;padding:32px 24px}}h2{{margin-top:32px}}.notice{{background:#fff1d9;padding:18px;border-left:5px solid #d66b2f}}.table-scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;background:white;font-size:14px}}th,td{{padding:10px;border-bottom:1px solid #dce5e9;text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{background:#e3edf0}}img{{width:100%;height:auto}}code{{overflow-wrap:anywhere}}a{{color:#126c85}}</style></head><body><main>
<p>AgentWeather · Module 9 · {escape(document['mode'])}</p><h1>{escape(document['city'])}: LSTM validation</h1>{synthetic}
<p>Dataset <code>{escape(document['dataset_id'])}</code>. Lookback: {document['config']['lookback_hours']} hours. Targets are measured observations exactly 24 hours after each origin.</p>
<p>Input medians, missing indicators and scaling use only unique feature hours in eligible purged training sequences. Target scaling uses only their labels. Missing prehistory or hour gaps leave a sequence unavailable; future rows do not pad it. CPU seeds, architecture and epochs are fixed before evaluation. Validation does not tune or refit weights.</p>
<h2>Full validation scores</h2>{_table(['Output','Training n','Full pairs','RMSE','MAE','R²','Brier','Circular RMSE','Circular MAE'],full)}
<p>Rain uses an uncalibrated sigmoid probability learned from binary observed events. Direction uses sine/cosine targets and requires positive target and predicted speed. Circular errors respect the 0°/360° seam.</p>
<h2>Comparison on identical baseline pairs</h2>{_table(['Output','Common pairs','Criterion','LSTM','Persistence','Delta','Improved'],comparisons)}
<p>Model minus baseline errors are rescored on common pair IDs. Negative deltas favor LSTM. These per-family scores do not themselves promote models.</p><img src="data:image/png;base64,{image}" alt="{escape(title)}">
<h2>Fitting and loss trace</h2>{_table(['Output','Status','Available labels','Fitted sequences','Unique input hours','Initial loss','Final loss'],trained)}
<p>Loss traces, excluded origin IDs, scaler values, architecture and deterministic runtime are recorded in <a href="training.json">training.json</a>. Exact split IDs are in <a href="split.json">split.json</a>; predictions, provenance and full/common scores are in <a href="evaluation.json">evaluation.json</a>. The artifact stores NumPy weight arrays and reconstructs the PyTorch network at inference.</p>
<h2>Fixed settings</h2>{_table(['Setting','Value'],list(document['config'].items()))}<h2>Runtime</h2>{_table(['Dependency','Version'],list(document['dependencies'].items()))}<h2>Limits</h2><ul>{warnings}</ul></main></body></html>'''
    (directory / "report.html").write_text(html, encoding="utf-8")
    return ["report.html", "model_vs_baseline.png"]
