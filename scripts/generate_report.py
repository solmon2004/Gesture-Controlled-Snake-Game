"""Generates a self-contained offline HTML Engineering Report (docs/report.html)."""

from __future__ import annotations

import base64
import html
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _img_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def main() -> int:
    docs = ROOT / "docs"
    assets = docs / "assets"
    eval_path = docs / "evaluation_results.json"
    auto_path = docs / "autopilot_results.json"
    bench_path = ROOT / "data" / "benchmark_latest.json"

    eval_data = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    auto_data = json.loads(auto_path.read_text(encoding="utf-8")) if auto_path.exists() else {}
    bench_data = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else {}

    cls_summary = eval_data.get("classification", {})
    clf_bench = bench_data.get("gesture_classifier", {})
    oe_bench = bench_data.get("one_euro_filter", {})
    eng_bench = bench_data.get("snake_engine", {})

    cards = [
        ("Classification Accuracy", f"{cls_summary.get('accuracy', 0.0):.2%}"),
        ("Macro-F1 Score", f"{cls_summary.get('macro_f1', 0.0):.3f}"),
        ("Jitter Reduction (1€)", f"{oe_bench.get('jitter_reduction_pct', 0.0):.1f}%"),
        ("Classifier p50 / p95", f"{clf_bench.get('classifier_p50_us', 0):.1f} / {clf_bench.get('classifier_p95_us', 0):.1f} µs"),
        ("Engine Throughput", f"{eng_bench.get('ticks_per_sec', 0):,.0f} tps"),
        ("Accidental Reversals", f"{cls_summary.get('accidental_reversals', 0)}"),
    ]

    cards_html = "\n".join(
        f'<div class="card"><div class="label">{html.escape(k)}</div><div class="value">{html.escape(v)}</div></div>'
        for k, v in cards
    )

    cm_uri = _img_data_uri(assets / "confusion_matrix.png")
    ab_uri = _img_data_uri(assets / "filter_ablation.png")
    ap_uri = _img_data_uri(assets / "autopilot_comparison.png")

    ablation_rows = "\n".join(
        f"<tr><td>{html.escape(str(r['filter']))}</td><td>{r['jitter_mae']:.5f}</td><td>{r['step_lag_ms']:.1f} ms</td><td>{r['false_triggers']}</td></tr>"
        for r in eval_data.get("filter_ablation", [])
    )
    autopilot_rows = "\n".join(
        f"<tr><td>{html.escape(name)}</td><td>{m['avg_score']:.1f}</td><td>{m['max_score']:.0f}</td><td>{m['avg_foods']:.1f}</td><td>{m['avg_survival_ticks']:.1f}</td></tr>"
        for name, m in auto_data.get("agents", {}).items()
    )

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Gesture-Controlled Snake — Engineering Report</title>
<style>
  :root {{ --bg:#090d14; --panel:#121926; --border:#273449; --text:#e2e8f0; --muted:#94a3b8; --green:#34d399; --cyan:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:Inter,Segoe UI,system-ui,sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
  .wrap {{ max-width:1100px; margin:0 auto; padding:32px 20px 56px; }}
  h1 {{ margin:0 0 6px; color:var(--green); font-size:28px; }}
  h2 {{ margin:32px 0 12px; color:var(--cyan); font-size:19px; border-bottom:1px solid var(--border); padding-bottom:6px; }}
  .sub {{ color:var(--muted); margin-bottom:24px; font-size:14px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .label {{ font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }}
  .value {{ font-size:22px; font-weight:700; margin-top:4px; color:var(--text); }}
  table {{ width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--border); border-radius:8px; overflow:hidden; margin-top:12px; }}
  th, td {{ padding:10px 14px; border-bottom:1px solid var(--border); text-align:left; font-size:14px; }}
  th {{ color:var(--muted); font-weight:600; background:#0f1622; }}
  img {{ width:100%; height:auto; border-radius:10px; border:1px solid var(--border); margin-top:14px; background:#0d1117; }}
  .note {{ font-size:12.5px; color:var(--muted); margin-top:8px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Gesture-Controlled Snake v2.0 — Engineering Report</h1>
  <div class="sub">Self-contained reproducible evaluation &amp; benchmark snapshot • Generated {ts}</div>
  <div class="grid">{cards_html}</div>

  <h2>1. Gesture Classification Evaluation</h2>
  <p class="note">Source: {html.escape(str(eval_data.get("source", "Synthetic stress test")))}</p>
  {f'<img src="{cm_uri}" alt="Confusion Matrix" />' if cm_uri else ''}

  <h2>2. Smoothing Filter Ablation</h2>
  <table>
    <thead><tr><th>Filter</th><th>Steady-State Jitter MAE</th><th>Step-Response Lag</th><th>False Triggers</th></tr></thead>
    <tbody>{ablation_rows}</tbody>
  </table>
  {f'<img src="{ab_uri}" alt="Filter Ablation" />' if ab_uri else ''}

  <h2>3. Safe A* Autopilot Algorithmic Comparison</h2>
  <table>
    <thead><tr><th>Agent</th><th>Avg Score</th><th>Max Score</th><th>Avg Foods</th><th>Avg Survival Ticks</th></tr></thead>
    <tbody>{autopilot_rows}</tbody>
  </table>
  {f'<img src="{ap_uri}" alt="Autopilot Comparison" />' if ap_uri else ''}
</div>
</body>
</html>
"""
    out_path = docs / "report.html"
    out_path.write_text(page, encoding="utf-8")
    print(f"Generated self-contained report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
