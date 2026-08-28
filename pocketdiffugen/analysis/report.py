"""Aggregate HTML report generation for a single generation run: MOSES
metrics, property distributions, top-k ranked candidates with 2D structures,
and an optional baseline comparison table -- all as one self-contained,
portable HTML file (structures/plots embedded as base64 data URIs).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import BaseLoader, Environment

from pocketdiffugen.analysis.moses_metrics import compute_moses_metrics
from pocketdiffugen.analysis.visualization import mol_to_svg_base64, property_histogram_png_base64

_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>PocketDiffuGEN Generation Report{% if run_name %} - {{ run_name }}{% endif %}</title>
<style>
  body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 2rem; color: #1a1a1a; }
  h1, h2 { border-bottom: 2px solid #eee; padding-bottom: .3rem; }
  table { border-collapse: collapse; width: 100%; margin-bottom: 1.5rem; }
  th, td { border: 1px solid #ddd; padding: 6px 10px; text-align: left; font-size: 0.9rem; }
  th { background: #f5f5f5; }
  .metric-grid { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1.5rem; }
  .metric-card { border: 1px solid #ddd; border-radius: 8px; padding: 0.75rem 1rem; min-width: 140px; }
  .metric-card .value { font-size: 1.4rem; font-weight: 600; }
  .metric-card .label { font-size: 0.8rem; color: #666; }
  .mol-card { display: inline-block; border: 1px solid #ddd; border-radius: 8px; padding: .5rem; margin: .5rem; text-align: center; vertical-align: top; }
  .mol-card img { width: 220px; height: 220px; }
  .hist-grid { display: flex; flex-wrap: wrap; gap: 1rem; }
</style>
</head>
<body>
<h1>PocketDiffuGEN Generation Report{% if run_name %}: {{ run_name }}{% endif %}</h1>

<h2>Summary Statistics</h2>
<div class="metric-grid">
  {% for label, value in summary_metrics.items() %}
  <div class="metric-card"><div class="value">{{ value }}</div><div class="label">{{ label }}</div></div>
  {% endfor %}
</div>

<h2>Property Distributions</h2>
<div class="hist-grid">
  {% for title, img in histograms.items() %}
  <div><h4>{{ title }}</h4><img src="{{ img }}"></div>
  {% endfor %}
</div>

<h2>Top-{{ top_k }} Ranked Candidates</h2>
<div>
  {% for mol in top_molecules %}
  <div class="mol-card">
    <img src="{{ mol.svg }}">
    <div><b>#{{ loop.index }}</b> — score {{ "%.3f"|format(mol.score) }}</div>
    <div style="font-size:0.75rem; word-break:break-all;">{{ mol.smiles }}</div>
    <div style="font-size:0.75rem; color:#666;">{{ mol.justification }}</div>
  </div>
  {% endfor %}
</div>

{% if baseline_comparison %}
<h2>Comparison vs. Baseline</h2>
<table>
  <tr><th>Metric</th><th>PocketDiffuGEN</th><th>Baseline</th></tr>
  {% for row in baseline_comparison %}
  <tr><td>{{ row.metric }}</td><td>{{ row.this_run }}</td><td>{{ row.baseline }}</td></tr>
  {% endfor %}
</table>
{% endif %}

</body>
</html>
"""


def generate_report(
    mols: list,
    property_table: pd.DataFrame,
    out_path: str | Path,
    run_name: str | None = None,
    reference_mols: list | None = None,
    top_k: int = 10,
    score_column: str = "total_reward",
    justification_column: str | None = None,
    baseline_metrics: dict | None = None,
) -> str:
    """`property_table` must have one row per molecule in `mols` (same order)
    with at least `score_column`; any additional numeric columns are rendered
    as property-distribution histograms.
    """
    from rdkit import Chem

    moses = compute_moses_metrics(
        mols, [Chem.MolToSmiles(m) for m in reference_mols] if reference_mols else None
    )
    summary_metrics = {
        "N generated": moses["n_generated"],
        "Validity": f"{moses['validity']:.1%}",
        "Uniqueness": f"{moses['uniqueness']:.1%}",
        "Novelty": f"{moses['novelty']:.1%}" if moses["novelty"] is not None else "n/a",
        "Internal diversity": f"{moses['internal_diversity']:.3f}",
    }

    numeric_cols = [c for c in property_table.columns if property_table[c].dtype.kind in "fi"]
    histograms = {
        col: property_histogram_png_base64(property_table[col].dropna().to_numpy(), col, col)
        for col in numeric_cols
    }

    ranked_idx = np.argsort(-property_table[score_column].to_numpy())[:top_k]
    top_molecules = []
    for idx in ranked_idx:
        mol = mols[idx]
        top_molecules.append(
            {
                "svg": mol_to_svg_base64(mol),
                "score": float(property_table.iloc[idx][score_column]),
                "smiles": Chem.MolToSmiles(mol) if mol else "invalid",
                "justification": property_table.iloc[idx][justification_column]
                if justification_column and justification_column in property_table.columns
                else "",
            }
        )

    baseline_comparison = None
    if baseline_metrics:
        baseline_comparison = [
            {"metric": k, "this_run": summary_metrics.get(k, "n/a"), "baseline": v}
            for k, v in baseline_metrics.items()
        ]

    env = Environment(loader=BaseLoader())
    template = env.from_string(_TEMPLATE)
    html = template.render(
        run_name=run_name,
        summary_metrics=summary_metrics,
        histograms=histograms,
        top_k=top_k,
        top_molecules=top_molecules,
        baseline_comparison=baseline_comparison,
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return str(out_path)
