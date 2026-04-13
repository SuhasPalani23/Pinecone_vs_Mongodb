"""Generate a PDF report of the benchmark."""
from __future__ import annotations

from typing import List

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


def generate_report(
    path: str,
    results: list,
    agg: dict[str, dict[str, float]],
    winner: str,
    composite: dict[str, float],
    config: dict,
) -> str:
    doc = SimpleDocTemplate(path, pagesize=LETTER, title="Vector DB Benchmark Report")
    styles = getSampleStyleSheet()
    h1 = styles["Heading1"]
    h2 = styles["Heading2"]
    body = styles["BodyText"]
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10)

    story = []
    story.append(Paragraph("Vector Database Benchmark Report", h1))
    story.append(Paragraph("MongoDB Atlas Vector Search vs Pinecone", styles["Heading3"]))
    story.append(Spacer(1, 0.2 * inch))

    cfg_lines = "<br/>".join(f"<b>{k}</b>: {v}" for k, v in config.items())
    story.append(Paragraph("<b>Configuration</b><br/>" + cfg_lines, body))
    story.append(Spacer(1, 0.2 * inch))

    # Aggregate metrics table
    story.append(Paragraph("Aggregate Metrics", h2))
    headers = ["Metric"] + list(agg.keys())
    metric_keys = [
        ("avg_embed_time", "Avg embedding time (s)"),
        ("avg_query_time", "Avg query time (s)"),
        ("avg_llm_time", "Avg LLM time (s)"),
        ("avg_total_time", "Avg total response time (s)"),
        ("throughput_qps", "Throughput (q/s)"),
        ("avg_accuracy", "Avg accuracy (0-1)"),
        ("avg_retrieval_score", "Avg retrieval score"),
    ]
    data = [headers]
    for k, label in metric_keys:
        row = [label] + [f"{agg[db][k]:.4f}" for db in agg.keys()]
        data.append(row)
    tbl = Table(data, hAlign="LEFT")
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 0.2 * inch))

    # Verdict
    story.append(Paragraph("Final Verdict", h2))
    comp_str = ", ".join(f"{k}={v:.3f}" for k, v in composite.items())
    story.append(Paragraph(f"<b>Best Vector Database:</b> {winner}", body))
    story.append(Paragraph(f"Composite scores: {comp_str}", small))
    story.append(PageBreak())

    # Per-query details
    story.append(Paragraph("Per-Question Results", h2))
    for r in results:
        story.append(Paragraph(f"<b>[{r['db']}]</b> {r['question']}", body))
        story.append(Paragraph(f"<i>Expected:</i> {r['expected']}", small))
        story.append(Paragraph(f"<i>Answer:</i> {r['answer']}", small))
        story.append(
            Paragraph(
                f"embed={r['embed_time']:.3f}s query={r['query_time']:.3f}s "
                f"llm={r['llm_time']:.3f}s total={r['total_time']:.3f}s "
                f"accuracy={r['accuracy']:.2f} retrieval={r['avg_retrieval_score']:.3f}",
                small,
            )
        )
        story.append(Spacer(1, 0.12 * inch))

    doc.build(story)
    return path
