"""CSV and PDF Performance Report exporters for Experiment History (Section 6)."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
)
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.models import ExperimentRecord
from src.monitoring.metrics import build_comparison_summary, enrich_records_with_speedup
from src.visualization.comparison_charts import (
    figure_to_png_bytes,
    generate_all_comparison_charts,
)

CSV_FIELDNAMES = [
    "experiment_id",
    "timestamp",
    "group_id",
    "algorithm",
    "mode",
    "dataset_size",
    "n_workers",
    "chunk_size",
    "scheduling",
    "load_balancing",
    "simulate_fault",
    "random_seed",
    "execution_time_sec",
    "compute_time_sec",
    "communication_overhead_sec",
    "task_creation_overhead_sec",
    "speedup",
    "efficiency_percent",
    "avg_cpu_percent",
    "peak_cpu_percent",
    "avg_memory_mb",
    "peak_memory_mb",
    "completed_tasks",
    "failed_tasks",
    "recovered_tasks",
    "load_imbalance_ratio",
    "worker_utilization_percent",
    "n_clusters",
    "n_iterations",
    "converged",
    "inertia",
    "notes",
]

MONTE_CARLO_FIELDS = (
    "simulation_count", "average_portfolio_return", "loss_probability",
    "var_confidence", "value_at_risk", "worst_portfolio_value",
)


def export_to_csv(
    records: list[ExperimentRecord],
    output_path: str | Path,
) -> Path:
    """Export experiment history records to a structured CSV file."""
    enrich_records_with_speedup(records)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with out_file.open("w", newline="", encoding="utf-8") as f:
        risk_fields = MONTE_CARLO_FIELDS if any(
            "value_at_risk" in record.result_summary for record in records
        ) else ()
        writer = csv.DictWriter(f, fieldnames=[*CSV_FIELDNAMES, *risk_fields])
        writer.writeheader()
        for rec in records:
            writer.writerow({
                **rec.to_flat_dict(),
                **{key: rec.result_summary.get(key, "") for key in risk_fields},
            })

    return out_file


def export_to_pdf_report(
    records: list[ExperimentRecord],
    output_path: str | Path,
    title: str = "Distributed Computing Performance Report",
    include_charts: bool = True,
) -> Path:
    """Generate a multi-page PDF performance report with summary tables and charts."""
    enrich_records_with_speedup(records)
    summary = build_comparison_summary(records)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out_file),
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title=title,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=18,
        textColor=colors.HexColor("#1E3A8A"),
        spaceAfter=6,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=12,
        spaceAfter=6,
    )
    meta_style = ParagraphStyle(
        "MetaStyle",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )

    story: list[object] = []

    # Title & Metadata
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    story.append(Paragraph(title, title_style))
    story.append(
        Paragraph(
            f"Generated: {generated_at} &nbsp;|&nbsp; Total Experiments: {len(records)} "
            f"&nbsp;|&nbsp; Fastest Mode: {summary.get('fastest_mode') or 'N/A'}",
            meta_style,
        )
    )

    # 1. Mode-by-Mode Comparison Summary Table
    story.append(Paragraph("1. Execution Mode Performance Summary", heading_style))
    mode_rows = [
        [
            "Execution Mode",
            "Runs",
            "Avg Time (s)",
            "Avg Speedup",
            "Avg Efficiency",
            "Peak RAM (MB)",
            "Worker Util (%)",
        ]
    ]
    for mode_val, stats in summary.get("modes", {}).items():
        speedup_str = (
            f"{stats['avg_speedup']:.2f}x" if stats["avg_speedup"] is not None else "N/A"
        )
        eff_str = (
            f"{stats['avg_efficiency_percent']:.1f}%"
            if stats["avg_efficiency_percent"] is not None
            else "N/A"
        )
        mode_rows.append(
            [
                mode_val.upper(),
                str(stats["count"]),
                f"{stats['avg_execution_time_sec']:.4f}",
                speedup_str,
                eff_str,
                f"{stats['avg_peak_memory_mb']:.1f}",
                f"{stats['avg_worker_utilization_percent']:.1f}%",
            ]
        )

    if len(mode_rows) == 1:
        mode_rows.append(["No data", "-", "-", "-", "-", "-", "-"])

    summary_table = Table(mode_rows, repeatRows=1)
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 14))

    # 2. Detailed Experiment History Table
    story.append(Paragraph("2. Detailed Experiment Records", heading_style))
    detail_rows = [
        [
            "ID",
            "Algorithm",
            "Mode",
            "Points",
            "Workers",
            "Chunk",
            "Time (s)",
            "Speedup",
            "Tasks (OK/Fail)",
            "Inertia",
        ]
    ]
    for rec in records:
        flat = rec.to_flat_dict()
        speedup_disp = f"{flat['speedup']}x" if flat["speedup"] != "" else "-"
        inertia_disp = f"{flat['inertia']}" if flat["inertia"] != "" else "-"
        detail_rows.append(
            [
                str(flat["experiment_id"])[:8],
                str(flat["algorithm"])[:18],
                str(flat["mode"]),
                str(flat["dataset_size"]),
                str(flat["n_workers"]),
                str(flat["chunk_size"]),
                f"{rec.metrics.execution_time_sec:.4f}",
                speedup_disp,
                f"{rec.metrics.completed_tasks}/{rec.metrics.failed_tasks}",
                inertia_disp,
            ]
        )

    if len(detail_rows) == 1:
        detail_rows.append(["-", "No experiments recorded", "-", "-", "-", "-", "-", "-", "-", "-"])

    detail_table = Table(detail_rows, repeatRows=1)
    detail_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("ALIGN", (3, 0), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(detail_table)

    risk_rows = [["Mode", "Scenarios", "Mean return", "Loss probability", "VaR", "Worst value"]]
    for record in records:
        risk = record.result_summary
        if "value_at_risk" in risk:
            risk_rows.append([
                record.config.mode.display_name,
                f"{risk['simulation_count']:,}",
                f"{risk['average_portfolio_return']:.2%}",
                f"{risk['loss_probability']:.2%}",
                f"{risk['value_at_risk']:,.2f} ({risk['var_confidence']:.0%})",
                f"{risk['worst_portfolio_value']:,.2f}",
            ])
    if len(risk_rows) > 1:
        story.append(Spacer(1, 12))
        story.append(Paragraph("Monte Carlo Portfolio Risk", heading_style))
        risk_table = Table(risk_rows, repeatRows=1)
        risk_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ]))
        story.append(risk_table)

    # 3. Fault Tolerance Events (if any occurred)
    all_faults = [
        (rec.experiment_id, rec.config.mode.value, ev)
        for rec in records
        for ev in rec.metrics.fault_events
    ]
    if all_faults:
        story.append(Spacer(1, 14))
        story.append(Paragraph("3. Fault Tolerance & Recovery Log", heading_style))
        fault_rows = [["Exp ID", "Mode", "Iter", "Chunk", "Recovered", "Recovery Time (s)", "Reason"]]
        for eid, mode_val, ev in all_faults:
            fault_rows.append(
                [
                    eid[:8],
                    mode_val,
                    str(ev.iteration),
                    str(ev.chunk_index),
                    "Yes" if ev.recovered else "No",
                    f"{ev.recovery_time_sec:.4f}",
                    ev.reason[:45],
                ]
            )
        fault_table = Table(fault_rows, repeatRows=1)
        fault_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#991B1B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#FCA5A5")),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(fault_table)

    # 4. Performance Comparison Charts
    if include_charts and records:
        story.append(PageBreak())
        story.append(Paragraph("Performance Comparison Charts", heading_style))

        charts = generate_all_comparison_charts(records)
        chart_order = [
            "execution_time",
            "speedup",
            "efficiency",
            "memory_consumption",
            "worker_utilization",
            "overhead_breakdown",
            "scalability_dataset_size",
            "task_distribution",
        ]
        for idx, key in enumerate(chart_order):
            fig = charts.get(key)
            if fig is None:
                continue
            png_bytes = figure_to_png_bytes(fig, dpi=140)
            img = RLImage(io.BytesIO(png_bytes), width=6.4 * inch, height=3.8 * inch)
            story.append(img)
            story.append(Spacer(1, 10))
            if (idx + 1) % 2 == 0 and idx + 1 < len(chart_order):
                story.append(PageBreak())

    doc.build(story)
    return out_file
