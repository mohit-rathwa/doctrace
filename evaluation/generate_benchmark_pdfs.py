"""Generate 4 structurally distinct, realistic benchmark PDFs for DocTrace evaluation.

Outputs:
  evaluation/documents/financial_report.pdf  (6p: multi-col, merged headers, cross-page table, 2 raster charts)
  evaluation/documents/research_paper.pdf    (4p: 2-col academic paper, architecture diagram, merged table, curve plot)
  evaluation/documents/scanned_memo.pdf      (3p: authentic rasterized scanned PDF — ZERO native text layer!)
  evaluation/documents/heldout_manual.pdf    (5p: unseen hardware manual, wiring diagram, cross-page table, derating plot)
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image as RLImage,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

OUT_DIR = Path(__file__).resolve().parent / "documents"
ASSETS_DIR = OUT_DIR / "_assets"


def _ensure_dirs() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def _save_fig(fig: plt.Figure, name: str, dpi: int = 200) -> Path:
    path = ASSETS_DIR / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Charts & diagrams (rendered as raster images so text-only RAG cannot cheat!)
# ---------------------------------------------------------------------------

def _make_financial_charts() -> tuple[Path, Path]:
    # Figure 1: Grouped bar chart — MRR by Product Line
    quarters = ["Q1", "Q2", "Q3", "Q4"]
    core = [31, 34, 37, 42]
    analytics = [14, 18, 23, 29]
    x = np.arange(len(quarters))
    w = 0.36

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    b1 = ax.bar(x - w / 2, core, w, label="Platform Core", color="#0f766e")
    b2 = ax.bar(x + w / 2, analytics, w, label="Analytics Add-on", color="#f59e0b")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.8,
                f"{h}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(quarters, fontsize=10)
    ax.set_ylabel("INR lakhs", fontsize=10)
    ax.set_ylim(0, 52)
    ax.set_title("Monthly Recurring Revenue (MRR) by Product Line — FY24-25", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p1 = _save_fig(fig, "fin_fig1_mrr.png")

    # Figure 2: Line chart — Operating Margin (%) vs Target
    margins = [14.2, 16.8, 19.1, 22.4]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.plot(quarters, margins, marker="o", linewidth=2.4, color="#1d4ed8", label="Actual Margin (%)")
    ax.axhline(18.0, color="#dc2626", linestyle="--", linewidth=1.6, label="Annual Target (18.0%)")
    for i, val in enumerate(margins):
        ax.annotate(f"{val:.1f}%", (quarters[i], val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("Operating Margin (%)", fontsize=10)
    ax.set_ylim(10, 26)
    ax.set_title("Quarterly Operating Margin vs Target — FY24-25", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p2 = _save_fig(fig, "fin_fig2_margin.png")
    return p1, p2


def _make_research_visuals() -> tuple[Path, Path]:
    # Figure 1: SpecEdge architecture diagram
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, label, fc="#e0f2fe", ec="#0369a1"):
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.15",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")

    def arrow(x1, y1, x2, y2, label="", ls="-", color="#334155"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", lw=1.5, ls=ls, color=color),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.16, label, ha="center", va="bottom", fontsize=7.5, color=color)

    box(0.2, 2.3, 1.5, 0.9, "Query\nEncoder", "#dbeafe", "#1d4ed8")
    box(2.2, 2.3, 1.5, 0.9, "Hybrid\nRouter", "#ccfbf1", "#0f766e")
    box(4.3, 3.5, 1.6, 0.85, "Quantized\nANN Index", "#fef3c7", "#b45309")
    box(4.3, 1.25, 1.6, 0.85, "Inverted\nBM25 Index", "#fef3c7", "#b45309")
    box(6.5, 2.3, 1.5, 0.9, "RRF Fusion\nGate", "#ede9fe", "#6d28d9")
    box(8.4, 2.3, 1.4, 0.9, "Adaptive\nReranker", "#dcfce7", "#15803d")
    box(3.8, 0.15, 3.2, 0.6, "Telemetry & Latency Bus", "#f1f5f9", "#475569")

    arrow(1.75, 2.75, 2.15, 2.75)
    arrow(3.75, 3.0, 4.25, 3.85)
    arrow(3.75, 2.5, 4.25, 1.7)
    arrow(5.95, 3.9, 6.48, 3.0)
    arrow(5.95, 1.68, 6.48, 2.5)
    arrow(8.05, 2.75, 8.35, 2.75)
    # Feedback loop arrow
    ax.annotate(
        "", xy=(2.95, 3.25), xytext=(7.25, 3.25),
        arrowprops=dict(arrowstyle="->", lw=1.4, ls="--", color="#dc2626", connectionstyle="arc3,rad=0.45"),
    )
    ax.text(5.1, 4.75, "Cache Miss Retry (max 1)", ha="center", va="center", fontsize=8, fontweight="bold", color="#b91c1c")
    arrow(7.25, 2.25, 6.4, 0.78, ls=":", color="#64748b")
    arrow(2.95, 2.25, 4.3, 0.78, ls=":", color="#64748b")
    ax.set_title("SpecEdge Pipeline Architecture", fontsize=11, fontweight="bold", pad=6)
    p1 = _save_fig(fig, "res_fig1_arch.png")

    # Figure 2: Latency vs QPS curve
    qps = [50, 100, 150, 200, 250, 300, 350, 400]
    bm25_lat = [6, 7, 8, 9, 11, 13, 15, 18]
    dense_lat = [22, 28, 36, 48, 62, 79, 98, 120]
    spec_lat = [11, 13, 14, 16, 18, 20, 22, 24]
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    ax.plot(qps, dense_lat, marker="s", color="#dc2626", lw=2.0, label="Dense MiniLM")
    ax.plot(qps, spec_lat, marker="o", color="#0f766e", lw=2.2, label="SpecEdge (Ours)")
    ax.plot(qps, bm25_lat, marker="^", color="#64748b", lw=1.8, linestyle="--", label="BM25 Baseline")
    ax.axhline(25, color="#f59e0b", linestyle=":", lw=1.4, label="SLA Target (25 ms)")
    ax.set_xlabel("Throughput (Queries / sec)")
    ax.set_ylabel("p95 Latency (ms)")
    ax.set_ylim(0, 135)
    ax.set_title("p95 Latency vs Throughput on Jetson Orin Nano", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p2 = _save_fig(fig, "res_fig2_latency.png")
    return p1, p2


def _make_manual_visuals() -> tuple[Path, Path]:
    # Figure 1: H-400 Inverter Power Conversion Block Diagram
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def blk(x, y, w, h, text, fc="#ecfeff", ec="#0e7490"):
        ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.1", facecolor=fc, edgecolor=ec, lw=1.5)
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0f172a")

    def arr(x1, y1, x2, y2, ls="-", color="#334155"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.4, ls=ls, color=color))

    blk(0.15, 2.3, 1.15, 0.9, "PV\nArray", "#fef9c3", "#a16207")
    blk(1.6, 2.3, 1.25, 0.9, "DC\nDisconnect", "#fee2e2", "#b91c1c")
    blk(3.15, 2.3, 1.35, 0.9, "MPPT Boost\nStage", "#e0f2fe", "#0369a1")
    blk(4.8, 2.3, 1.3, 0.9, "DC-Link Bus\n(750 V)", "#ede9fe", "#6d28d9")
    blk(6.4, 2.3, 1.35, 0.9, "IGBT Inverter\nBridge", "#e0f2fe", "#0369a1")
    blk(8.05, 2.3, 1.2, 0.9, "LCL Output\nFilter", "#dcfce7", "#15803d")
    blk(9.55, 2.3, 1.25, 0.9, "AC Utility\nGrid", "#f1f5f9", "#334155")
    blk(4.2, 0.5, 3.0, 0.85, "DSP Controller\n(PWM Control & Fault Relay)", "#ffedd5", "#c2410c")

    arr(1.34, 2.75, 1.57, 2.75)
    arr(2.89, 2.75, 3.12, 2.75)
    arr(4.54, 2.75, 4.77, 2.75)
    arr(6.14, 2.75, 6.37, 2.75)
    arr(7.79, 2.75, 8.02, 2.75)
    arr(9.29, 2.75, 9.52, 2.75)
    # PWM dashed lines
    arr(4.9, 1.38, 3.82, 2.26, ls="--", color="#c2410c")
    arr(6.5, 1.38, 7.07, 2.26, ls="--", color="#c2410c")
    ax.text(3.85, 1.65, "PWM-A", fontsize=7, color="#9a3412", fontweight="bold")
    ax.text(6.95, 1.65, "PWM-B", fontsize=7, color="#9a3412", fontweight="bold")
    ax.set_title("Helios H-400 Power Conversion Stage", fontsize=11, fontweight="bold")
    p1 = _save_fig(fig, "man_fig1_wiring.png")

    # Figure 2: Output Power Derating Curve
    temps = [0, 25, 45, 50, 55, 60]
    pct = [100, 100, 100, 90, 80, 60]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.plot(temps, pct, marker="o", lw=2.3, color="#b91c1c")
    ax.fill_between(temps, pct, alpha=0.12, color="#ef4444")
    for t, p in zip(temps, pct):
        if t in (45, 55, 60):
            ax.annotate(f"{p}% ({int(40 * p / 100)} kW)", (t, p), textcoords="offset points", xytext=(-6, 8), fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Ambient Temperature (°C)")
    ax.set_ylabel("Rated Output Power (%)")
    ax.set_ylim(40, 115)
    ax.set_xlim(-2, 64)
    ax.set_title("H-400 Output Power Derating Curve (40 kW Nominal)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p2 = _save_fig(fig, "man_fig2_derating.png")
    return p1, p2


# ---------------------------------------------------------------------------
# PDF 1: Financial Report
# ---------------------------------------------------------------------------

def build_financial_report() -> Path:
    fig1, fig2 = _make_financial_charts()
    out_path = OUT_DIR / "financial_report.pdf"
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#0f172a"), spaceAfter=10)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#0f766e"), spaceBefore=8, spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.5, leading=14, spaceAfter=6)
    cap = ParagraphStyle("Cap", parent=styles["Normal"], fontSize=8.5, textColor=colors.HexColor("#475569"), spaceAfter=8)

    pw, ph = A4
    margin = 0.65 * inch
    single_frame = Frame(margin, margin, pw - 2 * margin, ph - 2 * margin, id="single")
    col_w = (pw - 2 * margin - 0.3 * inch) / 2.0
    col_left = Frame(margin, margin, col_w, ph - 2 * margin - 0.7 * inch, id="left")
    col_right = Frame(margin + col_w + 0.3 * inch, margin, col_w, ph - 2 * margin - 0.7 * inch, id="right")
    title_band = Frame(margin, ph - margin - 0.65 * inch, pw - 2 * margin, 0.65 * inch, id="band")

    def draw_header_footer(c: canvas.Canvas, doc: BaseDocTemplate) -> None:
        c.saveState()
        c.setFont("Helvetica", 8)
        c.setFillColor(colors.HexColor("#64748b"))
        c.drawString(margin, 0.35 * inch, "Aurelia Systems Ltd. — FY2024-25 Annual Financial Report")
        c.drawRightString(pw - margin, 0.35 * inch, f"Page {doc.page}")
        c.restoreState()

    doc = BaseDocTemplate(str(out_path), pagesize=A4)
    doc.addPageTemplates([
        PageTemplate(id="OneCol", frames=[single_frame], onPage=draw_header_footer),
        PageTemplate(id="TwoCol", frames=[title_band, col_left, col_right], onPage=draw_header_footer),
    ])

    story = []
    # Page 1: Executive Summary
    story.append(Paragraph("Aurelia Systems Ltd.", ParagraphStyle("Kicker", fontSize=11, textColor=colors.HexColor("#0f766e"), spaceAfter=4)))
    story.append(Paragraph("Annual Financial Report — FY2024–25", h1))
    story.append(Paragraph("Executive Summary", h2))
    story.append(Paragraph(
        "Aurelia Systems Ltd. delivered disciplined expansion throughout fiscal year 2024–25, closing with "
        "total recognized revenue of INR 291.0 lakhs and total regional operating expenses of INR 237.0 lakhs. "
        "Total full-time headcount across six operating regions reached 412 employees as of March 31, 2025.",
        body,
    ))
    story.append(Paragraph(
        "Growth was anchored by enterprise analytics adoption and stronger international renewals. Domestic "
        "operations contributed INR 176.2 lakhs while international customers accounted for INR 114.8 lakhs. "
        "Board dividend policy remained unchanged for the fiscal year, prioritizing R&D investment.",
        body,
    ))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph("Key Fiscal Highlights", h2))
    hl_data = [
        ["Metric", "FY2024-25 Actual", "Notes"],
        ["Total Revenue", "INR 291.0 lakhs", "Domestic + International combined"],
        ["Total Operating Expenses", "INR 237.0 lakhs", "Across 6 operating regions (Pages 4-5)"],
        ["Full-Time Headcount", "412", "As of March 31, 2025"],
        ["CEO", "Ananya Deshmukh", "Appointed April 2023"],
    ]
    hl_tab = Table(hl_data, colWidths=[2.1 * inch, 1.8 * inch, 2.7 * inch])
    hl_tab.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(hl_tab)

    # Page 2: Two-column Operations & Risk Notes
    story.append(NextPageTemplate("TwoCol"))
    story.append(PageBreak())
    story.append(Paragraph("Operational & Risk Notes (Two-Column Layout)", h2))
    story.append(FrameBreak())
    story.append(Paragraph(
        "<b>Regional Expansion.</b> In September 2024, Aurelia commissioned its new Pune R&D hub with "
        "68 engineers focused on distributed storage and real-time analytics. Annual cloud contract "
        "retention across enterprise clients stood at 94.2%, up 2.1 percentage points year-over-year. "
        "Customer onboarding turnaround improved from 18 business days to 11 business days after "
        "automating credential provisioning in Q2.",
        body,
    ))
    story.append(Paragraph(
        "<b>Capital Allocation.</b> Total capital expenditure for hardware testbeds and office fit-outs "
        "was INR 19.4 lakhs, funded entirely from operating cash flow with zero long-term debt.",
        body,
    ))
    story.append(FrameBreak())
    story.append(Paragraph(
        "<b>Regulatory Compliance.</b> The EU data residency mandate carries an internal readiness deadline "
        "of June 2026. Legal and infrastructure teams completed initial architecture reviews in January 2025 "
        "and selected Frankfurt as the primary EEA storage zone.",
        body,
    ))
    story.append(Paragraph(
        "<b>Supply-Chain Exposure.</b> Average semiconductor appliance lead time increased to 14 weeks "
        "during Q3 before stabilizing in late Q4. Dual-sourcing agreements with two regional distributors "
        "mitigated fulfillment delays for enterprise deployments.",
        body,
    ))

    # Page 3: Merged-header Quarterly Revenue Table
    story.append(NextPageTemplate("OneCol"))
    story.append(PageBreak())
    story.append(Paragraph("Table 1: Quarterly Revenue Breakdown (INR lakhs)", h2))
    rev_data = [
        ["Quarter", "Domestic", None, "International", None, "Total Revenue"],
        [None, "Units", "Revenue", "Units", "Revenue", "INR lakhs"],
        ["Q1", "420", "38.5", "110", "21.0", "59.5"],
        ["Q2", "455", "41.2", "135", "26.3", "67.5"],
        ["Q3", "490", "45.0", "150", "30.0", "75.0"],
        ["Q4", "540", "51.5", "185", "37.5", "89.0"],
        ["FY Total", "1,905", "176.2", "580", "114.8", "291.0"],
    ]
    rev_tab = Table(rev_data, colWidths=[1.05 * inch, 0.9 * inch, 1.15 * inch, 0.95 * inch, 1.15 * inch, 1.4 * inch])
    rev_tab.setStyle(TableStyle([
        ("SPAN", (0, 0), (0, 1)),
        ("SPAN", (1, 0), (2, 0)),
        ("SPAN", (3, 0), (4, 0)),
        ("BACKGROUND", (0, 0), (-1, 1), colors.HexColor("#1e293b")),
        ("TEXTCOLOR", (0, 0), (-1, 1), colors.white),
        ("FONTNAME", (0, 0), (-1, 1), "Helvetica-Bold"),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#e2e8f0")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.7, colors.HexColor("#64748b")),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(rev_tab)
    story.append(Spacer(1, 0.1 * inch))
    story.append(Paragraph("Note: All revenue values in Table 1 are expressed in INR lakhs. Units denote billed customer seats.", cap))

    # Page 4: Cross-page Table Part 1 (pushed toward lower half intentionally)
    story.append(PageBreak())
    story.append(Paragraph("Operating Expense Allocation", h2))
    story.append(Paragraph(
        "The following schedule summarizes regional operating expenses for FY2024–25 across all six "
        "geographic operating units. Due to schedule formatting, Table 2 spans Pages 4 and 5.",
        body,
    ))
    story.append(Spacer(1, 4.0 * inch))
    story.append(Paragraph("Table 2: Regional Operating Expenses FY2024-25 (INR lakhs)", h2))
    opex_p4 = [
        ["Region", "Headcount", "Salaries", "Cloud & Infra", "Total OpEx"],
        ["North", "84", "38.0", "9.5", "47.5"],
        ["West", "112", "52.0", "12.5", "64.5"],
        ["Central", "48", "21.5", "5.0", "26.5"],
    ]
    t_p4 = Table(opex_p4, colWidths=[1.5 * inch, 1.15 * inch, 1.25 * inch, 1.35 * inch, 1.35 * inch])
    t_p4.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.7, colors.HexColor("#64748b")),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(t_p4)

    # Page 5: Cross-page Table Part 2 (top of page, continued)
    story.append(PageBreak())
    story.append(Paragraph("Table 2 (continued): Regional Operating Expenses FY2024-25 (INR lakhs)", h2))
    opex_p5 = [
        ["Region", "Headcount", "Salaries", "Cloud & Infra", "Total OpEx"],
        ["South", "96", "44.0", "11.0", "55.0"],
        ["East", "42", "18.5", "4.5", "23.0"],
        ["APAC-Remote", "30", "15.0", "5.5", "20.5"],
    ]
    t_p5 = Table(opex_p5, colWidths=[1.5 * inch, 1.15 * inch, 1.25 * inch, 1.35 * inch, 1.35 * inch])
    t_p5.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.7, colors.HexColor("#64748b")),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(t_p5)
    story.append(Spacer(1, 0.25 * inch))
    story.append(Paragraph(
        "Accounting Policy Note: Salaries include base compensation and employer statutory contributions. "
        "Cloud & Infra reflects production compute, storage, and managed database billing. Regional totals "
        "must be summed across Pages 4 and 5 to obtain consolidated operating expenses.",
        body,
    ))

    # Page 6: Visual Charts (raster images only!)
    story.append(PageBreak())
    story.append(Paragraph("Visual Performance Summary", h2))
    story.append(RLImage(str(fig1), width=6.2 * inch, height=3.1 * inch))
    story.append(Paragraph("Figure 1: Monthly Recurring Revenue (MRR) by product line across Q1–Q4 (INR lakhs).", cap))
    story.append(Spacer(1, 0.2 * inch))
    story.append(RLImage(str(fig2), width=6.2 * inch, height=2.8 * inch))
    story.append(Paragraph("Figure 2: Quarterly operating margin percentage compared against the 18.0% annual target.", cap))

    doc.build(story)
    return out_path


# ---------------------------------------------------------------------------
# PDF 2: Two-column Research Paper
# ---------------------------------------------------------------------------

def build_research_paper() -> Path:
    fig1, fig2 = _make_research_visuals()
    out_path = OUT_DIR / "research_paper.pdf"
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("RH1", parent=styles["Heading1"], fontSize=15, alignment=1, spaceAfter=6)
    h2 = ParagraphStyle("RH2", parent=styles["Heading2"], fontSize=11.5, textColor=colors.HexColor("#1d4ed8"), spaceBefore=6, spaceAfter=4)
    body = ParagraphStyle("RBody", parent=styles["Normal"], fontSize=9.0, leading=13, spaceAfter=5)
    cap = ParagraphStyle("RCap", parent=styles["Normal"], fontSize=8.3, textColor=colors.HexColor("#475569"), spaceAfter=6)

    pw, ph = A4
    margin = 0.6 * inch
    col_w = (pw - 2 * margin - 0.28 * inch) / 2.0
    title_band = Frame(margin, ph - margin - 1.85 * inch, pw - 2 * margin, 1.85 * inch, id="rtitle")
    c_left = Frame(margin, margin, col_w, ph - 2 * margin - 1.95 * inch, id="rl")
    c_right = Frame(margin + col_w + 0.28 * inch, margin, col_w, ph - 2 * margin - 1.95 * inch, id="rr")
    single = Frame(margin, margin, pw - 2 * margin, ph - 2 * margin, id="rsingle")

    def footer(c: canvas.Canvas, doc: BaseDocTemplate) -> None:
        c.saveState()
        c.setFont("Helvetica", 8)
        c.setFillColor(colors.HexColor("#64748b"))
        c.drawString(margin, 0.35 * inch, "SpecEdge Technical Report (2025)")
        c.drawRightString(pw - margin, 0.35 * inch, f"Page {doc.page}")
        c.restoreState()

    doc = BaseDocTemplate(str(out_path), pagesize=A4)
    doc.addPageTemplates([
        PageTemplate(id="PaperP1", frames=[title_band, c_left, c_right], onPage=footer),
        PageTemplate(id="PaperFull", frames=[single], onPage=footer),
    ])

    story = [
        Paragraph("Adaptive Speculative Indexing for Low-Latency Edge Retrieval", h1),
        Paragraph("R. Kulkarni, S. Menon, and T. Sato — Embedded Systems & IR Lab", ParagraphStyle("Auth", alignment=1, fontSize=9, textColor=colors.HexColor("#475569"))),
        Spacer(1, 0.12 * inch),
        Paragraph("<b>Abstract.</b> Deploying hybrid lexical-semantic retrieval on resource-constrained edge nodes poses strict latency and memory budgets. SpecEdge introduces a quantized routing gate coupled with a bounded cache-miss retry loop, reducing memory footprint by 18.4% versus FP32 dense indices while preserving retrieval quality.", body),
        FrameBreak(),
        Paragraph("1. Introduction", h2),
        Paragraph("Modern industrial assistants execute document search directly on embedded GPUs without round-trip cloud dependency. Pure lexical retrieval underperforms on paraphrased technical queries, whereas unquantized dense encoders routinely violate sub-25 ms tail-latency targets under concurrent workloads.", body),
        Paragraph("SpecEdge addresses this bottleneck by partitioning candidate generation across a quantized approximate nearest-neighbor (ANN) index and an inverted BM25 store. Candidates are combined through a reciprocal-rank fusion gate before lightweight reranking.", body),
        FrameBreak(),
        Paragraph("2. Problem Setup & Hardware", h2),
        Paragraph("All edge measurements were executed on an NVIDIA Jetson Orin Nano (8 GB unified memory) running FP16 inference kernels. Before optimization, the unquantized dense baseline exhibited a p99 latency of 412 ms at 250 queries per second, failing real-time operator guidelines.", body),
        Paragraph("Our design enforces a strict SLA ceiling of 25 ms at p95 latency while supporting up to 400 concurrent queries per second. Notably, SpecEdge requires zero task-specific fine-tuning on downstream corpora.", body),
    ]

    # Page 2: Architecture Diagram
    story.append(NextPageTemplate("PaperFull"))
    story.append(PageBreak())
    story.append(Paragraph("3. System Architecture", h2))
    story.append(Paragraph("Figure 1 depicts the end-to-end SpecEdge retrieval pipeline, including the parallel index branches and bounded retry feedback path.", body))
    story.append(Spacer(1, 0.15 * inch))
    story.append(RLImage(str(fig1), width=6.6 * inch, height=3.48 * inch))
    story.append(Paragraph("Figure 1: SpecEdge Pipeline Architecture connecting encoder, router, parallel indices, fusion gate, and reranker.", cap))

    # Page 3: Merged Header Benchmark Table
    story.append(PageBreak())
    story.append(Paragraph("4. Experimental Evaluation", h2))
    story.append(Paragraph("Table 1 compares SpecEdge against BM25 and Dense MiniLM baselines on MS-MARCO and SciFact.", body))
    res_data = [
        ["Model", "MS-MARCO", None, "SciFact", None],
        [None, "MRR@10", "Recall@10", "NDCG@10", "Latency (ms)"],
        ["BM25 Baseline", "0.228", "0.614", "0.665", "9.4"],
        ["Dense MiniLM", "0.341", "0.782", "0.692", "28.7"],
        ["SpecEdge (Ours)", "0.389", "0.846", "0.748", "15.2"],
    ]
    rt = Table(res_data, colWidths=[1.8 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch, 1.3 * inch])
    rt.setStyle(TableStyle([
        ("SPAN", (0, 0), (0, 1)),
        ("SPAN", (1, 0), (2, 0)),
        ("SPAN", (3, 0), (4, 0)),
        ("BACKGROUND", (0, 0), (-1, 1), colors.HexColor("#1d4ed8")),
        ("TEXTCOLOR", (0, 0), (-1, 1), colors.white),
        ("FONTNAME", (0, 0), (-1, 1), "Helvetica-Bold"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.7, colors.HexColor("#64748b")),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(rt)

    # Page 4: Latency vs Throughput curve & Conclusion
    story.append(PageBreak())
    story.append(Paragraph("5. Throughput Scaling & Conclusion", h2))
    story.append(RLImage(str(fig2), width=6.2 * inch, height=3.0 * inch))
    story.append(Paragraph("Figure 2: p95 latency versus query throughput measured on Jetson Orin Nano against the 25 ms SLA target.", cap))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(
        "Conclusion: SpecEdge achieves an 18.4% index memory reduction relative to FP32 dense storage "
        "while improving MS-MARCO MRR@10 from 0.341 to 0.389 and holding p95 latency below 25 ms across "
        "the entire tested load range up to 400 QPS.",
        body,
    ))

    doc.build(story)
    return out_path


# ---------------------------------------------------------------------------
# PDF 3: Authentic Scanned Memo (ZERO native text layer!)
# ---------------------------------------------------------------------------

def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _add_scan_texture(img: Image.Image, angle: float, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.asarray(img, dtype=np.int16)
    noise = rng.normal(0, 4.5, size=arr.shape).astype(np.int16)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
    out = Image.fromarray(noisy)
    out = out.rotate(angle, expand=False, fillcolor=(244, 241, 232))
    return out.filter(ImageFilter.GaussianBlur(radius=0.35))


def build_scanned_memo() -> Path:
    W, H = 1240, 1754  # ~150 DPI A4
    f_title = _load_font(38, bold=True)
    f_h = _load_font(28, bold=True)
    f_b = _load_font(24, bold=False)
    f_bb = _load_font(24, bold=True)
    f_sm = _load_font(20, bold=False)

    # Page 1: Memo text
    p1 = Image.new("RGB", (W, H), (249, 246, 238))
    d = ImageDraw.Draw(p1)
    d.rectangle([70, 70, W - 70, 165], fill=(30, 41, 59))
    d.text((100, 95), "NORTHBRIDGE LOGISTICS — INTERNAL AUDIT MEMO", font=f_title, fill=(255, 255, 255))
    d.text((90, 220), "Reference ID:  NB-2025-17", font=f_bb, fill=(20, 20, 20))
    d.text((90, 265), "Date:          14 February 2025", font=f_b, fill=(20, 20, 20))
    d.text((90, 310), "Lead Reviewer: Priya Nair", font=f_b, fill=(20, 20, 20))
    d.text((90, 355), "Subject:       Cold-Storage Bay 4 Compliance Review", font=f_b, fill=(20, 20, 20))
    d.line([90, 420, W - 90, 420], fill=(90, 90, 90), width=3)

    d.text((90, 470), "1. Primary Finding", font=f_h, fill=(15, 118, 110))
    lines = [
        "During the overnight audit window on 08 February 2025, the primary",
        "temperature sensor in Warehouse Bay 4 drifted +3.4 C above the",
        "permitted operating band of 2 C to 8 C for a continuous duration",
        "of 6 hours. Backup alarm relays triggered on schedule, preventing",
        "spoilage of priority medical shipments.",
        "",
        "2. Mandatory Remediation",
        "Facility engineering must replace Sensor Unit S-409 and submit",
        "recalibration certificates no later than 31 March 2025.",
    ]
    y = 530
    for ln in lines:
        d.text((90, y), ln, font=f_bb if ln.startswith("2.") else f_b, fill=(25, 25, 25))
        y += 48
    # Stamp box
    d.rectangle([760, 1280, 1130, 1410], outline=(185, 28, 28), width=5)
    d.text((805, 1320), "SCANNED COPY", font=f_h, fill=(185, 28, 28))
    p1 = _add_scan_texture(p1, angle=-0.9, seed=11)

    # Page 2: Scanned Vendor Table
    p2 = Image.new("RGB", (W, H), (249, 246, 238))
    d = ImageDraw.Draw(p2)
    d.text((90, 110), "3. Vendor Audit Summary (Q4 Inspection)", font=f_h, fill=(15, 118, 110))
    rows = [
        ("Vendor", "Score", "Open Findings", "Status"),
        ("ColdChain Pro", "92", "1", "Compliant"),
        ("FrostLine Freight", "74", "4", "Remediation Required"),
        ("ArcticCrate Ltd", "88", "2", "Conditional Pass"),
    ]
    xs = [90, 420, 580, 810, 1150]
    y0 = 210
    rh = 76
    for r_i, row in enumerate(rows):
        yy = y0 + r_i * rh
        bg = (30, 41, 59) if r_i == 0 else ((255, 255, 255) if r_i % 2 else (240, 244, 248))
        fg = (255, 255, 255) if r_i == 0 else (20, 20, 20)
        d.rectangle([xs[0], yy, xs[-1], yy + rh], fill=bg, outline=(70, 70, 70), width=2)
        for c_i, val in enumerate(row):
            if c_i > 0:
                d.line([xs[c_i], yy, xs[c_i], yy + rh], fill=(70, 70, 70), width=2)
            d.text((xs[c_i] + 18, yy + 22), val, font=f_bb if r_i == 0 else f_b, fill=fg)
    d.text((90, 580), "Policy Clause 4.2:", font=f_bb, fill=(185, 28, 28))
    d.text((90, 630), "Any vendor scoring below 80 points must complete a full", font=f_b, fill=(25, 25, 25))
    d.text((90, 675), "re-audit within 45 days of memo issuance.", font=f_b, fill=(25, 25, 25))
    p2 = _add_scan_texture(p2, angle=0.7, seed=22)

    # Page 3: Scanned incident bar chart
    months = ["Sep", "Oct", "Nov", "Dec", "Jan"]
    counts = [5, 3, 8, 4, 2]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    bars = ax.bar(months, counts, color="#334155", width=0.55)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.18, f"{int(b.get_height())}", ha="center", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 10)
    ax.set_ylabel("Logged Incidents")
    ax.set_title("Monthly Cold-Chain Incidents (Sep 2024 - Jan 2025)", fontsize=12, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="#f9f6ee")
    plt.close(fig)
    chart_im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    chart_im = chart_im.resize((1040, 590), Image.Resampling.LANCZOS)

    p3 = Image.new("RGB", (W, H), (249, 246, 238))
    d = ImageDraw.Draw(p3)
    d.text((90, 110), "4. Monthly Incident Trend", font=f_h, fill=(15, 118, 110))
    p3.paste(chart_im, (100, 220))
    d.text((100, 845), "Note: Incident logs include temperature drifts exceeding 15 minutes.", font=f_sm, fill=(60, 60, 60))
    p3 = _add_scan_texture(p3, angle=-0.5, seed=33)

    # Embed purely as raster JPEG pages -> zero native text layer!
    out_path = OUT_DIR / "scanned_memo.pdf"
    c = canvas.Canvas(str(out_path), pagesize=A4)
    pw, ph = A4
    for idx, im in enumerate((p1, p2, p3), start=1):
        tmp_jpg = ASSETS_DIR / f"scan_p{idx}.jpg"
        im.save(tmp_jpg, format="JPEG", quality=88)
        c.drawImage(str(tmp_jpg), 0, 0, width=pw, height=ph)
        c.showPage()
    c.save()
    return out_path


# ---------------------------------------------------------------------------
# PDF 4: Held-Out Operations Manual (unseen domain!)
# ---------------------------------------------------------------------------

def build_heldout_manual() -> Path:
    fig1, fig2 = _make_manual_visuals()
    out_path = OUT_DIR / "heldout_manual.pdf"
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("MH1", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#7c2d12"), spaceAfter=10)
    h2 = ParagraphStyle("MH2", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#0e7490"), spaceBefore=8, spaceAfter=5)
    body = ParagraphStyle("MBody", parent=styles["Normal"], fontSize=9.5, leading=13.5, spaceAfter=6)
    cap = ParagraphStyle("MCap", parent=styles["Normal"], fontSize=8.3, textColor=colors.HexColor("#475569"), spaceAfter=6)

    pw, ph = A4
    margin = 0.6 * inch
    single = Frame(margin, margin, pw - 2 * margin, ph - 2 * margin, id="msingle")
    col_w = (pw - 2 * margin - 0.3 * inch) / 2.0
    m_band = Frame(margin, ph - margin - 0.65 * inch, pw - 2 * margin, 0.65 * inch, id="mband")
    m_left = Frame(margin, margin, col_w, ph - 2 * margin - 0.7 * inch, id="mleft")
    m_right = Frame(margin + col_w + 0.3 * inch, margin, col_w, ph - 2 * margin - 0.7 * inch, id="mright")

    def footer(c: canvas.Canvas, doc: BaseDocTemplate) -> None:
        c.saveState()
        c.setFont("Helvetica", 8)
        c.setFillColor(colors.HexColor("#64748b"))
        c.drawString(margin, 0.35 * inch, "Helios Power — H-400 Grid Inverter Operations Manual")
        c.drawRightString(pw - margin, 0.35 * inch, f"Page {doc.page}")
        c.restoreState()

    doc = BaseDocTemplate(str(out_path), pagesize=A4)
    doc.addPageTemplates([
        PageTemplate(id="ManOne", frames=[single], onPage=footer),
        PageTemplate(id="ManTwo", frames=[m_band, m_left, m_right], onPage=footer),
    ])

    story = [
        Paragraph("Helios H-400 Grid Inverter", h1),
        Paragraph("Operations, Safety & Maintenance Manual (Rev 4.2)", h2),
        Paragraph("1. Electrical Specifications & Safety Limits", h2),
        Paragraph(
            "The Helios H-400 is a three-phase 40 kW nominal string inverter housed inside an IP65 outdoor "
            "enclosure. Maximum permissible DC input voltage is 1,100 V DC; exceeding this limit voids "
            "warranty protection and risks permanent capacitor damage. Certified operating ambient temperature "
            "range is -25 C to +60 C.",
            body,
        ),
        Paragraph(
            "Warning: Wait at least 10 minutes after turning off the DC disconnect switch before opening "
            "the service cover so internal DC-link capacitors discharge below 50 V.",
            body,
        ),
    ]

    # Page 2: Two-column troubleshooting
    story.append(NextPageTemplate("ManTwo"))
    story.append(PageBreak())
    story.append(Paragraph("2. Field Troubleshooting Guide", h2))
    story.append(FrameBreak())
    story.append(Paragraph(
        "<b>Fault E104 — Grid Over-Frequency.</b> Triggered when AC utility frequency exceeds 51.5 Hz "
        "for more than 200 milliseconds. Verify local utility stability, check grid code profile settings, "
        "and allow automatic reconnection after frequency stabilizes inside 49.5–50.5 Hz.",
        body,
    ))
    story.append(Paragraph(
        "<b>Fault E207 — Low Insulation Resistance.</b> Triggered when string insulation resistance falls "
        "below 100 kOhm prior to sunrise relay closure. Technicians MUST perform lock-out/tag-out isolation "
        "before inspecting PV conduit seals for moisture ingress.",
        body,
    ))
    story.append(FrameBreak())
    story.append(Paragraph(
        "<b>Fault E312 — Fan Stall Alert.</b> Indicates cooling fan tachometer dropped below 400 RPM "
        "while heatsink temperature exceeded 68 C. Clear debris from rear louvers and re-test.",
        body,
    ))
    story.append(Paragraph(
        "<b>Fault E401 — Ground Fault Detected.</b> Shut down the inverter immediately and inspect AC/DC "
        "surge arresters and earth continuity (< 1.5 Ohm) before attempting restart.",
        body,
    ))

    # Page 3: Wiring Block Diagram
    story.append(NextPageTemplate("ManOne"))
    story.append(PageBreak())
    story.append(Paragraph("3. Power Conversion Block Diagram", h2))
    story.append(RLImage(str(fig1), width=6.7 * inch, height=3.16 * inch))
    story.append(Paragraph("Figure 1: Helios H-400 internal power conversion path and DSP PWM control lines.", cap))

    # Page 4: Cross-page Maintenance Table Part 1
    story.append(PageBreak())
    story.append(Paragraph("4. Preventive Maintenance Schedule", h2))
    story.append(Paragraph("Adhere to the inspection intervals listed in Table 1 spanning Pages 4 and 5.", body))
    story.append(Spacer(1, 3.8 * inch))
    story.append(Paragraph("Table 1: Preventive Maintenance Checklist", h2))
    mt1 = [
        ["Task", "Interval", "Acceptance Spec"],
        ["Terminal Torque Check", "Semi-Annual", "6.5 Nm"],
        ["Air Intake Filter Cleaning", "Quarterly", "Dry compressed air"],
        ["Firmware Hash Verification", "Annual", "v4.2 or newer"],
    ]
    t1 = Table(mt1, colWidths=[2.5 * inch, 1.5 * inch, 2.7 * inch])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0e7490")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.7, colors.HexColor("#64748b")),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(t1)

    # Page 5: Cross-page Table Part 2 + Derating Curve
    story.append(PageBreak())
    story.append(Paragraph("Table 1 (continued): Preventive Maintenance Checklist", h2))
    mt2 = [
        ["Task", "Interval", "Acceptance Spec"],
        ["DC Surge Arrester Inspection", "Annual", "Replace if indicator red"],
        ["Cooling Fan Bearing Check", "Every 2 Years", "Acoustic < 52 dB"],
        ["Insulation Resistance Test", "Annual", "> 1 MOhm"],
    ]
    t2 = Table(mt2, colWidths=[2.5 * inch, 1.5 * inch, 2.7 * inch])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0e7490")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.7, colors.HexColor("#64748b")),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(t2)
    story.append(Spacer(1, 0.35 * inch))
    story.append(Paragraph("5. Thermal Power Derating", h2))
    story.append(RLImage(str(fig2), width=6.1 * inch, height=2.76 * inch))
    story.append(Paragraph("Figure 2: Continuous output power derating percentage vs ambient temperature (40 kW nominal).", cap))

    doc.build(story)
    return out_path


def main() -> None:
    _ensure_dirs()
    paths = [
        build_financial_report(),
        build_research_paper(),
        build_scanned_memo(),
        build_heldout_manual(),
    ]
    for p in paths:
        print(f"Generated: {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
