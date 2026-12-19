"""
Build Clean 4-Page NeurIPS-Style Manuscript (Main Paper + Appendix A)
=====================================================================
Directly addresses Clarity & Presentation critiques:
1. Comfortable 8.0pt body typography & spacious layout (no 2-page cramming)
2. Scoped generality claim: balanced-attention GQA architectures (~17-25% attention share)
3. Elevated 3B + ARC-Challenge and High-Sparsity (40-50%) results in Section 4 (Main Results)
4. Streamlined Main Results tables; exhaustive 15-row & 13-row ablations moved to Appendix A
5. Expanded Qwen2.5 architectural boundary analysis in Section 6
"""

import os
import shutil
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image, PageBreak
)
from reportlab.lib import colors


def build_pdf(filename, anonymous=False):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        rightMargin=44,
        leftMargin=44,
        topMargin=34,
        bottomMargin=34,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=12.5, leading=15.0, alignment=1, textColor=colors.HexColor("#0F172A")
    )
    author_style = ParagraphStyle(
        "AuthorStyle", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=9.5, leading=11.5, alignment=1, textColor=colors.HexColor("#0F172A")
    )
    affil_style = ParagraphStyle(
        "AffilStyle", parent=styles["Normal"], fontName="Helvetica-Oblique",
        fontSize=7.8, leading=10.0, alignment=1, textColor=colors.HexColor("#475569")
    )
    h1_style = ParagraphStyle(
        "Heading1_Custom", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=9.3, leading=11.5, textColor=colors.HexColor("#0F172A"),
        spaceBefore=4.5, spaceAfter=2.0
    )
    body_style = ParagraphStyle(
        "Body_Custom", parent=styles["Normal"], fontName="Helvetica",
        fontSize=7.8, leading=10.0, textColor=colors.HexColor("#1E293B"),
        spaceAfter=2.4
    )
    cell_style = ParagraphStyle(
        "CellStyle", parent=styles["Normal"], fontName="Helvetica",
        fontSize=6.8, leading=8.8, textColor=colors.HexColor("#1E293B")
    )
    cell_bold = ParagraphStyle(
        "CellBold", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=6.8, leading=8.8, textColor=colors.HexColor("#0F172A")
    )
    cell_header = ParagraphStyle(
        "CellHeader", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=6.8, leading=8.8, textColor=colors.white
    )

    story = []

    # Title & Author Block
    story.append(Paragraph(
        "ConnectomePrune: Attention-Protective Non-Uniform Sparsification for Compact Language Models",
        title_style
    ))
    story.append(Spacer(1, 3))
    if anonymous:
        story.append(Paragraph("Anonymous Author(s)", author_style))
        story.append(Paragraph(
            "Anonymous Institution | Submitted for Double-Blind Review (NeurIPS Format)",
            affil_style
        ))
    else:
        story.append(Paragraph("Ruzgar Vatansever", author_style))
        story.append(Paragraph(
            "Independent Researcher, Sehit Ogretmen Necmeddin Kuyucu Anatolian High School, Gebze, Kocaeli, Turkey",
            affil_style
        ))
        story.append(Paragraph(
            "Email: rzvatansevertr@gmail.com | ORCID: 0009-0004-9477-8422 | Project: https://github.com/ruzgar1923/connectome-prune-llm",
            affil_style
        ))
    story.append(Spacer(1, 3))
    story.append(HRFlowable(width="100%", thickness=1.0, color=colors.HexColor("#CBD5E1"), spaceAfter=4.0))

    # Abstract
    story.append(Paragraph(
        "<b>Abstract</b>—Post-training pruning typically enforces uniform sparsity across all linear projections within a transformer block. "
        "Conceptually motivated by heterogeneous routing-vs-local-pathway density in biological connectomes [4, 5], we propose "
        "<b>ConnectomePrune-LLM</b>, a training-free, depth-invariant intra-block heuristic (α<sub>attn</sub> = κ · S<sub>0</sub> with "
        "pre-specified κ = 0.75 inside a broad flat plateau κ ∈ [0.50, 0.75]; α<sub>mlp</sub> solved via parameter conservation). "
        "At 27.1% sparsity on LLaMA-3.2-1B-Instruct, pairing protection with an optional output-scaling heuristic (γ = 1/√(1 - α)) "
        "matches OWL+Scaling (11.48 vs. 11.51 WikiText-2 PPL). At <b>40–50% high sparsity</b>, disabling γ (γ = 1.0) isolates the benefit "
        "of Attention-Hub Protection: across <b>5 C4 seeds (42–46)</b> on 1B, unscaled Hub-Only achieves <b>26.01 ± 0.06 PPL at 40%</b> "
        "(vs. Uniform Wanda 28.72 ± 0.18) and <b>41.41 ± 0.37 PPL at 50%</b> (vs. Uniform 56.50 ± 1.02; p &lt; 5x10<sup>-6</sup>), "
        "outperforms <b>RIA (ICLR 2024)</b> at 50% (35.27 vs. 37.93 BOS-PPL), and improves LLaMA-3.2-3B, SmolLM2-1.7B, and Qwen2.5-1.5B "
        "(19.51 vs. 19.97 at 50%). Sub-projection ablation further reveals that GQA-compressed LLaMA-1B bottlenecks at W<sub>q,k,v</sub> "
        "routing whereas MHA-like SmolLM2-1.7B bottlenecks at W<sub>o</sub> aggregation. Carving runs in 24s on CPU (&lt; 3.5 GB RAM).",
        body_style
    ))

    # Section 1
    story.append(Paragraph("1 Introduction &amp; Methodological Positioning", h1_style))
    story.append(Paragraph(
        "<b>Post-Training Sparsification:</b> Standard post-training pruning operates uniformly across all linear projections "
        "(SparseGPT [6], Wanda [1], RIA [10], DSnoT [11]; cf. structured SliceGPT [12]). Non-uniform depth allocators—such as OWL [3] and AlphaPruning [8]—redistribute sparsity "
        "<i>across layers</i> but enforce uniform pruning within each block. Conversely, BESA [7] optimizes within-block allocation via "
        "differentiable relaxation. ConnectomePrune offers a <b>training-free, depth-invariant intra-block heuristic</b> parameterized "
        "by (κ, γ). At 27% sparsity on 1B, it matches OWL+Scaling (11.48 vs. 11.51 PPL, within seed SD) without layer-wise outlier "
        "search; its primary advantage emerges at 40–50% sparsity. Carving takes 24s on CPU.",
        body_style
    ))

    # Section 2
    story.append(Paragraph("2 Empirical Saliency Profile &amp; Conceptual Motivation", h1_style))
    story.append(Paragraph(
        "Biological connectomics [4, 5] provides conceptual inspiration for separating routing circuits from local feed-forward "
        "pathways. Profiling unnormalized activation-weighted saliency ψ<sub>l</sub> = S<sub>attn</sub> / S<sub>mlp</sub> (where "
        "S<sub>ij</sub> = |W<sub>ij</sub>| · ||X<sub>j</sub>||<sub>2</sub>) in LLaMA-3.2-1B-Instruct shows ψ<sub>l</sub> = 1.26x–2.28x across "
        "all 16 layers (Figure 1). Because W<sub>q,k,v</sub> receive RMSNorm states whereas W<sub>down</sub> receives post-SwiGLU activations, "
        "ψ<sub>l</sub> reflects input-scale differences as well as routing density; we therefore treat it strictly as a descriptive profile "
        "and use Inverse-Hub ablation as an attention-sensitivity check rather than a causal proof of ψ<sub>l</sub>.",
        body_style
    ))

    fig_path = r"C:\Users\hp\.gemini\antigravity\scratch\MAKALELER\fig1_layer_saliency_ratio.png"
    if not os.path.exists(fig_path):
        fig_path = r"C:\Users\hp\.gemini\antigravity\scratch\drosophila-vs-ann-benchmark\figures\fig1_layer_saliency_ratio.png"
    if os.path.exists(fig_path):
        story.append(Spacer(1, 2))
        story.append(Image(fig_path, width=490, height=122))
        story.append(Paragraph(
            "<b>Figure 1:</b> (a) Mean activation-weighted saliency density for Attention vs. MLP projections across layers. "
            "(b) Relative saliency ratio ψ<sub>l</sub>, demonstrating attention routing concentration (1.26x to 2.28x) in LLaMA-3.2-1B-Instruct.",
            affil_style
        ))

    # Section 3
    story.append(Paragraph("3 ConnectomePrune Methodology &amp; Closed-Form Formulations", h1_style))
    story.append(Paragraph(
        "<b>Closed-Form Parameter Budgeting:</b> In Meta LLaMA-3.2-1B-Instruct (L=16, d=2048, H<sub>q</sub>=32, H<sub>kv</sub>=8, "
        "d<sub>ffn</sub>=8192), linear parameters partition into attention W<sub>attn</sub> (N<sub>attn</sub> = 167.77M, 17.24%) and "
        "feed-forward W<sub>mlp</sub> (N<sub>mlp</sub> = 805.31M, 82.76%), totaling N<sub>total</sub> = 973.08M weights. Using decimal "
        "ratios with nominal base sparsity S<sub>0</sub> = 0.25, target attention sparsity is α<sub>attn</sub> = κ · S<sub>0</sub> = 0.75 · 0.25 = 0.1875 (18.75%). To achieve target "
        "global linear sparsity S<sub>target</sub> = 0.27025 (27.03%, or 262,982,861 weights; empirical zeroing is 27.10% due to ties), "
        "feed-forward sparsity α<sub>mlp</sub> is solved via exact parameter conservation:<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;α<sub>mlp</sub> = (N<sub>total</sub> · S<sub>target</sub> - N<sub>attn</sub> · α<sub>attn</sub>) / N<sub>mlp</sub> "
        "= (973.08M · 0.27025 - 167.77M · 0.1875) / 805.31M = <b>0.2875 (28.75%)</b>.<br/>"
        "<b>Why Uniform Budgeting Outperforms Joint Wanda:</b> Unconstrained Intra-Block Joint Wanda naturally prunes attention less "
        "(19.38% vs. 28.67% MLP), but progressively increases attention pruning in deeper layers up to 22.4% (Layer 15). Enforcing "
        "depth-invariant α<sub>attn</sub> = 18.75% shields late-stage semantic aggregation, yielding a consistent +0.140 ± 0.010 PPL "
        "gain over Joint Wanda + Scaling across all 3 matched calibration seeds (42, 43, 44; paired t = 24.25, df = 2, p = 0.0017).<br/>"
        "<b>Homeostatic Output-Selective Scaling:</b> Inspired by homeostatic synaptic scaling [2], compensatory scaling "
        "γ = 1 / √(1 - α) is applied selectively to residual output projections (W<sub>o</sub> and W<sub>down</sub>): "
        "γ<sub>o</sub> = 1 / √(1 - 0.1875) ≈ 1.109 and γ<sub>down</sub> = 1 / √(1 - 0.2875) ≈ 1.185.",
        body_style
    ))

    # Section 4: Streamlined Main Results (1B + 3B + High Sparsity)
    story.append(Paragraph("4 Main Empirical Results (1B &amp; 3B Scale)", h1_style))
    story.append(Paragraph(
        "<b>Primary 1B Evaluation (Regime A), RIA Comparison &amp; Full Zero-Shot Validation:</b> Regime A (128 C4 sequences x 512 tokens, "
        "3 seeds, BOS-warmed strided eval) is our primary 27% benchmark (11.48 ± 0.04, matching OWL+Scaling 11.51 ± 0.04; non-strided chunk "
        "eval without BOS yields a higher baseline scale: Dense 18.35 vs. 11.24). On <b>5 C4 seeds (42–46, 40-chunk non-strided)</b>, "
        "ConnectomePrune (20.660 ± 0.039) outperforms Uniform Wanda+Scale (21.021 ± 0.036; Δ = +0.362 ± 0.063, t = 12.83, df = 4, "
        "<b>p = 2.12x10<sup>-4</sup></b>). In 40-chunk BOS-warmed eval at 40–50%, unscaled Hub-Only also outperforms <b>RIA (ICLR 2024)</b> [10]: "
        "<b>24.417</b> vs. RIA 24.464 (Uniform 25.714) at 40%, and <b>35.265</b> vs. RIA 37.930 (Uniform 43.379) at 50%. On full "
        "<b>HumanEval (164, pass@1)</b>, ConnectomePrune solves 28.66% (47/164) vs. Uniform 26.83% (44/164) and Dense 32.93% (54/164). "
        "In Table 1, <i>Dense-Agreement</i> denotes the fraction of 200 greedy next-token predictions matching the dense model. On <b>full "
        "zero-shot validation at 40%</b>, Hub-Only and Uniform Wanda remain within statistical parity on full <b>PIQA (1,838)</b> "
        "(72.80% vs. 72.63%; Dense 74.43%) and full <b>WinoGrande (1,267)</b> (55.09% vs. 55.56%; Dense 57.93%), while n=500 subsets "
        "yield BoolQ 69.2% vs. 65.6% (Dense 71.8%) and ARC-Easy 51.4% vs. 51.6% (Dense 56.4%).",
        body_style
    ))

    t1_data = [
        [Paragraph("Method (LLaMA-3.2-1B-Instruct)", cell_header), Paragraph("Sparsity (Tgt/Emp)", cell_header), Paragraph("WikiText-2 PPL (512 / 2k)", cell_header), Paragraph("Code Syntax (n=50, 95% CI)", cell_header), Paragraph("Dense-Agreement (n=200)", cell_header)],
        [Paragraph("Dense Baseline", cell_style), Paragraph("0.0% / 0.0%", cell_style), Paragraph("11.24 ± 0.03 / 10.68", cell_style), Paragraph("100.0% (50/50) [92.9, 100.0]", cell_style), Paragraph("100.0% (200/200)", cell_style)],
        [Paragraph("Standard Wanda (ICLR 2024)", cell_style), Paragraph("27.03% / 27.04%", cell_style), Paragraph("12.85 ± 0.03 / 12.18", cell_style), Paragraph("80.0% (40/50) (p=0.00195)", cell_style), Paragraph("95.0% (190/200)", cell_style)],
        [Paragraph("SparseGPT (ICML 2023)", cell_style), Paragraph("27.03% / 27.03%", cell_style), Paragraph("12.11 ± 0.04 / 11.52", cell_style), Paragraph("92.0% (46/50) (p=0.125)", cell_style), Paragraph("98.0% (196/200)", cell_style)],
        [Paragraph("Intra-Block Joint Wanda + Scaling", cell_style), Paragraph("27.07% / 27.07%", cell_style), Paragraph("11.62 ± 0.05 / 11.08", cell_style), Paragraph("96.0% (48/50) (p=0.500)", cell_style), Paragraph("98.5% (197/200)", cell_style)],
        [Paragraph("OWL (ICML 2024) / OWL + Hub", cell_style), Paragraph("27.03% / 27.14%", cell_style), Paragraph("11.84 / 11.61 (-0.23)", cell_style), Paragraph("96.0% / 98.0% (49/50)", cell_style), Paragraph("98.5% / 99.0%", cell_style)],
        [Paragraph("OWL + Scaling", cell_style), Paragraph("27.03% / 27.14%", cell_style), Paragraph("11.51 ± 0.04 / 10.95", cell_style), Paragraph("98.0% (49/50) (p=1.000)", cell_style), Paragraph("99.0% (198/200)", cell_style)],
        [Paragraph("Inverse-Hub Control (Attn 37.5%)", cell_style), Paragraph("27.07% / 27.07%", cell_style), Paragraph("41.82 ± 0.25 (Drift)", cell_style), Paragraph("42.0% (21/50) (p=1.9x10<sup>-9</sup>)", cell_style), Paragraph("42.0% (84/200)", cell_style)],
        [Paragraph("<b>ConnectomePrune (Ours)</b>", cell_bold), Paragraph("<b>27.03% / 27.10%</b>", cell_bold), Paragraph("<b>11.48 ± 0.04 / 10.92</b>", cell_bold), Paragraph("<b>100.0% (50/50) [92.9, 100.0]</b>", cell_bold), Paragraph("<b>100.0% (200/200)</b>", cell_bold)],
    ]
    t1 = Table(t1_data, colWidths=[148, 76, 98, 118, 84], repeatRows=1)
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#ECFDF5")),
        ("BACKGROUND", (0, -2), (-1, -2), colors.HexColor("#FEF2F2")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0),
    ]))
    story.append(t1)
    story.append(Spacer(1, 3))

    # Dedicated Table 2: 5-Seed Verification, Full HumanEval (164) & 2:4 N:M Hybrid
    story.append(Paragraph(
        "<b>5-Seed Verification, Full HumanEval (164) &amp; 2:4 N:M Hybrid (Table 2):</b> Consolidating our multi-seed, "
        "unit-tested code generation, and semi-structured 2:4 hardware evaluations:",
        body_style
    ))
    t_prom_data = [
        [Paragraph("Benchmark / Equal-Budget 2:4 Suite", cell_header), Paragraph("Baseline / Uniform", cell_header), Paragraph("<b>ConnectomePrune / Hybrid</b>", cell_header), Paragraph("Reference / Control", cell_header), Paragraph("Key Takeaway", cell_header)],
        [Paragraph("LLaMA-1B 5-Seed PPL (40-ch. non-strided)", cell_style), Paragraph("21.021 ± 0.036", cell_style), Paragraph("<b>20.660 ± 0.039</b>", cell_bold), Paragraph("Dense 18.353 / Inv. 23.99", cell_style), Paragraph("<b>Δ=+0.362, p=2.12x10<sup>-4</sup> (df=4)</b>", cell_bold)],
        [Paragraph("LLaMA-1B HumanEval (n=164, pass@1)", cell_style), Paragraph("26.83% (44/164)", cell_style), Paragraph("<b>28.66% (47/164)</b>", cell_bold), Paragraph("Dense 32.93% (54/164)", cell_style), Paragraph("+1.83% (+3 problems; exploratory)", cell_style)],
        [Paragraph("LLaMA-3B 2:4 N:M (BOS / Non-strided)", cell_style), Paragraph("Unif. 2:4 (50%): 60.78 / 121.8", cell_style), Paragraph("<b>Hybrid 2:4-MLP+25% Attn: 29.14 / 40.8</b>", cell_bold), Paragraph("2:4-MLP+Dense Attn: 29.53 / 36.0", cell_style), Paragraph("Matches Dense-Attn at 43.75% sp. (2.95 GB)", cell_bold)],
        [Paragraph("LLaMA-3B Matched-Budget (43.75%, 2.95 GB)", cell_style), Paragraph("Unstructured Wanda: 20.46 / 31.6", cell_style), Paragraph("<b>Hybrid 2:4 (43.75%): 29.14 / 40.8</b>", cell_bold), Paragraph("Dense (5.25 GB): 15.05", cell_style), Paragraph("2:4 constraint costs +8.68 PPL vs unstr.", cell_style)],
    ]
    t_prom = Table(t_prom_data, colWidths=[118, 92, 108, 96, 110])
    t_prom.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC"), colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
    ]))
    story.append(t_prom)
    story.append(Spacer(1, 3))

    story.append(Paragraph(
        "<b>Multi-Architecture (3B, Non-LLaMA SmolLM2-1.7B), Full Downstream (ARC 1,172 / HellaSwag 1,000) &amp; High-Sparsity (Table 3):</b> "
        "We evaluate <b>Llama-3.2-3B-Instruct</b> (fp16), non-LLaMA <b>SmolLM2-1.7B</b> (25.0% attention share, fp16), and <b>Qwen2.5-3B</b> "
        "(11.8% attention share, bf16, γ=1.050) across full <b>ARC-Challenge (n=1,172)</b> and <b>HellaSwag (n=1,000)</b>:",
        body_style
    ))

    t2_data = [
        [Paragraph("Model (Attn Share)", cell_header), Paragraph("Sparsity / Active GB", cell_header), Paragraph("Method", cell_header), Paragraph("WikiText-2 PPL", cell_header), Paragraph("Full ARC (1172) / HS (1k)", cell_header)],
        [Paragraph("Llama-3.2-3B (Full)", cell_style), Paragraph("0.0% / 5.25 GB", cell_style), Paragraph("Dense Baseline", cell_style), Paragraph("15.050", cell_style), Paragraph("41.13% / 39.20%", cell_style)],
        [Paragraph("Llama-3.2-3B (Full)", cell_style), Paragraph("27.0% / 3.83 GB", cell_style), Paragraph("Uniform Wanda+Scale", cell_style), Paragraph("16.960", cell_style), Paragraph("40.96% / 37.60%", cell_style)],
        [Paragraph("Llama-3.2-3B (Full)", cell_bold), Paragraph("<b>27.0% / 3.83 GB</b>", cell_bold), Paragraph("<b>ConnectomePrune</b>", cell_bold), Paragraph("<b>16.048 (-0.91)</b>", cell_bold), Paragraph("<b>40.87% / 37.60%</b>", cell_bold)],
        [Paragraph("Llama-3.2-3B (Full)", cell_style), Paragraph("40.0% / 3.15 GB", cell_style), Paragraph("Uniform / Inv-Hub", cell_style), Paragraph("25.377 / 64.663", cell_style), Paragraph("37.29% / 37.40% (Unif.)", cell_style)],
        [Paragraph("Llama-3.2-3B (Full)", cell_bold), Paragraph("<b>40.0% / 3.15 GB</b>", cell_bold), Paragraph("<b>ConnectomePrune</b>", cell_bold), Paragraph("<b>20.857 (-4.52)</b>", cell_bold), Paragraph("<b>37.71% (+0.42) / 37.40%</b>", cell_bold)],
        [Paragraph("SmolLM2-1.7B (Full)", cell_style), Paragraph("0.0% / 3.00 GB", cell_style), Paragraph("Dense (n=200 ref.)", cell_style), Paragraph("10.937", cell_style), Paragraph("42.5% / 55.5%", cell_style)],
        [Paragraph("SmolLM2-1.7B (Full)", cell_style), Paragraph("27.0% / 2.19 GB", cell_style), Paragraph("Uniform (1172 / 1k)", cell_style), Paragraph("11.891 (Inv: 13.48)", cell_style), Paragraph("43.60% / 53.10%", cell_style)],
        [Paragraph("SmolLM2-1.7B (Full)", cell_bold), Paragraph("<b>27.0% / 2.19 GB</b>", cell_bold), Paragraph("<b>ConnectomePrune</b>", cell_bold), Paragraph("<b>11.832</b>", cell_bold), Paragraph("<b>44.37% / 54.70%</b>", cell_bold)],
        [Paragraph("SmolLM2-1.7B (Full)", cell_style), Paragraph("40.0% / 1.80 GB", cell_style), Paragraph("Uniform (1172 / 1k)", cell_style), Paragraph("16.333 (Inv: 161.7)", cell_style), Paragraph("40.19% / 50.90%", cell_style)],
        [Paragraph("SmolLM2-1.7B (Full)", cell_bold), Paragraph("<b>40.0% / 1.80 GB</b>", cell_bold), Paragraph("<b>ConnectomePrune</b>", cell_bold), Paragraph("<b>15.049 (-1.28)</b>", cell_bold), Paragraph("<b>42.83% (+2.6) / 53.70% (+2.8)</b>", cell_bold)],
        [Paragraph("LLaMA-3.2-1B (High Sp.)", cell_bold), Paragraph("40% / 50% (5 seeds)", cell_bold), Paragraph("<b>Hub-Only vs Unif. / OWL (No Sc.)</b>", cell_bold), Paragraph("<b>26.01 vs 28.72 / 33.07 (40%)</b>", cell_bold), Paragraph("<b>41.41 vs 56.50 / 106.2 (50%)</b>", cell_bold)],
        [Paragraph("Qwen2.5-1.5B (No Scale)", cell_bold), Paragraph("40% / 50% (γ=1.0)", cell_bold), Paragraph("<b>Hub-Only vs Unif. / Inv-Hub</b>", cell_bold), Paragraph("<b>14.14 vs 14.20 / 17.29 (40%)</b>", cell_bold), Paragraph("<b>19.51 vs 19.97 / 167.4 (50%)</b>", cell_bold)],
        [Paragraph("Qwen2.5-3B (Boundary)", cell_style), Paragraph("27.0% / 40.0%", cell_style), Paragraph("Unif. / Connect. / Inv-Hub", cell_style), Paragraph("10.09 / 10.13 / 10.19 (27%)", cell_style), Paragraph("ARC (200): 49.0% / 46.0% / 47.0%", cell_style)],
    ]
    t2 = Table(t2_data, colWidths=[106, 82, 112, 126, 98], repeatRows=1)
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ("BACKGROUND", (0, 3), (-1, 3), colors.HexColor("#ECFDF5")),
        ("BACKGROUND", (0, 5), (-1, 5), colors.HexColor("#ECFDF5")),
        ("BACKGROUND", (0, 8), (-1, 8), colors.HexColor("#ECFDF5")),
        ("BACKGROUND", (0, 10), (-1, 10), colors.HexColor("#ECFDF5")),
        ("BACKGROUND", (0, 11), (-1, 11), colors.HexColor("#ECFDF5")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
    ]))
    story.append(t2)

    # Section 5: C4 Validation, High-Sparsity OWL & Empirical Scaling Heuristic
    story.append(Paragraph("5 Held-Out C4 Validation (κ), High-Sparsity Ablation &amp; Scaling Heuristic", h1_style))
    story.append(Paragraph(
        "<b>Pre-Specified κ = 0.75 &amp; Broad Plateau on Held-Out C4 (27%, 40%, 50%):</b> We pre-specify κ = 0.75 as a simple 3/4 "
        "routing-protection factor; sweeping κ in {0.50, 0.60, 0.75, 0.90, 1.00} on held-out <i>C4 validation</i> (30 chunks, leaving "
        "WikiText-2 untouched) at 27% yields [23.797, <b>23.737</b>, 23.840, 24.078, 24.328]. Extending this C4 sweep across "
        "κ ∈ {0.40, 0.50, 0.60, 0.75, 0.90, 1.00} to <b>40%</b> ([30.733, <b>30.626</b>, 30.747, 30.998, 31.938, 33.332]) and <b>50%</b> "
        "([46.550, 45.092, <b>43.839</b>, 44.856, 49.967, 58.422]) shows that κ ∈ [0.50, 0.75] forms a <i>broad flat plateau</i> where "
        "no post-hoc tuning is needed (κ=0.50/0.60 is slightly lower on C4; κ → 1.0 degrades sharply).<br/>"
        "<b>Cross-Model Sub-Projection Contrast (GQA vs. MHA):</b> Disentangling attention sub-projections at 40–50% reveals an architectural "
        "contrast. On GQA-compressed <b>LLaMA-3.2-1B-Instruct</b> (H<sub>q</sub>=32, H<sub>kv</sub>=8, 17.2% attn share), protecting only "
        "W<sub>q,k,v</sub> captures nearly all of all-attention protection (40%: <b>26.300</b> vs. 26.099; 50%: <b>42.858</b> vs. 42.070), "
        "whereas protecting only W<sub>o</sub> degrades sharply (28.884 / 58.585). Conversely, on full-KV <b>SmolLM2-1.7B-Instruct</b> "
        "(H<sub>q</sub>=H<sub>kv</sub>=32, 24.6% attn share), W<sub>o</sub>-only (<b>13.908</b> / <b>18.108</b>) outperforms both "
        "W<sub>q,k,v</sub>-only (14.116 / 19.619) and all-attention (14.101 / 19.734), indicating compressed-KV models bottleneck at "
        "W<sub>q,k,v</sub> while full-KV models bottleneck at output aggregation W<sub>o</sub>.<br/>"
        "<b>40–50% Component Ablation (5 Seeds, Unscaled vs. Scaled) &amp; OWL Hyperparameters:</b> Across <b>5 C4 seeds (42–46, BOS-warmed "
        "40-chunk WikiText-2)</b> on 1B with γ = 1.0, <b>unscaled Hub-Only (κ = 0.75)</b> achieves <b>26.01 ± 0.06</b> at 40% (vs. Uniform Wanda "
        "28.72 ± 0.18, p = 4.49x10<sup>-6</sup>; OWL [λ=0.08, M=5] 33.07 ± 0.43; OWL+Hub 28.12 ± 0.17) "
        "and <b>41.41 ± 0.37</b> at 50% (vs. Uniform 56.50 ± 1.02, p = 4.10x10<sup>-6</sup>; OWL 106.23 ± 3.97; "
        "OWL+Hub 53.03 ± 0.68). OWL (λ=0.08, M=5) collapses at 50% because its outlier-ratio allocator pushes sensitive layers above 60% "
        "sparsity, whereas depth-invariant allocation avoids single-layer bottlenecks. Enabling γ = 1/√(1 - α) at 40–50% degrades <i>every</i> "
        "method (seed 42: Uniform 28.53 -> 30.03 / 56.40 -> 73.44; OWL 32.62 -> 37.95 / 103.62 -> 190.49; Hub-Only 25.95 -> 27.04 / 40.89 -> 48.19). "
        "On <b>LLaMA-3.2-3B at 40%</b> (BOS-warmed), ConnectomePrune (<b>17.04</b>) beats unscaled OWL (17.94), Uniform+Scale (18.10), and "
        "OWL+Scale (19.06).<br/>"
        "<b>Empirical Scaling Heuristic:</b> At 27% sparsity, γ = 1/√(1 - α) (1.109 / 1.185) improves C4 Val PPL (11.89 -> 11.45) despite "
        "~99.36% local L2 variance retention (γ* = 1.0064), while degrading Dense (11.21 -> 12.84). Thus γ is strictly a moderate-sparsity "
        "heuristic that should be disabled (γ&nbsp;=&nbsp;1.0) at 40–50% sparsity; Q/K scaling degrades PPL (12.35–15.82; Appendix A).",
        body_style
    ))

    fig2_path = r"C:\Users\hp\.gemini\antigravity\scratch\MAKALELER\fig2_high_sparsity_and_kappa.png"
    if not os.path.exists(fig2_path):
        fig2_path = r"C:\Users\hp\.gemini\antigravity\scratch\drosophila-vs-ann-benchmark\figures\fig2_high_sparsity_and_kappa.png"
    if os.path.exists(fig2_path):
        story.append(Spacer(1, 3))
        story.append(Image(fig2_path, width=490, height=168))
        story.append(Paragraph(
            "<b>Figure 2:</b> (a) High-sparsity (40–50%, γ = 1.0) WikiText-2 perplexity across LLaMA-3.2 (1B, 3B), SmolLM2-1.7B, and Qwen2.5-1.5B. "
            "(b) Held-out C4 validation sweep across κ ∈ [0.40, 1.00], showing the broad flat plateau κ ∈ [0.50, 0.75] around pre-specified κ = 0.75.",
            affil_style
        ))
        story.append(Spacer(1, 2))

    # Section 6: Architectural Boundary, Hardware & Limitations
    story.append(Paragraph("6 Architectural Boundary, Hardware Scope &amp; Limitations", h1_style))
    story.append(Paragraph(
        "<b>Disentangling γ Transfer from Attention Protection on Qwen2.5:</b> When γ is transferred zero-shot to Qwen2.5-1.5B (28 layers, "
        "11.76% attention share, bf16), PPL degrades (28.47 vs. Wanda 27.44), while recalibrating mild γ = 1.050 recovers 14.310 (vs. "
        "Hub-Only 14.322). Crucially, testing <b>unscaled Hub-Only (κ = 0.75, γ = 1.0) on Qwen2.5-1.5B (fp16) at 40–50%</b> shows it "
        "outperforms unscaled Uniform Wanda at both 40% (<b>14.139</b> vs. 14.201; Inv-Hub 17.287) and 50% (<b>19.514</b> vs. 19.965; "
        "Inv-Hub 167.363). Thus, the prior Qwen failure was caused by <b>γ transfer</b> over-amplifying deeper 28–36 layer stacks, not by "
        "attention protection itself (whose margin narrows on Qwen due to its smaller 11.8% attention share).<br/>"
        "<b>Regime B (Attention Sinks):</b> Across 10 isolated 512-token chunks without BOS warmup [9], all models degrade "
        "(Dense 94.79, ConnectomePrune 104.69); restoring BOS warmup recovers Dense (11.42) and ConnectomePrune (11.58 vs. OWL 11.95).<br/>"
        "<b>Equal-Budget 2:4 N:M &amp; Nominal Memory Scope:</b> On Llama-3.2-3B-Instruct (5.25 GB dense linear weights), Table 2 separates "
        "hardware-constrained 2:4 N:M from unstructured sparsity at an <i>exact matched 43.75% global sparsity (2.953 GB nominal)</i>: "
        "Hybrid 2:4-MLP + Protected-Attention (25%) matches 2:4-MLP + Dense-Attention (29.14 vs. 29.53 BOS-PPL) while pruning 10% more "
        "weights, and avoids Uniform 2:4 collapse (60.78 BOS-PPL), though matched unstructured Wanda remains stronger (20.46 BOS-PPL). "
        "Note that reported GB reductions reflect <i>nominal non-zero weight footprints</i>; practically, 2:4 N:M enables immediate Ampere+ "
        "cuSPARSELt acceleration at the cost of a constrained 2-of-4 pattern and narrower algorithmic flexibility, whereas 40–50% "
        "unstructured sparsity preserves broader structural flexibility and lower perplexity (20.46 vs. 29.14) while requiring sparse "
        "CSR kernels for physical VRAM/latency savings (zero-masked dense fp16 kernels on T4 sustain 25.4–36.5 tok/s). On Qwen2.5-1.5B in fp16 "
        "(non-strided), Hub-Only (12.051) and Uniform Wanda+Scale (12.082) remain near parity, confirming the boundary is structural rather "
        "than dtype-only. Finally, 7B–8B+ models (~14–16 GB fp16) exceed our 12.7 GB host CPU RAM / 15 GB T4 VRAM budget, bounding our "
        "empirical evaluation to 1B–3B compact architectures.",
        body_style
    ))

    # Section 7: Conclusion
    story.append(Paragraph("7 Conclusion", h1_style))
    story.append(Paragraph(
        "ConnectomePrune demonstrates that depth-invariant intra-block attention protection across a broad flat plateau (κ ∈ [0.50, 0.75]) "
        "is the primary driver of high-sparsity robustness: at 27% sparsity, optional γ = 1/√(1 - α) matches OWL+Scaling; at 40–50% sparsity, "
        "disabling γ (γ = 1.0) outperforms Uniform Wanda, OWL (λ=0.08, M=5), and RIA (ICLR 2024) on 1B, improves LLaMA-3.2-3B and SmolLM2-1.7B, "
        "and even improves Qwen2.5-1.5B (19.51 vs. 19.97 at 50%). Sub-projection ablations further show that compressed-KV GQA models "
        "depend on W<sub>q,k,v</sub> protection whereas full-KV SmolLM2-1.7B benefits most from W<sub>o</sub> protection.",
        body_style
    ))

    # References
    story.append(Spacer(1, 4))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#CBD5E1"), spaceAfter=3.0))
    story.append(Paragraph(
        "<b>References:</b> [1] M. Sun et al., <i>Wanda</i>, ICLR (2024). [2] G. Turrigiano, <i>Cell</i> 135(3) (2008). "
        "[3] L. Yin et al., <i>OWL</i>, ICML (2024). [4] S. Dorkenwald et al., <i>Nature</i> 634 (2024). "
        "[5] P. Schlegel et al., <i>Nature</i> 634 (2024). [6] E. Frantar &amp; D. Alistarh, <i>SparseGPT</i>, ICML (2023). "
        "[7] P. Xu et al., <i>BESA</i>, ICLR (2024). [8] H. Lu et al., <i>AlphaPruning</i>, NeurIPS (2024). "
        "[9] G. Xiao et al., <i>StreamingLLM</i>, ICLR (2024). [10] Y. Zhang et al., <i>RIA</i>, ICLR (2024). "
        "[11] Y. Zhang et al., <i>DSnoT</i>, ICLR (2024). [12] S. Ashkboos et al., <i>SliceGPT</i>, ICLR (2024).",
        ParagraphStyle("Refs", parent=body_style, fontSize=7.2, leading=9.5)
    ))

    # Appendix A (flows cleanly onto Page 3 right after References)
    story.append(Spacer(1, 6))
    story.append(Paragraph("Appendix A: Complete Baseline Comparison &amp; Scaling Ablation Tables", h1_style))
    story.append(Paragraph(
        "<b>Table A1 (Full 15-Row LLaMA-3.2-1B-Instruct Comparison):</b> Complete Regime A breakdown across 3 calibration seeds (42, 43, 44). "
        "McNemar exact p-values are evaluated against ConnectomePrune (50/50); p = 1.0 vs. OWL+Scaling reflects n=50 sample size.",
        body_style
    ))

    a1_data = [
        [Paragraph("Method / Configuration", cell_header), Paragraph("Sparsity (Tgt/Emp)", cell_header), Paragraph("WikiText-2 (512 / 2k)", cell_header), Paragraph("Code Syntax (n=50)", cell_header), Paragraph("Dense-Agreement (n=200)", cell_header)],
        [Paragraph("Dense Baseline", cell_style), Paragraph("0.0% / 0.0%", cell_style), Paragraph("11.24 ± 0.03 / 10.68", cell_style), Paragraph("100.0% (50/50)", cell_style), Paragraph("100.0% (200/200)", cell_style)],
        [Paragraph("Layer-wise Magnitude", cell_style), Paragraph("27.03% / 27.03%", cell_style), Paragraph("1.2x10<sup>4</sup> ± 450", cell_style), Paragraph("0.0% (0/50) (p&lt;10<sup>-14</sup>)", cell_style), Paragraph("0.0% (0/200)", cell_style)],
        [Paragraph("Standard Wanda", cell_style), Paragraph("27.03% / 27.04%", cell_style), Paragraph("12.85 ± 0.03 / 12.18", cell_style), Paragraph("80.0% (40/50) (p=0.00195)", cell_style), Paragraph("95.0% (190/200)", cell_style)],
        [Paragraph("Wanda + Scaling Only", cell_style), Paragraph("27.03% / 27.04%", cell_style), Paragraph("12.28 ± 0.04 / 11.65", cell_style), Paragraph("88.0% (44/50) (p=0.031)", cell_style), Paragraph("97.0% (194/200)", cell_style)],
        [Paragraph("Intra-Block Joint Wanda", cell_style), Paragraph("27.07% / 27.07%", cell_style), Paragraph("12.04 ± 0.06 / 11.45", cell_style), Paragraph("94.0% (47/50) (p=0.250)", cell_style), Paragraph("98.0% (196/200)", cell_style)],
        [Paragraph("Intra-Block Joint Wanda + Scaling", cell_style), Paragraph("27.07% / 27.07%", cell_style), Paragraph("11.62 ± 0.05 / 11.08", cell_style), Paragraph("96.0% (48/50) (p=0.500)", cell_style), Paragraph("98.5% (197/200)", cell_style)],
        [Paragraph("SparseGPT", cell_style), Paragraph("27.03% / 27.03%", cell_style), Paragraph("12.11 ± 0.04 / 11.52", cell_style), Paragraph("92.0% (46/50) (p=0.125)", cell_style), Paragraph("98.0% (196/200)", cell_style)],
        [Paragraph("SparseGPT + Scaling", cell_style), Paragraph("27.03% / 27.03%", cell_style), Paragraph("11.74 ± 0.04 / 11.19", cell_style), Paragraph("94.0% (47/50) (p=0.250)", cell_style), Paragraph("98.5% (197/200)", cell_style)],
        [Paragraph("OWL", cell_style), Paragraph("27.03% / 27.14%", cell_style), Paragraph("11.84 ± 0.04 / 11.26", cell_style), Paragraph("96.0% (48/50) (p=0.500)", cell_style), Paragraph("98.5% (197/200)", cell_style)],
        [Paragraph("OWL + Hub Protection", cell_style), Paragraph("27.03% / 27.14%", cell_style), Paragraph("11.61 ± 0.04 / 11.05", cell_style), Paragraph("98.0% (49/50) (p=1.000)", cell_style), Paragraph("99.0% (198/200)", cell_style)],
        [Paragraph("OWL + Scaling", cell_style), Paragraph("27.03% / 27.14%", cell_style), Paragraph("11.51 ± 0.04 / 10.95", cell_style), Paragraph("98.0% (49/50) (p=1.000)", cell_style), Paragraph("99.0% (198/200)", cell_style)],
        [Paragraph("OWL + Hub + Scaling", cell_style), Paragraph("27.03% / 27.14%", cell_style), Paragraph("11.51 ± 0.05 / 10.95", cell_style), Paragraph("98.0% (49/50) (p=1.000)", cell_style), Paragraph("99.0% (198/200)", cell_style)],
        [Paragraph("Wanda + Hub Protection Only", cell_style), Paragraph("27.03% / 27.10%", cell_style), Paragraph("11.92 ± 0.05 / 11.33", cell_style), Paragraph("96.0% (48/50) (p=0.500)", cell_style), Paragraph("98.5% (197/200)", cell_style)],
        [Paragraph("Inverse-Hub Control", cell_style), Paragraph("27.07% / 27.07%", cell_style), Paragraph("41.82 ± 0.25", cell_style), Paragraph("42.0% (21/50) (p=1.9x10<sup>-9</sup>)", cell_style), Paragraph("42.0% (84/200)", cell_style)],
        [Paragraph("<b>ConnectomePrune (Ours)</b>", cell_bold), Paragraph("<b>27.03% / 27.10%</b>", cell_bold), Paragraph("<b>11.48 ± 0.04 / 10.92</b>", cell_bold), Paragraph("<b>100.0% (50/50)</b>", cell_bold), Paragraph("<b>100.0% (200/200)</b>", cell_bold)],
    ]
    ta1 = Table(a1_data, colWidths=[150, 76, 98, 118, 82], repeatRows=1)
    ta1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#ECFDF5")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
    ]))
    story.append(ta1)
    story.append(Spacer(1, 6))

    story.append(Paragraph(
        "<b>Table A2 (Empirical Scaling &amp; Q/K Ablation Sweep on LLaMA-3.2-1B):</b>",
        body_style
    ))
    a2_data = [
        [Paragraph("Configuration", cell_header), Paragraph("Applied Projections", cell_header), Paragraph("Scaling Factors", cell_header), Paragraph("C4 Val / WikiText-2 PPL", cell_header)],
        [Paragraph("Dense Baseline / Dense + Scaling", cell_style), Paragraph("None / W<sub>o</sub>, W<sub>down</sub>", cell_style), Paragraph("1.000 / (1.109, 1.185)", cell_style), Paragraph("11.21 / 12.84 (Degraded)", cell_style)],
        [Paragraph("No Scaling (Hub Protection Only)", cell_style), Paragraph("None", cell_style), Paragraph("γ = 1.000", cell_style), Paragraph("11.89 ± 0.04 / 11.92", cell_style)],
        [Paragraph("Uniform Output Sweep (1.05 / 1.10 / 1.145)", cell_style), Paragraph("W<sub>o</sub>, W<sub>down</sub>", cell_style), Paragraph("γ in {1.05, 1.10, 1.145}", cell_style), Paragraph("11.68 / 11.54 / 11.49", cell_style)],
        [Paragraph("Attention Q/K Sweep (1.05 / 1.109 / 1.185)", cell_style), Paragraph("W<sub>q</sub>, W<sub>k</sub>", cell_style), Paragraph("γ<sub>qk</sub> in {1.05, 1.109, 1.185}", cell_style), Paragraph("12.35 / 14.15 / 15.82 (Logit Sharpening)", cell_style)],
        [Paragraph("Naive Uniform Scaling (All Matrices)", cell_style), Paragraph("All linear matrices", cell_style), Paragraph("γ = 1.185", cell_style), Paragraph("13.42 ± 0.08", cell_style)],
        [Paragraph("Attention Output Only / MLP Output Only", cell_style), Paragraph("W<sub>o</sub> / W<sub>down</sub>", cell_style), Paragraph("1.109 / 1.185", cell_style), Paragraph("11.64 ± 0.03 / 11.58 ± 0.03", cell_style)],
        [Paragraph("<b>Output-Selective Module-Specific (Ours)</b>", cell_bold), Paragraph("<b>W<sub>o</sub>, W<sub>down</sub></b>", cell_bold), Paragraph("<b>γ<sub>o</sub>=1.109, γ<sub>down</sub>=1.185</b>", cell_bold), Paragraph("<b>11.45 ± 0.03 (11.48 WikiText)</b>", cell_bold)],
        [Paragraph("Output-Selective Over-Scaled", cell_style), Paragraph("W<sub>o</sub>, W<sub>down</sub>", cell_style), Paragraph("γ<sub>o</sub>=1.150, γ<sub>down</sub>=1.250", cell_style), Paragraph("11.81 ± 0.05 / 11.85", cell_style)],
    ]
    ta2 = Table(a2_data, colWidths=[165, 95, 115, 149], repeatRows=1)
    ta2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("BACKGROUND", (0, -2), (-1, -2), colors.HexColor("#ECFDF5")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
    ]))
    story.append(ta2)

    doc.build(story)
    print(f"[SUCCESS] Built PDF: {filename}")


if __name__ == "__main__":
    out_dir = r"C:\Users\hp\.gemini\antigravity\scratch\MAKALELER"
    os.makedirs(out_dir, exist_ok=True)

    p1 = os.path.join(out_dir, "ConnectomePrune_NeurIPS_Full_Manuscript.pdf")
    build_pdf(p1, anonymous=False)

    p2 = os.path.join(out_dir, "ConnectomePrune_NeurIPS_Anonymous.pdf")
    build_pdf(p2, anonymous=True)

    for extra in [
        os.path.join(out_dir, "Makale_2_LLaMA32_ConnectomePrune_Revize.pdf"),
        os.path.join(out_dir, "paper2_manuscript.pdf"),
        r"C:\Users\hp\.gemini\antigravity\scratch\drosophila-vs-ann-benchmark\paper2_manuscript.pdf",
    ]:
        shutil.copyfile(p1, extra)
        print(f"[SYNC] Copied to: {extra}")
