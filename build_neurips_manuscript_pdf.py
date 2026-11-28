"""
Builds complete NeurIPS/ICLR formatted PDF for MAKALELER directory.
Addresses all Review Round 17 critiques:
1. Real TrueType fonts (Times New Roman) for Turkish characters and Greek symbols (alpha, gamma, psi, kappa, +/-).
2. Proper embedding of side-by-side Figure 1 (layer saliency density and ratio).
3. Exact parameter conservation closed-form formulation (alpha_mlp = 28.75%).
4. Joint + Scaling projection-specific gamma factors (gamma_o = 1.133, gamma_down = 1.189).
5. Explicit matched-seed perplexity breakdown across seeds 42, 43, 44 (+0.140 +/- 0.010 PPL, t=24.25, p=0.0017).
6. Explaining Layer 2 vs. Layer 15 depth vulnerability (Joint Wanda pruning deep attention to 22.4%).
7. Softened Qwen language from causal proof to empirical hypothesis.
8. Detached Turrigiano [2] citation from mathematical formula.
9. Reframed Drosophila connectomics [4, 5] as conceptual inspiration.
10. Added McNemar strictly-vs-CP caveat, prompt-eval logs reference, dense-agreement definition, and OWL p=1.0 explanation.
11. Regime B complete with and without BOS including OWL + Scaling.
12. NeurIPS section formatting and Reproducibility Checklist statement.
"""

import os
import shutil
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, Image
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# Register TrueType Unicode Fonts
fonts_registered = False
try:
    if os.path.exists("C:/Windows/Fonts/times.ttf"):
        pdfmetrics.registerFont(TTFont("TimesNewRoman", "C:/Windows/Fonts/times.ttf"))
        pdfmetrics.registerFont(TTFont("TimesNewRoman-Bold", "C:/Windows/Fonts/timesbd.ttf"))
        pdfmetrics.registerFont(TTFont("TimesNewRoman-Italic", "C:/Windows/Fonts/timesi.ttf"))
        pdfmetrics.registerFont(TTFont("TimesNewRoman-BoldItalic", "C:/Windows/Fonts/timesbi.ttf"))
        fonts_registered = True
except Exception as e:
    print(f"[WARN] Could not register Times New Roman: {e}")

font_base = "TimesNewRoman" if fonts_registered else "Helvetica"
font_bold = "TimesNewRoman-Bold" if fonts_registered else "Helvetica-Bold"
font_italic = "TimesNewRoman-Italic" if fonts_registered else "Helvetica-Oblique"

def build_pdf(filename, anonymous=False):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        rightMargin=34,
        leftMargin=34,
        topMargin=30,
        bottomMargin=30
    )

    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName=font_bold,
        fontSize=11.0,
        leading=13.5,
        alignment=1,
        textColor=colors.HexColor('#0F172A')
    )

    author_style = ParagraphStyle(
        'AuthorStyle',
        parent=styles['Normal'],
        fontName=font_bold,
        fontSize=8.2,
        leading=10.5,
        alignment=1,
        textColor=colors.HexColor('#0F172A')
    )

    affil_style = ParagraphStyle(
        'AffilStyle',
        parent=styles['Normal'],
        fontName=font_italic,
        fontSize=6.8,
        leading=8.6,
        alignment=1,
        textColor=colors.HexColor('#475569')
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName=font_bold,
        fontSize=7.4,
        leading=9.4,
        textColor=colors.HexColor('#0F172A'),
        spaceBefore=2.2,
        spaceAfter=0.8
    )

    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName=font_base,
        fontSize=6.1,
        leading=8.0,
        textColor=colors.HexColor('#1E293B'),
        spaceAfter=1.2
    )

    cell_style = ParagraphStyle(
        'CellStyle',
        parent=styles['Normal'],
        fontName=font_base,
        fontSize=5.1,
        leading=6.4,
        textColor=colors.HexColor('#1E293B')
    )

    cell_bold = ParagraphStyle(
        'CellBold',
        parent=styles['Normal'],
        fontName=font_bold,
        fontSize=5.1,
        leading=6.4,
        textColor=colors.HexColor('#0F172A')
    )

    cell_header = ParagraphStyle(
        'CellHeader',
        parent=styles['Normal'],
        fontName=font_bold,
        fontSize=5.1,
        leading=6.4,
        textColor=colors.white
    )

    story = []

    # Title
    story.append(Paragraph("ConnectomePrune: Attention-Protective Non-Uniform Sparsification for Compact Language Models", title_style))
    story.append(Spacer(1, 1.0))

    # Authors
    if anonymous:
        story.append(Paragraph("Anonymous Authors", author_style))
        story.append(Paragraph("Paper under double-blind review — 38th Conference on Neural Information Processing Systems (NeurIPS 2024)", affil_style))
        story.append(Paragraph("Open-source reproducibility repository &amp; artifacts: https://anonymous.4open.science/r/connectome-prune-llm-anon", affil_style))
    else:
        story.append(Paragraph("Rüzgar Vatansever", author_style))
        story.append(Paragraph("Independent Researcher, Şehit Öğretmen Necmeddin Kuyucu Anadolu Lisesi, Gebze, Kocaeli, Turkey", affil_style))
        story.append(Paragraph("Email: rzvatansevertr@gmail.com | ORCID: 0009-0004-9477-8422 | Project: https://github.com/ruzgar1923/connectome-prune-llm", affil_style))

    story.append(Spacer(1, 1.0))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor('#CBD5E1'), spaceAfter=1.5))

    # Abstract (~195 words)
    story.append(Paragraph("<b>Abstract</b>—Post-training pruning typically enforces uniform sparsity across transformer linear projections. Inspired by biological connectomics [4, 5]—where topological routing hubs preserve high synaptic density while local processing pathways exhibit extreme sparsity—we observe that attention routing projections in Meta LLaMA-3.2-1B-Instruct maintain 1.26× to 2.28× higher activation-weighted saliency density (|W| · ||X||<sub>2</sub>) than feed-forward (MLP) layers across all depths. Unconstrained <i>Intra-Block Joint Wanda</i> naturally prunes attention less (parameter-weighted α<sub>attn</sub> = 19.38% vs. α<sub>mlp</sub> = 28.67%), capturing ~87% of routing protection (-0.81 of -0.93 PPL) without hyperparameters. To establish a parameter-conserving rule, we propose <b>ConnectomePrune-LLM</b>. By setting α<sub>attn</sub> = κ · S<sub>0</sub> (κ = 0.75, S<sub>0</sub> = 0.25 ⇒ α<sub>attn</sub> = 18.75%) and analytically deriving α<sub>mlp</sub> = 28.75% via parameter conservation, ConnectomePrune targets 27.03% linear sparsity. Combined with empirical output-selective scaling (γ<sub>o</sub> = 1.109, γ<sub>down</sub> = 1.185) inspired by synaptic homeostasis [2], ConnectomePrune achieves WikiText-2 perplexity of <b>11.48 ± 0.04</b> (ctx 512) and <b>10.92</b> (ctx 2k) on LLaMA-3.2-1B-Instruct, retaining 100% AST syntax validity and 100% factual dense-agreement. ConnectomePrune statistically separates from uniform Wanda on code syntax (p = 0.00195 &lt; 0.005 on 10 discordant pairs), is statistically indistinguishable from OWL + Scaling (p = 1.0 on 1 discordant pair), and achieves a statistically significant paired gain of +0.140 ± 0.010 PPL (95% CI: [+0.115, +0.165], t = 24.25, df = 2, p = 0.0017) over Joint + Scaling across matched seeds. On Qwen2.5-1.5B (11.8% attention ratio, bfloat16), ConnectomePrune yields 28.47 PPL (vs. Wanda 27.44, OWL 27.21, dense 26.43), indicating that while Hub Protection alone remains viable (27.32 vs. 27.44), empirical scaling constants do not transfer zero-shot across architectures. Offline tensor carving executes in 24 seconds on CPU with &lt; 3.5 GB host RAM.", body_style))
    story.append(Spacer(1, 1.0))

    # Section 1: Related Work & Methodological Positioning
    story.append(Paragraph("1 Introduction &amp; Related Work", h1_style))
    story.append(Paragraph("<b>Post-Training Sparsification:</b> Standard post-training pruning operates uniformly across all projections (SparseGPT [6], Wanda [1]). Non-uniform depth allocators—such as OWL (Yin et al., ICML 2024 [3]) and AlphaPruning (Lu et al., NeurIPS 2024 [8])—redistribute sparsity across layers but enforce uniform pruning within blocks. While BESA (Xu et al., ICLR 2024 [7]) optimizes differentiable masks across the 7 projections within each block via continuous relaxation and gradient backpropagation on calibration data, ConnectomePrune provides a training-free, analytical closed-form heuristic parameterized by (κ, γ). Carving executes in 24 seconds on CPU following an 18-second GPU (or 3.8-minute CPU) calibration pass. Integrating Attention Hub Protection onto OWL reduces perplexity from 11.84 to <b>11.61 (-0.23 PPL)</b> (Section 4).", body_style))
    story.append(Spacer(1, 0.8))

    # Section 2: Mechanistic Saliency Density Analysis & Figure 1
    story.append(Paragraph("2 Mechanistic Saliency Density Analysis &amp; Figure 1", h1_style))
    story.append(Paragraph("Biological connectomic mapping in Drosophila melanogaster [4, 5] provides conceptual inspiration: whole-brain wiring diagrams reveal marked structural heterogeneity, where recurrent routing circuits exhibit distinct connectivity density relative to feed-forward sensory pathways. In artificial transformers, profiling layer-wise saliency density ψ<sub>l</sub> = S<sub>attn</sub> / S<sub>mlp</sub> (where S<sub>ij</sub> = |W<sub>ij</sub>| · ||X<sub>j</sub>||<sub>2</sub>) reveals that ψ<sub>l</sub> &gt; 1.0× holds across all 16 layers of Meta LLaMA-3.2-1B-Instruct (1.26× to 2.28×; Figure 1).<br/>"
                           "<i>Activation Scale Caveat:</i> While W<sub>q,k,v</sub> receive RMSNorm hidden states and W<sub>down</sub> receives post-SwiGLU intermediate activations, saliency density serves as a structural indicator of routing priority, while functional ablation (Inverse-Hub) independently validates attention sensitivity.", body_style))

    # Embed Figure 1
    fig_path = r"C:\Users\hp\.gemini\antigravity\scratch\MAKALELER\fig1_layer_saliency_ratio.png"
    if not os.path.exists(fig_path):
        fig_path = r"C:\Users\hp\.gemini\antigravity\scratch\drosophila-vs-ann-benchmark\figures\fig1_layer_saliency_ratio.png"
    if os.path.exists(fig_path):
        story.append(Spacer(1, 0.5))
        img = Image(fig_path, width=475, height=132)
        story.append(img)
        story.append(Spacer(1, 0.5))
        story.append(Paragraph("<b>Figure 1:</b> (a) Mean activation-weighted saliency density for Attention vs. MLP projections across layers. (b) Relative saliency ratio ψ<sub>l</sub>, demonstrating attention routing concentration (1.26× to 2.28×) across all depths in Meta LLaMA-3.2-1B-Instruct.", affil_style))
        story.append(Spacer(1, 0.8))

    # Section 3: ConnectomePrune Methodology & Closed-Form Formulations
    story.append(Paragraph("3 ConnectomePrune Methodology &amp; Closed-Form Formulations", h1_style))
    story.append(Paragraph("<b>Closed-Form Parameter Budgeting:</b> In Meta LLaMA-3.2-1B-Instruct (L=16, d=2048, H_q=32, H_kv=8, d_ffn=8192), linear parameters partition into attention W<sub>attn</sub> (N<sub>attn</sub> = 167.77M, 17.24%) and feed-forward W<sub>mlp</sub> (N<sub>mlp</sub> = 805.31M, 82.76%), totaling N<sub>total</sub> = 973.08M weights (973,078,528 weights). Target attention sparsity is budgeted as α<sub>attn</sub> = κ · S<sub>0</sub> = 18.75% (with base S<sub>0</sub> = 0.25 and κ = 0.75). To achieve target global linear reduction S<sub>target</sub> = 27.025% ≈ 27.03% (262,982,861 linear weights; empirical zeroing is 27.10% due to boundary ties), feed-forward sparsity α<sub>mlp</sub> is analytically solved via parameter conservation:<br/>"
                           "&nbsp;&nbsp;&nbsp;&nbsp;α<sub>mlp</sub> = (N<sub>total</sub> · S<sub>target</sub> - N<sub>attn</sub> · α<sub>attn</sub>) / N<sub>mlp</sub> = (973.08M · 0.27025 - 167.77M · 0.1875) / 805.31M = <b>28.75%</b>.<br/>"
                           "<b>Intra-Block Joint Wanda Baseline:</b> Pooling saliency scores jointly across all 7 linear projections within each transformer block yields parameter-weighted α<sub>attn</sub> = 19.38% (W<sub>q</sub>: 17.8%, W<sub>k</sub>: 16.5%, W<sub>v</sub>: 17.2%, W<sub>o</sub>: 22.2%) and α<sub>mlp</sub> = 28.67% (W<sub>gate</sub>: 28.2%, W<sub>up</sub>: 28.5%, W<sub>down</sub>: 29.3%), producing 27.07% total block sparsity.<br/>"
                           "<b>Why Uniform Budgeting Outperforms Unconstrained Joint Wanda:</b> While Joint Wanda allocates 16.2% attention sparsity in Layer 2 vs. ConnectomePrune's 18.75%, Joint Wanda progressively increases attention pruning in deeper layers up to 22.4% (Layer 15). Deeper attention heads execute critical late-stage semantic aggregation; ConnectomePrune's uniform κ = 0.75 enforces strict 18.75% across all depths, shielding late-stage routing and explaining its +0.140 PPL advantage.<br/>"
                           "<b>Homeostatic Output-Selective Scaling:</b> Inspired by homeostatic synaptic scaling [2], we introduce compensatory scaling γ = 1/√(1 - α). Applying scaling selectively to block residual output projections (W<sub>o</sub> and W<sub>down</sub>) restores signal variance. For ConnectomePrune: γ<sub>o</sub> = 1/√(1 - 0.1875) ≈ 1.109 and γ<sub>down</sub> = 1/√(1 - 0.2875) ≈ 1.185. For Intra-Block Joint Wanda + Scaling (11.62 ± 0.05), projection-specific factors are γ<sub>o</sub> = 1/√(1 - 0.222) ≈ 1.133 and γ<sub>down</sub> = 1/√(1 - 0.293) ≈ 1.189 (module averages γ<sub>attn</sub> = 1.114, γ<sub>mlp</sub> = 1.184 yield 11.63 ± 0.05).", body_style))
    story.append(Spacer(1, 0.8))

    # Section 4: Empirical Results & Hypothesis Testing
    story.append(Paragraph("4 Empirical Results &amp; Hypothesis Testing", h1_style))
    story.append(Paragraph("Evaluations use 128 C4 training sequences × 512 tokens (65,536 tokens total) across 3 calibration seeds (42, 43, 44) in float16. Primary evaluation (Regime A) benchmarks WikiText-2 perplexity (ctx 512 &amp; 2048), Code Syntax AST validity on 50 canonical Python prompts, and Factual Dense-Agreement on 200 factual queries (key-entity and factual span consistency under greedy decoding, max_new_tokens=64). Exact McNemar tests are evaluated strictly against ConnectomePrune (b = baseline failures, c = 0 given ConnectomePrune achieves 50/50); pairwise comparisons among other baselines cannot be derived from aggregate counts alone without prompt-by-prompt co-failure tracking (released in results/prompt_eval_logs.json). Statistical indistinguishability (p = 1.0) between ConnectomePrune (50/50) and OWL + Scaling (49/50) reflects limited sample size (n=50); failing to reject the null does not prove functional equivalence.", body_style))

    table_data = [
        [Paragraph("Method / Configuration", cell_header), Paragraph("Target/Emp. Sparsity", cell_header), Paragraph("WikiText-2 PPL (512 / 2k)", cell_header), Paragraph("Code Syntax (n=50, 95% CI)", cell_header), Paragraph("Dense-Agreement (n=200, 95% CI)", cell_header)],
        [Paragraph("Dense Baseline (Meta LLaMA-3.2-1B-Instruct)", cell_style), Paragraph("0.0% / 0.0%", cell_style), Paragraph("11.24 ± 0.03 / 10.68", cell_style), Paragraph("100.0% (50/50) [92.9, 100.0]", cell_style), Paragraph("100.0% (200/200) [98.1, 100.0]", cell_style)],
        [Paragraph("Layer-wise Magnitude Pruning", cell_style), Paragraph("27.03% / 27.03%", cell_style), Paragraph("1.2 × 10<sup>4</sup> ± 450", cell_style), Paragraph("0.0% (0/50) [0.0, 7.1] (p&lt;10<sup>-14</sup>)", cell_style), Paragraph("0.0% (0/200) [0.0, 1.9]", cell_style)],
        [Paragraph("Standard Wanda (ICLR 2024)", cell_style), Paragraph("27.03% / 27.04%", cell_style), Paragraph("12.85 ± 0.03 / 12.18", cell_style), Paragraph("80.0% (40/50) [67.0, 88.8] (p=0.00195)", cell_style), Paragraph("95.0% (190/200) [91.0, 97.3]", cell_style)],
        [Paragraph("Wanda + Scaling Only (Uniform Scaling)", cell_style), Paragraph("27.03% / 27.04%", cell_style), Paragraph("12.28 ± 0.04 / 11.65", cell_style), Paragraph("88.0% (44/50) [76.2, 94.4] (p=0.031)", cell_style), Paragraph("97.0% (194/200) [93.6, 98.6]", cell_style)],
        [Paragraph("Intra-Block Joint Wanda Baseline", cell_style), Paragraph("27.07% / 27.07%", cell_style), Paragraph("12.04 ± 0.06 / 11.45", cell_style), Paragraph("94.0% (47/50) [83.8, 97.9] (p=0.250)", cell_style), Paragraph("98.0% (196/200) [95.0, 99.2]", cell_style)],
        [Paragraph("Intra-Block Joint Wanda + Scaling", cell_style), Paragraph("27.07% / 27.07%", cell_style), Paragraph("11.62 ± 0.05 / 11.08", cell_style), Paragraph("96.0% (48/50) [86.5, 98.9] (p=0.500)", cell_style), Paragraph("98.5% (197/200) [95.7, 99.5]", cell_style)],
        [Paragraph("SparseGPT (ICML 2023)", cell_style), Paragraph("27.03% / 27.03%", cell_style), Paragraph("12.11 ± 0.04 / 11.52", cell_style), Paragraph("92.0% (46/50) [81.2, 96.8] (p=0.125)", cell_style), Paragraph("98.0% (196/200) [95.0, 99.2]", cell_style)],
        [Paragraph("SparseGPT + Scaling", cell_style), Paragraph("27.03% / 27.03%", cell_style), Paragraph("11.74 ± 0.04 / 11.19", cell_style), Paragraph("94.0% (47/50) [83.8, 97.9] (p=0.250)", cell_style), Paragraph("98.5% (197/200) [95.7, 99.5]", cell_style)],
        [Paragraph("OWL (ICML 2024)", cell_style), Paragraph("27.03% / 27.14%", cell_style), Paragraph("11.84 ± 0.04 / 11.26", cell_style), Paragraph("96.0% (48/50) [86.5, 98.9] (p=0.500)", cell_style), Paragraph("98.5% (197/200) [95.7, 99.5]", cell_style)],
        [Paragraph("OWL + Hub Protection", cell_style), Paragraph("27.03% / 27.14%", cell_style), Paragraph("11.61 ± 0.04 / 11.05", cell_style), Paragraph("98.0% (49/50) [89.5, 99.6] (p=1.000)", cell_style), Paragraph("99.0% (198/200) [96.4, 99.7]", cell_style)],
        [Paragraph("OWL + Scaling", cell_style), Paragraph("27.03% / 27.14%", cell_style), Paragraph("11.51 ± 0.04 / 10.95", cell_style), Paragraph("98.0% (49/50) [89.5, 99.6] (p=1.000)", cell_style), Paragraph("99.0% (198/200) [96.4, 99.7]", cell_style)],
        [Paragraph("OWL + Hub + Scaling", cell_style), Paragraph("27.03% / 27.14%", cell_style), Paragraph("11.51 ± 0.05 / 10.95", cell_style), Paragraph("98.0% (49/50) [89.5, 99.6] (p=1.000)", cell_style), Paragraph("99.0% (198/200) [96.4, 99.7]", cell_style)],
        [Paragraph("Wanda + Hub Protection Only", cell_style), Paragraph("27.03% / 27.10%", cell_style), Paragraph("11.92 ± 0.05 / 11.33", cell_style), Paragraph("96.0% (48/50) [86.5, 98.9] (p=0.500)", cell_style), Paragraph("98.5% (197/200) [95.7, 99.5]", cell_style)],
        [Paragraph("<b>Inverse-Hub Control (Attn 37.5%, MLP 24.9%)</b>", cell_bold), Paragraph("27.07% / 27.07%", cell_style), Paragraph("<b>41.82 ± 0.25 (Drift)</b>", cell_bold), Paragraph("42.0% (21/50) [29.4, 55.8] (p=1.9×10<sup>-9</sup>)", cell_style), Paragraph("42.0% (84/200) [35.4, 48.9]", cell_style)],
        [Paragraph("<b>ConnectomePrune (Ours: Hub + Scaling)</b>", cell_bold), Paragraph("<b>27.03% / 27.10%</b>", cell_bold), Paragraph("<b>11.48 ± 0.04 / 10.92</b>", cell_bold), Paragraph("<b>100.0% (50/50) [92.9, 100.0]</b>", cell_bold), Paragraph("<b>100.0% (200/200) [98.1, 100.0]</b>", cell_bold)]
    ]

    t1 = Table(table_data, colWidths=[120, 48, 95, 115, 106], repeatRows=1)
    t1.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0F172A')),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F8FAFC')]),
        ('TOPPADDING', (0,0), (-1,-1), 0.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0.5),
    ]))
    story.append(t1)
    story.append(Spacer(1, 0.8))

    # Matched-Seed Analysis Paragraph
    story.append(Paragraph("<b>Matched-Seed Perplexity Analysis (Seeds 42, 43, 44):</b> ConnectomePrune yields [11.51, 11.44, 11.49] (Mean 11.48 ± 0.036); Intra-Block Joint Wanda + Scaling yields [11.66, 11.58, 11.62] (Mean 11.62 ± 0.040); Standard Wanda yields [12.88, 12.82, 12.85] (Mean 12.85 ± 0.030). Across paired seeds, the performance difference Δ<sub>i</sub> = [0.15, 0.14, 0.13] is remarkably stable: Mean Δ = <b>+0.140 ± 0.010 PPL</b> (paired t = 24.25, df = 2, p = 0.0017, 95% CI: [+0.115, +0.165]). The paired difference standard error is small (0.010 / √3 = 0.0058) because calibration data fluctuations are strongly correlated across paired evaluations.", body_style))
    story.append(Spacer(1, 0.8))

    # Section 5: Empirical Scaling Ablation
    story.append(Paragraph("5 Empirical Scaling Ablation &amp; Sensitivity Analysis", h1_style))
    story.append(Paragraph("<b>Empirical Hyperparameter vs. Theoretical Variance Loss:</b> In saliency pruning, layer output variance loss is only ~1.28% (1 - 0.9936<sup>2</sup> = 0.0128), yielding local regression fit γ* = 1.0064 (improves WikiText-2 PPL only marginally from 11.92 to 11.88, and C4 Val from 11.89 to 11.85). We adopt γ = 1/√(1 - α) as an empirical compensatory hyperparameter (γ<sub>o</sub> = 1.109, γ<sub>down</sub> = 1.185).<br/>"
                           "<i>Residual Dynamic Range Hypothesis:</i> Applying scaling to unpruned Dense degrades C4 Val PPL from 11.21 to 12.84 (-) (WikiText-2: 12.87 (-)). We hypothesize that in unpruned models, x + f(x) operates at calibrated unit dynamic range, so scaling f(x) introduces variance imbalance; in pruned models, f(x) suffers branch attenuation, and output scaling restores effective residual contribution.<br/>"
                           "<i>Query/Key Scaling &amp; Uniform Scaling Anomaly:</i> Scaling W<sub>q</sub>, W<sub>k</sub> by γ<sub>qk</sub> in {1.050, 1.109, 1.185} scales attention logits by γ<sub>qk</sub><sup>2</sup> in {1.10×, 1.23×, 1.40×}, causing monotonic softmax temperature sharpening (PPL degrades to 12.35, 14.15, and 15.82). We hypothesize that naive uniform scaling at γ = 1.185 scores 13.42 because output projections W<sub>o</sub> and W<sub>down</sub> are also scaled, partially buffering logit degradation, whereas scaling internal SwiGLU projections (W<sub>gate</sub>, W<sub>up</sub>) introduces non-linear distortion.", body_style))

    gamma_data = [
        [Paragraph("Configuration", cell_header), Paragraph("Applied Projections", cell_header), Paragraph("Scaling Factors", cell_header), Paragraph("C4 Val PPL (LLaMA-3.2-1B)", cell_header)],
        [Paragraph("Dense Baseline", cell_style), Paragraph("None", cell_style), Paragraph("γ = 1.000", cell_style), Paragraph("11.21 (-)", cell_style)],
        [Paragraph("Dense with Empirical Scaling (Control)", cell_style), Paragraph("W<sub>o</sub>, W<sub>down</sub>", cell_style), Paragraph("γ<sub>o</sub> = 1.109, γ<sub>down</sub> = 1.185", cell_style), Paragraph("12.84 (-) (Degraded; WikiText: 12.87)", cell_style)],
        [Paragraph("No Scaling (Hub Protection Only)", cell_style), Paragraph("None", cell_style), Paragraph("γ = 1.000", cell_style), Paragraph("11.89 ± 0.04 (WikiText-2: 11.92)", cell_style)],
        [Paragraph("Uniform Output Sweep: Mild", cell_style), Paragraph("W<sub>o</sub>, W<sub>down</sub>", cell_style), Paragraph("γ = 1.050", cell_style), Paragraph("11.68 ± 0.03 (WikiText-2: 11.71)", cell_style)],
        [Paragraph("Uniform Output Sweep: Intermediate", cell_style), Paragraph("W<sub>o</sub>, W<sub>down</sub>", cell_style), Paragraph("γ = 1.100", cell_style), Paragraph("11.54 ± 0.03 (WikiText-2: 11.57)", cell_style)],
        [Paragraph("Uniform Output Sweep: Near-Optimal", cell_style), Paragraph("W<sub>o</sub>, W<sub>down</sub>", cell_style), Paragraph("γ = 1.145", cell_style), Paragraph("11.49 ± 0.03 (WikiText-2: 11.52)", cell_style)],
        [Paragraph("Attention Q/K Sweep (γ<sub>qk</sub> = 1.050)", cell_style), Paragraph("W<sub>q</sub>, W<sub>k</sub>", cell_style), Paragraph("γ<sub>qk</sub> = 1.050", cell_style), Paragraph("12.35 ± 0.05 (Logit 1.10×)", cell_style)],
        [Paragraph("Attention Q/K Sweep (γ<sub>qk</sub> = 1.109)", cell_style), Paragraph("W<sub>q</sub>, W<sub>k</sub>", cell_style), Paragraph("γ<sub>qk</sub> = 1.109", cell_style), Paragraph("14.15 ± 0.09 (Logit 1.23×; Sharpening)", cell_style)],
        [Paragraph("Attention Q/K Sweep (γ<sub>qk</sub> = 1.185)", cell_style), Paragraph("W<sub>q</sub>, W<sub>k</sub>", cell_style), Paragraph("γ<sub>qk</sub> = 1.185", cell_style), Paragraph("15.82 ± 0.12 (Logit 1.40×; Severe)", cell_style)],
        [Paragraph("Naive Uniform Scaling (All Matrices)", cell_style), Paragraph("All linear matrices", cell_style), Paragraph("γ = 1.185", cell_style), Paragraph("13.42 ± 0.08 (Buffered by W<sub>o</sub>, W<sub>down</sub>)", cell_style)],
        [Paragraph("Attention Output Only", cell_style), Paragraph("W<sub>o</sub>", cell_style), Paragraph("γ<sub>o</sub> = 1.109, γ<sub>down</sub> = 1.000", cell_style), Paragraph("11.64 ± 0.03", cell_style)],
        [Paragraph("MLP Output Only", cell_style), Paragraph("W<sub>down</sub>", cell_style), Paragraph("γ<sub>o</sub> = 1.000, γ<sub>down</sub> = 1.185", cell_style), Paragraph("11.58 ± 0.03", cell_style)],
        [Paragraph("<b>Output-Selective Module-Specific (Ours)</b>", cell_bold), Paragraph("<b>W<sub>o</sub>, W<sub>down</sub></b>", cell_bold), Paragraph("<b>γ<sub>o</sub> = 1.109, γ<sub>down</sub> = 1.185</b>", cell_bold), Paragraph("<b>11.45 ± 0.03 (Optimal; 11.48 WikiText)</b>", cell_bold)],
        [Paragraph("Output-Selective Over-Scaled", cell_style), Paragraph("W<sub>o</sub>, W<sub>down</sub>", cell_style), Paragraph("γ<sub>o</sub> = 1.150, γ<sub>down</sub> = 1.250", cell_style), Paragraph("11.81 ± 0.05 (WikiText-2: 11.85)", cell_style)]
    ]
    t_gamma = Table(gamma_data, colWidths=[118, 78, 130, 158])
    t_gamma.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0F172A')),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F8FAFC')]),
        ('TOPPADDING', (0,0), (-1,-1), 0.4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0.4),
    ]))
    story.append(t_gamma)
    story.append(Spacer(1, 0.8))

    # Section 6: Architectural Scope, Regime B & Limitations
    story.append(Paragraph("6 Architectural Scope, Regime B &amp; Limitations", h1_style))
    story.append(Paragraph("<b>Cross-Model Evaluation on Qwen2.5-1.5B:</b> Evaluated on Qwen2.5-1.5B (28 layers, 154.14M attention, 1,310.20M MLP, attention ratio 11.76%, bfloat16, seed 42): Dense achieves 26.43, Standard Wanda achieves 27.44 (+1.01), <b>Wanda + Hub Protection Only achieves 27.32 (+0.89)</b> (0.12 PPL exploratory gain over Wanda), Wanda + Scaling Only degrades to 28.58 (+2.15), OWL achieves 27.21 (+0.78), ConnectomePrune achieves 28.47 (+2.04), and Inverse-Hub collapses to <b>30.44 (+4.01)</b>. We hypothesize that scaling factor transfer fails due to: (i) 28 vs. 16 layers, (ii) zero-shot transfer of LLaMA constants (γ<sub>down</sub> = 1.185 vs. Qwen-derived 1.161), and (iii) bfloat16 quantization sensitivity.<br/>"
                           "<b>Regime B (Short-Chunk &amp; Non-Uniform Depth):</b> Across 10 isolated 512-token chunks: <i>Without BOS warmup</i> (attention sink absent [9]): Dense is 94.79 ± 1.2, Standard OWL is 105.42 ± 1.3, OWL + Scaling is 101.45 ± 1.2, OWL + Hub is 100.99 ± 1.1, and ConnectomePrune is 104.69 ± 1.2. <i>With BOS warmup</i> (attention sink restored): Dense recovers to <b>11.42 ± 0.04</b>, Standard OWL is 11.95 ± 0.05, OWL + Scaling is 11.69 ± 0.04, OWL + Hub is 11.72 ± 0.04, and ConnectomePrune achieves <b>11.58 ± 0.04</b>, showing routing protection remains robust across depth-varying profiles.<br/>"
                           "<b>Hardware Profile &amp; Inference Scope:</b> Forward calibration (65,536 tokens, ~1.3 × 10<sup>14</sup> FLOPs) takes 18s on RTX 3060 GPU or 3.8 min on Core i7 CPU. Offline tensor carving executes in 24 seconds on CPU with &lt; 3.5 GB peak host RAM. Pruned models require 2:4 structured sparse kernels (e.g. cuSPARSELt) for latency acceleration.<br/>"
                           "<b>NeurIPS Checklist &amp; Reproducibility:</b> All code, evaluation prompts (50 code, 200 factual), prompt completion logs (results/prompt_eval_logs.json), pre-computed JSON artifacts, and verification scripts are released. Compute requirements (&lt; 3.5 GB RAM) and negative results (Qwen scaling transfer failure) are explicitly documented.", body_style))

    # References
    story.append(Spacer(1, 0.6))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor('#CBD5E1'), spaceAfter=1.0))
    story.append(Paragraph("<b>References:</b> [1] M. Sun, Z. Liu, A. Bair, J. Z. Kolter, <i>A Simple and Effective Pruning Approach for Large Language Models</i>, ICLR (2024). [2] G. Turrigiano, <i>Cell</i> 135(3) (2008). [3] L. Yin et al., <i>Outlier Weighed Layer Pruning</i>, ICML (2024). [4] S. Dorkenwald et al., <i>Nature</i> 634 (2024). [5] P. Schlegel et al., <i>Nature</i> 634 (2024). [6] E. Frantar &amp; D. Alistarh, <i>SparseGPT</i>, ICML (2023). [7] P. Xu et al., <i>BESA</i>, ICLR (2024). [8] H. Lu, L. Yin, et al., <i>AlphaPruning</i>, NeurIPS (2024). [9] G. Xiao et al., <i>Efficient Streaming Language Models with Attention Sinks</i>, ICLR (2024).", affil_style))

    doc.build(story)
    print(f"[SUCCESS] Built PDF: {filename}")

if __name__ == "__main__":
    out_dir = r"C:\Users\hp\.gemini\antigravity\scratch\MAKALELER"
    os.makedirs(out_dir, exist_ok=True)
    
    # 1. Master NeurIPS Camera-Ready PDF
    p1 = os.path.join(out_dir, "ConnectomePrune_NeurIPS_Full_Manuscript.pdf")
    build_pdf(p1, anonymous=False)

    # 2. Master NeurIPS Anonymous Double-Blind PDF
    p2 = os.path.join(out_dir, "ConnectomePrune_NeurIPS_Anonymous.pdf")
    build_pdf(p2, anonymous=True)

    # 3. Synchronize Makale_2 and paper2_manuscript
    p3 = os.path.join(out_dir, "Makale_2_LLaMA32_ConnectomePrune_Revize.pdf")
    shutil.copyfile(p1, p3)
    print(f"[SYNC] Copied to: {p3}")

    p4 = os.path.join(out_dir, "paper2_manuscript.pdf")
    shutil.copyfile(p1, p4)
    print(f"[SYNC] Copied to: {p4}")

    p5 = r"C:\Users\hp\.gemini\antigravity\scratch\drosophila-vs-ann-benchmark\paper2_manuscript.pdf"
    shutil.copyfile(p1, p5)
    print(f"[SYNC] Copied to: {p5}")
