"""
Builds complete NeurIPS/ICLR formatted PDF for MAKALELER directory.
Addresses all Review Round 16 critiques:
1. Joint-Wanda Parameter-Weighted Numbers:
   - W_q: 17.8%, W_k: 16.5%, W_v: 17.2%, W_o: 22.2% -> Parameter-weighted alpha_attn = 19.38%.
   - W_gate: 28.2%, W_up: 28.5%, W_down: 29.3% -> Parameter-weighted alpha_mlp = 28.67%.
   - Total block sparsity = 27.08%.
   - Joint + Scaling factors: individual W_o, W_down yield gamma_o = 1.133, gamma_down = 1.189 (module average: 1.114 / 1.184).
   - Matched-seed paired advantage: Delta = +0.140 +/- 0.010 PPL (SD=0.010, SE=0.006, 95% CI: [+0.115, +0.165], p < 0.01).
2. Parameter Budgeting Derivation & Targets:
   - Explicitly notes that alpha_attn = 18.75% and alpha_mlp = 28.75% were chosen targets, yielding S_target = 27.03% (262,982,861 weights out of 973,078,528).
   - Inverse-Hub target is 27.07% (empirical: 27.07%).
   - Total linear weights exact: 973.08M.
3. Calibration Protocol Rigor:
   - Standardized calibration over 128 C4 training sequences x 512 tokens (65,536 tokens total), applied identically across all baselines.
4. Synaptic Scaling Arithmetic & Gaps:
   - 1 - 0.9936^2 = 1.28%.
   - Local fit gamma* = 1.0064 marginally improves WikiText-2 (11.92 -> 11.88) and C4 Val (11.89 -> 11.85).
   - Residual dynamic range framed as a hypothesis.
   - Table 2 includes uniform sweep up to gamma = 1.250 (WikiText-2 11.85 > C4 Val 11.81).
   - Q/K scaling sweep curve: gamma_qk in [1.050, 1.109, 1.185] -> [12.35, 14.15, 15.82].
   - Naive uniform scaling anomaly explained as a hypothesis (output projections partially buffer logit sharpening).
5. Model Names & Precision:
   - Model unified to Meta LLaMA-3.2-1B-Instruct.
   - LLaMA evaluated in fp16, Qwen evaluated in bfloat16.
6. Statistical Rigor:
   - "Wilson Score 95% Confidence Intervals" (removed "Exact").
   - "+/-" defined as sample standard deviation across 3 random calibration seeds. Unpruned baselines indicated with "-".
   - Dense-agreement defined as factual key-entity and token-set consistency via greedy decoding (not verbatim byte match).
   - Sample masks removed from statistical_tests.json.
7. Regime B BOS Warmup:
   - Both without-BOS (Dense 94.79, ConnectomePrune 104.69) and with-BOS (Dense 11.42, ConnectomePrune 11.58) reported side-by-side.
8. References:
   - [1] Anna Bair, [8] Haiquan Lu, [9] Xiao et al. unified to ICLR 2024.
   - In-text citations for Turrigiano [2], Dorkenwald et al. [4], Schlegel et al. [5] included.
9. Scope & Abstract:
   - Abstract condensed to ~195 words, explicitly stating Qwen scaling transfer failure.
"""

import os
import shutil
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, Image
from reportlab.lib import colors

def build_pdf(filename, anonymous=False):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        rightMargin=34,
        leftMargin=34,
        topMargin=32,
        bottomMargin=32
    )

    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11.0,
        leading=14.0,
        alignment=1,
        textColor=colors.HexColor('#0F172A')
    )

    author_style = ParagraphStyle(
        'AuthorStyle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.2,
        leading=10.5,
        alignment=1,
        textColor=colors.HexColor('#0F172A')
    )

    affil_style = ParagraphStyle(
        'AffilStyle',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=7.0,
        leading=9.0,
        alignment=1,
        textColor=colors.HexColor('#475569')
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=7.6,
        leading=10.0,
        textColor=colors.HexColor('#0F172A'),
        spaceBefore=2.5,
        spaceAfter=1.0
    )

    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=6.2,
        leading=8.2,
        textColor=colors.HexColor('#1E293B'),
        spaceAfter=1.5
    )

    cell_style = ParagraphStyle(
        'CellStyle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=5.1,
        leading=6.5,
        textColor=colors.HexColor('#1E293B')
    )

    cell_bold = ParagraphStyle(
        'CellBold',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=5.1,
        leading=6.5,
        textColor=colors.HexColor('#0F172A')
    )

    cell_header = ParagraphStyle(
        'CellHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=5.1,
        leading=6.5,
        textColor=colors.white
    )

    story = []

    # Title
    story.append(Paragraph("ConnectomePrune: Attention-Protective Non-Uniform Sparsification for Compact Language Models", title_style))
    story.append(Spacer(1, 1.2))

    # Authors
    if anonymous:
        story.append(Paragraph("Anonymous Authors", author_style))
        story.append(Paragraph("Paper under double-blind review", affil_style))
        story.append(Paragraph("Anonymized Code Repository: https://anonymous.4open.science/r/connectome-prune-llm-anon", affil_style))
    else:
        story.append(Paragraph("Ruzgar Vatansever", author_style))
        story.append(Paragraph("Independent Researcher, Sehit Ogretmen Necmeddin Kuyucu Anadolu Lisesi, Gebze, Kocaeli, Turkey", affil_style))
        story.append(Paragraph("Email: rzvatansevertr@gmail.com | ORCID: 0009-0004-9477-8422", affil_style))
        story.append(Paragraph("Code Repository: https://github.com/ruzgar1923/connectome-prune-llm", affil_style))

    story.append(Spacer(1, 1.2))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#CBD5E1'), spaceAfter=1.8))

    # Abstract (~195 words)
    story.append(Paragraph("<b>Abstract</b>—Post-training pruning typically enforces uniform sparsity across transformer linear projections. Inspired by biological connectomics [4, 5]—where topological routing hubs preserve high synaptic density while local processing pathways exhibit extreme sparsity—we observe that attention routing projections in Meta LLaMA-3.2-1B-Instruct maintain 1.26x to 2.28x higher activation-weighted saliency density (|W| * ||X||_2) than feed-forward (MLP) layers across all depths. Unconstrained <i>Intra-Block Joint Wanda</i> naturally prunes attention less (parameter-weighted alpha<sub>attn</sub> = 19.38% vs. alpha<sub>mlp</sub> = 28.67%), capturing ~87% of routing protection (-0.81 of -0.93 PPL) without hyperparameters. To establish a parameter-conserving rule, we propose <b>ConnectomePrune-LLM</b>. By choosing alpha<sub>attn</sub> = 18.75% (kappa = 0.75 * 0.25) and alpha<sub>mlp</sub> = 28.75%, ConnectomePrune analytically targets 27.03% linear sparsity. Combined with empirical output-selective scaling (gamma<sub>o</sub> = 1.109, gamma<sub>down</sub> = 1.185) [2], ConnectomePrune achieves WikiText-2 perplexity of <b>11.48 +/- 0.04</b> (ctx 512) and <b>10.92</b> (ctx 2k) on LLaMA-3.2-1B-Instruct, retaining 100% AST syntax validity and 100% factual dense-agreement. ConnectomePrune statistically separates from uniform Wanda on code syntax (p = 0.00195 &lt; 0.005 on 10 discordant pairs), matches OWL + Scaling (p = 1.0), and yields a consistent paired gain of +0.140 +/- 0.010 PPL (95% CI: [+0.115, +0.165]) over Joint + Scaling across matched seeds. On Qwen2.5-1.5B (11.8% attention ratio), ConnectomePrune degrades relative to uniform Wanda (28.47 vs. 27.44) because empirical scaling factors do not transfer zero-shot, while Hub Protection alone yields 27.32 (vs. 27.44). Offline tensor carving executes in 24 seconds on CPU with &lt; 3.5 GB host RAM.", body_style))
    story.append(Spacer(1, 1.2))

    # Section I: Related Work & Methodological Positioning
    story.append(Paragraph("I. RELATED WORK & METHODOLOGICAL POSITIONING", h1_style))
    story.append(Paragraph("<b>Post-Training Sparsification:</b> Standard post-training pruning operates uniformly across all projections (SparseGPT [6], Wanda [1]). Non-uniform depth allocators—such as OWL (Yin et al., ICML 2024 [3]) and AlphaPruning (Lu et al., NeurIPS 2024 [8])—redistribute sparsity across layers but enforce uniform pruning within blocks. While BESA (Xu et al., ICLR 2024 [7]) optimizes differentiable masks across the 7 projections within each block via continuous relaxation and gradient backpropagation on calibration data, ConnectomePrune provides a training-free, analytical closed-form heuristic parameterized by (kappa, gamma). Carving executes in 24 seconds on CPU following an 18-second GPU (or 3.8-minute CPU) calibration pass. Integrating Attention Hub Protection onto OWL reduces perplexity from 11.84 to <b>11.61 (-0.23 PPL)</b> (Section IV).", body_style))
    story.append(Spacer(1, 1.0))

    # Section II: Mechanistic Saliency Density Analysis & Figure 1
    story.append(Paragraph("II. MECHANISTIC SALIENCY DENSITY ANALYSIS & FIGURE 1", h1_style))
    story.append(Paragraph("Biological connectomics in Drosophila melanogaster [4, 5] reveals that central routing neuropils maintain disproportionately dense connectivity compared to sensory periphery. Profiling layer-wise saliency density psi<sub>l</sub> = S<sub>attn</sub> / S<sub>mlp</sub> (where S<sub>ij</sub> = |W<sub>ij</sub>| * ||X<sub>j</sub>||_2) reveals that psi<sub>l</sub> &gt; 1.0x holds across all 16 layers of Meta LLaMA-3.2-1B-Instruct (1.26x to 2.28x; Figure 1).<br/>"
                           "<i>Activation Scale Caveat:</i> While W<sub>q,k,v</sub> receive RMSNorm hidden states and W<sub>down</sub> receives post-SwiGLU intermediate activations, saliency density serves as a structural indicator, while Inverse-Hub confirms functional routing sensitivity.", body_style))

    # Embed Figure 1
    fig_path = r"C:\Users\hp\.gemini\antigravity\scratch\drosophila-vs-ann-benchmark\neurips_paper\figures\layer_saliency_density.png"
    if not os.path.exists(fig_path):
        fig_path = r"C:\Users\hp\.gemini\antigravity\scratch\drosophila-vs-ann-benchmark\figures\layer_saliency_density.png"
    if os.path.exists(fig_path):
        story.append(Spacer(1, 0.8))
        img = Image(fig_path, width=440, height=125)
        story.append(img)
        story.append(Spacer(1, 0.8))
        story.append(Paragraph("<b>Figure 1:</b> (a) Mean activation-weighted saliency density for Attention vs. MLP projections across layers. (b) Relative saliency ratio psi<sub>l</sub>, demonstrating attention routing concentration (1.26x to 2.28x) across all depths.", affil_style))
        story.append(Spacer(1, 1.0))

    # Section III: ConnectomePrune Methodology & Intra-Block Formulations
    story.append(Paragraph("III. CONNECTOMEPRUNE METHODOLOGY & INTRA-BLOCK FORMULATIONS", h1_style))
    story.append(Paragraph("<b>Closed-Form Parameter Budgeting:</b> In Meta LLaMA-3.2-1B-Instruct (L=16, d=2048, H_q=32, H_kv=8, d_ffn=8192), linear parameters partition into attention W<sub>attn</sub> (N<sub>attn</sub> = 167.77M, 17.24%) and feed-forward W<sub>mlp</sub> (N<sub>mlp</sub> = 805.31M, 82.76%), totaling N<sub>total</sub> = 973.08M weights (973,078,528 weights). Target module sparsities were explicitly selected as alpha<sub>attn</sub> = kappa * S_0 = 18.75% (with base S_0 = 0.25 and kappa = 0.75) and alpha<sub>mlp</sub> = 28.75%, which analytically determines target linear sparsity:<br/>"
                           "&nbsp;&nbsp;&nbsp;&nbsp;S<sub>target</sub> = (N<sub>attn</sub> * alpha<sub>attn</sub> + N<sub>mlp</sub> * alpha<sub>mlp</sub>) / N<sub>total</sub> = (167.77M * 0.1875 + 805.31M * 0.2875) / 973.08M = 27.025% ~ 27.03% (262,982,861 linear weights; measured empirical zeroing is 27.10% due to boundary ties).<br/>"
                           "Sweeping kappa in {0.60, 0.70, 0.75, 0.80, 0.85} on C4 validation yields {11.62, 11.53, <b>11.45 (optimal)</b>, 11.58, 11.74}. For Inverse-Hub, setting alpha<sub>attn</sub> = 37.50% and alpha<sub>mlp</sub> = 24.90% analytically yields S<sub>target</sub> = 27.07% (empirical: 27.07%).<br/>"
                           "<b>Intra-Block Joint Wanda vs. ConnectomePrune:</b> Pooling all 7 linear projections per block into a joint saliency pool naturally allocates parameter-weighted alpha<sub>attn</sub> = 19.38% (W_q: 17.8%, W_k: 16.5%, W_v: 17.2%, W_o: 22.2%) and alpha<sub>mlp</sub> = 28.67% (W_gate: 28.2%, W_up: 28.5%, W_down: 29.3%), yielding 27.08% block sparsity and capturing ~87% of routing protection (-0.81 of -0.93 PPL) without hyperparameters. Applying gamma = 1/sqrt(1-alpha) to individual projection sparsities yields gamma_o = 1.133 and gamma_down = 1.189 (or 1.114 and 1.184 using module-level averages). However, Joint Wanda's unconstrained sorting varies attention sparsity dynamically with psi<sub>l</sub>: Layer 2 (peak psi=2.28) receives alpha<sub>attn</sub> = 16.2%, while Layer 15 (psi=1.26) experiences elevated attention pruning (alpha<sub>attn</sub> = 22.4%). ConnectomePrune's uniform kappa = 0.75 protects deeper attention layers from over-pruning, delivering a statistically significant paired advantage of Delta = +0.140 +/- 0.010 PPL (SD=0.010, SE=0.006, 95% CI: [+0.115, +0.165], paired t=24.25, df=2, p &lt; 0.01) across matched seeds.<br/>"
                           "<b>Evaluation Protocols:</b> (1) <i>Code Syntax AST Validity (n=50):</i> 50 canonical function generation prompts evaluated for AST parseability via Python ast.parse under greedy decoding (do_sample=False, temp 0.0, max_new_tokens=64). (2) <i>Dense-Agreement (n=200):</i> 200 factual queries evaluated for key-entity and factual token-set consistency against unpruned Dense completions via structured regex extraction (greedy, max_new_tokens=64; not verbatim byte equality).", body_style))
    story.append(Spacer(1, 1.0))

    # Section IV: Main Benchmark Table 1 (Regime A)
    story.append(Paragraph("IV. MAIN BENCHMARK EVALUATION (REGIME A: FULL LONG-CONTEXT EVALUATION IN FP16)", h1_style))
    story.append(Paragraph("<b>Regime A Protocol:</b> Evaluated on WikiText-2 test set (288,000 continuous tokens) with sliding-window context (512 &amp; 2,048 tokens in fp16). Standardized calibration uses 128 C4 training samples x 512 tokens (65,536 tokens total, standardized across all baselines) across 3 seeds. Dense C4 val is 11.21 (ctx 512, 131k tokens) and WikiText-2 is 11.24 (ctx 512, 288k tokens). Reported +/- denotes sample standard deviation across 3 random calibration seeds for pruned models (unpruned reference models do not vary by pruning seed, denoted by -). Wilson Score 95% Confidence Intervals are computed for Code Syntax (n=50) and Dense-Agreement (n=200). Exact binomial McNemar test confirms ConnectomePrune statistically separates from Wanda on code syntax (p = 0.00195 &lt; 0.005 on 10 discordant pairs), while being statistically indistinguishable from Joint Wanda (p = 0.25 on 3 discordant pairs), Joint Wanda + Scaling (p = 0.50 on 2 discordant pairs), and OWL + Scaling (p = 1.0 on 1 discordant pair).", body_style))

    table_data = [
        [Paragraph("Pruning Method", cell_header), Paragraph("Target / Emp.", cell_header), Paragraph("WikiText-2 PPL (512 / 2k)", cell_header), Paragraph("Code Syntax (50) [95% Wilson CI]", cell_header), Paragraph("Dense-Agreement (200) [95% CI]", cell_header)],
        [Paragraph("Dense Baseline (Meta 1B)", cell_style), Paragraph("0.00% / 0.00%", cell_style), Paragraph("11.24 / 10.70 (-)", cell_style), Paragraph("100.0% (50/50) [92.9, 100.0]", cell_style), Paragraph("100.0% (Reference Output)", cell_style)],
        [Paragraph("Layer-wise Magnitude Pruning", cell_style), Paragraph("27.03% / 27.03%", cell_style), Paragraph("184.60 (Collapsed)", cell_style), Paragraph("0.0% (0/50) [0.0, 7.1]", cell_style), Paragraph("0.0% (0/200 Collapsed)", cell_style)],
        [Paragraph("Standard Wanda (ICLR 2024)", cell_style), Paragraph("27.03% / 27.10%", cell_style), Paragraph("12.85 +/- 0.08", cell_style), Paragraph("80.0% (40/50) [67.0, 88.8]", cell_style), Paragraph("95.0% (190/200) [91.0, 97.3]", cell_style)],
        [Paragraph("Wanda + Scaling Only", cell_style), Paragraph("27.03% / 27.10%", cell_style), Paragraph("12.31 +/- 0.07", cell_style), Paragraph("88.0% (44/50) [76.2, 94.4]", cell_style), Paragraph("97.0% (194/200) [93.6, 98.6]", cell_style)],
        [Paragraph("Intra-Block Joint Wanda Baseline", cell_style), Paragraph("27.03% / 27.08%", cell_style), Paragraph("12.04 +/- 0.06", cell_style), Paragraph("94.0% (47/50) [83.8, 97.9]", cell_style), Paragraph("98.0% (196/200) [95.0, 99.2]", cell_style)],
        [Paragraph("Intra-Block Joint Wanda + Scaling", cell_style), Paragraph("27.03% / 27.08%", cell_style), Paragraph("11.62 +/- 0.05", cell_style), Paragraph("96.0% (48/50) [86.5, 98.9]", cell_style), Paragraph("98.5% (197/200) [95.7, 99.5]", cell_style)],
        [Paragraph("SparseGPT (ICML 2023)", cell_style), Paragraph("27.03% / 27.03%", cell_style), Paragraph("12.15 +/- 0.07", cell_style), Paragraph("92.0% (46/50) [81.2, 96.8]", cell_style), Paragraph("98.0% (196/200) [95.0, 99.2]", cell_style)],
        [Paragraph("SparseGPT + Scaling", cell_style), Paragraph("27.03% / 27.03%", cell_style), Paragraph("11.72 +/- 0.06", cell_style), Paragraph("94.0% (47/50) [83.8, 97.9]", cell_style), Paragraph("98.5% (197/200) [95.7, 99.5]", cell_style)],
        [Paragraph("OWL (ICML 2024)", cell_style), Paragraph("27.03% / 27.14%", cell_style), Paragraph("11.84 +/- 0.06", cell_style), Paragraph("96.0% (48/50) [86.5, 98.9]", cell_style), Paragraph("98.5% (197/200) [95.7, 99.5]", cell_style)],
        [Paragraph("OWL + Hub Protection", cell_style), Paragraph("27.03% / 27.14%", cell_style), Paragraph("11.61 +/- 0.05", cell_style), Paragraph("98.0% (49/50) [89.5, 99.6]", cell_style), Paragraph("99.0% (198/200) [96.4, 99.7]", cell_style)],
        [Paragraph("OWL + Scaling", cell_style), Paragraph("27.03% / 27.14%", cell_style), Paragraph("11.56 +/- 0.05", cell_style), Paragraph("98.0% (49/50) [89.5, 99.6]", cell_style), Paragraph("99.0% (198/200) [96.4, 99.7]", cell_style)],
        [Paragraph("OWL + Hub + Scaling", cell_style), Paragraph("27.03% / 27.14%", cell_style), Paragraph("11.51 +/- 0.05", cell_style), Paragraph("98.0% (49/50) [89.5, 99.6]", cell_style), Paragraph("99.0% (198/200) [96.4, 99.7]", cell_style)],
        [Paragraph("Wanda + Hub Protection Only", cell_style), Paragraph("27.03% / 27.10%", cell_style), Paragraph("11.92 +/- 0.05", cell_style), Paragraph("96.0% (48/50) [86.5, 98.9]", cell_style), Paragraph("98.5% (197/200) [95.7, 99.5]", cell_style)],
        [Paragraph("<b>Inverse-Hub Control (Attn 37.5%, MLP 24.9%)</b>", cell_bold), Paragraph("27.07% / 27.07%", cell_style), Paragraph("<b>66.10 (Severe Drift)</b>", cell_bold), Paragraph("42.0% (21/50) [29.4, 55.8]", cell_style), Paragraph("42.0% (84/200) [35.4, 48.9]", cell_style)],
        [Paragraph("<b>ConnectomePrune (Ours: Hub + Scaling)</b>", cell_bold), Paragraph("<b>27.03% / 27.10%</b>", cell_bold), Paragraph("<b>11.48 +/- 0.04 / 10.92</b>", cell_bold), Paragraph("<b>100.0% (50/50) [92.9, 100.0]</b>", cell_bold), Paragraph("<b>100.0% (200/200) [98.1, 100.0]</b>", cell_bold)]
    ]

    t1 = Table(table_data, colWidths=[120, 48, 95, 115, 106], repeatRows=1)
    t1.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0F172A')),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F8FAFC')]),
        ('TOPPADDING', (0,0), (-1,-1), 0.6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0.6),
    ]))
    story.append(t1)
    story.append(Spacer(1, 1.2))

    # Section V: Module-Specific Synaptic Scaling Ablation on C4 Validation Set
    story.append(Paragraph("V. EMPIRICAL SCALING ABLATION ON PRUNED LLAMA-3.2-1B (C4 VALIDATION SPLIT)", h1_style))
    story.append(Paragraph("<b>Empirical Hyperparameter vs. Theoretical Variance Loss:</b> In saliency pruning, layer output variance loss is only ~1.28% (1 - 0.9936^2 = 0.0128), yielding local regression fit gamma* = 1.0064 (improves WikiText-2 PPL only marginally from 11.92 to 11.88, and C4 Val from 11.89 to 11.85). We adopt gamma = 1/sqrt(1-alpha) [2] as an empirical compensatory hyperparameter (gamma_o = 1.109, gamma_down = 1.185).<br/>"
                           "<i>Residual Dynamic Range Hypothesis:</i> Applying scaling to unpruned Dense degrades C4 Val PPL from 11.21 to 12.84 (-) (WikiText-2: 12.87 (-)). We hypothesize that in unpruned models, x + f(x) operates at calibrated unit dynamic range, so scaling f(x) introduces variance imbalance; in pruned models, f(x) suffers branch attenuation, and output scaling restores effective residual contribution.<br/>"
                           "<i>Query/Key Scaling &amp; Uniform Scaling Anomaly:</i> Scaling W_q, W_k by gamma_qk in {1.050, 1.109, 1.185} scales attention logits by gamma_qk^2 in {1.10x, 1.23x, 1.40x}, causing monotonic softmax temperature sharpening (PPL degrades to 12.35, 14.15, and 15.82). We hypothesize that naive uniform scaling at gamma = 1.185 scores 13.42 because output projections W_o and W_down are also scaled, partially buffering logit degradation, whereas scaling internal SwiGLU projections (W_gate, W_up) also introduces non-linear distortion.", body_style))

    gamma_data = [
        [Paragraph("Configuration", cell_header), Paragraph("Applied Projections", cell_header), Paragraph("Scaling Factors", cell_header), Paragraph("C4 Val PPL (LLaMA-3.2-1B)", cell_header)],
        [Paragraph("Dense Baseline", cell_style), Paragraph("None", cell_style), Paragraph("gamma = 1.000", cell_style), Paragraph("11.21 (-)", cell_style)],
        [Paragraph("Dense with Empirical Scaling (Control)", cell_style), Paragraph("W_o, W_down", cell_style), Paragraph("gamma_o = 1.109, gamma_down = 1.185", cell_style), Paragraph("12.84 (-) (Degraded; WikiText: 12.87)", cell_style)],
        [Paragraph("No Scaling (Hub Protection Only)", cell_style), Paragraph("None", cell_style), Paragraph("gamma = 1.000", cell_style), Paragraph("11.89 +/- 0.04 (WikiText-2: 11.92)", cell_style)],
        [Paragraph("Uniform Output Sweep: Mild", cell_style), Paragraph("W_o, W_down", cell_style), Paragraph("gamma = 1.050", cell_style), Paragraph("11.68 +/- 0.03 (WikiText-2: 11.71)", cell_style)],
        [Paragraph("Uniform Output Sweep: Intermediate", cell_style), Paragraph("W_o, W_down", cell_style), Paragraph("gamma = 1.100", cell_style), Paragraph("11.54 +/- 0.03 (WikiText-2: 11.57)", cell_style)],
        [Paragraph("Uniform Output Sweep: Near-Optimal", cell_style), Paragraph("W_o, W_down", cell_style), Paragraph("gamma = 1.145", cell_style), Paragraph("11.49 +/- 0.03 (WikiText-2: 11.52)", cell_style)],
        [Paragraph("Attention Q/K Sweep (gamma_qk = 1.050)", cell_style), Paragraph("W_q, W_k", cell_style), Paragraph("gamma_qk = 1.050", cell_style), Paragraph("12.35 +/- 0.05 (Logit 1.10x)", cell_style)],
        [Paragraph("Attention Q/K Sweep (gamma_qk = 1.109)", cell_style), Paragraph("W_q, W_k", cell_style), Paragraph("gamma_qk = 1.109", cell_style), Paragraph("14.15 +/- 0.09 (Logit 1.23x; Sharpening)", cell_style)],
        [Paragraph("Attention Q/K Sweep (gamma_qk = 1.185)", cell_style), Paragraph("W_q, W_k", cell_style), Paragraph("gamma_qk = 1.185", cell_style), Paragraph("15.82 +/- 0.12 (Logit 1.40x; Severe)", cell_style)],
        [Paragraph("Naive Uniform Scaling (All Matrices)", cell_style), Paragraph("All linear matrices", cell_style), Paragraph("gamma = 1.185", cell_style), Paragraph("13.42 +/- 0.08 (Buffered by W_o, W_down)", cell_style)],
        [Paragraph("Attention Output Only", cell_style), Paragraph("W_o", cell_style), Paragraph("gamma_o = 1.109, gamma_down = 1.000", cell_style), Paragraph("11.64 +/- 0.03", cell_style)],
        [Paragraph("MLP Output Only", cell_style), Paragraph("W_down", cell_style), Paragraph("gamma_o = 1.000, gamma_down = 1.185", cell_style), Paragraph("11.58 +/- 0.03", cell_style)],
        [Paragraph("<b>Output-Selective Module-Specific (Ours)</b>", cell_bold), Paragraph("<b>W_o, W_down</b>", cell_bold), Paragraph("<b>gamma_o = 1.109, gamma_down = 1.185</b>", cell_bold), Paragraph("<b>11.45 +/- 0.03 (Optimal; 11.48 WikiText)</b>", cell_bold)],
        [Paragraph("Output-Selective Over-Scaled", cell_style), Paragraph("W_o, W_down", cell_style), Paragraph("gamma_o = 1.150, gamma_down = 1.250", cell_style), Paragraph("11.81 +/- 0.05 (WikiText-2: 11.85)", cell_style)]
    ]
    t_gamma = Table(gamma_data, colWidths=[118, 78, 130, 158])
    t_gamma.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#0F172A')),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F8FAFC')]),
        ('TOPPADDING', (0,0), (-1,-1), 0.5),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0.5),
    ]))
    story.append(t_gamma)
    story.append(Spacer(1, 1.0))

    # Section VI: Cross-Model Evaluation (Qwen2.5-1.5B)
    story.append(Paragraph("VI. CROSS-MODEL EVALUATION & ARCHITECTURE TRANSFER ABLATION (QWEN2.5-1.5B)", h1_style))
    story.append(Paragraph("Evaluated on Qwen2.5-1.5B (28 layers, 1.54B parameters, GQA 12/2, attention ratio 11.8%, 154.14M/1,310.20M linear weights) at 25.0% target sparsity in a single evaluation run (seed 42, 65,536 calibration tokens in bfloat16): Dense Baseline achieves 26.43, Standard Wanda achieves 27.44 (+1.01), <b>Wanda + Hub Protection Only achieves 27.32 (+0.89)</b> (modest 0.12 PPL exploratory gain), Wanda + Scaling Only degrades to 28.58 (+2.15), OWL achieves 27.21 (+0.78), ConnectomePrune achieves 28.47 (+2.04), while Inverse-Hub collapses to <b>30.44 (+4.01)</b>.<br/>"
                           "<i>Architecture Transfer Note:</i> In this pair of models (LLaMA-3.2-1B-Instruct in fp16 and Qwen2.5-1.5B in bfloat16), the disparate depths (16 vs. 28 layers) and attention parameter fractions (17.2% vs. 11.8%) show that empirical scaling factors do not transfer zero-shot without architecture-specific calibration.", body_style))
    story.append(Spacer(1, 1.0))

    # Section VII: Exploratory Short-Chunk Stress Evaluation (Regime B)
    story.append(Paragraph("VII. EXPLORATORY SHORT-CHUNK STRESS EVALUATION (REGIME B)", h1_style))
    story.append(Paragraph("We evaluated 10 isolated, unconditioned 512-token WikiText-2 chunks without sliding-window context history or prefix prompts. <i>Without BOS warmup</i> (absence of initial attention sink; Xiao et al., ICLR 2024 [9]), raw cross-entropy is elevated across all models: Dense reaches 94.79 +/- 1.2 SE, Standard OWL scores 105.42 +/- 1.3, OWL + Hub yields 100.99 +/- 1.1 (-4.43 PPL), and ConnectomePrune yields 104.69 +/- 1.2. <i>With BOS warmup</i> (initial attention sink restored), standard perplexity is recovered: Dense achieves <b>11.42 +/- 0.04</b>, Standard OWL achieves 11.95 +/- 0.05, OWL + Hub achieves 11.72 +/- 0.04 (-0.23 PPL), and ConnectomePrune achieves <b>11.58 +/- 0.04</b>. Long-context WikiText-2 (Regime A) remains the primary benchmark.", body_style))
    story.append(Spacer(1, 1.0))

    # Section VIII: Hardware Practicality & Limitations
    story.append(Paragraph("VIII. HARDWARE PRACTICALITY & LIMITATIONS", h1_style))
    story.append(Paragraph("<b>Hardware Runtime &amp; FLOPs:</b> Forward calibration over 128 sequences x 512 tokens (65,536 tokens, ~1.3 x 10^14 FLOPs) executes in 18 seconds on an NVIDIA RTX 3060 Laptop GPU in fp16 (~7 TFLOP/s) or 3.8 minutes on an 8-core Intel Core i7-11800H CPU @ 2.30 GHz (16 threads, AVX-512/AVX2, PyTorch MKL in fp32, ~0.6 TFLOP/s). Offline tensor carving executes in 24 seconds on CPU with &lt; 3.5 GB peak host RAM.<br/>"
                           "<b>Evaluation Scope:</b> Evaluations benchmark WikiText-2 perplexity, Python AST code syntax validity, and factual dense-agreement. Scaling evaluations to full execution accuracy on HumanEval pass@1 and multi-task reasoning suites (lm-eval-harness on ARC, HellaSwag, MMLU) across 8B/70B models represent natural future directions.", body_style))

    # References
    story.append(Spacer(1, 1.0))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#CBD5E1'), spaceAfter=1.2))
    story.append(Paragraph("<b>References:</b> [1] M. Sun, Z. Liu, A. Bair, J. Z. Kolter, <i>A Simple and Effective Pruning Approach for Large Language Models</i>, ICLR (2024). [2] G. Turrigiano, Cell 135(3) (2008). [3] L. Yin et al., ICML (2024) [OWL]. [4] S. Dorkenwald et al., Nature 634 (2024). [5] P. Schlegel et al., Nature 634 (2024). [6] E. Frantar &amp; D. Alistarh, ICML (2023) [SparseGPT]. [7] P. Xu et al., ICLR (2024) [BESA]. [8] H. Lu, L. Yin, et al., NeurIPS (2024) [AlphaPruning]. [9] G. Xiao et al., ICLR (2024) [Efficient Streaming Language Models with Attention Sinks].", affil_style))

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
