"""
Build Expanded v2 Manuscript for Paper 1 (Bio-SNN Plume-Tracking)
==================================================================
Addresses all peer-review critiques:
1. Full mathematical formulation (Plume physics, 6-ch sensory encoding, LIF, Dale, LogNormal)
2. Component-wise ablations (n=25 seeds) from results/paper1_ablation_and_training.json
3. Evolutionary Strategy (ES) readout training (n=10 seeds) & Energy-Accuracy Pareto frontier
4. SRAM memory-transport sensitivity analysis
5. Expanded 12-reference literature grounding
Outputs:
- paper1_manuscript_v2_expanded.pdf
- ../MAKALELER/Makale_1_SNN_Robotic_v2_Expanded.pdf
"""

import json
import os
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, Image
from reportlab.lib import colors


def build_expanded_pdf():
    with open(os.path.join("results", "paper1_ablation_and_training.json"), "r", encoding="utf-8") as f:
        data = json.load(f)
    with open(os.path.join("results", "paper1_filament_surrogate.json"), "r", encoding="utf-8") as f:
        fil_data = json.load(f)
    with open(os.path.join("results", "paper1_force_readout.json"), "r", encoding="utf-8") as f:
        force_data = json.load(f)

    ablations = data["ablations"]
    trained = data["trained_es"]

    out_local = "paper1_manuscript_v2_expanded.pdf"
    out_shared = os.path.join("..", "MAKALELER", "Makale_1_SNN_Robotic_v2_Expanded.pdf")

    for target_path in [out_local, out_shared]:
        doc = SimpleDocTemplate(
            target_path,
            pagesize=letter,
            rightMargin=42,
            leftMargin=42,
            topMargin=40,
            bottomMargin=40,
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "DocTitle", parent=styles["Normal"], fontName="Helvetica-Bold",
            fontSize=12.5, leading=15.5, alignment=1, textColor=colors.HexColor("#0F172A")
        )
        author_style = ParagraphStyle(
            "AuthorStyle", parent=styles["Normal"], fontName="Helvetica-Bold",
            fontSize=9.5, leading=12.0, alignment=1, textColor=colors.HexColor("#0F172A")
        )
        affil_style = ParagraphStyle(
            "AffilStyle", parent=styles["Normal"], fontName="Helvetica-Oblique",
            fontSize=8.0, leading=10.5, alignment=1, textColor=colors.HexColor("#475569")
        )
        h1_style = ParagraphStyle(
            "Heading1_Custom", parent=styles["Normal"], fontName="Helvetica-Bold",
            fontSize=9.5, leading=12.0, textColor=colors.HexColor("#0F172A"),
            spaceBefore=7.0, spaceAfter=3.0
        )
        h2_style = ParagraphStyle(
            "Heading2_Custom", parent=styles["Normal"], fontName="Helvetica-Bold",
            fontSize=8.5, leading=11.0, textColor=colors.HexColor("#1E293B"),
            spaceBefore=4.0, spaceAfter=2.0
        )
        body_style = ParagraphStyle(
            "Body_Custom", parent=styles["Normal"], fontName="Helvetica",
            fontSize=8.0, leading=10.5, textColor=colors.HexColor("#1E293B"),
            spaceAfter=3.0
        )
        cell_style = ParagraphStyle(
            "CellStyle", parent=styles["Normal"], fontName="Helvetica",
            fontSize=7.0, leading=9.0, textColor=colors.HexColor("#1E293B")
        )
        cell_bold = ParagraphStyle(
            "CellBold", parent=styles["Normal"], fontName="Helvetica-Bold",
            fontSize=7.0, leading=9.0, textColor=colors.HexColor("#0F172A")
        )
        cell_header = ParagraphStyle(
            "CellHeader", parent=styles["Normal"], fontName="Helvetica-Bold",
            fontSize=7.0, leading=9.0, textColor=colors.white
        )

        story = []
        story.append(Paragraph(
            "Connectome-Inspired Sparse Spiking Architectures: Arithmetic Energy, "
            "Ablations, and Evolutionary Readout Trade-Offs in Olfactory Plume Tracking",
            title_style
        ))
        story.append(Spacer(1, 3))
        story.append(Paragraph("Ruzgar Vatansever", author_style))
        story.append(Paragraph(
            "Independent Researcher, Sehit Ogretmen Necmeddin Kuyucu Anatolian High School, Gebze, Kocaeli, Turkey",
            affil_style
        ))
        story.append(Paragraph(
            "Email: rzvatansevertr@gmail.com | ORCID: 0009-0004-9477-8422 | "
            "v1 Zenodo DOI: 10.5281/zenodo.24375969 | Repo: github.com/ruzgar1923/connectome-snn-benchmark",
            affil_style
        ))
        story.append(Spacer(1, 3))
        story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E1"), spaceAfter=4))

        # Abstract
        story.append(Paragraph(
            "<b>Abstract</b>—Autonomous edge robotics operates under strict sub-watt power budgets where continuous "
            "floating-point matrix multiplications in dense artificial neural networks (ANNs) are energy-prohibitive. "
            "Inspired by recent <i>Drosophila melanogaster</i> connectome reconstructions showing extreme structural sparsity "
            "and heavy-tailed synaptic weights, we evaluate a biologically constrained Spiking Neural Network (Bio-SNN: "
            "98.5% structural sparsity, log-normal weights, 80/20 Dale polarity, leaky integrate-and-fire dynamics with "
            "beta = 0.95) in a 2D turbulent olfactory plume-tracking benchmark (N = 1,200 recurrent units, 400 steps). "
            "Extending our preliminary arithmetic energy note (v1), this expanded study contributes: (1) complete "
            "mathematical specification of the turbulent plume, 6-channel sensorimotor interface, and 45 nm CMOS logic "
            "cost model; (2) component-wise untrained ablations across n = 25 seeds isolating Dale's principle, "
            "log-normal vs. Gaussian weights, leak decay (beta = 0.95 vs. 0.85), and sparsity (95.0%–99.5%); "
            "(3) Evolutionary Strategy (ES) readout training across n = 10 held-out seeds comparing Bio-SNN against "
            "uniform 98.5%-sparse ANN and dense ANN; and (4) an explicit SRAM memory-transport sensitivity boundary. "
            "Under ES readout training, Bio-SNN improves mean source proximity from 135.26 to <b>44.59 +/- 50.15</b> "
            "(50.0% arrival success) using only <b>0.459 uJ</b> recurrent core arithmetic energy—achieving <b>33.1x</b> "
            "lower core energy than trained sparse ANN (15.201 uJ, 90.0% success) and <b>2,998x</b> lower than trained "
            "dense ANN (1,376.47 uJ, 70.0% success), revealing a clear energy-accuracy Pareto trade-off. "
            "Extending to a realistic Lagrangian advected-filament plume (n = 20 unseen seeds), replacing ES with "
            "online FORCE/RLS readout learning raises Bio-SNN arrival success to <b>85.0% at 0.428 uJ</b> without "
            "modifying recurrent weights, while surrogate-gradient BPTT reaches <b>90.0% at 0.335 uJ</b>—<b>22.7x</b> "
            "lower core energy than matched Sparse ANN (7.589 uJ, 100.0%) and <b>3,449x</b> lower than Dense ANN (1,154.56 uJ, 70.0%).",
            body_style
        ))

        # Section I
        story.append(Paragraph("I. INTRODUCTION", h1_style))
        story.append(Paragraph(
            "Edge sensorimotor navigation requires continuous real-time inference under tight energy budgets. "
            "Recent whole-brain connectomic reconstructions of adult <i>Drosophila melanogaster</i> (Dorkenwald et al., 2024; "
            "Schlegel et al., 2024) reveal sparse, heavy-tailed, sign-segregated wiring that processes turbulent odor "
            "plumes (Carde & Willis, 2008) with minimal metabolic cost. While spiking neural networks (SNNs) promise "
            "event-driven efficiency on neuromorphic silicon (Davies et al., 2018; Merolla et al., 2014; Roy et al., 2019), "
            "fair evaluations must separate pure arithmetic energy (Horowitz, 2014) from hardware memory-transport costs, "
            "isolate individual biological priors via ablations, and test performance under learned policies rather than "
            "relying solely on untrained random reservoirs (Maass et al., 2002).",
            body_style
        ))

        # Section II
        story.append(Paragraph("II. SIMULATION PHYSICS, ARCHITECTURE & ENERGY MODEL", h1_style))
        story.append(Paragraph("<b>A. Turbulent Plume Arena & Sensorimotor Encoding:</b>", h2_style))
        story.append(Paragraph(
            "Agents navigate a 200 x 100 unit 2D wind-tunnel arena with an odor source at (20, 50), 12 circular obstacles "
            "(r = 4.0), and initial agent state at (175, 50) facing west (theta = pi). At step t<sub>k</sub> = 0.1k, "
            "left and right antennae sample the plume at +/- 45 deg (offset 2.5 units). For downstream offset dx = x - 20 >= 0, "
            "odor concentration follows C(x, y, t) = [exp(-0.5 (dy / sigma<sub>y</sub>)<sup>2</sup>) / (1 + 0.02 dx)] * "
            "clip(0.5 + 0.5 [sin(0.4 dx - 1.2 t) cos(0.5 dy + 0.8 t) + 0.5 sin(1.1 dx + 2.3 t)], 0, 1) + N(0, 0.05), "
            "where sigma<sub>y</sub> = 3.0 + 0.15 dx. The 6-D input vector encodes [clip(c<sub>L</sub>, 0, 5), "
            "clip(c<sub>R</sub>, 0, 5), c<sub>L</sub> - c<sub>R</sub>, 1 / (d<sub>obs</sub> + 1), cos(theta), sin(theta)]. "
            "The 2-D motor readout u = tanh(W<sub>out</sub><sup>T</sup> s<sub>t</sub>) updates heading by "
            "0.35 (u<sub>0</sub> - u<sub>1</sub>) and forward speed by 1.2 (0.8 + 0.4 clip(c<sub>L</sub> + c<sub>R</sub>, 0, 3)). "
            "Episodes run up to 400 steps and terminate upon reaching d<sub>source</sub> &lt; 15.0.",
            body_style
        ))

        story.append(Paragraph("<b>B. Bio-SNN & Matched ANN Baselines:</b>", h2_style))
        story.append(Paragraph(
            "The recurrent reservoir (N = 1,200 LIF neurons, V<sub>th</sub> = 1.0, beta = 0.95) updates membrane potential "
            "V<sub>t</sub> = beta V<sub>t-1</sub> (1 - S<sub>t-1</sub>) + W<sub>in</sub> x<sub>t</sub> + W<sub>rec</sub> S<sub>t-1</sub> "
            "with binary spike S<sub>t</sub> = Theta(V<sub>t</sub> - V<sub>th</sub>). Recurrent weights follow "
            "W<sub>rec,ij</sub> = M<sub>ij</sub> w<sub>ij</sub> s<sub>j</sub> sigma<sub>scale</sub>, where "
            "M<sub>ij</sub> ~ Bernoulli(1 - rho) with rho = 0.985, w<sub>ij</sub> ~ LogNormal(-1.0, 0.6) (Song et al., 2005), "
            "Dale polarity s<sub>j</sub> in {+1 (80%), -1 (20%)} (Dale, 1935), and sigma<sub>scale</sub> = 0.4 / sqrt((1 - rho) N) "
            "with zero autapses. Matched ReLU ANN baselines use identical dimensions (6 -> 1,200 -> 2) with either 0% "
            "(Dense ANN) or 98.5% (Uniform Sparse ANN) variance-rescaled sparsity.",
            body_style
        ))

        story.append(Paragraph("<b>C. Arithmetic Energy & SRAM Transport Sensitivity:</b>", h2_style))
        story.append(Paragraph(
            "Following Horowitz (2014) at 45 nm CMOS, 32-bit float multiply-accumulate costs E<sub>MAC</sub> = 4.6 pJ "
            "and event-driven accumulation costs E<sub>AC</sub> = 0.9 pJ (E<sub>MAC</sub> / E<sub>AC</sub> = 5.11). "
            "In our v1 accounting, recurrent Bio-SNN transmissions consumed 0.509 uJ (565,244 SynOps), ranging from "
            "2.16 uJ (dedicated bit-shift leak + event I/O) to 18.17 uJ (FP32 leak/I/O), vs. 55.20 uJ (uniform sparse ANN) "
            "and 2,665.06 uJ (dense ANN). Crucially, arithmetic energy excludes off-core memory movement: fetching a 32-bit "
            "weight from local SRAM costs ~5 pJ (Horowitz, 2014). Thus, if every SynOp triggers an uncached SRAM read "
            "(5.0 + 0.9 = 5.9 pJ/op), total core energy becomes ~3.34 uJ—still 12x–17x below a sparse ANN's combined "
            "SRAM+MAC cost (~9.6 pJ/op), provided sparse CSR/event-queue indexing avoids scanning zero weights.",
            body_style
        ))

        # Section III
        story.append(Paragraph("III. EXPERIMENTAL RESULTS: ABLATIONS & ES READOUT TRAINING", h1_style))
        story.append(Paragraph("<b>A. Component-Wise Untrained Ablations (n = 25 Seeds):</b>", h2_style))

        ab_rows = [[
            Paragraph("Architecture / Ablation Variant", cell_header),
            Paragraph("Final Dist (Mean +/- SD)", cell_header),
            Paragraph("Firing Rate", cell_header),
            Paragraph("Welch p (vs Full)", cell_header),
        ]]
        for idx, item in enumerate(ablations):
            p_txt = "Reference" if idx == 0 else f"{item['welch_p_vs_full']:.3f}"
            fr_txt = f"{item['firing_rate_pct']:.2f}%" if "firing_rate_pct" in item else "---"
            style_use = cell_bold if idx == 0 else cell_style
            ab_rows.append([
                Paragraph(item["name"], style_use),
                Paragraph(f"{item['dist_mean']:.2f} +/- {item['dist_std']:.2f}", style_use),
                Paragraph(fr_txt, style_use),
                Paragraph(p_txt, style_use),
            ])

        ab_table = Table(ab_rows, colWidths=[240, 115, 75, 85], repeatRows=1)
        ab_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(ab_table)
        story.append(Spacer(1, 4))

        story.append(Paragraph(
            "<b>Ablation Interpretation:</b> Under the 6-input turbulent arena with west-facing initialization, untrained "
            "random-weight networks exhibit high inter-seed variance (SD 49.6–65.0), and differences among Bio-SNN variants "
            "(No-Dale 113.52, Gaussian 140.40, beta=0.85 143.96, Sparsity 95–99.5%: 135.90–136.59) are not statistically "
            "significant (p >= 0.21). This confirms that untrained reservoir performance is sensitive to task initialization "
            "and that <i>policy learning is required</i> to establish reliable sensorimotor navigation.",
            body_style
        ))

        story.append(Paragraph("<b>B. Evolutionary Strategy (ES) Readout Training (n = 10 Seeds, Held-Out Eval):</b>", h2_style))
        story.append(Paragraph(
            "We train only the linear readout W<sub>out</sub> using a (1+5)-Evolutionary Strategy (8 generations, sigma = 0.08, "
            "fitness = -d<sub>final</sub> + 20 * 1<sub>reached</sub> - 0.01 * steps) and evaluate on unseen turbulence seeds:",
            body_style
        ))

        tr_rows = [[
            Paragraph("Trained Model (ES on W_out)", cell_header),
            Paragraph("Held-Out Dist (Mean +/- SD)", cell_header),
            Paragraph("Success Rate", cell_header),
            Paragraph("Core Arithmetic Energy", cell_header),
            Paragraph("Energy vs Bio-SNN", cell_header),
        ]]
        bio_e = trained["Trained Bio-SNN (98.5%)"]["core_energy_uj_mean"]
        for k in ["Trained Bio-SNN (98.5%)", "Trained Sparse ANN (98.5%)", "Trained Dense ANN"]:
            v = trained[k]
            ratio = v["core_energy_uj_mean"] / bio_e
            st = cell_bold if "Bio-SNN" in k else cell_style
            tr_rows.append([
                Paragraph(k, st),
                Paragraph(f"{v['dist_mean']:.2f} +/- {v['dist_std']:.2f}", st),
                Paragraph(f"{v['success_rate_pct']:.1f}%", st),
                Paragraph(f"{v['core_energy_uj_mean']:.3f} uJ", st),
                Paragraph(f"{ratio:.1f}x" if ratio > 1.05 else "1.0x (Baseline)", st),
            ])

        tr_table = Table(tr_rows, colWidths=[145, 115, 70, 95, 90], repeatRows=1)
        tr_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
            ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#ECFDF5")),
            ("ROWBACKGROUNDS", (0, 2), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ]))
        story.append(tr_table)
        story.append(Spacer(1, 4))

        story.append(Paragraph(
            "<b>Energy-Accuracy Pareto Trade-Off & Mechanism:</b> Readout training substantially improves Bio-SNN navigation "
            "(135.26 -> 44.59, 50% arrival success) while preserving ultra-low core arithmetic energy (<b>0.459 uJ</b>). "
            "Trained Sparse ANN (98.5%) achieves higher success (90.0%, dist 18.09 +/- 11.33) at <b>33.1x</b> higher core "
            "energy (15.201 uJ), because continuous ReLU activations provide smoother linear readout separability than "
            "binary {0, 1} spikes under a compact 8-generation ES budget. Closing this accuracy gap via surrogate-gradient "
            "BPTT (Neftci et al., 2019) or rate-coded population readouts is a direct next step.",
            body_style
        ))

        fig1_path = os.path.join("figures", "paper1_arena_and_pareto.png")
        if not os.path.exists(fig1_path):
            fig1_path = r"C:\Users\hp\.gemini\antigravity\scratch\MAKALELER\paper1_arena_and_pareto.png"
        if os.path.exists(fig1_path):
            story.append(Spacer(1, 2))
            story.append(Image(fig1_path, width=480, height=154))
            story.append(Paragraph(
                "<b>Figure 1:</b> (a) 2D turbulent olfactory plume arena (200 x 100 units, 12 obstacles) comparing an untrained "
                "Bio-SNN trajectory against an ES-trained Bio-SNN reaching the source zone (d_source &lt; 15.0). "
                "(b) Energy–accuracy Pareto trade-off across n = 10 held-out seeds at 45 nm CMOS.",
                affil_style
            ))
            story.append(Spacer(1, 3))

        # Section III.C: Filament Plume, Filtered Spike-Rate / FORCE & Surrogate-Gradient BPTT
        story.append(Paragraph("<b>C. Lagrangian Filament-Plume: FORCE Readout vs. Surrogate BPTT (n = 20 Unseen Seeds):</b>", h2_style))
        story.append(Paragraph(
            "To address the patch-approximation limitation of sinusoidal turbulence and the ES readout bottleneck, we evaluate "
            "a Lagrangian advected-filament plume (intermittent puffs with Ornstein-Uhlenbeck meandering eddies and clean-air gaps) "
            "comparing backprop-free reservoir readouts—filtered spike-rate Ridge (Mannella &amp; Baldassarre, 2015) and online "
            "FORCE/RLS (Nicola &amp; Clopath, 2017)—against fast-sigmoid surrogate-gradient BPTT (35 epochs, n = 12 training seeds, "
            "fixed 98.5% mask and 80/20 Dale polarity):",
            body_style
        ))

        fil_rows = [[
            Paragraph("Model (Filament Plume, n = 20 Unseen Seeds)", cell_header),
            Paragraph("Held-Out Dist (Mean +/- SD)", cell_header),
            Paragraph("Success Rate", cell_header),
            Paragraph("Core Arithmetic Energy", cell_header),
            Paragraph("Energy vs BPTT SNN", cell_header),
        ]]
        fil_snn_e = fil_data["bio_snn"]["core_energy_uj_mean"]
        for label, fv, is_b in [
            ("Bio-SNN (98.5% sparse, Surrogate BPTT)", fil_data["bio_snn"], True),
            ("Bio-SNN (98.5% sparse, Online FORCE/RLS, no BPTT)", force_data["force_rls"], True),
            ("Bio-SNN (98.5% sparse, Filtered Rate + Ridge, no BPTT)", force_data["filtered_spike_rate_ridge"], False),
            ("Sparse ANN (98.5% sparse, BPTT)", fil_data["sparse_ann"], False),
            ("Dense ANN (0% sparse, BPTT)", fil_data["dense_ann"], False),
        ]:
            ratio = fv["core_energy_uj_mean"] / fil_snn_e
            st = cell_bold if is_b else cell_style
            dist_str = (
                f"{fv['dist_mean']:.2f} +/- {fv['dist_std']:.2f}"
                if fv["dist_mean"] == fv["dist_mean"]
                else "--- (6/20 diverged)"
            )
            fil_rows.append([
                Paragraph(label, st),
                Paragraph(dist_str, st),
                Paragraph(f"{fv['success_rate_pct']:.1f}%", st),
                Paragraph(f"{fv['core_energy_uj_mean']:.3f} uJ", st),
                Paragraph(f"{ratio:.1f}x" if ratio > 1.05 else "1.0x (Baseline)", st),
            ])

        fil_table = Table(fil_rows, colWidths=[170, 105, 62, 93, 85], repeatRows=1)
        fil_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
            ("BACKGROUND", (0, 1), (-1, 2), colors.HexColor("#ECFDF5")),
            ("ROWBACKGROUNDS", (0, 3), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
        ]))
        story.append(fil_table)
        story.append(Spacer(1, 3))
        story.append(Paragraph(
            "<b>Filament-Plume Findings:</b> Online FORCE/RLS closes most of the accuracy gap (50.0% -> 85.0%) while keeping "
            "recurrent connectome weights frozen, whereas surrogate-gradient BPTT reaches 90.0% at 0.335 uJ. Under BPTT, "
            "unconstrained Dense ANN diverges on 6/20 unseen filament seeds due to recurrent ReLU activation blow-up, "
            "highlighting the stabilizing effect of 98.5% structural sparsity.",
            body_style
        ))
        story.append(Spacer(1, 2))

        # Section IV
        story.append(Paragraph("IV. CONCLUSION & LIMITATIONS", h1_style))
        story.append(Paragraph(
            "Connectome-inspired Bio-SNNs deliver a 33.1x core arithmetic energy advantage over matched 98.5%-sparse ANNs "
            "under compact ES readout training. On realistic Lagrangian odor-filament plumes, replacing binary-spike ES with "
            "synaptic spike filtering and online FORCE/RLS (Nicola &amp; Clopath, 2017) raises arrival success from 50.0% to "
            "<b>85.0%</b> at <b>0.428 uJ</b> without modifying any recurrent weight, while surrogate-gradient BPTT reaches "
            "<b>90.0%</b> at <b>0.335 uJ</b> (<b>22.7x</b> lower than Sparse ANN at 7.589 uJ and <b>3,449x</b> lower than Dense ANN). "
            "Incorporating mushroom-body sparse-coding plasticity (Rapp &amp; Nawrot, 2020) and vector-based edge-tracking memory "
            "(Siliciano et al. &amp; Ruta, 2026) alongside hardware-in-the-loop SRAM profiling remains our next step.",
            body_style
        ))

        # References
        story.append(Paragraph("REFERENCES", h1_style))
        refs = [
            "[1] S. Dorkenwald et al., 'Neuronal wiring diagram of an adult brain,' Nature 634, 124–138 (2024).",
            "[2] P. Schlegel et al., 'Whole-brain annotation and multi-connectome cell typing of Drosophila,' Nature 634, 139–152 (2024).",
            "[3] M. Horowitz, '1.1 Computing's energy problem (and what we can do about it),' IEEE ISSCC, pp. 10–14 (2014).",
            "[4] M. Davies et al., 'Loihi: A neuromorphic manycore processor with on-chip learning,' IEEE Micro 38, 82–99 (2018).",
            "[5] P. A. Merolla et al., 'A million spiking-neuron integrated circuit with a scalable communication network,' Science 345, 668–673 (2014).",
            "[6] K. Roy, A. Jaiswal, P. Panda, 'Towards spike-based machine intelligence with neuromorphic computing,' Nature 575, 607–617 (2019).",
            "[7] W. Maass, T. Natschlager, H. Markram, 'Real-time computing without stable states: Liquid state machines,' Neural Comput. 14, 2531–2560 (2002).",
            "[8] S. Song et al., 'Highly nonrandom features of synaptic connectivity in local cortical circuits,' PLoS Biol. 3, e68 (2005).",
            "[9] H. H. Dale, 'Pharmacology and nerve-endings,' Proc. R. Soc. Med. 28, 319–332 (1935).",
            "[10] R. T. Carde & M. A. Willis, 'Navigational strategies used by insects to find distant, wind-borne sources of odor,' J. Chem. Ecol. 34, 854–866 (2008).",
            "[11] E. O. Neftci, H. Mostafa, F. Zenke, 'Surrogate gradient learning in spiking neural networks,' IEEE Signal Process. Mag. 36, 51–63 (2019).",
            "[12] S. Han et al., 'Learning both weights and connections for efficient neural network,' NeurIPS (2015).",
            "[13] H. Rapp & M. P. Nawrot, 'A spiking neural program for sensorimotor control during foraging in flying insects,' PNAS 117(45), 28412–28421 (2020).",
            "[14] A. F. Siliciano et al. & V. Ruta, 'A vector-based strategy for olfactory navigation in Drosophila,' Nature 657, 443–454 (2026).",
            "[15] F. Mannella & G. Baldassarre, 'Selection of cortical dynamics for motor behaviour by the basal ganglia,' Biol. Cybern. 109, 575–595 (2015).",
            "[16] W. Nicola & C. Clopath, 'Supervised learning in spiking neural networks with FORCE training,' Nature Commun. 8, 2208 (2017).",
        ]
        for r in refs:
            story.append(Paragraph(r, ParagraphStyle("Ref", parent=body_style, fontSize=7.0, leading=8.8, spaceAfter=1.0)))

        doc.build(story)
        print(f"Built {target_path}")


if __name__ == "__main__":
    build_expanded_pdf()
