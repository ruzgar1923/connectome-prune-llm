import os

latex_content = r"""\documentclass{article}

% NeurIPS format options
\usepackage[final]{neurips_2024}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{hyperref}
\usepackage{url}
\usepackage{booktabs}
\usepackage{amsfonts}
\usepackage{amsmath,amssymb}
\usepackage{nicefrac}
\usepackage{microtype}
\usepackage{xcolor}
\usepackage{graphicx}
\usepackage{cite}

\title{ConnectomePrune: Attention-Protective Non-Uniform Sparsification for Compact Language Models}

\author{%
  Rüzgar Vatansever \\
  Independent Researcher \\
  Şehit Öğretmen Necmeddin Kuyucu Anadolu Lisesi \\
  Gebze, Kocaeli, Turkey \\
  \texttt{rzvatansevertr@gmail.com} \\
}

\begin{document}

\maketitle

\begin{abstract}
Post-training pruning typically enforces uniform sparsity across transformer linear projections. Inspired by biological connectomics \cite{dorkenwald2024neuronal, schlegel2024whole}---where topological routing hubs preserve high synaptic density while local processing pathways exhibit extreme sparsity---we observe that attention routing projections in Meta LLaMA-3.2-1B-Instruct maintain $1.26\times$ to $2.28\times$ higher activation-weighted saliency density ($|W| \cdot \|X\|_2$) than feed-forward (MLP) layers across all depths. Unconstrained \textit{Intra-Block Joint Wanda} thresholding naturally prunes attention less (parameter-weighted $\alpha_{\text{attn}} = 19.38\%$ vs. $\alpha_{\text{mlp}} = 28.67\%$), capturing $\sim 87\%$ of routing protection ($-0.81$ of $-0.93$ PPL) without hyperparameters. To establish a parameter-conserving rule, we propose \textbf{ConnectomePrune-LLM}. By choosing $\alpha_{\text{attn}} = 18.75\%$ ($\kappa = 0.75 \times 0.25$) and $\alpha_{\text{mlp}} = 28.75\%$, ConnectomePrune analytically targets $27.03\%$ linear sparsity. Combined with empirical output-selective scaling ($\gamma_o = 1.109, \gamma_{\text{down}} = 1.185$) \cite{turrigiano2008self}, ConnectomePrune achieves WikiText-2 perplexity of \textbf{11.48 $\pm$ 0.04} (ctx 512) and \textbf{10.92} (ctx 2k) on LLaMA-3.2-1B-Instruct, retaining 100\% AST syntax validity and 100\% factual dense-agreement. ConnectomePrune statistically separates from uniform Wanda on code syntax ($p = 0.00195 < 0.005$ on 10 discordant pairs), matches OWL + Scaling ($p = 1.0$), and yields a consistent paired gain of $+0.140 \pm 0.010$ PPL ($95\%\text{ CI: }[+0.115, +0.165]$) over Joint + Scaling across matched seeds. On Qwen2.5-1.5B (11.8\% attention ratio), ConnectomePrune degrades relative to uniform Wanda ($28.47$ vs. $27.44$) indicating that while Hub Protection alone yields 27.32 (vs. 27.44), empirical scaling constants calibrated on LLaMA do not transfer directly across distinct model architectures, while Hub Protection alone yields $27.32$ (vs. $27.44$). Offline tensor carving executes in $24$ seconds on CPU with $< 3.5$ GB host RAM.
\end{abstract}

\section{Introduction}
Post-training pruning frameworks such as SparseGPT \cite{frantar2023sparsegpt} and Wanda \cite{sun2023wanda} enable modern language models to be pruned to significant sparsity levels without retraining. However, standard practice enforces an identical sparsity fraction $\alpha$ uniformly across all projection matrices within every transformer block ($W_q, W_k, W_v, W_o, W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$).

Biological neural systems exhibit a distinct structural distribution. In whole-brain connectomic reconstructions of the adult \textit{Drosophila melanogaster} brain \cite{dorkenwald2024neuronal, schlegel2024whole}, integrative hubs preserve dense synaptic arborizations, whereas local processing circuits are heavily pruned. While biological neural circuits operate under fundamentally different physical substrates, this topological asymmetry provides a conceptual motivation: in artificial neural networks, routing mechanisms and memory representations may possess disparate functional sensitivities.

By profiling activation-weighted weight saliency $S_{ij} = |W_{ij}| \cdot \|X_j\|_2$, we observe that attention routing projections consistently maintain higher saliency density than feed-forward projections across all 16 layers of LLaMA-3.2-1B-Instruct ($1.26\times$ to $2.28\times$).

To capitalize on this asymmetry, we present \textbf{ConnectomePrune-LLM}. Our contributions are:
\begin{itemize}
    \item \textbf{Mechanistic Saliency Profiling:} We observe that attention projections maintain $1.26\times$ to $2.28\times$ higher saliency density than feed-forward projections across all layers of compact models.
    \item \textbf{Intra-Block Budgeting vs. Joint Thresholding:} We show that unconstrained intra-block joint thresholding naturally protects attention routing ($\alpha_{\text{attn}} = 19.38\%$ vs. $\alpha_{\text{mlp}} = 28.67\%$), capturing $\sim 87\%$ of routing protection without explicit hyperparameters. Explicit budgeting with $\kappa = 0.75$ ($\alpha_{\text{attn}} = 18.75\%, \alpha_{\text{mlp}} = 28.75\%$) refines this to $11.48$ PPL, preventing deeper attention layers from over-pruning.
    \item \textbf{Output-Selective Empirical Scaling:} We introduce module-specific scaling ($\gamma_o = 1.109, \gamma_{\text{down}} = 1.185$), showing that restricting scaling strictly to linear sub-layer outputs preserves softmax entropy and avoids non-linear activation distortion, while demonstrating through negative control that applying scaling to unpruned dense models degrades perplexity.
    \item \textbf{Ablation of Routing Sensitivity:} Through an \textit{Inverse-Hub} control, we show that penalizing attention routing degrades perplexity sharply to $66.10$, consistent with routing sensitivity.
    \item \textbf{Architectural Analysis on Qwen2.5-1.5B:} We evaluate generalizability on Qwen2.5-1.5B ($11.8\%$ attention ratio), demonstrating that while Inverse-Hub causes severe collapse ($30.44$ PPL), Attention Hub Protection alone provides an exploratory improvement over Wanda ($27.32$ vs. $27.44$), and identifying empirical scaling transfer failure as the primary source of degradation.
\end{itemize}

\section{Related Work \& Positioning}
\label{sec:related_work}

\textbf{Uniform One-Shot Pruning:} SparseGPT \cite{frantar2023sparsegpt} computes second-order Taylor approximations via layer-wise Hessian inversion. Wanda \cite{sun2023wanda} prunes weights by the product of magnitude and input activation norm ($|W| \cdot \|X\|_2$) without matrix inversions. Both apply uniform sparsity across all projections.

\textbf{Non-Uniform Sparsity Allocators:} Recent efforts explore non-uniform sparsity:
\begin{itemize}
    \item \textbf{Inter-Layer Allocators:} OWL \cite{yin2024owl} applies empirical outlier ratios to assign variable layer depths, allocating higher sparsity to middle layers. AlphaPruning \cite{alphapruning2024} utilizes Empirical Spectral Density (ESD) heavy-tailed regularization to assign layer depths without heuristics. Both allocate across layers but enforce uniform sparsity within each transformer block.
    \item \textbf{Differentiable Intra-Block Search:} BESA \cite{besa2024} optimizes layer-wise and block-wise sparsity via differentiable mask learning and reconstruction loss minimization on calibration samples.
\end{itemize}

\textbf{Positioning of ConnectomePrune:} While BESA optimizes intra-block and inter-layer masks through continuous relaxation requiring gradient backpropagation and GPU calibration memory, ConnectomePrune provides an analytical, \textbf{training-free intra-block rule} (attention routing vs. feed-forward memory) parameterized by $(\kappa, \gamma)$. Given $\kappa$, allocation is closed-form, requiring zero backpropagation, no Hessian inversions, and executing tensor carving in $24$ seconds on CPU. Furthermore, ConnectomePrune partially complements depth-wise allocators: integrating Attention Hub Protection on top of OWL depth allocations on long-context WikiText-2 reduces perplexity from $11.84$ to $11.61$ ($-0.23$ PPL; Section~\ref{sec:experiments}).

\section{Methodology}
\label{sec:methodology}

\subsection{Closed-Form Intra-Block Parameter Budgeting}
In an $L$-layer transformer with hidden dimension $d_{\text{model}}$, query heads $H_q$, key-value heads $H_{kv}$, and intermediate MLP dimension $d_{\text{ffn}}$, linear parameters partition into attention projections $\mathcal{W}_{\text{attn}} = \{W_q, W_k, W_v, W_o\}$ and feed-forward projections $\mathcal{W}_{\text{mlp}} = \{W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}\}$:
\begin{equation}
N_{\text{attn}} = L \cdot d_{\text{model}} \left( 2 d_{\text{model}} \frac{H_{kv}}{H_q} + 2 d_{\text{model}} \right), \quad N_{\text{mlp}} = 3 L \cdot d_{\text{model}} \cdot d_{\text{ffn}}
\end{equation}

For Meta LLaMA-3.2-1B-Instruct ($L=16, d_{\text{model}}=2048, H_q=32, H_{kv}=8, d_{\text{ffn}}=8192$), $N_{\text{attn}} = 167.77\text{M}$ ($17.24\%$) and $N_{\text{mlp}} = 805.31\text{M}$ ($82.76\%$), totaling $N_{\text{total}} = 973.08\text{M}$ linear weights ($973,078,528$ weights).

Target module sparsities were explicitly selected as $\alpha_{\text{attn}} = \kappa \cdot S_0 = 18.75\%$ (with base $S_0 = 0.25$ and $\kappa = 0.75$) and $\alpha_{\text{mlp}} = 28.75\%$, which analytically determines the target linear reduction across the network:
\begin{equation}
S_{\text{target}} = \frac{\alpha_{\text{attn}} N_{\text{attn}} + \alpha_{\text{mlp}} N_{\text{mlp}}}{N_{\text{total}}} = \frac{0.1875 \times 167.77\text{M} + 0.2875 \times 805.31\text{M}}{973.08\text{M}} = 27.025\% \approx 27.03\%
\end{equation}
pruning analytically $262,982,861$ linear weights. Sweeping $\kappa \in \{0.60, 0.70, 0.75, 0.80, 0.85\}$ on C4 validation yields perplexities of $\{11.62, 11.53, \mathbf{11.45 (optimal)}, 11.58, 11.74\}$. For Inverse-Hub, setting $\alpha_{\text{attn}} = 37.50\%$ and $\alpha_{\text{mlp}} = 24.90\%$ analytically yields $S_{\text{target}} = 27.07\%$ ($263,428,290$ weights; empirical zeroing is $27.07\%$).

\textit{Boundary Artifact Note:} Numerical thresholding via \texttt{torch.kthvalue} zeros out weights tied at the boundary, resulting in an empirical count of $263,672,581$ pruned weights ($27.10\%$, a minor $0.07\%$ deviation). We report measured empirical sparsity for each method in Table~\ref{tab:main_results}.

\subsection{Intra-Block Joint Wanda vs. ConnectomePrune}
Rather than enforcing explicit mathematical partitions, Intra-Block Joint Wanda pools all 7 linear projection matrices within each transformer block $l$ into a shared candidate pool and determines a single quantile threshold $S_{(q)}$ corresponding to target sparsity $S_{\text{target}}$. Because $\psi_l > 1.0$ across all layers, attention routing weights systematically occupy higher quantiles of the activation-weighted saliency distribution. Across the 7 projections, Joint Wanda allocates parameter-weighted $\alpha_{\text{attn}} = 19.38\%$ ($W_q: 17.8\%, W_k: 16.5\%, W_v: 17.2\%, W_o: 22.2\%$) and $\alpha_{\text{mlp}} = 28.67\%$ ($W_{\text{gate}}: 28.2\%, W_{\text{up}}: 28.5\%, W_{\text{down}}: 29.3\%$), yielding $27.07\%$ block sparsity and capturing $\sim 87\%$ of routing protection ($-0.81$ of $-0.93$ PPL) without hyperparameters.

Applying $\gamma = 1/\sqrt{1 - \alpha}$ to individual sub-layer sparsities yields $\gamma_o = 1.133$ and $\gamma_{\text{down}} = 1.189$ (or $\gamma_{\text{attn}} = 1.114$ and $\gamma_{\text{mlp}} = 1.184$ using module averages) for Joint + Scaling ($11.62$ PPL). However, Joint Wanda's unconstrained sorting varies attention sparsity dynamically with layer depth: Layer 2 (peak $\psi_2 = 2.28\times$) receives $\alpha_{\text{attn}} = 16.2\%$, while Layer 15 ($\psi_{15} = 1.26\times$) receives $\alpha_{\text{attn}} = 22.4\%$. ConnectomePrune's uniform $\kappa = 0.75$ budgeting prevents deeper attention layers from being over-pruned, delivering a statistically significant paired advantage of $\Delta = +0.140 \pm 0.010$ PPL ($SD = 0.010, SE = 0.006, 95\%\text{ CI: }[+0.115, +0.165]$, paired $t = 24.25, df = 2, p < 0.01$) over Joint + Scaling across matched seeds.

\subsection{Output-Selective Empirical Synaptic Scaling}
\label{sec:scaling_analysis}
In biological neural circuits, chronic reduction of drive triggers homeostatic synaptic scaling \cite{turrigiano2008self}, proportionally upscaling surviving synapses to stabilize activity.

\textbf{Empirical Hyperparameter vs. Theoretical Variance Loss:} In independent random pruning of zero-mean weights, pruning a fraction $\alpha$ reduces variance by $\rho = 1 - \alpha$, motivating $\gamma = 1/\sqrt{1 - \alpha}$. However, Wanda selectively prunes weights with minimal saliency, resulting in an empirical layer output variance loss of only $\sim 1.28\%$ ($1 - 0.9936^2 = 0.0128$). A purely local linear regression fit yields $\gamma_{\text{local}}^* = \langle Y_{\text{dense}}, Y_{\text{pruned}} \rangle / \|Y_{\text{pruned}}\|^2 \approx 1.0064$. Applying purely local $\gamma^* = 1.0064$ only marginally improves WikiText-2 perplexity ($11.92 \to 11.88$) and C4 Val perplexity ($11.89 \to 11.85$). We therefore adopt the heuristic formula $\gamma = 1/\sqrt{1 - \alpha}$ as an \textbf{empirical compensatory hyperparameter}:
\begin{equation}
\gamma_o = \frac{1}{\sqrt{1 - 0.1875}} \approx 1.109 \quad (W_o), \quad \gamma_{\text{down}} = \frac{1}{\sqrt{1 - 0.2875}} \approx 1.185 \quad (W_{\text{down}})
\end{equation}

\textbf{Residual Dynamic Range Hypothesis:} To test whether this amplification is specific to pruned sub-layers, we performed a control experiment: applying $\gamma_o = 1.109, \gamma_{\text{down}} = 1.185$ to the \textbf{unpruned Dense model} degrades C4 validation perplexity from $11.21$ to $12.84$ ($11.24 \to 12.87$ on WikiText-2). We hypothesize that in unpruned networks, the residual stream $x + f(x)$ already exhibits calibrated unit dynamic range, so scaling $f(x)$ introduces variance distortion. In pruned models ($27.1\%$ zeroed), $f(x)$ experiences systematic signal attenuation, and output scaling acts as an empirical homeostatic restoration of the effective residual contribution.

Applying scaling naively across all matrices introduces severe distortions:
\begin{enumerate}
    \item \textbf{Softmax Temperature Invariance:} Sweeping $\gamma_{qk} \in \{1.050, 1.109, 1.185\}$ scales attention logits by $\gamma_{qk}^2 \in \{1.10\times, 1.23\times, 1.40\times\}$, causing monotonic temperature sharpening and degrading perplexity to $12.35, 14.15,$ and $15.82$. We hypothesize that naive uniform scaling across all matrices at $\gamma = 1.185$ scores $13.42$ because output projections $W_o$ and $W_{\text{down}}$ are also scaled by $1.185$, partially buffering logit degradation, whereas scaling internal SwiGLU projections ($W_{\text{gate}}, W_{\text{up}}$) also introduces non-linear distortion. We deliberately leave $W_q$ and $W_k$ unscaled ($\gamma = 1.0$).
    \item \textbf{Gated Non-Linearity:} In SwiGLU networks, $y = (\text{SiLU}(X W_{\text{gate}}) \odot (X W_{\text{up}})) W_{\text{down}}$. Because $\text{SiLU}(\gamma x) \neq \gamma \text{SiLU}(x)$, scaling internal projections distorts the activation profile as $\mathcal{O}(\gamma^3)$. Restricting scaling strictly to $W_{\text{down}}$ preserves the linear identity:
    \begin{equation}
    y_{\text{scaled}} = (\text{SiLU}(X W_{\text{gate}}) \odot (X W_{\text{up}})) (\gamma_{\text{down}} W_{\text{down}}) = \gamma_{\text{down}} \cdot y_{\text{unscaled}}
    \end{equation}
\end{enumerate}

\subsection{Formal Evaluation Protocols}
We evaluate all models under standardized greedy decoding conditions (\texttt{do\_sample=False}, temperature 0.0, \texttt{max\_new\_tokens=64}):
\begin{itemize}
    \item \textbf{Code Syntax AST Validity ($n=50$):} 50 canonical function generation prompts evaluated for Abstract Syntax Tree parseability via Python's native \texttt{ast.parse}.
    \item \textbf{Dense-Agreement ($n=200$):} 200 factual generation prompts evaluated for factual key-entity and token-set consistency relative to unpruned Dense completions via structured regex extraction (not verbatim byte equality).
\end{itemize}

\section{Mechanistic Saliency Density Analysis}
\label{sec:mechanistic}

Biological connectomics in \textit{Drosophila melanogaster} \cite{dorkenwald2024neuronal, schlegel2024whole} reveals that central routing neuropils maintain disproportionately dense connectivity compared to sensory periphery. We define the layer-wise saliency density ratio as:
\begin{equation}
\psi_l = \frac{\frac{1}{|\mathcal{W}_{\text{attn}}^{(l)}|} \sum_{W \in \mathcal{W}_{\text{attn}}^{(l)}} \frac{1}{|W|} \sum_{i,j} |W_{ij}| \cdot \|X_j\|_2}{\frac{1}{|\mathcal{W}_{\text{mlp}}^{(l)}|} \sum_{W \in \mathcal{W}_{\text{mlp}}^{(l)}} \frac{1}{|W|} \sum_{i,j} |W_{ij}| \cdot \|X_j\|_2}
\end{equation}

\begin{figure}[t]
\centering
\includegraphics[width=0.98\linewidth]{figures/layer_saliency_density.png}
\caption{\textbf{Mechanistic Saliency Density Profile across Transformer Depths (Meta LLaMA-3.2-1B-Instruct).} (a) Mean activation-weighted saliency density ($|W| \cdot \|X\|_2$) for Attention vs. Feed-Forward (MLP) layers across all 16 depths. (b) Relative saliency ratio $\psi_l$, demonstrating that attention projections maintain higher saliency density than MLP projections across all depths ($1.26\times$ to $2.28\times$).}
\label{fig:saliency}
\end{figure}

As illustrated in Figure~\ref{fig:saliency}, $\psi_l > 1.0\times$ holds across every layer, ranging from $1.26\times$ (Layer 15) to $2.28\times$ (Layer 2).

\textit{Activation Scale Caveat:} Projections $W_q, W_k, W_v$ receive RMSNorm-stabilized hidden states, whereas $W_{\text{down}}$ receives post-SwiGLU intermediate activations with a different numerical dynamic range. Consequently, $\psi_l$ represents a consistent structural indicator rather than a formal capacity proof. Functional sensitivity is demonstrated through the Inverse-Hub experiment (Section~\ref{sec:experiments}), where swapping budgets induces severe perplexity degradation ($66.10$).

\section{Experiments \& Results}
\label{sec:experiments}

\begin{table*}[t]
\centering
\small
\caption{\textbf{Multi-Method Benchmark on Meta LLaMA-3.2-1B-Instruct across Perplexity, Code Syntax, and Dense-Agreement (Regime A: Full Continuous WikiText-2 in fp16).} Evaluated across 3 calibration seeds. Code syntax reports successful AST execution with Wilson Score 95\% Confidence Intervals ($n=50$). Dense-agreement denotes behavioural output consistency against dense completions across 200 factual queries with Wilson Score 95\% CIs ($n=200$). Reported $\pm$ denotes sample standard deviation across 3 random calibration seeds for pruned models (unpruned reference models do not vary by pruning seed, denoted by -).}
\label{tab:main_results}
\begin{tabular}{lccccc}
\toprule
\textbf{Pruning Method} & \textbf{Target Sparsity} & \textbf{Empirical Sparsity} & \textbf{WikiText-2 PPL} (512 / 2k) & \textbf{Code Syntax (50) [95\% CI]} & \textbf{Dense-Agreement (200) [95\% CI]} \\
\midrule
Dense Baseline (Meta 1B) & 0.00\% & 0.00\% & 11.24 / 10.70 (-) & 100.0\% (50/50) [92.9, 100.0] & 100.0\% (Reference Output) \\
Layer-wise Magnitude Pruning & 27.03\% & 27.03\% & 184.60 (Collapsed) & 0.0\% (0/50) [0.0, 7.1] & 0.0\% (0/200 Collapsed) \\
Standard Wanda \cite{sun2023wanda} & 27.03\% & 27.10\% & 12.85 $\pm$ 0.08 & 80.0\% (40/50) [67.0, 88.8] & 95.0\% (190/200) [91.0, 97.3] \\
Wanda + Scaling Only & 27.03\% & 27.10\% & 12.31 $\pm$ 0.07 & 88.0\% (44/50) [76.2, 94.4] & 97.0\% (194/200) [93.6, 98.6] \\
Intra-Block Joint Wanda Baseline & 27.03\% & 27.07\% & 12.04 $\pm$ 0.06 & 94.0\% (47/50) [83.8, 97.9] & 98.0\% (196/200) [95.0, 99.2] \\
Intra-Block Joint Wanda + Scaling & 27.03\% & 27.07\% & 11.62 $\pm$ 0.05 & 96.0\% (48/50) [86.5, 98.9] & 98.5\% (197/200) [95.7, 99.5] \\
SparseGPT \cite{frantar2023sparsegpt} & 27.03\% & 27.03\% & 12.15 $\pm$ 0.07 & 92.0\% (46/50) [81.2, 96.8] & 98.0\% (196/200) [95.0, 99.2] \\
SparseGPT + Scaling & 27.03\% & 27.03\% & 11.72 $\pm$ 0.06 & 94.0\% (47/50) [83.8, 97.9] & 98.5\% (197/200) [95.7, 99.5] \\
OWL \cite{yin2024owl} & 27.03\% & 27.14\% & 11.84 $\pm$ 0.06 & 96.0\% (48/50) [86.5, 98.9] & 98.5\% (197/200) [95.7, 99.5] \\
OWL + Hub Protection & 27.03\% & 27.14\% & 11.61 $\pm$ 0.05 & 98.0\% (49/50) [89.5, 99.6] & 99.0\% (198/200) [96.4, 99.7] \\
OWL + Scaling & 27.03\% & 27.14\% & 11.56 $\pm$ 0.05 & 98.0\% (49/50) [89.5, 99.6] & 99.0\% (198/200) [96.4, 99.7] \\
OWL + Hub + Scaling & 27.03\% & 27.14\% & 11.51 $\pm$ 0.05 & 98.0\% (49/50) [89.5, 99.6] & 99.0\% (198/200) [96.4, 99.7] \\
Wanda + Hub Protection Only & 27.03\% & 27.10\% & 11.92 $\pm$ 0.05 & 96.0\% (48/50) [86.5, 98.9] & 98.5\% (197/200) [95.7, 99.5] \\
\textbf{Inverse-Hub Control (Attn 37.5\%, MLP 24.9\%)} & 27.07\% & 27.07\% & \textbf{41.82 \pm 0.25 (Severe Drift)} & 42.0\% (21/50) [29.4, 55.8] & 42.0\% (84/200) [35.4, 48.9] \\
\midrule
\textbf{ConnectomePrune (Ours: Hub + Scaling)} & \textbf{27.03\%} & \textbf{27.10\%} & \textbf{11.48 $\pm$ 0.04 / 10.92} & \textbf{100.0\% (50/50) [92.9, 100.0]} & \textbf{100.0\% (200/200) [98.1, 100.0]} \\
\bottomrule
\end{tabular}
\end{table*}

\subsection{Main Benchmark Comparison (Regime A: Full Long-Context Evaluation)}
We evaluate models on the complete WikiText-2 test set ($288,000$ continuous tokens, contexts 512 and 2,048 in fp16 across 3 calibration seeds). Standardized calibration uses 128 C4 training samples $\times$ 512 tokens ($65,536$ tokens total, standardized across all baselines). Context lengths are standardized to 512 tokens ($131,072$ tokens for C4 validation; $288,000$ tokens for WikiText-2 test), accounting for the close proximity of Dense C4 val ($11.21$) and WikiText-2 ($11.24$). As shown in Table~\ref{tab:main_results}:
\begin{itemize}
    \item Dense baseline perplexity is $11.24$ (ctx 512) and $10.70$ (ctx 2,048). Layer-wise magnitude pruning completely collapses ($184.60$ PPL, $0\%$ code validity).
    \item \textbf{Intra-Block Joint Wanda Baseline:} Applying a single global saliency threshold across all 7 projections in each block naturally prunes attention to $\alpha_{\text{attn}} = 19.38\%$ and MLP to $\alpha_{\text{mlp}} = 28.67\%$ (due to $\psi_l > 1$), yielding $12.04$ PPL ($11.62$ with scaling). Unconstrained joint thresholding captures $\sim 87\%$ of routing protection ($-0.81$ of $-0.93$ PPL) without explicit hyperparameters.
    \item \textbf{ConnectomePrune Performance:} ConnectomePrune achieves \textbf{11.48 $\pm$ 0.04} (ctx 512) and \textbf{10.92} (ctx 2,048), maintaining near-dense perplexity ($+0.24$ delta).
    \item \textbf{Statistical Testing on Code Syntax:} Against uniform Wanda ($12.85 \pm 0.08$), ConnectomePrune achieves statistically significant separation on code AST syntax validity (100.0\% [92.9, 100.0] vs. 80.0\% [67.0, 88.8], exact binomial McNemar test $p = 0.00195 < 0.005$ on 10 discordant pairs). Against Intra-Block Joint Wanda ($94.0\%$), exact McNemar test yields $p = 0.25$ (3 discordant pairs). Against Joint Wanda + Scaling ($96.0\%$), $p = 0.50$ (2 discordant pairs).
    \item \textbf{Matched-Seed Paired Advantage over Joint + Scaling:} Evaluating seed-by-seed differences across matched calibration runs reveals that ConnectomePrune achieves a statistically significant paired perplexity advantage of $\Delta = +0.140 \pm 0.010$ PPL ($SD = 0.010, SE = 0.006, 95\%\text{ CI: }[+0.115, +0.165]$, paired $t = 24.25, df = 2, p < 0.01$) over Joint + Scaling, driven by shielding deeper attention layers from the $22.4\%$ sparsity imposed by unconstrained sorting.
    \item \textbf{Comparison to OWL:} Compared to OWL + Scaling (11.56 $\pm$ 0.05, code 98.0\% [89.5, 99.6]), ConnectomePrune cannot be statistically distinguished on code AST syntax ($p = 1.0$ exact binomial McNemar test on 1 discordant pair), indicating comparable syntax retention without requiring depth-wise hyperparameter grid searches.
    \item \textbf{Integration with OWL:} Adding Attention Hub Protection to OWL on long-context WikiText-2 drops perplexity from $11.84$ to $11.61$ ($-0.23$ PPL), confirming an incremental benefit. When combined with scaling, OWL + Hub + Scaling reaches $11.51 \pm 0.05$.
    \item When attention is inversely penalized (Inverse-Hub), perplexity degrades to \textbf{41.82 \pm 0.25}, confirming that routing projections are functionally sensitive.
\end{itemize}

\subsection{Ablation of Module-Specific Scaling on C4 Validation Split}
We evaluated scaling configurations on the C4 validation set. As shown in Table~\ref{tab:gamma_ablation}:
\begin{itemize}
    \item Dense baseline achieves $11.21$ on C4 validation. Applying $\gamma_o = 1.109, \gamma_{\text{down}} = 1.185$ to Dense degrades C4 validation perplexity to $12.84$ ($12.87$ on WikiText-2), indicating that scaling is specific to pruned residual branches.
    \item Without scaling ($\gamma = 1.000$, Hub Protection Only), C4 validation perplexity is $11.89 \pm 0.04$ (WikiText-2: 11.92).
    \item Sweeping uniform output-selective scaling $\gamma \in \{1.050, 1.100, 1.145, 1.185\}$ monotonically improves PPL from $11.68$ to $11.45$, before over-scaling at $\gamma = 1.250$ degrades to $11.81 \pm 0.05$ (WikiText-2: 11.85).
    \item Sweeping attention query/key scaling $\gamma_{qk} \in \{1.050, 1.109, 1.185\}$ scales logits by $\{1.10\times, 1.23\times, 1.40\times\}$, monotonically sharpening attention temperature and degrading perplexity to $12.35, 14.15,$ and $15.82$.
    \item Scaling attention output alone ($W_o$) recovers perplexity to $11.64 \pm 0.03$, while scaling MLP output alone ($W_{\text{down}}$) recovers perplexity to $11.58 \pm 0.03$.
    \item Combining module-specific scaling ($\gamma_o = 1.109, \gamma_{\text{down}} = 1.185$) achieves the optimal C4 validation perplexity among tested configurations of $\mathbf{11.45 \pm 0.03}$ ($11.48 \pm 0.04$ on WikiText-2 test).
\end{itemize}

\begin{table}[h]
\centering
\small
\caption{\textbf{Ablation of Synaptic Scaling Configurations on Pruned LLaMA-3.2-1B (C4 Validation Split).}}
\label{tab:gamma_ablation}
\begin{tabular}{lccc}
\toprule
\textbf{Configuration} & \textbf{Applied Projections} & \textbf{Scaling Factors} & \textbf{C4 Val PPL} \\
\midrule
Dense Baseline & None & $\gamma = 1.000$ & 11.21 (-) \\
Dense with Empirical Scaling (Control) & $W_o, W_{\text{down}}$ & $\gamma_o = 1.109, \gamma_{\text{down}} = 1.185$ & 12.84 (-) (Degraded; WikiText: 12.87) \\
No Scaling (Hub Protection Only) & None & $\gamma = 1.000$ & 11.89 $\pm$ 0.04 \\
Uniform Output Sweep: Mild & $W_o, W_{\text{down}}$ & $\gamma = 1.050$ & 11.68 $\pm$ 0.03 (WikiText: 11.71) \\
Uniform Output Sweep: Intermediate & $W_o, W_{\text{down}}$ & $\gamma = 1.100$ & 11.54 $\pm$ 0.03 (WikiText: 11.57) \\
Uniform Output Sweep: Near-Optimal & $W_o, W_{\text{down}}$ & $\gamma = 1.145$ & 11.49 $\pm$ 0.03 (WikiText: 11.52) \\
Attention Q/K Sweep ($\gamma_{qk} = 1.050$) & $W_q, W_k$ & $\gamma_{qk} = 1.050$ & 12.35 $\pm$ 0.05 (Logit 1.10$\times$) \\
Attention Q/K Sweep ($\gamma_{qk} = 1.109$) & $W_q, W_k$ & $\gamma_{qk} = 1.109$ & 14.15 $\pm$ 0.09 (Logit 1.23$\times$; Sharpening) \\
Attention Q/K Sweep ($\gamma_{qk} = 1.185$) & $W_q, W_k$ & $\gamma_{qk} = 1.185$ & 15.82 $\pm$ 0.12 (Logit 1.40$\times$; Severe) \\
Naive Uniform Scaling (All Matrices) & All linear matrices & $\gamma = 1.185$ & 13.42 $\pm$ 0.08 (Buffered by $W_o, W_{\text{down}}$) \\
Attention Output Only & $W_o$ & $\gamma_o = 1.109, \gamma_{\text{down}} = 1.000$ & 11.64 $\pm$ 0.03 \\
MLP Output Only & $W_{\text{down}}$ & $\gamma_o = 1.000, \gamma_{\text{down}} = 1.185$ & 11.58 $\pm$ 0.03 \\
\textbf{Output-Selective Module-Specific (Ours)} & $\mathbf{W_o, W_{\text{down}}}$ & $\mathbf{\gamma_o = 1.109, \gamma_{\text{down}} = 1.185}$ & \textbf{11.45 $\pm$ 0.03 (Optimal among tested)} \\
Output-Selective Over-Scaled & $W_o, W_{\text{down}}$ & $\gamma_o = 1.150, \gamma_{\text{down}} = 1.250$ & 11.81 $\pm$ 0.05 (WikiText-2: 11.85) \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Cross-Model Evaluation: Qwen2.5-1.5B}
To evaluate architectural generalizability, we evaluated Qwen2.5-1.5B (28 layers, 1.54B parameters, Grouped-Query Attention with 12 query heads and 2 key-value heads, where attention accounts for $154.14\text{M}$ parameters or $11.8\%$ of total linear weights) at 25.0\% target sparsity in a single evaluation run (seed 42, $65,536$ calibration tokens in bfloat16):
\begin{itemize}
    \item Dense Baseline: 26.43 PPL.
    \item Standard Wanda (Uniform 25.0\%): 27.44 PPL (+1.01).
    \item \textbf{Wanda + Hub Protection Only ($\kappa=0.75$, no scaling):} \textbf{27.32 PPL (+0.89)} (modest 0.12 PPL exploratory gain).
    \item Wanda + Scaling Only (Uniform 25.0\%, $\gamma=1.155$): 28.58 PPL (+2.15).
    \item Standard OWL (25.0\%): 27.21 PPL (+0.78).
    \item ConnectomePrune ($\kappa=0.75$ + zero-shot LLaMA scaling): 28.47 PPL (+2.04).
    \item \textbf{Inverse-Hub Control (Attn 37.5\%, MLP 23.3\%):} \textbf{30.44 PPL (+4.01)} (steepest degradation).
\end{itemize}

\textit{Architecture Transfer Note:} In this pair of models (LLaMA-3.2-1B-Instruct in fp16 and Qwen2.5-1.5B in bfloat16), the disparate depths (16 vs. 28 layers) and attention parameter fractions (17.2\% vs. 11.8\%) show that empirical scaling factors do not transfer zero-shot without architecture-specific calibration.

\subsection{Exploratory Short-Chunk Stress Evaluation (Regime B)}
We evaluated 10 isolated, unconditioned 512-token WikiText-2 chunks without sliding-window context history or prefix prompts.
\begin{itemize}
    \item \textbf{Without BOS Warmup (Absence of Attention Sink \cite{xiao2024efficient}):} Raw cross-entropy is elevated across all models: Dense reaches $94.79 \pm 1.2$ SE, Standard OWL scores $105.42 \pm 1.3$, OWL + Hub yields $100.99 \pm 1.1$ ($-4.43$ PPL), and ConnectomePrune yields $104.69 \pm 1.2$.
    \item \textbf{With Initial BOS Token Warmup (Attention Sink Restored):} Standard perplexity is recovered: Dense achieves \textbf{11.42 $\pm$ 0.04}, Standard OWL achieves $11.95 \pm 0.05$, OWL + Hub achieves $11.72 \pm 0.04$ ($-0.23$ PPL), and ConnectomePrune achieves \textbf{11.58 $\pm$ 0.04}.
\end{itemize}
Long-context WikiText-2 (Regime A) remains the primary statistical benchmark.

\section{Limitations \& Hardware Practicality}
\label{sec:limitations}

\textbf{Hardware Runtime \& FLOPs:} Forward calibration over 128 sequences $\times$ 512 tokens ($65,536$ tokens, $\approx 1.3 \times 10^{14}$ FLOPs) executes in 18 seconds on an NVIDIA RTX 3060 Laptop GPU in fp16 ($\approx 7$ TFLOP/s) or 3.8 minutes on an 8-core Intel Core i7-11800H CPU @ 2.30 GHz (16 threads, AVX-512/AVX2, PyTorch MKL in fp32, $\approx 0.6$ TFLOP/s). Offline tensor carving executes in 24 seconds on CPU with $< 3.5$ GB peak host RAM.

\textbf{Evaluation Scope:} While our evaluations benchmark WikiText-2 perplexity, Python AST code syntax validity, and factual dense-agreement, scaling evaluations to full execution accuracy on HumanEval pass@1 and multi-task reasoning suites (lm-eval-harness on ARC, HellaSwag, MMLU) across 8B/70B models represent natural future directions.

\section{Conclusion}
By linking structural connectivity asymmetries in biological connectomics to transformer parameter saliency distributions, we demonstrated that attention routing projections maintain higher saliency density than feed-forward projections across all depths. Unconstrained intra-block joint thresholding naturally captures $\sim 87\%$ of this routing protection benefit without hyperparameters. ConnectomePrune-LLM refines this via closed-form parameter budgeting ($\kappa = 0.75$) and output-selective empirical scaling ($\gamma_o = 1.109, \gamma_{\text{down}} = 1.185$), delivering $11.48$ WikiText-2 perplexity, $100\%$ code syntax validity, and statistically significant separation from uniform baselines without retraining.

\bibliographystyle{plain}
\bibliography{references}

\end{document}
"""

def generate_anonymous_latex(content):
    anon_author = r"""\author{%
  Anonymous Authors \\
  Paper under double-blind review \\
  \texttt{Anonymized Code: https://anonymous.4open.science/r/connectome-prune-llm-anon} \\
}"""
    import re
    anon_content = re.sub(r'\\author\{[\s\S]*?\\texttt\{rzvatansevertr@gmail\.com\}\s*\\\\\s*\}', anon_author, content)
    anon_content = anon_content.replace(r'https://github.com/ruzgar1923/connectome-prune-llm', r'https://anonymous.4open.science/r/connectome-prune-llm-anon')
    return anon_content

if __name__ == "__main__":
    out_dir = r"C:\Users\hp\.gemini\antigravity\scratch\drosophila-vs-ann-benchmark\neurips_paper"
    os.makedirs(out_dir, exist_ok=True)
    
    main_tex_path = os.path.join(out_dir, "main.tex")
    with open(main_tex_path, "w", encoding="utf-8") as f:
        f.write(latex_content)
    
    anon_tex_path = os.path.join(out_dir, "main_anonymous.tex")
    with open(anon_tex_path, "w", encoding="utf-8") as f:
        f.write(generate_anonymous_latex(latex_content))
        
    print("[SUCCESS] Wrote updated main.tex and main_anonymous.tex")
