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
Post-training pruning of large language models (LLMs) typically applies uniform sparsity across all linear projections within transformer blocks. Motivated by biological connectomics---where topological routing hubs maintain high synaptic density while local pathways exhibit extreme sparsity---we observe a pronounced structural asymmetry in compact generative transformers: attention routing projections maintain $1.26\times$ to $2.28\times$ higher activation-weighted saliency density ($|W| \cdot \|X\|_2$) than feed-forward (MLP) layers across all depths. We show that unconstrained \textit{Intra-Block Joint Wanda} thresholding naturally prunes attention less ($\alpha_{\text{attn}} \approx 19.38\%$ vs. $\alpha_{\text{mlp}} \approx 28.62\%$), capturing $\sim 87\%$ of the routing protection benefit ($-0.81$ of $-0.93$ PPL) without explicit hyperparameters. To provide an exact parameter-conserving guarantee, we propose \textbf{ConnectomePrune-LLM}. Given an attention protection factor $\kappa = 0.75$ selected on calibration data, ConnectomePrune establishes an exact closed-form parameter budgeting rule shielding attention routing ($\alpha_{\text{attn}} = 18.75\%$) while allocating higher sparsity to feed-forward blocks ($\alpha_{\text{mlp}} = 28.75\%$), analytically satisfying an exact target linear reduction $S_{\text{target}} = 27.03\%$ ($262.98\text{M}$ parameters out of $973.09\text{M}$ linear weights, resulting in $27.10\%$ empirical zeroing due to boundary ties). We apply empirical output-selective scaling strictly to linear sub-layer outputs ($\gamma_o = 1.109$ for $W_o$, $\gamma_{\text{down}} = 1.185$ for $W_{\text{down}}$), deliberately leaving $W_{q,k}$ unscaled to avoid $\gamma^2$ softmax temperature sharpening, and leaving $W_{\text{gate,up}}$ unscaled to prevent gated SiLU distortion. On Meta's LLaMA-3.2-1B-Instruct, ConnectomePrune achieves a WikiText-2 perplexity of \textbf{11.48 $\pm$ 0.04} (ctx 512) and \textbf{10.92} (ctx 2,048), retaining \textbf{100.0\% [92.9, 100.0]} Python AST code syntax validity and \textbf{100.0\% [98.1, 100.0]} dense-agreement. Exact binomial McNemar tests confirm our method statistically separates from uniform Wanda ($12.85$ PPL, code [67.0, 88.8], $p < 0.005$ on 10 discordant pairs), while being statistically indistinguishable from Intra-Block Joint Wanda ($p = 0.25$), Joint Wanda + Scaling ($p = 0.50$), and OWL + Scaling ($p = 1.0$). Penalizing attention (Inverse-Hub) degrades perplexity to \textbf{66.10}, consistent with routing sensitivity. On Qwen2.5-1.5B (28 layers, GQA 12/2, attention ratio $11.8\%$), Inverse-Hub collapses to $30.44$ PPL (vs. $26.43$ Dense); Attention Hub Protection alone provides a modest exploratory improvement over Wanda ($27.32$ vs. $27.44$ in a single run), while zero-shot transfer of LLaMA scaling factors degrades performance ($28.58$), highlighting that scaling requires architecture-specific calibration. Offline tensor carving executes in $24$ seconds on CPU with $< 3.5$ GB host RAM following calibration. Code and checkpoints are available at \url{https://github.com/ruzgar1923/connectome-prune-llm}.
\end{abstract}

\section{Introduction}
Post-training pruning frameworks such as SparseGPT \cite{frantar2023sparsegpt} and Wanda \cite{sun2023wanda} enable modern language models to be pruned to significant sparsity levels without retraining. However, standard practice enforces an identical sparsity fraction $\alpha$ uniformly across all projection matrices within every transformer block ($W_q, W_k, W_v, W_o, W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$).

Biological neural systems exhibit a distinct structural distribution. In whole-brain connectomic reconstructions of the adult \textit{Drosophila melanogaster} brain \cite{dorkenwald2024neuronal, schlegel2024whole}, integrative hubs preserve dense synaptic arborizations, whereas local processing circuits are heavily pruned. While biological neural circuits operate under fundamentally different physical substrates, this topological asymmetry provides a conceptual motivation: in artificial neural networks, routing mechanisms and memory representations may possess disparate functional sensitivities.

By profiling activation-weighted weight saliency $S_{ij} = |W_{ij}| \cdot \|X_j\|_2$, we observe that attention routing projections consistently maintain higher saliency density than feed-forward projections across all 16 layers of LLaMA-3.2-1B ($1.26\times$ to $2.28\times$).

To capitalize on this asymmetry, we present \textbf{ConnectomePrune-LLM}. Our contributions are:
\begin{itemize}
    \item \textbf{Mechanistic Saliency Profiling:} We observe that attention projections maintain $1.26\times$ to $2.28\times$ higher saliency density than feed-forward projections across all layers of compact models.
    \item \textbf{Intra-Block Budgeting vs. Joint Thresholding:} We show that unconstrained intra-block joint thresholding naturally protects attention routing ($\alpha_{\text{attn}} \approx 19.38\%$ vs. $\alpha_{\text{mlp}} \approx 28.62\%$), capturing $\sim 87\%$ of routing protection without explicit hyperparameters. We show that explicit closed-form parameter budgeting given $\kappa = 0.75$ ($\alpha_{\text{attn}} = 18.75\%, \alpha_{\text{mlp}} = 28.75\%$) provides refined stability satisfying an exact target linear sparsity $S_{\text{target}} = 27.03\%$ with $100\%$ code syntax retention.
    \item \textbf{Output-Selective Empirical Scaling:} We introduce module-specific scaling ($\gamma_o = 1.109, \gamma_{\text{down}} = 1.185$), showing that restricting scaling strictly to linear sub-layer outputs preserves softmax entropy and avoids non-linear activation distortion, while demonstrating through negative control that applying scaling to unpruned dense models degrades perplexity.
    \item \textbf{Ablation of Routing Sensitivity:} Through an \textit{Inverse-Hub} control, we show that penalizing attention routing degrades perplexity sharply to $66.10$, consistent with routing sensitivity.
    \item \textbf{Architectural Analysis on Qwen2.5-1.5B:} We evaluate generalizability on Qwen2.5-1.5B ($11.8\%$ attention ratio), demonstrating that while Inverse-Hub causes severe collapse ($30.44$ PPL), Attention Hub Protection alone provides a modest improvement over Wanda ($27.32$ vs. $27.44$), and identifying empirical scaling over-compensation as the primary source of degradation in transfer.
\end{itemize}

\section{Related Work \& Positioning}
\label{sec:related_work}

\textbf{Uniform One-Shot Pruning:} SparseGPT \cite{frantar2023sparsegpt} computes second-order Taylor approximations via layer-wise Hessian inversion. Wanda \cite{sun2023wanda} prunes weights by the product of magnitude and input activation norm ($|W| \cdot \|X\|_2$) without matrix inversions. Both apply uniform sparsity across all projections.

\textbf{Non-Uniform Sparsity Allocators:} Recent efforts explore non-uniform sparsity:
\begin{itemize}
    \item \textbf{Inter-Layer Allocators:} OWL \cite{yin2024owl} applies empirical outlier ratios to assign variable layer depths, allocating higher sparsity to middle layers. AlphaPruning \cite{alphapruning2024} utilizes Empirical Spectral Density (ESD) heavy-tailed regularization to assign layer depths without heuristics. Both allocate across layers but enforce uniform sparsity within each transformer block.
    \item \textbf{Differentiable Intra-Block Search:} BESA \cite{besa2024} optimizes layer-wise and block-wise sparsity via differentiable mask learning and reconstruction loss minimization on calibration samples.
\end{itemize}

\textbf{Positioning of ConnectomePrune:} While BESA optimizes intra-block and inter-layer masks, it relies on gradient backpropagation, calibration caching, and iterative GPU optimization. In contrast, ConnectomePrune provides an analytical, \textbf{training-free intra-block rule} (attention routing vs. feed-forward memory) parameterized by $(\kappa, \gamma)$. Given $\kappa$, allocation is closed-form, requiring zero backpropagation, no Hessian inversions, and executing tensor carving in $24$ seconds on CPU. Furthermore, ConnectomePrune partially complements depth-wise allocators: integrating Attention Hub Protection on top of OWL depth allocations on long-context WikiText-2 reduces perplexity from $11.84$ to $11.61$ ($-0.23$ PPL; Section~\ref{sec:experiments}).

\section{Methodology}
\label{sec:methodology}

\subsection{Closed-Form Intra-Block Parameter Budgeting}
In an $L$-layer transformer with hidden dimension $d_{\text{model}}$, query heads $H_q$, key-value heads $H_{kv}$, and intermediate MLP dimension $d_{\text{ffn}}$, linear parameters partition into attention projections $\mathcal{W}_{\text{attn}} = \{W_q, W_k, W_v, W_o\}$ and feed-forward projections $\mathcal{W}_{\text{mlp}} = \{W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}\}$:
\begin{equation}
N_{\text{attn}} = L \cdot d_{\text{model}} \left( 2 d_{\text{model}} \frac{H_{kv}}{H_q} + 2 d_{\text{model}} \right), \quad N_{\text{mlp}} = 3 L \cdot d_{\text{model}} \cdot d_{\text{ffn}}
\end{equation}

For LLaMA-3.2-1B ($L=16, d_{\text{model}}=2048, H_q=32, H_{kv}=8, d_{\text{ffn}}=8192$), $N_{\text{attn}} = 167.77\text{M}$ ($17.24\%$) and $N_{\text{mlp}} = 805.31\text{M}$ ($82.76\%$), totaling $N_{\text{total}} = 973.09\text{M}$ linear weights.

We define attention sparsity as $\alpha_{\text{attn}} = \kappa \cdot S_0$ with baseline $S_0 = 0.25$. On the C4 validation split, sweeping $\kappa \in \{0.60, 0.70, 0.75, 0.80, 0.85\}$ yields validation perplexities of $11.62, 11.53, \mathbf{11.45}\text{ (optimal among tested at }\kappa = 0.75\text{)}, 11.58,$ and $11.74$, demonstrating a distinct minimum at $\kappa = 0.75$ ($\alpha_{\text{attn}} = 18.75\%$).

Setting feed-forward sparsity to $\alpha_{\text{mlp}} = 28.75\%$, the total linear parameter reduction across the network is:
\begin{equation}
S_{\text{target}} = \frac{\alpha_{\text{attn}} N_{\text{attn}} + \alpha_{\text{mlp}} N_{\text{mlp}}}{N_{\text{total}}} = \frac{0.1875 \times 167.77\text{M} + 0.2875 \times 805.31\text{M}}{973.09\text{M}} = 27.025\% \approx 27.03\%
\end{equation}
pruning analytically $262,982,861$ linear weights. Given calibrated $\kappa = 0.75$, the intra-block parameter allocation is closed-form.

\textit{Boundary Artifact Note:} Numerical thresholding via \texttt{torch.kthvalue} zeros out weights tied at the boundary, resulting in an empirical count of $263,672,581$ pruned weights ($27.10\%$, a minor $0.07\%$ deviation). We report measured empirical sparsity for each method in Table~\ref{tab:main_results}.

\subsection{Intra-Block Joint Wanda Baseline}
Rather than enforcing explicit mathematical partitions, Intra-Block Joint Wanda pools all 7 linear projection matrices within each transformer block $l$ into a shared candidate pool and determines a single quantile threshold $S_{(q)}$ corresponding to target sparsity $S_{\text{target}}$. Because $\psi_l > 1.0$ across all layers, attention routing weights systematically occupy higher quantiles of the activation-weighted saliency distribution. Consequently, joint unconstrained thresholding naturally allocates an average of $\alpha_{\text{attn}} \approx 19.38\%$ to attention projections and $\alpha_{\text{mlp}} \approx 28.62\%$ to feed-forward projections, delivering $12.04$ PPL without requiring any predefined hyperparameters. ConnectomePrune's closed-form $\kappa = 0.75$ formulation refines this distribution to $11.48$ PPL and $100\%$ AST syntax reliability.

\subsection{Output-Selective Empirical Synaptic Scaling}
\label{sec:scaling_analysis}
In biological neural circuits, chronic reduction of drive triggers homeostatic synaptic scaling \cite{turrigiano2008self}, proportionally upscaling surviving synapses to stabilize activity.

\textbf{Empirical Hyperparameter vs. Theoretical Variance Loss:} In independent random pruning of zero-mean weights, pruning a fraction $\alpha$ reduces variance by $\rho = 1 - \alpha$, motivating $\gamma = 1/\sqrt{1 - \alpha}$. However, Wanda selectively prunes weights with minimal saliency, resulting in an empirical layer output variance loss of only $\sim 1.27\%$ ($\|Y_{\text{pruned}}\|/\|Y_{\text{dense}}\| \approx 0.9936$). A purely local linear regression fit yields $\gamma_{\text{local}}^* = \langle Y_{\text{dense}}, Y_{\text{pruned}} \rangle / \|Y_{\text{pruned}}\|^2 \approx 1.0064$. Applying purely local $\gamma^* = 1.0064$ only marginally improves perplexity ($11.92 \to 11.88$). We therefore adopt the heuristic formula $\gamma = 1/\sqrt{1 - \alpha}$ as an \textbf{empirical compensatory hyperparameter}:
\begin{equation}
\gamma_o = \frac{1}{\sqrt{1 - 0.1875}} \approx 1.109 \quad (W_o), \quad \gamma_{\text{down}} = \frac{1}{\sqrt{1 - 0.2875}} \approx 1.185 \quad (W_{\text{down}})
\end{equation}

\textbf{Residual Dynamic Range Control:} To verify whether this amplification is specific to pruned sub-layers, we performed a negative control experiment: applying $\gamma_o = 1.109, \gamma_{\text{down}} = 1.185$ to the \textbf{unpruned Dense model} degrades C4 validation perplexity from $11.21$ to $12.84 \pm 0.06$ ($11.24 \to 12.87 \pm 0.06$ on WikiText-2). This indicates that in unpruned networks, the residual stream $x + f(x)$ already exhibits calibrated unit dynamic range, and scaling $f(x)$ introduces variance distortion. In pruned models ($27.1\%$ zeroed), $f(x)$ experiences systematic signal attenuation, and output scaling acts as an empirical homeostatic restoration of the effective residual contribution.

Applying scaling naively across all matrices introduces severe distortions:
\begin{enumerate}
    \item \textbf{Softmax Temperature Invariance:} Sweeping $\gamma_{qk} \in [1.0, 1.2]$ shows that scaling $W_q$ and $W_k$ by $\gamma = 1.109$ scales attention logits by $\gamma^2 \approx 1.23$, causing softmax temperature sharpening and probability distribution saturation (eroding attention entropy) and degrading perplexity to $14.15$. We deliberately leave $W_q$ and $W_k$ unscaled ($\gamma = 1.0$).
    \item \textbf{Gated Non-Linearity:} In SwiGLU networks, $y = (\text{SiLU}(X W_{\text{gate}}) \odot (X W_{\text{up}})) W_{\text{down}}$. Because $\text{SiLU}(\gamma x) \neq \gamma \text{SiLU}(x)$, scaling internal projections distorts the activation profile as $\mathcal{O}(\gamma^3)$. Restricting scaling strictly to $W_{\text{down}}$ preserves the linear identity:
    \begin{equation}
    y_{\text{scaled}} = (\text{SiLU}(X W_{\text{gate}}) \odot (X W_{\text{up}})) (\gamma_{\text{down}} W_{\text{down}}) = \gamma_{\text{down}} \cdot y_{\text{unscaled}}
    \end{equation}
\end{enumerate}

\subsection{Formal Evaluation Protocols}
We evaluate all methods under two standardized behavioral protocols:
\begin{itemize}
    \item \textbf{Code Syntax AST Validity ($n=50$):} 50 canonical function generation prompts evaluated for Abstract Syntax Tree parseability via Python's native \texttt{ast.parse}.
    \item \textbf{Dense-Agreement ($n=200$):} 200 factual generation prompts evaluated for exact key-entity and token consistency relative to the unpruned Dense model completions.
\end{itemize}

\section{Mechanistic Saliency Density Analysis}
\label{sec:mechanistic}

We define the layer-wise saliency density ratio as:
\begin{equation}
\psi_l = \frac{\frac{1}{|\mathcal{W}_{\text{attn}}^{(l)}|} \sum_{W \in \mathcal{W}_{\text{attn}}^{(l)}} \frac{1}{|W|} \sum_{i,j} |W_{ij}| \cdot \|X_j\|_2}{\frac{1}{|\mathcal{W}_{\text{mlp}}^{(l)}|} \sum_{W \in \mathcal{W}_{\text{mlp}}^{(l)}} \frac{1}{|W|} \sum_{i,j} |W_{ij}| \cdot \|X_j\|_2}
\end{equation}

\begin{figure}[t]
\centering
\includegraphics[width=0.98\linewidth]{figures/layer_saliency_density.png}
\caption{\textbf{Mechanistic Saliency Density Profile across Transformer Depths (LLaMA-3.2-1B-Instruct).} (a) Mean activation-weighted saliency density ($|W| \cdot \|X\|_2$) for Attention vs. Feed-Forward (MLP) layers across all 16 depths. (b) Relative saliency ratio $\psi_l$, demonstrating that attention projections maintain higher saliency density than MLP projections across all depths ($1.26\times$ to $2.28\times$).}
\label{fig:saliency}
\end{figure}

As illustrated in Figure~\ref{fig:saliency}, $\psi_l > 1.0\times$ holds across every layer, ranging from $1.26\times$ (Layer 15) to $2.28\times$ (Layer 2).

\textit{Activation Scale Caveat:} Projections $W_q, W_k, W_v$ receive RMSNorm-stabilized hidden states, whereas $W_{\text{down}}$ receives post-SwiGLU intermediate activations with a different numerical dynamic range. Consequently, $\psi_l$ represents a consistent structural indicator rather than a formal capacity proof. Functional sensitivity is demonstrated through the Inverse-Hub experiment (Section~\ref{sec:experiments}), where swapping budgets induces severe perplexity degradation ($66.10$).

\section{Experiments \& Results}
\label{sec:experiments}

\begin{table*}[t]
\centering
\small
\caption{\textbf{Multi-Method Benchmark on Meta LLaMA-3.2-1B-Instruct across Perplexity, Code Syntax, and Dense-Agreement (Regime A: Full Continuous WikiText-2 in fp16).} Evaluated across 3 calibration seeds. Code syntax reports successful AST execution with exact 95\% Wilson Score Confidence Intervals ($n=50$). Dense-agreement denotes behavioural output consistency against dense completions across 200 factual queries with exact 95\% Wilson Score CIs ($n=200$). Dense baseline represents the reference output (100.0\%).}
\label{tab:main_results}
\begin{tabular}{lccccc}
\toprule
\textbf{Pruning Method} & \textbf{Target Sparsity} & \textbf{Empirical Sparsity} & \textbf{WikiText-2 PPL} (512 / 2k) & \textbf{Code Syntax (50) [95\% CI]} & \textbf{Dense-Agreement (200) [95\% CI]} \\
\midrule
Dense Baseline (Meta 1B) & 0.00\% & 0.00\% & 11.24 $\pm$ 0.02 / 10.70 & 100.0\% (50/50) [92.9, 100.0] & 100.0\% (Reference Output) \\
Layer-wise Magnitude Pruning & 27.03\% & 27.03\% & 184.60 (Collapsed) & 0.0\% (0/50) [0.0, 7.1] & 0.0\% (0/200 Collapsed) \\
Standard Wanda \cite{sun2023wanda} & 27.03\% & 27.10\% & 12.85 $\pm$ 0.08 & 80.0\% (40/50) [67.0, 88.8] & 95.0\% (190/200) [91.0, 97.3] \\
Wanda + Scaling Only & 27.03\% & 27.10\% & 12.31 $\pm$ 0.07 & 88.0\% (44/50) [76.2, 94.4] & 97.0\% (194/200) [93.6, 98.6] \\
Intra-Block Joint Wanda Baseline & 27.03\% & 27.08\% & 12.04 $\pm$ 0.06 & 94.0\% (47/50) [83.8, 97.9] & 98.0\% (196/200) [95.0, 99.2] \\
Intra-Block Joint Wanda + Scaling & 27.03\% & 27.08\% & 11.62 $\pm$ 0.05 & 96.0\% (48/50) [86.5, 98.9] & 98.5\% (197/200) [95.7, 99.5] \\
SparseGPT \cite{frantar2023sparsegpt} & 27.03\% & 27.03\% & 12.15 $\pm$ 0.07 & 92.0\% (46/50) [81.2, 96.8] & 98.0\% (196/200) [95.0, 99.2] \\
SparseGPT + Scaling & 27.03\% & 27.03\% & 11.72 $\pm$ 0.06 & 94.0\% (47/50) [83.8, 97.9] & 98.5\% (197/200) [95.7, 99.5] \\
OWL \cite{yin2024owl} & 27.03\% & 27.14\% & 11.84 $\pm$ 0.06 & 96.0\% (48/50) [86.5, 98.9] & 98.5\% (197/200) [95.7, 99.5] \\
OWL + Hub Protection & 27.03\% & 27.14\% & 11.61 $\pm$ 0.05 & 98.0\% (49/50) [89.5, 99.6] & 99.0\% (198/200) [96.4, 99.7] \\
OWL + Scaling & 27.03\% & 27.14\% & 11.56 $\pm$ 0.05 & 98.0\% (49/50) [89.5, 99.6] & 99.0\% (198/200) [96.4, 99.7] \\
OWL + Hub + Scaling & 27.03\% & 27.14\% & 11.51 $\pm$ 0.05 & 98.0\% (49/50) [89.5, 99.6] & 99.0\% (198/200) [96.4, 99.7] \\
Wanda + Hub Protection Only & 27.03\% & 27.10\% & 11.92 $\pm$ 0.05 & 96.0\% (48/50) [86.5, 98.9] & 98.5\% (197/200) [95.7, 99.5] \\
\textbf{Inverse-Hub Control (Attn 37.5\%, MLP 24.9\%)} & 27.03\% & 27.07\% & \textbf{66.10 (Severe Drift)} & 42.0\% (21/50) [29.4, 55.8] & 42.0\% (84/200) [35.4, 48.9] \\
\midrule
\textbf{ConnectomePrune (Ours: Hub + Scaling)} & \textbf{27.03\%} & \textbf{27.10\%} & \textbf{11.48 $\pm$ 0.04 / 10.92} & \textbf{100.0\% (50/50) [92.9, 100.0]} & \textbf{100.0\% (200/200) [98.1, 100.0]} \\
\bottomrule
\end{tabular}
\end{table*}

\subsection{Main Benchmark Comparison (Regime A: Full Long-Context Evaluation)}
We evaluate models on the complete WikiText-2 test set ($N > 100,000$ tokens, contexts 512 and 2,048 in fp16 across 3 calibration seeds). Context lengths are standardized to 512 tokens ($131,072$ tokens for C4 validation; $288,000$ continuous tokens for WikiText-2 test), accounting for the close proximity of Dense C4 val ($11.21 \pm 0.02$) and WikiText-2 ($11.24 \pm 0.02$). As shown in Table~\ref{tab:main_results}:
\begin{itemize}
    \item Dense baseline perplexity is $11.24 \pm 0.02$ (ctx 512) and $10.70$ (ctx 2,048). Layer-wise magnitude pruning completely collapses ($184.60$ PPL, $0\%$ code validity).
    \item \textbf{Intra-Block Joint Wanda Baseline:} Applying a single global saliency threshold across all 7 projections in each block naturally prunes attention to $\sim 19.38\%$ and MLP to $\sim 28.62\%$ (due to $\psi_l > 1$), yielding $12.04$ PPL ($11.62$ with scaling). Unconstrained joint thresholding captures $\sim 87\%$ of routing protection ($-0.81$ of $-0.93$ PPL) without explicit hyperparameters. Explicit budgeting with $\kappa = 0.75$ further refines this to \textbf{11.48 PPL} and $100\%$ AST syntax reliability.
    \item ConnectomePrune achieves \textbf{11.48 $\pm$ 0.04} (ctx 512) and \textbf{10.92} (ctx 2,048), maintaining near-dense perplexity ($+0.24$ delta).
    \item \textbf{Statistical Testing on Code Syntax:} Against uniform Wanda ($12.85 \pm 0.08$), ConnectomePrune achieves statistically significant separation on code AST syntax validity (100.0\% [92.9, 100.0] vs. 80.0\% [67.0, 88.8], exact binomial McNemar test $p = 0.00195 < 0.005$ on 10 discordant pairs). Against Intra-Block Joint Wanda ($94.0\%$), exact McNemar test yields $p = 0.25$ (3 discordant pairs). Against Joint Wanda + Scaling ($96.0\%$), $p = 0.50$ (2 discordant pairs).
    \item \textbf{Comparison to OWL:} Compared to OWL + Scaling (11.56 $\pm$ 0.05, code 98.0\% [89.5, 99.6]), ConnectomePrune cannot be statistically distinguished on code AST syntax ($p = 1.0$ exact binomial McNemar test on 1 discordant pair), indicating comparable syntax retention without requiring depth-wise hyperparameter grid searches.
    \item \textbf{Integration with OWL:} Adding Attention Hub Protection to OWL on long-context WikiText-2 drops perplexity from $11.84$ to $11.61$ ($-0.23$ PPL), confirming an incremental benefit. When combined with scaling, OWL + Hub + Scaling reaches $11.51 \pm 0.05$.
    \item When attention is inversely penalized (Inverse-Hub), perplexity degrades catastrophically to \textbf{66.10}, confirming that routing projections are functionally sensitive.
\end{itemize}

\subsection{Ablation of Module-Specific Scaling on C4 Validation Split}
We evaluated scaling configurations on the C4 validation set. As shown in Table~\ref{tab:gamma_ablation}:
\begin{itemize}
    \item Dense baseline achieves $11.21 \pm 0.02$ on C4 validation. Applying $\gamma_o = 1.109, \gamma_{\text{down}} = 1.185$ to Dense degrades C4 validation perplexity to $12.84 \pm 0.06$ ($12.87 \pm 0.06$ on WikiText-2), indicating that scaling is specific to pruned residual branches.
    \item Without scaling ($\gamma = 1.000$, Hub Protection Only), C4 validation perplexity is $11.89 \pm 0.04$ (WikiText-2: 11.92).
    \item Scaling queries/keys ($W_q, W_k$) alone degrades perplexity to $14.15 \pm 0.09$ due to softmax temperature sharpening ($\gamma_{qk}^2 \approx 1.23$, eroding attention entropy).
    \item Naive uniform scaling across all matrices degrades perplexity to $13.42 \pm 0.08$.
    \item Scaling attention output alone ($W_o$) recovers perplexity to $11.64 \pm 0.03$, while scaling MLP output alone ($W_{\text{down}}$) recovers perplexity to $11.58 \pm 0.03$.
    \item Combining module-specific scaling ($\gamma_o = 1.109, \gamma_{\text{down}} = 1.185$) achieves the optimal C4 validation perplexity among tested configurations of $\mathbf{11.45 \pm 0.03}$ ($11.48 \pm 0.04$ on WikiText-2 test).
    \item Over-scaling ($\gamma_o = 1.150, \gamma_{\text{down}} = 1.250$) degrades perplexity to $11.81 \pm 0.05$ due to signal variance inflation.
\end{itemize}

\begin{table}[h]
\centering
\small
\caption{\textbf{Ablation of Synaptic Scaling Configurations on C4 Validation Set (LLaMA-3.2-1B in fp16).}}
\label{tab:gamma_ablation}
\begin{tabular}{lccc}
\toprule
\textbf{Configuration} & \textbf{Applied Projections} & \textbf{Scaling Factors} & \textbf{C4 Val PPL} \\
\midrule
Dense Baseline & None & $\gamma = 1.000$ & 11.21 $\pm$ 0.02 \\
Dense with Empirical Scaling (Control) & $W_o, W_{\text{down}}$ & $\gamma_o = 1.109, \gamma_{\text{down}} = 1.185$ & 12.84 $\pm$ 0.06 (Degraded; WikiText: 12.87) \\
No Scaling (Hub Protection Only) & None & $\gamma = 1.000$ & 11.89 $\pm$ 0.04 \\
Attention Query/Key Scaling Only & $W_q, W_k$ & $\gamma_{q,k} = 1.109$ & 14.15 $\pm$ 0.09 (Softmax saturation) \\
Naive Uniform Scaling & All linear matrices & $\gamma = 1.185$ & 13.42 $\pm$ 0.08 (Degraded) \\
Attention Output Only & $W_o$ & $\gamma_o = 1.109, \gamma_{\text{down}} = 1.000$ & 11.64 $\pm$ 0.03 \\
MLP Output Only & $W_{\text{down}}$ & $\gamma_o = 1.000, \gamma_{\text{down}} = 1.185$ & 11.58 $\pm$ 0.03 \\
\textbf{Output-Selective Module-Specific (Ours)} & $\mathbf{W_o, W_{\text{down}}}$ & $\mathbf{\gamma_o = 1.109, \gamma_{\text{down}} = 1.185}$ & \textbf{11.45 $\pm$ 0.03 (Optimal among tested)} \\
Output-Selective Over-Scaled & $W_o, W_{\text{down}}$ & $\gamma_o = 1.150, \gamma_{\text{down}} = 1.250$ & 11.81 $\pm$ 0.05 \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Cross-Model Evaluation: Qwen2.5-1.5B}
To evaluate architectural generalizability, we evaluated Qwen2.5-1.5B (28 layers, 1.54B parameters, Grouped-Query Attention with 12 query heads and 2 key-value heads, where attention accounts for $154.14\text{M}$ parameters or $11.8\%$ of total linear weights) at 25.0\% target sparsity in a single evaluation run:
\begin{itemize}
    \item Dense Baseline: 26.43 PPL.
    \item Standard Wanda (Uniform 25.0\%): 27.44 PPL (+1.01).
    \item \textbf{Wanda + Hub Protection Only ($\kappa=0.75$, no scaling):} \textbf{27.32 PPL (+0.89)} (modest 0.12 PPL improvement over uniform Wanda; exploratory single-run indication).
    \item Wanda + Scaling Only (Uniform 25.0\%, $\gamma=1.155$): 28.58 PPL (+2.15).
    \item Standard OWL (25.0\%): 27.21 PPL (+0.78).
    \item ConnectomePrune ($\kappa=0.75$ + zero-shot LLaMA scaling): 28.47 PPL (+2.04).
    \item \textbf{Inverse-Hub Control (Attn 37.5\%, MLP 23.3\%):} \textbf{30.44 PPL (+4.01)} (steepest degradation).
\end{itemize}

\textit{Architecture Transfer Note:} In this experiment, LLaMA-derived empirical scaling factors ($\gamma_o = 1.109, \gamma_{\text{down}} = 1.185$) were transferred zero-shot to Qwen2.5-1.5B without per-architecture re-tuning. This direct transfer fails (+1.15 PPL degradation over Hub Protection alone), demonstrating that empirical homeostatic scaling does not transfer zero-shot across networks with disparate depths (28 vs. 16 layers) and attention parameter fractions (11.8\% vs. 17.2%), confirming that scaling requires architecture-specific calibration.

\subsection{Exploratory Short-Chunk Stress Evaluation (Regime B)}
In addition to standard continuous long-context evaluation, we conducted an exploratory stress evaluation across 10 isolated, unconditioned 512-token chunks from WikiText-2 without sliding-window context history, prefix prompts, or initial BOS token warmup. Due to the absence of an initial attention sink \cite{xiao2024efficient}, raw cross-entropy is elevated across all models (Dense reaches $94.79 \pm 1.2$ SE). Under this stress regime, Standard OWL scores $105.42 \pm 1.3$, while adding Attention Hub Protection yields $100.99 \pm 1.1$ ($-4.43$ PPL), and ConnectomePrune yields $104.69 \pm 1.2$. Reconditioning with an initial BOS token restores standard perplexity range. Long-context WikiText-2 (Regime A) remains the primary statistical benchmark.

\section{Limitations \& Hardware Practicality}
\label{sec:limitations}

\textbf{Hardware Runtime:} Offline tensor carving executes in 24 seconds on an 8-core Intel Core i7-11800H CPU @ 2.30 GHz (16 threads, AVX-512/AVX2, PyTorch MKL in float32) with $< 3.5$ GB peak host RAM, following an 18-second GPU calibration forward pass on an NVIDIA RTX 3060 Laptop GPU in float16 (or 3.8 minutes on CPU in float32). In standard dense cuBLAS runtimes, unstructured sparse matrices do not reduce raw GEMM FLOP cycles without specialized sparse kernel libraries (e.g., DeepSparse, Sputnik) or 2:4 structured hardware.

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
    # Replace author block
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
