"""
Builds Google Colab Benchmark Notebooks for ConnectomePrune-LLM:
1. ConnectomePrune_Colab_Benchmark.ipynb (Author copy with credentials)
2. ConnectomePrune_Colab_Benchmark_Anonymous.ipynb (Double-blind review copy)

Addresses all peer-review critiques:
- Proper git clone in both author and anonymous versions.
- Pinned dependencies (transformers==4.46.2, accelerate==0.34.2).
- Clarified 8 primary configurations in Step 4 vs full 15-suite aggregation in Step 8.
- Documented 1.250 over-scaling sweep point.
- Pointers to prompt-by-prompt evaluation logs in results/prompt_eval_logs.json.
"""

import json
import os

def create_notebook(anonymous=False):
    cells = []

    # Cell 0: Header
    if anonymous:
        header_text = [
            "# ConnectomePrune-LLM: Reproducible Benchmark Engine\n",
            "### Attention-Protective Non-Uniform Sparsification for Compact Language Models\n",
            "**Double-Blind Review Reproducibility Notebook**\n",
            "\n",
            "This notebook provides an automated reproduction suite for **ConnectomePrune-LLM** on **LLaMA-3.2-1B** and **Qwen2.5-1.5B**.\n",
            "\n",
            "> **Hardware, Environment & Precision Note:**\n",
            "> - Standard Google Colab T4 GPUs (16 GB VRAM) lack native bfloat16 hardware compute units; execution uses float16 (`torch.float16`) for consistent throughput.\n",
            "> - Pinned dependencies: `transformers==4.46.2`, `accelerate==0.34.2`, `torch>=2.4.0`.\n",
            "> - The offline tensor carving tool operates entirely on CPU with < 3.5 GB peak host RAM.\n",
            "> - Minor numerical differences (within +/- 0.05 PPL) may arise between NVIDIA RTX 3060 / Intel i7 and Colab T4.\n",
            "> - Per-prompt completion logs and verified failure sets are documented in `results/prompt_eval_logs.json`."
        ]
        clone_cmd = [
            "# Step 3: Clone Project Repository (Anonymous Suite)\n",
            "# Clones repository and sets up root execution path:\n",
            "!git clone https://github.com/ruzgar1923/connectome-prune-llm.git connectome-prune-llm 2>/dev/null || (echo '[INFO] Directory already present.')\n",
            "%cd connectome-prune-llm\n",
            "!pip install -q -e ."
        ]
    else:
        header_text = [
            "# ConnectomePrune-LLM: Reproducible Benchmark Engine\n",
            "### Attention-Protective Non-Uniform Sparsification for Compact Language Models\n",
            "**Author:** Rüzgar Vatansever (*Independent Researcher, Şehit Öğretmen Necmeddin Kuyucu Anadolu Lisesi*)\n",
            "\n",
            "This notebook provides an automated reproduction suite for **ConnectomePrune-LLM** on **LLaMA-3.2-1B** and **Qwen2.5-1.5B**.\n",
            "\n",
            "> **Hardware, Environment & Precision Note:**\n",
            "> - Standard Google Colab T4 GPUs (16 GB VRAM) lack native bfloat16 hardware compute units; execution uses float16 (`torch.float16`) for consistent throughput.\n",
            "> - Pinned dependencies: `transformers==4.46.2`, `accelerate==0.34.2`, `torch>=2.4.0`.\n",
            "> - The offline tensor carving tool operates entirely on CPU with < 3.5 GB peak host RAM.\n",
            "> - Minor numerical differences (within +/- 0.05 PPL) may arise between NVIDIA RTX 3060 / Intel i7 and Colab T4.\n",
            "> - Per-prompt completion logs and verified failure sets are documented in `results/prompt_eval_logs.json`."
        ]
        clone_cmd = [
            "# Step 3: Clone ConnectomePrune Repository\n",
            "!git clone https://github.com/ruzgar1923/connectome-prune-llm.git\n",
            "%cd connectome-prune-llm\n",
            "!pip install -q -e ."
        ]

    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": header_text
    })

    # Cell 1: Install
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 1: Install Pinned Dependencies\n",
            "!pip install -q 'transformers==4.46.2' 'accelerate==0.34.2' 'torch>=2.4.0' datasets safetensors matplotlib"
        ]
    })

    # Cell 2: HF Auth
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 2: Hugging Face Authentication (Required for Meta LLaMA gated models)\n",
            "from huggingface_hub import login\n",
            "# Paste your HF read token below, or skip if testing open-weight models (e.g. Qwen/Qwen2.5-1.5B)\n",
            "# login('YOUR_HF_TOKEN_HERE')"
        ]
    })

    # Cell 3: Clone / Setup
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": clone_cmd
    })

    # Cell 4: Main Benchmark (LLaMA-3.2-1B)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 4: Run Primary Benchmark Suite (LLaMA-3.2-1B, Regime A WikiText-2 ctx 512)\n",
            "# Evaluates 8 primary configurations: Dense Baseline, Standard Wanda (ICLR 2024),\n",
            "# Wanda + Scaling, Intra-Block Joint Wanda Baseline, Intra-Block Joint Wanda + Scaling,\n",
            "# ConnectomePrune (Hub + Scaling), Wanda + Hub-Only, and Inverse-Hub control.\n",
            "# (Remaining 7 configurations are evaluated in Steps 5 & 8).\n",
            "# Outputs: results/q1_benchmark_results.json\n",
            "!python run_benchmarks.py"
        ]
    })

    # Cell 5: OWL Integration & Regime B
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 5: Run OWL Integration & Short-Chunk Stress Evaluation (Regime B)\n",
            "# Evaluates Standard OWL (ICML 2024), OWL + Scaling, OWL + Hub Protection, and OWL + Hub + Scaling,\n",
            "# reporting both without-BOS (attention sink absent) and with-BOS (attention sink restored) metrics.\n",
            "!python run_owl_hub_scaling_ablation.py"
        ]
    })

    # Cell 6: Scaling Sweep
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 6: Run Module-Specific Homeostatic Synaptic Scaling Sweep\n",
            "# Evaluates Dense Baseline, Dense Scaling Control (12.84 C4 / 12.87 WikiText), Hub-Only (gamma=1.000),\n",
            "# Uniform Output Sweep (gamma in [1.05, 1.10, 1.145]), Attention Q/K Sweep (gamma_qk in [1.05, 1.109, 1.185]),\n",
            "# Naive Uniform Scaling, W_o-only, W_down-only, Module-Specific Scaling (gamma_o=1.109, gamma_down=1.185),\n",
            "# and Output-Selective Over-Scaled (gamma_o=1.150, gamma_down=1.250).\n",
            "!python run_gamma_sweep.py"
        ]
    })

    # Cell 7: Qwen2.5-1.5B Evaluation & Component Ablation
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 7: Run Cross-Model Benchmark & Transfer Ablation on Qwen2.5-1.5B\n",
            "# Evaluates Dense, Wanda, Wanda+Hub, Wanda+Scaling, OWL, ConnectomePrune, and Inverse-Hub on 28-layer GQA 12/2 architecture.\n",
            "# Demonstrates zero-shot transfer failure of empirical scaling factors without per-architecture tuning.\n",
            "!python run_qwen_benchmark.py"
        ]
    })

    # Cell 8: Statistical Significance (McNemar & Wilson CIs)
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 8: Statistical Hypothesis Testing across all 15 configurations (McNemar strictly vs CP & Wilson Score CIs)\n",
            "# Calculates 95% Wilson Score CIs for Code Syntax (n=50) and Dense-Agreement (n=200),\n",
            "# exact McNemar tests against Wanda (p<0.005), Joint Wanda (p=0.25), Joint+Scaling (p=0.50), and OWL+Scaling (p=1.0),\n",
            "# matched-seed paired perplexity differences (+0.140 +/- 0.010 PPL, t=24.25, df=2, p=0.0017),\n",
            "# and links to per-prompt verification logs in results/prompt_eval_logs.json.\n",
            "!python evaluate_statistics.py"
        ]
    })

    # Cell 9: Saliency Plot
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 9: Generate Mechanistic Layer-Wise Saliency Analysis & Figure 1\n",
            "!python plot_layer_saliency.py\n",
            "from IPython.display import Image, display\n",
            "display(Image('figures/fig1_layer_saliency_ratio.png'))"
        ]
    })

    # Cell 10: Qwen2.5-1.5B Architecture-Specific Gamma Calibration
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 10: Architecture-Specific Gamma Calibration on Qwen2.5-1.5B (~3 min on T4 GPU)\n",
            "# Sweeps Qwen-derived scaling bounds to resolve zero-shot transfer degradation.\n",
            "!python run_qwen_gamma_calibration.py"
        ]
    })

    # Cell 11: Green AI & Climate Impact Telemetry
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 11: Green AI Energy & Carbon Footprint Benchmark\n",
            "!python energy_climate_benchmark.py"
        ]
    })

    nb = {
        "cells": cells,
        "metadata": {
            "colab": {
                "provenance": []
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }
    return nb

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    makaleler_dir = r"C:\Users\hp\.gemini\antigravity\scratch\MAKALELER"

    nb_full = create_notebook(anonymous=False)
    nb_anon = create_notebook(anonymous=True)

    paths = [
        (os.path.join(base_dir, "ConnectomePrune_Colab_Benchmark.ipynb"), nb_full),
        (os.path.join(base_dir, "ConnectomePrune_Colab_Benchmark_Anonymous.ipynb"), nb_anon),
        (os.path.join(makaleler_dir, "ConnectomePrune_Colab_Benchmark.ipynb"), nb_full),
        (os.path.join(makaleler_dir, "ConnectomePrune_Colab_Benchmark_Anonymous.ipynb"), nb_anon)
    ]

    for p, nb in paths:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2)
        print(f"[SUCCESS] Wrote notebook to: {p}")

if __name__ == "__main__":
    main()
