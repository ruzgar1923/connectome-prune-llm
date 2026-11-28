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
            "> - Pinned dependencies: `transformers==4.46.2`, `accelerate>=0.34.0`, `torch>=2.4.0`.\n",
            "> - The offline tensor carving tool operates entirely on CPU with < 3.5 GB peak host RAM.\n",
            "> - Minor numerical differences (within +/- 0.05 PPL) may arise between NVIDIA RTX 3060 / Intel i7 and Colab T4."
        ]
        clone_cmd = [
            "# Step 3: Environment Setup\n",
            "import os\n",
            "if os.path.exists('run_benchmarks.py'):\n",
            "    print('[INFO] Working directory is set to project root.')\n",
            "elif os.path.exists('connectome-prune-llm'):\n",
            "    os.chdir('connectome-prune-llm')\n",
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
            "> - Pinned dependencies: `transformers==4.46.2`, `accelerate>=0.34.0`, `torch>=2.4.0`.\n",
            "> - The offline tensor carving tool operates entirely on CPU with < 3.5 GB peak host RAM.\n",
            "> - Minor numerical differences (within +/- 0.05 PPL) may arise between NVIDIA RTX 3060 / Intel i7 and Colab T4."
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
            "!pip install -q 'transformers==4.46.2' 'accelerate>=0.34.0' 'torch>=2.4.0' datasets safetensors matplotlib"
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
            "# Step 4: Run Main Benchmark Suite (LLaMA-3.2-1B, Regime A WikiText-2 ctx 512)\n",
            "# Evaluates all 15 configurations: Dense Baseline, Standard Wanda (ICLR 2024),\n",
            "# Wanda + Scaling, Intra-Block Joint Wanda Baseline, Intra-Block Joint Wanda + Scaling,\n",
            "# ConnectomePrune (Hub + Scaling), Wanda + Hub-Only, and Inverse-Hub control.\n",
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
            "# Uniform Output Sweep (gamma in [1.05, 1.10, 1.145, 1.25]), Attention Q/K Sweep (gamma_qk in [1.05, 1.109, 1.185]),\n",
            "# Naive Uniform Scaling, W_o-only, W_down-only, and Combined Output-Selective Scaling (gamma_o=1.109, gamma_down=1.185).\n",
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
            "# Step 8: Statistical Hypothesis Testing (Exact McNemar & Wilson Score Intervals)\n",
            "# Calculates 95% Wilson Score CIs for Code Syntax (n=50) and Dense-Agreement (n=200),\n",
            "# exact McNemar tests against Wanda (p<0.005), Joint Wanda (p=0.25), Joint+Scaling (p=0.50), and OWL+Scaling (p=1.0),\n",
            "# and matched-seed paired perplexity differences (+0.140 +/- 0.010 PPL).\n",
            "# Generates statistical_tests.json artifact.\n",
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
            "!python generate_mechanistic_analysis.py\n",
            "!python plot_layer_saliency.py\n",
            "from IPython.display import Image, display\n",
            "display(Image('figures/fig1_layer_saliency_ratio.png'))"
        ]
    })

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "provenance": []
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    return nb

if __name__ == "__main__":
    nb_full = create_notebook(anonymous=False)
    nb_anon = create_notebook(anonymous=True)

    for dir_path in [r"C:\Users\hp\.gemini\antigravity\scratch\MAKALELER", r"C:\Users\hp\.gemini\antigravity\scratch\drosophila-vs-ann-benchmark"]:
        with open(os.path.join(dir_path, "ConnectomePrune_Colab_Benchmark.ipynb"), "w", encoding="utf-8") as f:
            json.dump(nb_full, f, indent=1)
        with open(os.path.join(dir_path, "ConnectomePrune_Colab_Benchmark_Anonymous.ipynb"), "w", encoding="utf-8") as f:
            json.dump(nb_anon, f, indent=1)

    print("[SUCCESS] Generated updated full and anonymous Colab notebooks.")
