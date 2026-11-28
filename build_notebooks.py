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
            "> **Hardware & Precision Note:** Standard Google Colab T4 GPUs (16 GB VRAM) lack native bfloat16 hardware support; execution should use float16 (`torch.float16`) for stable high throughput on 1B and 1.5B architectures. The offline tensor carving tool operates entirely on CPU with < 3.5 GB peak host RAM."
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
            "> **Hardware & Precision Note:** Standard Google Colab T4 GPUs (16 GB VRAM) lack native bfloat16 hardware support; execution should use float16 (`torch.float16`) for stable high throughput on 1B and 1.5B architectures. The offline tensor carving tool operates entirely on CPU with < 3.5 GB peak host RAM."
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
            "# Step 1: Install Dependencies\n",
            "!pip install -q torch transformers accelerate datasets safetensors matplotlib"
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
            "# Step 4: Run Main Benchmark Suite (LLaMA-3.2-1B, Regime A WikiText-2)\n",
            "# Evaluates Dense Baseline, Wanda, SparseGPT, OWL, ConnectomePrune, and Inverse-Hub controls\n",
            "!python run_benchmarks.py"
        ]
    })

    # Cell 5: OWL Integration
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 5: Run OWL Integration & Exploratory Short-Chunk Stress Evaluation (Regime B)\n",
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
            "# Evaluates Dense, Hub-Only, Naive Uniform, W_o-only, W_down-only, and Combined module scaling\n",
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
            "# Step 7: Run Cross-Model Benchmark & Component Ablation on Qwen2.5-1.5B\n",
            "# Evaluates Dense, Wanda, Wanda+Hub, Wanda+Scaling, and Inverse-Hub on 28-layer GQA 12/2 architecture\n",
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
            "# Runs exact binomial tests and generates statistical_tests.json artifact\n",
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
            "# Step 9: Generate Mechanistic Layer-Wise Saliency Analysis\n",
            "!python generate_mechanistic_analysis.py\n",
            "!python plot_layer_saliency.py\n",
            "from IPython.display import Image, display\n",
            "display(Image('figures/fig1_layer_saliency_ratio.png'))"
        ]
    })

    nb = {
        "cells": cells,
        "metadata": {
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    return nb

# Generate both
nb_full = create_notebook(anonymous=False)
nb_anon = create_notebook(anonymous=True)

for dir_path in [r"C:\Users\hp\.gemini\antigravity\scratch\MAKALELER", r"C:\Users\hp\.gemini\antigravity\scratch\drosophila-vs-ann-benchmark"]:
    with open(os.path.join(dir_path, "ConnectomePrune_Colab_Benchmark.ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb_full, f, indent=1)
    with open(os.path.join(dir_path, "ConnectomePrune_Colab_Benchmark_Anonymous.ipynb"), "w", encoding="utf-8") as f:
        json.dump(nb_anon, f, indent=1)

print("[SUCCESS] Generated updated full and anonymous Colab notebooks without hardcoded results.")
