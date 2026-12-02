"""
ConnectomePrune-LLM: Interactive Green AI & Pruning Showcase (Streamlit)
========================================================================
Interactive dashboard & live CPU demo for WAICY 2027 ("AI for Climate Action")
and academic presentation.

Run with:
    streamlit run connectome_prune_app.py

Author: Rüzgar Vatansever
"""

import os
import json
import math
import glob
import time
import psutil
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="ConnectomePrune-LLM | Green AI Showcase",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Styling
st.markdown("""
<style>
    .hero-title {
        font-size: 28px;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 4px;
    }
    .hero-sub {
        font-size: 14px;
        color: #475569;
        margin-bottom: 14px;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 12px 16px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero-title">ConnectomePrune-LLM: Bio-Inspired Green AI Model Compression</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Attention-Protective Non-Uniform Sparsification | Training-Free CPU Carving (&lt; 3.5 GB RAM) | Author: <b>Rüzgar Vatansever</b></div>', unsafe_allow_html=True)

# Sidebar Controls
st.sidebar.header("Parameter Conservation Simulator")
model_choice = st.sidebar.selectbox(
    "Target Architecture",
    ["Meta LLaMA-3.2-1B-Instruct", "Qwen/Qwen2.5-1.5B"]
)

if model_choice == "Meta LLaMA-3.2-1B-Instruct":
    N_attn = 167_772_160
    N_mlp = 805_306_368
    N_total = N_attn + N_mlp
    default_s_target = 27.025
else:
    N_attn = 154_140_672
    N_mlp = 1_156_055_040
    N_total = N_attn + N_mlp
    default_s_target = 25.00

s_base = st.sidebar.slider("Base Sparsity S_0 (%)", min_value=15.0, max_value=45.0, value=25.0, step=0.5) / 100.0
kappa = st.sidebar.slider("Hub Protection Factor kappa", min_value=0.50, max_value=1.00, value=0.75, step=0.05)
s_target = st.sidebar.slider("Target Global Linear Sparsity (%)", min_value=15.0, max_value=50.0, value=float(round(default_s_target, 2)), step=0.25) / 100.0

alpha_attn = kappa * s_base
alpha_mlp = (N_total * s_target - N_attn * alpha_attn) / N_mlp
alpha_mlp_clamped = max(0.0, min(0.95, alpha_mlp))
gamma_o = 1.0 / math.sqrt(max(0.05, 1.0 - alpha_attn))
gamma_down = 1.0 / math.sqrt(max(0.05, 1.0 - alpha_mlp_clamped))
pruned_weights = int(N_total * s_target)

# Top KPI Row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Attention Sparsity (alpha_attn)", f"{alpha_attn*100:.2f}%", f"gamma_o = {gamma_o:.3f}")
c2.metric("MLP Sparsity (alpha_mlp)", f"{alpha_mlp_clamped*100:.2f}%", f"gamma_down = {gamma_down:.3f}")
c3.metric("Weights Zeroed", f"{pruned_weights/1e6:.2f}M", f"{s_target*100:.2f}% of {N_total/1e6:.2f}M")
c4.metric("CPU Carving Footprint", "< 3.5 GB RAM", "24s Offline (0 GPU Required)")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "Mechanistic Saliency & Benchmarks",
    "Climate & Energy Impact (Green AI)",
    "Qwen2.5-1.5B Transfer Analysis",
    "Live CPU Model Test"
])

with tab1:
    col_left, col_right = st.columns([1.15, 1.0])
    with col_left:
        st.subheader("Figure 1: Layer-Wise Saliency Density Ratio")
        fig_path = os.path.join(BASE_DIR, "figures", "fig1_layer_saliency_ratio.png")
        if os.path.exists(fig_path):
            st.image(fig_path, use_container_width=True)
        else:
            st.info("Run `python plot_layer_saliency.py` to generate Figure 1.")

    with col_right:
        st.subheader("LLaMA-3.2-1B-Instruct Benchmark Summary")
        stats_path = os.path.join(BASE_DIR, "statistical_tests.json")
        if os.path.exists(stats_path):
            with open(stats_path, "r", encoding="utf-8") as f:
                stats_data = json.load(f)
            rows = []
            for r in stats_data.get("results", []):
                rows.append({
                    "Method": r["method"],
                    "Code AST (n=50)": f"{r['code_syntax_pct']:.1f}% ({r['code_syntax_k']}/50)",
                    "Agreement (n=200)": f"{r['dense_agreement_pct']:.1f}% ({r['dense_agreement_k']}/200)"
                })
            st.dataframe(rows, use_container_width=True, height=340)

with tab2:
    st.subheader("AI for Climate Action: Energy & Carbon Footprint Reduction")
    climate_path = os.path.join(BASE_DIR, "results", "climate_energy_benchmark.json")
    if os.path.exists(climate_path):
        with open(climate_path, "r", encoding="utf-8") as f:
            cl = json.load(f)
        ec = cl["energy_and_carbon"]
        mc = cl["model_compression"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Energy Savings vs. Gradient Pruning", f"{ec['energy_reduction_vs_gradient_pct']}%", "GPU Cal + CPU Carve (0.57 Wh)")
        m2.metric("100% CPU-Only Energy Savings", f"{ec['cpu_only_energy_reduction_vs_gradient_pct']}%", "Zero GPU Needed (3.02 Wh)")
        m3.metric("Active fp16 Linear Footprint", f"{mc['fp16_active_nonzero_gb']} GB", f"Down from {mc['fp16_dense_linear_gb']} GB")

        fig, ax = plt.subplots(figsize=(7.5, 3.0), dpi=150)
        labels = ["Gradient Recovery\n(30m GPU Est.)", "ConnectomePrune\n(100% CPU-Only)", "ConnectomePrune\n(GPU Cal + CPU Carve)"]
        vals = [ec["gradient_pruning_baseline_co2_g"], ec["connectome_cpu_only_co2_g"], ec["connectome_gpu_cal_co2_g"]]
        colors = ["#EF4444", "#0D9488", "#2563EB"]
        bars = ax.bar(labels, vals, color=colors, width=0.5)
        ax.set_ylabel("Estimated Emissions (g CO2e)")
        ax.set_title("Compression Carbon Footprint Comparison (IEA 475 g CO2e/kWh)")
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 1.0, f"{v:.2f} g", ha="center", fontweight="bold", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        st.caption(ec["assumptions"]["note"])
    else:
        st.warning("Run `python energy_climate_benchmark.py` to generate climate metrics.")

with tab3:
    st.subheader("Cross-Model Generalization & Scaling Transfer (Qwen2.5-1.5B)")
    qwen_path = os.path.join(BASE_DIR, "qwen_benchmark_results.json")
    if os.path.exists(qwen_path):
        with open(qwen_path, "r", encoding="utf-8") as f:
            qw = json.load(f)
        st.dataframe(qw["results"], use_container_width=True)
        st.info("Observation: Wanda + Hub Protection Only (27.32 PPL) outperforms Standard Wanda (27.44 PPL), while transferring LLaMA's empirical scaling constants zero-shot degrades to 28.47 PPL—motivating architecture-specific gamma calibration.")

with tab4:
    st.subheader("Live Local CPU Verification & Inference Check")
    st.write("Verify cached Hugging Face models and test real CPU inference speed & RAM footprint.")
    prompt_input = st.text_input("Test Prompt:", "In Python, the keyword to define a function is")

    if st.button("Run Live CPU Benchmark Check"):
        proc = psutil.Process(os.getpid())
        ram_before = proc.memory_info().rss / (1024 ** 2)
        if model_choice == "Meta LLaMA-3.2-1B-Instruct":
            pat = os.path.expanduser("~/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/*")
            snaps = glob.glob(pat) or glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--Llama-3.2-1B-Instruct/snapshots/*"))
        else:
            snaps = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/*"))

        if not snaps:
            st.error("Model snapshot not found in local Hugging Face cache.")
        else:
            with st.spinner("Loading cached model on CPU and generating completion..."):
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
                t0 = time.perf_counter()
                tok = AutoTokenizer.from_pretrained(snaps[0], local_files_only=True)
                mdl = AutoModelForCausalLM.from_pretrained(snaps[0], torch_dtype=torch.float32, local_files_only=True)
                mdl.eval()
                inputs = tok(prompt_input, return_tensors="pt")
                with torch.no_grad():
                    out = mdl.generate(**inputs, max_new_tokens=20, do_sample=False)
                elapsed = time.perf_counter() - t0
                ram_after = proc.memory_info().rss / (1024 ** 2)
                text_out = tok.decode(out[0], skip_special_tokens=True)
            st.success(f"Completed in {elapsed:.2f}s on CPU | RAM Delta: {ram_after - ram_before:.1f} MB")
            st.code(text_out)
