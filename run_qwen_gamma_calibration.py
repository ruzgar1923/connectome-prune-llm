"""
Qwen2.5-1.5B Architecture-Specific Synaptic Scaling Calibration
=============================================================
Resolves zero-shot scaling transfer degradation on Qwen2.5-1.5B (28 layers, 11.8% attn ratio)
by sweeping architecture-matched output-selective scaling factors on C4 validation & WikiText-2.

Intended to run on GPU (e.g. Google Colab T4 or RTX 3060) in ~3 minutes.

Author: Rüzgar Vatansever
"""

import os
import gc
import json
import math
import time
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B"
TARGET_SPARSITY = 0.25
ATTN_SPARSITY = 0.1875  # kappa=0.75 * S_0=0.25
# Exact MLP sparsity via parameter conservation on Qwen2.5-1.5B:
# (1310.20M * 0.25 - 154.14M * 0.1875) / 1156.06M = 25.833%
MLP_SPARSITY = 0.25833

# Theoretical Qwen-derived upper bounds:
# gamma_o_qwen = 1 / sqrt(1 - 0.1875) = 1.1094
# gamma_down_qwen = 1 / sqrt(1 - 0.25833) = 1.1609
GAMMA_GRID = [
    {"name": "Hub-Only (Baseline)", "gamma_o": 1.000, "gamma_down": 1.000},
    {"name": "Mild-Scale-1.025", "gamma_o": 1.025, "gamma_down": 1.025},
    {"name": "Mild-Scale-1.050", "gamma_o": 1.050, "gamma_down": 1.050},
    {"name": "Intermediate-1.080", "gamma_o": 1.060, "gamma_down": 1.080},
    {"name": "Qwen-Analytical-Bound", "gamma_o": 1.109, "gamma_down": 1.161},
]

def collect_activation_norms(model, tokenizer, texts, device):
    model.eval()
    norms = {}
    hooks = []

    def make_hook(name):
        def fn(mod, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            n = torch.norm(x, p=2, dim=0)
            norms[name] = norms.get(name, torch.zeros_like(n)) + n.cpu()
        return fn

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name.lower():
            hooks.append(mod.register_forward_hook(make_hook(name)))

    with torch.no_grad():
        for txt in texts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=512).to(device)
            model(**enc)

    for h in hooks:
        h.remove()
    return norms

def eval_ppl(model, tokenizer, texts, device, ctx_len=512):
    model.eval()
    enc = tokenizer("\n\n".join(texts), return_tensors="pt")
    input_ids = enc.input_ids[0]
    nlls = []
    for i in range(0, min(len(input_ids), 65536) - ctx_len, ctx_len):
        chunk = input_ids[i:i+ctx_len].unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(chunk, labels=chunk)
            nlls.append(out.loss.float().item())
    return math.exp(sum(nlls) / len(nlls))

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    if device == "cpu":
        dtype = torch.float32

    print(f"Running Qwen2.5-1.5B gamma calibration on {device} ({dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    c4_cal = [x["text"] for x in load_dataset("allenai/c4", "en", split="train[:128]", streaming=True)]
    wt_val = [x["text"] for x in load_dataset("wikitext", "wikitext-2-raw-v1", split="test") if len(x["text"].strip()) > 0][:200]

    # Collect norms once on dense model
    dense_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
    dense_ppl = eval_ppl(dense_model, tokenizer, wt_val, device)
    act_norms = collect_activation_norms(dense_model, tokenizer, c4_cal, device)
    del dense_model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    results = [{"config": "Dense Baseline", "gamma_o": 1.0, "gamma_down": 1.0, "wikitext2_ppl": round(dense_ppl, 2)}]

    for cfg in GAMMA_GRID:
        t0 = time.perf_counter()
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and "lm_head" not in name.lower():
                is_attn = any(k in name.lower() for k in ["q_proj", "k_proj", "v_proj", "o_proj"])
                sp = ATTN_SPARSITY if is_attn else MLP_SPARSITY
                W = mod.weight.data
                norm = act_norms[name].to(W.device, dtype=torch.float32)
                scores = W.abs().float() * norm.unsqueeze(0)
                k = int(scores.numel() * sp)
                if k > 0:
                    thresh = torch.kthvalue(scores.flatten(), k).values
                    mask = (scores > thresh).to(W.dtype)
                    W.mul_(mask)
                if "o_proj" in name.lower():
                    W.mul_(cfg["gamma_o"])
                elif "down_proj" in name.lower():
                    W.mul_(cfg["gamma_down"])

        ppl = eval_ppl(model, tokenizer, wt_val, device)
        dt = time.perf_counter() - t0
        results.append({
            "config": cfg["name"],
            "gamma_o": cfg["gamma_o"],
            "gamma_down": cfg["gamma_down"],
            "wikitext2_ppl": round(ppl, 2),
            "elapsed_s": round(dt, 1)
        })
        print(f"[{cfg['name']}] gamma_o={cfg['gamma_o']}, gamma_down={cfg['gamma_down']} -> WikiText-2 PPL: {ppl:.2f} ({dt:.1f}s)")
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "qwen_gamma_calibration.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[SUCCESS] Saved Qwen gamma calibration results to {out_path}")

if __name__ == "__main__":
    main()
