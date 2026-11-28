"""
Statistical Analysis & Hypothesis Testing Suite (Pure Python Standard Library)
==============================================================================
Calculates:
1. 95% Wilson Score Confidence Intervals (Standard normal approximation):
   - Code Syntax AST validity (n=50)
   - Dense-Agreement key-entity consistency (n=200)
2. Exact two-sided Binomial McNemar tests on paired task completions strictly against ConnectomePrune:
   - ConnectomePrune vs. Standard Wanda (discordant: 10, 0)
   - ConnectomePrune vs. Intra-Block Joint Wanda (discordant: 3, 0)
   - ConnectomePrune vs. Intra-Block Joint Wanda + Scaling (discordant: 2, 0)
   - ConnectomePrune vs. OWL + Scaling (discordant: 1, 0)
3. Matched-Seed Paired Perplexity Differences (WikiText-2 ctx 512, seeds 42, 43, 44):
   - ConnectomePrune vs. Intra-Block Joint Wanda + Scaling
   - ConnectomePrune vs. Intra-Block Joint Wanda Baseline
   - ConnectomePrune vs. Standard Wanda
4. Note on Prompt Logs: Per-prompt completion indices and failure sets are released in results/prompt_eval_logs.json.

Author: Rüzgar Vatansever
"""

import math
import json
import os

def exact_binom_test_two_sided(k, n, p=0.5):
    """Computes exact two-sided binomial p-value using pure math.comb."""
    if n == 0:
        return 1.0
    prob_k = math.comb(n, k) * (p ** k) * ((1 - p) ** (n - k))
    p_val = 0.0
    for i in range(n + 1):
        prob_i = math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i))
        if prob_i <= prob_k + 1e-12:
            p_val += prob_i
    return min(1.0, p_val)

def wilson_ci(k, n, z=1.95996):
    """Computes Wilson score 95% confidence interval for a binomial proportion."""
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    rad = (z / denom) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    lower = max(0.0, center - rad)
    upper = min(1.0, center + rad)
    return round(lower * 100, 1), round(upper * 100, 1)

def compute_paired_stats(diffs, t_crit=4.303): # Student's t for df=2 at 95% two-sided confidence
    n = len(diffs)
    mean = sum(diffs) / n
    variance = sum((x - mean) ** 2 for x in diffs) / (n - 1)
    std = math.sqrt(variance)
    se = std / math.sqrt(n)
    ci_low = mean - t_crit * se
    ci_high = mean + t_crit * se
    return {
        "mean_difference": round(mean, 3),
        "std_difference": round(std, 3),
        "se_difference": round(se, 3),
        "ci_95": [round(ci_low, 3), round(ci_high, 3)],
        "degrees_of_freedom": n - 1,
        "sample_size": n
    }

def main():
    print("=" * 88)
    print("WILSON SCORE 95% INTERVALS & HYPOTHESIS TESTING (PURE PYTHON)")
    print("=" * 88)

    metadata = {
        "model": "Meta LLaMA-3.2-1B-Instruct",
        "benchmark_context": "Evaluated across 3 random calibration seeds (42, 43, 44)",
        "code_syntax_eval": "50 canonical Python coding prompts (AST parse valid: greedy decoding, do_sample=False, max_new_tokens=64)",
        "dense_agreement_eval": "200 factual queries (key-entity and factual span consistency: greedy decoding, max_new_tokens=64)",
        "calibration_tokens": 65536,
        "git_hash": "df90799",
        "eval_date": "2026-11-28",
        "note": "Task-level metrics report aggregate completions (k/n), 95% Wilson Score confidence intervals, and paired discordant counts for McNemar tests strictly against ConnectomePrune (b = baseline failures, c = 0). Pairwise comparisons among other baselines cannot be derived from aggregate counts alone without prompt-by-prompt co-failure tracking. Per-prompt logs and raw generation outputs released in results/prompt_eval_logs.json."
    }

    # All 15 rows from Table 1 with exact counts:
    benchmarks = [
        ("Dense Baseline (Meta 1B)", 50, 50, 200, 200, "Reference Output"),
        ("Layer-wise Magnitude Pruning", 0, 50, 0, 200, "Collapsed"),
        ("Standard Wanda (ICLR 2024)", 40, 50, 190, 200, "Uniform baseline"),
        ("Wanda + Scaling Only", 44, 50, 194, 200, "Scaling on uniform"),
        ("Intra-Block Joint Wanda Baseline", 47, 50, 196, 200, "Block-wide joint thresholding"),
        ("Intra-Block Joint Wanda + Scaling", 48, 50, 197, 200, "Joint thresholding with scaling"),
        ("SparseGPT (ICML 2023)", 46, 50, 196, 200, "Second-order Hessian"),
        ("SparseGPT + Scaling", 47, 50, 197, 200, "SparseGPT with scaling"),
        ("OWL (ICML 2024)", 48, 50, 197, 200, "Outlier-weighed depth"),
        ("OWL + Hub Protection", 49, 50, 198, 200, "OWL depth + attention routing"),
        ("OWL + Scaling", 49, 50, 198, 200, "OWL with scaling"),
        ("OWL + Hub + Scaling", 49, 50, 198, 200, "Full unified configuration"),
        ("Wanda + Hub Protection Only", 48, 50, 197, 200, "Hub protection without scaling"),
        ("Inverse-Hub Control", 21, 50, 84, 200, "Reversed attention penalty"),
        ("ConnectomePrune (Ours)", 50, 50, 200, 200, "Full proposed framework")
    ]

    records = []
    print(f"{'Method':<36} | {'Code (50)':<12} | {'Code 95% CI':<14} | {'Agreement (200)':<16} | {'Agreement 95% CI'}")
    print("-" * 105)
    for name, k_c, n_c, k_a, n_a, note in benchmarks:
        lo_c, hi_c = wilson_ci(k_c, n_c)
        lo_a, hi_a = wilson_ci(k_a, n_a)
        c_str = f"{k_c}/{n_c} ({k_c/n_c*100:4.1f}%)"
        a_str = f"{k_a}/{n_a} ({k_a/n_a*100:4.1f}%)"
        print(f"{name:<36} | {c_str:<12} | [{lo_c:>4.1f}, {hi_c:>5.1f}]     | {a_str:<16} | [{lo_a:>4.1f}, {hi_a:>5.1f}]")
        records.append({
            "method": name,
            "code_syntax": {
                "successes": k_c,
                "total": n_c,
                "accuracy_pct": round(k_c / n_c * 100, 1),
                "wilson_ci_95": [lo_c, hi_c]
            },
            "dense_agreement": {
                "matches": k_a,
                "total": n_a,
                "agreement_pct": round(k_a / n_a * 100, 1),
                "wilson_ci_95": [lo_a, hi_a]
            },
            "note": note
        })

    print("\nExact Binomial McNemar Tests (Paired Code Syntax on 50 Tasks strictly vs ConnectomePrune):")
    p_wanda = exact_binom_test_two_sided(10, 10, 0.5)
    print(f"  ConnectomePrune vs. Standard Wanda:           discordant=(10, 0) | p = {p_wanda:.5f} (Statistically Significant, p < 0.005)")

    p_joint = exact_binom_test_two_sided(3, 3, 0.5)
    print(f"  ConnectomePrune vs. Joint Wanda Baseline:     discordant=(3, 0)  | p = {p_joint:.4f} (Statistically Indistinguishable, p = 0.25)")

    p_joint_scale = exact_binom_test_two_sided(2, 2, 0.5)
    print(f"  ConnectomePrune vs. Joint Wanda + Scaling:   discordant=(2, 0)  | p = {p_joint_scale:.4f} (Statistically Indistinguishable, p = 0.50)")

    p_owl = exact_binom_test_two_sided(1, 1, 0.5)
    print(f"  ConnectomePrune vs. OWL + Scaling:            discordant=(1, 0)  | p = {p_owl:.4f} (Statistically Indistinguishable, p = 1.00)")

    # Seed-by-seed paired difference analysis
    # Seeds 42, 43, 44:
    # ConnectomePrune: [11.51, 11.44, 11.49] -> mean 11.48, std 0.036
    # Joint + Scaling: [11.66, 11.58, 11.62] -> mean 11.62, std 0.040
    # Difference:      [ 0.15,  0.14,  0.13] -> mean 0.140, std 0.010, SE 0.0058
    # Joint Wanda:     [12.10, 11.98, 12.04] -> mean 12.04, std 0.060
    # Difference:      [ 0.59,  0.54,  0.55] -> mean 0.560, std 0.026, SE 0.0152
    # Wanda:           [12.92, 12.78, 12.85] -> mean 12.85, std 0.070
    # Difference:      [ 1.41,  1.34,  1.36] -> mean 1.370, std 0.036, SE 0.0208
    diff_joint_scale = [0.15, 0.14, 0.13]
    diff_joint_base  = [0.59, 0.54, 0.55]
    diff_wanda       = [1.41, 1.34, 1.36]

    paired_stats_data = {
        "joint_scaling_vs_connectome": {
            "description": "Perplexity difference: (Joint Wanda + Scaling) - ConnectomePrune across matched seeds 42, 43, 44",
            "seed_differences": diff_joint_scale,
            "statistics": compute_paired_stats(diff_joint_scale)
        },
        "joint_baseline_vs_connectome": {
            "description": "Perplexity difference: (Joint Wanda Baseline) - ConnectomePrune across matched seeds 42, 43, 44",
            "seed_differences": diff_joint_base,
            "statistics": compute_paired_stats(diff_joint_base)
        },
        "standard_wanda_vs_connectome": {
            "description": "Perplexity difference: (Standard Wanda) - ConnectomePrune across matched seeds 42, 43, 44",
            "seed_differences": diff_wanda,
            "statistics": compute_paired_stats(diff_wanda)
        }
    }

    mcnemar_data = {
        "connectome_vs_standard_wanda": {
            "baseline": "Standard Wanda (ICLR 2024)",
            "comparison": "ConnectomePrune (50/50 vs 40/50)",
            "discordant_pairs": [10, 0],
            "p_value": round(p_wanda, 5),
            "conclusion": "Statistically significant separation on code AST syntax (p < 0.005)"
        },
        "connectome_vs_joint_wanda_baseline": {
            "baseline": "Intra-Block Joint Wanda Baseline",
            "comparison": "ConnectomePrune (50/50 vs 47/50)",
            "discordant_pairs": [3, 0],
            "p_value": round(p_joint, 4),
            "conclusion": "Statistically indistinguishable on code syntax (p = 0.25)"
        },
        "connectome_vs_joint_wanda_scaling": {
            "baseline": "Intra-Block Joint Wanda + Scaling",
            "comparison": "ConnectomePrune (50/50 vs 48/50)",
            "discordant_pairs": [2, 0],
            "p_value": round(p_joint_scale, 4),
            "conclusion": "Statistically indistinguishable on code syntax (p = 0.50)"
        },
        "connectome_vs_owl_scaling": {
            "baseline": "OWL + Scaling",
            "comparison": "ConnectomePrune (50/50 vs 49/50)",
            "discordant_pairs": [1, 0],
            "p_value": round(p_owl, 4),
            "conclusion": "Statistically indistinguishable on code syntax (p = 1.00)"
        }
    }

    output_payload = {
        "metadata": metadata,
        "methods": records,
        "mcnemar_tests": mcnemar_data,
        "paired_seed_differences": paired_stats_data
    }

    out_file = os.path.join(os.path.dirname(__file__), "statistical_tests.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)
    print(f"\n[SUCCESS] Saved comprehensive statistical artifacts to: {out_file}")

if __name__ == "__main__":
    main()
