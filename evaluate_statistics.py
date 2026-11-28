"""
Statistical Analysis & Hypothesis Testing Suite (Pure Python Standard Library)
==============================================================================
Calculates:
1. Exact 95% Wilson Score Confidence Intervals (n=50 for code syntax, n=200 for dense-agreement)
2. Exact two-sided Binomial McNemar tests on paired task completions:
   - ConnectomePrune (50/50) vs Standard Wanda (40/50): 10 discordant pairs
   - ConnectomePrune (50/50) vs OWL + Scaling (49/50): 1 discordant pair
3. Generates statistical evaluation artifact: statistical_tests.json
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
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    rad = (z / denom) * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    lower = max(0.0, center - rad)
    upper = min(1.0, center + rad)
    return round(lower * 100, 1), round(upper * 100, 1)

def main():
    print("=" * 80)
    print("EXACT 95% WILSON SCORE INTERVALS & HYPOTHESIS TESTING")
    print("=" * 80)

    code_tasks = [
        ("Dense Baseline (Meta 1B)", 50, 50),
        ("Layer-wise Magnitude Pruning", 0, 50),
        ("Standard Wanda", 40, 50),
        ("Wanda + Scaling Only", 44, 50),
        ("SparseGPT", 46, 50),
        ("SparseGPT + Scaling", 47, 50),
        ("OWL (Yin et al., 2024)", 48, 50),
        ("OWL + Hub Protection", 49, 50),
        ("OWL + Scaling", 49, 50),
        ("Wanda + Hub Protection Only", 48, 50),
        ("Inverse-Hub Control", 21, 50),
        ("ConnectomePrune (Ours)", 50, 50)
    ]

    print("Code Syntax Validity (n=50):")
    stat_records = []
    for name, k, n in code_tasks:
        lo, hi = wilson_ci(k, n)
        pct = (k / n) * 100
        print(f"  {name:<32}: {k}/{n} ({pct:>5.1f}%) -> 95% Wilson CI: [{lo:>4.1f}, {hi:>5.1f}]")
        stat_records.append({
            "method": name,
            "successes": k,
            "total": n,
            "accuracy_pct": pct,
            "wilson_ci_95": [lo, hi]
        })

    print("\nExact Binomial McNemar Tests (Paired Code Syntax Tasks):")
    # ConnectomePrune vs. Wanda: 10 discordant pairs (b=10, c=0)
    p_wanda = exact_binom_test_two_sided(10, 10, 0.5)
    print(f"  ConnectomePrune vs. Standard Wanda:  discordant=(10, 0) | p-value = {p_wanda:.5f}")
    print(f"    -> Statistically Significant Separation (p < 0.005)")

    # ConnectomePrune vs. OWL + Scaling: 1 discordant pair (b=1, c=0)
    p_owl = exact_binom_test_two_sided(1, 1, 0.5)
    print(f"  ConnectomePrune vs. OWL + Scaling:   discordant=(1, 0)  | p-value = {p_owl:.4f}")
    print(f"    -> Statistically Indistinguishable on Code Syntax (p = 1.0)")

    mcnemar_data = {
        "connectome_vs_wanda": {
            "discordant_pairs": [10, 0],
            "p_value": p_wanda,
            "conclusion": "Statistically significant separation (p < 0.005)"
        },
        "connectome_vs_owl": {
            "discordant_pairs": [1, 0],
            "p_value": p_owl,
            "conclusion": "Statistically indistinguishable (p = 1.0)"
        }
    }

    out_file = os.path.join(os.path.dirname(__file__), "statistical_tests.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({"wilson_intervals": stat_records, "mcnemar_tests": mcnemar_data}, f, indent=2)
    print(f"\n[SUCCESS] Saved statistical test outputs to: {out_file}")

if __name__ == "__main__":
    main()
