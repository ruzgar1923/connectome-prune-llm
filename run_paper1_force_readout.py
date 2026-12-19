"""
Filtered Spike-Rate Regression & FORCE Readout Benchmark for Bio-SNN
====================================================================
Implements suggestions from Dr. Serhat Cagdas (Yalova University):
1. Filtered spike-rate reservoir readout + Ridge Regression (Mannella & Baldassarre, 2015)
2. Online FORCE (RLS) readout training (Nicola & Clopath, 2017, Nature Communications)
Evaluated closed-loop on the exact same Lagrangian FilamentPlumeArena (n = 20 unseen seeds)
as run_paper1_filament_and_surrogate.py, preserving 98.5% sparsity, LogNormal weights,
80/20 Dale polarity, and beta = 0.95 WITHOUT backpropagation through spikes.
"""

import json
import os
import time
import numpy as np
from run_paper1_filament_and_surrogate import FilamentPlumeArena, collect_expert_rollouts


class ReservoirBioSNN:
    def __init__(self, seed=0, n_h=1200, sparsity=0.985, beta=0.95, alpha_filt=0.82, in_dim=6, out_dim=2):
        self.rng = np.random.default_rng(seed)
        self.n_h = n_h
        self.beta = beta
        self.alpha_filt = alpha_filt
        self.W_in = (self.rng.standard_normal((in_dim, n_h)) * 0.35).astype(np.float32)

        mask = (self.rng.random((n_h, n_h)) > sparsity).astype(np.float32)
        np.fill_diagonal(mask, 0.0)
        raw_w = self.rng.lognormal(mean=-1.0, sigma=0.6, size=(n_h, n_h)).astype(np.float32)
        signs = np.ones(n_h, dtype=np.float32)
        signs[int(0.8 * n_h):] = -1.0
        scale = np.float32(0.4 / np.sqrt(max(1.0, (1.0 - sparsity) * n_h)))
        self.W_rec = mask * raw_w * signs[:, None] * scale
        self.W_out = np.zeros((n_h + 1, out_dim), dtype=np.float32)  # +1 bias

    def run_reservoir_sequence(self, x_seq):
        """Drive reservoir open-loop on (B, T, in_dim) and return filtered spike rates (B*T, n_h+1)."""
        B, T, _ = x_seq.shape
        v = np.zeros((B, self.n_h), dtype=np.float32)
        s = np.zeros((B, self.n_h), dtype=np.float32)
        r = np.zeros((B, self.n_h), dtype=np.float32)
        rates = []
        for t in range(T):
            i_rec = s @ self.W_rec
            v = self.beta * v * (1.0 - s) + (x_seq[:, t, :] @ self.W_in) + i_rec
            s = (v >= 1.0).astype(np.float32)
            r = self.alpha_filt * r + (1.0 - self.alpha_filt) * s
            rates.append(np.concatenate([r, np.ones((B, 1), dtype=np.float32)], axis=1))
        # (T, B, n_h+1) -> (B*T, n_h+1)
        return np.stack(rates, axis=1).reshape(-1, self.n_h + 1)

    def fit_ridge(self, X_train, Y_train, reg=1.0):
        R = self.run_reservoir_sequence(X_train)
        # Target is pre-tanh arctanh(clamp(Y)) or direct linear steering target
        Y_flat = Y_train.reshape(-1, Y_train.shape[-1])
        # Solve (R^T R + reg I) W = R^T Y
        A = R.T @ R + reg * np.eye(self.n_h + 1, dtype=np.float32)
        B = R.T @ Y_flat
        self.W_out = np.linalg.solve(A, B).astype(np.float32)

    def fit_force_rls(self, X_train, Y_train, alpha_rls=1.0, passes=2):
        """Online FORCE / Recursive Least Squares (Nicola & Clopath, 2017) on filtered spike rates."""
        B_n, T, _ = X_train.shape
        P = (1.0 / alpha_rls) * np.eye(self.n_h + 1, dtype=np.float32)
        W = np.zeros((self.n_h + 1, Y_train.shape[-1]), dtype=np.float32)

        for _ in range(passes):
            for b in range(B_n):
                v = np.zeros(self.n_h, dtype=np.float32)
                s = np.zeros(self.n_h, dtype=np.float32)
                r = np.zeros(self.n_h, dtype=np.float32)
                for t in range(T):
                    i_rec = s @ self.W_rec
                    v = self.beta * v * (1.0 - s) + (X_train[b, t] @ self.W_in) + i_rec
                    s = (v >= 1.0).astype(np.float32)
                    r = self.alpha_filt * r + (1.0 - self.alpha_filt) * s
                    r_aug = np.append(r, 1.0).astype(np.float32)

                    Pr = P @ r_aug
                    denom = 1.0 + float(r_aug @ Pr)
                    k = Pr / denom
                    P = P - np.outer(k, Pr)
                    err = (r_aug @ W) - Y_train[b, t]
                    W = W - np.outer(k, err)
        self.W_out = W.astype(np.float32)

    def eval_closed_loop(self, arena, seeds, steps=400):
        dists, reached_list, energy_uj_list, firing_list = [], [], [], []
        for seed in seeds:
            plume = arena.precompute_plume(seed=7000 + seed, n_steps=steps)
            rng = np.random.default_rng(8000 + seed)
            pos = np.array([175.0, 50.0], dtype=np.float64)
            heading = np.pi
            v = np.zeros(self.n_h, dtype=np.float32)
            s = np.zeros(self.n_h, dtype=np.float32)
            r = np.zeros(self.n_h, dtype=np.float32)

            synops_total = 0
            spikes_total = 0
            reached = False
            steps_taken = 0

            for t_step in range(steps):
                steps_taken += 1
                left_ant = pos + 2.5 * np.array([np.cos(heading + np.pi / 4), np.sin(heading + np.pi / 4)])
                right_ant = pos + 2.5 * np.array([np.cos(heading - np.pi / 4), np.sin(heading - np.pi / 4)])
                c_l = arena.sample_odor(plume[t_step], left_ant, noise=0.02, rng=rng)
                c_r = arena.sample_odor(plume[t_step], right_ant, noise=0.02, rng=rng)
                d_min = float(np.sqrt(((arena.obstacles - pos) ** 2).sum(axis=1)).min())
                d_front = d_min if d_min < 12.0 else 10.0

                inp = np.array([
                    np.clip(c_l, 0.0, 5.0),
                    np.clip(c_r, 0.0, 5.0),
                    c_l - c_r,
                    1.0 / (d_front + 1.0),
                    np.cos(heading),
                    np.sin(heading),
                ], dtype=np.float32)

                active = np.flatnonzero(s)
                if len(active) > 0:
                    synops_total += int(np.count_nonzero(self.W_rec[active]))
                    i_rec = self.W_rec[active].sum(axis=0)
                else:
                    i_rec = 0.0

                v = self.beta * v * (1.0 - s) + (inp @ self.W_in) + i_rec
                s = (v >= 1.0).astype(np.float32)
                spikes_total += int(np.count_nonzero(s))
                r = self.alpha_filt * r + (1.0 - self.alpha_filt) * s
                r_aug = np.append(r, 1.0).astype(np.float32)
                cmd = np.clip(r_aug @ self.W_out, -1.0, 1.0)

                heading += float(cmd[0] - cmd[1]) * 0.35
                speed = 1.2 * (0.8 + 0.4 * float(np.clip(c_l + c_r, 0.0, 3.0)))
                pos += speed * np.array([np.cos(heading), np.sin(heading)])
                pos[0] = np.clip(pos[0], 2.0, arena.width - 2.0)
                pos[1] = np.clip(pos[1], 2.0, arena.height - 2.0)

                if np.linalg.norm(pos - arena.source) < 15.0:
                    reached = True
                    break

            dists.append(float(np.linalg.norm(pos - arena.source)))
            reached_list.append(1.0 if reached else 0.0)
            energy_uj_list.append(synops_total * 0.9e-6)
            firing_list.append((spikes_total / (self.n_h * steps_taken)) * 100.0)

        return {
            "n_eval": len(seeds),
            "success_rate_pct": float(np.mean(reached_list) * 100.0),
            "dist_mean": float(np.mean(dists)),
            "dist_std": float(np.std(dists, ddof=1)),
            "core_energy_uj_mean": float(np.mean(energy_uj_list)),
            "firing_rate_pct": float(np.mean(firing_list)),
        }


def main():
    t0 = time.time()
    arena = FilamentPlumeArena()
    X_t, Y_t = collect_expert_rollouts(arena, seeds=list(range(12)), steps=200)
    X_np, Y_np = X_t.numpy(), Y_t.numpy()
    eval_seeds = list(range(20))

    print("Running Filtered Spike-Rate + Ridge Regression (Mannella & Baldassarre 2015)...", flush=True)
    res_ridge_agent = ReservoirBioSNN(seed=0)
    res_ridge_agent.fit_ridge(X_np, Y_np, reg=5.0)
    res_ridge = res_ridge_agent.eval_closed_loop(arena, eval_seeds)

    print("Running Online FORCE / RLS (Nicola & Clopath 2017)...", flush=True)
    res_force_agent = ReservoirBioSNN(seed=0)
    res_force_agent.fit_force_rls(X_np, Y_np, alpha_rls=0.2, passes=2)
    res_force = res_force_agent.eval_closed_loop(arena, eval_seeds)

    out = {
        "arena": "FilamentPlumeArena (same 20 unseen seeds)",
        "filtered_spike_rate_ridge": res_ridge,
        "force_rls": res_force,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "paper1_force_readout.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
