"""
Extension Benchmark for Paper 1 (Addressing Prof. Martin Nawrot's Feedback)
=========================================================================
1. FilamentPlumeArena: Lagrangian advected odor-filament simulation
   (intermittent filaments + clean-air gaps + meandering eddies, replacing
   smooth sinusoidal patch approximations).
2. Surrogate-Gradient BPTT (fast-sigmoid surrogate) for Bio-SNN (98.5% sparse,
   LogNormal, 80/20 Dale polarity, beta=0.95) vs. matched Sparse ANN (98.5%)
   and Dense ANN (0%) on closed-loop filament-plume navigation (n = 20 held-out seeds).
"""

import json
import os
import time
import numpy as np
import torch
import torch.nn as nn


class FilamentPlumeArena:
    """Lagrangian odor-filament plume with downwind advection, meandering, and dispersion."""

    def __init__(self, width=200.0, height=100.0, wind_speed=14.0, dt=0.1):
        self.width = width
        self.height = height
        self.source = np.array([20.0, height / 2.0], dtype=np.float64)
        self.wind_speed = wind_speed
        self.dt = dt
        rng = np.random.default_rng(42)
        self.obstacles = rng.uniform(low=[40.0, 15.0], high=[180.0, 85.0], size=(12, 2))
        self.obs_radius = 4.0

    def precompute_plume(self, seed, n_steps=400, warmup=200):
        """Simulate advected odor filaments for a given turbulence seed."""
        rng = np.random.default_rng(seed)
        puffs = []  # each: [x, y, vx_eddy, vy_eddy, age]
        history = []

        total_steps = warmup + n_steps
        for step in range(total_steps):
            # Emit 2 filaments per step with slight initial lateral jitter
            for _ in range(2):
                puffs.append([
                    self.source[0] + rng.uniform(0.0, 1.0),
                    self.source[1] + rng.normal(0.0, 0.8),
                    rng.normal(0.0, 1.5),
                    rng.normal(0.0, 3.2),
                    0.0,
                ])

            if puffs:
                arr = np.array(puffs, dtype=np.float64)
                # Correlated meandering eddy velocity (Ornstein-Uhlenbeck)
                arr[:, 2] = 0.88 * arr[:, 2] + rng.normal(0.0, 1.2, size=len(arr))
                arr[:, 3] = 0.90 * arr[:, 3] + rng.normal(0.0, 2.8, size=len(arr))
                arr[:, 0] += (self.wind_speed + arr[:, 2]) * self.dt
                arr[:, 1] += arr[:, 3] * self.dt
                arr[:, 4] += self.dt
                # Keep puffs inside arena + margin
                keep = (arr[:, 0] <= self.width + 10.0) & (arr[:, 1] >= -10.0) & (arr[:, 1] <= self.height + 10.0)
                arr = arr[keep]
                puffs = arr.tolist()
            else:
                arr = np.empty((0, 5), dtype=np.float64)

            if step >= warmup:
                # Store (x, y, sigma) for fast lookup
                if len(arr) > 0:
                    sigmas = 1.2 + 0.38 * arr[:, 4]
                    history.append((arr[:, 0].copy(), arr[:, 1].copy(), sigmas))
                else:
                    history.append((np.empty(0), np.empty(0), np.empty(0)))
        return history

    def sample_odor(self, plume_frame, pos, noise=0.02, rng=None):
        px, py, sigmas = plume_frame
        if len(px) == 0:
            return 0.0
        dx = pos[0] - px
        dy = pos[1] - py
        d2 = dx * dx + dy * dy
        # Sharp filament peaks
        conc = np.sum((2.4 / (sigmas ** 1.3)) * np.exp(-0.5 * d2 / (sigmas * sigmas)))
        if rng is not None and noise > 0:
            conc += rng.normal(0.0, noise)
        return float(max(0.0, conc))


class SurrogateSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x >= 0.0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        # Fast-sigmoid surrogate gradient (Neftci et al., 2019)
        alpha = 6.0
        grad = grad_output / ((1.0 + alpha * torch.abs(x)) ** 2)
        return grad


spike_fn = SurrogateSpike.apply


class TorchBioSNN(nn.Module):
    def __init__(self, seed, n_h=1200, sparsity=0.985, beta=0.95, in_dim=6, out_dim=2):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.n_h = n_h
        self.beta = beta

        W_in_np = (rng.standard_normal((in_dim, n_h)) * 0.35).astype(np.float32)
        mask_np = (rng.random((n_h, n_h)) > sparsity).astype(np.float32)
        np.fill_diagonal(mask_np, 0.0)
        raw_w = rng.lognormal(mean=-1.0, sigma=0.6, size=(n_h, n_h)).astype(np.float32)
        signs = np.ones(n_h, dtype=np.float32)
        signs[int(0.8 * n_h):] = -1.0
        scale = np.float32(0.4 / np.sqrt(max(1.0, (1.0 - sparsity) * n_h)))
        W_rec_np = mask_np * raw_w * signs[:, None] * scale
        W_out_np = (rng.standard_normal((n_h, out_dim)) * 0.15).astype(np.float32)

        self.register_buffer("rec_mask", torch.from_numpy(mask_np))
        self.register_buffer("dale_signs", torch.from_numpy(signs[:, None]))
        self.W_in = nn.Parameter(torch.from_numpy(W_in_np))
        self.W_rec_mag = nn.Parameter(torch.from_numpy(np.abs(W_rec_np)))
        self.W_out = nn.Parameter(torch.from_numpy(W_out_np))

    def get_W_rec(self):
        # Enforce fixed 98.5% structural mask & 80/20 Dale polarity during training
        return torch.clamp(self.W_rec_mag, min=0.0) * self.rec_mask * self.dale_signs

    def forward_sequence(self, x_seq):
        # x_seq: (B, T, in_dim)
        B, T, _ = x_seq.shape
        v = torch.zeros(B, self.n_h, device=x_seq.device)
        s = torch.zeros(B, self.n_h, device=x_seq.device)
        W_rec = self.get_W_rec()
        outs = []
        total_spikes = 0
        rec_synops = 0
        for t in range(T):
            i_rec = s @ W_rec
            v = self.beta * v * (1.0 - s) + (x_seq[:, t, :] @ self.W_in) + i_rec
            s = spike_fn(v - 1.0)
            outs.append(torch.tanh(s @ self.W_out))
            with torch.no_grad():
                total_spikes += int(s.sum().item())
        return torch.stack(outs, dim=1), total_spikes

    @torch.no_grad()
    def step_eval(self, x_vec, v, s, W_rec):
        active = s > 0
        if active.any():
            # Count exact active non-zero recurrent SynOps
            synops = int((W_rec[active] != 0).sum().item())
            i_rec = W_rec[active].sum(dim=0)
        else:
            synops = 0
            i_rec = torch.zeros(self.n_h)
        v = self.beta * v * (1.0 - s) + (x_vec @ self.W_in) + i_rec
        s = (v >= 1.0).float()
        out = torch.tanh(s @ self.W_out)
        return out, v, s, synops, int(s.sum().item())


class TorchANN(nn.Module):
    def __init__(self, seed, n_h=1200, sparsity=0.0, in_dim=6, out_dim=2):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.n_h = n_h
        W_in_np = (rng.standard_normal((in_dim, n_h)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
        W_rec_np = (rng.standard_normal((n_h, n_h)) * np.sqrt(1.0 / n_h) * 0.15).astype(np.float32)
        if sparsity > 0.0:
            mask_np = (rng.random((n_h, n_h)) > sparsity).astype(np.float32)
            W_rec_np = (W_rec_np * mask_np / np.sqrt(1.0 - sparsity)).astype(np.float32)
        else:
            mask_np = np.ones((n_h, n_h), dtype=np.float32)
        W_out_np = (rng.standard_normal((n_h, out_dim)) * np.sqrt(2.0 / n_h)).astype(np.float32)

        self.register_buffer("rec_mask", torch.from_numpy(mask_np))
        self.W_in = nn.Parameter(torch.from_numpy(W_in_np))
        self.W_rec = nn.Parameter(torch.from_numpy(W_rec_np))
        self.W_out = nn.Parameter(torch.from_numpy(W_out_np))
        self.nnz_rec = int(np.count_nonzero(W_rec_np))

    def forward_sequence(self, x_seq):
        B, T, _ = x_seq.shape
        h = torch.zeros(B, self.n_h, device=x_seq.device)
        W_rec = self.W_rec * self.rec_mask
        outs = []
        for t in range(T):
            h = torch.relu((x_seq[:, t, :] @ self.W_in) + (h @ W_rec))
            outs.append(torch.tanh(h @ self.W_out))
        return torch.stack(outs, dim=1), 0

    @torch.no_grad()
    def step_eval(self, x_vec, h, W_rec):
        h = torch.relu((x_vec @ self.W_in) + (h @ W_rec))
        return torch.tanh(h @ self.W_out), h


def expert_policy(c_l, c_r, heading, pos, last_odor_heading, obstacles):
    """Surge-cast + edge-tracking expert policy (inspired by Ruta 2026 & Rapp 2020)."""
    # Upwind surge when odor present; stereo gradient steers toward filament
    odor_sum = c_l + c_r
    if odor_sum > 0.12:
        # Upwind is heading = pi (towards x=20), biased by bilateral stereo difference
        target_heading = np.pi + np.clip((c_l - c_r) * 0.65, -0.8, 0.8)
    else:
        # Cast across wind around last odor direction or upwind
        target_heading = last_odor_heading + 0.55 * np.sin(0.25 * pos[0])

    # Simple obstacle avoidance repulsion
    d_arr = np.sqrt(((obstacles - pos) ** 2).sum(axis=1))
    min_i = int(np.argmin(d_arr))
    if d_arr[min_i] < 9.0:
        away = np.arctan2(pos[1] - obstacles[min_i, 1], pos[0] - obstacles[min_i, 0])
        target_heading = away

    diff = np.arctan2(np.sin(target_heading - heading), np.cos(target_heading - heading))
    u_diff = np.clip(diff / 0.35, -1.0, 1.0)
    # Map to cmd[0] - cmd[1] = u_diff
    cmd0 = np.clip(0.5 * u_diff, -1.0, 1.0)
    cmd1 = np.clip(-0.5 * u_diff, -1.0, 1.0)
    return np.array([cmd0, cmd1], dtype=np.float32)


def collect_expert_rollouts(arena, seeds, steps=220):
    X_list, Y_list = [], []
    for s in seeds:
        plume = arena.precompute_plume(seed=2000 + s, n_steps=steps)
        rng = np.random.default_rng(3000 + s)
        pos = np.array([175.0, 50.0 + rng.uniform(-12.0, 12.0)], dtype=np.float64)
        heading = np.pi + rng.uniform(-0.2, 0.2)
        last_odor_heading = np.pi
        xs, ys = [], []
        for t_step in range(steps):
            left_ant = pos + 2.5 * np.array([np.cos(heading + np.pi / 4), np.sin(heading + np.pi / 4)])
            right_ant = pos + 2.5 * np.array([np.cos(heading - np.pi / 4), np.sin(heading - np.pi / 4)])
            c_l = arena.sample_odor(plume[t_step], left_ant, noise=0.02, rng=rng)
            c_r = arena.sample_odor(plume[t_step], right_ant, noise=0.02, rng=rng)
            if c_l + c_r > 0.15:
                last_odor_heading = np.arctan2(arena.source[1] - pos[1], arena.source[0] - pos[0])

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
            cmd = expert_policy(c_l, c_r, heading, pos, last_odor_heading, arena.obstacles)
            xs.append(inp)
            ys.append(cmd)

            heading += float(cmd[0] - cmd[1]) * 0.35
            speed = 1.2 * (0.8 + 0.4 * float(np.clip(c_l + c_r, 0.0, 3.0)))
            pos += speed * np.array([np.cos(heading), np.sin(heading)])
            pos[0] = np.clip(pos[0], 2.0, arena.width - 2.0)
            pos[1] = np.clip(pos[1], 2.0, arena.height - 2.0)
        X_list.append(np.stack(xs))
        Y_list.append(np.stack(ys))
    return torch.from_numpy(np.stack(X_list)), torch.from_numpy(np.stack(Y_list))


def train_model_bptt(model, X_train, Y_train, epochs=35, lr=1.5e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        opt.zero_grad()
        pred, _ = model.forward_sequence(X_train)
        # Match steering command (cmd[0] - cmd[1]) directly + output regularization
        steer_pred = pred[:, :, 0] - pred[:, :, 1]
        steer_true = Y_train[:, :, 0] - Y_train[:, :, 1]
        loss = loss_fn(steer_pred, steer_true) + 0.05 * loss_fn(pred, Y_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


def eval_closed_loop(model, arena, seeds, is_snn=True, steps=400):
    dists, reached_list, energy_uj_list, firing_list = [], [], [], []
    if is_snn:
        W_rec = model.get_W_rec().detach()
    else:
        W_rec = (model.W_rec * model.rec_mask).detach()

    for s in seeds:
        plume = arena.precompute_plume(seed=7000 + s, n_steps=steps)
        rng = np.random.default_rng(8000 + s)
        pos = np.array([175.0, 50.0], dtype=np.float64)
        heading = np.pi
        if is_snn:
            v = torch.zeros(model.n_h)
            sp = torch.zeros(model.n_h)
        else:
            h = torch.zeros(model.n_h)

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

            inp = torch.tensor([
                np.clip(c_l, 0.0, 5.0),
                np.clip(c_r, 0.0, 5.0),
                c_l - c_r,
                1.0 / (d_front + 1.0),
                np.cos(heading),
                np.sin(heading),
            ], dtype=torch.float32)

            if is_snn:
                cmd_t, v, sp, syn, sp_cnt = model.step_eval(inp, v, sp, W_rec)
                synops_total += syn
                spikes_total += sp_cnt
            else:
                cmd_t, h = model.step_eval(inp, h, W_rec)

            cmd = cmd_t.numpy()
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
        if is_snn:
            energy_uj_list.append(synops_total * 0.9e-6)
            firing_list.append((spikes_total / (model.n_h * steps_taken)) * 100.0)
        else:
            energy_uj_list.append(model.nnz_rec * steps_taken * 4.6e-6)

    return {
        "n_eval": len(seeds),
        "success_rate_pct": float(np.mean(reached_list) * 100.0),
        "dist_mean": float(np.mean(dists)),
        "dist_std": float(np.std(dists, ddof=1)),
        "core_energy_uj_mean": float(np.mean(energy_uj_list)),
        "firing_rate_pct": float(np.mean(firing_list)) if firing_list else None,
    }


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    arena = FilamentPlumeArena()

    print("Generating filament-plume training rollouts (n=12 seeds)...", flush=True)
    X_train, Y_train = collect_expert_rollouts(arena, seeds=list(range(12)), steps=200)
    eval_seeds = list(range(20))

    print("Training Surrogate-Gradient Bio-SNN (98.5% sparse, Dale, LogNormal)...", flush=True)
    snn = TorchBioSNN(seed=0, sparsity=0.985, beta=0.95)
    train_model_bptt(snn, X_train, Y_train, epochs=35, lr=2e-3)
    res_snn = eval_closed_loop(snn, arena, eval_seeds, is_snn=True)

    print("Training Sparse ANN (98.5% sparse)...", flush=True)
    s_ann = TorchANN(seed=0, sparsity=0.985)
    train_model_bptt(s_ann, X_train, Y_train, epochs=35, lr=5e-4)
    res_sann = eval_closed_loop(s_ann, arena, eval_seeds, is_snn=False)

    print("Training Dense ANN (0% sparse)...", flush=True)
    d_ann = TorchANN(seed=0, sparsity=0.0)
    train_model_bptt(d_ann, X_train, Y_train, epochs=35, lr=5e-4)
    res_dann = eval_closed_loop(d_ann, arena, eval_seeds, is_snn=False)

    out = {
        "arena": "FilamentPlumeArena (Lagrangian advected filaments)",
        "training": "Surrogate-Gradient BPTT (35 epochs, n=12 seeds)",
        "eval": "Closed-loop unseen filament seeds (n=20)",
        "bio_snn": res_snn,
        "sparse_ann": res_sann,
        "dense_ann": res_dann,
        "energy_ratio_sparse_ann_vs_snn": res_sann["core_energy_uj_mean"] / max(res_snn["core_energy_uj_mean"], 1e-12),
        "energy_ratio_dense_ann_vs_snn": res_dann["core_energy_uj_mean"] / max(res_snn["core_energy_uj_mean"], 1e-12),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "paper1_filament_surrogate.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
