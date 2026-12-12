"""Fine-tune the pretrained navigation policy with diffusion PPO."""
import copy
import argparse
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn

from utils import (CHUNK_DIM, K, OBS_DIM, ChunkRunner, FrozenEarly, evaluate, featurize, gaussian_logprob, load_policy,
                   load_scenes, save_policy, step_mean, step_std)

# Set to True to save a PDF that compares your policy with the pretrained one (see the task description).
ENABLE_EXTENDED_ANALYSIS = True


class Config:
    iterations = 500  # fixed rollout count for reproducible training
    gamma = 0.99  # discount factor per environment step for training; the score always uses 0.99
    gae_lambda = 0.95  # GAE parameter, per chunk
    n_envs = 128  # parallel environments
    n_chunks = 16  # chunks per environment per iteration
    epochs = 4  # passes over the rollout per iteration
    minibatch = 1024  # (environment step, denoising step) pairs per actor update
    actor_lr = 1e-4
    critic_lr = 1e-3
    critic_warmup = 5  # iterations that only fit the value function
    clip = 0.12  # PPO clipping parameter
    min_std = 0.15  # lower bound on the noise level sigma_k during training
    ft_steps = 4  # only the last ft_steps denoising steps enter the PPO loss
    freeze_early = False  # True: the other steps use the frozen pretrained network (utils.FrozenEarly)
    eval_every = 25
    num_threads = 2  # CPU threads for training; using every core is often slower, also inside Docker
    progress_weight = 0.0
    early_stop = True
    failure_cost = 0.0
    seed = 0


class RefinementConfig(Config):
    iterations = 2400
    gamma = 0.98
    min_std = 0.25
    actor_lr = 2e-4
    clip = 0.18
    progress_weight = 0.15
    failure_cost = 0.25
    seed = 1


class ValueFunction(nn.Module):
    """Value function V_phi(o) on the outer level. The denoising steps do not enter it."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
            nn.Linear(256, 1),
        )

    def forward(self, obs):
        return self.net(featurize(obs)).squeeze(-1)


def sample_with_chain(model, obs, min_std, generator=None):
    """Runs the reverse chain and records it.

    Returns chain (B, K + 1, CHUNK_DIM), from pure noise at index 0 to the final chunk at index K,
    and logp (B, K), where logp[:, j] is the log-probability of the transition from chain[:, j]
    to chain[:, j + 1].

    Careful: the task description numbers the denoising steps k = K, ..., 1, whereas the functions
    in utils.py take k = K - 1, ..., 0. Transition j of the chain is k = K - 1 - j in utils.py.
    """
    B = obs.shape[0]
    x = torch.randn(B, CHUNK_DIM, generator=generator)
    chain, logp = [x], []
    for k in reversed(range(K)):
        steps = torch.full((B,), k, dtype=torch.long)
        mean = step_mean(model, x, steps, obs)
        std = step_std(steps, min_std)
        x = mean + std[:, None] * torch.randn(B, CHUNK_DIM, generator=generator)
        chain.append(x)
        logp.append(gaussian_logprob(x, mean, std))
    return torch.stack(chain, dim=1), torch.stack(logp, dim=1)


def compute_gae(rewards, values, next_values, discounts, terminated, dones, lam):
    """Generalized advantage estimation over chunks. All arrays are numpy arrays of shape (T, N).

    next_values holds V(next_obs) before any reset. discounts holds the discount of what follows
    each chunk. A chunk's episode can end by reaching the goal or crashing (terminated) or by the
    time limit (dones, which also covers terminated).

    Returns advantages and regression targets for the value function, both of shape (T, N).
    """
    delta = rewards + discounts * (1 - terminated) * next_values - values
    advantages = np.empty_like(delta)
    carry = np.zeros_like(delta[0])
    for t in reversed(range(len(delta))):
        carry = delta[t] + discounts[t] * lam * (1 - dones[t]) * carry
        advantages[t] = carry
    return advantages, values + advantages


def ppo_loss(model, obs, x_in, x_out, j, old_logp, adv, clip, min_std):
    """Clipped PPO objective for a minibatch of (environment step, denoising step) pairs.

    x_in, x_out (B, CHUNK_DIM) are the chunks before and after chain transition j (B,), old_logp (B,)
    their log-probabilities during the rollout and adv (B,) the advantage of the environment step.
    Returns the loss, to be minimized, and the probability ratio (B,).
    """
    k = K - 1 - j
    mean = step_mean(model, x_in, k, obs)
    logp = gaussian_logprob(x_out, mean, step_std(k, min_std))
    ratio = (logp - old_logp).exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    return -torch.minimum(ratio * adv, clipped * adv).mean(), ratio


class BestCheckpoint:
    """Keep one atomic, checker-compatible checkpoint per training run."""

    def __init__(self):
        root = Path("/results") if Path("/results").is_dir() else Path.cwd()
        run_dir = Path(tempfile.mkdtemp(prefix="policy-run-", dir=str(root)))
        self.path = run_dir / "best_policy.safetensors"
        self.score = float("-inf")

    def consider(self, model, score, iteration):
        if not np.isfinite(score) or score <= self.score:
            return
        pending = self.path.with_suffix(".tmp")
        try:
            save_policy(model, str(pending))
            pending.replace(self.path)
        finally:
            pending.unlink(missing_ok=True)
        self.score = score
        print(f"Saved best local score {score:.6f} at stage iteration {iteration} to {self.path}", flush=True)


def train_stage(model, scenes, local_scenes, cfg, checkpoint=None):
    """Train on scenes and checkpoint using the local evaluation score."""
    if checkpoint is None:
        checkpoint = BestCheckpoint()
    torch.set_num_threads(cfg.num_threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if cfg.freeze_early and cfg.ft_steps < K:
        model = FrozenEarly(copy.deepcopy(model), model, cfg.ft_steps)
    runner = ChunkRunner(cfg.n_envs, scenes, cfg.gamma, seed=cfg.seed + 1)
    critic = ValueFunction()
    opt_actor = torch.optim.Adam(model.parameters(), lr=cfg.actor_lr)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    gen = torch.Generator().manual_seed(cfg.seed + 2)
    chain_steps = np.arange(K - cfg.ft_steps, K)
    clipped_counts = torch.zeros(K, dtype=torch.long)
    sample_counts = torch.zeros_like(clipped_counts)

    t_start = time.time()
    t_eval = 0.0
    consecutive_passes = 0
    for it in range(1, cfg.iterations + 1):
        # ---------------- rollout ----------------
        T, N = cfg.n_chunks, cfg.n_envs
        obs_b = np.zeros((T, N, OBS_DIM), np.float32)
        nobs_b = np.zeros_like(obs_b)
        chain_b = torch.zeros(T, N, K + 1, CHUNK_DIM)
        logp_b = torch.zeros(T, N, K)
        rew, disc, term, done = (np.zeros((T, N)) for _ in range(4))
        model.eval()
        with torch.no_grad():
            for t in range(T):
                chain, logp = sample_with_chain(model, torch.as_tensor(runner.obs), cfg.min_std, gen)
                actions = chain[:, -1].clamp(-1.0, 1.0).reshape(N, -1, 2)
                tr = runner.step(actions.numpy())
                obs_b[t], nobs_b[t] = tr["obs"], tr["next_obs"]
                chain_b[t], logp_b[t] = chain, logp
                rew[t], disc[t], term[t], done[t] = tr["reward"], tr["discount"], tr["terminated"], tr["done"]
            if cfg.progress_weight:
                # Dense feedback from change in goal distance within the executed chunk.
                before = np.linalg.norm(obs_b[:, :, 4:6] - obs_b[:, :, :2], axis=-1)
                after = np.linalg.norm(nobs_b[:, :, 4:6] - nobs_b[:, :, :2], axis=-1)
                failed = (term != 0) & (rew == 0)
                rew += cfg.progress_weight * (before - after) - cfg.failure_cost * failed
            v = critic(torch.as_tensor(obs_b.reshape(T * N, -1))).numpy().reshape(T, N)
            nv = critic(torch.as_tensor(nobs_b.reshape(T * N, -1))).numpy().reshape(T, N)
        adv, ret = compute_gae(rew, v, nv, disc, term, done, cfg.gae_lambda)
        model.train()

        B = T * N
        obs_t = torch.as_tensor(obs_b.reshape(B, -1))
        chain_t = chain_b.reshape(B, K + 1, CHUNK_DIM)
        logp_t = logp_b.reshape(B, K)
        adv_t = torch.as_tensor(adv.reshape(B), dtype=torch.float32)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        ret_t = torch.as_tensor(ret.reshape(B), dtype=torch.float32)

        # ---------------- value function ----------------
        for _ in range(cfg.epochs):
            perm = torch.randperm(B)
            for s in range(0, B, 512):
                idx = perm[s:s + 512]
                loss_c = ((critic(obs_t[idx]) - ret_t[idx]) ** 2).mean()
                opt_critic.zero_grad()
                loss_c.backward()
                opt_critic.step()

        # ---------------- actor ----------------
        if it > cfg.critic_warmup:
            # All pairs of environment step and fine-tuned denoising step.
            pairs_b = np.repeat(np.arange(B), len(chain_steps))
            pairs_j = np.tile(chain_steps, B)
            for _ in range(cfg.epochs):
                perm = np.random.permutation(len(pairs_b))
                for s in range(0, len(perm), cfg.minibatch):
                    sel = perm[s:s + cfg.minibatch]
                    b = torch.as_tensor(pairs_b[sel])
                    j = torch.as_tensor(pairs_j[sel])
                    loss, ratio = ppo_loss(model, obs_t[b], chain_t[b, j], chain_t[b, j + 1], j, logp_t[b, j], adv_t[b],
                                           cfg.clip, cfg.min_std)
                    k = K - 1 - j
                    outside = (ratio.detach() < 1 - cfg.clip) | (ratio.detach() > 1 + cfg.clip)
                    clipped_counts += torch.bincount(k[outside], minlength=K)
                    sample_counts += torch.bincount(k, minlength=K)
                    opt_actor.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_actor.step()

        # ---------------- monitoring ----------------
        if it % cfg.eval_every == 0:
            t0 = time.time()
            stats = runner.pop_stats() or {}
            r = evaluate(model, local_scenes, n_episodes=200, seed=999)
            checkpoint.consider(model, r["score"], it)
            model.train()
            t_eval += time.time() - t0
            print(f"{(time.time() - t_start - t_eval) / 60:5.1f} min  iteration {it}  env steps {runner.total_steps}  "
                  f"training score {stats.get('score', float('nan')):6.3f}  evaluation score {r['score']:6.3f}  "
                  f"success {r['success_rate']:.3f}", flush=True)
            fractions = [f"k={k}: {clipped_counts[k].item() / sample_counts[k].item():.1%}"
                         for k in range(K) if sample_counts[k].item()]
            if fractions:
                print("PPO ratios outside clip interval since last report | " + " | ".join(fractions), flush=True)
            clipped_counts.zero_()
            sample_counts.zero_()
            if cfg.early_stop and cfg.progress_weight and it % 100 == 0:
                check = evaluate(model, scenes, n_episodes=1000, seed=10000 + it)
                consecutive_passes = consecutive_passes + 1 if check["score"] >= 0.615 else 0
                print(f"Training-scene check {check['score']:.4f}", flush=True)
                if consecutive_passes >= 2:
                    break
    return model


def validate_policy(model, scenes, label):
    """Evaluate on common seeds independent of the checkpoint monitor."""
    scores = []
    successes = 0
    successful_steps = 0.0
    episodes = 2000
    for seed in (21001, 21002, 21003):
        stats = evaluate(model, scenes, n_episodes=episodes, seed=seed)
        count = round(episodes * stats["success_rate"])
        successes += count
        if count:
            successful_steps += count * stats["mean_steps_success"]
        scores.append(stats["score"])
        print(f"{label} seed={seed} score={scores[-1]:.5f} failure={1 - stats['success_rate']:.2%} "
              f"successful steps={stats['mean_steps_success']:.2f}", flush=True)
    mean_score = float(np.mean(scores))
    duration = successful_steps / successes if successes else float("nan")
    print(f"{label} pooled score={mean_score:.5f} failure={1 - successes / (episodes * len(scores)):.2%} "
          f"successful steps={duration:.2f}", flush=True)
    return mean_score


def validate_checkpoints(final, checkpoint, scenes, label):
    best = load_policy(str(checkpoint.path)) if checkpoint.path.exists() else final
    best_score = validate_policy(best, scenes, f"{label} monitor-best")
    final_score = validate_policy(final, scenes, f"{label} final")
    print(f"{label} monitor-best minus final score={best_score - final_score:+.5f}", flush=True)
    return best, best_score, final_score


def fine_tune(model, scenes, local_scenes, cfg=Config):
    """Start from the supplied weights, then refine with denser training feedback."""
    checkpoint = BestCheckpoint()
    model = train_stage(model, scenes, local_scenes, cfg, checkpoint)
    model = train_stage(model, scenes, local_scenes, RefinementConfig, checkpoint)
    best, _, _ = validate_checkpoints(model, checkpoint, local_scenes, "two-stage")
    return best


def compare_refinement_rates(model, scenes, local_scenes):
    """Paired experiment with one shared stage-one initialization and equal refinement budgets."""
    start = train_stage(model, scenes, local_scenes, Config)
    results = []
    for rate in (2e-4, 1e-4):
        cfg = RefinementConfig()
        cfg.actor_lr = rate
        cfg.early_stop = False
        checkpoint = BestCheckpoint()
        label = f"refinement lr={rate:g}"
        print(f"{label} seed={cfg.seed} iterations={cfg.iterations}", flush=True)
        final = train_stage(copy.deepcopy(start), scenes, local_scenes, cfg, checkpoint)
        _, best_score, final_score = validate_checkpoints(final, checkpoint, local_scenes, label)
        results.append((best_score, final_score))
    print(f"Lower minus higher learning rate: monitor-best={results[1][0] - results[0][0]:+.5f} "
          f"final={results[1][1] - results[0][1]:+.5f}", flush=True)


# This block lets you run your training outside of Docker. The checker does not use it.
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-refinement-rates", action="store_true",
                        help="Run both refinement learning rates from the same stage-one weights.")
    args = parser.parse_args()
    base = load_policy("base_policy.safetensors")
    train = load_scenes("scenes_train.npz")
    local = load_scenes("scenes_local.npz")
    if args.compare_refinement_rates:
        compare_refinement_rates(base, train, local)
    else:
        policy = fine_tune(base, train, local)
        save_policy(policy, "finetuned_policy.safetensors")
        print(evaluate(policy, local))
