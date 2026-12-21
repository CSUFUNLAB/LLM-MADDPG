"""Independent soft actor-critic and feasible random actions for Figs. 5–8."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .config import A, P
from .maddpg import Replay, discrete, mlp


class RandomPolicy:
    updates = 0

    def __init__(self, seed, cfg):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

    def act(self, obs, active, train):
        cfg = self.cfg
        a = np.zeros((cfg.k, cfg.act), np.float32)
        assigned = set()
        for k in self.rng.permutation(np.flatnonzero(active)):
            a[k, :3] = self.rng.uniform(-1, 1, 3)
            available = [j for j in np.flatnonzero(obs[k, 9::5] > 0) if j not in assigned]
            ue = self.rng.choice(available) if available else cfg.users
            assigned.add(ue)
            a[k, 3 + ue] = 1
            a[k, cfg.act - cfg.channels + self.rng.integers(cfg.channels)] = 1
        return a


class StochasticActor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.net = mlp(cfg.obs, cfg.act + 3)

    def forward(self, obs, explore):
        raw = self.net(obs)
        mean, log_std = raw[..., :3], raw[..., 3:6].clamp(-20., 2.)
        decisions, log_p = discrete(raw[..., 6:], obs, self.cfg, explore, log_prob=True)
        dist = Normal(mean, log_std.exp())
        x = dist.rsample() if explore else mean
        move = x.tanh()
        log_p = log_p + (dist.log_prob(x) - (1 - move.square() + 1e-6).log()).sum(-1)
        return torch.cat((move, decisions), -1), log_p


class ISAC:
    """Local twin critics and a separate learned entropy temperature per UAV."""
    def __init__(self, seed, cfg):
        self.actors = nn.ModuleList(StochasticActor(cfg) for _ in range(cfg.k))
        self.critics = nn.ModuleList(nn.ModuleList(mlp(cfg.obs + cfg.act, 1) for _ in range(2))
                                     for _ in range(cfg.k))
        self.targets = deepcopy(self.critics).requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.zeros(cfg.k))
        self.optim_a = torch.optim.Adam(self.actors.parameters(), lr=A.actor_lr)
        self.optim_q = torch.optim.Adam(self.critics.parameters(), lr=A.critic_lr)
        self.optim_temp = torch.optim.Adam([self.log_alpha], lr=A.sac_alpha_lr)
        self.replay = Replay(seed)
        self.updates = 0

    @torch.no_grad()
    def act(self, obs, active, train):
        x = torch.from_numpy(obs)
        a = torch.stack([actor(x[k], train)[0] for k, actor in enumerate(self.actors)]).numpy()
        a[~active] = 0.
        return a

    def learn(self, episode):
        if self.replay.steps < P.batch or self.replay.steps % A.update_every:
            return None
        batch = self.replay.sample()
        # The sample indices can be shared. Only local observation/action columns enter Q_k.
        losses_q, losses_pi, losses_temp = [], [], []
        for k, actor in enumerate(self.actors):
            valid = batch['active'][:, k].bool()
            if not valid.any():
                continue
            s, ns, a, r, done = [batch[f][valid, k] for f in ('obs', 'next_obs', 'act', 'reward', 'done')]
            alpha = self.log_alpha[k].detach().exp()
            with torch.no_grad():
                na, log_p = actor(ns, True)
                future = torch.cat((ns, na), -1)
                q = torch.cat([net(future) for net in self.targets[k]], 1).amin(1)
                backup = r + P.gamma * (1 - done) * (q - alpha * log_p)
            current = torch.cat((s, a), -1)
            losses_q.append(sum((net(current).flatten() - backup).square().mean() for net in self.critics[k]))
            self.critics[k].requires_grad_(False)
            action, log_p = actor(s, True)
            pair = torch.cat((s, action), -1)
            q_min = torch.cat([net(pair) for net in self.critics[k]], 1).amin(1)
            losses_pi.append((alpha * log_p - q_min).mean())
            losses_temp.append(-(self.log_alpha[k] * (log_p.detach() - 3.)).mean())
            self.critics[k].requires_grad_(True)
        q, pi, temp = map(torch.stack, (losses_q, losses_pi, losses_temp))
        total = (q + pi + temp).sum()
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite ISAC loss")
        opts = [self.optim_q, self.optim_a, self.optim_temp]
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        total.backward()
        for opt in opts:
            opt.step()
        with torch.no_grad():
            for dst, src in zip(self.targets.parameters(), self.critics.parameters()):
                dst.lerp_(src, P.tau)
        self.updates += 1
        return dict(critic=q.mean().item(), actor=pi.mean().item(), alpha=self.log_alpha.exp().mean().item())

