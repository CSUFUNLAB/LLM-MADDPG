"""CTDE update with per-transition LLM intervals, Eqs. (32)–(39)."""
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import A, P, weights


def mlp(n, out):
    a, b = P.hidden
    return nn.Sequential(nn.Linear(n, a), nn.ReLU(), nn.Linear(a, b), nn.ReLU(), nn.Linear(b, out))


def discrete(logits, obs, cfg, explore, log_prob=False):
    """Hybrid resource decisions with the same UE visibility mask for all policies."""
    user, channel = logits.split([cfg.users + 1, cfg.channels], -1)
    visible = obs[..., 9::5] > 0
    mask = torch.cat([visible, ~visible.any(-1, keepdim=True)], -1)
    user = user.masked_fill(~mask, -1e9)

    def choose(x):
        if explore:
            return F.gumbel_softmax(x, tau=A.gumbel_temp, hard=True, dim=-1)
        return F.one_hot(x.argmax(-1), x.size(-1)).to(x.dtype)

    u, c = choose(user), choose(channel)
    action = torch.cat((u, c), -1)
    if log_prob:
        return action, ((u * user.log_softmax(-1)).sum(-1) + (c * channel.log_softmax(-1)).sum(-1))
    return action


class Actor(nn.Module):
    def __init__(self, cfg, hierarchical=False):
        super().__init__()
        self.cfg = cfg
        self.hierarchical = hierarchical
        if hierarchical:
            self.schedule = mlp(cfg.obs, cfg.act - 3)
            self.control = mlp(cfg.obs + cfg.act - 3, 3)
        else:
            self.net = mlp(cfg.obs, cfg.act)

    def forward(self, obs, explore=False):
        if self.hierarchical:
            decision = discrete(self.schedule(obs), obs, self.cfg, explore)
            motion = self.control(torch.cat((obs, decision), -1))
        else:
            x = self.net(obs)
            motion = x[..., :3]
            decision = discrete(x[..., 3:], obs, self.cfg, explore)
        return torch.cat((motion.tanh(), decision), dim=-1)


def boundary_loss(beta, interval):
    """Eq. (32) per example. Wrapped sectors are the union [lo,1] U [-1,hi]."""
    lo, hi = interval.unbind(-1)
    below = F.relu(lo - beta).square()
    above = F.relu(beta - hi).square()
    return torch.where(lo <= hi, below + above, torch.minimum(below, above))


class Replay:
    """Sample complete joint steps. A sampled action always keeps its own bounds."""
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.steps = 0
        self.data = {}

    def add(self, obs, state, act, reward, next_obs, next_state, active, done, bounds):
        fields = dict(obs=obs, state=state, act=act, reward=reward, next_obs=next_obs,
                      next_state=next_state, active=active, done=done, bounds=bounds)
        for key, value in fields.items():
            if key not in self.data:
                self.data[key] = np.empty((P.capacity, *value.shape), np.float32)
            self.data[key][self.steps % P.capacity] = value
        self.steps += 1

    def sample(self):
        idx = self.rng.choice(min(self.steps, P.capacity), size=P.batch, replace=False)
        return {key: torch.from_numpy(array[idx]) for key, array in self.data.items()}


class MADDPG:
    def __init__(self, seed, cfg, method):
        self.cfg = cfg
        self.guided = method not in ("maddpg", "h-maddpg")
        K = cfg.k
        self.rng = np.random.default_rng(seed)
        self.actors = nn.ModuleList(Actor(cfg, method == 'h-maddpg') for _ in range(K))
        self.critics = nn.ModuleList(mlp(cfg.state + K * cfg.act, 1) for _ in range(K))
        self.target_actors = deepcopy(self.actors).requires_grad_(False)
        self.target_critics = deepcopy(self.critics).requires_grad_(False)
        self.optim_a = torch.optim.Adam(self.actors.parameters(), lr=A.actor_lr)
        self.optim_c = torch.optim.Adam(self.critics.parameters(), lr=A.critic_lr)
        self.replay = Replay(seed)
        self.updates = 0
        self.reset_noise()

    def reset_noise(self):
        self.noise = np.zeros((self.cfg.k, 3))

    @torch.no_grad()
    def act(self, obs, active, train):
        """Actor-only execution. Direction constraints enter via the training loss."""
        x = torch.from_numpy(obs)
        acts = torch.stack([net(x[k], explore=train) for k, net in enumerate(self.actors)]).numpy()
        if train:
            self.noise += -A.ou_theta * self.noise + A.ou_sigma * self.rng.normal(size=self.noise.shape)
            acts[:, :3] = (acts[:, :3] + self.noise).clip(-1., 1.)
        acts[~active] = 0.
        return acts

    def learn(self, episode):
        if self.replay.steps < P.batch or self.replay.steps % A.update_every:
            return None
        d = self.replay.sample()
        mask = d["active"]
        denom = mask.sum(0).clamp_min(1.)
        with torch.no_grad():
            future = torch.stack([net(d["next_obs"][:, k])
                                  for k, net in enumerate(self.target_actors)], 1)
            future *= (1. - d["done"]).unsqueeze(-1)
            nxt = torch.cat((d["next_state"], future.flatten(1)), -1)
            v = torch.cat([q(nxt) for q in self.target_critics], 1)
            target = d["reward"] + P.gamma * (1. - d["done"]) * v

        joint = torch.cat((d["state"], d["act"].flatten(1)), -1)
        pred = torch.cat([q(joint) for q in self.critics], 1)
        critic = ((pred - target).square() * mask).sum(0) / denom
        self.optim_c.zero_grad(set_to_none=True)
        critic.sum().backward()
        self.optim_c.step()

        w_llm, w_rl = weights(episode) if self.guided else (0., 1.)
        self.critics.requires_grad_(False)
        rl, bound = [], []
        for k, policy in enumerate(self.actors):
            candidate = policy(d["obs"][:, k], explore=True)
            others = d["act"].clone()
            others[:, k] = candidate
            x = torch.cat((d["state"], others.flatten(1)), -1)
            score = self.critics[k](x).squeeze(-1)
            violation = boundary_loss(candidate[:, 0], d["bounds"][:, k])
            rl.append(-(score * mask[:, k]).sum() / denom[k])
            bound.append((violation * mask[:, k]).sum() / denom[k])
        rl, bound = torch.stack(rl), torch.stack(bound)
        loss = w_rl * rl + w_llm * bound
        if not torch.isfinite(critic + loss).all():
            raise FloatingPointError("Nonfinite MADDPG loss")
        self.optim_a.zero_grad(set_to_none=True)
        loss.sum().backward()
        self.optim_a.step()
        self.critics.requires_grad_(True)
        with torch.no_grad():
            for tar, src in ((self.target_actors, self.actors), (self.target_critics, self.critics)):
                for dst, param in zip(tar.parameters(), src.parameters()):
                    dst.lerp_(param, P.tau)
        self.updates += 1
        return dict(critic=critic.mean().item(), actor=loss.mean().item(),
                    bound=bound.mean().item(), rl=rl.mean().item())

