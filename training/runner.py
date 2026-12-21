"""One seed and scenario, with a separate deterministic evaluation phase."""
import csv
import json
from dataclasses import asdict, replace

import numpy as np
import torch

from .baselines import ISAC, RandomPolicy
from .config import A, P, weights
from .environment import MEC
from .experiments import EPSILON
from .maddpg import MADDPG, boundary_loss
from .teacher import PROVIDERS, GuidanceError, Teacher


def make_model(method, seed, cfg):
    torch.manual_seed(seed)
    if method == 'isac':
        return ISAC(seed, cfg)
    if method == 'random':
        return RandomPolicy(seed, cfg)
    return MADDPG(seed, cfg, method)


def check(method, seed, budget, override):
    teacher = Teacher(P, method, budget, override)
    model = make_model(method, seed, P)
    env = MEC(seed, P)
    obs, _ = env.reset()
    ranges = teacher.intervals(env)
    actions = model.act(obs, ~env.done, train=False)
    penalties = boundary_loss(torch.from_numpy(actions[:, 0]), torch.from_numpy(ranges))
    if teacher.valid != 1 or teacher.misses != P.k:
        raise GuidanceError("Expected one validated four-UAV response.")
    for i, ((lo, hi), action, penalty) in enumerate(zip(ranges, actions, penalties), 1):
        print(f"UAV{i} goal={P.goals[i-1]} interval=[{lo:.5f}, {hi:.5f}] "
              f"actor={action[0]:.5f} L_bound={penalty.item():.6f}")
    print(teacher.model, teacher.stats(), "Single request check. No training.")


def rollout(env, model, teacher=None, episode=None):
    training = episode is not None and not isinstance(model, RandomPolicy)
    obs, state = env.reset()
    if isinstance(model, MADDPG):
        model.reset_noise()
    if teacher:
        teacher.reset_episode()
    total = np.zeros((3, env.cfg.k))
    path = [env.xy.copy()]
    last_loss = None
    while not env.done.all():
        active = ~env.done
        if training:
            bounds = teacher.intervals(env) if teacher else np.tile([-1., 1.], (env.cfg.k, 1))
        action = model.act(obs, active, training)
        (nobs, nstate), reward, delay, energy = env.step(action)
        if training:
            model.replay.add(obs, state, action, reward, nobs, nstate, active, env.done, bounds)
            last_loss = model.learn(episode) or last_loss
        total += np.stack((reward, delay, energy))
        path.append(env.xy.copy())
        obs, state = nobs, nstate
    if not np.isfinite(total).all():
        raise FloatingPointError("Invalid environment metrics")
    result = dict(slots=env.t, arrivals=int((env.dist <= A.arrival_radius).sum()),
                  reward=total[0].sum(), delay_s=total[1].sum(), energy_J=total[2].sum())
    return result, total, np.array(path), last_loss


def evaluate(dst, cfg, seed, model, refs, episodes):
    """All methods see matching per-episode test scenarios. No teacher or exploration."""
    nominal = any(panel != 'fig9' for panel, _ in refs)
    cases = [('nominal', cfg)] if nominal else []
    if any(panel == 'fig9' for panel, _ in refs):
        cases.extend(('fig9', replace(cfg, epsilon=x, slots=30)) for x in EPSILON)
    with (dst/'evaluation.csv').open('w', newline='') as f:
        fields = ['case', 'epsilon', 'episode', 'slots', 'arrivals', 'reward', 'delay_s', 'energy_J']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name, scenario in cases:
            for j in range(episodes):
                test_seed = np.random.SeedSequence([seed, 1, j])
                env = MEC(test_seed, scenario)
                if isinstance(model, RandomPolicy):
                    model = RandomPolicy(np.random.SeedSequence([seed, 2, j]), scenario)
                row, _, path, _ = rollout(env, model)
                writer.writerow(dict(case=name, epsilon=scenario.epsilon, episode=j+1, **row))
                if name == 'nominal' and j == 0:
                    np.savez(dst/'trajectory.npz', path=path, goals=env.goals, jammers=env.jammers)


def run_job(dst, cfg, method, seed, refs, args, budget, saved=None):
    dst.mkdir()
    model = make_model(method, seed, cfg)
    teacher = None
    if saved is not None:
        model.actors.load_state_dict(saved['actors'])
        model.actors.eval()
    elif method in PROVIDERS or method == 'heuristic':
        teacher = Teacher(cfg, method, budget, args.deepseek_model)
    source = saved.get('source', saved.get('mode')) if saved is not None else (teacher.model if teacher else 'none')
    meta = dict(method=method, source=source, seed=seed, paper=asdict(cfg), assumptions=asdict(A),
                panels=refs, reconstruction=True, eval_only=saved is not None, completed=0,
                requested_episodes=args.episodes, evaluation_episodes=args.eval_episodes)
    if saved is not None:
        meta.update(trained_episodes=saved["episodes"], training_seed=saved["seed"],
                    trained_updates=saved["updates"])

    def counts():
        return teacher.stats() if teacher else dict(transport="none", attempts=0, valid=0, hits=0, misses=0)

    def status(label):
        meta.update(status=label, updates=model.updates, **counts())
        (dst/'run.json').write_text(json.dumps(meta, indent=2, allow_nan=False))

    def snapshot():
        if not history:
            return
        r, d, e = np.stack(history, axis=2)
        np.savez(dst/'maddpg_results.npz', rewards=r, delays=d, energies=e, method=method, seed=seed)
        if model.updates:
            torch.save(dict(actors=model.actors.state_dict(), method=method, paper=asdict(cfg),
                            source=source, episodes=len(history), updates=model.updates, seed=seed),
                       dst/'actors.pt')

    history = []
    status('running')
    try:
        if saved is None:
            fields = ["episode", "slots", "arrivals", "reward", "delay_s", "energy_J",
                      "lambda_llm", "lambda_rl", "updates", "critic", "actor", "bound", "rl", "alpha", *counts()]
            with (dst/'metrics.csv').open('w', newline='') as f:
                log = csv.DictWriter(f, fieldnames=fields)
                log.writeheader()
                for ep in range(1, args.episodes + 1):
                    env = MEC(np.random.SeedSequence([seed, 0, ep]), cfg)
                    row, total, _, loss = rollout(env, model, teacher, ep)
                    history.append(total)
                    meta['completed'] = ep
                    llm, rl = weights(ep) if teacher else (0., 1.)
                    log.writerow(dict(episode=ep, lambda_llm=llm, lambda_rl=rl, updates=model.updates,
                                      **row, **(loss or {}), **counts()))
                    if ep % 100 == 0:
                        f.flush()
                        print(f"  episode={ep} reward={row['reward']:.3f} updates={model.updates}", flush=True)
                    if ep % 1000 == 0 and ep != args.episodes:
                        snapshot()
                        status("running")
            snapshot()
        if saved is None and not isinstance(model, RandomPolicy) and model.updates == 0:
            status("warmup")
            print("  Replay warm-up only. No actor updates or evaluation.")
            return 'warmup'
        evaluate(dst, cfg, seed, model, refs, args.eval_episodes)
        status('complete')
        if (dst/'actors.pt').is_file():
            print("  Saved actors:", dst/'actors.pt')
        return 'complete'
    except (Exception, KeyboardInterrupt):
        status('interrupted')
        raise

