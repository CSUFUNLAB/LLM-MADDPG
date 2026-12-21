"""LLM-MADDPG paper experiments. Network access requires --live."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.config import P, Paper
from training.experiments import EXPERIMENTS, METHODS, plan
from training.report import report, write_rows
from training.runner import check, run_job
from training.teacher import Budget, GuidanceError, PROVIDERS


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', choices=EXPERIMENTS, default='single')
    p.add_argument('--methods', '--method', choices=METHODS, nargs='+',
                   help="Select one or more methods within the experiment.")
    p.add_argument('--episodes', type=int, help='Training episodes per job. Explicit count required for training.')
    p.add_argument('--eval-episodes', type=int, default=20, help='Test rollouts for each trained policy.')
    p.add_argument('--seed', '--seeds', dest='seeds', nargs='+', type=int)
    p.add_argument('--plan', action='store_true', help='List jobs without making requests or training.')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--live', action='store_true', help='Allow billable requests to the selected providers.')
    group.add_argument('--evaluate', type=Path, metavar='ACTORS_PT', help='Evaluate trained actors without an API.')
    group.add_argument('--report', type=Path, metavar='RUN_DIR', help='Render results from a completed run.')
    p.add_argument('--max-requests', type=int, help='Shared API call cap across the entire invocation.')
    p.add_argument('--deepseek-model', help='Explicit replacement ID. Reported separately from deepseek-chat.')
    if len(sys.argv) == 1:
        p.print_help()
        p.exit()
    args = p.parse_args()
    if args.report:
        if not (args.report/'jobs.csv').is_file():
            p.error('--report needs the run directory containing jobs.csv')
        return args
    if not args.seeds:
        args.seeds = list(range(42, 47)) if args.experiment in ('fig9', 'all') else [42]
    if len(set(args.seeds)) != len(args.seeds) or not all(0 <= n < 2**32 for n in args.seeds):
        p.error('Seeds must be distinct unsigned 32-bit integers.')
    if args.methods and len(args.methods) != len(set(args.methods)):
        p.error('Please specify each method once.')
    if args.eval_episodes < 1 or (args.episodes is not None and args.episodes < 1):
        p.error('Episode counts must be positive.')
    if args.max_requests is not None and (not args.live or args.max_requests < 1):
        p.error('--max-requests requires --live and a positive cap.')
    if args.evaluate:
        if args.methods or args.experiment not in ('single','fig9','fig10') or not args.evaluate.is_file():
            p.error('Select existing actors.pt and single, fig9 or fig10. Method is inferred from the checkpoint.')
        if args.episodes:
            args.eval_episodes = args.episodes
        args.episodes = 0
    return args


def main():
    args = arguments()
    if args.report:
        report(args.report)
        return
    torch.set_num_threads(1)
    saved = None
    if args.evaluate:
        saved = torch.load(args.evaluate, map_location='cpu', weights_only=True)
        method = saved.get('method', 'full')
        cfg = Paper(**saved['paper']) if 'paper' in saved else P
        if args.experiment != 'single' and (cfg != P or method != 'full'):
            raise SystemExit("Figures 9 and 10 require the nominal full model.")
        jobs = {(cfg, method, seed): [(args.experiment,None)] for seed in args.seeds}
    else:
        try:
            jobs = plan(args.experiment, args.methods, args.seeds)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    online = {m for _, m, _ in jobs if m in PROVIDERS and saved is None}
    if args.plan:
        print(f"{len(jobs)} unique runs:", dict(Counter(m for _, m, _ in jobs)))
        for (c,m,s), refs in jobs.items():
            print(f"seed={s} {m} K={c.k} N={c.users} J={len(c.jammers)} omega={c.omega}",
                  ', '.join(f'{n}({x})' if x is not None else n for n,x in refs))
        return
    if online and not args.live:
        raise SystemExit("LLM jobs require --live. Use --experiment baselines for an offline comparison.")
    if args.episodes is None:
        if len(jobs)==1 and online and args.experiment=='single':
            check(next(iter(online)), args.seeds[0], Budget(1), args.deepseek_model)
            return
        raise SystemExit("Specify --episodes for training or use --plan to list jobs.")
    if online and not args.max_requests:
        raise SystemExit("Set --max-requests for the entire online experiment.")
    budget = Budget(args.max_requests or 0)
    parent = ROOT/'outputs'
    parent.mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=parent, prefix=args.experiment+'_'))
    print("Run directory:", root, flush=True)
    rows = []
    for i, ((cfg, m, seed), refs) in enumerate(jobs.items(), 1):
        rows.append(dict(job=f'job_{i:04d}_{m}_{seed}', method=m, seed=seed,
                         uavs=cfg.k, users=cfg.users, jammers=len(cfg.jammers), omega=cfg.omega,
                         panels=','.join(panel for panel,x in refs), status='pending', note=''))
    write_rows(root/'jobs.csv', rows)
    settings = {k: v for k,v in vars(args).items() if k not in ('report', 'evaluate')}
    settings['evaluation_only'] = saved is not None
    (root/'settings.json').write_text(json.dumps(settings, indent=2))
    blocked = {}
    try:
        for row, ((cfg, m, seed), refs) in zip(rows, jobs.items()):
            print(row['job'], row['panels'], flush=True)
            if m in online:
                _, key, _ = PROVIDERS[m]
                reason = blocked.get(key)
                if not os.getenv(key, '').strip() or os.getenv('UAV_OFFLINE') == '1':
                    reason = f"Missing {key} or UAV_OFFLINE=1"
                if budget.used >= budget.maximum:
                    reason = "Request cap reached"
                if reason:
                    row.update(status='skipped', note=reason)
                    print('  Skipped:', reason)
                    write_rows(root/'jobs.csv', rows)
                    continue
            row['status'] = 'running'
            try:
                row['status'] = run_job(root/row['job'], cfg, m, seed, refs, args, budget, saved)
            except GuidanceError as exc:
                row.update(status='interrupted', note=str(exc))
                blocked[PROVIDERS[m][1]] = str(exc)
                print('  Interrupted:', exc, flush=True)
            except (Exception, KeyboardInterrupt):
                row['status'] = 'interrupted'
                raise
            finally:
                write_rows(root/'jobs.csv', rows)
    finally:
        print("Status:", dict(Counter(r['status'] for r in rows)), "API attempts:", budget.used)
        report(root)
    if any(row['status'] in ('interrupted','skipped') for row in rows):
        raise SystemExit("Incomplete experiment. Check jobs.csv. No missing values were imputed.")


if __name__ == '__main__':
    try:
        main()
    except GuidanceError as exc:
        raise SystemExit(str(exc)) from None

