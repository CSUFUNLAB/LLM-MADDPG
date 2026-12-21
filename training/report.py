"""Aggregate independent seeds and plot only measured results from completed jobs."""
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import tempfile

import numpy as np

LABELS = {'full': 'LLM-MADDPG', 'h-maddpg': 'H-MADDPG', 'maddpg': 'MADDPG',
          'isac': 'ISAC', 'random': 'Random', 'no-ue': 'No-UE', 'no-rule': 'No-Rule',
          'heuristic': 'Heuristic-based', 'deepseek': 'DeepSeek-Chat', 'gpt': 'GPT-4o-mini'}
COLORS = ['#1463a2', '#d16c1c', '#168263', '#9a4a94', '#666666']
METRICS = ('reward', 'delay_s', 'energy_J', 'arrivals')
YLAB = dict(delay_s='Delay (s)', energy_J='Energy (J)', reward='Reward')


def write_rows(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        log = csv.DictWriter(f, list(rows[0]))
        log.writeheader()
        log.writerows(rows)


def collect(root):
    records, curves, path = [], defaultdict(list), None
    for directory in sorted(root.glob("job_*")):
        if not (directory/'run.json').exists():
            continue
        meta = json.loads((directory/'run.json').read_text())
        if meta['status'] != 'complete':
            continue
        method = meta['method']
        with (directory/'evaluation.csv').open() as f:
            rows = list(csv.DictReader(f))
        for panel, x in meta['panels']:
            if panel == 'fig10' and path is None:
                path = directory/'trajectory.npz'
            if panel == 'fig5' and not meta['eval_only']:
                with np.load(directory/'maddpg_results.npz') as data:
                    curves[method].append(data['rewards'].sum(0))
            groups = defaultdict(list)
            for row in rows:
                if panel == 'fig9' and row['case'] == 'fig9':
                    groups[float(row['epsilon'])].append(row)
                elif panel != 'fig9' and row['case'] == 'nominal':
                    groups[x].append(row)
            for value, samples in groups.items():
                avg = {m: np.mean([float(row[m]) for row in samples]) for m in METRICS}
                records.append(dict(panel=panel, method=method, source=meta['source'],
                                    x=value, seed=meta['seed'], episodes=len(samples), **avg))
    return records, curves, path


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[row['panel'], row['method'], row['source'], row['x']].append(row)
    results = []
    for (panel, method, source, x), group in groups.items():
        label = LABELS[method]
        if panel == 'table3' and method == 'full':
            label = 'Full'
        if panel == 'table4':
            label = source if method != 'heuristic' else 'Heuristic-based'
        row = dict(panel=panel, method=method, label=label, source=source, x=x, seeds=len(group))
        for metric in METRICS:
            values = [r[metric] for r in group]
            row[metric] = np.mean(values)
            row[metric + '_std'] = np.std(values, ddof=1) if len(values) > 1 else None
        results.append(row)
    eps = [r for r in results if r['panel'] == 'fig9']
    if eps:
        base = next(r for r in eps if r['x'] == 0)
        for row in eps:
            for m in YLAB:
                row[m+'_pct'] = (100*(row[m]-base[m])/abs(base[m]) if abs(base[m]) > 1e-12 else None)
    return results


def report(root):
    root = Path(root)
    records, curves, path = collect(root)
    write_rows(root/'seed_means.csv', records)
    summary = summarize(records)
    write_rows(root/'summary.csv', [{k: v for k, v in row.items() if not k.endswith('_pct')}
                                    for row in summary])
    panels = defaultdict(list)
    for row in summary:
        panels[row['panel']].append(row)
    for panel, rows in panels.items():
        if panel != 'single':
            write_rows(root/(panel+'.csv'), rows)
    if not any(key.startswith('fig') for key in panels):
        return

    with tempfile.TemporaryDirectory() as cache:
        os.environ.setdefault('MPLCONFIGDIR', cache)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'pdf.fonttype': 42,
                             'axes.spines.right': False, 'axes.axisbelow': True,
                             'axes.formatter.useoffset': False})

        def finish(fig, name):
            for ax in fig.axes:
                if not ax.spines['right'].get_visible():
                    ax.grid(axis='y', alpha=.18)
            fig.savefig(root/(name+'.pdf'), bbox_inches='tight')
            plt.close(fig)

        if curves:
            fig, ax = plt.subplots(figsize=(7, 4))
            lines = []
            for i, (method, traces) in enumerate(curves.items()):
                avg = np.mean(traces, axis=0)
                window = min(100, max(1, len(avg)//5))
                smooth = np.convolve(avg, np.ones(window)/window, mode='valid')
                ax.plot(np.arange(window, len(avg)+1), smooth, label=LABELS[method], color=COLORS[i])
                lines.extend(dict(method=method, episode=j+1, reward=value,
                                  moving_average=smooth[j+1-window] if j+1 >= window else None)
                             for j, value in enumerate(avg))
            ax.set(xlabel='Training episode', ylabel='Total reward')
            ax.legend(frameon=False, ncol=2)
            write_rows(root/'fig5_curves.csv', lines)
            finish(fig, 'fig5')
        if 'fig4' in panels:
            rows = sorted(panels['fig4'], key=lambda r: r['x'])
            fig, left = plt.subplots(figsize=(6, 3.5))
            right = left.twinx()
            right.spines['right'].set_visible(True)
            for i, (axis, m) in enumerate([(left, 'delay_s'), (right, 'energy_J')]):
                axis.plot([r['x'] for r in rows], [r[m] for r in rows], 'o-', color=COLORS[i])
                axis.set_ylabel(YLAB[m], color=COLORS[i])
            left.set_xlabel('Delay weight ω')
            finish(fig, 'fig4')
        for panel, xlabel in [('fig6','Users'), ('fig7','UAVs'), ('fig8','Jammers')]:
            if panel not in panels:
                continue
            fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
            for ax, m in zip(axes, YLAB):
                for i, method in enumerate(dict.fromkeys(r['method'] for r in panels[panel])):
                    rows = sorted((r for r in panels[panel] if r['method']==method), key=lambda r:r['x'])
                    x = [r['x'] for r in rows]
                    y = np.array([r[m] for r in rows])
                    ax.plot(x, y, 'o-', markersize=4, color=COLORS[i], label=LABELS[method])
                    if all(r[m+'_std'] is not None for r in rows):
                        err = np.array([r[m+'_std'] for r in rows])
                        ax.fill_between(x, y-err, y+err, color=COLORS[i], alpha=.13)
                    ax.set(xticks=x, xlabel=xlabel, ylabel=YLAB[m])
            fig.tight_layout()
            fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=4,
                       bbox_to_anchor=(.5, -.11), frameon=False)
            finish(fig, panel)
        if 'fig9' in panels:
            rows = sorted(panels['fig9'], key=lambda r:r['x'])
            fig, ax = plt.subplots(figsize=(6, 3.5))
            for i, m in enumerate(YLAB):
                ax.plot([r['x'] for r in rows], [r[m+'_pct'] for r in rows], 'o-',
                        label=YLAB[m].split()[0], color=COLORS[i])
            ax.set(xlabel='Channel uncertainty ε', ylabel='Change from ε = 0 (%)')
            ax.legend(frameon=False)
            finish(fig, 'fig9')
        if path:
            fig, ax = plt.subplots(figsize=(5.5, 5))
            with np.load(path) as data:
                for i, xy in enumerate(data['path'].transpose(1,0,2)):
                    ax.plot(*xy.T, '.-', color=COLORS[i], label=f'UAV {i+1}')
                    ax.scatter(*data['goals'][i], marker='*', s=90, c=COLORS[i], clip_on=False)
                ax.scatter(*data['jammers'].T, marker='x', c='black', label='Jammer')
            ax.set(xlabel='x (m)', ylabel='y (m)', xlim=(-3,103), ylim=(-3,103), aspect='equal')
            ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1.,1.))
            finish(fig, 'fig10')

