"""Paper grids. The same method, configuration and seed are trained only once per invocation."""
from dataclasses import replace

from .config import P

LEARNERS = ('full', 'h-maddpg', 'maddpg', 'isac')
BASELINES = LEARNERS[1:] + ('random',)
PROMPTS = ('full', 'no-ue', 'no-rule')
SOURCES = ('full', 'deepseek', 'gpt', 'heuristic')
METHODS = LEARNERS + ('random',) + PROMPTS[1:] + SOURCES[1:]
PANEL = {
    'fig4': ('full',), 'fig5': LEARNERS + ('random',),
    'fig6': LEARNERS, 'fig7': LEARNERS, 'fig8': LEARNERS,
    'fig9': ('full',), 'fig10': ('full',), 'table3': PROMPTS, 'table4': SOURCES,
}
EXPERIMENTS = ('single', 'baselines', 'all', *PANEL)
EPSILON = (0., .05, .1, .15, .2, .25, .3)
GOALS = P.goals + ((100., 60.), (80., 100.))
JAMMERS = P.jammers + ((25., 25.), (75., 75.), (25., 75.), (75., 25.))


def grid(panel):
    if panel == 'fig4':
        return [(x, replace(P, omega=x)) for x in (.1, .3, .5, .7, .9)]
    if panel == 'fig6':
        return [(x, replace(P, users=x)) for x in range(15, 41, 5)]
    if panel == 'fig7':
        return [(x, replace(P, goals=GOALS[:x])) for x in range(2, 7)]
    if panel == 'fig8':
        return [(x, replace(P, jammers=JAMMERS[:x])) for x in range(1, 6)]
    return [(None, P)]  # Fig. 9 varies epsilon only in evaluation.


def plan(experiment, methods, seeds):
    if experiment == 'single':
        panels = {'single': methods or ('full',)}
    elif experiment == 'baselines':
        panels = {'fig5': BASELINES}
    elif experiment == 'all':
        panels = PANEL
    else:
        panels = {experiment: PANEL[experiment]}
    possible = set(m for group in panels.values() for m in group)
    if methods and not set(methods) <= possible:
        raise ValueError(f"Valid methods for {experiment}: {', '.join(sorted(possible))}")
    tasks = {}
    for panel, group in panels.items():
        for x, cfg in grid(panel):
            for method in group:
                if methods and method not in methods:
                    continue
                for seed in seeds:
                    tasks.setdefault((cfg, method, seed), []).append((panel, x))
    return tasks

