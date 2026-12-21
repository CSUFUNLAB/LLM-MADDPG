"""Fig. 3, Eqs. (30)–(31). One joint teacher request for all cache misses."""
import json
import math
import os

import numpy as np
import requests

from .config import P
from .environment import bearing

# Keep each key tied to its own provider. Never substitute models after a failure.
GLM = ('glm-4.5-air', 'ZHIPUAI_API_KEY', 'https://open.bigmodel.cn/api/paas/v4/chat/completions')
PROVIDERS = {
    'full': GLM, 'no-ue': GLM, 'no-rule': GLM,
    'deepseek': ('deepseek-chat', 'DEEPSEEK_API_KEY', 'https://api.deepseek.com/chat/completions'),
    'gpt': ('gpt-4o-mini', 'OPENAI_API_KEY', 'https://api.openai.com/v1/chat/completions'),
}


class Budget:
    def __init__(self, maximum):
        self.maximum = maximum
        self.used = 0

    def charge(self):
        if self.used >= self.maximum:
            raise GuidanceError("Overall request cap reached. No more requests will be sent.")
        self.used += 1


class GuidanceError(RuntimeError):
    """Stop a run instead of replacing a missing response with geometry."""


def stage_for(distance, previous):
    h = P.hysteresis
    if previous is None:
        return 1 if distance > P.far else 2 if distance > P.near else 3
    if distance > P.far + h:
        return 1
    if P.near + h <= distance <= P.far - h:
        return 2
    if distance < P.near - h:
        return 3
    return previous


def quadrant(degrees):
    return max(1, math.ceil(degrees / 90.))


def bitmap(deltas):
    occupied = {quadrant(a) for a in bearing(deltas)}
    return ''.join('1' if q in occupied else '0' for q in range(1, 5))


def describe(env, k, stage, method):
    users = [[int(u), *env.ue[u].round(3).tolist(), int(env.bits[u]),
              round(float(env.deadline[u]), 4), float(f'{env.gain[k, u]:.6g}')]
             for u in np.flatnonzero(env.visible[k])]
    row = dict(xy_m=env.xy[k].round(3).tolist(), goal_m=env.goals[k].tolist(),
                distance_m=round(float(env.dist[k]), 4), bearing_deg=round(float(env.angle[k]), 4),
                interference_W=float(env.interference[k]), visible_UEs=users,
                stage=stage, width_deg=P.widths[stage - 1])
    if method == 'no-ue':
        del row['visible_UEs']
    if method == 'no-rule':
        del row['stage'], row['width_deg']
    return row


def prompt(misses, positions, method):
    users = "" if method == 'no-ue' else (
        "Consider coverage of visible UEs. UE rows are [id,x_m,y_m,bits,deadline_s,gain]. ")
    rules = "" if method == 'no-rule' else (
        f"Stages far (> {P.far:g} m), medium, near (<= {P.near:g} m) have widths "
        f"{P.widths} degrees respectively. Respect the supplied stage after "
        f"{P.hysteresis:g} m hysteresis. Center each sector on the target bearing, "
        "allowing small adjustments for coordination. Keep the target inside. ")
    return (
        f"Plan directions for active UAVs in a {P.area:g} by {P.area:g} metre field. "
        f"Reach individual goals and avoid collisions. {users}{rules}"
        "Angles are counterclockwise from +x. Convert both sector ends to normalized "
        "directions via a=(degrees mod 360)/180-1. For a sector crossing 0 degrees, "
        "return a lower endpoint GREATER than the upper one. Use at least 5 decimal places. "
        "Return a single JSON object mapping exactly the requested UAV IDs to [lo,hi] "
        "numeric arrays. No other text. Fleet positions in metres: "
        + json.dumps(positions, separators=(',', ':')) + ". Requested UAVs: "
        + json.dumps(misses, separators=(',', ':'), allow_nan=False)
    )


def unique_keys(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate UAV ID")
    return dict(pairs)


def parse(content, misses):
    data = json.loads(content, object_pairs_hook=unique_keys)
    if not isinstance(data, dict) or data.keys() != misses.keys():
        raise ValueError("Incomplete or unexpected UAV IDs")
    for name, interval in data.items():
        if (not isinstance(interval, list) or len(interval) != 2 or
                not all(type(x) in (int, float) and -1 <= x <= 1 for x in interval)):
            raise ValueError("Invalid normalized interval")
        lo, hi = interval
        width = ((hi - lo) % 2.) * 180.
        row = misses[name]
        if 'width_deg' not in row and lo == -1 and hi == 1:
            continue
        if not 0 < width < 360:
            raise ValueError("Empty direction interval")
        if 'width_deg' not in row:
            continue
        offset = (row['bearing_deg'] - (lo + 1.) * 180.) % 360.
        if abs(width - row['width_deg']) > .5 or width + .5 < offset < 359.5:
            raise ValueError("Wrong width or target outside interval")
    return data


class Teacher:
    def __init__(self, cfg, method, budget, override=None):
        self.cfg, self.method, self.budget = cfg, method, budget
        self.model, self.key, self.url = (("geometry", None, None) if method == 'heuristic'
                                          else PROVIDERS[method])
        if method == 'deepseek' and override:
            self.model = override
        if self.key and (os.getenv('UAV_OFFLINE') == '1' or not os.getenv(self.key, '').strip()):
            raise GuidanceError(f"{method} requires {self.key} and UAV_OFFLINE != 1.")
        self.attempts = self.valid = self.hits = self.misses = 0
        self.cache = [{} for _ in range(cfg.k)]
        self.reset_episode()

    def reset_episode(self):
        self.stage = [None] * self.cfg.k

    def query(self, misses, positions):
        payload = dict(model=self.model, stream=False, temperature=.5, top_p=.9,
                       messages=[dict(role="user", content=prompt(misses, positions, self.method))])
        self.budget.charge()
        self.attempts += 1
        try:
            headers = {"Authorization": "Bearer " + os.environ[self.key].strip()}
            r = requests.post(self.url, json=payload, headers=headers,
                              timeout=(10, 90), allow_redirects=False)
            if not 200 <= r.status_code < 300:
                raise GuidanceError(f"{self.model} HTTP status {r.status_code}.")
            content = r.json()['choices'][0]['message']['content']
            result = parse(content, misses)
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            raise GuidanceError(f"{self.model} request or interval validation failed ({type(exc).__name__}).") from None
        self.valid += 1
        return result

    def intervals(self, env):
        bounds = np.tile([-1., 1.], (self.cfg.k, 1)).astype('float32')
        pending = {}
        for k in np.flatnonzero(~env.done):
            stage = self.stage[k] = stage_for(env.dist[k], self.stage[k])
            if self.method == "heuristic":
                half = P.widths[stage - 1] / 2.
                bounds[k] = [((env.angle[k] + sign * half) % 360.) / 180. - 1. for sign in (-1, 1)]
                continue
            # No-UE cannot use UE locations indirectly through the semantic cache.
            occupancy = '' if self.method == 'no-ue' else bitmap(env.delta[k, env.visible[k]])
            key = (stage, quadrant(env.angle[k]), occupancy)
            if key in self.cache[k]:
                self.hits += 1
                bounds[k] = self.cache[k][key]
            else:
                pending[int(k)] = key
        if pending:
            self.misses += len(pending)
            descriptions = {f"UAV{k + 1}": describe(env, k, key[0], self.method) for k, key in pending.items()}
            output = self.query(descriptions, env.xy.round(3).tolist())
            for k, key in pending.items():
                bounds[k] = self.cache[k][key] = output[f"UAV{k + 1}"]
        return bounds

    def stats(self):
        return dict(transport="live" if self.key else "geometry", attempts=self.attempts,
                    valid=self.valid, hits=self.hits, misses=self.misses)
