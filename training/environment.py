"""Uplink MEC and kinematics, Eqs. (1)–(29). No network or file access."""
import numpy as np

from .config import A, P


def bearing(vector):
    return np.degrees(np.arctan2(vector[..., 1], vector[..., 0])) % 360.


def propulsion(speed):
    """Eqs. (2)–(4), joules, including the hovering phase."""
    q = speed ** 2 / (2 * P.induced ** 2)
    power = (P.alpha1 * (1 + 3 * (speed / P.tip) ** 2)
             + .5 * P.drag * P.density * P.solidity * P.rotor_area * speed ** 3
             + P.alpha2 * np.sqrt(np.sqrt(1 + q ** 2) - q))
    return power * A.flight_s + (P.alpha1 + P.alpha2) * A.hover_s


class MEC:
    def __init__(self, seed, cfg=P):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.goals = np.array(cfg.goals)
        self.jammers = np.array(cfg.jammers)
        self.nj = len(cfg.jammers)

    def reset(self):
        P, K = self.cfg, self.cfg.k
        self.t = 0
        self.xy = np.tile(P.start, (K, 1))
        self.ue = self.rng.uniform(0, P.area, (P.users, 2))
        self.done = np.zeros(K, bool)
        self.channels = np.zeros(K, int)
        self.served = np.full(K, -1)
        self.jam = self.rng.choice(P.channels, self.nj, replace=False)
        return self.observe()

    def links(self):
        P, K = self.cfg, self.cfg.k
        # A single uncertainty draw per link and slot, shared by observation and movement.
        self.delta = self.ue[None, :, :] - self.xy[:, None, :]
        dist2 = (self.delta ** 2).sum(-1)
        self.visible = dist2 <= P.sense ** 2
        self.gain = self.fading[:, :P.users] / (dist2 + P.altitude ** 2)
        jam2 = ((self.xy[:, None] - self.jammers) ** 2).sum(-1) + P.altitude ** 2
        same_jam = self.channels[:, None] == self.jam
        jam = P.jammer_w * (same_jam * self.fading[:, P.users:] / jam2).sum(1)
        # receiver i, interfering transmitter associated to UAV j, Eq. (8)
        same = self.channels[:, None] == self.channels[None, :]
        np.fill_diagonal(same, False)
        tx = self.served >= 0
        co = P.ue_w * (same[:, tx] * self.gain[:, self.served[tx]]).sum(1)
        self.interference = co + jam

    def observe(self):
        P, K = self.cfg, self.cfg.k
        self.bits = self.rng.integers(P.task_bits[0], P.task_bits[1] + 1, P.users)
        self.deadline = self.rng.uniform(*P.deadline_s, P.users)
        self.fading = P.gain_at_1m * (1 + self.rng.uniform(-P.epsilon, P.epsilon, (K, P.users + self.nj)))
        self.links()
        self.dist = np.linalg.norm(self.goals - self.xy, axis=1)
        self.angle = bearing(self.goals - self.xy)
        # The final observation is also returned for TD bootstrapping masks.
        kin = np.column_stack((self.xy / P.area, self.dist / (P.area * np.sqrt(2)),
                               self.angle / 360., self.interference * 1e9))
        users = np.column_stack((self.ue / P.area, self.bits / P.task_bits[1],
                                 self.deadline / P.deadline_s[1]))
        features = np.concatenate((np.broadcast_to(users, (K, P.users, 4)),
                                   self.gain[:, :, None] * 1e9), -1)
        local = np.column_stack((kin, (features * self.visible[:, :, None]).reshape(K, -1)))
        state = np.concatenate((kin.ravel(), users.ravel(), self.gain.ravel() * 1e9, ~self.done))
        assert local.shape == (K, P.obs) and state.shape == (P.state,)
        return local.astype('float32'), state.astype('float32')

    def move(self, action):
        P, K = self.cfg, self.cfg.k
        beta = (action[:, 0] + 1) * np.pi
        step = (action[:, 1] + 1) * .5 * P.max_speed * A.flight_s
        proposed = self.xy + np.column_stack((np.cos(beta), np.sin(beta))) * step[:, None]
        proposed[self.done] = self.xy[self.done]
        unsafe = ((proposed < 0) | (proposed > P.area)).any(1)
        proposed = proposed.clip(0., P.area)
        pair = np.linalg.norm(proposed[:, None] - proposed, axis=-1)
        np.fill_diagonal(pair, np.inf)
        unsafe |= (pair < P.separation).any(1)
        # Reserve other positions until they are vacated. The common launch point
        # needs a separate feasible first-slot fallback (all four start together).
        out = self.xy.copy()
        for k in np.flatnonzero(~self.done):
            others = np.delete(out, k, axis=0)
            if np.all(np.linalg.norm(others - proposed[k], axis=1) >= P.separation):
                out[k] = proposed[k]
                continue
            unsafe[k] = True
            if self.t == 0:
                grid = np.indices((K + 1, K + 1)).reshape(2, -1).T * P.separation
                valid = (np.linalg.norm(grid[:, None] - others, axis=-1) >= P.separation).all(1)
                valid &= np.linalg.norm(grid - self.xy[k], axis=1) <= P.max_speed * A.flight_s
                choices = grid[valid]
                out[k] = choices[np.linalg.norm(choices - proposed[k], axis=1).argmin()]
            # In later slots holding the old position is guaranteed feasible.
        speed = np.linalg.norm(out - self.xy, axis=1) / A.flight_s
        self.xy = out
        return speed, unsafe

    def step(self, action):
        P, K = self.cfg, self.cfg.k
        active = ~self.done
        # A UE can have at most one serving UAV. Resolve ties by received gain.
        selected = action[:, 3:4 + P.users].argmax(1)
        self.served = np.full(K, -1)
        for u in np.unique(selected[active]):
            if u == P.users:
                continue
            ids = np.flatnonzero(active & (selected == u) & self.visible[:, u])
            if len(ids):
                self.served[ids[self.gain[ids, u].argmax()]] = u
        self.channels = action[:, -P.channels:].argmax(1)
        speed, unsafe = self.move(action)
        self.links()
        delay = np.zeros(K)
        energy = propulsion(speed) * active
        idx = np.flatnonzero(self.served >= 0)
        u = self.served[idx]
        # Eqs. (7)–(20), including local CPU, transmission and UAV CPU energy.
        ratio = .5 * (action[idx, 2] + 1.)
        rate = P.bandwidth * np.log2(1 + P.ue_w * self.gain[idx, u] /
                                     (self.interference[idx] + P.noise_w))
        tx = self.bits[u] * ratio / rate
        cycles = self.bits[u] * A.cycles_per_bit
        local, remote = cycles * (1 - ratio), cycles * ratio
        delay[idx] = np.maximum(local / P.ue_hz, tx + remote / P.uav_hz)
        energy[idx] += P.kappa * (P.ue_hz ** 2 * local + P.uav_hz ** 2 * remote) + P.ue_w * tx
        distance = np.linalg.norm(self.goals - self.xy, axis=1)
        arrived = active & (distance <= A.arrival_radius)
        cost = P.omega * delay + (1 - P.omega) * energy
        reward = (-cost + self.dist - distance + A.arrival_bonus * arrived
                  - A.safety_penalty * (active & unsafe))
        reward[~active] = 0.
        self.done |= arrived
        self.t += 1
        if self.t >= P.slots:
            self.done[:] = True
        self.served[self.done] = -1
        phi = self.rng.uniform(0, 2 * np.pi, P.users)
        self.ue += np.column_stack((np.cos(phi), np.sin(phi))) * P.ue_speed * A.flight_s
        self.ue = self.ue.clip(0., P.area)
        if self.rng.random() < A.jammer_resample:
            self.jam = self.rng.choice(P.channels, self.nj, replace=False)
        return self.observe(), reward, delay, energy

