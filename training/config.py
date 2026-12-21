"""Section V-A, Table II and explicit reconstruction choices (SI units)."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Paper:
    area: float = 100.
    altitude: float = 100.
    start: tuple = (0., 0.)
    goals: tuple = ((100., 20.), (100., 100.), (20., 100.), (60., 100.))
    users: int = 30
    channels: int = 6
    jammers: tuple = ((50., 50.),)
    jammer_w: float = .5
    ue_w: float = .1
    ue_speed: float = 1.
    slots: int = 50
    sense: float = 50.
    max_speed: float = 20.
    separation: float = 1.
    alpha1: float = 79.86
    alpha2: float = 88.63
    tip: float = 120.
    drag: float = .6
    density: float = 1.225
    solidity: float = .05
    rotor_area: float = .503
    induced: float = 4.03
    bandwidth: float = 1e6
    noise_w: float = 1e-13  # -100 dBm
    gain_at_1m: float = 1e-5  # -50 dB
    epsilon: float = .2
    ue_hz: float = 2e8
    uav_hz: float = 1.2e9
    kappa: float = 1e-27
    task_bits: tuple = (600000, 1800000)
    deadline_s: tuple = (2., 5.)
    omega: float = .5
    hysteresis: float = 5.  # Local manuscript, Sec. V-A
    near: float = 20.
    far: float = 60.
    widths: tuple = (90., 60., 10.)
    hidden: tuple = (256, 128)
    capacity: int = 30000
    batch: int = 256
    gamma: float = .95
    tau: float = .01
    eta: float = 5.
    decay_episodes: int = 2000
    llm_weights: tuple = (.01, 5.)
    rl_weights: tuple = (.4, 1.)

    @property
    def k(self):
        return len(self.goals)

    @property
    def obs(self):
        return 5 + 5 * self.users

    @property
    def state(self):
        return 6 * self.k + 4 * self.users + self.k * self.users

    @property
    def act(self):
        return 3 + self.users + 1 + self.channels


@dataclass(frozen=True)
class Assumptions:
    # Not specified numerically in Table II. See README for sources.
    flight_s: float = .4
    hover_s: float = 4.6
    cycles_per_bit: float = 1000.
    arrival_radius: float = 5.
    arrival_bonus: float = 100.
    safety_penalty: float = 150.
    jammer_resample: float = .6
    actor_lr: float = 1e-4
    critic_lr: float = 1e-3
    update_every: int = 5
    ou_theta: float = .15
    ou_sigma: float = .1
    gumbel_temp: float = 1.
    sac_alpha_lr: float = 3e-4


P, A = Paper(), Assumptions()


def weights(episode):
    """Eq. (38), with e starting at 1 as in Algorithm 1."""
    z = math.exp(-P.eta * episode / P.decay_episodes)
    low, high = P.llm_weights
    minimum, maximum = P.rl_weights
    return low + (high - low) * z, maximum - (maximum - minimum) * z

