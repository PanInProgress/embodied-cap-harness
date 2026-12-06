"""Sensor adapter and versioned robot state for primitive controllers.

MuJoCo contacts are explicitly tagged as simulation instrumentation. They are
not presented as observations produced by RGB-D reconstruction.
"""
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np


@dataclass(frozen=True)
class RobotObservation:
    step: int
    source: str
    values: object
    contacts: tuple
    eef_speed: float


class RobotStateEstimator:
    def __init__(self, env):
        self.env = env
        self.latest = None

    def update(self, obs, step):
        if self.latest is not None and self.latest.step == step:
            return self.latest
        values = {}
        for key, value in obs.items():
            if key.startswith('robot0_') and 'image' not in key and 'depth' not in key:
                array = np.asarray(value).copy()
                array.setflags(write=False)
                values[key] = array
        sim = self.env.sim
        contacts = []
        import mujoco
        for i in range(sim.data.ncon):
            contact = sim.data.contact[i]
            force = np.zeros(6)
            mujoco.mj_contactForce(sim.model._model, sim.data._data, i, force)
            contacts.append((int(contact.geom1), int(contact.geom2),
                             tuple(float(x) for x in contact.pos),
                             float(abs(force[0]))))
        speed = 0.
        if self.latest is not None:
            dt = (step-self.latest.step) / self.env.control_freq
            if dt > 0:
                speed = float(np.linalg.norm(values['robot0_eef_pos'] -
                    self.latest.values['robot0_eef_pos']) / dt)
        self.latest = RobotObservation(step, 'proprioception+simulation_contact',
                                      MappingProxyType(values), tuple(contacts), speed)
        return self.latest


class Admittance:
    """One-dimensional mass-damper admittance along the contact normal."""
    def __init__(self, mass=1., damping=80., max_velocity=.015):
        self.mass, self.damping = mass, damping
        self.max_velocity = max_velocity
        self.velocity = 0.

    def update(self, desired_force, measured_force, dt):
        # Implicit damping is stable for coarse control sampling.
        self.velocity = (self.mass*self.velocity + dt*(desired_force-measured_force)) / (
            self.mass + dt*self.damping)
        self.velocity = float(np.clip(self.velocity, -self.max_velocity,
                                      self.max_velocity))
        return self.velocity
