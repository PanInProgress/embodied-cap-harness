"""RoboCasa sensing and stepping boundary; advanced FK migration is pending."""
import numpy as np


class RoboCasaBackend:
    def __init__(self, env):
        self._env = env

    def observe(self,fresh=False):
        if fresh:
            self._env.sim.forward()
            return self._env._get_observations(force_update=True)
        return self._env._get_observations()

    def action(self, arm6=None, gripper=None, base=None, torso=None):
        parts = {}
        if arm6 is not None:
            parts['right'] = np.asarray(arm6, dtype=float)
        if torso is not None:
            parts['torso'] = np.atleast_1d(torso).astype(float)
        if base is not None:
            parts['base'] = np.asarray(base, dtype=float)
        if (base is not None or torso is not None) and (arm6 is None or np.allclose(arm6, 0)):
            parts['base_mode'] = 1
        if gripper is not None:
            parts['right_gripper'] = np.asarray(gripper, dtype=float)
        return self._env.robots[0].create_action_vector(parts)

    def step(self, action):
        return self._env.step(action)
