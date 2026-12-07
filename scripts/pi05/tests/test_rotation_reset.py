"""CPU behavior seam for the actual reset function; native GPU proof is separate."""
import ast
import copy
from pathlib import Path
import random
from types import SimpleNamespace
import unittest

import torch

SOURCE = Path(__file__).resolve().parents[3] / 'source/reflexbench/reflexbench/tasks/manager_based/rotating_peg_insertion/mdp/events.py'


def reset_function():
    tree = ast.parse(SOURCE.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'reset_peg_to_gripper')
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), fn], type_ignores=[])
    ast.fix_missing_locations(module)
    ns = {'torch': torch, '_PEG_Z_OFFSET': -.045, '_resolve_env_ids': lambda env, ids: ids,
          'SceneEntityCfg': lambda name: SimpleNamespace(name=name)}
    exec(compile(module, str(SOURCE), 'exec'), ns)
    return ns['reset_peg_to_gripper']


class Frame:
    def __init__(self, env):
        self.env = env
        self.cached = env.physx.clone()
        self.dirty = torch.zeros(len(self.cached), dtype=torch.bool)

    def reset(self, ids):
        self.dirty[ids] = True

    @property
    def data(self):
        self.cached[self.dirty] = self.env.physx[self.dirty]
        self.dirty[:] = False
        return SimpleNamespace(target_pos_w=self.cached[:, None, :])


class Fixture:
    def __init__(self, history):
        self.device = 'cpu'
        self.desired = torch.tensor([[.4, .1, .55], [.6, -.2, .7]])
        self.physx = torch.tensor(history)
        self.peg = torch.zeros((2, 13)); self.peg[:, 3] = 1
        self.default = self.peg.clone()
        self.physical_steps = 0
        self.frame = Frame(self)
        self.scene = {'ee_frame': self.frame, 'peg': SimpleNamespace(
            data=SimpleNamespace(default_root_state=self.default),
            write_root_state_to_sim=self.write_peg)}
        self.sim = SimpleNamespace(forward=self.forward)

    def forward(self):
        self.physx = self.desired.clone()

    def write_peg(self, state, *, env_ids):
        self.peg[env_ids] = state


class RotationResetTests(unittest.TestCase):
    def test_same_reset_pose_is_independent_of_old_fk_and_cached_frame(self):
        reset = reset_function()
        fixtures = [Fixture([[.1, .2, .3], [.2, .3, .4]]),
                    Fixture([[.8, -.2, .7], [.9, -.3, .8]])]
        for env in fixtures:
            reset(env, torch.tensor([0, 1]), SimpleNamespace(name='peg'))
        self.assertTrue(torch.equal(fixtures[0].peg, fixtures[1].peg),
                        'Same reset joints produced history-dependent peg poses')
        expected = fixtures[0].desired.clone(); expected[:, 2] -= .045
        self.assertTrue(torch.equal(fixtures[0].peg[:, :3], expected))

    def test_nonzero_subset_does_not_move_another_peg_or_cached_frame(self):
        env = Fixture([[.1, .2, .3], [.2, .3, .4]])
        peg_before, frame_before = env.peg[0].clone(), env.frame.cached[0].clone()
        reset_function()(env, torch.tensor([1]), SimpleNamespace(name='peg'))
        self.assertTrue(torch.equal(env.peg[0], peg_before))
        self.assertTrue(torch.equal(env.frame.cached[0], frame_before))
        expected = env.desired[1].clone(); expected[2] -= .045
        self.assertTrue(torch.equal(env.peg[1, :3], expected))

    def test_refresh_does_not_consume_rng_or_advance_physics(self):
        env = Fixture([[.1, .2, .3], [.2, .3, .4]])
        rng_before = (copy.deepcopy(random.getstate()), torch.get_rng_state().clone())
        reset_function()(env, torch.tensor([0, 1]), SimpleNamespace(name='peg'))
        self.assertEqual(env.physical_steps, 0)
        self.assertEqual(random.getstate(), rng_before[0])
        self.assertTrue(torch.equal(torch.get_rng_state(), rng_before[1]))


if __name__ == '__main__':
    unittest.main()
