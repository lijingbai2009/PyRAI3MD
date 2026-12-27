"""Crossing-search controls: kernels, evaluation snapshots and restore."""

import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from pyrai3md.workflow.optimizer.crossing import (
    at_sigma, baeka_parts, baeka_update, choose_stage, recovery_plan,
    resize, scores, sqp_step, stalled, ubp,
)
from pyrai3md.workflow.optimizer.meci import MECIOptimizer
from pyrai3md.workflow.optimizer.mecp import MECPOptimizer


def _probe_state(optimizer, x=1.0):
    state = SimpleNamespace(
        coordinates=[[x / optimizer.coord_to_bohr, 0.0, 0.0]],
        constraint_plan=lambda: SimpleNamespace(is_empty=True),
        pmd=SimpleNamespace(system=SimpleNamespace()))
    state.update_system = lambda updates: vars(state).update(updates)
    return state


def _pair_result(state, a):
    x = state.coordinates[0][0] * 1.8897259886
    return {
        'energy': [(a - 0.012) * x, (a + 0.012) * x],
        'gradient': np.asarray([[[(a - 0.012) * 1.8897259886, 0.0, 0.0]],
                                [[(a + 0.012) * 1.8897259886, 0.0, 0.0]]]),
    }


class TestCrossingKernels(unittest.TestCase):

    def test_the_review_rounding_and_recovery_assertions(self):
        self.assertEqual(resize(0.3, 10, 9, 0.1), 0.3)
        self.assertAlmostEqual(resize(0.3, 10, 9, 0.3), 0.45)
        self.assertEqual(resize(0.3, 10, 13, 0.3), 0.15)
        self.assertTrue(stalled([20] * 8, [1e-4] * 8, [1e-4] * 8))
        background = {'gap': 1.33e-5, 'eval_id': 13}
        best_q = {'gap': 3e-5, 'eval_id': 17}
        self.assertEqual(
            recovery_plan([0.001, 0.00176], background, best_q, False, 0, 0.3),
            ('reopened', 13, 0.075))
        self.assertEqual(
            recovery_plan([0.001], background, best_q, False, 0, 0.3)[0],
            'continue')
        self.assertEqual(
            recovery_plan([], background, best_q, True, 0, 0.3, 0.08),
            ('plateau', 17, 0.04))
        self.assertEqual(
            recovery_plan([], background, best_q, True, 2, 0.3)[0], 'stalled')

    def test_baeka_gradient_and_jump(self):
        m = np.array([0.0, 1.0, 1.0])
        d = np.array([1.0, 0.0, 0.0])
        positive = baeka_parts(0.0, m, 0.02, d)
        negative = baeka_parts(0.0, m, -0.02, -d)
        self.assertTrue(np.allclose(at_sigma(positive, 2)[1],
                                    at_sigma(negative, 2)[1]))
        eps = 1e-7
        f = lambda t: at_sigma(baeka_parts(t * m[0], m, 0.02 + t, d), 2)[0]
        self.assertAlmostEqual((f(eps) - f(-eps)) / (2 * eps),
                               at_sigma(positive, 2)[1][0])
        flat = baeka_parts(0.0, -0.75 * d, 0.02, d)
        self.assertEqual(
            baeka_update(flat, flat, 0.02, d, 1.0, [10], 0,
                         1e-6, 3e-4, 1e-5),
            ('jump', 11.0, 1))

    def test_ubp_seed_rotate_and_sqp_constraints(self):
        m = np.array([0.0, 1.0, 1.0])
        d = np.array([1.0, 0.0, 0.0])
        _, basis, flag = ubp(m, d, 0.02)
        self.assertEqual(flag, 'seed')
        self.assertLess(abs(basis[0] @ basis[1]), 1e-12)
        self.assertEqual(ubp(m, d, 0.02, basis)[2], 'rotate')
        h = np.array([0.4, 1.0, 0.0])
        for vector in (None, h, -h):
            step, _lam, fraction = sqp_step(
                np.eye(3), m, d, 0.02, 0.1, vector)
            self.assertAlmostEqual(d @ step, -0.02 * fraction)
            if vector is not None:
                self.assertLess(abs(vector @ step), 1e-12)

    def test_auto_choice_is_explicit_and_never_replays_visited(self):
        self.assertEqual(choose_stage('meci', 'auto', True, False), 'baeka')
        self.assertEqual(choose_stage('mecp', 'auto', False, False), 'sqp')
        self.assertEqual(
            choose_stage('meci', 'auto', False, True, 'projected', 'ready'),
            'sqp')
        self.assertEqual(
            choose_stage('meci', 'auto', True, False, 'baeka', 'exhausted'),
            'ubp')
        self.assertEqual(
            choose_stage('meci', 'auto', True, False, 'ubp',
                         'repeated_stall', ('baeka', 'ubp')),
            'ubp')


class _CrossingCalculator:
    def __init__(self, state, a=-0.2):
        self.state = state
        self.a = a
        self.calls = 0
        self.syncs = 0

    def run(self, target_states=None):
        self.calls += 1
        coords = np.asarray(self.state.coordinates, dtype=float)
        x = coords[0, 0] * 1.8897259886
        a = self.a
        gradient = np.zeros((2, 2, 3))
        gradient[0, 0, 0] = (a - 0.012) * 1.8897259886
        gradient[1, 0, 0] = (a + 0.012) * 1.8897259886
        result = {'energy': [(a - 0.012) * x, (a + 0.012) * x],
                  'gradient': gradient}
        self.state.set_result(result)
        return result

    def get_state(self):
        return self.state

    def sync(self):
        self.syncs += 1


def _workflow_state(maxit):
    from pyrai3md.data.state import PyRAIState
    from pyrai3md.data.runtime.state import RuntimeState
    from pyrai3md.schema.config import PyRAIConfig
    config = PyRAIConfig()
    config.system.atoms = ['H', 'H']
    config.system.coordinates = [[0.529177210903, 0.0, 0.0],
                                 [5.0, 0.0, 0.0]]
    config.system.natom = 2
    config.system.charges = 0
    config.system.multiplicity = 1
    config.system.nstate = 2
    config.optimize.opt_method = 'meci'
    config.optimize.opt_state_i = 0
    config.optimize.opt_state_j = 1
    config.optimize.opt_use_nac = False
    config.optimize.opt_maxit = int(maxit)
    config.optimize.opt_trust_radius = 0.3
    state = PyRAIState(runtime=RuntimeState(total_steps=int(maxit)))
    state.pmd = config
    return state


class TestCrossingWorkflow(unittest.TestCase):

    def setUp(self):
        self._cwd = os.getcwd()
        self._tmpdir = tempfile.TemporaryDirectory()
        os.chdir(self._tmpdir.name)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmpdir.cleanup()

    def test_the_crossing_loop_writes_trace_and_best_point(self):
        from pyrai3md.workflow.optimize import Optimize
        import json
        state = _workflow_state(3)
        calculator = _CrossingCalculator(state)
        Optimize(calculator=calculator, maxiter=3).run()
        self.assertEqual(calculator.calls, 3)
        self.assertTrue(os.path.exists('opt_crossing.jsonl'))
        with open('opt_crossing.jsonl') as handler:
            records = [json.loads(line) for line in handler if line.strip()]
        self.assertEqual(len(records), 3)
        self.assertEqual(records[0]['eval_id'], 1)
        self.assertTrue(os.path.exists('opt_best.xyz'))
        with open('opt_status.txt') as handler:
            self.assertEqual(len(handler.read().splitlines()), 4)


class TestCrossingEvaluationControl(unittest.TestCase):

    def test_residual_radius_is_sign_independent_and_legacy_reproduces(self):
        for cls, a in ((MECIOptimizer, -0.2), (MECPOptimizer, -0.2),
                       (MECIOptimizer, 0.2)):
            options = {} if cls is MECPOptimizer else {'use_nac': False}
            optimizer = cls(active_state=0, active_state_j=1,
                            trust_radius=0.3, **options)
            state = _probe_state(optimizer)
            for step in range(30):
                x = state.coordinates[0][0] * 1.8897259886
                state.result = _pair_result(state, a)
                if abs(0.024 * x) < optimizer.gap_threshold:
                    break
                optimizer.run(state)
            self.assertLess(step, 10, '%s %s did not close in ten steps'
                            % (cls.__name__, a))
        legacy = MECIOptimizer(active_state=0, active_state_j=1,
                               trust_radius=0.3, use_nac=False,
                               cross_trust='legacy')
        legacy.score = 0.024 / legacy.gap_threshold
        state = _probe_state(legacy)
        for step in range(220):
            x = state.coordinates[0][0] * 1.8897259886
            state.result = _pair_result(state, -0.2)
            if abs(0.024 * x) < legacy.gap_threshold or step == 219:
                break
            legacy.run(state)
        self.assertEqual(step, 219)
        self.assertAlmostEqual(abs(0.024 * x), 0.02091834375, places=8)

    def test_one_evaluation_is_observed_once_and_repeated_reads_are_pure(self):
        optimizer = MECIOptimizer(active_state=0, active_state_j=1,
                                  use_nac=False)
        state = _probe_state(optimizer)
        state.result = _pair_result(state, -0.2)
        first = optimizer.observe_evaluation(state, 1)
        radius = optimizer.trust_radius
        second = optimizer.observe_evaluation(state, 1)
        self.assertIs(first, second)
        self.assertEqual(len(optimizer.history['energies']), 1)
        optimizer.convergence(state)
        optimizer.convergence(state)
        self.assertEqual(len(optimizer.history['energies']), 1)
        self.assertEqual(optimizer.trust_radius, radius)

    def test_restore_returns_the_exact_geometry_and_clears_the_model(self):
        optimizer = MECIOptimizer(active_state=0, active_state_j=1,
                                  use_nac=False)
        state = _probe_state(optimizer)
        state.result = _pair_result(state, -0.2)
        optimizer.observe_evaluation(state, 1)
        original = np.asarray(state.coordinates, dtype=float).copy()
        optimizer.compute_next_geometry(state)
        self.assertFalse(np.allclose(state.coordinates, original))
        optimizer.observe_evaluation(state, 2)
        optimizer.restore_evaluation(state, 1)
        self.assertTrue(np.array_equal(np.asarray(state.coordinates), original))
        self.assertEqual(optimizer.history['energies'], [])
        self.assertIsNone(optimizer.last_displacement)
        self.assertTrue(optimizer._needs_baseline)

    def test_scores_use_active_components(self):
        value, ranking = scores(0.0, np.array([0.0, 0.0, 0.0, 0.6]),
                                1e-5, 3e-4, 4.5e-4, count=8)
        self.assertAlmostEqual(value, np.sqrt(0.36 / 8) / 3e-4)
        self.assertGreater(ranking, value)


if __name__ == '__main__':
    unittest.main()
