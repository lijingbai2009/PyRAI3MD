"""Crossing-search controls: kernels, evaluation snapshots and restore."""

import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from pyrai3md.workflow.optimizer.crossing import (
    LimitedMemoryBFGS, at_sigma, baeka_parts, baeka_update, cart_split,
    choose_stage, recovery_plan, resize, scores, split_step, sqp_step,
    stalled, ubp,
)
from pyrai3md.workflow.optimizer.meci import MECIOptimizer
from pyrai3md.workflow.optimizer.mecp import MECPOptimizer
from pyrai3md.utilities.lattice import (CELL_COMPONENT_SLOTS,
                                        stress_to_cell_force)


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

    def test_cartesian_split_preserves_constraints_and_normal_priority(self):
        matrix = np.eye(3)
        gradient = np.array([0.0, 0.0, 1.0])
        A = np.array([[0.2, 0.0], [0.0, 1.0], [0.0, 0.0]])
        for eta in (1.0, 0.5):
            step, multipliers, info = split_step(
                matrix, gradient, A, 0.024, 0.3, eta=eta)
            self.assertLessEqual(np.linalg.norm(step), 0.3 + 1e-12)
            self.assertTrue(np.allclose(A.T @ step, [-eta * 0.024, 0.0]))
            self.assertAlmostEqual(info['normal_norm'], 0.12 * eta)
            self.assertAlmostEqual(step[2], -np.sqrt(
                0.3 ** 2 - info['normal_norm'] ** 2))
        # A full-rank untruncated split equals the dense KKT solution.
        rng = np.random.default_rng(42)
        for k in (1, 2):
            for _ in range(5):
                D = rng.normal(size=(12, 12))
                B = D.T @ D + np.eye(12)
                m = rng.normal(size=12)
                columns = rng.normal(size=(12, k))
                split, _, _ = split_step(B, m, columns, 0.024, 100.0)
                dense = sqp_step(B, m, columns[:, 0], 0.024, 100.0,
                                 h=columns[:, 1] if k == 2 else None)[0]
                self.assertTrue(np.allclose(split, dense, atol=1e-9))
        pn, pt, _multipliers, info = cart_split(
            gradient, A, 0.024, lambda value: value, 0.3)
        self.assertAlmostEqual(np.linalg.norm(pn + pt), 0.3)
        self.assertLessEqual(info['normal_norm'], 0.15 + 1e-12)

    def test_limited_memory_inverse_has_bounded_history(self):
        model = LimitedMemoryBFGS(3, memory=2)
        vector = np.array([1.0, 2.0, 3.0])
        self.assertTrue(np.allclose(model.apply(vector), vector))
        for index in range(4):
            self.assertTrue(model.update(
                np.array([1.0, 0.0, 0.0]) * (index + 1),
                np.array([2.0, 0.0, 0.0]) * (index + 1)))
        self.assertEqual(len(model.pairs), 2)
        self.assertFalse(model.update([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]))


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

    def test_auto_maxit_stops_on_the_last_evaluated_geometry(self):
        from pyrai3md.workflow.optimize import Optimize
        import json
        state = _workflow_state(1)
        state.pmd.optimize.opt_cross_search = 'auto'
        before = np.asarray(state.coordinates, dtype=float).copy()
        calculator = _CrossingCalculator(state)
        Optimize(calculator=calculator, maxiter=1).run()
        self.assertEqual(calculator.calls, 1)
        self.assertTrue(np.allclose(np.asarray(state.coordinates, dtype=float),
                                    before))
        with open('opt_status.txt') as handler:
            self.assertEqual(len(handler.read().splitlines()), 2)
        with open('opt_crossing.jsonl') as handler:
            records = [json.loads(line) for line in handler if line.strip()]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['event'], 'max_steps')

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

    def test_residual_radius_is_sign_independent(self):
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

    def test_ubp_basis_drives_the_recorded_residual_and_reseed_is_bounded(self):
        optimizer = MECIOptimizer(active_state=0, active_state_j=1,
                                  cross_search='ubp', use_nac=False)
        state = _probe_state(optimizer)
        flags = []
        for index, direction in enumerate(np.eye(3)[[0, 0, 2]], 1):
            mean = np.array([0.0, 0.02, 0.0])
            state.result = {
                'energy': [0.0, 1.0e-6],
                'gradient': np.array([mean - direction / 2,
                                      mean + direction / 2])[:, None, :]}
            obs = optimizer.observe_evaluation(state, index)
            if index == 1:
                converged, report = optimizer.convergence(state)
                self.assertFalse(converged)
                self.assertIsNotNone(report['Energy'])
            flags.append(obs.raw_parts['ubp_flag'])
            if index == 2:
                self.assertEqual(obs.directions, ('gap', 'ubp'))
                self.assertEqual(obs.rank, 2)
                self.assertAlmostEqual(obs.seam_max, 0.0, places=12)
                self.assertAlmostEqual(obs.raw_parts['single_seam_max'],
                                       0.02, places=12)
            if index == 3:
                self.assertEqual(obs.raw_parts['ubp_flag'], 'seed')
                self.assertEqual(obs.rank, 1)
        self.assertEqual(flags, ['seed', 'rotate', 'seed'])
        bounded = MECIOptimizer(active_state=0, active_state_j=1,
                                cross_search='ubp', use_nac=False,
                                ubp_reseeds=0)
        state = _probe_state(bounded)
        for index, direction in enumerate(np.eye(3)[[0, 2]], 1):
            mean = np.array([0.0, 0.02, 0.0])
            state.result = {
                'energy': [0.0, 1.0e-6],
                'gradient': np.array([mean - direction / 2,
                                      mean + direction / 2])[:, None, :]}
            obs = bounded.observe_evaluation(state, index)
        self.assertTrue(obs.raw_parts.get('ubp_degenerate'))
        self.assertEqual(bounded.next_action().kind, 'stall')

    def test_snapshot_memory_is_bounded_to_current_best_and_windows(self):
        optimizer = MECIOptimizer(active_state=0, active_state_j=1,
                                  use_nac=False)
        state = _probe_state(optimizer)
        for index in range(1, 8):
            state.result = _pair_result(state, -0.2)
            optimizer.observe_evaluation(state, index)
        self.assertLessEqual(len(optimizer._restore_snapshots), 5)
        self.assertLessEqual(len(optimizer._window), 8)
        self.assertIn(optimizer._current.eval_id,
                      optimizer._restore_snapshots)

    def test_sqp_large_path_uses_linear_memory_model(self):
        optimizer = MECPOptimizer(active_state=0, active_state_j=1,
                                  cross_search='sqp')
        natom = 101
        state = SimpleNamespace(
            coordinates=np.zeros((natom, 3)),
            constraint_plan=lambda: SimpleNamespace(is_empty=True),
            pmd=SimpleNamespace(system=SimpleNamespace()))
        state.update_system = lambda updates: vars(state).update(updates)
        gradient = np.zeros((2, natom, 3))
        gradient[0, 0, 0] = 0.0
        gradient[1, 0, 0] = 0.2
        gradient[0, 1, 1] = 0.02
        gradient[1, 1, 1] = 0.02
        state.result = {'energy': [0.0, 0.024], 'gradient': gradient}
        optimizer.observe_evaluation(state, 1)
        optimizer.compute_next_geometry(state)
        data = optimizer._stage_state['sqp']
        self.assertIn('lbfgs', data)
        self.assertNotIn('hessian', data)
        self.assertEqual(optimizer._current.raw_parts['step_metrics']['step_model'],
                         'lbfgs')

    def test_a_restart_can_rebuild_the_model_at_the_current_best(self):
        optimizer = MECIOptimizer(active_state=0, active_state_j=1,
                                  use_nac=False, cross_window=4,
                                  cross_restarts=1, trust_radius=1.0e-4)
        state = _probe_state(optimizer)
        for index in range(1, 5):
            state.result = {
                'energy': [0.0, 0.024 - 1.0e-8 * index],
                'gradient': np.array([[[0.0, 0.0, 0.0]],
                                      [[0.0, 0.0, 0.0]]])}
            optimizer.observe_evaluation(state, index)
        action = optimizer.next_action()
        self.assertEqual(action.kind, 'restart')
        self.assertEqual(optimizer._restart_count, 1)
        self.assertAlmostEqual(optimizer.normal_share, 0.35)

    def test_qmmm_region_gradient_and_step_statistics_are_recorded(self):
        optimizer = MECIOptimizer(active_state=0, active_state_j=1,
                                  use_nac=False)
        state = SimpleNamespace(
            coordinates=np.zeros((2, 3)),
            constraint_plan=lambda: SimpleNamespace(is_empty=True),
            pmd=SimpleNamespace(system=SimpleNamespace()),
            theory=[{'partition_indices': [0]}])
        state.update_system = lambda updates: vars(state).update(updates)
        mean = np.zeros((2, 3))
        mean[0, 0] = 1.0
        mean[1, 1] = 1.0
        direction = np.zeros((2, 3))
        direction[0, 0] = 0.2
        state.result = {
            'energy': [0.0, 0.02],
            'gradient': np.array([mean - direction / 2,
                                  mean + direction / 2])}
        obs = optimizer.observe_evaluation(state, 1)
        stats = obs.raw_parts['region_stats']
        self.assertEqual(stats['qm_indices'], [0])
        self.assertAlmostEqual(stats['qm_gradient_max'], 0.0, places=12)
        self.assertAlmostEqual(stats['mm_gradient_max'], 1.0, places=12)
        self.assertAlmostEqual(stats['global_gradient_max'], 1.0, places=12)
        optimizer.compute_next_geometry(state)
        step = obs.raw_parts['step_metrics']['region_stats']
        self.assertEqual(step['qm_indices'], [0])
        self.assertIsNotNone(step['global_step_max'])
        self.assertIsNotNone(step['qm_step_rms'])
        self.assertIsNotNone(step['mm_step_rms'])

    def test_variable_cell_observation_carries_joint_atomic_lattice_gap(self):
        optimizer = MECPOptimizer(active_state=0, active_state_j=1,
                                  cell_variables=True, trust_radius=0.1)
        stress_i = np.zeros((3, 3))
        stress_j = np.diag([0.3, 0.0, 0.0])
        state = SimpleNamespace(
            coordinates=[[0.0, 0.0, 0.0]],
            constraint_plan=lambda: SimpleNamespace(is_empty=True),
            pmd=SimpleNamespace(system=SimpleNamespace(
                lattice_vector=np.eye(3).tolist(),
                cell=[1.0, 1.0, 1.0, 90.0, 90.0, 90.0],
                volume=1.0,
                image=[[0, 0, 0]],
                pbc=[1, 1, 1])),
            theory=[])
        state.update_system = lambda updates: vars(state).update(updates)
        state.state_stress = lambda index: stress_i if index == 0 else stress_j
        state.result = {
            'energy': [0.0, 0.02],
            'gradient': np.array([np.zeros((1, 3)),
                                  np.array([[0.2, 0.0, 0.0]])])}
        obs = optimizer.observe_evaluation(state, 1)
        self.assertEqual(obs.active_gap.size, 9)
        self.assertEqual(obs.active_gradient.size, 9)
        self.assertEqual(obs.active_components, 9)
        lattice_bohr = np.eye(3) * optimizer.coord_to_bohr
        expected = stress_to_cell_force(stress_j - stress_i, lattice_bohr)
        expected = expected.reshape(-1)[list(CELL_COMPONENT_SLOTS)]
        self.assertTrue(np.allclose(obs.active_gap[3:], expected,
                                    atol=1e-10))

    def test_variable_cell_crossing_steps_lattice_and_reports_cell_rows(self):
        from pyrai3md.data.runtime.state import RuntimeState
        from pyrai3md.data.state import PyRAIState
        from pyrai3md.schema.config import PyRAIConfig
        config = PyRAIConfig()
        config.system.atoms = ['H']
        config.system.coordinates = [[0.0, 0.0, 0.0]]
        config.system.natom = 1
        config.system.charges = 0
        config.system.multiplicity = 1
        config.system.nstate = 2
        config.system.lattice_vector = np.eye(3).tolist()
        config.system.cell = [1.0, 1.0, 1.0, 90.0, 90.0, 90.0]
        config.system.volume = 1.0
        config.system.pbc = [1, 1, 1]
        config.system.image = [[0, 0, 0]]
        state = PyRAIState(runtime=RuntimeState(total_steps=5))
        state.pmd = config
        gradient = np.zeros((2, 1, 3))
        gradient[0, 0, 1] = 0.02
        gradient[1, 0, 0] = 0.2
        gradient[1, 0, 1] = 0.02
        state.set_result({
            'energy': [0.0, 0.02], 'gradient': gradient,
            'stress_tensor': np.array([np.zeros((3, 3)),
                                       np.diag([0.3, 0.0, 0.0])])})
        optimizer = MECPOptimizer(active_state=0, active_state_j=1,
                                  cell_variables=True, cross_search='sqp',
                                  trust_radius=0.1)
        self.assertTrue(optimizer.uses_evaluation_control)
        obs = optimizer.observe_evaluation(state, 1)
        self.assertEqual(obs.active_gap.size, 9)
        converged, report = optimizer.convergence(state)
        self.assertFalse(converged)
        for key in ('Cell Gradient RMS', 'Cell Stress RMS',
                    'Cell Strain RMS', 'Cell Volume'):
            self.assertIn(key, report)
        before = np.asarray(state.pmd.system.lattice_vector, dtype=float).copy()
        optimizer.compute_next_geometry(state)
        after = np.asarray(state.pmd.system.lattice_vector, dtype=float)
        self.assertFalse(np.allclose(before, after))
        self.assertEqual(optimizer.last_displacement.size, 9)

    def test_variable_cell_meci_sqp_uses_zero_lattice_coupling(self):
        from pyrai3md.data.runtime.state import RuntimeState
        from pyrai3md.data.state import PyRAIState
        from pyrai3md.schema.config import PyRAIConfig
        config = PyRAIConfig()
        config.system.atoms = ['H']
        config.system.coordinates = [[0.0, 0.0, 0.0]]
        config.system.natom = 1
        config.system.charges = 0
        config.system.multiplicity = 1
        config.system.nstate = 2
        config.system.lattice_vector = np.eye(3).tolist()
        config.system.cell = [1.0, 1.0, 1.0, 90.0, 90.0, 90.0]
        config.system.volume = 1.0
        config.system.pbc = [1, 1, 1]
        config.system.image = [[0, 0, 0]]
        config.system.nac_pair_map = [[0, 1]]
        state = PyRAIState(runtime=RuntimeState(total_steps=5))
        state.pmd = config
        gradient = np.zeros((2, 1, 3))
        gradient[0, 0, 1] = 1.0
        gradient[1, 0, 0] = 0.2
        gradient[1, 0, 1] = 1.0
        state.set_result({
            'energy': [0.0, 0.02], 'gradient': gradient,
            'stress_tensor': np.array([np.zeros((3, 3)),
                                       np.diag([0.3, 0.0, 0.0])]),
            'nac': np.array([[[0.0, 0.1, 0.0]]])})
        optimizer = MECIOptimizer(active_state=0, active_state_j=1,
                                  cell_variables=True, cross_search='sqp',
                                  use_nac=True, trust_radius=0.1)
        obs = optimizer.observe_evaluation(state, 1)
        self.assertEqual(obs.directions, ('gap', 'coupling'))
        self.assertEqual(obs.rank, 2)
        self.assertTrue(np.allclose(obs.active_coupling[3:], 0.0))
        self.assertGreater(np.linalg.norm(obs.active_gap[3:]), 0.0)
        before = np.asarray(state.pmd.system.lattice_vector, dtype=float).copy()
        optimizer.compute_next_geometry(state)
        after = np.asarray(state.pmd.system.lattice_vector, dtype=float)
        self.assertFalse(np.allclose(before, after))

    def test_variable_cell_crossing_schema_accepts_supported_stages(self):
        from pyrai3md.schema.config import Optimize
        Optimize(opt_method='mecp', opt_cross_search='sqp',
                 optimize_cell=True)
        Optimize(opt_method='meci', opt_cross_search='baeka',
                 optimize_cell=True)
        Optimize(opt_method='meci', opt_cross_search='ubp',
                 optimize_cell=True)
        Optimize(opt_method='meci', opt_cross_search='sqp',
                 opt_use_nac=True, optimize_cell=True)


if __name__ == '__main__':
    unittest.main()
