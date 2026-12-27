"""
======================================================================
This module provides the MECIOptimizer for geometry optimization towards
a minimum energy conical intersection (MECI), and the crossing machinery
`MECPOptimizer` is built on.

Two surfaces meet where their average energy is as low as it can be and
their difference has closed. The optimizer therefore steps on the gradient
of one objective built out of both: the average gradient, with the
branching plane taken out of it, plus the gradient of the gap's own square.
Inside that plane the average gradient is deliberately not followed, because
it is the two surfaces' difference that has to be answered there.

The plane is spanned by the gradient difference and the derivative coupling,
which is what makes a conical intersection conical: with only the difference
available the search still walks the gap down, but it has no second direction
to keep the two surfaces apart in energy and degenerate in the same place, so
the run prints how many directions it actually had rather than claiming two.

The objective's energy is the average of the two surfaces, so the history,
the BFGS updates and the step rejection all read one number; the gap is
judged separately against `opt_gap` (default 1e-5 Hartree), its own
threshold rather than the `opt_energy` energy-change criterion.

Oct 10 2026
By Jingbai Li

Hoffmann Institute of Advanced Materials
Shenzhen Polytechnic University
======================================================================
"""

import copy

import numpy as np

from ...utilities.lattice import (CELL_COMPONENT_SLOTS,
                                  stress_to_cell_force)
from .crossing import (CrossingAction, CrossingObservation,
                       CrossingStageFailure, GeometrySnapshot, at_sigma,
                       baeka_parts, baeka_update, choose_stage,
                       damped_bfgs_update, recovery_plan, resize_with_reason,
                       scores, sqp_step, stalled as crossing_stalled, ubp)
from .minima import MinimaOptimizer

# The weight of the gap's square in the objective. The gap enters as
# 0.5 * GAP_MIXING * (E_j - E_i)^2, so its gradient is GAP_MIXING * gap along
# the gap direction; with gap in Hartree and the gradient in Hartree per Bohr,
# a weight of 1.0 per Bohr puts the two halves of the objective on the same
# scale for a gap of the order of one Bohr's worth of motion.
GAP_MIXING = 1.0

# A direction this small is not a direction: a gradient difference that
# vanishes with the gap does so at the crossing itself, and a derivative
# coupling that is numerically zero carries no plane to span.
DIRECTION_FLOOR = 1.0e-12


def _layered_plan(state):
    """Whether this geometry's energy is assembled from more than one layer.

    Read off the plan itself rather than off a name: a single-center composite
    puts the real whole-system task and the model tasks in different layers, and
    it is that difference which decides who can be asked for a stress.
    """
    tasks = getattr(state, 'theory', None) or []
    return len({task.get('layer_id') for task in tasks}) > 1


class CrossingOptimizer(MinimaOptimizer):
    """Common machinery for a search that walks two surfaces together.

    Parameters
    ----------
    Uses the same options as `MinimaOptimizer`; the pair of surfaces comes
    from `active_state` and `active_state_j`.
    """

    # A crossing search climbs the gap term on purpose, and the average energy
    # may rise while it does: the minima rule would reject exactly the steps
    # that are working.
    reject_on_energy_rise = False
    # Whether a derivative coupling is part of the branching plane. Physics
    # answers this per pair: two states of the same spin are coupled by nuclear
    # motion, two of different spin are not, and a search that had no coupling
    # to use says so in its own report rows.
    uses_derivative_coupling = True
    # This is the family that reads the pair: the branching plane is spanned by
    # the two surfaces' energy difference and, when there is one, the coupling.
    uses_state_pair = True
    # The report row the gap criterion is read against, so the log can print
    # the threshold beside it.
    gap_report_key = 'Crossing Gap'
    crossing_method = 'meci'

    def __init__(self, *args, cross_search='projected',
                 cross_trust='residual', cross_recovery=True,
                 cross_switch=True, cross_window=8, cross_restarts=2,
                 cross_handoffs=2, cross_near=10.0, cross_warmup=3,
                 baeka_alpha=0.02, baeka_sigma=1.0, baeka_delta=0.025,
                 baeka_jumps='10,10,25,25,100,100,1000,1000,3000',
                 ubp_reseeds=2, sqp_rank_tol=1.0e-10, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_crossing = {}
        self.cross_search = str(cross_search or 'projected').strip().lower()
        self.cross_trust = str(cross_trust or 'residual').strip().lower()
        self.cross_recovery = bool(cross_recovery)
        self.cross_switch = bool(cross_switch)
        self.cross_window = int(cross_window)
        self.cross_restarts = int(cross_restarts)
        self.cross_handoffs = int(cross_handoffs)
        self.cross_near = float(cross_near)
        self.cross_warmup = int(cross_warmup)
        self.baeka_alpha = float(baeka_alpha)
        self.baeka_sigma = float(baeka_sigma)
        self.baeka_delta = float(baeka_delta)
        self.baeka_jumps = [float(item.strip())
                            for item in str(baeka_jumps).split(',')
                            if item.strip()]
        self.ubp_reseeds = int(ubp_reseeds)
        self.sqp_rank_tol = float(sqp_rank_tol)
        self.initial_trust_radius = float(self.trust_radius)
        # Evaluation-driven control is the new fixed-cell path. Legacy trust
        # and variable-cell runs keep the old MinimaOptimizer loop untouched.
        self.uses_evaluation_control = (
            not self.cell_variables and self.cross_trust == 'residual')
        self.stage = (None if self.cross_search == 'auto'
                      else self.cross_search)
        self.requested_search = self.cross_search
        self._current = None
        self._previous = None
        self._restore_snapshots = {}
        self._window = []
        self._recent_gaps = []
        self._best_gap = None
        self._stage_best = {}
        self._restart_count = 0
        self._handoff_count = 0
        self._visited = set()
        self._needs_baseline = True
        self._last_step = None
        self._incoming_step_norm = 0.0
        self._good_radius = None
        self._pending_action = None
        self._observed_unstepped = False
        self._stage_state = {}
        self._last_transition = 'initial'
        self._embedded = False

    # ---- Evaluation-driven crossing interface ----

    def _ensure_stage(self, state):
        if self.stage is not None:
            return
        embedded = self._is_embedded_state(state)
        self._embedded = embedded
        nac = bool(self.uses_derivative_coupling)
        self.stage = choose_stage(self.crossing_method, 'auto', embedded, nac)
        self._visited.add(self.stage)

    @staticmethod
    def _is_embedded_state(state):
        tasks = getattr(state, 'theory', None) or []
        layers = set()
        for task in tasks:
            if isinstance(task, dict):
                if task.get('layer_id') is not None:
                    layers.add(task.get('layer_id'))
                text = ' '.join(str(value) for value in task.values()).lower()
                if 'qmmm' in text or 'oniom' in text:
                    return True
        return len(layers) > 1

    def _geometry_snapshot(self, state):
        atoms = copy.deepcopy(getattr(state, 'atoms', None))
        coordinates = np.asarray(state.coordinates, dtype=np.float64).copy()
        updates = {}
        system = getattr(getattr(state, 'pmd', None), 'system', None)
        if system is not None:
            for name in ('lattice_vector', 'cell', 'volume', 'image', 'pbc'):
                if hasattr(system, name):
                    updates[name] = copy.deepcopy(getattr(system, name))
        return GeometrySnapshot(atoms=atoms, coordinates=coordinates,
                                updates=updates)

    def _active_projection(self, state, vector):
        plan = None
        if hasattr(state, 'constraint_plan'):
            try:
                plan = state.constraint_plan()
            except Exception:
                plan = None
        if plan is None or getattr(plan, 'is_empty', True):
            array = np.asarray(vector, dtype=np.float64).reshape(-1)
            return array.copy(), int(array.size), None
        from ..constraints import runtime as constraint_runtime
        split = constraint_runtime.constraint_split(state, vector)
        if split is None:
            array = np.asarray(vector, dtype=np.float64).reshape(-1)
            return array.copy(), int(array.size), None
        return (np.asarray(split['tangent'], dtype=np.float64).reshape(-1).copy(),
                int(split.get('mobile_components', np.asarray(vector).size)),
                split)

    def _build_observation(self, state, eval_id):
        energy_i, energy_j, gradient_i, gradient_j = self._extract_pair(state)
        if not np.isfinite([energy_i, energy_j]).all():
            raise ValueError('crossing evaluation has a nonfinite energy')
        if not (np.isfinite(gradient_i).all() and np.isfinite(gradient_j).all()):
            raise ValueError('crossing evaluation has a nonfinite gradient')
        gap = float(energy_j - energy_i)
        mean_energy = float(self._enthalpy(state, 0.5 * (energy_i + energy_j)))
        mean_gradient = 0.5 * (gradient_i + gradient_j)
        gap_direction = gradient_j - gradient_i
        coupling = (self._derivative_coupling(state)
                    if self.uses_derivative_coupling else None)
        if coupling is not None:
            coupling = np.asarray(coupling, dtype=np.float64).reshape(-1)
            if coupling.size != gap_direction.size:
                raise ValueError('crossing derivative coupling has the wrong shape')
            if not np.isfinite(coupling).all():
                raise ValueError('crossing evaluation has a nonfinite coupling')
        active_gradient, active_components, _split = self._active_projection(
            state, mean_gradient)
        active_gap, _count, _ = self._active_projection(state, gap_direction)
        active_coupling = (self._active_projection(state, coupling)[0]
                           if coupling is not None else None)
        drop_reasons = []
        candidate_rows = [('gap', active_gap)]
        if self.uses_derivative_coupling:
            if active_coupling is None:
                drop_reasons.append(('coupling', 'missing'))
            else:
                candidate_rows.append(('coupling', active_coupling))
        kept = []
        residual = active_gradient.copy()
        for name, row in candidate_rows:
            if not np.isfinite(row).all():
                drop_reasons.append((name, 'nonfinite'))
                continue
            norm = float(np.linalg.norm(row))
            if norm < DIRECTION_FLOOR:
                drop_reasons.append((name, 'zero'))
                continue
            orthogonal = row.copy()
            for _previous_name, previous_row, weight in kept:
                orthogonal = (orthogonal
                              - float(np.dot(orthogonal, previous_row)) / weight
                              * previous_row)
            norm2 = float(np.dot(orthogonal, orthogonal))
            if norm2 < DIRECTION_FLOOR * DIRECTION_FLOOR:
                drop_reasons.append((name, 'dependent'))
                continue
            residual = residual - float(np.dot(residual, orthogonal)) / norm2 * orthogonal
            kept.append((name, orthogonal, norm2))
        effective = residual.copy()
        gap_row = next((row for name, row, _weight in kept if name == 'gap'), None)
        if gap_row is not None:
            effective = effective + (GAP_MIXING * gap) * gap_row / float(np.linalg.norm(gap_row))
        seam_rms = float(np.sqrt(np.sum(residual * residual)
                                 / max(active_components, 1)))
        seam_max = float(np.max(np.abs(residual))) if residual.size else 0.0
        score_s, score_q = scores(gap, residual, self.gap_threshold,
                                  self.gradient_threshold,
                                  self.gradient_max_threshold,
                                  count=active_components)
        geometry = self._geometry_snapshot(state)
        return CrossingObservation(
            eval_id=int(eval_id), stage=self.stage,
            requested=self.requested_search, gap=gap,
            mean_energy=mean_energy, energies=(energy_i, energy_j),
            gradients=(gradient_i, gradient_j),
            mean_gradient=mean_gradient, gap_direction=gap_direction,
            coupling_direction=coupling, active_gradient=active_gradient,
            active_gap=active_gap, active_coupling=active_coupling,
            effective_gradient=effective, residual=residual,
            directions=tuple(name for name, _row, _w in kept),
            direction_rows=tuple(row for _name, row, _w in kept),
            drop_reasons=tuple(drop_reasons), rank=len(kept),
            gap_norm=float(np.linalg.norm(gap_direction)),
            coupling_norm=(float(np.linalg.norm(coupling))
                           if coupling is not None else None),
            seam_rms=seam_rms, seam_max=seam_max, S=score_s, Q=score_q,
            active_components=int(active_components), geometry=geometry,
            radius_before=float(self.trust_radius),
            radius_after=float(self.trust_radius),
            raw_parts={'m': active_gradient.copy(), 'd': active_gap.copy(),
                       'h': (None if active_coupling is None
                             else active_coupling.copy())})

    def _set_constraint_reading(self, state, gradient):
        self.constraint_split = None
        self._frozen_mask = None
        if not hasattr(state, 'constraint_plan'):
            return None
        plan = state.constraint_plan()
        if plan is None or plan.is_empty:
            return None
        from ..constraints import runtime as constraint_runtime
        from ..constraints import projection
        self.constraint_split = constraint_runtime.constraint_split(
            state, np.asarray(gradient, dtype=np.float64))
        natom = int(np.asarray(state.coordinates, dtype=np.float64)
                    .reshape(-1, 3).shape[0])
        self._frozen_mask = projection.build_fix_mask(plan, natom)
        return self.constraint_split

    def _resize_on_arrival(self, obs):
        previous = self._current
        last_step = self._last_step
        before = float(self.trust_radius)
        reason = 'baseline'
        if (self._needs_baseline or previous is None or last_step is None
                or last_step.get('eval_id') != previous.eval_id):
            self._needs_baseline = False
            reason = 'baseline'
        else:
            self.trust_radius, reason = resize_with_reason(
                self.trust_radius, previous.S, obs.S,
                float(last_step.get('step_norm', 0.0)),
                self.TRUST_RADIUS_MIN, self.TRUST_RADIUS_MAX)
        obs.radius_before = before
        obs.radius_after = float(self.trust_radius)
        obs.event = reason
        self._incoming_step_norm = (float(last_step.get('step_norm', 0.0))
                                    if (last_step is not None and previous is not None
                                        and last_step.get('eval_id') == previous.eval_id)
                                    else 0.0)

    def trace_record(self, action=None):
        """One JSON-serialisable record of the current evaluation."""
        obs = self._current
        if obs is None:
            return None
        event = action.event if action is not None else obs.event
        record = {
            'eval_id': obs.eval_id,
            'stage': obs.stage,
            'requested': obs.requested,
            'effective': self.stage,
            'event': event,
            'action': action.kind if action is not None else 'step',
            'reason': action.reason if action is not None else '',
            'gap': obs.gap,
            'rank': obs.rank,
            'directions': list(obs.directions),
            'drop_reasons': [list(item) for item in obs.drop_reasons],
            'seam_rms': obs.seam_rms,
            'seam_max': obs.seam_max,
            'S': obs.S,
            'Q': obs.Q,
            'radius_before': obs.radius_before,
            'radius_after': obs.radius_after,
            'step_norm': self._incoming_step_norm,
            'sigma': (self._stage_state.get('baeka', {}) or {}).get(
                'sigma', self.baeka_sigma),
            'restart_count': self._restart_count,
            'handoff_count': self._handoff_count,
            'best_eval_id': (self._best_gap or {}).get('eval_id'),
            'mean_energy': obs.mean_energy,
            'gap_norm': obs.gap_norm,
            'coupling_norm': obs.coupling_norm,
        }
        return record

    def best_observation(self):
        if not self._best_gap:
            return None
        return self._restore_snapshots.get(self._best_gap.get('eval_id'))

    def _record_observation(self, obs):
        rankable = bool(obs.raw_parts.get('rankable', True))
        current_gap = abs(obs.gap)
        if (self._best_gap is None
                or current_gap < self._best_gap['gap']
                or (current_gap == self._best_gap['gap']
                    and obs.Q < self._best_gap['Q'])):
            self._best_gap = {'eval_id': obs.eval_id, 'gap': current_gap,
                              'Q': obs.Q, 'mean_energy': obs.mean_energy}
            self._restore_snapshots[obs.eval_id] = obs
        if rankable:
            key = (obs.stage, obs.rank)
            best = self._stage_best.get(key)
            if (best is None or obs.Q < best['Q']
                    or (obs.Q == best['Q']
                        and obs.mean_energy < best['mean_energy'])):
                self._stage_best[key] = {
                    'eval_id': obs.eval_id, 'gap': current_gap, 'Q': obs.Q,
                    'mean_energy': obs.mean_energy}
                self._restore_snapshots[obs.eval_id] = obs
        self._window.append({
            'eval_id': obs.eval_id, 'Q': obs.Q, 'S': obs.S,
            'radius': obs.radius_after, 'step_norm': self._incoming_step_norm,
            'gap': obs.gap, 'stage': obs.stage, 'rank': obs.rank})
        self._recent_gaps.append(float(obs.gap))
        limit = max(2 * self.cross_window, 16)
        if len(self._recent_gaps) > limit:
            self._recent_gaps = self._recent_gaps[-limit:]
        if (self._previous is not None and obs.S < self._previous.S
                and self._last_step is not None
                and self._last_step.get('eval_id') == self._previous.eval_id
                and self._last_step.get('touched')):
            self._good_radius = self._last_step.get('radius')
        self._restore_snapshots[obs.eval_id] = obs

    def observe_evaluation(self, state, evaluation_id, final=False):
        """Ingest one valid electronic evaluation exactly once."""
        cached = self._restore_snapshots.get(int(evaluation_id))
        if cached is not None:
            return cached
        if self._current is not None and self._current.eval_id == int(evaluation_id):
            return self._current
        self._ensure_stage(state)
        obs = self._build_observation(state, evaluation_id)
        split = self._set_constraint_reading(state, obs.effective_gradient)
        obs.raw_parts['constraint_split'] = split
        self._resize_on_arrival(obs)
        coordinates = np.asarray(state.coordinates, dtype=np.float64).reshape(-1)
        coordinates = coordinates * self.coord_to_bohr
        step_gradient = self._step_gradient(obs.effective_gradient)
        self._update_history(obs.mean_energy, step_gradient, coordinates)
        baseline = obs.event == 'baseline'
        previous = self._current
        obs.raw_parts['is_baseline'] = baseline
        obs.raw_parts['step_gradient'] = step_gradient.copy()
        obs.raw_parts['delta_e_valid'] = bool(previous is not None and not baseline)
        if previous is not None and not baseline:
            obs.raw_parts['delta_e'] = float(obs.mean_energy - previous.mean_energy)
        else:
            obs.raw_parts['delta_e'] = 0.0
        obs.raw_parts['disp_valid'] = bool(not baseline
                                           and self.last_displacement is not None)
        self._prepare_stage_observation(obs, previous, baseline, final=final)
        self._record_observation(obs)
        self._previous = previous
        self._current = obs
        self._observed_unstepped = True
        self._pending_action = None
        self.last_crossing = {
            'gap': obs.gap, 'mean_energy': obs.mean_energy,
            'directions': list(obs.directions), 'gap_norm': obs.gap_norm,
            'coupling_norm': obs.coupling_norm, 'rank': obs.rank,
            'drop_reasons': list(obs.drop_reasons),
            'seam_rms': obs.seam_rms, 'seam_max': obs.seam_max,
            'S': obs.S, 'Q': obs.Q, 'stage': obs.stage,
            'eval_id': obs.eval_id, 'radius_before': obs.radius_before,
            'radius_after': obs.radius_after, 'event': obs.event,
            'restart_count': self._restart_count,
            'handoff_count': self._handoff_count,
            'best_eval_id': (self._best_gap or {}).get('eval_id'),
        }
        return obs

    def next_action(self):
        if self._pending_action is not None:
            return self._pending_action
        if self._current is None or not self.uses_evaluation_control:
            return CrossingAction('step')
        obs = self._current
        if self.cross_search == 'auto':
            event = None
            if self.uses_derivative_coupling and self.stage == 'projected':
                count = int((self._stage_state.get('projected', {}) or {})
                            .get('full_rank_near', 0))
                if count >= self.cross_warmup and obs.rank >= 2:
                    event = 'ready'
            if obs.raw_parts.get('baeka_exhausted'):
                event = 'exhausted'
            if obs.raw_parts.get('ubp_degenerate'):
                event = 'rank_loss'
            if obs.raw_parts.get('sqp_failed'):
                event = 'solver_failed'
            if event is not None:
                left = self.cross_handoffs - self._handoff_count
                target = choose_stage(
                    self.crossing_method, 'auto', self._embedded,
                    bool(self.uses_derivative_coupling), current=self.stage,
                    event=event, visited=tuple(self._visited),
                    switch=self.cross_switch, left=left)
                if target != self.stage:
                    self._handoff_count += 1
                    action = CrossingAction('switch', event=event,
                                            reason='crossing handoff',
                                            stage=target)
                    self._pending_action = action
                    return action
        if obs.raw_parts.get('baeka_exhausted'):
            action = CrossingAction('stall', event='exhausted',
                                    reason='BaekA jump table exhausted')
            self._pending_action = action
            return action
        if obs.raw_parts.get('ubp_degenerate'):
            action = CrossingAction('stall', event='rank_loss',
                                    reason='UBP branching direction is degenerate')
            self._pending_action = action
            return action
        if obs.raw_parts.get('sqp_failed'):
            action = CrossingAction('stall', event='solver_failed',
                                    reason='SQP step could not be formed')
            self._pending_action = action
            return action
        q = [entry['Q'] for entry in self._window]
        radii = [entry['radius'] for entry in self._window]
        steps = [entry['step_norm'] for entry in self._window]
        plateau = crossing_stalled(q, radii, steps, self.cross_window,
                                   self.TRUST_RADIUS_MIN)
        best_q = self._stage_best.get((obs.stage, obs.rank))
        reason, target, radius = recovery_plan(
            self._recent_gaps, self._best_gap, best_q, plateau,
            self._restart_count, self.initial_trust_radius,
            self._good_radius, self.cross_recovery, self.cross_restarts,
            self.gap_threshold, self.cross_near,
            self.TRUST_RADIUS_MIN, self.TRUST_RADIUS_MAX)
        if reason == 'continue':
            action = CrossingAction('step')
        elif reason == 'stalled' or target is None:
            action = CrossingAction('stall', event='stalled',
                                    reason=reason or 'no restore target')
        elif int(target) == int(obs.eval_id):
            action = CrossingAction('stall', event='stalled',
                                    reason='best crossing point is current')
        else:
            next_stage = None
            if (self.cross_search == 'auto' and self.cross_switch
                    and self._handoff_count < self.cross_handoffs):
                switch_event = ('reopened' if reason == 'reopened'
                                else ('repeated_stall'
                                      if self._restart_count > 0 else None))
                if switch_event is not None:
                    candidate = choose_stage(
                        self.crossing_method, 'auto', self._embedded,
                        bool(self.uses_derivative_coupling), current=self.stage,
                        event=switch_event, visited=tuple(self._visited),
                        switch=self.cross_switch,
                        left=self.cross_handoffs - self._handoff_count)
                    if candidate != self.stage:
                        next_stage = candidate
                        self._handoff_count += 1
            self._restart_count += 1
            action = CrossingAction('restore', event=reason,
                                    target_eval_id=int(target),
                                    radius=float(radius), stage=next_stage)
        self._pending_action = action
        return action

    def mark_stage_failure(self, event='solver_failed'):
        self._pending_action = None
        if self._current is not None:
            self._current.raw_parts['sqp_failed'] = True
            self._current.raw_parts['stage_failure'] = event
        return self

    def switch_stage(self, stage, event=''):
        if stage is None or stage == self.stage:
            return
        old = self.stage
        self._visited.add(old)
        self._visited.add(stage)
        self.stage = str(stage)
        self._stage_state[self.stage] = {}
        self.history = {'energies': [], 'gradients': [],
                        'displacements': [], 'coordinates': []}
        self._inv_hessian = None
        self._hessian = None
        self.last_displacement = None
        self.step_base = (None, None, None, None)
        self._last_step = None
        self._window.clear()
        self._recent_gaps.clear()
        self._needs_baseline = True
        self._last_transition = 'switch:' + self.stage + ':' + str(event)
        obs = self._current
        if obs is not None:
            obs.stage = self.stage
            obs.raw_parts['is_baseline'] = True
            obs.raw_parts['delta_e_valid'] = False
            obs.raw_parts['disp_valid'] = False
            obs.raw_parts['delta_e'] = 0.0
            self._prepare_stage_observation(obs, None, True)
            coordinates = (np.asarray(obs.geometry.coordinates,
                                      dtype=np.float64).reshape(-1)
                           * self.coord_to_bohr)
            self._update_history(
                obs.mean_energy,
                self._step_gradient(obs.effective_gradient), coordinates)
            self._record_observation(obs)
        self._pending_action = None
        return self

    def restore_evaluation(self, state, evaluation_id):
        obs = self._restore_snapshots.get(int(evaluation_id))
        if obs is None:
            raise ValueError('crossing restore target %r was not observed'
                             % (evaluation_id,))
        updates = {'coordinates': np.asarray(obs.geometry.coordinates,
                                             dtype=np.float64).tolist()}
        updates.update(copy.deepcopy(obs.geometry.updates))
        state.update_system(updates)
        self.history = {'energies': [], 'gradients': [],
                        'displacements': [], 'coordinates': []}
        self._inv_hessian = None
        self._hessian = None
        self.last_displacement = None
        self.step_base = (None, None, None, None)
        self._last_step = None
        self._current = None
        self._previous = None
        self._window.clear()
        self._recent_gaps.clear()
        self._needs_baseline = True
        self._observed_unstepped = False
        self._pending_action = None
        self._last_transition = 'restore:' + str(evaluation_id)
        data = self._stage_state.setdefault(self.stage, {})
        if self.stage == 'ubp':
            data.clear()
        elif self.stage == 'sqp':
            data.clear()
        elif self.stage == 'baeka':
            for key in ('last_action', 'jump', 'exhausted'):
                data.pop(key, None)
        return state

    def _take_bfgs_step(self, state, observation, model_gradient):
        gradient = self._step_gradient(np.asarray(model_gradient,
                                                  dtype=np.float64).reshape(-1))
        if self.history['gradients']:
            self.history['gradients'][-1] = gradient.copy()
        displacement = self._compute_step(gradient)
        coords_2d = np.asarray(state.coordinates, dtype=np.float64)
        coords_bohr = coords_2d.reshape(-1) * self.coord_to_bohr
        displacement = self.apply_constraint(state, displacement)
        displacement = self._apply_trust_radius(displacement)
        self.last_displacement = displacement.copy()
        if self.history['displacements']:
            self.history['displacements'][-1] = displacement.copy()
        else:
            self.history['displacements'].append(displacement.copy())
        image = getattr(getattr(state, 'pmd', None), 'system', None)
        image = getattr(image, 'image', None) if image is not None else None
        self.step_base = (coords_bohr[:coords_2d.size].copy(), coords_2d.copy(),
                          None, copy.deepcopy(image))
        self._apply_step(state, coords_bohr[:coords_2d.size], coords_2d,
                         None, displacement, image=copy.deepcopy(image))
        norm = float(np.linalg.norm(displacement))
        self._last_step = {
            'eval_id': observation.eval_id,
            'radius': float(self.trust_radius),
            'step_norm': norm,
            'touched': bool(norm >= 0.99 * self.trust_radius),
        }
        self.iteration += 1
        self._observed_unstepped = False
        self._pending_action = None
        return state

    def compute_next_geometry(self, state):
        if self._current is None:
            raise ValueError('%s has no observed evaluation to step from'
                             % type(self).__name__)
        observation = self._current
        self._stage_seed(observation)
        if self.stage == 'projected':
            return self._take_bfgs_step(state, observation,
                                        observation.effective_gradient)
        if self.stage == 'baeka':
            model = self._baeka_gradient(observation)
            return self._take_bfgs_step(state, observation, model)
        if self.stage == 'ubp':
            model = self._ubp_gradient(observation)
            return self._take_bfgs_step(state, observation, model)
        if self.stage == 'sqp':
            return self._take_sqp_step(state, observation)
        raise ValueError('unknown crossing stage %r' % self.stage)

    def _stage_seed(self, observation):
        self._stage_state.setdefault(self.stage, {})

    def _prepare_stage_observation(self, obs, previous, baseline, final=False):
        if final:
            return
        if self.stage == 'baeka':
            self._prepare_baeka(obs, previous, baseline)
        elif self.stage == 'ubp':
            self._prepare_ubp(obs, previous, baseline)
        if (self.cross_search == 'auto' and self.stage == 'projected'
                and self.crossing_method == 'meci'
                and self.uses_derivative_coupling):
            data = self._stage_state.setdefault('projected', {})
            near = abs(obs.gap) <= self.cross_near * self.gap_threshold
            if (obs.rank >= 2 and near
                    and obs.raw_parts.get('rankable', True)):
                data['full_rank_near'] = int(data.get('full_rank_near', 0)) + 1
            else:
                data['full_rank_near'] = 0

    def _prepare_baeka(self, obs, previous, baseline):
        data = self._stage_state.setdefault('baeka', {})
        data.setdefault('sigma', float(self.baeka_sigma))
        data.setdefault('index', 0)
        sigma = float(data['sigma'])
        obs.raw_parts['baeka_sigma_step'] = sigma
        if previous is None or baseline:
            return
        prev_parts = baeka_parts(previous.mean_energy,
                                 previous.raw_parts['m'], previous.gap,
                                 previous.raw_parts['d'], self.baeka_alpha)
        cur_parts = baeka_parts(obs.mean_energy, obs.raw_parts['m'], obs.gap,
                                obs.raw_parts['d'], self.baeka_alpha)
        action, new_sigma, new_index = baeka_update(
            prev_parts, cur_parts, obs.gap, obs.raw_parts['d'], sigma,
            self.baeka_jumps, int(data['index']), self.energy_threshold,
            self.gradient_threshold, self.gap_threshold, self.baeka_delta)
        obs.raw_parts['baeka_action'] = action
        data['last_action'] = action
        if action == 'step':
            data['sigma'] = float(new_sigma)
            data['index'] = int(new_index)
            obs.raw_parts['baeka_sigma_step'] = sigma
        elif action == 'jump':
            data['sigma'] = float(new_sigma)
            data['index'] = int(new_index)
            obs.raw_parts['baeka_sigma_step'] = float(new_sigma)
            obs.raw_parts['baeka_jump'] = True
        elif action == 'candidate':
            obs.raw_parts['baeka_sigma_step'] = sigma
        else:
            obs.raw_parts['baeka_exhausted'] = True

    def _prepare_ubp(self, obs, previous, baseline):
        data = self._stage_state.setdefault('ubp', {})
        gap_vector = np.asarray(obs.raw_parts['d'], dtype=np.float64)
        gap_norm = float(np.linalg.norm(gap_vector))
        try:
            gradient, basis, flag = ubp(
                obs.raw_parts['m'], obs.raw_parts['d'], obs.gap,
                old=data.get('basis'))
        except ValueError:
            gradient, basis, flag = None, None, 'degenerate'
        if flag == 'degenerate':
            data['basis'] = None
            data['last_flag'] = 'degenerate'
            data['degenerate_count'] = int(data.get('degenerate_count', 0)) + 1
            if (gap_norm <= 1e-12 or abs(obs.gap) <= self.gap_threshold
                    or data['degenerate_count'] > self.ubp_reseeds):
                obs.raw_parts['ubp_degenerate'] = True
                obs.raw_parts['rankable'] = False
                return
            obs.raw_parts['ubp_temporary'] = True
            obs.raw_parts['rankable'] = False
            obs.raw_parts['ubp_gradient'] = (2.0 * obs.gap * gap_vector
                                             / (gap_norm * gap_norm))
            return
        data['degenerate_count'] = 0
        if flag == 'seed':
            if not data.get('initialized'):
                data['initialized'] = True
                data['seed_count'] = 0
            else:
                count += 1
                if count > self.ubp_reseeds:
                    data['basis'] = None
                    data['last_flag'] = 'degenerate'
                    obs.raw_parts['ubp_degenerate'] = True
                    obs.raw_parts['rankable'] = False
                    return
                data['seed_count'] = count
            obs.raw_parts['rankable'] = False
        else:
            data['initialized'] = True
            data['seed_count'] = 0
        data['basis'] = basis
        data['last_flag'] = flag
        obs.raw_parts['ubp_flag'] = flag
        obs.raw_parts['ubp_gradient'] = gradient

    def _baeka_gradient(self, observation):
        data = self._stage_state.setdefault('baeka', {})
        sigma = float(observation.raw_parts.get(
            'baeka_sigma_step', data.get('sigma', self.baeka_sigma)))
        parts = baeka_parts(observation.mean_energy,
                            observation.raw_parts['m'], observation.gap,
                            observation.raw_parts['d'], self.baeka_alpha)
        model = at_sigma(parts, sigma)[1]
        previous = self._previous
        if (previous is not None
                and len(self.history['gradients']) >= 2
                and not observation.raw_parts.get('is_baseline', True)):
            prev_parts = baeka_parts(previous.mean_energy,
                                     previous.raw_parts['m'], previous.gap,
                                     previous.raw_parts['d'], self.baeka_alpha)
            self.history['gradients'][-2] = at_sigma(prev_parts, sigma)[1]
        if observation.raw_parts.get('baeka_jump'):
            self._inv_hessian = None
            self._hessian = None
        self.history['gradients'][-1] = np.asarray(model, dtype=np.float64).copy()
        self.last_crossing.update({'stage': 'baeka', 'sigma': sigma})
        return model

    def _ubp_gradient(self, observation):
        data = self._stage_state.setdefault('ubp', {})
        if observation.raw_parts.get('ubp_degenerate'):
            raise CrossingStageFailure('UBP branching direction is degenerate')
        model = observation.raw_parts.get('ubp_gradient')
        if model is None:
            raise CrossingStageFailure('UBP has no branching-plane estimate')
        self.history['gradients'][-1] = np.asarray(model, dtype=np.float64).copy()
        self.last_crossing.update({
            'stage': 'ubp',
            'ubp_flag': ('temporary' if observation.raw_parts.get('ubp_temporary')
                         else observation.raw_parts.get('ubp_flag'))})
        return model

    def _take_sqp_step(self, state, observation):
        data = self._stage_state.setdefault('sqp', {})
        n = observation.active_gradient.size
        B = data.get('hessian')
        if B is None or B.shape != (n, n):
            B = np.eye(n)
        h = (observation.raw_parts.get('h')
             if self.uses_derivative_coupling else None)
        if h is None and self.uses_derivative_coupling:
            raise CrossingStageFailure(
                'SQP needs the derivative coupling direction')
        columns = [observation.active_gap]
        if h is not None:
            columns.append(h)
        A = np.column_stack(columns)
        coords = (np.asarray(state.coordinates, dtype=np.float64).reshape(-1)
                  * self.coord_to_bohr)
        previous = data.get('last_point')
        if (previous is not None and not observation.raw_parts.get('is_baseline', True)
                and previous.get('coords') is not None
                and previous['coords'].size == coords.size):
            lam_prev = np.asarray(previous['lambda'], dtype=np.float64)
            A_prev = previous['A']
            gradient_prev = previous['m'] + A_prev @ lam_prev
            gradient_cur = observation.active_gradient + A @ lam_prev
            step_vec = coords - previous['coords']
            B, updated = damped_bfgs_update(
                B, step_vec, gradient_cur - gradient_prev)
            data['last_update'] = bool(updated)
        try:
            step, multipliers, fraction = sqp_step(
                B, observation.active_gradient, observation.active_gap,
                observation.gap, self.trust_radius, h=h,
                rtol=self.sqp_rank_tol)
        except Exception as first:
            B = np.eye(n)
            try:
                step, multipliers, fraction = sqp_step(
                    B, observation.active_gradient, observation.active_gap,
                    observation.gap, self.trust_radius, h=h,
                    rtol=self.sqp_rank_tol)
            except Exception:
                raise CrossingStageFailure(
                    'SQP linear solve failed: %s' % first)
        data['hessian'] = B
        data['multipliers'] = multipliers
        data['last_point'] = {
            'coords': coords.copy(), 'm': observation.active_gradient.copy(),
            'A': A.copy(), 'lambda': np.asarray(multipliers).copy()}
        self.last_crossing.update({'stage': 'sqp', 'sqp_fraction': fraction})
        return self._apply_plain_step(state, observation, step)

    def _apply_plain_step(self, state, observation, displacement):
        coords_2d = np.asarray(state.coordinates, dtype=np.float64)
        coords_bohr = coords_2d.reshape(-1) * self.coord_to_bohr
        displacement = self.apply_constraint(state, displacement)
        displacement = self._apply_trust_radius(displacement)
        self.last_displacement = displacement.copy()
        if self.history['displacements']:
            self.history['displacements'][-1] = displacement.copy()
        image = getattr(getattr(state, 'pmd', None), 'system', None)
        image = getattr(image, 'image', None) if image is not None else None
        self._apply_step(state, coords_bohr[:coords_2d.size], coords_2d,
                         None, displacement, image=copy.deepcopy(image))
        norm = float(np.linalg.norm(displacement))
        self._last_step = {'eval_id': observation.eval_id,
                           'radius': float(self.trust_radius),
                           'step_norm': norm,
                           'touched': bool(norm >= 0.99 * self.trust_radius)}
        self.iteration += 1
        self._observed_unstepped = False
        self._pending_action = None
        return state

    def run(self, state):
        if not self.uses_evaluation_control:
            return super().run(state)
        if not self._observed_unstepped or self._current is None:
            next_id = 1 if self._current is None else self._current.eval_id + 1
            self.observe_evaluation(state, next_id)
        action = self.next_action()
        if action.kind == 'restore':
            return state
        if action.kind == 'stall':
            return state
        return self.compute_next_geometry(state)

    def convergence(self, state):
        if not self.uses_evaluation_control or self._current is None:
            return super().convergence(state)
        observation = self._current
        if observation.raw_parts.get('rankable', True) is False:
            return False, self._empty_report()
        disp = (self.last_displacement if self.last_displacement is not None
                else np.zeros(np.asarray(state.coordinates).size))
        atom_disp = np.asarray(disp, dtype=np.float64).reshape(-1)
        split = self.constraint_split
        mobile = (int(split.get('mobile_components', atom_disp.size))
                  if split is not None else int(atom_disp.size))
        disp_rms = float(np.sqrt(np.sum(atom_disp * atom_disp) / max(mobile, 1)))
        disp_max = float(np.max(np.abs(atom_disp))) if atom_disp.size else 0.0
        delta_e = float(observation.raw_parts.get('delta_e', 0.0))
        report = {
            'Iteration': self.iteration,
            'Energy': float(observation.mean_energy),
            'Delta E': delta_e,
            'Gradient RMS': observation.seam_rms,
            'Gradient Max': observation.seam_max,
            'Displacement RMS': disp_rms,
            'Displacement Max': disp_max,
            'Trust Radius': self.trust_radius,
        }
        if split is not None:
            report['Constraint'] = split
        gap_ok = self._extra_criteria(report)
        valid_baseline = not observation.raw_parts.get('is_baseline', True)
        converged = bool(
            valid_baseline
            and observation.raw_parts.get('delta_e_valid', False)
            and observation.raw_parts.get('disp_valid', False)
            and abs(delta_e) < self.energy_threshold
            and observation.seam_rms < self.gradient_threshold
            and observation.seam_max < self.gradient_max_threshold
            and disp_rms < self.displacement_threshold
            and disp_max < self.displacement_max_threshold
            and gap_ok)
        return converged, report

    def _cell_stress(self, state):
        """The mean of the two surfaces' conjugates (the base cell force).

        The crossing objective's lattice half has two parts: this mean, and the
        gap term's own derivative, which `_cell_gap_conjugate` adds beside it in
        `_cell_gradient`. This method therefore does not include the gap
        derivative - not because it is unavailable, but because it is a separate
        producer call that needs both state-resolved tensors. For a
        non-degenerate spectrum the CP2K numerical-strain route supplies those
        pages, `_cell_gap_conjugate` adds `V (sigma_j - sigma_i)^T B^-T` scaled
        by `GAP_MIXING * gap`, and `Cell Gap Term` reports its norm (round 20:
        0.01705835 on both carriers). At a degenerate central spectrum that
        route refuses to track the states. The exact intersection is not a
        target of this optimizer: at the degeneracy the roots swap, only the
        gap-space gradient and stress vanish, and the individual surfaces are
        neither smooth nor local minima - they cannot serve as convergence
        criteria - while TDDFT itself carries error at the crossing. The method
        therefore stops at an approximate structure near the crossing, and the
        gap derivative is not claimed there.

        Reading the active state's tensor twice is not a fallback here: it would
        put the box and the atoms on two different objectives inside one
        generalized vector. A run whose backend answers with a single whole-system
        tensor is refused by name and told which shape would serve it.
        """
        if _layered_plan(state):
            # Ruled 2026-10-17: in a single-center composite the two surfaces are
            # the centre's business and the box is the outer layer's. The whole
            # system's stress is then the lattice derivative of the objective as
            # far as this plan can know it - the model layers that would carry a
            # surface-by-surface answer are non-periodic by construction (a
            # centre is a region, and only the real layer holds the cell), so
            # asking them for `sigma_j - sigma_i` would be asking a question the
            # plan has no producer for. The gap row says so by name rather than
            # leaving a NaN to be read either way.
            whole = state.active_stress()
            if whole is None:
                raise ValueError(
                    "optimize_cell with a crossing search over a single-center "
                    "composite needs the whole-system stress of the layer that "
                    "carries the cell, and this evaluation reports none. Drop "
                    "optimize_cell, or make the outermost layer a program that "
                    "answers with a stress")
            self.last_crossing['cell_gap_source'] = (
                'none: box carried by the outer layer')
            self.last_crossing['cell_gap_norm'] = 0.0
            return 0.5 * (np.asarray(whole, dtype=np.float64)
                          + np.asarray(whole, dtype=np.float64))
        first = state.state_stress(self.active_state)
        second = state.state_stress(self.active_state_j)
        if first is None or second is None:
            raise ValueError(
                "optimize_cell with a crossing search needs the stress of both "
                "surfaces and this evaluation carries %s: the cell force is the "
                "conjugate of a lattice entry on the energy being minimized, and "
                "this objective is the average of two surfaces. A backend answers "
                "with a state-resolved (nstate, 3, 3) stress tensor; a single "
                "(3, 3) whole-system reading says what the box is under, not which "
                "surface put it there. Drop optimize_cell, or run the crossing in a "
                "fixed cell" % ('no tensor' if first is None and second is None
                                else 'only one state\'s tensor'))
        return 0.5 * (np.asarray(first, dtype=np.float64)
                      + np.asarray(second, dtype=np.float64))

    def _cell_gap_conjugate(self, state, lattice_bohr):
        """The gap's lattice derivative, in the six relaxed components.

        `d(gap)/dB = V (sigma_j - sigma_i)^T B^-T`, the same conjugate the mean is
        stepped on and the same call the atomic half makes on the gradient
        difference. It is added to the cell force the way the gap's slope is added
        to the atomic one: as `GAP_MIXING * gap` along the unit derivative, so the
        term that vanishes at the crossing is the same size on both halves of one
        step. `Cell Gap Term` reports its norm, which is the number a reader needs
        to tell a closed gap from a missing producer.
        """
        crossing = self.last_crossing
        if str(crossing.get('cell_gap_source') or '').startswith('none'):
            # A composite's box is stepped on the outer layer's stress, so this
            # term is zero by the shape of the plan, not by a missing producer.
            return np.zeros(len(CELL_COMPONENT_SLOTS))
        gap = crossing.get('gap')
        if gap is None:
            return None
        if 'cell_gap_source' not in crossing:
            crossing['cell_gap_source'] = 'state-resolved stress'
        if self.active_state == self.active_state_j:
            # One surface named, so the difference of its tensor with itself would
            # come back as an exact zero: the honest reading is that this run has
            # no gap derivative to report, which is what the NaN row says.
            return None
        first = state.state_stress(self.active_state)
        second = state.state_stress(self.active_state_j)
        if first is None or second is None:
            return None
        difference = (np.asarray(second, dtype=np.float64)
                      - np.asarray(first, dtype=np.float64))
        row = stress_to_cell_force(difference, lattice_bohr).reshape(-1)
        row = row[list(CELL_COMPONENT_SLOTS)]
        norm = float(np.linalg.norm(row))
        self.last_crossing['cell_gap_norm'] = norm
        if norm < DIRECTION_FLOOR:
            return np.zeros_like(row)
        return (GAP_MIXING * float(gap)) * row / norm

    # ---- Objective ----

    def _objective(self, state, result):
        """The average surface and the gradient of the crossing objective.

        Returns
        -------
        tuple
            (mean energy, effective gradient in Hartree per Bohr). The
            effective gradient is the average gradient with the branching plane
            removed, plus the gap's own slope. At the crossing the second term
            vanishes and the first is what a stationary point of the crossing
            condition asks to be zero.
        """
        energy_i, energy_j, gradient_i, gradient_j = self._extract_pair(state)
        gap = energy_j - energy_i
        # The two surfaces' average, on the same objective the gradient is
        # stepped on: under a pressure that is `+ pV` as well (`_enthalpy`), so
        # the rejection and the criteria read the function the box is moving in.
        mean = self._enthalpy(state, 0.5 * (energy_i + energy_j))
        mean_gradient = 0.5 * (gradient_i + gradient_j)
        difference = gradient_j - gradient_i

        directions = [('gap', difference)]
        coupling = (self._derivative_coupling(state)
                    if self.uses_derivative_coupling else None)
        if coupling is not None:
            directions.append(('coupling', coupling))

        gradient, kept = self._project_out(mean_gradient, directions)
        gap_row = next((row for name, row, _weight in kept if name == 'gap'),
                       None)
        if gap_row is not None:
            gradient = gradient + (
                GAP_MIXING * gap) * gap_row / float(np.linalg.norm(gap_row))
        self.last_crossing = {
            'gap': float(gap),
            'mean_energy': float(mean),
            'directions': [name for name, _row, _weight in kept],
            'gap_norm': float(np.linalg.norm(difference)),
            'coupling_norm': (float(np.linalg.norm(coupling))
                              if coupling is not None else None),
        }
        return mean, gradient

    @staticmethod
    def _project_out(gradient, directions):
        """Remove the branching-plane part of the average gradient.

        Gram-Schmidt over the declared directions, so a pair that has become
        parallel (the usual thing as the gap closes) contributes one direction
        and is reported as one.

        Returns
        -------
        tuple
            (remaining gradient, [(name, orthogonal row, squared norm)] for the
            directions that were actually kept).
        """
        vector = np.asarray(gradient, dtype=np.float64)
        kept = []
        for name, candidate in directions:
            row = np.asarray(candidate, dtype=np.float64)
            if float(np.linalg.norm(row)) < DIRECTION_FLOOR:
                continue
            for _previous_name, previous, weight in kept:
                row = row - float(np.dot(row, previous)) / weight * previous
            norm = float(np.dot(row, row))
            if norm < DIRECTION_FLOOR * DIRECTION_FLOOR:
                continue
            vector = vector - float(np.dot(vector, row)) / norm * row
            kept.append((name, row, norm))
        return vector, kept

    # ---- Criterion ----

    def status_method_columns(self):
        """The crossing's gap and plane readings, for `opt_status.txt`."""
        columns = list(super().status_method_columns())
        columns += ['cross_gap', 'branch_dirs', 'gap_norm', 'coupling_norm']
        return tuple(columns)

    def status_method_values(self, report):
        """Values matching the crossing columns, in the same order."""
        values = list(super().status_method_values(report))
        crossing = self.last_crossing or {}
        crossing_gap = report.get(self.gap_report_key)
        values.append(float('nan') if crossing_gap is None
                      else float(crossing_gap))
        directions = report.get('Branching Directions')
        values.append(float('nan') if directions is None
                      else float(directions))
        for key in ('gap_norm', 'coupling_norm'):
            value = crossing.get(key)
            values.append(float('nan') if value is None else float(value))
        return tuple(values)

    def method_details(self, report):
        """Log-only crossing readings the convergence table does not carry."""
        crossing = self.last_crossing or {}
        details = {}
        for label, key in (('Gap Norm', 'gap_norm'),
                           ('Coupling Norm', 'coupling_norm'),
                           ('Mean Energy', 'mean_energy')):
            value = crossing.get(key)
            details[label] = None if value is None else float(value)
        for label, key in (('Cross Rank', 'rank'),
                           ('Seam RMS', 'seam_rms'),
                           ('Seam Max', 'seam_max'),
                           ('Score S', 'S'), ('Score Q', 'Q'),
                           ('Radius Before', 'radius_before'),
                           ('Radius After', 'radius_after'),
                           ('Restarts', 'restart_count'),
                           ('Handoffs', 'handoff_count')):
            value = crossing.get(key)
            details[label] = None if value is None else float(value)
        for label, key in (('Cross Stage', 'stage'), ('Cross Event', 'event')):
            value = crossing.get(key)
            details[label] = None if value is None else str(value)
        return details

    def _extra_criteria(self, report):
        """Close the gap, and say what the plane was made of.

        The gap's target is `opt_gap` (default 1e-5 Hartree): a crossing
        search's two surfaces have to meet within their own tolerance, which
        is separate from the energy-change criterion `opt_energy`.
        """
        crossing = self.last_crossing
        gap = crossing.get('gap')
        report[self.gap_report_key] = (abs(float(gap))
                                       if gap is not None else 0.0)
        report['Branching Directions'] = float(
            len(crossing.get('directions') or ()))
        if self.cell_variables:
            # What the box was stepped on, in two numbers. The mean of the two
            # surfaces' stresses drives the step, and the gap's own lattice
            # derivative now rides beside it: this row reports that derivative's
            # norm, so a run that closed the gap can be told from a run whose
            # backend never answered with a state-resolved tensor (the second is
            # reported as missing, not as a zero).
            norm = crossing.get('cell_gap_norm')
            report['Cell Gap Term'] = (float(norm) if norm is not None
                                       else float('nan'))
            report['Cell Gap Term Source'] = crossing.get(
                'cell_gap_source', 'not measured this step')
        if gap is None:
            return False
        return abs(float(gap)) < self.gap_threshold


class MECIOptimizer(CrossingOptimizer):
    """Optimizer for minimum energy conical intersection search.

    Same-spin pair: the branching plane is spanned by the gradient difference
    and the derivative coupling, and both are used when the backend returns
    them. The coupling direction is opt-in per run through the constructor's
    `use_nac` switch (`optimize.use_nac`, default off in the input schema):
    with it off the search keeps only the gradient difference even when the
    result carries an `nac` array, so the user's choice is honoured at the
    objective as well as in planning.
    """

    uses_derivative_coupling = True

    def __init__(self, *args, use_nac=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.uses_derivative_coupling = bool(use_nac)
