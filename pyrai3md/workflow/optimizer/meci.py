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

from ...utilities.lattice import (CELL_COMPONENT_SLOTS, cell_volume,
                                  cell_force_to_stress, stress_to_cell_force)
from ...utilities.units import au_pressure_to_bar
from .crossing import (CrossingAction, CrossingObservation,
                       CrossingStageFailure, GeometrySnapshot,
                       LimitedMemoryBFGS, at_sigma, baeka_parts, baeka_update,
                       cart_split, choose_stage, damped_bfgs_update,
                       recovery_plan, resize_with_reason, scores, split_step,
                       sqp_step, stalled as crossing_stalled, ubp)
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
_SLOT_ROWS = (0, 1, 1, 2, 2, 2)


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
        self.uses_evaluation_control = (self.cross_trust == 'residual')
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
        self.normal_share = 0.5
        self._normal_share_choices = (0.5, 0.35, 0.25)
        self._normal_share_index = 0
        self._restart_tried = set()
        self.lbfgs_threshold = 300
        self.tangent_cap = None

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

    @staticmethod
    def _active_region_indices(state):
        tasks = getattr(state, 'theory', None) or []
        selected = set()
        for task in tasks:
            if not isinstance(task, dict):
                continue
            partition = task.get('partition_indices') or []
            if partition:
                selected.update(int(index) for index in partition)
        if not selected:
            for task in tasks:
                if not isinstance(task, dict):
                    continue
                layer = task.get('layer_id')
                if layer == 0 and int(task.get('contribution', 1) or 0) != 0:
                    for index in task.get('region_indices') or []:
                        selected.add(int(index))
        return sorted(index for index in selected if index >= 0)

    @staticmethod
    def _vector_region_stats(values, natom, indices):
        array = np.asarray(values, dtype=np.float64).reshape(-1)
        if array.size < 3 * natom:
            return None
        atoms = array[:3 * natom].reshape(natom, 3)
        active = sorted(set(int(index) for index in indices
                            if 0 <= int(index) < natom))
        mask = np.zeros(natom, dtype=bool)
        if active:
            mask[active] = True
        groups = {}
        if active:
            groups['qm'] = atoms[mask]
            groups['mm'] = atoms[~mask]
        groups['global'] = atoms
        result = {'qm_indices': active}
        for name, block in groups.items():
            if block.size:
                result[name + '_gradient_rms'] = float(
                    np.sqrt(np.sum(block * block) / block.size))
                result[name + '_gradient_max'] = float(np.max(np.abs(block)))
            else:
                result[name + '_gradient_rms'] = None
                result[name + '_gradient_max'] = None
        active_atoms = atoms[mask] if active else np.zeros((0, 3))
        if active_atoms.size:
            result['qm_atom_count'] = int(active_atoms.shape[0])
            result['mm_atom_count'] = int(natom - active_atoms.shape[0])
        else:
            result['qm_atom_count'] = 0
            result['mm_atom_count'] = int(natom)
        return result

    @staticmethod
    def _step_region_stats(observation, displacement):
        data = observation.raw_parts
        natom = int(data.get('natom', 0) or 0)
        if natom <= 0:
            return None
        array = np.asarray(displacement, dtype=np.float64).reshape(-1)
        if array.size < 3 * natom:
            return None
        atoms = array[:3 * natom].reshape(natom, 3)
        lengths = np.linalg.norm(atoms, axis=1)
        active = sorted(set(int(index)
                            for index in data.get('active_indices') or []
                            if 0 <= int(index) < natom))
        mask = np.zeros(natom, dtype=bool)
        if active:
            mask[active] = True
        result = {'qm_indices': active}
        for name, selected in (
                ('qm', mask if active else np.zeros(natom, dtype=bool)),
                ('mm', ~mask if active else np.ones(natom, dtype=bool)),
                ('global', np.ones(natom, dtype=bool))):
            values = lengths[selected]
            if values.size:
                result[name + '_step_rms'] = float(
                    np.sqrt(np.mean(values * values)))
                result[name + '_step_max'] = float(np.max(values))
                result[name + '_max_atom_displacement'] = float(
                    np.max(values))
            else:
                result[name + '_step_rms'] = None
                result[name + '_step_max'] = None
                result[name + '_max_atom_displacement'] = None
        return result

    def _bohr_coordinates(self, state):
        coordinates = (np.asarray(state.coordinates, dtype=np.float64)
                       .reshape(-1) * self.coord_to_bohr)
        if self.cell_variables:
            lattice = self._cell_lattice(state)
            components = lattice.reshape(-1)[list(CELL_COMPONENT_SLOTS)]
            coordinates = np.concatenate((coordinates, components))
        return coordinates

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
        array = np.asarray(vector, dtype=np.float64).reshape(-1)
        tail = None
        atomic_size = array.size
        coordinates = getattr(state, 'coordinates', None)
        if coordinates is not None:
            natom = int(np.asarray(coordinates).reshape(-1, 3).shape[0])
            atomic_size = 3 * natom
            if array.size > atomic_size:
                tail = array[atomic_size:].copy()
                array = array[:atomic_size].copy()
        plan = None
        if hasattr(state, 'constraint_plan'):
            try:
                plan = state.constraint_plan()
            except Exception:
                plan = None
        if plan is None or getattr(plan, 'is_empty', True):
            result = array.copy()
            count = int(array.size)
            if tail is not None:
                result = np.concatenate((result, tail))
                count += int(tail.size)
            return result, count, None
        from ..constraints import runtime as constraint_runtime
        split = constraint_runtime.constraint_split(state, array)
        if split is None:
            result = array.copy()
            count = int(array.size)
            if tail is not None:
                result = np.concatenate((result, tail))
                count += int(tail.size)
            return result, count, None
        result = np.asarray(split['tangent'], dtype=np.float64).reshape(-1).copy()
        count = int(split.get('mobile_components', array.size))
        if tail is not None:
            result = np.concatenate((result, tail))
            count += int(tail.size)
        return result, count, split

    @staticmethod
    def _cell_force_from_stress(stress, lattice_bohr, pressure_au=0.0):
        array = np.asarray(stress, dtype=np.float64)
        if array.shape != (3, 3):
            return None
        if pressure_au:
            array = array + pressure_au * np.eye(3)
        row = stress_to_cell_force(array, lattice_bohr).reshape(-1)
        return row[list(CELL_COMPONENT_SLOTS)].copy()

    def _cell_state_force(self, state, index, lattice_bohr):
        reader = getattr(state, 'state_stress', None)
        stress = reader(index) if callable(reader) else None
        if stress is None:
            return None
        return self._cell_force_from_stress(stress, lattice_bohr,
                                            self.pressure_au)

    def _cell_state_force_from_stress(self, stress, lattice_bohr):
        return self._cell_force_from_stress(stress, lattice_bohr,
                                            self.pressure_au)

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
        atomic_size = gradient_i.size
        cell_gap_source = 'state-resolved stress'
        if self.cell_variables:
            lattice_bohr = self._cell_lattice(state)
            force_i = self._cell_state_force(state, self.active_state,
                                             lattice_bohr)
            force_j = self._cell_state_force(state, self.active_state_j,
                                             lattice_bohr)
            if force_i is not None and force_j is not None:
                mean_gradient = np.concatenate((mean_gradient,
                                                0.5 * (force_i + force_j)))
                gap_direction = np.concatenate((gap_direction,
                                                force_j - force_i))
            elif _layered_plan(state) and state.active_stress() is not None:
                whole = self._cell_state_force_from_stress(
                    state.active_stress(), lattice_bohr)
                mean_gradient = np.concatenate((mean_gradient, whole))
                gap_direction = np.concatenate(
                    (gap_direction, np.zeros(len(CELL_COMPONENT_SLOTS))))
                cell_gap_source = 'none: box carried by outer layer'
            else:
                raise ValueError(
                    'variable-cell crossing needs state-resolved stress for '
                    'both surfaces')
        coupling = (self._derivative_coupling(state)
                    if self.uses_derivative_coupling else None)
        if coupling is not None:
            coupling = np.asarray(coupling, dtype=np.float64).reshape(-1)
            if coupling.size != atomic_size:
                raise ValueError('crossing derivative coupling has the wrong shape')
            if not np.isfinite(coupling).all():
                raise ValueError('crossing evaluation has a nonfinite coupling')
            if self.cell_variables:
                coupling = np.concatenate((coupling, np.zeros(
                    mean_gradient.size - atomic_size)))
        active_gradient, active_components, _split = self._active_projection(
            state, mean_gradient)
        active_gap, _count, _ = self._active_projection(state, gap_direction)
        active_coupling = (self._active_projection(state, coupling)[0]
                           if coupling is not None else None)
        geometry = self._geometry_snapshot(state)
        atomic_size = mean_gradient.size - (6 if self.cell_variables else 0)
        return CrossingObservation(
            eval_id=int(eval_id), stage=self.stage,
            requested=self.requested_search, gap=gap,
            mean_energy=mean_energy, energies=(energy_i, energy_j),
            gradients=(gradient_i, gradient_j),
            mean_gradient=mean_gradient, gap_direction=gap_direction,
            coupling_direction=coupling, active_gradient=active_gradient,
            active_gap=active_gap, active_coupling=active_coupling,
            effective_gradient=active_gradient.copy(),
            residual=active_gradient.copy(), directions=(), direction_rows=(),
            drop_reasons=(), rank=0,
            gap_norm=float(np.linalg.norm(gap_direction)),
            coupling_norm=(float(np.linalg.norm(coupling))
                           if coupling is not None else None),
            seam_rms=0.0, seam_max=0.0, S=0.0, Q=0.0,
            active_components=int(active_components), geometry=geometry,
            radius_before=float(self.trust_radius),
            radius_after=float(self.trust_radius),
            raw_parts={'m': active_gradient.copy(), 'd': active_gap.copy(),
                       'h': (None if active_coupling is None
                             else active_coupling.copy()),
                       'natom': int(atomic_size // 3),
                       'active_indices': self._active_region_indices(state),
                       'cell_gap_source': cell_gap_source})

    def _finalize_observation(self, obs):
        """Compute seam directions, residual, rank and scores once per point.

        The stage basis must already be prepared.  The independent
        single-direction monitor is kept beside the accepted direction set so
        an estimated UBP plane cannot hide a nonzero raw seam gradient.
        """
        candidate_rows = [('gap', obs.active_gap)]
        drop_reasons = []
        if self.uses_derivative_coupling:
            if obs.active_coupling is None:
                drop_reasons.append(('coupling', 'missing'))
            else:
                candidate_rows.append(('coupling', obs.active_coupling))
        extra = obs.raw_parts.pop('extra_directions', None)
        if extra:
            candidate_rows.extend(extra)

        def analysed(rows):
            kept = []
            residual = obs.active_gradient.copy()
            reasons = []
            for name, row in rows:
                array = np.asarray(row, dtype=np.float64)
                if not np.isfinite(array).all():
                    reasons.append((name, 'nonfinite'))
                    continue
                norm = float(np.linalg.norm(array))
                if norm < DIRECTION_FLOOR:
                    reasons.append((name, 'zero'))
                    continue
                orthogonal = array.copy()
                for _previous_name, previous_row, weight in kept:
                    orthogonal = (orthogonal
                                  - float(np.dot(orthogonal, previous_row))
                                  / weight * previous_row)
                norm2 = float(np.dot(orthogonal, orthogonal))
                if norm2 < DIRECTION_FLOOR * DIRECTION_FLOOR:
                    reasons.append((name, 'dependent'))
                    continue
                residual = (residual
                            - float(np.dot(residual, orthogonal)) / norm2
                            * orthogonal)
                kept.append((name, orthogonal, norm2))
            return kept, residual, reasons

        kept, residual, reasons = analysed(candidate_rows)
        reasons = list(drop_reasons) + reasons
        # Independent single-direction monitor: only the energy-gap direction
        # is removed (and only when it is valid).
        single_kept, single_residual, _ = analysed([('gap', obs.active_gap)])
        seam_rms = float(np.sqrt(np.sum(residual * residual)
                                 / max(obs.active_components, 1)))
        seam_max = float(np.max(np.abs(residual))) if residual.size else 0.0
        single_rms = float(np.sqrt(np.sum(single_residual * single_residual)
                                   / max(obs.active_components, 1)))
        single_max = (float(np.max(np.abs(single_residual)))
                      if single_residual.size else 0.0)
        score_s, score_q = scores(obs.gap, residual, self.gap_threshold,
                                  self.gradient_threshold,
                                  self.gradient_max_threshold,
                                  count=obs.active_components)
        effective = residual.copy()
        gap_row = next((row for name, row, _weight in kept
                        if name == 'gap'), None)
        if gap_row is not None:
            effective = effective + (GAP_MIXING * obs.gap) * gap_row / float(
                np.linalg.norm(gap_row))
        if self.stage == 'ubp':
            ubp_gradient = obs.raw_parts.get('ubp_gradient')
            if ubp_gradient is not None:
                effective = np.asarray(ubp_gradient, dtype=np.float64).copy()
        obs.residual = residual
        obs.effective_gradient = effective
        obs.directions = tuple(name for name, _row, _w in kept)
        obs.direction_rows = tuple(row for _name, row, _w in kept)
        obs.drop_reasons = tuple(reasons)
        obs.rank = len(kept)
        obs.seam_rms = seam_rms
        obs.seam_max = seam_max
        obs.S = score_s
        obs.Q = score_q
        obs.raw_parts['single_residual'] = single_residual.copy()
        obs.raw_parts['single_seam_rms'] = single_rms
        obs.raw_parts['single_seam_max'] = single_max
        obs.raw_parts['single_rank'] = len(single_kept)
        obs.raw_parts['region_stats'] = self._vector_region_stats(
            residual, int(obs.raw_parts.get('natom', 0) or 0),
            obs.raw_parts.get('active_indices') or [])
        return obs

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
        natom = int(np.asarray(state.coordinates, dtype=np.float64)
                    .reshape(-1, 3).shape[0])
        vector = np.asarray(gradient, dtype=np.float64).reshape(-1)
        if vector.size > 3 * natom:
            self.constraint_split = constraint_runtime.constraint_split(
                state, vector[:3 * natom])
        else:
            self.constraint_split = constraint_runtime.constraint_split(
                state, vector)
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
            'single_seam_rms': obs.raw_parts.get('single_seam_rms'),
            'single_seam_max': obs.raw_parts.get('single_seam_max'),
            'region_stats': obs.raw_parts.get('region_stats'),
            'step_metrics': obs.raw_parts.get('step_metrics'),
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

    def _remember_snapshot(self, obs):
        self._restore_snapshots[obs.eval_id] = obs
        keep = set()
        if self._current is not None:
            keep.add(self._current.eval_id)
        if self._previous is not None:
            keep.add(self._previous.eval_id)
        if self._best_gap is not None:
            keep.add(self._best_gap.get('eval_id'))
        for best in self._stage_best.values():
            keep.add(best.get('eval_id'))
        if obs is not None:
            keep.add(obs.eval_id)
        keep.discard(None)
        self._restore_snapshots = {
            key: value for key, value in self._restore_snapshots.items()
            if key in keep}

    def observe_evaluation(self, state, evaluation_id, final=False):
        """Ingest one valid electronic evaluation exactly once."""
        cached = self._restore_snapshots.get(int(evaluation_id))
        if cached is not None:
            return cached
        if self._current is not None and self._current.eval_id == int(evaluation_id):
            return self._current
        self._ensure_stage(state)
        obs = self._build_observation(state, evaluation_id)
        previous = self._current
        provisional_baseline = bool(
            self._needs_baseline or previous is None
            or self._last_step is None
            or self._last_step.get('eval_id') != previous.eval_id)
        if not final:
            self._prepare_stage_basis(obs, previous, provisional_baseline)
        self._finalize_observation(obs)
        if not final:
            self._update_stage_warmup(obs)
        split = self._set_constraint_reading(state, obs.effective_gradient)
        obs.raw_parts['constraint_split'] = split
        self._resize_on_arrival(obs)
        coordinates = self._bohr_coordinates(state)
        step_gradient = self._step_gradient(obs.effective_gradient)
        self._update_history(obs.mean_energy, step_gradient, coordinates)
        baseline = obs.event == 'baseline'
        obs.raw_parts['is_baseline'] = baseline
        obs.raw_parts['step_gradient'] = step_gradient.copy()
        obs.raw_parts['delta_e_valid'] = bool(previous is not None and not baseline)
        if previous is not None and not baseline:
            obs.raw_parts['delta_e'] = float(obs.mean_energy - previous.mean_energy)
        else:
            obs.raw_parts['delta_e'] = 0.0
        obs.raw_parts['disp_valid'] = bool(not baseline
                                           and self.last_displacement is not None)
        self._record_observation(obs)
        self._previous = previous
        self._current = obs
        self._remember_snapshot(obs)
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
        if self.cell_variables:
            atomic_size = 3 * int(obs.raw_parts.get('natom', 0) or 0)
            cell_gap = np.asarray(obs.active_gap, dtype=np.float64)[atomic_size:]
            self.last_crossing['cell_gap_norm'] = float(
                np.linalg.norm(cell_gap))
            self.last_crossing['cell_gap_source'] = obs.raw_parts.get(
                'cell_gap_source', 'state-resolved stress')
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
            tried = {index for (eval_id, index) in self._restart_tried
                     if eval_id == obs.eval_id}
            choices = [index for index in range(len(self._normal_share_choices))
                       if index not in tried
                       and index != self._normal_share_index]
            if (not self.cross_recovery
                    or self._restart_count >= self.cross_restarts
                    or not choices):
                action = CrossingAction(
                    'stall', event='stalled',
                    reason='best crossing point is current and no restart profile remains')
            else:
                index = choices[0]
                self._restart_tried.add((obs.eval_id, index))
                self._normal_share_index = index
                self.normal_share = float(self._normal_share_choices[index])
                self._restart_count += 1
                self.trust_radius = (float(radius) if radius is not None
                                     else float(min(self.initial_trust_radius,
                                                    max(10.0 * self.TRUST_RADIUS_MIN,
                                                        self.initial_trust_radius / 2.0))))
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
                self._previous = None
                data = self._stage_state.setdefault(self.stage, {})
                for key in ('hessian', 'lbfgs', 'last_point', 'multipliers',
                            'last_update', 'reset'):
                    data.pop(key, None)
                coordinates = (np.asarray(obs.geometry.coordinates,
                                          dtype=np.float64).reshape(-1)
                               * self.coord_to_bohr)
                if self.cell_variables:
                    lattice = np.asarray(
                        obs.geometry.updates.get('lattice_vector') or [],
                        dtype=np.float64)
                    if lattice.size == 9:
                        coordinates = np.concatenate(
                            (coordinates,
                             (lattice.reshape(3, 3) * self.coord_to_bohr)
                             .reshape(-1)[list(CELL_COMPONENT_SLOTS)]))
                self._update_history(
                    obs.mean_energy,
                    self._step_gradient(obs.effective_gradient), coordinates)
                action = CrossingAction('restart', event=reason,
                                        reason='in-place crossing restart %.2f'
                                        % self.normal_share)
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
            self._prepare_stage_basis(obs, None, True)
            self._finalize_observation(obs)
            self._update_stage_warmup(obs)
            coordinates = (np.asarray(obs.geometry.coordinates,
                                      dtype=np.float64).reshape(-1)
                           * self.coord_to_bohr)
            if self.cell_variables:
                lattice = np.asarray(
                    obs.geometry.updates.get('lattice_vector') or [],
                    dtype=np.float64)
                if lattice.size == 9:
                    coordinates = np.concatenate(
                        (coordinates,
                         (lattice.reshape(3, 3) * self.coord_to_bohr)
                         .reshape(-1)[list(CELL_COMPONENT_SLOTS)]))
            self._update_history(
                obs.mean_energy,
                self._step_gradient(obs.effective_gradient), coordinates)
            self._record_observation(obs)
            self._remember_snapshot(obs)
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

    def _apply_cartesian_displacement(self, state, observation, displacement,
                                      step_model=None, direction_source=None):
        coords_2d = np.asarray(state.coordinates, dtype=np.float64)
        atomic_size = coords_2d.size
        vector = np.asarray(displacement, dtype=np.float64).reshape(-1)
        lattice = self._cell_lattice(state) if self.cell_variables else None
        if self.cell_variables:
            if vector.size < atomic_size + len(CELL_COMPONENT_SLOTS):
                raise ValueError('variable-cell crossing step has no lattice part')
            atomic = self.apply_constraint(state, vector[:atomic_size])
            cell_step = vector[atomic_size:atomic_size + len(CELL_COMPONENT_SLOTS)]
            vector = np.concatenate((atomic, cell_step))
            vector = self._apply_trust_radius(vector)
            cell_step = vector[atomic_size:]
            direction = self._cell_direction(lattice)
            if direction is not None and cell_step.size:
                cell_step = np.dot(cell_step, direction) * direction
                vector = np.concatenate((vector[:atomic_size], cell_step))
        else:
            vector = self.apply_constraint(state, vector)
            vector = self._apply_trust_radius(vector)
        self.last_displacement = vector.copy()
        if self.history['displacements']:
            self.history['displacements'][-1] = vector.copy()
        else:
            self.history['displacements'].append(vector.copy())
        image = getattr(getattr(state, 'pmd', None), 'system', None)
        image = getattr(image, 'image', None) if image is not None else None
        coords_bohr = coords_2d.reshape(-1) * self.coord_to_bohr
        self.step_base = (coords_bohr.copy(), coords_2d.copy(), lattice,
                          copy.deepcopy(image))
        self._apply_step(state, coords_bohr, coords_2d, lattice, vector,
                         image=copy.deepcopy(image))
        norm = float(np.linalg.norm(vector))
        metrics = observation.raw_parts.setdefault('step_metrics', {})
        metrics.setdefault('step_model', step_model or self.stage)
        metrics.setdefault('direction_source', direction_source or self.stage)
        metrics['step_norm'] = norm
        metrics['region_stats'] = self._step_region_stats(observation, vector)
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

    def _take_bfgs_step(self, state, observation, model_gradient):
        gradient = self._step_gradient(np.asarray(model_gradient,
                                                  dtype=np.float64).reshape(-1))
        if self.history['gradients']:
            self.history['gradients'][-1] = gradient.copy()
        displacement = self._compute_step(gradient)
        return self._apply_cartesian_displacement(
            state, observation, displacement, step_model=self.stage,
            direction_source=('analytic_gap' if self.stage == 'projected'
                              else self.stage))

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
            data = self._stage_state.setdefault('ubp', {})
            basis = data.get('basis')
            if (observation.raw_parts.get('ubp_flag') == 'rotate'
                    and basis is not None):
                data['label'] = 'UBP'
                A = np.column_stack([observation.active_gap, basis[1]])
                return self._split_cartesian_step(
                    state, observation, A, observation.gap, 0.5, data,
                    'estimated_ubp')
            model = self._ubp_gradient(observation)
            return self._take_bfgs_step(state, observation, model)
        if self.stage == 'sqp':
            return self._take_sqp_step(state, observation)
        raise ValueError('unknown crossing stage %r' % self.stage)

    def _stage_seed(self, observation):
        self._stage_state.setdefault(self.stage, {})

    def _prepare_stage_basis(self, obs, previous, baseline):
        if self.stage == 'baeka':
            self._prepare_baeka(obs, previous, baseline)
        elif self.stage == 'ubp':
            self._prepare_ubp(obs, previous, baseline)

    def _update_stage_warmup(self, obs):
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
                count = int(data.get('seed_count', 0)) + 1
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
            # The rotated basis is the direction set the step actually uses;
            # expose both columns to the one seam/rank/score computation.
            obs.raw_parts['extra_directions'] = [('ubp', basis[1])]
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

    @staticmethod
    def _columns_consistent(previous, current):
        if previous is None or current is None:
            return False
        if previous.shape != current.shape:
            return False
        for left, right in zip(previous.T, current.T):
            left_norm = float(np.linalg.norm(left))
            right_norm = float(np.linalg.norm(right))
            if left_norm <= 1.0e-12 or right_norm <= 1.0e-12:
                return False
            if float(np.dot(left, right)) / (left_norm * right_norm) <= 0.9:
                return False
        return True

    def _split_cartesian_step(self, state, observation, A, c, eta,
                              data, source):
        n = observation.active_gradient.size
        coords = self._bohr_coordinates(state)
        previous = data.get('last_point')
        use_memory = n > self.lbfgs_threshold
        reset = False
        if use_memory:
            model = data.get('lbfgs')
            if model is None or model.dimension != n:
                model = LimitedMemoryBFGS(n)
            if previous is not None and previous.get('coords') is not None:
                if (not self._columns_consistent(previous.get('A'), A)
                        or observation.raw_parts.get('is_baseline', True)):
                    model.clear()
                    reset = True
                elif previous['coords'].size == coords.size:
                    lam_prev = np.asarray(previous['lambda'], dtype=np.float64)
                    gradient_prev = previous['m'] + previous['A'] @ lam_prev
                    gradient_cur = observation.active_gradient + A @ lam_prev
                    updated = model.update(coords - previous['coords'],
                                           gradient_cur - gradient_prev)
                    data['last_update'] = bool(updated)
            data['lbfgs'] = model
            try:
                pn, pt, multipliers, info = cart_split(
                    observation.active_gradient, A, c, model.apply,
                    self.trust_radius, eta=eta, normal_share=self.normal_share,
                    tangent_cap=self.tangent_cap, rtol=self.sqp_rank_tol)
                step = pn + pt
            except Exception as first:
                model.clear()
                try:
                    pn, pt, multipliers, info = cart_split(
                        observation.active_gradient, A, c, model.apply,
                        self.trust_radius, eta=eta,
                        normal_share=self.normal_share,
                        tangent_cap=self.tangent_cap, rtol=self.sqp_rank_tol)
                    step = pn + pt
                    reset = True
                except Exception:
                    raise CrossingStageFailure(
                        '%s linear solve failed: %s' % (data.get('label', 'SQP'),
                                                        first))
        else:
            B = data.get('hessian')
            if B is None or B.shape != (n, n):
                B = np.eye(n)
            if previous is not None and previous.get('coords') is not None:
                if (not self._columns_consistent(previous.get('A'), A)
                        or observation.raw_parts.get('is_baseline', True)):
                    B = np.eye(n)
                    reset = True
                elif previous['coords'].size == coords.size:
                    lam_prev = np.asarray(previous['lambda'], dtype=np.float64)
                    gradient_prev = previous['m'] + previous['A'] @ lam_prev
                    gradient_cur = observation.active_gradient + A @ lam_prev
                    B, updated = damped_bfgs_update(
                        B, coords - previous['coords'],
                        gradient_cur - gradient_prev)
                    data['last_update'] = bool(updated)
            try:
                step, multipliers, info = split_step(
                    B, observation.active_gradient, A, c,
                    self.trust_radius, eta=eta,
                    normal_share=self.normal_share,
                    tangent_cap=self.tangent_cap, rtol=self.sqp_rank_tol)
            except Exception as first:
                B = np.eye(n)
                try:
                    step, multipliers, info = split_step(
                        B, observation.active_gradient, A, c,
                        self.trust_radius, eta=eta,
                        normal_share=self.normal_share,
                        tangent_cap=self.tangent_cap, rtol=self.sqp_rank_tol)
                    reset = True
                except Exception:
                    raise CrossingStageFailure(
                        '%s linear solve failed: %s' % (data.get('label', 'SQP'),
                                                        first))
            data['hessian'] = B
        data['multipliers'] = multipliers
        data['last_point'] = {
            'coords': coords.copy(), 'm': observation.active_gradient.copy(),
            'A': A.copy(), 'lambda': np.asarray(multipliers).copy()}
        data['reset'] = bool(reset)
        step_metrics = {
            'normal_norm': info['normal_norm'],
            'tangent_norm': info['tangent_norm'],
            'normal_share': float(self.normal_share),
            'eta': info['eta'],
            'direction_source': source,
            'step_model': 'lbfgs' if use_memory else 'dense',
            'constraint_error': float(np.max(np.abs(A.T @ step - np.array(
                [-info['eta'] * float(c)] + [0.0] * (A.shape[1] - 1))))),
            'step_norm': float(np.linalg.norm(step)),
        }
        observation.raw_parts['step_metrics'] = step_metrics
        self.last_crossing.update({
            'stage': data.get('label', self.stage).lower(),
            'normal_norm': info['normal_norm'],
            'tangent_norm': info['tangent_norm'],
            'normal_share': float(self.normal_share),
            'eta': info['eta'],
            'direction_source': source,
            'step_model': 'lbfgs' if use_memory else 'dense',
        })
        return self._apply_plain_step(state, observation, step)

    def _take_sqp_step(self, state, observation):
        data = self._stage_state.setdefault('sqp', {})
        data['label'] = 'SQP'
        h = (observation.raw_parts.get('h')
             if self.uses_derivative_coupling else None)
        if h is None and self.uses_derivative_coupling:
            raise CrossingStageFailure(
                'SQP needs the derivative coupling direction')
        columns = [observation.active_gap]
        source = 'analytic_gap'
        if h is not None:
            columns.append(h)
            source = 'analytic_gap_coupling'
        A = np.column_stack(columns)
        return self._split_cartesian_step(
            state, observation, A, observation.gap, 1.0, data, source)

    def _apply_plain_step(self, state, observation, displacement):
        return self._apply_cartesian_displacement(
            state, observation, displacement, step_model=self.stage,
            direction_source=observation.raw_parts.get(
                'step_metrics', {}).get('direction_source', 'unknown'))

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
        rankable = observation.raw_parts.get('rankable', True) is not False
        coords = np.asarray(state.coordinates, dtype=np.float64)
        atom_size = int(coords.size)
        disp = (self.last_displacement if self.last_displacement is not None
                else np.zeros(observation.effective_gradient.size))
        disp = np.asarray(disp, dtype=np.float64).reshape(-1)
        atom_disp = disp[:atom_size]
        cell_disp = disp[atom_size:] if disp.size > atom_size else np.zeros(0)
        split = self.constraint_split
        mobile = (int(split.get('mobile_components', atom_size))
                  if split is not None else int(atom_size))
        disp_rms = float(np.sqrt(np.sum(atom_disp * atom_disp)
                                 / max(mobile, 1)))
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
        cell_ok = True
        if self.cell_variables:
            residual = np.asarray(observation.residual, dtype=np.float64)
            cell_force = (residual[atom_size:atom_size + len(CELL_COMPONENT_SLOTS)]
                          if residual.size >= atom_size + len(CELL_COMPONENT_SLOTS)
                          else np.zeros(len(CELL_COMPONENT_SLOTS)))
            lattice = self._cell_lattice(state)
            flat = lattice.reshape(-1).copy()
            if (self.history['coordinates']
                    and self.history['coordinates'][-1].size
                    >= atom_size + len(CELL_COMPONENT_SLOTS)):
                flat[list(CELL_COMPONENT_SLOTS)] = (
                    self.history['coordinates'][-1]
                    [atom_size:atom_size + len(CELL_COMPONENT_SLOTS)])
            lattice = flat.reshape(3, 3)
            cell_grad_rms = float(np.sqrt(np.mean(cell_force ** 2)))
            cell_grad_max = float(np.max(np.abs(cell_force)))
            cell_disp_rms = (float(np.sqrt(np.mean(cell_disp ** 2)))
                             if cell_disp.size else 0.0)
            cell_disp_max = (float(np.max(np.abs(cell_disp)))
                             if cell_disp.size else 0.0)
            stress = cell_force_to_stress(cell_force, lattice)
            pressure = au_pressure_to_bar(stress[np.tril_indices(3)])
            cell_stress_rms = float(np.sqrt(np.mean(pressure ** 2)))
            cell_stress_max = float(np.max(np.abs(pressure)))
            strain = (np.abs(cell_disp)
                      / np.linalg.norm(lattice, axis=1)[list(_SLOT_ROWS)]
                      if cell_disp.size else np.zeros(0))
            cell_strain_rms = (float(np.sqrt(np.mean(strain ** 2)))
                               if strain.size else 0.0)
            cell_strain_max = (float(np.max(strain)) if strain.size else 0.0)
            report['External Pressure'] = self.external_pressure
            if self.cell_coupling == 'isotropic':
                normal = float(np.trace(
                    cell_force_to_stress(cell_force, lattice)) / 3.0)
                bar_normal = float(au_pressure_to_bar(normal))
                cell_stress_rms = abs(bar_normal)
                cell_stress_max = abs(bar_normal)
                direction = self._cell_direction(lattice)
                scale = (abs(float(np.dot(cell_disp, direction))
                             / float(np.dot(direction, direction)))
                         if direction is not None and cell_disp.size else 0.0)
                cell_strain_rms = cell_strain_max = scale
            report['Cell Gradient RMS'] = cell_grad_rms
            report['Cell Gradient Max'] = cell_grad_max
            report['Cell Displacement RMS'] = cell_disp_rms
            report['Cell Displacement Max'] = cell_disp_max
            report['Cell Stress RMS'] = cell_stress_rms
            report['Cell Stress Max'] = cell_stress_max
            report['Cell Strain RMS'] = cell_strain_rms
            report['Cell Strain Max'] = cell_strain_max
            report['Cell Volume'] = float(abs(np.linalg.det(lattice))
                                          * self.disp_to_angstrom ** 3)
            report['Frozen Ride Max'] = float(self.last_frozen_ride)
            cell_ok = (cell_stress_rms < self.cell_stress_rms_threshold
                       and cell_stress_max < self.cell_stress_max_threshold
                       and cell_strain_rms < self.cell_strain_rms_threshold
                       and cell_strain_max < self.cell_strain_max_threshold)
        gap_ok = self._extra_criteria(report)
        valid_baseline = not observation.raw_parts.get('is_baseline', True)
        converged = bool(
            rankable
            and valid_baseline
            and observation.raw_parts.get('delta_e_valid', False)
            and observation.raw_parts.get('disp_valid', False)
            and abs(delta_e) < self.energy_threshold
            and observation.seam_rms < self.gradient_threshold
            and observation.seam_max < self.gradient_max_threshold
            and disp_rms < self.displacement_threshold
            and disp_max < self.displacement_max_threshold
            and cell_ok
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
