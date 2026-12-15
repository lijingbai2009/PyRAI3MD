"""
======================================================================
This is a standalone OpenQP calculation skill
designed for AI agent orchestration,

It provides modular interfaces for workflow-driven AI system,
and supports for programmatic invocation,
capatible in subprocess and slurm execution environments

Aug 10 2026
By Jingbai Li

Hoffmann Institute of Advanced Materials
Shenzhen Polytechnic University
======================================================================

This module is the main parsing entry point for OpenQP results.

The skill always enables [properties]export=true with an empty
title, so OpenQP dumps every table under the calculation name:

    <project>.<stem>[_<s|t|q>][_<i>[_<j>]]

(OpenQP 1.4 result-file rule).  The stems are:
- energies          : state energies (one value per line)
- grad_<i>          : gradient of state index i (natom x 3)
- nacme / dcme      : NACME / DCME matrices (nac_type=dcm)
- nac_<i>_<j>       : NAC vector for the 1-based pair (i, j)
- socme / sscme     : S-T / S-Q coupling tables
- opt.xyz           : optimized geometry (runtype=optimize)
- opt_status.txt    : optimization iteration table
- <project>.hess.json / <project>.json : hessian, frequencies, modes

`_s` / `_t` / `_q` labels appear only when the run publishes more than
one spin ladder; the unlabelled names are then not written at all.
ESPF charges and the optimization files are the exceptions: ESPF uses
only [properties] title as a prefix (empty here, so it stays bare), and
opt.xyz / opt_status.txt stay bare.

The parser reads these files directly; the log is never parsed for
numerical data.

"""

import os
import json
import numpy as np

from ...schema.method import base_method, is_mrsf_method
from .log_parser import parse_log


def export_name(config, stem: str) -> str:
    """Return the 1.4 export file name ``<project>.<stem>``.

    The project name is the calculation name OpenQP prefixes every
    table with when [properties] title is empty.  A run without it
    cannot have written a readable export.
    """
    project = str(getattr(config, 'project', '') or '').strip()
    if not project:
        raise RuntimeError(
            "OpenQP export files are named '<project>.<table>'; this "
            "configuration carries no project name")
    return f'{project}.{stem}'


def _extract_velocities(config, calcdir):
    """Extract the final velocities (reserved fin_velocity channel).

    The openqp skill performs no skill-internal MD propagation that
    reports final velocities, so the fin_velocity return channel is
    reserved with an empty value; the uniform channel keeps every
    skill result contract aligned.

    Parameters
    ----------
    config : SkillConfig
        Configuration container.
    calcdir : str
        Calculation directory.

    Returns
    -------
    list
        Empty list (no velocity output).
    """
    return []


def _as_norm_modes(modes, natom):
    """Fold the engine's normal modes into the shape this skill declares.

    `norm_mode` is a 4-D ``(state, mode, atom, xyz)`` array in this skill's
    schema, but OpenQP's ``<project>.hess.json`` writes each mode as one flat
    row of ``3 * natom`` numbers -- measured in the test environment for
    `openqp_skill hf_frequency` (acetylene, 6 atoms): ``modes`` is
    ``(12, 18)`` while ``hessian`` is ``(18, 18)``. Handed on unfolded, that
    2-D array was read by the result printer as "12 states of 18 modes of a
    scalar", and `utilities/print_results._format_normal_modes` died on
    ``mode.shape[0]`` -- an ``IndexError: tuple index out of range`` that
    failed a run the engine had finished successfully (round
    tmp_20261011_085800, `hf_frequency_input` and `mrsf_frequency_input`).

    A shape that is not one of the recognized layouts yields an empty array:
    the printer then says nothing about modes rather than guessing a layout
    this engine does not write.
    """
    array = np.asarray(modes, dtype=float)
    if array.size == 0:
        return np.zeros((0,))
    if array.ndim == 4 and array.shape[2] == natom and array.shape[3] == 3:
        return array
    if array.ndim == 3 and array.shape[2] == 3 * natom:
        # (state, mode, 3 * atom)
        return array.reshape(array.shape[0], array.shape[1], natom, 3)
    if array.ndim == 3 and array.shape[1] == natom and array.shape[2] == 3:
        # (mode, atom, xyz) of one state
        return array.reshape(1, *array.shape)
    if array.ndim == 2 and array.shape[1] == 3 * natom:
        # (mode, 3 * atom), the layout the measured file uses
        return array.reshape(1, array.shape[0], natom, 3)
    return np.zeros((0,))


def parse_output(config, calcdir: str, workflow) -> dict:
    """Parse OpenQP output files based on the calculation profile.

    Parameters
    ----------
    config : SkillConfig
        Configuration container.
    calcdir : str
        Calculation directory.
    workflow : WorkflowGraph
        Compiled workflow graph.

    Returns
    -------
    dict
        Parsed results dictionary.

    Raises
    ------
    RuntimeError
        If the log check reports a fatal failure.
    """
    project = config.project
    log_path = os.path.join(calcdir, f'{project}.log')

    # Verify completion markers in the log
    status = parse_log(log_path, workflow)
    if not status['completed']:
        raise RuntimeError(status['error'])

    # Read the exported result files
    results = parse_export_files(config, calcdir, workflow)
    # The framework settles a skill-driven optimization from `opt_converge`
    # (`workflow/single.py::_finalize_optimize`); this skill's parser names
    # the flag `opt_converged`. Carrying only the latter made a truncated
    # OpenQP optimization read as completed in every framework leg (round
    # tmp_20261110_093321, `tddft_geometry_optimization`: the engine wrote
    # "Has Not Converged" and the run log closed `Status: completed`).
    results['opt_converge'] = status['opt_converged']
    results['opt_converged'] = status['opt_converged']

    return results


def parse_export_files(config, calcdir: str, workflow) -> dict:
    """Read the fixed-name export files produced by OpenQP.

    Parameters
    ----------
    config : SkillConfig
        Configuration container.
    calcdir : str
        Calculation directory.
    workflow : WorkflowGraph
        Compiled workflow graph.

    Returns
    -------
    dict
        Results dictionary with numpy arrays:
        energy, gradient, nac, soc, coordinates, and optional
        nacme/dcme matrices, hessian, frequencies, norm_mode.
    """
    nstate = config.nstate or 1
    natom = config.natom or 1
    method = config.method
    target_states = sorted(config.target_states)
    runtype = workflow.runtype
    # `nstate` is the calculation ladder (how many roots the deck asked
    # for); `state_spin` is the declared ladder the framework follows and
    # the rows this skill reports.  They are independent declarations: a
    # finished run may converge more roots than are extracted, so the
    # result arrays are sized by the declared rows.
    nsurf = len(getattr(config, 'state_spin', None) or []) or nstate

    results = {
        'energy': np.zeros(nsurf),
        'gradient': np.zeros((nsurf, natom, 3)),
        # Coupling channels start with no rows: a row exists only for a pair
        # this run exported (see the NAC/SOC readers below).
        'nac': np.empty((0, natom, 3)),
        'soc': np.empty(0),
        'ssc': np.empty(0),
        'coordinates': [],
        # Reserved fin_velocity return channel (no velocity output)
        'fin_velocity': _extract_velocities(config, calcdir),
    }

    # A run that solved both spin ladders publishes each manifold under its
    # own label and leaves the unlabelled names out entirely, so its
    # surfaces, gradients and couplings are read from a different set of
    # files than every other profile.  Nothing else applies to it: it takes
    # no optimization, frequency or NAC job (validate refuses a NAC
    # alongside spin-orbit coupling).
    if workflow.two_manifold:
        _fill_manifold_energies(config, calcdir, results)
        _fill_manifold_gradients(config, calcdir, workflow, results)
        _fill_espf_charges(config, calcdir, results)
        if workflow.is_soc:
            _fill_socme(config, calcdir, results)
        if workflow.is_ssc:
            _fill_sscme(config, calcdir, results)
        if workflow.has_nac:
            _fill_manifold_nac(config, calcdir, results)
        _fill_resp(config, calcdir, results)
        return results

    # A Hessian run publishes its matrix and modes in the result JSON, not
    # in the fixed-name `energies` export.  Read it before the mandatory
    # energy check; the current package names the file <project>.json while
    # older runs wrote <project>.hess.json.
    if runtype == 'hess':
        _fill_hess(config, calcdir, results)
        _fill_espf_charges(config, calcdir, results)
        _fill_resp(config, calcdir, results)
        return results

    # State energies: the export file "energies" lists one energy
    # per line.  For plain TDDFT / HF, energies[0] is the ground
    # state (S0); for MRSF-TDDFT, energies[0] is the internal
    # triplet reference state, so the physical S0 starts at index 1.
    # The file is mandatory: a missing energies export means the
    # OpenQP run aborted (e.g. a missing file2 orbital json on the
    # prop path), and a silent all-zero result would propagate into
    # the framework as a frozen trajectory with exit code 0.
    energy_name = export_name(config, 'energies')
    energy_file = os.path.join(calcdir, energy_name)
    if not os.path.exists(energy_file):
        raise RuntimeError(
            "OpenQP export file '%s' not found in %s: the "
            "calculation did not complete (check the OpenQP log; a "
            "runtype=prop dcm run also requires the previous-step "
            "orbital file2)" % (energy_name, calcdir))
    energies = np.loadtxt(energy_file).reshape(-1)
    offset = 1 if is_mrsf_method(method) else 0
    # The file must carry a line for every root the run declares (the
    # calculation ladder) and for every row this skill reports (the
    # declared ladder); the two are separate declarations and the larger
    # one bounds the read. Clamping with min() instead left the trailing
    # rows at zero: the shape contract was satisfied, and a crossing search
    # pairing a real surface with one of those rows saw a flat place rather
    # than a missing calculation.
    needed = max(nstate, nsurf) + offset
    if len(energies) < needed and getattr(config, 'external_field_file', ''):
        # The standalone QM/MM gradient shortcut publishes the followed
        # state's embedded energy, not the MRSF reference row in front of
        # it; that single row is the surface this request asked for.
        if not len(energies):
            raise RuntimeError(
                "OpenQP export file 'energies' in %s is empty while the "
                "QM/MM run asked for a state energy" % calcdir)
        results['energy'][0] = energies[0]
    else:
        if len(energies) < needed:
            raise RuntimeError(
                "OpenQP export file 'energies' in %s carries %d line(s) while "
                "this run needs %d state(s)%s (calculation ladder %d, declared "
                "ladder %d), so state(s) %d..%d have no energy to be read into "
                "and a zero row would be taken for a surface"
                % (calcdir, len(energies), needed - offset,
                   ' plus the triplet reference row the mrsf convention skips'
                   if offset else '',
                   nstate, nsurf, max(len(energies) - offset, 0),
                   needed - offset - 1))
        results['energy'][0] = energies[offset]
        if method != 'hf':
            results['energy'][1:] = energies[1 + offset:nsurf + offset]

    # Gradients: hf ground state = grad_0; otherwise state k -> grad_{k+1}.
    # runtype=data (compute_data, the dynamics energy+gradient path)
    # exports the same grad_<i> files as runtype=grad.
    if runtype in ('grad', 'data'):
        if base_method(method) == 'hf':
            grad_name = export_name(config, 'grad_0')
            grad = _load_matrix(calcdir, grad_name)
            if grad is None:
                raise RuntimeError(
                    "OpenQP export file '%s' is missing or unreadable "
                    "in %s while the run asked for a gradient; the "
                    "ground-state row would otherwise stay zero and read "
                    "as a flat surface" % (grad_name, calcdir))
            results['gradient'][0] = grad
        else:
            for k in target_states:
                if not 0 <= k < nsurf:
                    continue
                grad_name = export_name(config, f'grad_{k + 1}')
                grad = _load_matrix(calcdir, grad_name)
                if grad is None:
                    raise RuntimeError(
                        "OpenQP export file '%s' is missing or "
                        "unreadable in %s, so state %d of the pair this "
                        "run follows has no gradient; a zero-filled row "
                        "keeps the shape contract and would be stepped on "
                        "as if it were a surface"
                        % (grad_name, calcdir, k))
                results['gradient'][k] = grad

    # Nonadiabatic couplings (runtype=prop)
    if runtype == 'prop':
        nac_type = config.nac_type
        if nac_type == 'dcm':
            # dcme matrix from MO overlap with the previous-step orbitals
            dcme = _load_matrix(calcdir, export_name(config, 'dcme'))
            if dcme is not None:
                results['dcme'] = dcme
            nacme = _load_matrix(calcdir, export_name(config, 'nacme'))
            if nacme is not None:
                results['nacme'] = nacme
        else:
            # NAC vectors per requested pair: framework pair [a, b]
            # (0-based) maps to <project>.nac_{a+1}_{b+1}. A missing
            # export is refused by name: a zero row would read as "these two
            # surfaces are uncoupled", a claim the run never made.
            nac_list = _load_nac_pairs(
                config, calcdir, _selected_nac_pairs(config),
                lambda pair, name: (
                    'OpenQP: NAC pair %r was requested but no %s export '
                    'was written for it.' % (list(pair), name)))
            if nac_list:
                results['nac'] = np.array(nac_list)

    # All-in-one data NAC (independent vectors, or the nc-CV overlap route).
    if runtype == 'data' and workflow.has_nac:
        _fill_manifold_nac(config, calcdir, results)

    # NAC vector single point (runtype=nac): OpenQP supports only one
    # state pair per run, so only the first requested pair is read
    # from the export file nac_{a+1}_{b+1}.
    if runtype == 'nac':
        pairs = _selected_nac_pairs(config)
        if pairs:
            vec = _load_nac_pairs(
                config, calcdir, pairs[:1],
                lambda pair, name: (
                    'OpenQP: runtype nac asks for pair %r but no %s export '
                    'was written for it.' % (list(pair), name)))[0]
            results['nac'] = np.array([vec])

    # Geometry optimization: read the optimized geometry and the
    # final energy from the optimization status table.
    if runtype == 'optimize':
        opt_xyz = os.path.join(calcdir, 'opt.xyz')
        if os.path.exists(opt_xyz):
            optimized = _read_xyz(opt_xyz)
            results['coordinates'] = optimized
            # The framework's fin_coord channel is what updates the
            # system geometry after a skill-internal iteration. Without
            # it the run's opt.xyz/log keep the input structure while
            # the skill's own calc directory holds the optimized one
            # (round tmp_20261110_093321: the framework legs of
            # `tddft_geometry_optimization` recorded the initial
            # geometry as Step 1). `coordinates` stays because the
            # skill-level result contract still answers it.
            results['fin_coord'] = optimized

        final_energy = _read_opt_energy(os.path.join(calcdir, 'opt_status.txt'))
        if final_energy is not None:
            istate = target_states[0]
            if 0 <= istate < nsurf:
                results['energy'][istate] = final_energy

    _fill_espf_charges(config, calcdir, results)
    _fill_resp(config, calcdir, results)
    return results


def _selected_nac_pairs(config):
    """The state pairs a run asks its couplings for.

    The declared target pairs win; a run that names none falls back to
    the pair map. Only well-formed two-entry pairs count.
    """
    target = [pair for pair in config.target_nac_pair if len(pair) == 2]
    mapped = [pair for pair in config.nac_pair_map if len(pair) == 2]
    return target if target else mapped


def _load_nac_pairs(config, calcdir, pairs, missing):
    """Load one `<project>.nac_{a+1}_{b+1}` export per requested pair.

    Parameters
    ----------
    config : SkillConfig
        Configuration container (supplies the export prefix).
    calcdir : str
        Calculation directory.
    pairs : list of pair
        Framework pairs (0-based).
    missing : callable
        ``missing(pair, name)`` builds the refusal for an absent export;
        the two runtypes word it differently and both keep their words.

    Returns
    -------
    list of np.ndarray
        One vector per pair, in the requested order.

    Raises
    ------
    RuntimeError
        When a requested export is missing.
    """
    vectors = []
    for pair in pairs:
        a, b = sorted(pair)
        name = export_name(config, f'nac_{a + 1}_{b + 1}')
        vec = _load_matrix(calcdir, name)
        if vec is None:
            raise RuntimeError(missing(pair, name))
        vectors.append(vec)
    return vectors


def _ladder_counts(config):
    """State counts of the singlet/triplet/quintet ladders.

    Returns the sizes OpenQP converged the ladders to (what `socme` and
    `sscme` enumerate) and the number of states the input declares in each
    (what the returned arrays carry).  A ladder whose nstate_* is unset
    falls back on the declared rows, which is the same rule the input
    builder uses.

    Returns
    -------
    tuple of (int, int, int, int, int, int)
        (declared_s, declared_t, declared_q, ladder_s, ladder_t, ladder_q)
    """
    spins = [int(value) for value in
             (getattr(config, 'state_spin', None) or [])]
    declared_s = (spins.count(0) if spins
                  else int(getattr(config, 'nstate', 1) or 1))
    declared_t = spins.count(2) if spins else 0
    declared_q = spins.count(4) if spins else 0
    ladder_s = int(getattr(config, 'nstate_s', 0) or declared_s)
    ladder_t = int(getattr(config, 'nstate_t', 0) or declared_t)
    ladder_q = int(getattr(config, 'nstate_q', 0) or declared_q)
    return (declared_s, declared_t, declared_q,
            ladder_s, ladder_t, ladder_q)


def _read_ladder_rows(calcdir, name, needed, ladder):
    """Read one `energies_s` / `energies_t` file and check it is complete.

    Row 0 of each file is the ladder's internal MRSF reference, not a
    surface, so the states start at row 1.  A file that stops short leaves
    a state with no energy: the row would stay zero, a crossing search
    would pair a real surface with that zero, and nothing downstream could
    tell the missing calculation from a flat place.

    Parameters
    ----------
    calcdir : str
        Calculation directory.
    name : str
        Export file name.
    needed : int
        Rows required past the reference row.
    ladder : str
        Ladder name for the message ('singlet' or 'triplet').

    Returns
    -------
    np.ndarray
        Flat energy rows including the reference at index 0.
    """
    rows = _load_matrix(calcdir, name)
    if rows is None:
        raise RuntimeError(
            "OpenQP export file '%s' not found in %s: a run that solves both "
            "spin ladders publishes each one under its own label, so this "
            "calculation did not complete (check the OpenQP log)" % (name, calcdir))
    rows = np.asarray(rows).reshape(-1)
    if len(rows) < needed + 1:
        raise RuntimeError(
            "OpenQP export file '%s' in %s carries %d line(s) while this run "
            "declares %d %s state(s) plus the reference row, so state(s) "
            "%d..%d have no energy to be read into and a zero row would be "
            "taken for a surface"
            % (name, calcdir, len(rows), needed, ladder,
               max(len(rows) - 1, 0), needed - 1))
    return rows


def _fill_manifold_energies(config, calcdir, results,
                            allow_missing=False) -> None:
    """Fill state energies from the labelled ladder energy exports.

    The framework's state list is ordered singlet-then-triplet (state_spin
    is sorted), so rows 0..n-1 of the singlet ladder land in the first n
    slots and the triplet ladder follows them.

    Parameters
    ----------
    config : SkillConfig
        Configuration container.
    calcdir : str
        Calculation directory.
    results : dict
        Results dictionary to fill in place.
    """
    declared_s, declared_t, declared_q, _, _, _ = _ladder_counts(config)
    if declared_s:
        try:
            rows = _read_ladder_rows(
                calcdir, export_name(config, 'energies_s'),
                declared_s, 'singlet')
        except RuntimeError:
            if not allow_missing:
                raise
            rows = None
        if rows is not None:
            results['energy'][0:declared_s] = rows[1:1 + declared_s]
    if declared_t:
        try:
            rows = _read_ladder_rows(
                calcdir, export_name(config, 'energies_t'),
                declared_t, 'triplet')
        except RuntimeError:
            if not allow_missing:
                raise
            rows = None
        if rows is not None:
            results['energy'][declared_s:declared_s + declared_t] = \
                rows[1:1 + declared_t]
    if declared_q:
        # OpenQP 1.4 publishes energies_q alongside the S/T ladders, but
        # the requested SSC channel is the coupling table: a missing Q
        # energy must not fail the run, so the row stays zero rather than
        # fabricating a surface.
        try:
            rows = _read_ladder_rows(
                calcdir, export_name(config, 'energies_q'),
                declared_q, 'quintet')
        except RuntimeError:
            rows = None
        if rows is not None:
            start = declared_s + declared_t
            results['energy'][start:start + declared_q] = rows[1:1 + declared_q]


def _fill_manifold_gradients(config, calcdir, workflow, results,
                             allow_missing=False) -> None:
    """Fill per-state gradients from the labelled ladder gradient exports.

    Each state k of the flat list maps to root k+1 of its own ladder, which
    is the name OpenQP wrote it under (`grad_s_2`, `grad_t_1`).  The
    dedicated runtype=soc driver computes couplings and energies only, so it
    has no gradient to read and the rows stay zero-filled.

    Parameters
    ----------
    config : SkillConfig
        Configuration container.
    calcdir : str
        Calculation directory.
    workflow : WorkflowGraph
        Compiled workflow graph.
    results : dict
        Results dictionary to fill in place.
    """
    if not workflow.gradient:
        return

    declared_s, declared_t, _, _, _, _ = _ladder_counts(config)
    for state in sorted(config.target_states):
        if state < declared_s:
            name, label = export_name(config, f'grad_s_{state + 1}'), 'singlet'
            index = state
        elif state < declared_s + declared_t:
            name, label = export_name(
                config, f'grad_t_{state - declared_s + 1}'), 'triplet'
            index = state
        else:
            name = export_name(
                config, f'grad_q_{state - declared_s - declared_t + 1}')
            label = 'quintet'
            index = state
        grad = _load_matrix(calcdir, name)
        if grad is None:
            if allow_missing:
                continue
            raise RuntimeError(
                "OpenQP export file '%s' is missing or unreadable in %s, so "
                "state %d of the %s ladder this run follows has no gradient; "
                "a zero-filled row keeps the shape contract and would be "
                "stepped on as if it were a surface"
                % (name, calcdir, state, label))
        results['gradient'][index] = grad


def _fill_socme(config, calcdir, results) -> None:
    """Read the `socme` table and collapse it to one value per declared pair.

    The table holds one row per (singlet, triplet, Ms) triple with Ms over
    -1, 0, +1, and its first two columns index *within* each ladder from 0.
    Re and Im carry the phase of the Davidson amplitudes, which is a gauge
    freedom that flips between runs; the last column is the invariant
    magnitude, already in cm-1 (the header names the unit).  Following the
    molcas skill and PyRAI2MD, the three components of one state pair are
    combined into a single magnitude, and the rows are returned in
    `soc_pair_map` order because the integrators index them positionally.

    Parameters
    ----------
    config : SkillConfig
        Configuration container.
    calcdir : str
        Calculation directory.
    results : dict
        Results dictionary to fill in place.
    """
    if not config.soc_pair_map:
        return

    _, _, _, ladder_s, ladder_t, _ = _ladder_counts(config)
    if not ladder_t:
        return
    soc_name = export_name(config, 'socme')
    table = _load_matrix(calcdir, soc_name)
    if table is None:
        raise RuntimeError(
            "OpenQP export file '%s' not found in %s while the run asked "
            "for spin-orbit coupling: the couplings would otherwise be read "
            "as zeros and a surface hop would decide on a coupling that was "
            "never computed (check the OpenQP log)" % (soc_name, calcdir))
    table = np.atleast_2d(table)
    expected = ladder_s * ladder_t * 3
    if len(table) != expected:
        raise RuntimeError(
            "OpenQP export file '%s' in %s carries %d row(s) but the run "
            "solved %d singlet x %d triplet x 3 Ms = %d, so at least one "
            "coupling pair is missing or the ladders are not the sizes this "
            "input declares"
            % (soc_name, calcdir, len(table), ladder_s, ladder_t, expected))

    collapsed = {}
    for row in table:
        ist, jst = int(row[0]), int(row[1])
        key = (ist, ladder_s + jst)
        collapsed[key] = collapsed.get(key, 0.0) + float(row[5]) ** 2

    values = []
    for pair in config.soc_pair_map:
        if len(pair) < 2:
            continue
        # The pair may be declared either way round; the singlet is the
        # index that falls inside the singlet ladder.
        first, second = int(pair[0]), int(pair[1])
        singlet, triplet = (first, second) if first < ladder_s else (second, first)
        key = (singlet, triplet)
        if key not in collapsed:
            raise RuntimeError(
                "OpenQP export file 'socme' in %s holds no row for the "
                "singlet-triplet pair %s this input declares (singlet index "
                "%d, triplet index %d of a %d x %d ladder), so that coupling "
                "would be recorded as a zero and used to decide a hop"
                % (calcdir, pair, singlet, triplet - ladder_s,
                   ladder_s, ladder_t))
        values.append(float(np.sqrt(collapsed[key])))

    results['soc'] = np.array(values, dtype=float)


def _fill_sscme(config, calcdir, results) -> None:
    """Read `<project>.sscme` and collapse it to one value per S-Q pair.

    OpenQP 1.4 writes six columns - S_index, Q_index, M, Re, Im, Absolute
    (cm-1) - with one row per (singlet, quintet, M=-2..+2) triple.  The
    five M components of one pair are combined with the same RSS rule the
    SOC reader uses for its three Ms components.
    """
    if not config.ssc_pair_map:
        return
    _, _, _, ladder_s, ladder_t, ladder_q = _ladder_counts(config)
    if not ladder_q:
        return
    ssc_name = export_name(config, 'sscme')
    table = _load_matrix(calcdir, ssc_name)
    if table is None:
        raise RuntimeError(
            "OpenQP export file '%s' not found in %s while the run asked "
            "for spin-spin coupling (check the OpenQP log)"
            % (ssc_name, calcdir))
    table = np.atleast_2d(table)
    if table.shape[1] < 6:
        raise RuntimeError(
            "OpenQP export file '%s' in %s has %d column(s); OpenQP 1.4 "
            "writes six (S_index Q_index M Re Im Absolute)"
            % (ssc_name, calcdir, table.shape[1]))
    expected = ladder_s * ladder_q * 5
    if len(table) != expected:
        raise RuntimeError(
            "OpenQP export file '%s' in %s carries %d row(s) but the run "
            "solved %d singlet x %d quintet x 5 M = %d"
            % (ssc_name, calcdir, len(table), ladder_s, ladder_q, expected))

    collapsed = {}
    for row in table:
        ist, jst = int(row[0]), int(row[1])
        key = (ist, ladder_s + ladder_t + jst)
        collapsed[key] = collapsed.get(key, 0.0) + float(row[5]) ** 2

    spins = [int(value) for value in (config.state_spin or [])]
    values = []
    for pair in config.ssc_pair_map:
        if len(pair) < 2:
            continue
        first, second = int(pair[0]), int(pair[1])
        singlet, quintet = ((first, second)
                            if spins and spins[first] == 0
                            else (second, first))
        key = (singlet, quintet)
        if key not in collapsed:
            raise RuntimeError(
                "OpenQP export file '%s' in %s holds no row for the "
                "singlet-quintet pair %s this input declares"
                % (ssc_name, calcdir, pair))
        values.append(float(np.sqrt(collapsed[key])))
    results['ssc'] = np.array(values, dtype=float)


def _ladder_nac_name(config, a, b):
    """Export name of a per-ladder NAC vector, or None outside one ladder."""
    declared_s, declared_t, _, _, _, _ = _ladder_counts(config)
    offsets = {'s': 0, 't': declared_s, 'q': declared_s + declared_t}
    sizes = {'s': declared_s, 't': declared_t,
             'q': max(len(config.state_spin or []) - offsets['q'], 0)}
    for label in ('s', 't', 'q'):
        start = offsets[label]
        if start <= a and b < start + sizes[label]:
            return export_name(
                config,
                f'nac_{label}_{a - start + 1}_{b - start + 1}')
    return None


def _fill_manifold_nac(config, calcdir, results) -> None:
    """Read NACME matrices or ladder-labelled NAC vectors (all-in-one run)."""
    nac_type = str(getattr(config, 'nac_type', '') or '').lower()
    if nac_type == 'dcm':
        found = False
        for stem in ('nacme', 'dcme', 'nacme_s', 'nacme_t', 'nacme_q'):
            name = export_name(config, stem)
            matrix = _load_matrix(calcdir, name)
            if matrix is not None:
                results[stem] = matrix
                found = True
        if found:
            return
        raise RuntimeError(
            "OpenQP did not write a NACME export in %s while the run "
            "asked for it" % calcdir)

    pairs = _selected_nac_pairs(config)
    if not pairs:
        return
    vectors = []
    for pair in pairs:
        a, b = sorted(pair)
        candidates = []
        ladder_name = _ladder_nac_name(config, a, b)
        if ladder_name is not None:
            candidates.append(ladder_name)
        candidates.append(export_name(config, f'nac_{a + 1}_{b + 1}'))
        vec = None
        for name in candidates:
            vec = _load_matrix(calcdir, name)
            if vec is not None:
                break
        if vec is None:
            raise RuntimeError(
                "OpenQP: NAC pair %r was requested but no export (%s) was "
                "written in %s"
                % (list(pair), ' / '.join(candidates), calcdir))
        vectors.append(vec)
    results['nac'] = np.array(vectors)


def _fill_hess(config, calcdir, results) -> None:
    """Read the Hessian block from the OpenQP result JSON.

    Current OpenQP writes ``<project>.json`` with ``hess`` and
    ``frequency_modes``; older runs wrote a ``<project>.hess.json`` sidecar
    with ``hessian``/``freqs``/``modes``.  A frequency run does not publish
    the fixed-name ``energies`` file, so this reader owns the whole path.
    """
    project = config.project
    hess_data = None
    for name in (f'{project}.hess.json', f'{project}.json'):
        path = os.path.join(calcdir, name)
        if not os.path.exists(path):
            continue
        try:
            with open(path, 'r') as handle:
                hess_data = json.load(handle)
            break
        except (OSError, ValueError):
            continue
    if not isinstance(hess_data, dict):
        return

    hessian = hess_data.get('hessian', hess_data.get('hess', []))
    frequency_modes = hess_data.get('frequency_modes') or {}
    freqs = hess_data.get('freqs', frequency_modes.get('frequencies_cm-1'))
    modes = hess_data.get('modes',
                          frequency_modes.get('normal_mode_eigenvectors'))
    if hessian:
        results['hessian'] = np.array(hessian)
    if freqs is not None:
        results['frequencies'] = np.array(freqs)
    if modes is not None:
        results['norm_mode'] = _as_norm_modes(modes, int(config.natom or 1))

    energy = hess_data.get('energy', None)
    if energy is None:
        return
    istate = (getattr(config, 'target_states', None) or [0])[0]
    if 0 <= istate < len(results['energy']):
        results['energy'][istate] = energy


def _fill_espf_charges(config, calcdir, results) -> None:
    """Read the QM/MM per-state ESPF charge files.

    OpenQP writes ``espf_<ladder>_<root>`` for each differentiated state
    (one charge per line, QM atom order).  A single-ladder run writes
    unlabelled ``espf_<root>``.  A standalone HF/DFT QM/MM run (energy or
    gradient) names its embedded ground state ``espf_0``.  The state order
    is the flat singlet/triplet/quintet ladder this skill reports.
    """
    natom = int(config.natom or 0)
    nstate = int(config.nstate or 1)
    if not natom:
        return
    declared_s, declared_t, declared_q, _, _, _ = _ladder_counts(config)
    offsets = {'s': 0, 't': declared_s, 'q': declared_s + declared_t}
    counts = {'s': declared_s, 't': declared_t, 'q': declared_q}
    charges = np.zeros((nstate, natom))
    filled = False
    for label in ('s', 't', 'q'):
        for root in range(1, counts[label] + 1):
            vector = _load_matrix(calcdir, f'espf_{label}_{root}')
            if vector is None:
                continue
            vector = np.asarray(vector, dtype=float).reshape(-1)
            index = offsets[label] + root - 1
            if vector.size == natom and 0 <= index < nstate:
                charges[index] = vector
                filled = True
    if not filled:
        method = str(getattr(config, 'method', '') or '').lower()
        if method == 'hf':
            vector = _load_matrix(calcdir, 'espf_0')
            if vector is not None:
                vector = np.asarray(vector, dtype=float).reshape(-1)
                if vector.size == natom:
                    charges[0] = vector
                    filled = True
    if not filled:
        for root in range(1, nstate + 1):
            vector = _load_matrix(calcdir, f'espf_{root}')
            if vector is None:
                continue
            vector = np.asarray(vector, dtype=float).reshape(-1)
            if vector.size == natom:
                charges[root - 1] = vector
                filled = True
    if filled:
        results['computed_charges'] = charges


def _fill_resp(config, calcdir, results) -> None:
    """Read post-embedding RESP/ESP-MK charges from the orbital JSON."""
    if str(getattr(config, 'charge_fit', '') or '').lower() != 'resp':
        return
    path = os.path.join(calcdir, f'{config.project}.json')
    if not os.path.exists(path):
        return
    try:
        with open(path, 'r') as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return
    charges = data.get('resp_charges')
    if charges is None:
        return
    vector = np.asarray(charges, dtype=float).reshape(-1)
    if vector.size != int(config.natom or 0):
        return
    results['computed_charges'] = np.repeat(
        vector.reshape(1, -1), int(config.nstate or 1), axis=0)


def _load_matrix(calcdir: str, filename: str):
    """Load a whitespace-delimited numeric export file.

    Parameters
    ----------
    calcdir : str
        Calculation directory.
    filename : str
        Export file name (e.g. 'grad_1', 'dcme').

    Returns
    -------
    np.ndarray or None
        Parsed array, None if the file does not exist or is empty.
    """
    file_path = os.path.join(calcdir, filename)
    if not os.path.exists(file_path):
        return None
    try:
        return np.loadtxt(file_path)
    except ValueError:
        return None


def _read_xyz(xyz_path: str) -> list:
    """Read coordinates from an XYZ file.

    Parameters
    ----------
    xyz_path : str
        Path to the XYZ file.

    Returns
    -------
    list of list of float
        Parsed coordinates.
    """
    coord = []
    with open(xyz_path, 'r') as f:
        lines = f.read().splitlines()

    try:
        natom = int(lines[0].split()[0])
    except (ValueError, IndexError):
        return coord

    for line in lines[2: 2 + natom]:
        parts = line.split()
        if len(parts) >= 4:
            try:
                coord.append([float(parts[1]), float(parts[2]), float(parts[3])])
            except ValueError:
                pass

    return coord


def _read_opt_energy(status_path: str):
    """Read the final energy from the optimization status table.

    Parameters
    ----------
    status_path : str
        Path to opt_status.txt.

    Returns
    -------
    float or None
        Energy of the last optimization step, None if unavailable.
    """
    if not os.path.exists(status_path):
        return None

    with open(status_path, 'r') as f:
        lines = f.read().splitlines()

    for line in reversed(lines):
        parts = line.split()
        if len(parts) >= 2:
            try:
                return float(parts[1])
            except ValueError:
                continue

    return None


def format_results(results: dict, config) -> dict:
    """Format parsed results for output.

    Converts numpy arrays to lists for JSON serialization.

    Parameters
    ----------
    results : dict
        Raw parsed results.
    config : SkillConfig
        Configuration container.

    Returns
    -------
    dict
        Formatted results with numpy arrays converted to lists.
    """
    formatted = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            formatted[key] = value.tolist()
        else:
            formatted[key] = value

    return formatted
