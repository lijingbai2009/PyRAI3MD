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

This module provides the validation functions for the OpenQP skill,
which validate the input config for OpenQP computation,
including the calculation method settings and computing environment settings.

"""

import os


from .config import SkillConfig, Calculation, Environment
from .method import AVAILABLE_METHOD
from .method import PROFILE_METHOD_MAP
from .method import PROFILE_TASK_MAP
from .method import base_method, canonical_method, is_mrsf_method, mrsf_kernel
from .reference import AVAILABLE_BASIS
from .reference import AVAILABLE_FUNCTIONALS
from .reference import AVAILABLE_PROFILES


def validate(config: SkillConfig) -> SkillConfig:
    """Validate the input config for OpenQP computation.

    Bridges between the nested SkillConfig and the flat-dict
    validation functions: extracts a work dict from submodels,
    runs validation, then writes results back.

    Parameters
    ----------
    config : SkillConfig
        Normalized config model.

    Returns
    -------
    SkillConfig
        Validated config model.
    """
    # Molecular (non-periodic) backend: reject periodic runs explicitly
    # instead of silently ignoring the cell. The framework capability
    # gate (schema.validate) also refuses these; this is the
    # standalone/agent-entry backstop.
    _pbc = [int(x) for x in (getattr(config.system, 'pbc', None) or [])]
    if any(_pbc):
        raise ValueError(
            "OpenQP is a molecular (non-periodic) backend and does not "
            "support periodic boundary conditions (pbc=%r); disable pbc "
            "or use a periodic backend (cp2k / xtb / lammps)." % (_pbc,))

    # The NC transverse kernel has no quintet term; refuse it before the
    # generic spin check would report a less precise reason.
    validate_nc_quintet(config.system, config.calculation)

    # A state list that names a triplet is refused before an input file is
    # written, unless the run is the two-manifold kind that can ask for one.
    validate_requested_spins(config.system, is_two_manifold(config.calculation))

    # Spin-orbit runs carry the engine's own preconditions, checked here so an
    # unsupported combination fails at parse time instead of in a remote job.
    validate_soc(config.system, config.calculation)

    # Static-NAC algorithm and per-ladder pair selectors.
    validate_nac_algorithm(config.system, config.calculation)
    validate_per_ladder_nac(config.system, config.calculation)

    # OpenQP 1.4 wires QM/MM prop/data gradients for the S/T ladders only.
    validate_embedded_quintet_gradient(config.system, config.calculation)

    # Build a flat work dict from the submodels that validators touch
    work = {}
    work.update(config.calculation.model_dump())
    work.update(config.environment.model_dump())

    # Validate calculation method settings
    work = validate_method(work)

    # Validate computing environment settings
    work = validate_environment(work)

    # Write results back to the appropriate submodels
    calc_updates = {k: work[k] for k in Calculation.model_fields if k in work}
    env_updates = {k: work[k] for k in Environment.model_fields if k in work}

    return config.model_copy(update={
        'calculation': config.calculation.model_copy(update=calc_updates),
        'environment': config.environment.model_copy(update=env_updates),
    })


def soc_is_requested(calculation) -> bool:
    """True when this run computes spin-orbit coupling.

    Two spellings reach it: the profile a caller names outright, and the
    framework's &md dosoc flag, which the planner also turns into the 'soc'
    jobtype token. Both mean the same run.
    """
    profile = str(getattr(calculation, 'profile', '') or '').lower()
    tokens = set(str(getattr(calculation, 'jobtype', '') or '').lower().split())
    return (profile in ('mrsf_soc', 'mrsf_soc_gradient', 'mrsf_ssc')
            or (profile == 'mrsf_all_in_one'
                and ('soc' in tokens or 'ssc' in tokens))
            or bool(getattr(calculation, 'dosoc', 0)))


def ssc_is_requested(calculation) -> bool:
    """True when this run asks for the SOC+SSC state interaction."""
    profile = str(getattr(calculation, 'profile', '') or '').lower()
    tokens = set(str(getattr(calculation, 'jobtype', '') or '').lower().split())
    return profile == 'mrsf_ssc' or (
        profile == 'mrsf_all_in_one' and 'ssc' in tokens)


def is_two_manifold(calculation) -> bool:
    """True when the run solves and publishes both spin ladders.

    OpenQP does it for a spin-orbit run, and for any run that names a
    gradient on the ladder the deck did not configure; the second case is
    why an explicit grad_t list also earns a triplet row in state_spin.
    """
    return (soc_is_requested(calculation)
            or ssc_is_requested(calculation)
            or bool(getattr(calculation, 'grad_t', None)))


def validate_soc(system, calculation) -> None:
    """Check a spin-orbit run against the rules OpenQP 1.3 enforces.

    The engine reaches both spin manifolds from one triplet ROHF reference and
    refuses a request that cannot be answered that way; each refusal below
    names the constraint the checker reports, so an input that would be
    rejected remotely is rejected at parse time with the same reason.

    Parameters
    ----------
    system : System
        System submodel (state_spin, nstate, ladder sizes).
    calculation : Calculation
        Calculation submodel (profile, method, reference, selectors).

    Raises
    ------
    ValueError
        If a spin-orbit precondition is unmet or an unsupported coupling
        was requested alongside it.
    """
    if not soc_is_requested(calculation):
        return

    method = canonical_method(getattr(calculation, 'method', '') or 'mrsf')
    if not is_mrsf_method(method):
        raise ValueError(
            "openqp: spin-orbit coupling is computed on the MRSF response, "
            "which answers the singlet and triplet ladders from one triplet "
            "ROHF reference; method=%r has no second ladder to couple. Use "
            "method 'mrsf' or an nc-/cv-mrsf variant." % (method,))

    # The triplet ROHF reference is not the system's multiplicity: a molecule
    # like water stays multiplicity 1 (its ground state is what state_spin
    # labels), and the mrsf method forces [scf]multiplicity=3 when the deck is
    # written (input_builder.build_scf_section).  So the reference is checked
    # through the derived scf_type, not through the system.
    scf_type = str(getattr(calculation, 'scf_type', '') or '').lower()
    if scf_type != 'rohf':
        raise ValueError(
            "openqp: spin-orbit coupling needs a triplet ROHF reference, got "
            "scf_type=%r. OpenQP refuses the run with 'SOC requires an ROHF "
            "reference'; the mrsf method derives it, so check the method "
            "rather than setting scf_type by hand." % (scf_type,))

    spins = [int(value) for value in (getattr(system, 'state_spin', None) or [])]
    profile = str(getattr(calculation, 'profile', '') or '').lower()
    tokens = set(str(getattr(calculation, 'jobtype', '') or '').lower().split())
    ssc_on = ssc_is_requested(calculation)
    explicit_soc = (profile in ('mrsf_soc', 'mrsf_soc_gradient')
                    or (profile == 'mrsf_all_in_one' and 'soc' in tokens)
                    or bool(getattr(calculation, 'dosoc', 0)))
    if ssc_on and (0 not in spins or 4 not in spins):
        raise ValueError(
            "openqp: SSC is the singlet-quintet block of the state "
            "interaction, so state_spin %r names no S-Q pair to couple. "
            "Declare at least one singlet (0) and one quintet (4) row."
            % (spins,))
    if explicit_soc and (0 not in spins or 2 not in spins):
        raise ValueError(
            "openqp: spin-orbit coupling is the singlet-triplet block of the "
            "response, so state_spin %r names no pair to couple. Declare at "
            "least one singlet (0) and one triplet (2) row." % (spins,))

    # OpenQP refuses properties.nac=nac whenever SOC/SSC is on: the analytic
    # route is singlet-only and the numerical route has no per-manifold slot.
    # nacme remains available on the prop path; a NAC vector needs SOC off.
    nac_type = str(getattr(calculation, 'nac_type', '') or '').lower()
    coupling_on = soc_is_requested(calculation) or ssc_is_requested(calculation)
    if nac_type == 'nac' and (coupling_on or profile not in (
            'mrsf_all_in_one', 'mrsf_nonadiabatic_dynamics')):
        raise ValueError(
            "openqp: spin-orbit/spin-spin coupling cannot be combined with "
            "NAC vectors; OpenQP refuses properties.nac=nac whenever SOC/SSC "
            "is on (its analytic route is singlet-only). Use nac_type=dcm "
            "(nacme on the prop path with previous-step geometry), or drop "
            "one of the two couplings.")

    # Ladder sizes.  OpenQP sizes each ladder from nstate_s / nstate_t /
    # nstate_q and falls back on [tdhf] nstate when unset; a declared state
    # needs a converged root in its ladder.
    declared_s = spins.count(0)
    declared_t = spins.count(2)
    declared_q = spins.count(4)
    nstate_s = int(getattr(system, 'nstate_s', 0) or 0)
    nstate_t = int(getattr(system, 'nstate_t', 0) or 0)
    nstate_q = int(getattr(system, 'nstate_q', 0) or 0)
    checks = [('nstate_s', nstate_s, declared_s)]
    if explicit_soc or declared_t:
        checks.append(('nstate_t', nstate_t, declared_t))
    if ssc_on or declared_q:
        checks.append(('nstate_q', nstate_q, declared_q))
    for name, size, declared in checks:
        if size and size < declared:
            raise ValueError(
                "openqp: %s = %d converges fewer roots than state_spin "
                "declares for that ladder (%d). Every declared state needs a "
                "row; raise %s or drop the state." % (name, size, declared, name))
    grad_checks = [('grad_s', getattr(calculation, 'grad_s', None),
                    nstate_s or declared_s)]
    if explicit_soc or declared_t:
        grad_checks.append(('grad_t', getattr(calculation, 'grad_t', None),
                            nstate_t or declared_t))
    if ssc_on or declared_q:
        grad_checks.append(('grad_q', getattr(calculation, 'grad_q', None),
                            nstate_q or declared_q))
    for name, roots, size in grad_checks:
        for root in roots or []:
            if int(root) > size:
                raise ValueError(
                    "openqp: %s names response root %d but that ladder "
                    "converges %d root(s). Roots count from 1 (root 0 is the "
                    "internal MRSF reference), so raise the ladder's nstate or "
                    "drop the root." % (name, int(root), size))


def validate_requested_spins(system, two_manifold=False) -> None:
    """Refuse a state list whose labels the written input cannot ask for.

    `state_spin` says per row what that row is: 0 a singlet, 2 a triplet. A 2 in a
    singlet system is a request for one surface of each spin, which is what a
    singlet-triplet crossing search reads. A single-block input carries one spin line
    for the whole calculation - `[tdhf]multiplicity=1` for the mrsf method and no
    multiplicity line at all otherwise, which is OpenQP's singlet block - so every
    row that comes back is a singlet root however the list was written, and the row
    count still matches. A search handed two singlets labelled S and T does not land
    on the wrong crossing; it lands on a crossing between surfaces it never sampled,
    and nothing downstream can see the difference.

    OpenQP 1.3 answers both blocks from one deck when the run is a two-manifold
    one: the driver solves the other ladder by switching [tdhf]multiplicity and
    sizes each from nstate_s / nstate_t, publishing `energies_s` and `energies_t`
    separately. That is what a spin-orbit run asks for, so a triplet row is
    legitimate there and the refusal would block the feature it was written to
    protect. It still applies to every single-block run.
    """
    spins = [int(value) for value in (getattr(system, 'state_spin', None) or [])]
    multiplicity = int(getattr(system, 'multiplicity', 1) or 1)
    if multiplicity == 1 and 2 in spins and not two_manifold:
        raise ValueError(
            "openqp: state_spin %r names a triplet row while multiplicity is 1, and "
            "the input asks the engine for one spin block only "
            "([tdhf]multiplicity=1 for mrsf, no multiplicity line otherwise), so "
            "every state returned is a singlet root and the triplet row would be a "
            "mislabelled singlet rather than a second surface. Ask for a "
            "two-manifold run (profile mrsf_soc, or &md dosoc, or an explicit "
            "grad_t list), or drop the triplet row" % (spins,))


def _static_nac(calculation) -> bool:
    """True when this run asks for static NAC vectors."""
    profile = str(getattr(calculation, 'profile', '') or '').lower()
    nac_type = str(getattr(calculation, 'nac_type', '') or '').lower()
    if nac_type == 'dcm':
        return False
    if profile == 'mrsf_nac':
        return True
    if profile in ('mrsf_all_in_one', 'mrsf_nonadiabatic_dynamics'):
        return nac_type == 'nac'
    return False


def validate_nc_quintet(system, calculation) -> None:
    """Refuse a quintet target on the NC-only kernel.

    The NC transverse kernel carries no quintet term; OpenQP names the
    boundary itself.  CV and nc-CV (cv4os_full, optionally with the Q and
    P-Q kernels) admit the quintet ladder.
    """
    method = canonical_method(getattr(calculation, 'method', '') or 'mrsf')
    if mrsf_kernel(method) != 'nc':
        return
    spins = [int(value) for value in (getattr(system, 'state_spin', None) or [])]
    nstate_q = int(getattr(system, 'nstate_q', 0) or 0)
    grad_q = getattr(calculation, 'grad_q', None) or []
    if 4 in spins or nstate_q or grad_q:
        raise ValueError(
            "openqp: nc-MRSF quintet targets are not admitted: the NC "
            "transverse kernel has no quintet term. Use cv-mrsf or "
            "nc-cv-mrsf for a quintet, or drop the quintet row.")


def validate_nac_algorithm(system, calculation) -> None:
    """Check an explicit analytical static-NAC request against engine scope."""
    if not _static_nac(calculation):
        return
    algorithm = str(getattr(calculation, 'nac_algorithm', '') or '').strip().lower()
    if algorithm != 'analytical':
        return

    method = canonical_method(getattr(calculation, 'method', '') or 'mrsf')
    if not is_mrsf_method(method):
        raise ValueError(
            "openqp: analytical NAC requires the MRSF response; got "
            "method=%r." % (method,))

    if str(getattr(calculation, 'nac_type', '') or '').lower() == 'dcm':
        raise ValueError(
            "openqp: nac_type 'dcm' is the NACME overlap workflow; it has "
            "no analytical NAC vector. Use nac_algorithm='numerical' or drop "
            "dcm.")

    def _flag(value):
        if isinstance(value, str):
            return value.strip().lower() not in ('', 'none', 'false', '0', 'no', 'off')
        return bool(value)

    embedded = any(_flag(getattr(system, key, None)) for key in
                   ('embedding', 'point_charges', 'external_potential',
                    'external_field_file'))
    if embedded:
        raise ValueError(
            "openqp: automatic full-system analytical NAC is qualified for "
            "gas phase only; this run carries a QM/MM embedding.")
    if int(getattr(calculation, 'scal_rel', 0) or 0) > 0:
        raise ValueError(
            "openqp: the analytic relativistic NAC derivative is "
            "unavailable; use scal_rel=0 or nac_algorithm='numerical'.")
    if int(getattr(system, 'nstate', 1) or 1) < 2:
        raise ValueError(
            "openqp: analytical NAC requires at least two states; raise "
            "nstate or use nac_algorithm='numerical'.")
    functional = str(getattr(calculation, 'functional', '') or '').lower()
    if mrsf_kernel(method) in ('cv', 'nc-cv') and functional != 'bhhlyp':
        raise ValueError(
            "openqp: the qualified static CV analytical NAC uses full-range "
            "BHHLYP; got functional=%r. Use bhhlyp or "
            "nac_algorithm='numerical'." % (functional,))


def validate_per_ladder_nac(system, calculation) -> None:
    """Check the per-ladder static-NAC split used by a two-manifold run.

    OpenQP 1.4 reads `nac_s` / `nac_t` / `nac_q` state pairs on the
    prop/data paths.  The skill writes them only for a two-manifold run,
    where every export is ladder-labelled.  A pair must stay inside one
    ladder (cross-spin pairs are SOC/SSC channels), the quintet ladder has
    no NAC route, and the analytic driver implements the singlet ladder
    only.
    """
    if not is_two_manifold(calculation):
        return
    if not _static_nac(calculation):
        return

    spins = [int(value) for value in (getattr(system, 'state_spin', None) or [])]
    counts = {'s': spins.count(0), 't': spins.count(2), 'q': spins.count(4)}
    sizes = {label: int(getattr(system, 'nstate_' + label, 0) or counts[label])
             for label in ('s', 't', 'q')}
    offsets = {'s': 0, 't': sizes['s'], 'q': sizes['s'] + sizes['t']}

    pairs = [list(pair) for pair in
             (getattr(calculation, 'target_nac_pair', None) or [])
             if len(pair) == 2]
    if not pairs:
        pairs = [list(pair) for pair in (getattr(system, 'nac_pair_map', None) or [])
                 if len(pair) == 2]

    algorithm = str(getattr(calculation, 'nac_algorithm', '') or '').strip().lower()
    for pair in pairs:
        a, b = sorted(int(value) for value in pair)
        labels = []
        for index in (a, b):
            if index < offsets['s'] + sizes['s']:
                labels.append('s')
            elif index < offsets['q']:
                labels.append('t')
            elif index < offsets['q'] + sizes['q']:
                labels.append('q')
            else:
                raise ValueError(
                    "openqp: NAC pair %r names state %d outside the declared "
                    "ladders (%d singlet, %d triplet, %d quintet)."
                    % (pair, index, sizes['s'], sizes['t'], sizes['q']))
        if labels[0] != labels[1]:
            raise ValueError(
                "openqp: NAC pair %r spans two spin ladders; a cross-ladder "
                "pair is an SOC/SSC channel, not a NAC vector. Declare the "
                "pair inside one ladder or move it to the coupling channel."
                % (pair,))
        label = labels[0]
        if label == 'q':
            raise ValueError(
                "openqp: quintet static NAC vectors are not implemented; "
                "drop the quintet NAC pair or use an S/T overlap-coupling "
                "workflow.")
        if label == 't' and algorithm == 'analytical':
            raise ValueError(
                "openqp: analytical NAC implements the singlet ladder only; "
                "a triplet-ladder pair needs nac_algorithm='numerical'.")
        roots = [index - offsets[label] + 1 for index in (a, b)]
        if max(roots) > sizes[label]:
            raise ValueError(
                "openqp: NAC pair %r asks for %s-ladder root %d but that "
                "ladder converges %d root(s)."
                % (pair, label, max(roots), sizes[label]))


def validate_embedded_quintet_gradient(system, calculation) -> None:
    """Refuse a quintet gradient on the embedded prop/data path.

    OpenQP's QM/MM gradient hook is connected for `grad_s` / `grad_t`
    only; requesting the quintet ladder there stops the run with
    "QM/MM prop/data gradients are wired for grad_s/grad_t only".
    """
    profile = str(getattr(calculation, 'profile', '') or '').lower()
    if profile not in ('mrsf_all_in_one', 'mrsf_nonadiabatic_dynamics'):
        return

    def _flag(value):
        if isinstance(value, str):
            return value.strip().lower() not in ('', 'none', 'false', '0', 'no', 'off')
        return bool(value)

    embedded = any(_flag(getattr(system, key, None)) for key in
                   ('embedding', 'point_charges', 'external_potential',
                    'external_field_file'))
    if not embedded:
        return

    n_s = int(getattr(system, 'nstate_s', 0) or 0)
    n_t = int(getattr(system, 'nstate_t', 0) or 0)
    roots = list(getattr(calculation, 'grad_q', None) or [])
    roots += [int(state) - n_s - n_t + 1
              for state in (getattr(calculation, 'target_states', None) or [])
              if int(state) >= n_s + n_t]
    if roots:
        raise ValueError(
            "openqp: QM/MM prop/data gradients are wired for grad_s/grad_t "
            "only; grad_q is not connected yet. Drop the quintet gradient "
            "(the SSC coupling and its energy still come from the same "
            "run), or run that ladder separately with runtype=grad.")


def validate_method(data: dict) -> dict:
    """Verify that the profile, method, basis, and functional are valid.

    Parameters
    ----------
    data : dict
        Configuration dictionary.

    Returns
    -------
    dict
        Updated configuration with validated fields.
    """
    profile = data['profile'].lower()
    method = canonical_method(data['method'])
    basis = data['basis'].lower().replace(' ', '')
    basis_segments = [segment for segment in basis.split(';') if segment]
    functional = data['functional'].lower().replace(' ', '')

    if profile not in AVAILABLE_PROFILES:
        raise ValueError(f"Unsupported profile: {profile}")

    if base_method(method) not in AVAILABLE_METHOD:
        raise ValueError(f"Unsupported method: {method}")

    if not basis_segments:
        raise ValueError("basis must not be empty")
    for segment in basis_segments:
        if segment not in AVAILABLE_BASIS:
            raise ValueError(
                f"Unsupported basis: {segment} (in '{basis}')")

    if functional not in AVAILABLE_FUNCTIONALS:
        raise ValueError(f"Unsupported functional: {functional}")

    data['profile'] = profile
    data['method'] = method
    data['basis'] = basis
    data['functional'] = functional

    # Check profile-method compatibility.  Every MRSF kernel spelling
    # shares the mrsf_* profiles; base_method maps the variants back.
    base = base_method(method)
    expected_method = PROFILE_METHOD_MAP.get(profile)
    if expected_method and expected_method != base:
        raise ValueError(
            f"Profile '{profile}' requires method '{expected_method}', "
            f"but method '{method}' was specified."
        )

    # Check method capability for the profile's task
    task = _profile_to_task(profile)
    if not AVAILABLE_METHOD[base].get(task, False):
        raise ValueError(
            f"Method '{method}' does not support task '{task}' "
            f"(required by profile '{profile}')."
        )

    # Functional requirements per method:
    # hf takes no functional; tddft/mrsf require an exchange-correlation functional.
    if base == 'hf' and functional:
        raise ValueError("hf method does not use a functional.")

    if base in ('tddft', 'mrsf') and not functional:
        raise ValueError(f"Method '{method}' requires a functional.")

    nccv = bool(data.get('nccv'))
    if nccv and method not in ('mrsf', 'nc-cv-mrsf'):
        raise ValueError(
            "nccv=true selects nc-cv-mrsf; got method='%s'." % method)

    scal_rel = int(data.get('scal_rel', 0) or 0)
    if scal_rel not in (0, 1, 2, 3):
        raise ValueError(
            "scal_rel must be 0 (none), 1 (DKH1), 2 (DKH2) or 3 (X2C); "
            "got %r." % (scal_rel,))
    tokens = set(str(data.get('jobtype', '') or '').lower().split())
    if scal_rel and (tokens & {'gradient', 'nac', 'md', 'optimize',
                               'nonadiabatic_dynamics'}):
        raise ValueError(
            "OpenQP does not provide analytic gradients/NAC when scal_rel>0 "
            "(DKH/X2C); use scal_rel=0 for a derivative run.")
    if scal_rel == 3:
        ecp_markers = ('-pp', 'def2-ecp', 'lanl2dz', 'stuttgart-rlc')
        if any(any(marker in segment for marker in ecp_markers)
               for segment in basis_segments):
            raise ValueError(
                "X2C + ECP is not available; use DKH2 (scal_rel=2) with the "
                "matching SO-ECP basis, or an all-electron X2C basis.")

    # NAC support: OpenQP computes numerical NAC vectors for mrsf.
    nac_type = data.get('nac_type', '')
    # `dcm` (NACME) continues from the previous step's geometry/orbitals.
    # The prop/data all-in-one path and the dynamics path write that
    # previous step; a one-shot *_nac profile has no such step.
    if nac_type == 'dcm' and profile not in ('mrsf_all_in_one',
                                            'mrsf_nonadiabatic_dynamics'):
        raise ValueError(
            "openqp: nac_type 'dcm' needs a previous step; use the prop/data "
            "all-in-one path or the dynamics profile that writes one, or "
            "nac_type 'nac' for a numerical NAC vector.")
    if (not is_mrsf_method(method) and nac_type == 'nac'
            and profile.endswith(('_nac', '_nonadiabatic_dynamics'))):
        raise ValueError(
            f"OpenQP supports NAC vector calculations only for the "
            f"mrsf method, got method='{method}'."
        )

    return data


def validate_environment(data: dict) -> dict:
    """Verify the computing environment settings.

    Parameters
    ----------
    data : dict
        Configuration dictionary.

    Returns
    -------
    dict
        Updated configuration with validated environment.
    """
    thread = data['thread']
    scratch_path = data.get('scratch_path', '')
    use_mpi = data.get('use_mpi', False)
    nproc = data.get('openqp_nproc', 1)

    # The OpenQP install root is no longer a skill setting: the `openqp`
    # command resolves liboqp from the active interpreter's site-packages.
    # The thread count is not checked here (#306): the machine this run
    # lands on is not the one that parsed the input, and oversubscription
    # is allowed, so the framework does the arithmetic and warns instead
    # of failing the job (workflow/dispatch/scheduler.py).

    # Check MPI settings
    if use_mpi and nproc < 1:
        raise ValueError(f"use_mpi requires openqp_nproc >= 1, got {nproc}.")

    # Check scratch path
    if scratch_path:
        scratch_path = os.path.expanduser(scratch_path)
        if not os.path.exists(scratch_path):
            try:
                os.makedirs(scratch_path)
            except Exception as e:
                raise ValueError(f"Failed to create scratch path {scratch_path}: {e}")

    return data


def _profile_to_task(profile: str) -> str:
    """Extract the task name from a profile string.

    All OpenQP profiles use the '<method>_<task>' naming, so the task
    is always the suffix after the first underscore
    (e.g. tddft_geometry_optimization -> geometry_optimization).

    Parameters
    ----------
    profile : str
        Profile name like 'tddft_energy'.

    Returns
    -------
    str
        Task name like 'energy'.
    """
    mapped = PROFILE_TASK_MAP.get(profile)
    if mapped:
        return mapped
    parts = profile.split('_', 1)
    if len(parts) == 2:
        task = parts[1]
        # A trailing `_gradient` is a modifier on a task, not a task of its
        # own: `mrsf_soc_gradient` asks for the spin-orbit couplings and the
        # gradients with them, and the capability the method has to answer is
        # `soc`.  `gradient` on its own stays the task it always was.
        if task.endswith('_gradient') and task != 'gradient':
            task = task[:-len('_gradient')]
        return task
    return profile
