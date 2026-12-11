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

This module provides the normalization functions for the OpenQP skill,
including verification of electronic structure, state numbers, state
spins, and derivation of SCF/TD calculation types.

"""


from .config import SkillConfig, System, Calculation, Properties
from .method import base_method, canonical_method, is_mrsf_method, mrsf_kernel
from .reference import DEFAULT_CONVERGENCE
from .reference import STATE_LABEL
from .reference import PERIODIC_TABLE


def normalize(config: SkillConfig) -> SkillConfig:
    """Normalize the input config for OpenQP computation.

    Bridges between the nested SkillConfig and the flat-dict
    verify_* functions: extracts a work dict from submodels,
    runs verification, then writes results back.

    Parameters
    ----------
    config : SkillConfig
        Raw validated config.

    Returns
    -------
    SkillConfig
        Normalized config with derived fields populated.
    """
    # Build a flat work dict from the submodels that verify_* touch
    work = {}
    work.update(config.system.model_dump())
    work.update(config.calculation.model_dump())
    work.update(config.properties.model_dump())

    # Canonical method spelling and the legacy nccv alias
    work = derive_method(work)

    # Verify the electronic structure of the system
    work = verify_electronic_structure(work)

    # Verify the state spin and build state labels, NAC and SOC pair maps
    work = verify_state_num(work)
    work = verify_state_spin(work)

    # Resolve the spin-ladder sizes and the spin-orbit run options
    work = derive_soc_settings(work)

    # Derive SCF and TD calculation types from method and multiplicity
    work = derive_scf_type(work)
    work = derive_td_type(work)
    work = derive_functional(work)
    work = derive_nac_type(work)
    work = resolve_analytic_conv(work)

    # Write results back to the appropriate submodels
    system_updates = {k: work[k] for k in System.model_fields if k in work}
    calc_updates = {k: work[k] for k in Calculation.model_fields if k in work}
    props_updates = {k: work[k] for k in Properties.model_fields if k in work}

    return config.model_copy(update={
        'system': config.system.model_copy(update=system_updates),
        'calculation': config.calculation.model_copy(update=calc_updates),
        'properties': config.properties.model_copy(update=props_updates),
    })


def derive_method(data: dict) -> dict:
    """Canonicalize the method and fold the legacy nccv alias into it.

    OpenQP 1.4 takes the MRSF kernel as a [tdhf] type alias, so the
    skill carries it on the method: 'mrsf', 'nc-mrsf', 'cv-mrsf' or
    'nc-cv-mrsf'.  `nccv=true` is the older nc-cv spelling and keeps
    working by selecting 'nc-cv-mrsf'; the flag is written back so the
    builder/parser branches that still read it stay in agreement.

    Parameters
    ----------
    data : dict
        Configuration dictionary.

    Returns
    -------
    dict
        Updated configuration with the canonical method and nccv.
    """
    method = canonical_method(data.get('method') or 'tddft')
    nccv = bool(data.get('nccv'))

    if nccv:
        if method == 'mrsf':
            method = 'nc-cv-mrsf'
        elif method != 'nc-cv-mrsf':
            raise ValueError(
                "nccv=true selects nc-cv-mrsf, an MRSF kernel; got "
                "method=%r. Use method 'mrsf' (with nccv=true), "
                "'nc-cv-mrsf', or drop nccv." % (method,))

    data['method'] = method
    data['nccv'] = method == 'nc-cv-mrsf'
    return data


def verify_electronic_structure(data: dict) -> dict:
    """Verify that the multiplicity is compatible with the number of electrons.

    Parameters
    ----------
    data : dict
        Configuration dictionary.

    Returns
    -------
    dict
        Updated configuration with electron counts.
    """
    atoms = data['atoms']
    coordinates = data['coordinates']
    charges = data['charges']
    multiplicity = data['multiplicity']

    if len(atoms) != len(coordinates):
        raise ValueError("The number of atoms and coordinates do not match.")
    else:
        data['natom'] = len(atoms)

    num_electrons = sum(PERIODIC_TABLE.get(sym, 0) for sym in atoms) - charges
    unpaired_electrons = multiplicity - 1

    if unpaired_electrons < 0:
        raise ValueError("Multiplicity must be at least 1.")

    na = (num_electrons + unpaired_electrons) / 2
    nb = (num_electrons - unpaired_electrons) / 2

    if not na.is_integer() or not nb.is_integer():
        raise ValueError("Multiplicity is incompatible with total electron count (parity mismatch).")
    else:
        data['total_electron'] = int(num_electrons)
        data['nalpha'] = int(na)
        data['nbeta'] = int(nb)

    return data


def verify_state_num(data: dict) -> dict:
    """Verify and normalize state-related configuration.

    Parameters
    ----------
    data : dict
        Configuration dictionary.

    Returns
    -------
    dict
        Updated configuration with state info normalized.
    """
    nstate = data['nstate']
    state_spin = data['state_spin']
    multiplicity = data['multiplicity']
    target_states = data['target_states']
    target_nac_pair = data['target_nac_pair']
    target_soc_pair = data['target_soc_pair']

    if nstate < 1:
        raise ValueError("nstate must be at least 1.")

    if len(target_states) == 0:
        target_states = [0]

    target_states = list(set(target_states))

    if max(target_states) + 1 > nstate:
        raise ValueError("target_states must be less than nstate.")

    if len(target_states) > nstate:
        raise ValueError("The number of target states cannot exceed nstate.")

    valid_nac_pair = []
    for pair in target_nac_pair:
        if len(pair) != 2:
            continue
        a, b = pair
        if not (0 <= a < nstate and 0 <= b < nstate):
            raise ValueError("target_nac_pair contains invalid state indices.")
        else:
            valid_nac_pair.append(pair)

    valid_soc_pair = []
    for pair in target_soc_pair:
        if len(pair) != 2:
            continue
        a, b = pair
        if not (0 <= a < nstate and 0 <= b < nstate):
            raise ValueError("target_soc_pair contains invalid state indices.")
        else:
            valid_soc_pair.append(pair)

    if len(state_spin) == 0:
        state_spin = [multiplicity - 1] * nstate

    # `nstate` is the calculation ladder written to [tdhf]; `state_spin`
    # is the declared ladder the framework follows and the reader
    # reports (ci/spin in a framework run, the state list of a standalone
    # input).  The two are separate declarations: a run may converge more
    # roots than the framework extracts, so their lengths are not
    # required to agree.  Only the declared ladder's first row is pinned
    # to the system multiplicity.
    if state_spin[0] != multiplicity - 1:
        raise ValueError("The first state spin does not match the multiplicity of the system.")

    # Rows this skill reports to the framework: the declared ladder, not
    # the calculation ladder.
    declared = len(state_spin)

    data['target_states'] = target_states
    data['target_nac_pair'] = valid_nac_pair
    data['target_soc_pair'] = valid_soc_pair
    data['state_spin'] = state_spin
    data['energy'] = [0.0] * declared
    data['dipole'] = [[0.0, 0.0, 0.0]] * declared
    data['excitation'] = [0.0] * declared
    # The transition pairs are declared upstream (`schema/normalize.py`) and
    # read through here: rebuilding them per skill is what produced the
    # self-pair row, and this skill's state-to-ground restriction is enforced
    # where the values are read, not by inventing a pair for every state
    # (#448).
    declared_transition = [list(pair) for pair in
                           (data.get('transition_pair') or [])
                           if len(pair) == 2]
    # A framework run declares the pairs (`schema/normalize.py`); a standalone
    # input that declares none gets the state-to-ground convention this
    # skill's reader can actually answer - and it starts at state 1, because
    # the old `range(nstate)` opened with the self pair (0, 0).  The ladder
    # here is the declared one: the calculation's extra roots are not part of
    # the states this skill reports.
    data['transition_pair'] = (declared_transition
                              or [[0, i] for i in range(1, declared)])
    # One placeholder row per declared transition pair: sizing these by
    # the state ladder promised a row for a pair nobody declared (#448).
    npair = len(data['transition_pair'])
    data['osc_strength'] = [0.0] * npair
    data['transition_dipole'] = [[0.0, 0.0, 0.0]] * npair
    data['gradient'] = [[[0.0, 0.0, 0.0]]] * declared

    return data


def _jobtype_tokens(data: dict) -> set:
    """Canonical jobtype tokens carried by the request."""
    return {token for token in
            str(data.get('jobtype', '') or '').lower().split() if token}


def _ssc_requested(data: dict) -> bool:
    """True when this request asks for the SOC+SSC state interaction."""
    profile = str(data.get('profile', '') or '').lower()
    return profile == 'mrsf_ssc' or 'ssc' in _jobtype_tokens(data)


def verify_state_spin(data: dict) -> dict:
    """Verify state spin consistency and build pair maps.

    Parameters
    ----------
    data : dict
        Configuration dictionary.

    Returns
    -------
    dict
        Updated configuration with spin-derived fields.
    """
    natom = data['natom']
    multiplicity = data['multiplicity']
    state_spin = data['state_spin']

    # The NC transverse kernel has no quintet term; name that boundary
    # here rather than letting the 0/2 vocabulary report it.
    if mrsf_kernel(data.get('method', 'hf')) == 'nc' and 4 in state_spin:
        raise ValueError(
            "openqp: nc-MRSF quintet targets are not admitted: the NC "
            "transverse kernel has no quintet term. Use cv-mrsf or "
            "nc-cv-mrsf for a quintet, or drop the quintet row.")

    # singlet system.  A quintet row is a legitimate SSC request; a plain
    # singlet-triplet run keeps the historical 0/2 vocabulary.
    if multiplicity == 1:
        allowed = {0, 2} | ({4} if _ssc_requested(data) else set())
        if any(int(spin) not in allowed for spin in state_spin):
            raise ValueError(
                "For a singlet system, state spins must be 0 (singlet) or 2 "
                "(triplet)%s."
                % (", or 4 (quintet) for an SSC request"
                   if _ssc_requested(data) else ""))

    # non-singlet system
    else:
        if any(s != state_spin[0] for s in state_spin):
            raise ValueError("All state spins must be identical for non-singlet systems.")

    # The skill's canonical order is ascending 2S, but permuting the ladder
    # re-numbers every declared pair, and the framework indexes the returned
    # rows by the declaration's order (`workflow/integrator/fssh.py`). A
    # standalone input may still be sorted - the skill validating the agent's
    # own state numbers - but with a declaration present the order is checked,
    # never changed (#448).
    spins = [int(x) for x in state_spin]
    # Every pair the input named anywhere: this is only the witness for "is
    # the ladder in the order the pairs were counted in", and a pair that
    # appears on one side only still proves the indices were fixed.
    order_pairs = [list(pair) for pair in
                   (list(data.get('coupling') or [])
                    + list(data.get('nac_pair_map') or [])
                    + list(data.get('soc_pair_map') or [])
                    + list(data.get('ssc_pair_map') or []))
                   if len(pair) == 2]
    declared = [list(pair) for pair in
                (data.get('coupling') or []) if len(pair) == 2]
    if not declared:
        declared = ([list(pair) for pair in (data.get('nac_pair_map') or [])
                     if len(pair) == 2]
                    + [list(pair) for pair in (data.get('soc_pair_map') or [])
                       if len(pair) == 2]
                    + [list(pair) for pair in (data.get('ssc_pair_map') or [])
                       if len(pair) == 2])
    if order_pairs and spins != sorted(spins):
        raise ValueError(
            "OpenQP orders states by ascending 2S; the input state_spin %r is"
            " not, and this run declares state pairs %r. Sort the state list"
            " in the input: re-ordering it here would permute the declared"
            " pairs and address the reported rows by an index other than the"
            " one the declaration used." % (spins, order_pairs))
    data['state_spin'] = spins if order_pairs else sorted(spins)
    # One label per declared state; the calculation's extra roots are not
    # reported, so `nstate` does not size this list.
    data['state_label'] = [STATE_LABEL[spin] for spin in data['state_spin']]

    # Pair maps.  The framework declares the pairs it wants coupled
    # through `coupling` (synced per step), and its integrators index the
    # returned NAC/SOC rows by the maps it derives from that declaration
    # (schema/normalize.py:239-268).  Rebuilding the full cross product of
    # state_spin here would hand those consumers rows in an order they do
    # not expect: for two singlets and two triplets the framework asks for
    # one SOC pair while the cross product produces four.  So classify the
    # declared pairs the same way the framework does, and only fall back to
    # the cross product when nothing was declared (a standalone input that
    # wants every cross-spin pair on the coupling surface).
    if declared:
        nac_pairs, soc_pairs, ssc_pairs = classify_spin_pairs(
            declared, data['state_spin'])
        preset_nac = [list(pair) for pair in (data.get('nac_pair_map') or [])
                      if len(pair) == 2]
        # The framework classifies every cross-spin pair as SOC today, so a
        # declared S-Q pair may arrive inside soc_pair_map; compare only the
        # S-T rows it actually owns and keep S-Q on the SSC channel.
        preset_soc = [list(pair) for pair in (data.get('soc_pair_map') or [])
                      if len(pair) == 2
                      and _pair_spins(pair, data['state_spin']) == {0, 2}]
        preset_ssc = [list(pair) for pair in
                      (data.get('ssc_pair_map') or []) if len(pair) == 2]
        if (preset_nac and preset_nac != nac_pairs) or \
                (preset_soc and preset_soc != soc_pairs) or \
                (preset_ssc and preset_ssc != ssc_pairs):
            raise ValueError(
                "molecule.coupling %r and the declared pair maps "
                "nac_pair_map=%r soc_pair_map=%r ssc_pair_map=%r are one "
                "statement and these two disagree; fix one side."
                % (declared, preset_nac, preset_soc, preset_ssc))
    else:
        nac_pairs, soc_pairs, ssc_pairs = build_spin_pair_maps(
            data['state_spin'])
    data['coupling'] = [list(pair) for pair in declared] or \
        [list(pair) for pair in nac_pairs] + \
        [list(pair) for pair in soc_pairs] + \
        [list(pair) for pair in ssc_pairs]

    data['nac_pair_map'] = nac_pairs
    data['soc_pair_map'] = soc_pairs
    data['ssc_pair_map'] = ssc_pairs
    data['nnac'] = len(nac_pairs)
    data['nsoc'] = len(soc_pairs)
    data['nac'] = [[[0.0, 0.0, 0.0]] * natom] * len(nac_pairs)
    data['soc'] = [[0.0]] * len(soc_pairs)
    data['ssc'] = [0.0] * len(ssc_pairs)

    return data


def _pair_spins(pair, state_spin):
    """Spin labels of a declared state pair, empty for an invalid index."""
    try:
        return {int(state_spin[int(pair[0])]), int(state_spin[int(pair[1])])}
    except (IndexError, TypeError, ValueError):
        return set()


def classify_spin_pairs(pairs, state_spin):
    """Split declared coupling pairs into NAC, SOC and SSC channels.

    Same spin is a nonadiabatic coupling, 0<->2 is the S-T SOC block and
    0<->4 is the S-Q spin-spin block.  T-Q/Q-Q pairs are part of the SI
    data but have no per-pair result channel in this skill yet, so they
    are not emitted as SOC/SSC rows.

    Returns
    -------
    tuple of (list, list, list)
        (nac_pairs, soc_pairs, ssc_pairs), each in declaration order.
    """
    nac_pairs = []
    soc_pairs = []
    ssc_pairs = []
    for pair in pairs:
        first, second = pair[0], pair[1]
        if not (0 <= first < len(state_spin)
                and 0 <= second < len(state_spin)):
            nac_pairs.append(pair)
            continue
        if state_spin[first] == state_spin[second]:
            nac_pairs.append(pair)
            continue
        labels = {int(state_spin[first]), int(state_spin[second])}
        if labels == {0, 2}:
            soc_pairs.append(pair)
        elif labels == {0, 4}:
            ssc_pairs.append(pair)
    return nac_pairs, soc_pairs, ssc_pairs


def derive_soc_settings(data: dict) -> dict:
    """Resolve the spin-ladder sizes and the spin-orbit run options.

    `nstate_s` / `nstate_t` size the singlet and triplet ladders of a
    two-manifold run.  Left at 0 they take the number of states of that
    spin the input declares, so the common case needs no second count;
    a value given by the user is kept as-is and checked in validate.
    `soc_2e` arrives as None when the input says nothing, and takes
    OpenQP's own default of 1 (the two-electron mean-field term on).

    Parameters
    ----------
    data : dict
        Configuration dictionary, after the state spin is settled.

    Returns
    -------
    dict
        Updated configuration with nstate_s, nstate_t and soc_2e set.
    """
    state_spin = data.get('state_spin') or []
    for label, spin in (('nstate_s', 0), ('nstate_t', 2), ('nstate_q', 4)):
        if not data.get(label):
            data[label] = state_spin.count(spin)

    if data.get('soc_2e') is None:
        data['soc_2e'] = 1
    data['dosoc'] = 1 if data.get('dosoc') else 0

    return data


def build_spin_pair_maps(state_spin):
    """Build the NAC, SOC and SSC pair maps from the state spins.

    Parameters
    ----------
    state_spin : list of int
        Spin quantum number (2S) for each state.

    Returns
    -------
    tuple of (list, list, list)
        NAC, S-T SOC and S-Q SSC pair maps.
    """
    nac_pair_map = []
    soc_pair_map = []
    ssc_pair_map = []

    M = len(state_spin)

    for i in range(M):
        for j in range(i + 1, M):
            if state_spin[i] == state_spin[j]:
                nac_pair_map.append([i, j])
            elif {int(state_spin[i]), int(state_spin[j])} == {0, 2}:
                soc_pair_map.append([i, j])
            elif {int(state_spin[i]), int(state_spin[j])} == {0, 4}:
                ssc_pair_map.append([i, j])

    return nac_pair_map, soc_pair_map, ssc_pair_map


def derive_scf_type(data: dict) -> dict:
    """Derive the OpenQP [scf]type from method and multiplicity.

    Rules:
    - mrsf: always rohf with a triplet reference (multiplicity=3 is
      enforced by the input builder).
    - multiplicity == 1: rhf
    - multiplicity > 1: rohf

    An explicitly provided scf_type is kept unless the mrsf method
    forces rohf.

    Parameters
    ----------
    data : dict
        Configuration dictionary.

    Returns
    -------
    dict
        Updated configuration with derived scf_type.
    """
    method = data['method']
    multiplicity = data['multiplicity']
    scf_type = data.get('scf_type', '').lower()

    if is_mrsf_method(method):
        data['scf_type'] = 'rohf'
    elif scf_type in ('rhf', 'rohf', 'uhf'):
        data['scf_type'] = scf_type
    elif multiplicity == 1:
        data['scf_type'] = 'rhf'
    else:
        data['scf_type'] = 'rohf'

    return data


def derive_td_type(data: dict) -> dict:
    """Derive the OpenQP [tdhf]type from the method.

    Rules:
    - mrsf: always mrsf
    - tddft: rpa or tda (default tda)
    - hf: no tdhf section, td_type is irrelevant

    Parameters
    ----------
    data : dict
        Configuration dictionary.

    Returns
    -------
    dict
        Updated configuration with derived td_type.
    """
    method = data['method']
    td_type = data.get('td_type', 'tda').lower()

    if is_mrsf_method(method):
        # OpenQP 1.4 accepts each kernel spelling as a [tdhf] type alias
        # and expands it into the kernel switches itself.
        data['td_type'] = method
    elif method == 'tddft':
        if td_type not in ('rpa', 'tda'):
            raise ValueError(f"tddft method requires td_type rpa or tda, got '{td_type}'.")
        data['td_type'] = td_type
    else:
        data['td_type'] = ''

    return data


def derive_functional(data: dict) -> dict:
    """Derive the DFT functional from the method.

    Rules:
    - hf: no functional; force an empty string (the schema default
      bhhlyp must not leak into hf calculations)
    - tddft/mrsf: keep the user value (validated elsewhere)

    Parameters
    ----------
    data : dict
        Configuration dictionary.

    Returns
    -------
    dict
        Updated configuration with derived functional.
    """
    if data['method'] == 'hf':
        data['functional'] = ''

    return data


def derive_nac_type(data: dict) -> dict:
    """Normalize the NAC calculation type for dynamics profiles.

    Rules (*_nonadiabatic_dynamics profiles):
    - 'dcm' -> nacme through MO overlap (runtype=prop, needs the
      previous-step orbital json via [guess]file2).
    - 'ktdc' (and a missing value) -> per-step energies + gradients
      only (runtype=data); the framework kTDC integrator estimates
      the coupling from the energy curvature.
    - 'nac' -> numerical NAC vectors, still on runtype=data, which is
      the path compute_data answers them on ([properties] nac=nac plus
      the [nac] displacement control).  Serving a framework "energy
      gradient nac" request as energies and gradients only would leave
      the integrator without the coupling it asked for.
    Other profiles keep the user value (the *_nac single-point
    profiles drive runtype=nac themselves).

    Parameters
    ----------
    data : dict
        Configuration dictionary.

    Returns
    -------
    dict
        Updated configuration with the normalized nac_type.
    """
    profile = data.get('profile', '')
    # nc-CV has no standalone runtype=nac route (the checker keeps it for
    # energy/grad/optimize and the overlap routes); take the all-in-one
    # data path instead, which answers the numerical NAC with nc-CV.
    if data.get('nccv') and str(profile).lower() == 'mrsf_nac':
        data['profile'] = 'mrsf_all_in_one'
        profile = 'mrsf_all_in_one'
    if profile.endswith('_nonadiabatic_dynamics') or profile == 'mrsf_all_in_one':
        nac_type = str(data.get('nac_type') or 'ktdc').strip().lower()
        if profile == 'mrsf_all_in_one' and 'nac' in _jobtype_tokens(data) \
                and nac_type not in ('dcm', 'nac'):
            # A combined NAC request with the default ktdc spelling means
            # the numerical vector route, not "no coupling".
            nac_type = 'nac'
        if nac_type not in ('dcm', 'nac'):
            # 'ktdc' and anything unrecognised take the plain
            # energy+gradient data path.
            nac_type = 'ktdc'
        data['nac_type'] = nac_type

    return data


def _static_nac_requested(data: dict) -> bool:
    """True when this profile asks for static NAC vectors."""
    profile = str(data.get('profile', '') or '').lower()
    nac_type = str(data.get('nac_type', '') or '').lower()
    if nac_type == 'dcm':
        return False
    if profile == 'mrsf_nac':
        return nac_type != 'dcm'
    if profile in ('mrsf_all_in_one', 'mrsf_nonadiabatic_dynamics'):
        return nac_type == 'nac'
    return False


def _embedding_flag(value) -> bool:
    """Truthiness of the embedding/charge switches ('none' is off)."""
    if isinstance(value, str):
        return value.strip().lower() not in ('', 'none', 'false', '0', 'no', 'off')
    return bool(value)


def resolve_analytic_conv(data: dict) -> dict:
    """Tighten the convergence thresholds an analytic NAC run requires.

    OpenQP's static-NAC route resolves 'auto' to the analytic driver for a
    plain gas-phase singlet MRSF calculation (the NC/CV kernels and QM/MM
    stay numerical).  The input checker then demands scf/tadhf conv
    <= 1e-8, while this skill always writes a number; leaving the schema
    default 1e-6 therefore turns the run into an input-checker error.
    The default value is tightened to 1e-8 here; a value the user set
    looser than 1e-8 is refused with the engine's own sentence.

    Parameters
    ----------
    data : dict
        Configuration dictionary, after the NAC type is normalized.

    Returns
    -------
    dict
        Updated configuration with analytic-safe convergence thresholds.
    """
    if not _static_nac_requested(data):
        return data

    algorithm = str(data.get('nac_algorithm', '') or '').strip().lower()
    if algorithm not in ('', 'auto', 'analytical', 'numerical'):
        raise ValueError(
            "nac_algorithm must be '', 'auto', 'analytical' or 'numerical'; "
            "got %r." % (data.get('nac_algorithm'),))
    if algorithm == 'numerical':
        return data

    method = data.get('method', '')
    if not is_mrsf_method(method):
        return data

    embedded = any(_embedding_flag(data.get(key)) for key in
                   ('embedding', 'point_charges', 'external_potential',
                    'external_field_file'))
    auto_numerical = (algorithm in ('', 'auto')
                      and (mrsf_kernel(method) != 'plain'
                           or embedded
                           or int(data.get('scal_rel', 0) or 0) > 0))
    if auto_numerical:
        return data

    if int(data.get('nstate', 1) or 1) < 2:
        raise ValueError(
            "openqp: an analytical NAC run needs at least two states "
            "(nstate=%r); raise nstate or set nac_algorithm='numerical'."
            % (data.get('nstate'),))

    for name, default_key in (('scf_converge', 'scf_conv'),
                              ('td_converge', 'td_conv')):
        value = float(data.get(name) or 0)
        default = float(DEFAULT_CONVERGENCE[default_key])
        if value == default:
            data[name] = 1e-8
        elif value > 1e-8 or value <= 0:
            raise ValueError(
                "openqp: analytical NAC requires a finite, positive "
                "convergence threshold <= 1e-8; %s=%r. Set it to 1e-8 or "
                "tighter, or set nac_algorithm='numerical'."
                % (name, data.get(name)))

    return data
