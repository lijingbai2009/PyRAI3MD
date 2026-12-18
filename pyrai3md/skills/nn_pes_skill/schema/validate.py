"""
======================================================================
This is a standalone neural network potential energy surface skill
designed for AI agent orchestration,

It provides modular interfaces for workflow-driven AI system,
and supports for programmatic invocation,
capatible in subprocess and slurm execution environments

Sep 29 2026
By Jingbai Li

Hoffmann Institute of Advanced Materials
Shenzhen Polytechnic University
======================================================================

This module provides the validation functions for the nn_pes skill.

The framework swallows a ValueError raised by resolve_profile while it
fills defaults, so anything the profile cannot serve is rejected here
instead of being resolved into a wrong calculation.

"""

import os

from .config import SkillConfig, Calculation, Environment
from .hyper import (HYPER_KEYWORDS, broadcast, check_value, member_groups,
                    member_list, parse_value)
from .method import (METHODS, ROLE_BLOCKS, ROLE_ORDER, ROLE_SECTIONS,
                     TYPE_FIELDS, derive_profile, profile_ensembles,
                     profile_info)


def check_hyper_section(data, section, members=None):
    """Check one role section's keywords against the member axis.

    Parameters
    ----------
    data : dict
        Flat config dict.
    section : str
        Role section name ('eg' or 'nac').
    members : int, optional
        Member count of this section; defaults to ``data['mult_nn']``.
        A type-2 role passes 1 because each block is one member's set.

    Raises
    ------
    ValueError
        For an unknown keyword or a value its kind rejects, and for
        member groups that do not cover the ensemble.
    """
    values = data.get(section) or {}
    if not isinstance(values, dict):
        raise ValueError(
            f"&{section} must be a set of keyword: value pairs, got "
            f"{type(values).__name__}")
    unknown = sorted(set(values) - set(HYPER_KEYWORDS))
    if unknown:
        raise ValueError(
            f"unknown hyperparameter in &{section}: {', '.join(unknown)}; "
            f"available: {', '.join(sorted(HYPER_KEYWORDS))}")
    members = int(data['mult_nn'] if members is None else members)
    for keyword, raw in values.items():
        kind = HYPER_KEYWORDS[keyword][0]
        groups = [parse_value(group, kind)
                  for group in member_groups(raw, kind)]
        for value in groups:
            check_value(keyword, value)
        broadcast(groups, members, keyword)


def validate(config: SkillConfig) -> SkillConfig:
    """Validate the input config for the neural network potential.

    Parameters
    ----------
    config : SkillConfig
        Normalized config.

    Returns
    -------
    SkillConfig
        Validated config with normalized string fields written back.
    """
    work = {}
    work.update(config.system.model_dump())
    work.update(config.calculation.model_dump())
    work.update(config.environment.model_dump())

    work = validate_method(work)
    work = validate_environment(work)

    calc_updates = {k: work[k] for k in Calculation.model_fields if k in work}
    env_updates = {k: work[k] for k in Environment.model_fields if k in work}

    return config.model_copy(update={
        'calculation': config.calculation.model_copy(update=calc_updates),
        'environment': config.environment.model_copy(update=env_updates),
    })


def _has_role_types(data):
    """Whether the selectors are in play (any nonzero or malformed value)."""
    for token in ROLE_ORDER:
        raw = data.get(TYPE_FIELDS[token], 0)
        if raw in (None, '', 0, '0'):
            continue
        return True
    return False


def _validate_selector_input(data):
    """Validate the role selectors, their blocks, and derive the profile."""
    if str(data.get('method') or '').strip():
        raise ValueError(
            "`method` is retired; write the role selectors instead: "
            "e_type, eg_type, g_type, soc_type, nac_type (0/1/2)")
    info = derive_profile(
        data, str(data.get('jobtype') or ''),
        str(data.get('driver') or 'main'))
    types = info['types']
    for token in ROLE_ORDER:
        section, section2 = token, token + '2'
        block = data.get(section) or {}
        block2 = data.get(section2) or {}
        level = types[token]
        if level == 0:
            if block or block2:
                raise ValueError(
                    "&%s is set but %s is 0; turn the role on or remove "
                    "the block" % (section, TYPE_FIELDS[token]))
            continue
        if level == 1:
            if block2:
                # A type-1 role broadcasts one set to mult_nn members; a
                # leftover role2 block from a type-2 input is ignored.
                data[section2] = {}
            if info['training'] and not block:
                raise ValueError(
                    "%s is 1 but &%s is empty; a training role needs its "
                    "hyperparameters" % (TYPE_FIELDS[token], section))
            if block:
                check_hyper_section(data, section, members=info['members'])
            continue
        if info['training'] and (not block or not block2):
            raise ValueError(
                "%s is 2: write both &%s and &%s for the two members"
                % (TYPE_FIELDS[token], section, section2))
        if block:
            check_hyper_section(data, section, members=1)
        if block2:
            check_hyper_section(data, section2, members=1)
    return info['profile'], info['members']


def _validate_legacy_input(data):
    """Validate the pre-selector method/profile surface."""
    profile = str(data.get('profile') or '').lower()
    method = str(data.get('method') or '').lower()
    if not profile and not method:
        stray = [name for name in ROLE_BLOCKS if data.get(name)]
        if stray:
            raise ValueError(
                "&%s is set but its role selector is 0; turn the role on "
                "or remove the block" % stray[0])
        raise ValueError(
            "no role is enabled; set at least one of e_type, eg_type, "
            "g_type, soc_type, nac_type to 1 or 2")
    if not profile and method:
        from .method import resolve_profile
        profile = resolve_profile(
            method, str(data.get('jobtype') or ''),
            str(data.get('driver') or 'main'))
    info = profile_info(profile)
    if info is None:
        raise ValueError(
            f"Unsupported profile: {profile}; name a declared profile or "
            "a role set such as eg-soc_train")
    expected_method = info['method']
    if method and method != expected_method:
        raise ValueError(
            f"Profile '{profile}' requires method '{expected_method}', "
            f"but got '{method}'")
    if method and method not in METHODS:
        raise ValueError(
            f"Unsupported method: {method}; available: {sorted(METHODS)}")
    members = int(data.get('mult_nn') or 0) or 2
    return profile, members


def validate_method(data: dict) -> dict:
    selectors = _has_role_types(data)
    if selectors:
        profile, members = _validate_selector_input(data)
    else:
        profile, members = _validate_legacy_input(data)
    data['profile'] = profile
    data['mult_nn'] = members

    # A periodic run cannot be served: the geometric features and the
    # index weights were built and measured for molecules only.
    if data.get('pbc') and any(data['pbc']):
        raise ValueError(
            "nn_pes is a molecular backend and does not support periodic "
            "boundaries; disable pbc or use a periodic skill.")

    if members < 1:
        raise ValueError("mult_nn must be at least 1.")
    mode = int(data.get('nn_predict_mode', 0) or 0)
    if mode < 0:
        raise ValueError(
            "nn_predict_mode must be >= 0 (0 = member mean), got %d" % mode)
    if mode > members:
        raise ValueError(
            "nn_predict_mode=%d names a member outside the %d-member "
            "ensemble" % (mode, members))
    if mode > 0 and members < 2:
        raise ValueError(
            "nn_predict_mode>0 needs at least 2 ensemble members to "
            "provide a comparison model")
    if data['nstate'] < 1:
        raise ValueError("nstate must be at least 1.")

    if profile.endswith('_train'):
        # A fit and a test-set evaluation are two different calls: the
        # first consumes train_data and writes a folder, the second reads
        # that folder back. Carrying both in one request means neither
        # statement was meant, so it is refused rather than guessed.
        if data['pred_data']:
            raise ValueError(
                f"Profile '{profile}' is a training profile and evaluates "
                "nothing; pred_data belongs to a serving profile (jobtype "
                "'prediction'), so remove one of the two")
        if not isinstance(data.get('train_dataset') or {}, dict):
            raise ValueError(
                "train_dataset must be a training-data mapping, got "
                f"{type(data['train_dataset']).__name__}")
        if bool(data['train_data']) == bool(data['train_dataset']):
            raise ValueError(
                f"Profile '{profile}' needs exactly one training data "
                "source: train_data (a file name) or train_dataset "
                "(inline data); set one and leave the other empty")
        if data['train_mode'] not in ('training', 'retraining'):
            raise ValueError(
                "train_mode must be 'training' or 'retraining', got "
                f"{data['train_mode']!r}")
        if not data['modeldir']:
            raise ValueError(
                f"Profile '{profile}' needs modeldir: a training run "
                "writes one folder per ensemble inside it")
        if not selectors:
            # The selector path already read its blocks; the legacy
            # surface reads the sections its profile names.
            for folder, _model_type in profile_ensembles(profile):
                check_hyper_section(
                    data, ROLE_SECTIONS[folder], members=members)

        # A device index per member; -1 asks for no device at all.
        for device in member_list(data['gpu'], members, 'gpu'):
            if int(device) < -1:
                raise ValueError(
                    f"gpu must be a device index or -1, got {device!r}")
    else:
        # Serving profiles read a trained ensemble from disk
        if not data['modeldir']:
            raise ValueError(
                f"Profile '{profile}' needs modeldir pointing at a "
                "trained model folder")

    return data


def validate_environment(data: dict) -> dict:
    # Verify that the computing environment settings are valid
    scratch_path = os.path.expanduser(data['scratch_path'])
    # The thread count is not checked here (#306): the machine this run
    # lands on is not the one that parsed the input, and oversubscription
    # is allowed, so the framework does the arithmetic and warns instead
    # of failing the job (workflow/dispatch/scheduler.py).


    if data['execution_mode'] not in ('local', 'slurm'):
        raise ValueError(
            f"execution_mode must be 'local' or 'slurm', got "
            f"{data['execution_mode']!r}")

    if data['slurm_ntasks'] < 1:
        raise ValueError("slurm_ntasks must be at least 1.")
    if data['slurm_memory'] < 1:
        raise ValueError("slurm_memory must be positive.")

    if scratch_path and not os.path.exists(scratch_path):
        try:
            os.makedirs(scratch_path)
        except Exception as e:
            raise ValueError(
                f"Failed to create scratch path {scratch_path}: {e}")

    return data
