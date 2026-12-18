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

This module provides the adapter functions for the nn_pes skill,
which include the functions to build and process the config.

"""

import json
from typing import Any

from pydantic import BaseModel

from .config import (SkillConfig, Config, RUNTIME_THREAD_FIELDS,
                     FIELD_TO_SUBMODEL, SUBMODEL_CLASSES)


# Classic spellings of the role selectors.
INPUT_ALIASES = {
    'nn_e_type': 'e_type',
    'nn_eg_type': 'eg_type',
    'nn_g_type': 'g_type',
    'nn_soc_type': 'soc_type',
    'nn_nac_type': 'nac_type',
}

# User-facing keywords retired by the role-selector surface. `method` is
# gone entirely; `profile` is derived internally and only accepted when
# the framework stamped it (the marker below).
RETIRED_INPUTS = {
    'method': ('write the role selectors instead: e_type, eg_type, '
               'g_type, soc_type, nac_type (0/1/2)'),
    'profile': ('the profile is derived from the role selectors; remove '
                'profile and set the *_type keywords'),
}
DERIVED_PROFILE_MARKER = '_profile_derived'


def apply_input_aliases(raw_dict):
    """Map classic selector spellings onto the canonical names.

    A canonical key already present only wins when it carries a real
    choice: the schema defaults fill every selector with 0 before the
    framework hands a merged config over, and that placeholder must not
    hide the legacy spelling the user actually wrote.
    """
    for alias, canonical in INPUT_ALIASES.items():
        if alias not in raw_dict:
            continue
        current = raw_dict.get(canonical)
        if current in (None, '', 0, '0'):
            raw_dict[canonical] = raw_dict.pop(alias)
    return raw_dict


REJECT_RETIRED_INPUTS = False  # framework merge enforces user inputs


def reject_retired_inputs(raw_dict):
    """Refuse user method/profile; the internal profile carries a marker."""
    if not REJECT_RETIRED_INPUTS:
        return
    for key, hint in RETIRED_INPUTS.items():
        if key not in raw_dict:
            continue
        value = raw_dict.get(key)
        empty = value is None or value == '' or value == []
        if empty:
            continue
        if key == 'profile' and raw_dict.get(DERIVED_PROFILE_MARKER):
            continue
        raise ValueError("nn_pes_skill: `%s` is retired; %s" % (key, hint))


# Retired compute-resource spellings (#306).
RETIRED_RESOURCES = {
    'num_thread': ('`thread` (standalone) or `nn_pes_thread` (the nn_pes skill '
                   'section); the framework keeps no run-wide thread setting'),
}


def reject_retired_resources(raw_dict):
    """Refuse a retired compute-resource spelling.

    Parameters
    ----------
    raw_dict : dict
        Raw skill configuration before the schema filter.

    Raises
    ------
    ValueError
        When a retired keyword carries a value.
    """
    for retired, replacement in sorted(RETIRED_RESOURCES.items()):
        if raw_dict.get(retired) is not None:
            raise ValueError(
                "nn_pes_skill: `%s` is retired; write %s instead"
                % (retired, replacement))


def read_json(filename: str) -> dict:
    """Read configuration from a JSON file.

    Parameters
    ----------
    filename : str
        Path to the JSON file.

    Returns
    -------
    dict
        Parsed configuration dictionary.
    """
    with open(filename, 'r') as f:
        return json.load(f)


def build_config(raw_config: Any) -> SkillConfig:
    """Build nested SkillConfig from raw input dict or model.

    Flat dict inputs are auto-routed to the appropriate submodels via
    FIELD_TO_SUBMODEL (aligned with the PyRAIConfig pattern).

    Parameters
    ----------
    raw_config : Any
        Raw configuration input, can be a dict or BaseModel.

    Returns
    -------
    SkillConfig
        Nested skill configuration model.
    """
    if isinstance(raw_config, BaseModel):
        raw_dict = raw_config.model_dump()
    elif isinstance(raw_config, dict):
        raw_dict = raw_config
    else:
        raise TypeError("Unsupported raw_config type")

    # Agent JSON configs may carry nested submodel sections (written by
    # the certification handler); flatten them so the flat-field routing
    # below picks them up.
    for _section_name in SUBMODEL_CLASSES:
        _section = raw_dict.get(_section_name)
        if isinstance(_section, dict):
            raw_dict = {**raw_dict, **_section}

    raw_dict = apply_input_aliases(dict(raw_dict))
    reject_retired_inputs(raw_dict)

    # Retired spellings are refused instead of dropped (#306).
    reject_retired_resources(raw_dict)

    # Filter to known schema fields only. Unknown keys are dropped here,
    # which is why every new skill keyword must be registered in config
    # and covered by query.get_defaults().
    valid_fields = FIELD_TO_SUBMODEL.keys()
    filtered = {k: v for k, v in raw_dict.items() if k in valid_fields}

    # Map the skill-specific project name to the canonical
    # Calculation.project field. The classic input writes nn_project into
    # the Environment section, which the framework does not forward to the
    # skill config, so it is copied here.
    if 'nn_project' in raw_dict and raw_dict['nn_project']:
        filtered['project'] = raw_dict['nn_project']

    # Thread budgets are resolved by the Environment validator (explicit
    # keyword > environment > default), so an omitted keyword must stay
    # absent here: pre-filling it would erase that provenance.
    for field_name in RUNTIME_THREAD_FIELDS:
        if field_name in filtered and filtered[field_name] in (None, ''):
            filtered.pop(field_name)

    # Fill empty/missing fields with schema non-empty defaults. An
    # explicit False on a bool switch is kept so it is not silently
    # overwritten by its default.
    for field_name, parent_name in FIELD_TO_SUBMODEL.items():
        if field_name in RUNTIME_THREAD_FIELDS:
            continue
        sub_cls = SUBMODEL_CLASSES[parent_name]
        field_info = sub_cls.model_fields[field_name]
        # Only a missing or genuinely empty entry is filled. An explicit
        # 0 is a value, not an absence: treating it as unset would let a
        # caller's mult_nn=0 or an explicit zero in a role section
        # silently become the
        # default instead of being rejected by validate.
        present = field_name in filtered
        value = filtered.get(field_name)
        empty = (not present or value is None or value == ''
                 or (isinstance(value, (list, dict, tuple)) and len(value) == 0))
        if empty:
            default = field_info.default
            if default is not None and default != '' and default != []:
                filtered[field_name] = default

    # Keep Environment.nn_project in sync with Calculation.project
    # (single source of truth).
    filtered['nn_project'] = filtered['project']

    # SkillConfig.__init__ auto-routes flat kwargs to submodels
    return SkillConfig(**filtered)


