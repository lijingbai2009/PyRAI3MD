"""
======================================================================
Unit tests for the ORCA calculation and tracked state ladders.

`tddft_nroots` is the root count written to %tddft: what the engine is
asked to converge.  `nstate`/`state_spin` are the ladder the framework
follows.  A finished calculation may converge more roots than are
extracted, so the request may exceed the tracked ladder; it may never
fall short of it.  Zero means "not stated" and derives the tracked count.

These tests do NOT require an ORCA installation.

Dec 1 2026
By Jingbai Li

Hoffmann Institute of Advanced Materials
Shenzhen Polytechnic University
======================================================================
"""

import pytest

from pyrai3md.skills.orca_skill.schema.adapter import build_config
from pyrai3md.skills.orca_skill.schema.normalize import normalize
from pyrai3md.skills.orca_skill.schema.validate import validate
from pyrai3md.skills.orca_skill.service.builder.input_builder import (
    build_input)
from pyrai3md.skills.orca_skill.service.workflow import compile_workflow

ATOMS = ['O', 'H', 'H']
COORDS = [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692],
          [0.0, -0.7572, -0.4692]]


def _config(**extra):
    raw = {
        'atoms': ATOMS,
        'coordinates': COORDS,
        'charges': 0,
        'multiplicity': 1,
        'nstate': 3,
        'state_spin': [0, 0, 0],
        'profile': 'tddft_gradient',
        'method': 'tddft',
        'functional': 'pbe0',
        'basis': 'sto-3g',
    }
    raw.update(extra)
    return validate(normalize(build_config(raw)))


def test_an_explicit_larger_request_is_kept_and_written():
    config = _config(tddft_nroots=6)
    assert config.calculation.tddft_nroots == 6
    lines = build_input(config, compile_workflow('tddft_gradient')).splitlines()
    assert any(line.strip() == 'nroots 6' for line in lines)


def test_zero_derives_the_tracked_count():
    config = _config(tddft_nroots=0)
    assert config.calculation.tddft_nroots == 2


def test_a_request_below_the_tracked_ladder_is_refused():
    with pytest.raises(ValueError, match='fewer roots'):
        _config(tddft_nroots=1)


def test_a_non_singlet_request_may_exceed_the_tracked_ladder():
    config = _config(multiplicity=3, state_spin=[2, 2, 2],
                     nstate=3, tddft_nroots=5)
    assert config.calculation.tddft_nroots == 5