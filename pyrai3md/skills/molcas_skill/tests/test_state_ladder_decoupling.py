"""
======================================================================
Unit tests for the Molcas state axis reported to the framework.

The unfinished run may have converged more CI roots than the framework
follows: a finished single point can carry a larger ladder than the
declared state list.  The reader reports the declared rows, so a log
with seven roots and three declared states must return three energies,
not the whole table.

These tests do NOT require a Molcas installation.

Dec 1 2026
By Jingbai Li

Hoffmann Institute of Advanced Materials
Shenzhen Polytechnic University
======================================================================
"""

import pytest

from pyrai3md.skills.molcas_skill.schema.adapter import build_config
from pyrai3md.skills.molcas_skill.schema.normalize import normalize
from pyrai3md.skills.molcas_skill.schema.validate import validate
from pyrai3md.skills.molcas_skill.service.parser.log_parser import parse_log


def _config(**overrides):
    data = dict(
        project='t', method='casscf', profile='casscf_energy',
        basis='ano-l-vdzp', jobtype='energy',
        atoms=['O', 'H', 'H'],
        coordinates=[[0, 0, 0.1173], [0, 0.7572, -0.4692],
                     [0, -0.7572, -0.4692]],
        charges=0, multiplicity=1, nstate=3,
        state_spin=[0, 0, 0], ci_roots=[3], ci_spin=[0],
        target_states=[0], target_nac_pair=[[]], target_soc_pair=[[]],
        nact_elec=6, nact_orb=5, inactive_orb=2, ras2_orb=5,
        embedding='none', read_charge='none',
    )
    data.update(overrides)
    return validate(normalize(build_config(data)))


def _energy_log(roots):
    rows = ['Final state energy(ies)', 'filler', 'filler', 'filler',
            'filler']
    rows += ['%d   %.8f' % (k + 1, -1.1 + 0.1 * k) for k in range(roots)]
    rows += ['', 'Happy landing']
    return '\n'.join(rows)


def test_a_longer_root_request_is_kept():
    config = _config(ci_roots=[7], ci_spin=[0])
    assert list(config.calculation.ci_roots) == [7]
    assert list(config.calculation.ci_spin) == [0]


def test_a_request_below_the_tracked_ladder_is_refused():
    with pytest.raises(ValueError, match='must cover every tracked'):
        _config(ci_roots=[2], ci_spin=[0])


def test_a_request_for_the_wrong_spin_group_is_refused():
    with pytest.raises(ValueError, match='tracked spin groups'):
        _config(ci_roots=[3], ci_spin=[2])


def test_a_longer_root_table_reports_the_declared_rows(tmp_path):
    log = tmp_path / 't.log'
    log.write_text(_energy_log(7))
    results = parse_log(str(log), _config(ci_roots=[7], ci_spin=[0]))
    assert results['energy'] == pytest.approx([-1.1, -1.0, -0.9])
    assert len(results['energy']) == 3
    assert any('CASSCF energies for 3 states' in message
               for message in results['warnings'])


def test_a_short_root_table_is_still_refused(tmp_path):
    log = tmp_path / 't.log'
    log.write_text(_energy_log(2))
    with pytest.raises(RuntimeError, match='state energy'):
        parse_log(str(log), _config())