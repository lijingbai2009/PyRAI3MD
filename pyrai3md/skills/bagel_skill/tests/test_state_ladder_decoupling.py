"""
======================================================================
Unit tests for the two independent state ladders of the BAGEL skill.

`nstate` is the calculation ladder written to the BAGEL deck: how many
roots the engine converges.  `state_spin` is the declared ladder the
framework follows and the reader reports.  A finished calculation may
converge more roots than are extracted, so the two declarations are
neither equal nor derived from one another: the result arrays follow
`state_spin`, while the log/export files are checked against `nstate`.

These tests do NOT require a BAGEL installation.

Dec 1 2026
By Jingbai Li

Hoffmann Institute of Advanced Materials
Shenzhen Polytechnic University
======================================================================
"""

import os
import tempfile
import unittest

from pyrai3md.skills.bagel_skill.schema.adapter import build_config
from pyrai3md.skills.bagel_skill.schema.normalize import normalize
from pyrai3md.skills.bagel_skill.schema.validate import validate
from pyrai3md.skills.bagel_skill.service.parser.output_parser import (
    parse_output)
from pyrai3md.skills.bagel_skill.service.read_support import prepare_config

ATOMS = ['C', 'C', 'H', 'H', 'H', 'H']
COORDS = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.33], [0.0, 0.92, -0.57],
          [0.0, -0.92, -0.57], [0.92, 0.0, 1.9], [-0.92, 0.0, 1.9]]


def _raw(**extra):
    raw = {
        'atoms': list(ATOMS),
        'coordinates': [list(row) for row in COORDS],
        'charges': 0,
        'multiplicity': 1,
        'nstate': 7,
        'state_spin': [0, 0, 0],
        'target_states': [0, 1, 2],
        'profile': 'casscf_gradient',
        'method': 'casscf',
        'basis': 'cc-pvdz',
        'nact_elec': 2,
        'nact_orb': 2,
        'nclosed': 7,
        'active': [8, 9],
        'execution_mode': 'local',
        'project': 'calc',
    }
    raw.update(extra)
    return prepare_config(raw)


def _config(**extra):
    return validate(normalize(build_config(_raw(**extra))))


def _fci_block(states):
    lines = ['=== FCI iteration ===', '']
    for state in range(states):
        lines.append('    0  %d *     %.8f     0.00e+00      0.00'
                     % (state, -77.9 + 0.1 * state))
    lines.append('')
    return '\n'.join(lines)


class TestDeclaredLadderIsIndependent(unittest.TestCase):
    """The calculation ladder does not size the reported state axis."""

    def test_a_longer_calculation_ladder_is_accepted(self):
        config = _config()
        self.assertEqual(config.system.nstate, 7)
        self.assertEqual([int(x) for x in config.system.state_spin], [0, 0, 0])

    def test_pairs_and_report_rows_follow_the_declared_ladder(self):
        config = _config()
        self.assertEqual([[int(i) for i in pair]
                          for pair in config.system.nac_pair_map],
                         [[0, 1], [0, 2], [1, 2]])
        self.assertEqual(len(config.properties.energy), 3)
        self.assertEqual(len(config.properties.gradient), 3)

    def test_an_empty_state_list_is_still_derived_from_nstate(self):
        config = _config(state_spin=[], target_states=[0, 1, 2])
        self.assertEqual([int(x) for x in config.system.state_spin],
                         [0, 0, 0, 0, 0, 0, 0])


class TestParserReportsTheDeclaredLadder(unittest.TestCase):

    def test_a_seven_root_log_reports_three_declared_states(self):
        config = _config()
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, 'calc.log'), 'w') as handle:
                handle.write(_fci_block(7))
            results = parse_output(config, tmp, None)
        self.assertEqual(results['energy'].shape, (3,))
        self.assertEqual(results['gradient'].shape, (3, len(ATOMS), 3))
        self.assertAlmostEqual(results['energy'][2], -77.7, places=8)

    def test_the_log_must_cover_the_calculation_ladder(self):
        # Five rows for a declared calculation ladder of seven: the three
        # reported rows exist, but the source the input names did not
        # finish, so the read is refused instead of returning a partial
        # surface.
        config = _config()
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, 'calc.log'), 'w') as handle:
                handle.write(_fci_block(5))
            with self.assertRaises(RuntimeError) as caught:
                parse_output(config, tmp, None)
        self.assertIn('no state energies could be read', str(caught.exception))


if __name__ == '__main__':
    unittest.main()