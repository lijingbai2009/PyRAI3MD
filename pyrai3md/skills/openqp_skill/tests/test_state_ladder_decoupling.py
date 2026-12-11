"""
======================================================================
Unit tests for the two independent state ladders of the OpenQP skill.

`nstate` is the calculation ladder written to [tdhf]: how many roots the
deck asked the engine for.  `state_spin` is the declared ladder the
framework follows and the reader reports.  A finished calculation may
converge more roots than are extracted, so the two declarations are
neither equal nor derived from one another: the result arrays follow
`state_spin`, while the export files are checked against `nstate`.

These tests do NOT require an OpenQP installation.

Dec 1 2026
By Jingbai Li

Hoffmann Institute of Advanced Materials
Shenzhen Polytechnic University
======================================================================
"""

import os
import tempfile
import unittest

from pyrai3md.skills.openqp_skill.schema.adapter import build_config
from pyrai3md.skills.openqp_skill.schema.normalize import normalize
from pyrai3md.skills.openqp_skill.schema.validate import validate
from pyrai3md.skills.openqp_skill.service.workflow.compiler import (
    compile_workflow)
from pyrai3md.skills.openqp_skill.service.parser.output_parser import (
    parse_output)

ATOMS = ['C', 'C', 'H', 'H', 'H', 'H']
COORDS = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.33], [0.0, 0.92, -0.57],
          [0.0, -0.92, -0.57], [0.92, 0.0, 1.9], [-0.92, 0.0, 1.9]]


def _config(**extra):
    raw = {
        'atoms': list(ATOMS),
        'coordinates': [list(row) for row in COORDS],
        'charges': 0,
        'multiplicity': 1,
        'nstate': 7,
        'state_spin': [0, 0, 0],
        'target_states': [0, 1, 2],
        'profile': 'tddft_gradient',
        'method': 'tddft',
        'basis': 'sto-3g',
        'functional': 'bhhlyp',
        'execution_mode': 'local',
        'project': 'calc',
    }
    raw.update(extra)
    return validate(normalize(build_config(raw)))


class TestDeclaredLadderIsIndependent(unittest.TestCase):
    """The calculation ladder does not size the reported state axis."""

    def test_a_longer_calculation_ladder_is_accepted(self):
        config = _config()
        self.assertEqual(config.system.nstate, 7)
        self.assertEqual([int(x) for x in config.system.state_spin], [0, 0, 0])
        self.assertEqual(config.system.state_label, ['s', 's', 's'])

    def test_pairs_and_report_rows_follow_the_declared_ladder(self):
        config = _config()
        self.assertEqual([[int(i) for i in pair]
                          for pair in config.system.nac_pair_map],
                         [[0, 1], [0, 2], [1, 2]])
        self.assertEqual([int(i) for i in config.calculation.target_states],
                         [0, 1, 2])
        self.assertEqual(len(config.properties.energy), 3)
        self.assertEqual(len(config.properties.gradient), 3)

    def test_an_empty_state_list_is_still_derived_from_nstate(self):
        # A standalone input that names only the calculation ladder gets a
        # declared ladder of the same size; independence does not mean the
        # skill refuses to derive the one from the other when only one is
        # given.
        config = _config(state_spin=[], target_states=[0, 1, 2])
        self.assertEqual([int(x) for x in config.system.state_spin],
                         [0, 0, 0, 0, 0, 0, 0])


class TestParserReportsTheDeclaredLadder(unittest.TestCase):

    @staticmethod
    def _calcdir(tmp, lines, gradients=(1, 2, 3)):
        with open(os.path.join(tmp, 'calc.log'), 'w') as handle:
            handle.write('OpenQP finished normally\n')
        with open(os.path.join(tmp, 'calc.energies'), 'w') as handle:
            handle.write(''.join('%s\n' % value for value in lines))
        for state in gradients:
            with open(os.path.join(tmp, 'calc.grad_%d' % state), 'w') as handle:
                for _ in range(len(ATOMS)):
                    handle.write('    %.10f    0.0    0.0\n' % (0.1 * state))

    def test_a_seven_root_file_reports_three_declared_states(self):
        config = _config()
        workflow = compile_workflow(config.calculation.profile)
        with tempfile.TemporaryDirectory() as tmp:
            self._calcdir(tmp, ['-76.%d' % index for index in range(7)])
            results = parse_output(config, tmp, workflow)
        self.assertEqual(results['energy'].shape, (3,))
        self.assertEqual(results['gradient'].shape, (3, len(ATOMS), 3))
        self.assertAlmostEqual(results['energy'][2], -76.2, places=9)
        self.assertAlmostEqual(float(results['gradient'][1][0][0]), 0.2,
                               places=9)

    def test_the_file_must_cover_the_calculation_ladder(self):
        # Five lines for a declared calculation ladder of seven: the three
        # reported rows exist, but the source the input names did not
        # finish, so the read is refused instead of returning a partial
        # surface.
        config = _config()
        workflow = compile_workflow(config.calculation.profile)
        with tempfile.TemporaryDirectory() as tmp:
            self._calcdir(tmp, ['-76.%d' % index for index in range(5)])
            with self.assertRaises(RuntimeError) as caught:
                parse_output(config, tmp, workflow)
        self.assertIn('no energy to be read into', str(caught.exception))


if __name__ == '__main__':
    unittest.main()