"""
======================================================================
Guard for the jobtypes that take their structure from somewhere else.

Machine-learning and extraction runs do not read a molecule block:
train/search fit a dataset, prediction evaluates pred_data, adaptive
resolves its starting structures from init.xyz or the frequency record,
and read opens finished artifacts. These checks pin who is exempt, when
the exemption is conditional, how adaptive adopts the atom labels, and
that the run log does not report a geometry the run never read.

Dec 11 2026
By Jingbai Li

Hoffmann Institute of Advanced Materials
Shenzhen Polytechnic University
======================================================================
"""

import os
import shutil
import tempfile
import unittest

import yaml

from pyrai3md.data.build import build_state
from pyrai3md.interface.parser import parse_input
from pyrai3md.kernel.logger import RunLogger
from pyrai3md.schema.adapter import build_config
from pyrai3md.schema.normalize import normalize
from pyrai3md.schema.validate import validate
from pyrai3md.workflow.adaptive import AdaptiveSampling


def _payload(jobtype, title, section=None):
    payload = {
        'control': {'title': title, 'jobtype': jobtype,
                    'theory': ['nn'], 'silent': 1},
        'molecule': {'charges': 0, 'multiplicity': 1,
                     'ci': [1], 'spin': [0]},
        'nn': {'modeldir': './model'},
    }
    payload.update(section or {})
    return payload


class TestStructureExemptions(unittest.TestCase):

    def setUp(self):
        self.work = tempfile.mkdtemp(prefix='structure_exempt_')
        self.addCleanup(shutil.rmtree, self.work)
        self._old_cwd = os.getcwd()
        self.addCleanup(os.chdir, self._old_cwd)

    def _pipeline(self, payload):
        path = os.path.join(self.work, 'input.yaml')
        with open(path, 'w') as handle:
            yaml.safe_dump(payload, handle)
        raw = parse_input(path)
        config_ = validate(normalize(build_config(raw)))
        return config_, raw

    def test_train_and_search_need_no_geometry(self):
        for jobtype, section in (
                ('train', {}),
                ('search', {'search': {'grid': {'depth': [2]}}})):
            config_, raw = self._pipeline(
                _payload(jobtype, 'no_geom_%s' % jobtype, section))
            self.assertEqual(config_.system.natom, 0)
            state = build_state(config_, raw_config=raw)
            self.assertEqual(state.jobtype, jobtype)

    def test_prediction_is_exempt_only_with_test_data(self):
        config_, _raw = self._pipeline(_payload(
            'prediction', 'pred_with_data',
            {'nn': {'modeldir': './model', 'pred_data': './test.json'}}))
        self.assertEqual(config_.system.natom, 0)
        with self.assertRaisesRegex(ValueError, 'No atomic coordinates'):
            self._pipeline(_payload('prediction', 'pred_without_data'))

    def test_adaptive_is_exempt_for_initial_condition_sources(self):
        config_, _raw = self._pipeline(_payload(
            'adaptive', 'adaptive_read',
            {'md': {'initcond': 'read', 'ninitcond': 1},
             'adaptive': {'maxiter': 1}}))
        self.assertEqual(config_.system.natom, 0)
        with self.assertRaisesRegex(ValueError, 'No atomic coordinates'):
            self._pipeline(_payload(
                'adaptive', 'adaptive_geometry',
                {'md': {'ninitcond': 1}, 'adaptive': {'maxiter': 1}}))

    def test_adaptive_adopts_symbols_from_init_xyz(self):
        config_, raw = self._pipeline(_payload(
            'adaptive', 'adopt_me',
            {'md': {'initcond': 'read', 'ninitcond': 1},
             'adaptive': {'maxiter': 1}}))
        state = build_state(config_, raw_config=raw)
        os.chdir(self.work)
        with open(os.path.join(self.work, 'adopt_me.init.xyz'), 'w') as handle:
            handle.write('2\nH2\nH 0 0 0 0 0 0\nH 0 0 0.74 0 0 0\n')
        self.assertTrue(AdaptiveSampling.prepare(state))
        self.assertEqual(state.pmd.system.atoms, ['H', 'H'])
        self.assertEqual(state.pmd.system.natom, 2)
        self.assertEqual(state.pmd.system.mass, [1.008, 1.008])
        self.assertEqual(state.pmd.system.coordinates,
                         [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        skill = state.theory[0]['config']['skill_config']
        self.assertEqual(skill['atoms'], ['H', 'H'])
        self.assertEqual(skill['natom'], 2)
        self.assertEqual(skill['coordinates'],
                         [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])

        from pyrai3md.workflow.initcond import resolve_initial_conditions
        batch = resolve_initial_conditions(state)
        self.assertEqual(len(batch), 1)
        self.assertEqual(batch[0]['coordinates'][1], [0.0, 0.0, 0.74])

    def test_adaptive_adopts_symbols_from_the_frequency_record(self):
        config_, raw = self._pipeline(_payload(
            'adaptive', 'wigner_atoms',
            {'md': {'initcond': 'wigner', 'format': 'molden',
                    'ninitcond': 1},
             'adaptive': {'maxiter': 1}}))
        state = build_state(config_, raw_config=raw)
        os.chdir(self.work)
        fixture = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))),
            'examples', 'path_irc.freq.molden')
        shutil.copy2(fixture,
                     os.path.join(self.work, 'wigner_atoms.freq.molden'))
        self.assertTrue(AdaptiveSampling.prepare(state))
        self.assertEqual(state.pmd.system.atoms, ['H', 'C', 'N'])
        self.assertEqual(state.pmd.system.natom, 3)
        self.assertEqual(len(state.pmd.system.coordinates), 3)
        self.assertEqual(len(state.pmd.system.velocities), 3)

    def _md_payload(self, title='md_case', initcond='0', ninitcond=1):
        return {
            'control': {'title': title, 'jobtype': 'md',
                        'theory': ['pyscf'], 'silent': 1},
            'molecule': {'charges': 0, 'multiplicity': 1,
                         'ci': [1], 'spin': [0]},
            'md': {'initcond': initcond, 'ninitcond': ninitcond,
                   'step': 1, 'size': 20.67},
            'pyscf': {'method': 'hf', 'basis': 'sto3g'},
        }

    def _write_xyz(self, path, symbols=('H', 'H')):
        with open(path, 'w') as handle:
            handle.write('%d\ngeometry\n' % len(symbols))
            for index, symbol in enumerate(symbols):
                handle.write('%s 0.0 0.0 %.6f\n' % (symbol, 0.74 * index))

    def _write_velo(self, path, n=2):
        with open(path, 'w') as handle:
            for index in range(n):
                handle.write('0.0 0.0 %.6f\n' % (0.001 * (index + 1)))

    def test_md_initcond_zero_reads_title_xyz_and_title_velo(self):
        self._write_xyz(os.path.join(self.work, 'md_zero.xyz'))
        self._write_velo(os.path.join(self.work, 'md_zero.velo'))
        config_, raw = self._pipeline(
            self._md_payload('md_zero', initcond='0'))
        self.assertEqual(config_.system.atoms, ['H', 'H'])
        self.assertEqual(len(config_.system.coordinates), 2)
        self.assertEqual(len(config_.system.velocities), 2)
        from pyrai3md.workflow.initcond import resolve_initial_conditions
        state = build_state(config_, raw_config=raw)
        batch = resolve_initial_conditions(state)
        self.assertEqual(len(batch), 1)
        self.assertEqual(batch[0]['velocities'][1][2], 0.002)

    def test_md_initcond_read_needs_only_title_init_xyz(self):
        with open(os.path.join(self.work, 'md_read.init.xyz'), 'w') as handle:
            handle.write('2\nframe0\nH 0.0 0.0 0.0 0.0 0.0 0.001\n'
                         'H 0.0 0.0 0.74 0.0 0.0 0.002\n')
            handle.write('2\nframe1\nH 0.0 0.0 0.1 0.0 0.0 0.003\n'
                         'H 0.0 0.0 0.84 0.0 0.0 0.004\n')
        config_, raw = self._pipeline(
            self._md_payload('md_read', initcond='read', ninitcond=2))
        self.assertEqual(config_.system.atoms, ['H', 'H'])
        self.assertEqual(len(config_.system.coordinates), 2)
        from pyrai3md.workflow.initcond import resolve_initial_conditions
        state = build_state(config_, raw_config=raw)
        __import__('pyrai3md.workflow.md', fromlist=['AIMD']).AIMD.prepare(state)
        batch = resolve_initial_conditions(state)
        self.assertEqual(len(batch), 2)
        self.assertEqual(batch[1]['coordinates'][0][2], 0.1)
        self.assertEqual(batch[1]['velocities'][1][2], 0.004)

    def test_md_coord_overrides_the_default_init_xyz(self):
        with open(os.path.join(self.work, 'md_override.init.xyz'), 'w') as handle:
            handle.write('2\ndefault\nH 0.0 0.0 9.0 0.0 0.0 0.009\n'
                         'H 0.0 0.0 9.7 0.0 0.0 0.009\n')
        self._write_xyz(os.path.join(self.work, 'chosen.xyz'))
        self._write_velo(os.path.join(self.work, 'chosen.velo'))
        payload = self._md_payload('md_override', initcond='read')
        payload['molecule']['coord'] = 'chosen.xyz'
        config_, raw = self._pipeline(payload)
        self.assertEqual(config_.system.coordinates[0][2], 0.0)
        self.assertEqual(config_.system.velocities[0][2], 0.001)
        self.assertNotEqual(config_.system.velocities[0][2], 0.009)
        from pyrai3md.workflow.initcond import resolve_initial_conditions
        state = build_state(config_, raw_config=raw)
        batch = resolve_initial_conditions(state)
        self.assertEqual(len(batch), 1)
        self.assertEqual(batch[0]['velocities'][0][2], 0.001)

    def test_md_coord_override_finds_same_base_velo(self):
        self._write_xyz(os.path.join(self.work, 'geom.xyz'))
        self._write_velo(os.path.join(self.work, 'geom.velo'))
        payload = self._md_payload('md_geom', initcond='0')
        payload['molecule']['coord'] = 'geom.xyz'
        config_, _raw = self._pipeline(payload)
        self.assertEqual(config_.system.velocities[1][2], 0.002)

    def test_md_missing_velocity_file_is_refused(self):
        self._write_xyz(os.path.join(self.work, 'md_nov.xyz'))
        with self.assertRaises(FileNotFoundError) as caught:
            self._pipeline(self._md_payload('md_nov', initcond='0'))
        self.assertIn('md_nov.velo', str(caught.exception))

        self._write_xyz(os.path.join(self.work, 'geom_nov.xyz'))
        payload = self._md_payload('md_nov2', initcond='0')
        payload['molecule']['coord'] = 'geom_nov.xyz'
        with self.assertRaises(FileNotFoundError) as caught:
            self._pipeline(payload)
        self.assertIn('geom_nov.velo', str(caught.exception))

    def test_md_missing_init_xyz_is_refused(self):
        with self.assertRaises(FileNotFoundError) as caught:
            self._pipeline(self._md_payload('md_missing', initcond='read'))
        self.assertIn('md_missing.init.xyz', str(caught.exception))

    def test_md_init_xyz_velocities_are_printed_in_the_heading(self):
        with open(os.path.join(self.work, 'md_log.init.xyz'), 'w') as handle:
            handle.write('2\nframe0\nH 0.0 0.0 0.0 0.0 0.0 0.001\n'
                         'H 0.0 0.0 0.74 0.0 0.0 0.002\n')
        payload = self._md_payload('md_log', initcond='read')
        payload['atoms'] = ['H', 'H']
        payload['coordinates'] = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]
        config_, raw = self._pipeline(payload)
        self.assertEqual(config_.system.velocities[1][2], 0.002)
        state = build_state(config_, raw_config=raw)
        logger = RunLogger(state, log_dir=self.work)
        logger.write_heading(state)
        logger.finish('completed')
        with open(logger.log_file) as handle:
            text = handle.read()
        system = text.split('&system')[1].split('&environment')[0]
        self.assertIn('velocities', system)
        self.assertIn('0.0020000000000000', system)

    def test_heading_omits_structure_never_read(self):
        config_, raw = self._pipeline(_payload('train', 'log_without_geom'))
        state = build_state(config_, raw_config=raw)
        logger = RunLogger(state, log_dir=self.work)
        logger.write_heading(state)
        logger.finish('completed')
        with open(logger.log_file) as handle:
            text = handle.read()
        system = text.split('&system')[1].split('&environment')[0]
        for key in ('atoms', 'mass', 'coordinates', 'velocities',
                    'target_coord'):
            self.assertNotIn(key, system)


if __name__ == '__main__':
    unittest.main()