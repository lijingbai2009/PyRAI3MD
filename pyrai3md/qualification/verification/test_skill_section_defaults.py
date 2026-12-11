"""
======================================================================
Guard that a skill can complete its nested sections for the run log.

The framework prints a task's skill configuration as it stands, so a
skill whose effective settings live in nested sections (nn_pes role
hyperparameters) must complete them during planning. These checks pin
that the completed section carries the container defaults, that the
input still wins, and that the run log prints the values.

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


class TestSkillSectionDefaults(unittest.TestCase):

    def setUp(self):
        self.work = tempfile.mkdtemp(prefix='section_defaults_')
        self.addCleanup(shutil.rmtree, self.work)

    def _state(self, eg):
        payload = {
            'control': {'title': 'nn_sections', 'jobtype': 'train',
                        'theory': ['nn'], 'silent': 1},
            'molecule': {'charges': 0, 'multiplicity': 1,
                         'ci': [1], 'spin': [0]},
            'nn': {'eg_type': 1, 'mult_nn': 2, 'modeldir': './model',
                   'train_data': './data.json', 'eg': dict(eg)},
        }
        path = os.path.join(self.work, 'input.yaml')
        with open(path, 'w') as handle:
            yaml.safe_dump(payload, handle)
        raw = parse_input(path)
        config_ = validate(normalize(build_config(raw)))
        return build_state(config_, raw_config=raw)

    def test_role_section_carries_the_effective_defaults(self):
        eg = self._state({'epo': '2'}).theory[0]['config'][
            'skill_config']['eg']
        self.assertEqual(eg['epo'], '2')
        self.assertEqual(eg['learning_rate'], 1e-3)
        self.assertEqual(eg['use_reg_weight'], 'none')
        self.assertEqual(eg['activ'], 'leaky_softplus')
        self.assertEqual(eg['dropout'], 0.005)
        self.assertNotIn('reg_l1', eg)

    def test_a_written_value_wins_over_the_default(self):
        state = self._state({'learning_rate': 0.02})
        eg = state.theory[0]['config']['skill_config']['eg']
        self.assertEqual(eg['learning_rate'], 0.02)

    def _free_state(self, selectors, jobtype, role_sections,
                    geometry=False, coupling=None):
        nn = dict(selectors)
        nn['mult_nn'] = 2
        nn['modeldir'] = './model'
        if jobtype == 'train':
            nn['train_data'] = './data.json'
        nn.update(role_sections)
        molecule = {'charges': 0, 'multiplicity': 1,
                    'ci': [1], 'spin': [0]}
        if coupling is not None:
            molecule = {'charges': 0, 'multiplicity': 1,
                        'ci': [2, 1], 'spin': [0, 1],
                        'coupling': coupling}
        payload = {
            'control': {'title': 'nn_combo', 'jobtype': jobtype,
                        'theory': ['nn'], 'silent': 1},
            'molecule': molecule,
            'nn': nn,
        }
        if geometry:
            payload['atoms'] = ['H', 'H']
            payload['coordinates'] = [[0.0, 0.0, 0.0],
                                      [0.0, 0.0, 0.74]]
        path = os.path.join(self.work, 'combo.yaml')
        with open(path, 'w') as handle:
            yaml.safe_dump(payload, handle)
        raw = parse_input(path)
        config_ = validate(normalize(build_config(raw)))
        return build_state(config_, raw_config=raw)

    def test_role_set_profile_trains_energy_and_soc_only(self):
        state = self._free_state(
            {'eg_type': 1, 'soc_type': 1}, 'train',
            {'eg': {'epo': '2'}, 'soc': {'epo': '2'}})
        skill = state.theory[0]['config']['skill_config']
        self.assertEqual(skill['profile'], 'eg-soc_train')
        self.assertEqual(skill['eg']['learning_rate'], 1e-3)
        self.assertEqual(skill['soc']['learning_rate'], 1e-3)
        self.assertFalse(skill.get('nac'))

    def test_role_set_profile_trains_couplings_and_soc(self):
        state = self._free_state(
            {'nac_type': 1, 'soc_type': 1}, 'train',
            {'nac': {'epo': '2'}, 'soc': {'epo': '2'}})
        skill = state.theory[0]['config']['skill_config']
        self.assertEqual(skill['profile'], 'nac-soc_train')
        self.assertTrue(skill['nac'])
        self.assertTrue(skill['soc'])
        self.assertFalse(skill.get('eg'))

    def test_role_set_profile_serves_energy_and_soc(self):
        state = self._free_state(
            {'eg_type': 1, 'soc_type': 1}, 'energy gradient soc',
            {'eg': {'epo': '2'}, 'soc': {'epo': '2'}},
            geometry=True, coupling=[[0, 2]])
        skill = state.theory[0]['config']['skill_config']
        self.assertEqual(skill['profile'], 'eg-soc')
        self.assertTrue(skill['eg'])
        self.assertTrue(skill['soc'])
        self.assertFalse(skill.get('nac'))

    def test_run_log_prints_learning_rate_and_regularization(self):
        state = self._state({'use_reg_weight': 'l1'})
        logger = RunLogger(state, log_dir=self.work)
        logger.write_heading(state)
        logger.finish('completed')
        with open(logger.log_file) as handle:
            text = handle.read()
        skills = text.split('&skills', 1)[1].split('\n  &', 1)[0]
        self.assertIn('learning_rate', skills)
        self.assertIn('use_reg_weight', skills)
        self.assertIn('reg_l1', skills)


if __name__ == '__main__':
    unittest.main()