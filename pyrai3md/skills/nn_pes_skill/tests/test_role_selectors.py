"""
Tests for the role-type input surface: e/eg/g/soc/nac selectors.

The selectors replace method/profile: 0 turns a role off, 1 broadcasts one
hyperparameter set to mult_nn members, 2 carries exactly two sets in the
role and role2 blocks and refuses mult_nn. These tests need no TensorFlow.
"""

import unittest

from pyrai3md.skills.nn_pes_skill import query
from pyrai3md.skills.nn_pes_skill.schema.adapter import build_config
from pyrai3md.skills.nn_pes_skill.schema.normalize import normalize
from pyrai3md.skills.nn_pes_skill.schema.validate import validate

ATOMS = ['H', 'H']
COORDS = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]


def config(jobtype='train', **over):
    raw = {
        'profile': '', 'jobtype': jobtype, 'driver': 'main',
        'modeldir': '/tmp/nn_models', 'mult_nn': 2,
        'nstate': 2, 'atoms': ATOMS, 'coordinates': COORDS,
    }
    if jobtype == 'train':
        raw['train_data'] = '/tmp/train.json'
    raw.update(over)
    return validate(normalize(build_config(raw)))


class TestSelectors(unittest.TestCase):

    def test_type_one_derives_the_training_profile(self):
        cfg = config(eg_type=1, eg={'epo': '2'})
        self.assertEqual(cfg.calculation.profile, 'eg_train')
        self.assertEqual(cfg.calculation.mult_nn, 2)

    def test_energy_and_gradient_roles_coexist(self):
        cfg = config(e_type=1, g_type=1,
                     e={'epo': '2'}, g={'epo': '2'})
        self.assertEqual(cfg.calculation.profile, 'e-g_train')

    def test_energy_and_energy_grad_are_alternatives(self):
        with self.assertRaisesRegex(ValueError, 'e_type and eg_type'):
            config(e_type=1, eg_type=1, e={'epo': '2'}, eg={'epo': '2'})

    def test_gradient_and_energy_grad_are_alternatives(self):
        with self.assertRaisesRegex(ValueError, 'g_type and eg_type'):
            config(g_type=1, eg_type=1, g={'epo': '2'}, eg={'epo': '2'})

    def test_at_least_one_role_is_required(self):
        with self.assertRaisesRegex(ValueError, 'no role is enabled'):
            config()

    def test_type_two_uses_two_blocks_and_refuses_mult_nn(self):
        cfg = config(eg_type=2, mult_nn=0,
                     eg={'epo': '10'}, eg2={'epo': '20'})
        self.assertEqual((cfg.calculation.profile, cfg.calculation.mult_nn),
                         ('eg_train', 2))
        with self.assertRaisesRegex(ValueError, 'mult_nn is mutually'):
            config(eg_type=2, mult_nn=2, eg={'epo': '10'},
                   eg2={'epo': '20'})

    def test_type_two_needs_both_blocks(self):
        with self.assertRaisesRegex(ValueError, 'write both'):
            config(eg_type=2, mult_nn=0, eg={'epo': '10'})

    def test_type_one_ignores_a_role2_block(self):
        cfg = config(eg_type=1, eg={'epo': '10'}, eg2={'epo': '20'})
        self.assertEqual(cfg.calculation.profile, 'eg_train')
        self.assertEqual(cfg.calculation.eg, {'epo': '10'})
        self.assertEqual(cfg.calculation.eg2, {})

    def test_type_one_ignores_every_role2_block(self):
        cfg = config(
            jobtype='energy gradient nac soc',
            eg_type=1, nac_type=1, soc_type=1,
            eg={'epo': '10'}, eg2={'epo': '20'},
            nac={'epo': '10'}, nac2={'epo': '20'},
            soc={'epo': '10'}, soc2={'epo': '20'},
        )
        self.assertEqual(cfg.calculation.eg2, {})
        self.assertEqual(cfg.calculation.nac2, {})
        self.assertEqual(cfg.calculation.soc2, {})

    def test_a_role2_block_hidden_in_type_one_is_not_checked(self):
        cfg = config(eg_type=1, eg={'epo': '10'}, eg2={'nonsense': 1})
        self.assertEqual(cfg.calculation.eg2, {})

    def test_type_one_and_type_two_cannot_mix(self):
        with self.assertRaisesRegex(ValueError, 'cannot be mixed'):
            config(eg_type=2, soc_type=1, mult_nn=0,
                   eg={'epo': '10'}, eg2={'epo': '20'},
                   soc={'epo': '10'})

    def test_a_block_without_its_role_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'is 0'):
            config(eg={'epo': '10'})

    def test_retired_method_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'method.*retired'):
            config(eg_type=1, eg={'epo': '2'}, method='mlp_eg')


class TestServingCoverage(unittest.TestCase):

    def test_gradient_needs_a_producer(self):
        with self.assertRaisesRegex(ValueError, 'set g_type or eg_type'):
            config(jobtype='energy gradient', e_type=1)

    def test_energy_and_gradient_come_from_the_two_models(self):
        cfg = config(jobtype='energy gradient', e_type=1, g_type=1)
        self.assertEqual(cfg.calculation.profile, 'e-g')

    def test_energy_grad_serves_both_channels(self):
        cfg = config(jobtype='energy gradient', eg_type=1)
        self.assertEqual(cfg.calculation.profile, 'eg')

    def test_a_coupling_only_role_answers_the_derived_energy_request(self):
        # The framework expands a nac/soc request to include energy; the
        # coupling network reports its own channel and must stay usable.
        cfg = config(jobtype='energy nac', nac_type=1)
        self.assertEqual(cfg.calculation.profile, 'nac')
        cfg = config(jobtype='energy soc', soc_type=1)
        self.assertEqual(cfg.calculation.profile, 'soc')


class TestDataDrivenGeometry(unittest.TestCase):

    def test_a_training_request_needs_no_input_geometry(self):
        cfg = config(eg_type=1, eg={'epo': '2'},
                     atoms=[], coordinates=[])
        self.assertEqual(cfg.calculation.profile, 'eg_train')

    def test_a_serving_request_still_needs_geometry(self):
        with self.assertRaisesRegex(ValueError, 'at least two atoms'):
            config(jobtype='energy', eg_type=1,
                   atoms=[], coordinates=[])


class TestClassicAliases(unittest.TestCase):

    def test_legacy_selector_spelling_beats_the_default_zero(self):
        from pyrai3md.skills.nn_pes_skill.schema.adapter import (
            apply_input_aliases)
        # The defaults fill every selector with 0 before the alias is
        # applied; that placeholder must not hide nn_eg_type.
        aliased = apply_input_aliases({'nn_eg_type': '1', 'eg_type': 0})
        self.assertEqual(aliased['eg_type'], '1')
        self.assertNotIn('nn_eg_type', aliased)

    def test_a_written_canonical_selector_wins(self):
        from pyrai3md.skills.nn_pes_skill.schema.adapter import (
            apply_input_aliases)
        aliased = apply_input_aliases({'nn_eg_type': '1', 'eg_type': 2})
        self.assertEqual(aliased['eg_type'], 2)


class TestHelpers(unittest.TestCase):

    def test_member_count_follows_the_selector(self):
        self.assertEqual(query.get_member_count(
            {'eg_type': 1, 'mult_nn': 3}), 3)
        self.assertEqual(query.get_member_count(
            {'eg_type': 2, 'mult_nn': 0}), 2)

    def test_prepare_stamps_the_profile_and_marker(self):
        flat = query.prepare_skill_config({
            'jobtype': 'train', 'driver': 'main', 'eg_type': 1,
            'mult_nn': 2})
        self.assertEqual(flat['profile'], 'eg_train')
        self.assertEqual(flat['mult_nn'], 2)
        self.assertTrue(flat['_profile_derived'])

    def test_prepare_leaves_mult_nn_unset_for_type_two(self):
        # The effective count is 2, but writing it back would read as a
        # user declaration and trip the skill's own exclusion check.
        flat = query.prepare_skill_config({
            'jobtype': 'train', 'driver': 'main', 'eg_type': 2,
            'mult_nn': 0})
        self.assertEqual(flat['profile'], 'eg_train')
        self.assertEqual(flat['mult_nn'], 0)


if __name__ == '__main__':
    unittest.main()