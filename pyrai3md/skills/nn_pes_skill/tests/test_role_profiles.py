"""
Tests for role-set profiles: any non-empty combination of eg, nac and soc.

A declared profile spells a fixed role set; a profile written with role
tokens joined by '-' names any subset and is resolved by the same query
interface. These checks pin the parsing, the method each spelling
expects, the serving composition from jobtype tokens, and the grid
targets for a pinned role-set training profile.
"""

import unittest

from pyrai3md.skills.nn_pes_skill import query
from pyrai3md.skills.nn_pes_skill.schema.method import (
    ROLE_ENERGY, ROLE_NAC, ROLE_SOC, parse_role_profile, profile_ensembles,
    profile_info, resolve_profile)


class TestRoleProfileParsing(unittest.TestCase):

    def test_role_tokens_map_to_ensembles(self):
        cases = {
            'eg-soc': ((ROLE_ENERGY, 'mlp_eg'), (ROLE_SOC, 'mlp_e')),
            'e-soc': ((ROLE_ENERGY, 'mlp_e'), (ROLE_SOC, 'mlp_e')),
            'g2-soc': ((ROLE_ENERGY, 'mlp_g2'), (ROLE_SOC, 'mlp_e')),
            'nac-soc': ((ROLE_NAC, 'mlp_nac'), (ROLE_SOC, 'mlp_e')),
            'nac2-soc': ((ROLE_NAC, 'mlp_nac2'), (ROLE_SOC, 'mlp_e')),
            'eg-nac2-soc': ((ROLE_ENERGY, 'mlp_eg'),
                            (ROLE_NAC, 'mlp_nac2'), (ROLE_SOC, 'mlp_e')),
            'soc': ((ROLE_SOC, 'mlp_e'),),
        }
        for name, ensembles in cases.items():
            self.assertEqual(profile_ensembles(name), ensembles, name)

    def test_training_step_is_recognized(self):
        info = profile_info('eg-soc_train')
        self.assertTrue(info['training'])
        self.assertEqual(info['method'], 'mlp_eg')
        self.assertFalse(profile_info('eg-soc')['training'])

    def test_bad_spellings_are_not_profiles(self):
        for name in ('eg-eg', 'nac-nac2', 'mlp-eg', 'eg-', '-soc',
                     'nosuch', 'energy-grad'):
            self.assertIsNone(parse_role_profile(name), name)

    def test_declared_names_keep_their_meaning(self):
        self.assertEqual(profile_info('eg_nac_soc_train')['method'],
                         'eg_nac')
        self.assertTrue(profile_info('mlp_eg_train')['legacy'])


class TestServingComposition(unittest.TestCase):

    def test_role_sets_are_composed_from_jobtype_tokens(self):
        cases = {
            ('mlp_eg', 'energy gradient soc'): 'eg-soc',
            ('mlp_e', 'energy soc'): 'e-soc',
            ('mlp_eg', 'energy gradient nac soc'): 'eg-nac-soc',
            ('mlp_nac2', 'nac soc'): 'nac2-soc',
            ('mlp_eg', 'md'): 'eg-nac',
        }
        for (method, jobtype), expected in cases.items():
            self.assertEqual(resolve_profile(method, jobtype), expected,
                             (method, jobtype))

    def test_declared_profiles_still_win(self):
        self.assertEqual(resolve_profile('mlp_eg', 'energy gradient'),
                         'mlp_eg_gradient')
        self.assertEqual(resolve_profile('eg_nac', 'energy gradient nac soc'),
                         'eg_nac_soc')
        self.assertEqual(resolve_profile('mlp_e', 'soc'), 'mlp_e_soc')

    def test_energy_head_capability_is_checked(self):
        with self.assertRaisesRegex(ValueError, 'gradient'):
            resolve_profile('mlp_e', 'energy gradient soc')
        with self.assertRaisesRegex(ValueError, 'energy'):
            resolve_profile('mlp_g2', 'energy soc')


class TestGridTargets(unittest.TestCase):

    def test_a_pinned_role_set_profile_reaches_the_scan(self):
        requirements = query.scan_requirements({
            'profile': 'eg-soc_train', 'method': 'mlp_eg',
            'train_data': 'data.json', 'train_mode': 'training',
            'mult_nn': 2})
        self.assertEqual(requirements['profile'], 'eg-soc_train')
        target = query.get_profile_target('eg-soc_train')
        self.assertEqual(target['sections'], ['eg', 'soc'])
        self.assertEqual(target['channels'], ['energy', 'gradient', 'soc'])


if __name__ == '__main__':
    unittest.main()