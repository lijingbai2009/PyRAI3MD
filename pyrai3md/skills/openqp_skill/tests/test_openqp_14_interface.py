"""
======================================================================
Unit tests for the OpenQP 1.4 interface (nc-cv-staged branch).

Covered here, without an OpenQP installation:

- MRSF kernel variants on the method: nc-mrsf / cv-mrsf / nc-cv-mrsf
  (underscore aliases and the legacy nccv flag) map to [tdhf] type;
- the <project>.<table> export names and the spin-label placement
  (`<project>.grad_t_2`, `<project>.energies_s`, ...);
- the six-column <project>.sscme table;
- [nac] type (nac_algorithm) and its analytic scope;
- per-ladder static-NAC selectors (nac_s / nac_t) and their refusals;
- the NC-only quintet boundary.

Dec 11 2026
By Jingbai Li

Hoffmann Institute of Advanced Materials
Shenzhen Polytechnic University
======================================================================
"""

import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from pyrai3md.skills.openqp_skill.schema.adapter import build_config
from pyrai3md.skills.openqp_skill.schema.method import (
    canonical_method, is_mrsf_method, mrsf_kernel, resolve_profile)
from pyrai3md.skills.openqp_skill.schema.normalize import normalize
from pyrai3md.skills.openqp_skill.schema.validate import (
    ssc_is_requested, soc_is_requested, validate, validate_per_ladder_nac)
from pyrai3md.skills.openqp_skill.service.builder.input_builder import (
    build_input)
from pyrai3md.skills.openqp_skill.service.parser.output_parser import (
    export_name, parse_export_files)
from pyrai3md.skills.openqp_skill.service.workflow.compiler import (
    compile_workflow)

ATOMS = ['C', 'C', 'H', 'H', 'H', 'H']
COORDS = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.33], [0.0, 0.92, -0.57],
          [0.0, -0.92, -0.57], [0.92, 0.0, 1.9], [-0.92, 0.0, 1.9]]


def _config(**extra):
    raw = {
        'atoms': list(ATOMS),
        'coordinates': [list(row) for row in COORDS],
        'charges': 0,
        'multiplicity': 1,
        'nstate': 3,
        'state_spin': [0, 0, 0],
        'target_states': [0, 1, 2],
        'profile': 'mrsf_gradient',
        'method': 'mrsf',
        'basis': 'sto-3g',
        'functional': 'bhhlyp',
        'jobtype': 'energy gradient',
        'execution_mode': 'local',
        'project': 'probe',
    }
    raw.update(extra)
    return validate(normalize(build_config(raw)))


def _workflow(config, has_nac=False):
    return compile_workflow(
        config.calculation.profile,
        nac_type=config.calculation.nac_type,
        is_soc=soc_is_requested(config.calculation),
        is_ssc=ssc_is_requested(config.calculation),
        has_grad='gradient' in str(config.calculation.jobtype).split(),
        has_nac=has_nac,
        has_grad_t=bool(config.calculation.grad_t),
    )


class TestMethodVocabulary(unittest.TestCase):

    def test_kernel_aliases_are_canonicalized(self):
        self.assertEqual(canonical_method('nc_mrsf'), 'nc-mrsf')
        self.assertEqual(canonical_method('CV-MRSF'), 'cv-mrsf')
        self.assertEqual(canonical_method('nc_cv_mrsf'), 'nc-cv-mrsf')
        for method, kernel in (('mrsf', 'plain'), ('nc-mrsf', 'nc'),
                               ('cv-mrsf', 'cv'), ('nc-cv-mrsf', 'nc-cv')):
            self.assertTrue(is_mrsf_method(method))
            self.assertEqual(mrsf_kernel(method), kernel)

    def test_variants_resolve_to_the_mrsf_profiles(self):
        self.assertEqual(resolve_profile('nc-mrsf', 'energy gradient'),
                         'mrsf_gradient')
        self.assertEqual(resolve_profile('cv-mrsf', 'energy nac'),
                         'mrsf_nac')
        self.assertEqual(resolve_profile('nc-cv-mrsf', 'energy soc'),
                         'mrsf_soc')

    def test_variant_is_the_tdhf_type(self):
        for method in ('nc-mrsf', 'cv-mrsf', 'nc-cv-mrsf'):
            config = _config(method=method)
            text = build_input(config, _workflow(config))
            self.assertIn('type=%s\n' % method, text)
            self.assertEqual(config.calculation.td_type, method)

    def test_nccv_is_the_nc_cv_alias(self):
        config = _config(method='mrsf', nccv=True)
        self.assertEqual(config.calculation.method, 'nc-cv-mrsf')
        self.assertTrue(config.calculation.nccv)
        self.assertIn('type=nc-cv-mrsf\n',
                      build_input(config, _workflow(config)))

    def test_nc_cv_alias_is_used_on_the_coupling_driver(self):
        # OpenQP 1.4 accepts nc_spc on the ssc/soc/prop/data drivers too,
        # so the alias is written as-is and expanded by the engine.
        config = _config(method='nc-cv-mrsf', profile='mrsf_ssc',
                         state_spin=[0, 4], nstate=2, target_states=[0, 1],
                         jobtype='energy ssc', nstate_q=1)
        text = build_input(config, _workflow(config))
        self.assertIn('type=nc-cv-mrsf\n', text)
        self.assertNotIn('nc_kernel=', text)
        self.assertNotIn('cv_nc_qkernel', text)

    def test_nccv_conflicts_are_refused(self):
        with self.assertRaises(ValueError):
            _config(method='nc-mrsf', nccv=True)
        with self.assertRaises(ValueError):
            _config(method='tddft', nccv=True)


class TestExportNames(unittest.TestCase):

    def test_project_prefix(self):
        config = _config()
        self.assertEqual(export_name(config, 'energies'), 'probe.energies')
        self.assertEqual(export_name(config, 'grad_s_2'), 'probe.grad_s_2')

    def test_missing_project_is_refused(self):
        with self.assertRaises(RuntimeError):
            export_name(SimpleNamespace(project=''), 'energies')

    def test_two_manifold_labels_do_not_overwrite(self):
        config = _config(profile='mrsf_gradient',
                         state_spin=[0, 0, 2], nstate=3,
                         target_states=[0, 2], grad_s=[1], grad_t=[1],
                         jobtype='energy gradient')
        wf = _workflow(config)
        with tempfile.TemporaryDirectory() as tmp:
            np.savetxt(os.path.join(tmp, 'probe.energies_s'),
                       np.array([0.0, -1.0, -2.0])[:, None])
            np.savetxt(os.path.join(tmp, 'probe.energies_t'),
                       np.array([0.0, -3.0, -4.0])[:, None])
            np.savetxt(os.path.join(tmp, 'probe.grad_s_1'),
                       np.full((len(ATOMS), 3), 1.0))
            np.savetxt(os.path.join(tmp, 'probe.grad_t_1'),
                       np.full((len(ATOMS), 3), 2.0))
            results = parse_export_files(config, tmp, wf)
        self.assertAlmostEqual(results['energy'][0], -1.0, places=9)
        self.assertAlmostEqual(results['energy'][2], -3.0, places=9)
        self.assertAlmostEqual(results['gradient'][0][0][0], 1.0, places=9)
        self.assertAlmostEqual(results['gradient'][2][0][0], 2.0, places=9)

    def test_two_manifold_never_falls_back_to_bare_names(self):
        config = _config(profile='mrsf_gradient',
                         state_spin=[0, 0, 2], nstate=3,
                         target_states=[0, 2], grad_t=[1],
                         jobtype='energy gradient')
        wf = _workflow(config)
        with tempfile.TemporaryDirectory() as tmp:
            # Only the bare channel a numerical worker would write exists;
            # the labelled ladders the reader needs were never published.
            np.savetxt(os.path.join(tmp, 'probe.energies'),
                       np.array([0.0, -1.0, -2.0])[:, None])
            with self.assertRaises(RuntimeError) as ctx:
                parse_export_files(config, tmp, wf)
        self.assertIn('energies_s', str(ctx.exception))


class TestSscmeTable(unittest.TestCase):

    def test_six_column_table_is_collapsed_over_m(self):
        config = _config(profile='mrsf_ssc', method='nc-cv-mrsf',
                         state_spin=[0, 4], nstate=2, target_states=[0, 1],
                         jobtype='energy ssc', nstate_s=1, nstate_q=1)
        wf = _workflow(config)
        with tempfile.TemporaryDirectory() as tmp:
            np.savetxt(os.path.join(tmp, 'probe.energies_s'),
                       np.array([0.0, -1.0])[:, None])
            np.savetxt(os.path.join(tmp, 'probe.energies_q'),
                       np.array([0.0, -0.5])[:, None])
            # Re/Im stay zero so the assertion proves the Absolute column
            # is the one being collapsed.
            rows = [[0, 0, ms, 0.0, 0.0, value] for ms, value in
                    zip(range(-2, 3), (1.0, 2.0, 3.0, 4.0, 5.0))]
            np.savetxt(
                os.path.join(tmp, 'probe.sscme'), np.array(rows),
                header='S_index Q_index M Re(cm-1) Im(cm-1) Absolute(cm-1)')
            results = parse_export_files(config, tmp, wf)
        self.assertEqual(len(results['ssc']), 1)
        self.assertAlmostEqual(float(results['ssc'][0]), np.sqrt(55.0),
                               places=9)
        self.assertAlmostEqual(results['energy'][1], -0.5, places=9)

    def test_a_four_column_sscme_is_refused(self):
        config = _config(profile='mrsf_ssc', method='nc-cv-mrsf',
                         state_spin=[0, 4], nstate=2, target_states=[0, 1],
                         jobtype='energy ssc', nstate_s=1, nstate_q=1)
        wf = _workflow(config)
        with tempfile.TemporaryDirectory() as tmp:
            np.savetxt(os.path.join(tmp, 'probe.energies_s'),
                       np.array([0.0, -1.0])[:, None])
            rows = [[0, 0, ms, value] for ms, value in
                    zip(range(-2, 3), (1.0, 2.0, 3.0, 4.0, 5.0))]
            np.savetxt(os.path.join(tmp, 'probe.sscme'), np.array(rows))
            with self.assertRaises(RuntimeError) as ctx:
                parse_export_files(config, tmp, wf)
        self.assertIn('six', str(ctx.exception))

    def test_a_missing_sscme_is_refused(self):
        config = _config(profile='mrsf_ssc', method='nc-cv-mrsf',
                         state_spin=[0, 4], nstate=2, target_states=[0, 1],
                         jobtype='energy ssc', nstate_s=1, nstate_q=1)
        wf = _workflow(config)
        with tempfile.TemporaryDirectory() as tmp:
            np.savetxt(os.path.join(tmp, 'probe.energies_s'),
                       np.array([0.0, -1.0])[:, None])
            with self.assertRaises(RuntimeError) as ctx:
                parse_export_files(config, tmp, wf)
        self.assertIn('sscme', str(ctx.exception))


class TestAnalyticNac(unittest.TestCase):

    def test_type_line_and_default_conv_tightening(self):
        config = _config(profile='mrsf_nac', jobtype='nac',
                         target_nac_pair=[[0, 1]],
                         nac_algorithm='analytical')
        text = build_input(config, _workflow(config, has_nac=True))
        self.assertIn('runtype=nac', text)
        self.assertIn('type=analytical', text)
        self.assertIn('conv=1e-08', text)

    def test_explicit_loose_convergence_is_refused(self):
        with self.assertRaises(ValueError) as ctx:
            _config(profile='mrsf_nac', jobtype='nac',
                    target_nac_pair=[[0, 1]],
                    nac_algorithm='analytical', scf_converge=1e-5)
        self.assertIn('1e-8', str(ctx.exception))

    def test_embedded_and_relativistic_runs_are_refused(self):
        with self.assertRaises(ValueError):
            _config(profile='mrsf_nac', jobtype='nac',
                    target_nac_pair=[[0, 1]], nac_algorithm='analytical',
                    embedding=True)
        with self.assertRaises(ValueError):
            _config(profile='mrsf_nac', jobtype='nac',
                    target_nac_pair=[[0, 1]], nac_algorithm='analytical',
                    scal_rel=2)

    def test_embedding_none_is_not_an_embedding(self):
        config = _config(profile='mrsf_nac', jobtype='nac',
                         target_nac_pair=[[0, 1]],
                         nac_algorithm='analytical', embedding='none')
        self.assertIn('type=analytical',
                      build_input(config, _workflow(config, has_nac=True)))

    def test_cv_analytical_requires_bhhlyp(self):
        with self.assertRaises(ValueError) as ctx:
            _config(method='cv-mrsf', profile='mrsf_nac', jobtype='nac',
                    target_nac_pair=[[0, 1]], nac_algorithm='analytical',
                    functional='pbe')
        self.assertIn('BHHLYP', str(ctx.exception))

    def test_auto_keeps_numerical_for_cv(self):
        config = _config(method='cv-mrsf', profile='mrsf_nac',
                         jobtype='nac', target_nac_pair=[[0, 1]])
        text = build_input(config, _workflow(config, has_nac=True))
        self.assertNotIn('type=analytical', text)


class TestPerLadderNac(unittest.TestCase):

    def test_two_manifold_writes_ladder_selectors(self):
        config = _config(method='cv-mrsf', profile='mrsf_all_in_one',
                         state_spin=[0, 0, 2], nstate=3,
                         target_states=[0, 1, 2], grad_t=[1],
                         target_nac_pair=[[0, 1]],
                         jobtype='energy gradient nac', nac_type='nac')
        wf = _workflow(config, has_nac=True)
        self.assertTrue(wf.two_manifold)
        text = build_input(config, wf)
        self.assertIn('nac_s=1 2', text)
        self.assertNotIn('nac=nac\n', text)

    def test_triplet_pair_uses_the_t_selector(self):
        config = _config(method='cv-mrsf', profile='mrsf_all_in_one',
                         state_spin=[0, 0, 2, 2], nstate=4,
                         target_states=[0, 1, 2, 3], grad_t=[1],
                         target_nac_pair=[[2, 3]],
                         jobtype='energy gradient nac', nac_type='nac')
        text = build_input(config, _workflow(config, has_nac=True))
        self.assertIn('nac_t=1 2', text)
        self.assertNotIn('nac_s=', text)

    def test_quintet_pair_is_refused(self):
        system = SimpleNamespace(state_spin=[0, 4, 4], nstate=3,
                                 nstate_s=1, nstate_t=0, nstate_q=2,
                                 nac_pair_map=[])
        calculation = SimpleNamespace(
            profile='mrsf_all_in_one', nac_type='nac',
            target_nac_pair=[[1, 2]], grad_t=[1], nac_algorithm='',
            soc_2e=1, dosoc=0, jobtype='energy gradient nac')
        with self.assertRaises(ValueError) as ctx:
            validate_per_ladder_nac(system, calculation)
        self.assertIn('quintet', str(ctx.exception).lower())

    def test_cross_ladder_pair_is_refused(self):
        system = SimpleNamespace(state_spin=[0, 2], nstate=2,
                                 nstate_s=1, nstate_t=1, nstate_q=0,
                                 nac_pair_map=[])
        calculation = SimpleNamespace(
            profile='mrsf_all_in_one', nac_type='nac',
            target_nac_pair=[[0, 1]], grad_t=[1], nac_algorithm='',
            jobtype='energy gradient nac')
        with self.assertRaises(ValueError) as ctx:
            validate_per_ladder_nac(system, calculation)
        self.assertIn('cross-ladder', str(ctx.exception))

    def test_analytical_triplet_pair_is_refused(self):
        system = SimpleNamespace(state_spin=[0, 2, 2], nstate=3,
                                 nstate_s=1, nstate_t=2, nstate_q=0,
                                 nac_pair_map=[])
        calculation = SimpleNamespace(
            profile='mrsf_all_in_one', nac_type='nac',
            target_nac_pair=[[1, 2]], grad_t=[1],
            nac_algorithm='analytical',
            jobtype='energy gradient nac')
        with self.assertRaises(ValueError) as ctx:
            validate_per_ladder_nac(system, calculation)
        self.assertIn('singlet ladder only', str(ctx.exception))


class TestEmbeddedQuintetGradient(unittest.TestCase):

    def test_embedded_quintet_gradient_is_refused(self):
        with self.assertRaises(ValueError) as ctx:
            _config(profile='mrsf_all_in_one', method='nc-cv-mrsf',
                    state_spin=[0, 4], nstate=2, target_states=[0, 1],
                    jobtype='energy gradient ssc', embedding=True)
        self.assertIn('grad_q', str(ctx.exception))

    def test_gas_phase_quintet_gradient_is_allowed(self):
        config = _config(profile='mrsf_all_in_one', method='cv-mrsf',
                         state_spin=[0, 4], nstate=2,
                         target_states=[0, 1], jobtype='energy gradient ssc')
        self.assertEqual(config.calculation.method, 'cv-mrsf')


class TestNcQuintetBoundary(unittest.TestCase):

    def test_nc_quintet_row_is_refused_with_the_engine_reason(self):
        with self.assertRaises(ValueError) as ctx:
            _config(method='nc-mrsf', profile='mrsf_ssc',
                    state_spin=[0, 4], nstate=2, target_states=[0, 1],
                    jobtype='energy ssc')
        self.assertIn('NC transverse kernel', str(ctx.exception))

    def test_cv_quintet_is_not_refused_by_the_nc_rule(self):
        config = _config(method='cv-mrsf', profile='mrsf_ssc',
                         state_spin=[0, 4], nstate=2, target_states=[0, 1],
                         jobtype='energy ssc', nstate_q=1)
        self.assertEqual(config.calculation.method, 'cv-mrsf')


if __name__ == '__main__':
    unittest.main()
