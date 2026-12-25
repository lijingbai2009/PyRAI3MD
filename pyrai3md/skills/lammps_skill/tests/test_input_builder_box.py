"""
Unit tests for the LAMMPS box arithmetic shared by both execution paths.

service/builder keeps one producer of box numbers now: the data file the
subprocess path writes and the box the resident path pushes into a live
LAMMPS instance both come from lattice_to_true_box. These tests pin that
producer against the LAMMPS read_data / change_box convention (the true
boxlo/boxhi bounds) and against the dump bounding-plane frame kept
separately, so a change here cannot quietly move one path away from the
other.

These tests do NOT require a LAMMPS installation.

Run: pytest lammps_skill/tests/test_input_builder_box.py -v

Nov 12 2026
By Jingbai Li

Hoffmann Institute of Advanced Materials
Shenzhen Polytechnic University
"""

import os

import numpy as np
import pytest

from ..schema.adapter import build_config
from ..schema.normalize import normalize
from ..schema.validate import validate
from ..service.builder import write_data_file
from ..service.builder.input_builder import (
    box_origin_shift, box_to_data_lines, lattice_to_true_box,
    parse_template_box_origin, resolve_live_box, true_box_to_lattice,
    wrap_coordinates_to_main_image, write_static_input_files)
from ..service.workflow import compile_workflow

ATOMS = ['O', 'H', 'H']
COORDS = [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]]

DATA = """LAMMPS Description

3  atoms
0  bonds
0  angles
0  dihedrals
0  impropers

2  atom types
0  bond types
0  angle types
0  dihedral types
0  improper types

0.0 10.0 xlo xhi
0.0 10.0 ylo yhi
0.0 10.0 zlo zhi

Masses

1 15.999
2 1.008

Atoms

1 1 1 -0.834 0.0000000000 0.0000000000 0.1173000000
2 1 2 0.417 0.0000000000 0.7572000000 -0.4692000000
3 1 2 0.417 0.0000000000 -0.7572000000 -0.4692000000
"""


def _make_config(**kwargs):
    raw = {
        'atoms': ATOMS,
        'coordinates': COORDS,
        'charges': 0,
        'multiplicity': 1,
        'profile': 'ff_gradient',
        'method': 'ff',
        'lammps_project': 'LAMMPS',
        'lammps_units': 'real',
    }
    raw.update(kwargs)
    return validate(normalize(build_config(raw)))


@pytest.fixture
def launch_dir(tmp_path, monkeypatch):
    """Launch directory carrying the topology template."""
    (tmp_path / 'LAMMPS.data').write_text(DATA)
    monkeypatch.chdir(tmp_path)
    return tmp_path


class TestLatticeToTrueBox:
    """The lattice maps onto true box bounds plus LAMMPS tilt factors."""

    def test_orthorhombic_keeps_origin_and_lengths(self):
        lattice = [[12.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 7.0]]
        box = lattice_to_true_box(lattice, 1.0, 2.0, 3.0)
        assert box['xlo'] == 1.0 and box['ylo'] == 2.0 and box['zlo'] == 3.0
        assert box['xhi'] == 13.0 and box['yhi'] == 11.0 and box['zhi'] == 10.0
        assert (box['xy'], box['xz'], box['yz']) == (0.0, 0.0, 0.0)

    def test_lower_triangular_elements_become_the_tilts(self):
        lattice = [[10.0, 0.0, 0.0], [1.5, 8.0, 0.0], [0.5, 0.25, 6.0]]
        box = lattice_to_true_box(lattice, 0.0, 0.0, 0.0)
        assert (box['xy'], box['xz'], box['yz']) == (1.5, 0.5, 0.25)

    def test_non_positive_length_is_refused(self):
        lattice = [[0.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 6.0]]
        with pytest.raises(RuntimeError, match='must be positive'):
            lattice_to_true_box(lattice, 0.0, 0.0, 0.0)

    def test_upper_triangular_lattice_is_refused(self):
        # A non-lower-triangular lattice cannot be written as a LAMMPS
        # data box; the framework triangularizes before it gets here.
        lattice = [[10.0, 1.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 6.0]]
        with pytest.raises(RuntimeError, match='lower-triangular'):
            lattice_to_true_box(lattice, 0.0, 0.0, 0.0)


class TestDataLines:
    """True bounds render directly to the lines read_data takes."""

    def test_orthorhombic_writes_three_lines_only(self):
        box = lattice_to_true_box([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0],
                                   [0.0, 0.0, 10.0]], 0.0, 0.0, 0.0)
        lines = box_to_data_lines(box)
        assert len(lines) == 3
        assert lines == [
            '0.0000000000 10.0000000000 xlo xhi',
            '0.0000000000 10.0000000000 ylo yhi',
            '0.0000000000 10.0000000000 zlo zhi',
        ]

    def test_positive_tilt_keeps_the_true_bounds(self):
        box = lattice_to_true_box([[10.0, 0.0, 0.0], [2.0, 10.0, 0.0],
                                   [1.0, 1.0, 10.0]], 0.0, 0.0, 0.0)
        lines = box_to_data_lines(box)
        # read_data takes these as boxlo/boxhi and derives the bounding
        # planes itself; the shear must not stretch xlo/xhi or ylo/yhi.
        assert float(lines[0].split()[0]) == pytest.approx(0.0)
        assert float(lines[0].split()[1]) == pytest.approx(10.0)
        assert float(lines[1].split()[0]) == pytest.approx(0.0)
        assert float(lines[1].split()[1]) == pytest.approx(10.0)
        assert lines[3] == '2.0000000000 1.0000000000 1.0000000000 xy xz yz'

    def test_negative_tilt_does_not_move_the_near_plane(self):
        # The regression the TMDCNBD/DFCA jobs hit: a negative tilt used to
        # pull xlo below zero and stretch the box the engine read.
        box = lattice_to_true_box([[10.0, 0.0, 0.0], [-2.0, 10.0, 0.0],
                                   [0.0, 0.0, 10.0]], 0.0, 0.0, 0.0)
        lines = box_to_data_lines(box)
        assert float(lines[0].split()[0]) == pytest.approx(0.0)
        assert float(lines[0].split()[1]) == pytest.approx(10.0)
        assert float(lines[1].split()[0]) == pytest.approx(0.0)

    def test_rendered_lines_are_the_true_box_numbers(self):
        for xy, xz, yz in ((2.0, 1.0, 1.0), (-2.0, 1.0, -1.0),
                           (0.0, -3.0, 0.5), (-1.0, -2.0, -3.0)):
            box = lattice_to_true_box(
                [[10.0, 0.0, 0.0], [xy, 8.0, 0.0], [xz, yz, 6.0]],
                0.5, 1.5, 2.5)
            lines = box_to_data_lines(box)
            assert lines[0] == '0.5000000000 10.5000000000 xlo xhi'
            assert lines[1] == '1.5000000000 9.5000000000 ylo yhi'
            assert lines[2] == '2.5000000000 8.5000000000 zlo zhi'
            assert lines[3].split()[3:] == ['xy', 'xz', 'yz']

    def test_zero_tilt_stays_orthorhombic(self):
        box = lattice_to_true_box([[10.0, 0.0, 0.0], [1e-12, 8.0, 0.0],
                                   [0.0, 0.0, 6.0]], 0.0, 0.0, 0.0)
        assert len(box_to_data_lines(box)) == 3

    def test_read_data_bounds_keep_the_cell_volume(self):
        # Decode the written header the way read_data does (true bounds,
        # no bounding-plane undo) and check the lattice a real LAMMPS run
        # would store: length and volume must be the framework's, not the
        # +4.8% inflated box seen on the tilted production jobs.
        lattice = [[16.033, 0.0, 0.0],
                   [-2.5, 15.2, 0.0],
                   [0.7, -0.4, 17.1]]
        box = lattice_to_true_box(lattice, 0.0, 0.0, 0.0)
        lines = box_to_data_lines(box)
        bounds = {}
        for line, axis in zip(lines[:3], 'xyz'):
            bounds[axis + 'lo'] = float(line.split()[0])
            bounds[axis + 'hi'] = float(line.split()[1])
        tilts = dict(zip(('xy', 'xz', 'yz'),
                         (float(token) for token in lines[3].split()[:3])))
        back = np.asarray(true_box_to_lattice(bounds, tilts))
        assert back[0][0] == pytest.approx(16.033)
        assert float(np.linalg.det(back)) == pytest.approx(
            float(np.linalg.det(np.asarray(lattice))))
        # And the bounding span a dump would print is genuinely larger.
        assert bounds['xhi'] - bounds['xlo'] == pytest.approx(16.033)


    def test_write_data_file_keeps_the_true_tilted_bounds(self,
                                                         launch_dir):
        config = _make_config(
            pbc=[1, 1, 1],
            lattice_vector=[[10.0, 0.0, 0.0], [-2.0, 10.0, 0.0],
                            [0.0, 0.0, 10.0]])
        write_data_file(config, str(launch_dir))
        text = (launch_dir / 'LAMMPS.data').read_text()
        assert '0.0000000000 10.0000000000 xlo xhi' in text
        assert '-2.0000000000 0.0000000000 0.0000000000 xy xz yz' in text


class TestTemplateOrigin:
    """The writer keeps the template's lo planes."""

    def test_origin_and_indices_are_reported(self):
        lines = ['0.5 10.5 xlo xhi', '1.5 11.5 ylo yhi', '2.5 12.5 zlo zhi']
        origin, box_idx = parse_template_box_origin(lines, 'x.data')
        assert origin == (0.5, 1.5, 2.5)
        assert [box_idx[label][0] for label in
                ('xlo xhi', 'ylo yhi', 'zlo zhi')] == [0, 1, 2]

    def test_incomplete_box_is_named(self):
        with pytest.raises(RuntimeError, match='x.data'):
            parse_template_box_origin(['0.0 10.0 xlo xhi'], 'x.data')

    def test_nonzero_origin_shifts_atoms_and_counts_together(self,
                                                             launch_dir):
        data = DATA
        for axis in 'xyz':
            data = data.replace(f'0.0 10.0 {axis}lo {axis}hi',
                                f'-5.0 5.0 {axis}lo {axis}hi')
        (launch_dir / 'LAMMPS.data').write_text(data)
        config = _make_config(
            pbc=[1, 1, 1],
            lattice_vector=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0],
                            [0.0, 0.0, 10.0]],
            coordinates=[[9.0, 9.0, 9.0], [1.0, 2.0, 3.0],
                         [4.0, 4.0, 4.0]])
        config.system.image = [[0, 0, 0], [1, 0, 0], [0, 0, 0]]
        write_data_file(config, str(launch_dir))
        text = (launch_dir / 'LAMMPS.data').read_text()
        lines = text.splitlines()
        start = next(i for i, line in enumerate(lines)
                     if line.split('#')[0].strip() == 'Atoms')
        rows = []
        for line in lines[start + 2:]:
            tokens = line.split()
            if not tokens:
                break
            rows.append(tokens)
        coords = np.asarray([[float(v) for v in row[4:7]] for row in rows])
        flags = np.asarray([[int(v) for v in row[7:10]] for row in rows])
        # Atom 1 at 9 A (relative to origin 0) sits outside the -5..5 box:
        # it moves to -1 A with its count +1, leaving the continuous
        # position at 9 A unchanged.
        assert coords[0] == pytest.approx([-1.0, -1.0, -1.0])
        assert flags[0].tolist() == [1, 1, 1]
        assert coords[1] == pytest.approx([1.0, 2.0, 3.0])
        assert flags[1].tolist() == [1, 0, 0]
        original = np.asarray([[9.0, 9.0, 9.0], [1.0, 2.0, 3.0],
                               [4.0, 4.0, 4.0]])
        counts = np.asarray([[0, 0, 0], [1, 0, 0], [0, 0, 0]])
        np.testing.assert_allclose(
            coords + flags @ (np.eye(3) * 10.0),
            original + counts @ (np.eye(3) * 10.0), atol=1e-8)


class TestResolveLiveBox:
    """pbc stays the authority for whether the framework cell applies."""

    def test_non_periodic_run_keeps_the_template_box(self, launch_dir):
        config = _make_config(pbc=[0, 0, 0])
        assert resolve_live_box(config, (0.0, 0.0, 0.0)) is None

    def test_lattice_vector_is_preferred(self, launch_dir):
        config = _make_config(
            pbc=[1, 1, 1],
            lattice_vector=[[12.0, 0.0, 0.0], [1.0, 9.0, 0.0],
                            [0.5, 0.25, 7.0]])
        box = resolve_live_box(config, (0.0, 0.0, 0.0))
        assert box['xy'] == 1.0 and box['yz'] == 0.25
        # change_box takes the true boxlo/boxhi bounds, the same numbers
        # read_data takes from the data file; the engine derives the
        # bounding planes itself.
        assert box['xhi'] == pytest.approx(12.0)
        assert box['yhi'] == pytest.approx(9.0)
        assert box['zhi'] == pytest.approx(7.0)
        assert box == lattice_to_true_box(
            [[12.0, 0.0, 0.0], [1.0, 9.0, 0.0], [0.5, 0.25, 7.0]],
            0.0, 0.0, 0.0)

    def test_the_step_box_is_the_data_file_box(self, launch_dir):
        # One convention, one source: whatever the resident path is told to
        # move the domain to is what the subprocess path would have read.
        lattice = [[12.0, 0.0, 0.0], [1.0, 9.0, 0.0], [0.5, 0.25, 7.0]]
        config = _make_config(pbc=[1, 1, 1], lattice_vector=lattice)
        box = resolve_live_box(config, (0.0, 0.0, 0.0))
        stated = box_to_data_lines(lattice_to_true_box(lattice, 0.0, 0.0,
                                                       0.0))
        assert [f"{box[key]:.10f}" for key in
                ('xlo', 'xhi', 'ylo', 'yhi', 'zlo', 'zhi')] == [
                    token for line in stated[:3] for token in line.split()[:2]]

    def test_cell_parameters_are_the_fallback(self, launch_dir):
        config = _make_config(pbc=[1, 1, 1], lattice_vector=[],
                             cell=[10.0, 10.0, 10.0, 90.0, 90.0, 90.0])
        box = resolve_live_box(config, (0.0, 0.0, 0.0))
        assert box['xhi'] == pytest.approx(10.0)
        assert abs(box['xy']) < 1e-9 and abs(box['yz']) < 1e-9


class TestCoordinateWrapping:
    """Main-image folding and template-origin alignment."""

    def test_continuous_view_folds_back_to_the_main_image(self):
        lattice = np.eye(3) * 10.0
        image = [[0, 0, -1], [0, 0, 0], [-1, 0, 0]]
        continuous = [[1.0, 2.0, -0.705537],
                      [4.0, 5.0, 6.0],
                      [-0.25, 1.0, 2.0]]
        wrapped = np.asarray(wrap_coordinates_to_main_image(
            continuous, image, lattice))
        assert np.all(wrapped >= 0.0) and np.all(wrapped < 10.0)
        rebuilt = wrapped + np.asarray(image) @ lattice
        np.testing.assert_allclose(rebuilt, continuous, atol=1e-10)

    def test_no_image_returns_the_object_unchanged(self):
        coords = [[1.0, 2.0, 3.0]]
        lattice = np.eye(3) * 10.0
        assert wrap_coordinates_to_main_image(coords, [], lattice) is coords
        assert wrap_coordinates_to_main_image(coords, None, lattice) is coords
        assert wrap_coordinates_to_main_image(coords, [[1, 0, 0]],
                                              None) is coords

    def test_an_ndarray_stays_an_ndarray(self):
        coords = np.asarray([[1.0, 2.0, 3.0]])
        wrapped = wrap_coordinates_to_main_image(
            coords, [[0, 0, 0]], np.eye(3) * 10.0)
        assert isinstance(wrapped, np.ndarray)
        np.testing.assert_allclose(wrapped, coords, atol=1e-12)

    def test_triclinic_main_image_fold_round_trips(self):
        lattice = np.asarray([[10.0, 0.0, 0.0],
                              [1.5, 8.0, 0.0],
                              [0.5, 0.25, 6.0]])
        image = np.asarray([[0, 0, -1], [-1, 0, 0], [0, 0, 0]])
        wrapped = np.asarray([[1.0, 2.0, 1.0],
                              [9.0, 7.5, 5.5],
                              [4.0, 3.0, 2.0]])
        continuous = wrapped + image @ lattice
        folded = np.asarray(wrap_coordinates_to_main_image(
            continuous, image.tolist(), lattice.tolist()))
        frac = folded @ np.linalg.inv(lattice)
        assert np.all(frac >= 0.0) and np.all(frac < 1.0)
        np.testing.assert_allclose(
            folded + image @ lattice, continuous, atol=1e-10)

    def test_zero_origin_shift_is_the_identity(self):
        coords = [[1.0, 2.0, 3.0]]
        image = [[0, 0, -1]]
        lattice = np.eye(3) * 10.0
        assert box_origin_shift(coords, image, lattice, [1, 1, 1],
                                (0.0, 0.0, 0.0)) == (coords, image)

    def test_nonzero_origin_moves_the_box_without_moving_the_atoms(self):
        lattice = np.asarray([[10.0, 0.0, 0.0],
                              [1.5, 8.0, 0.0],
                              [0.5, 0.25, 6.0]])
        origin = (-5.0, -4.0, -3.0)
        wrapped = np.asarray([[1.0, 2.0, 1.0],
                              [9.0, 7.5, 5.5]])
        image = np.asarray([[1, 0, -1], [0, 0, 0]])
        new_wrapped, new_image = box_origin_shift(
            wrapped, image, lattice, [1, 1, 1], origin)
        new_wrapped = np.asarray(new_wrapped)
        new_image = np.asarray(new_image)
        frac = (new_wrapped - np.asarray(origin)) @ np.linalg.inv(lattice)
        assert np.all(frac >= 0.0) and np.all(frac < 1.0)
        np.testing.assert_allclose(
            new_wrapped + new_image @ lattice,
            wrapped + image @ lattice, atol=1e-10)


class TestStaticPackage:
    """The one-time package matches the data file the cold path writes."""

    def test_package_files_and_script_shape(self, launch_dir, tmp_path):
        config = _make_config(pbc=[1, 1, 1],
                              lattice_vector=[[10.0, 0.0, 0.0],
                                              [0.0, 10.0, 0.0],
                                              [0.0, 0.0, 10.0]])
        workflow = compile_workflow('ff_gradient')
        session = str(tmp_path / 'session')
        package = write_static_input_files(config, workflow, session, None)

        assert sorted(package['files']) == ['LAMMPS.data', 'LAMMPS_force.in']
        assert package['order'] == [1, 2, 3]
        assert package['natom'] == 3
        assert package['box']['xhi'] == 10.0

        script = open(f"{session}/LAMMPS_force.in").read()
        # The loaded script sets up output control and stops there: the
        # service applies a box and a geometry before it evaluates, so a
        # run on load would answer for a geometry no step had asked for.
        assert 'run 0' not in script
        assert 'thermo_style custom step pe etotal' in script
        assert 'compute Pconf all pressure NULL virial' not in script
        # The evaluation is the sequence every step replays, and without
        # debug it names no output file.
        assert package['step_tail'] == ['run 0']
        # A step is a run of zero steps, on both paths. `run 1 pre no` skips
        # the run's opening and measures 1.135 ms where `run 0` measures
        # 1.624 ms, but it is not the same calculation to the last bit, so it
        # is not what ships; the measurement and the reason are in
        # build_run_section and in dev/skills/LAMMPS_SKILL_DEVELOPMENT.md.
        assert 'pre no' not in script
        assert 'pre no' not in '\n'.join(package['step_tail'])
        assert 'write_dump' not in script
        assert '.energy' not in '\n'.join(package['step_tail'])
        assert 'LAMMPS_force.force' not in script

    def test_debug_sends_the_cold_write_commands_per_step(self, launch_dir,
                                                          tmp_path):
        config = _make_config(pbc=[1, 1, 1], debug=True, stress=True,
                              lattice_vector=[[10.0, 0.0, 0.0],
                                              [0.0, 10.0, 0.0],
                                              [0.0, 0.0, 10.0]])
        workflow = compile_workflow('ff_gradient')
        session = str(tmp_path / 'debug')
        package = write_static_input_files(config, workflow, session, None)
        tail = '\n'.join(package['step_tail'])

        # debug=true means a resident step leaves the same files behind as
        # the subprocess step it stands in for, so the per-step sequence
        # carries exactly those write commands.
        assert 'run 0' in tail
        assert 'print "${pyrai_pe}" file LAMMPS_force.energy' in tail
        assert 'write_dump all custom LAMMPS_force.coords' in tail
        assert 'write_dump all custom LAMMPS_force.force' in tail
        assert 'file LAMMPS_force.stress' in tail
        # The setup stays in the script, issued once, as on the cold path.
        script = open(f"{session}/LAMMPS_force.in").read()
        assert 'compute Pconf all pressure NULL virial' in script
        assert 'run 0' not in script

    def test_data_file_matches_the_cold_writer(self, launch_dir, tmp_path):
        config = _make_config(pbc=[1, 1, 1],
                              lattice_vector=[[11.0, 0.0, 0.0],
                                              [1.0, 9.0, 0.0],
                                              [0.0, 0.5, 8.0]])
        workflow = compile_workflow('ff_gradient')
        cold = str(tmp_path / 'cold')
        session = str(tmp_path / 'session')
        import os
        os.makedirs(cold)
        write_data_file(config, cold, None)
        write_static_input_files(config, workflow, session, None)

        with open(f'{cold}/LAMMPS.data') as f:
            cold_text = f.read()
        with open(f'{session}/LAMMPS.data') as f:
            session_text = f.read()
        assert cold_text == session_text
        assert 'xy xz yz' in cold_text
