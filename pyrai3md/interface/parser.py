"""
======================================================================
This module provides the traditional input file parser for PyRAI3MD.
It reads PyRAI3MD input files (text or JSON format), splits them by
&SECTION markers, and extracts key-value pairs as raw strings.

No type conversion, no validation, no default filling is performed.
All values remain as raw strings for downstream Schema and Skill layers.

Jul 28 2026
By Jingbai Li

Hoffmann Institute of Advanced Materials
Shenzhen Polytechnic University
======================================================================
"""

import json
import os

import yaml


def parse_input(input_file):
    """Parse a PyRAI3MD input file into a complete raw configuration.

    This is the single entry point for the Interface layer. It performs:
    1. Parse input file to raw section dict
    2. Load coordinate and velocity files
    3. Validate that coordinates are resolved, unless the jobtype takes
       its structure from somewhere else (read artifacts, train/search
       datasets, prediction test data, adaptive initial conditions)

    Parameters
    ----------
    input_file : str
        Path to the input file.

    Returns
    -------
    dict
        Complete raw configuration with atoms, coordinates, and
        optionally velocities resolved. All values remain as raw
        strings or string lists (except coordinate arrays).

    Raises
    ------
    FileNotFoundError
        If the input file does not exist.
    ValueError
        If the file format is not recognized or coordinates missing.
    """
    if not os.path.exists(input_file):
        raise FileNotFoundError("Input file not found: %s" % input_file)

    # Detect format by extension or content
    _, ext = os.path.splitext(input_file)
    if ext.lower() == '.json':
        raw_config = _parse_json(input_file)
    elif ext.lower() in ('.yaml', '.yml'):
        raw_config = _parse_yaml(input_file)
    else:
        with open(input_file, 'r') as f:
            lines = f.readlines()
        raw_config = _parse_text(lines)

    # Load coordinate and velocity files
    raw_config = _load_coordinate_file(raw_config, input_file)

    # Resolve a skill-declared initial-guess file next to the input
    raw_config = _detect_initial_guess(raw_config, input_file)

    # Machine-learning and extraction runs take their structure from
    # somewhere other than the input (finished artifacts, a training or
    # test dataset, the initial-condition source); every other jobtype
    # needs atoms and coordinates resolved here.
    if _needs_structure(raw_config):
        _validate_structure(raw_config)

    return raw_config


def _parse_text(lines):
    """Parse text-format input into raw section dict.

    Rules (following classic format):
    - Lines starting with # are comments, stripped
    - Lines starting with & start a new section
    - Each subsequent line: first token = key, rest = value(s)
    - A key repeated in one section keeps both values (as a list), so the
      section's own reader can use or refuse them instead of losing one
    - Lines with < 2 tokens are skipped
    - All values stored as raw strings (single value) or
      raw string lists (multiple values on one line)

    Parameters
    ----------
    lines : list of str
        Lines from the input file.

    Returns
    -------
    dict
        Nested dict of sections and their key-value pairs.
    """
    sections = {}
    current_section = None
    index = 0
    total = len(lines)

    while index < total:
        # Strip whitespace
        line = lines[index].strip()

        # Strip inline comments (everything after #)
        # Matches classic behavior: line.split('#')[0]
        line = line.split('#')[0].strip()

        # Skip empty lines
        if not line:
            index += 1
            continue

        # New section marker
        if line.startswith('&'):
            section_name = line[1:].strip().lower()
            if section_name == 'end':
                # The classic format closes a section with `&end`. Filing it as
                # a section named 'end' was the framework's behaviour and it
                # swallowed every key that followed, which is the trap the
                # design document records in section 3.2; the loop simply stops
                # owning keys here. Every section, the constraint block
                # included, is flat `keyword value` lines, so nothing here needs
                # to know what a section means - the schema adapter reads it.
                current_section = None
                index += 1
                continue
            current_section = section_name
            if current_section not in sections:
                sections[current_section] = {}
            index += 1
            continue

        # Key-value pair within a section
        if current_section is not None:
            tokens = line.split()
            if len(tokens) < 2:
                # Skip lines without a value. The increment is written out
                # because this loop advances an index rather than iterating a
                # generator: a bare `continue` here would spin forever.
                index += 1
                continue

            key = tokens[0].lower()
            # Single value -> string, multiple values -> space-joined string
            # Keep as raw string for downstream type conversion
            if len(tokens) == 2:
                value = tokens[1]
            else:
                value = ' '.join(tokens[1:])

            # A keyword written twice in one section carries both values, and
            # they are kept in the order they appeared. Keeping only the last
            # was a silent discard: `grid depth 1 2` followed by
            # `grid nn_size 8 16` planned a scan over one axis, and nothing
            # downstream could tell that the other line had ever existed. A
            # section reader that cannot use several values for one keyword
            # now says so, and this loop still knows nothing about what any key
            # means.
            filed = sections[current_section]
            if key not in filed:
                filed[key] = value
            elif isinstance(filed[key], list):
                filed[key].append(value)
            else:
                filed[key] = [filed[key], value]

        index += 1

    return sections


def _parse_json(filepath):
    """Parse JSON-format input file.

    Parameters
    ----------
    filepath : str
        Path to the JSON input file.

    Returns
    -------
    dict
        Parsed JSON as a dictionary with lowercase section keys.
    """
    with open(filepath, 'r') as f:
        data = json.load(f)

    # Normalize section names to lowercase
    normalized = {}
    for key, value in data.items():
        normalized[key.lower()] = value

    return normalized


def _parse_yaml(filepath):
    """Parse YAML-format input file.

    YAML inputs use the nested section layout of the official
    workflow examples (control / molecule / md / environment /
    <skill short name>). Section names are normalized to lowercase,
    matching the JSON handling. Native YAML types are preserved
    (no raw-string conversion).

    Parameters
    ----------
    filepath : str
        Path to the YAML file.

    Returns
    -------
    dict
        Parsed YAML as a dictionary with lowercase top-level keys.

    Raises
    ------
    ValueError
        If the YAML file does not contain a mapping.
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(
            "YAML input must be a mapping of sections: %s" % filepath
        )

    # Normalize section names to lowercase
    normalized = {}
    for key, value in data.items():
        normalized[str(key).lower()] = value

    return normalized


def _section_path(value):
    """Reduce a `&molecule coord`/`velo` keyword to the file path it names.

    These keywords name one file each. A section that carried the same
    keyword on several lines now keeps every value rather than only the last
    one (see `_parse_text`), so a list arrives here: the entries of the
    classic row spelling are not paths, none of them was ever read as
    coordinates by this framework, and the same-basename `.xyz` fallback
    below is what has always supplied that geometry. The first value that is
    a path therefore wins and the rest are passed over.
    """
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, str) and os.path.isfile(item):
                return item
        return ''
    return value if isinstance(value, str) else ''


def _md_initcond_mode(raw_config):
    """Initial-condition mode of an md input, before schema validation."""
    value = _section_value(raw_config, ('md', 'dynamics'), 'initcond')
    key = str(value if value is not None else '').strip().lower()
    if key == '1':
        key = 'wigner'
    return key or '0'


def _md_title(raw_config, input_file):
    """The title naming an md run's default initial-condition files."""
    value = _section_value(raw_config, ('control',), 'title')
    title = str(value).strip() if value is not None else ''
    if title:
        return title
    return os.path.splitext(os.path.basename(input_file))[0]


def _md_existing_file(path, input_file):
    """Resolve an explicit md file path in the cwd or beside the input."""
    if not path:
        return None
    if os.path.isfile(path):
        return os.path.abspath(path)
    directory = os.path.dirname(os.path.abspath(input_file))
    beside = os.path.join(directory, path)
    if os.path.isfile(beside):
        return os.path.abspath(beside)
    return None


def _md_named_file(name, suffix, input_file):
    """Find `<name><suffix>`, beside the input first, then in the cwd."""
    filename = '%s%s' % (name, suffix)
    directory = os.path.dirname(os.path.abspath(input_file))
    candidates = [os.path.join(directory, filename), filename]
    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)
    return None


def _md_input_file(suffix, input_file):
    """Old same-basename fallback: `<input stem><suffix>`."""
    path = os.path.splitext(os.path.abspath(input_file))[0] + suffix
    return os.path.abspath(path) if os.path.isfile(path) else None


def _coord_has_velocities(path):
    """Whether an XYZ file's atom rows already carry velocities (6 numbers)."""
    try:
        with open(path) as handle:
            lines = handle.read().splitlines()
        if len(lines) < 3:
            return False
        natom = int(lines[0].split()[0])
        rows = [line.split() for line in lines[2:2 + natom]
                if line.strip()]
    except (OSError, IndexError, ValueError):
        return False
    if natom < 1 or len(rows) != natom:
        return False
    return all(len(row) >= 7 for row in rows)


def _md_velocity_file(coord_file, molecule_velo):
    """Resolve the velocity file of an md coordinate source."""
    if molecule_velo:
        return os.path.abspath(molecule_velo)
    base = os.path.splitext(coord_file)[0]
    for suffix in ('.velo', '.velocity.xyz'):
        candidate = base + suffix
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return None


def _read_md_source(coord_file, combined, velo_file):
    """Read one coordinate/velocity source for md."""
    import numpy as np
    from ..utilities.io import read_coord, read_float_from_text

    if combined:
        from ..workflow.initcond import read_init_symbols, read_init_xyz
        symbols = read_init_symbols(coord_file)
        frames = read_init_xyz(coord_file)
        coordinates, velocities = frames[0]
        return list(symbols), coordinates, velocities

    base = os.path.splitext(coord_file)[0]
    atoms, coordinates, _ignored = read_coord(base)
    symbols = [str(atom) for atom in np.asarray(atoms).flatten()]
    velocities = np.asarray(read_float_from_text(velo_file), dtype=float)
    if velocities.shape != coordinates.shape:
        raise ValueError(
            "velocity file %s has shape %s but %s has %d atom(s) (expected %s)"
            % (velo_file, velocities.shape, coord_file,
               len(symbols), coordinates.shape))
    return symbols, coordinates, velocities


def _store_md_geometry(raw_config, symbols, coordinates, velocities):
    """Write a resolved md starting point into the raw configuration."""
    raw_config['atoms'] = list(symbols)
    raw_config['coordinates'] = coordinates.tolist()
    raw_config['velocities'] = velocities.tolist()


def _load_md_coordinate_file(raw_config, input_file, inline=False):
    """Resolve md geometry/velocity sources from initcond and coord/velo.

    For jobtype md the initial-condition mode decides the default files:

    - initcond 0/none: `<title>.xyz` plus `<title>.velo` (same-base
      `.velocity.xyz` accepted);
    - initcond read/load: `<title>.init.xyz` (coordinates + velocities);
    - initcond wigner/boltzmann: no coordinate file is required here; the
      frequency record supplies the samples.

    `&molecule coord` overrides the default coordinate file for every mode
    that reads one. When that file does not carry velocities itself, the
    same-base `.velo`/`.velocity.xyz` file (or `&molecule velo`) is used;
    a missing velocity file for md is an error instead of zero velocities.
    """
    from ..utilities.io import read_coord

    molecule = raw_config.get('molecule', {})
    if not isinstance(molecule, dict):
        molecule = {}
    coord_raw = _section_path(molecule.get('coord', ''))
    velo_raw = _section_path(molecule.get('velo', ''))
    coord_path = _md_existing_file(coord_raw, input_file)
    if coord_raw and coord_path is None:
        raise FileNotFoundError(
            "Coordinate file not found: %s" % coord_raw)
    velo_path = _md_existing_file(velo_raw, input_file)
    if velo_raw and velo_path is None:
        raise FileNotFoundError(
            "Velocity file not found: %s" % velo_raw)

    initcond = _md_initcond_mode(raw_config)
    title = _md_title(raw_config, input_file)

    def resolve_override():
        coord_file = coord_path
        combined = _coord_has_velocities(coord_file)
        velo_file = None if combined else _md_velocity_file(
            coord_file, velo_path)
        if not combined and velo_file is None:
            base = os.path.splitext(coord_file)[0]
            raise FileNotFoundError(
                "Velocity file not found for %s: expected %s.velo or "
                "%s.velocity.xyz (or &molecule velo)"
                % (coord_file, base, base))
        symbols, coordinates, velocities = _read_md_source(
            coord_file, combined, velo_file)
        _store_md_geometry(raw_config, symbols, coordinates, velocities)
        raw_config['_initial_condition_files'] = {
            'coord': coord_file, 'velo': velo_file, 'combined': combined}
        return raw_config

    if initcond in ('read', 'load'):
        if coord_path:
            return resolve_override()
        init_file = _md_named_file(title, '.init.xyz', input_file)
        if init_file is None:
            init_file = _md_input_file('.init.xyz', input_file)
        if init_file is None:
            if inline:
                return raw_config
            raise FileNotFoundError(
                "Initial condition file not found for md initcond=%r: "
                "expected %s.init.xyz" % (initcond, title))
        symbols, coordinates, velocities = _read_md_source(
            init_file, True, None)
        _store_md_geometry(raw_config, symbols, coordinates, velocities)
        raw_config['_initial_condition_files'] = {
            'coord': init_file, 'velo': None, 'combined': True}
        return raw_config

    if initcond in ('wigner', 'boltzmann'):
        if coord_path:
            return resolve_override()
        return raw_config

    if initcond in ('0', 'none'):
        if coord_path:
            return resolve_override()
        if inline:
            return raw_config
        coord_file = _md_named_file(title, '.xyz', input_file)
        if coord_file is None:
            coord_file = _md_input_file('.xyz', input_file)
        if coord_file is None:
            raise FileNotFoundError(
                "Coordinate file not found for md initcond=%r: expected "
                "%s.xyz" % (initcond, title))
        combined = _coord_has_velocities(coord_file)
        velo_file = None if combined else _md_velocity_file(
            coord_file, velo_path)
        if not combined and velo_file is None:
            base = os.path.splitext(coord_file)[0]
            raise FileNotFoundError(
                "Velocity file not found for %s: expected %s.velo or "
                "%s.velocity.xyz (or &molecule velo)"
                % (coord_file, base, base))
        symbols, coordinates, velocities = _read_md_source(
            coord_file, combined, velo_file)
        _store_md_geometry(raw_config, symbols, coordinates, velocities)
        raw_config['_initial_condition_files'] = {
            'coord': coord_file, 'velo': velo_file, 'combined': combined}
        return raw_config

    # Unrecognized initcond: let the schema/workflow report it; do not
    # silently fall back to a generic coordinate-file route.
    return raw_config


def _load_coordinate_file(raw_config, input_file):
    """Resolve coordinate and velocity files for the calculation.

    Resolution order:
    1. If atoms/coordinates already in raw_config (config.json, customized
       pmd_env.yaml, or inline) -- use them directly.
    2. If &molecule section has 'coord' keyword pointing to an existing
       file -- read from that file.
    3. Fallback: look for same-basename .xyz file in the input file's
       directory (e.g., input.inp -> input.xyz).

    Velocity resolution:
    - If 'velo' keyword in &molecule points to an existing file -- read it.
    - Fallback: look for same-basename .velo or .velocity.xyz.
    - If no velocity file found -- fill with zeros.

    Jobtype md resolves its files from the ``initcond`` mode instead; see
    `_load_md_coordinate_file`.

    Parameters
    ----------
    raw_config : dict
        Parsed input configuration.
    input_file : str
        Path to the input file.

    Returns
    -------
    dict
        Updated raw_config with atoms, coordinates, and optionally velocities.
    """
    from ..utilities.io import read_coord

    inline = bool(raw_config.get('atoms'))

    if 'md' in _jobtype_tokens(raw_config):
        return _load_md_coordinate_file(raw_config, input_file,
                                       inline=inline)

    # Skip if atoms already specified (config.json, customized pmd_env.yaml)
    if inline:
        return raw_config

    # Extract coord/velo paths from &molecule section
    molecule = raw_config.get('molecule', {})
    if not isinstance(molecule, dict):
        molecule = {}
    coord_path = _section_path(molecule.get('coord', ''))
    velo_path = _section_path(molecule.get('velo', ''))

    # Get basename for fallback: input.inp -> input
    base = os.path.splitext(input_file)[0]

    # --- Resolve coordinate file ---
    coord_base = None  # basename for read_coord (without extension)
    if coord_path and os.path.isfile(coord_path):
        # Explicit coord keyword pointing to existing file
        coord_base = os.path.splitext(coord_path)[0]
    elif os.path.isfile(base + '.xyz'):
        # Fallback: same basename as input
        coord_base = base

    if coord_base is None:
        # No coordinate file found -- return as-is, downstream will handle
        return raw_config

    # Read coordinates (and velocities if available)
    try:
        atoms, coord, velo = read_coord(coord_base)
    except Exception as error:
        # A file that exists but cannot be read is an input error, not the
        # "no coordinates supplied" case handled above; name the file.
        raise ValueError(
            "could not read coordinates from %r: %s" % (coord_base, error)
        ) from error

    raw_config['atoms'] = atoms.flatten().tolist()
    raw_config['coordinates'] = coord.tolist()

    # --- Resolve velocity file ---
    velo_found = False
    if velo_path and os.path.isfile(velo_path):
        # Explicit velo keyword pointing to existing file
        from ..utilities.io import read_float_from_text
        import numpy as np
        velo = np.array(read_float_from_text(velo_path))
        velo_found = True
    else:
        # read_coord already checked .velo / .velocity.xyz
        natom = len(atoms.flatten())
        if os.path.exists(f'{coord_base}.velo') or os.path.exists(f'{coord_base}.velocity.xyz'):
            velo_found = True

    # Always set velocities (read_coord fills zeros if no .velo/.velocity.xyz)
    if velo is not None:
        raw_config['velocities'] = velo.tolist()
        if not velo_found:
            print(f'  [Info] No velocity file found for {input_file}. '
                  f'Initial velocities set to zero ({natom} atoms).')

    return raw_config


def _detect_initial_guess(raw_config, input_file):
    """Resolve a skill-declared initial-guess file next to the input.

    A skill that starts from a converged file states the channel in its
    manifest:

        initial_guess:
          suffix: .StrOrb
          field: guess_orbital

    The candidates are `{title}<suffix>` and `<input stem><suffix>` in
    the input's directory, title first (the same `title.*` convention as
    title.coord / title.velo). The resolved path is stored under
    'initial_guess' with the skill and field it belongs to; the task
    queue fills that field when the input left it empty. A skill that
    declares nothing is never consulted, so the framework names none of
    them.

    Parameters
    ----------
    raw_config : dict
        Parsed raw configuration.
    input_file : str
        Path to the PyRAI3MD input file.

    Returns
    -------
    dict
        Updated raw_config, with 'initial_guess' set when resolved.
    """
    control = raw_config.get('control', {})
    if not isinstance(control, dict):
        control = {}
    theory = control.get('theory') or []
    if not isinstance(theory, list):
        theory = [theory]
    title = str(control.get('title', '') or '')
    stem = os.path.splitext(input_file)[0]

    from ..skills.query import discover_all, get_declaration

    for label in theory:
        declared = get_declaration(label, 'initial_guess')
        suffix = str(declared.get('suffix') or '')
        field = str(declared.get('field') or '')
        if not suffix or not field:
            continue
        candidates = []
        if title:
            candidates.append(
                os.path.join(os.path.dirname(input_file), title + suffix))
        candidates.append(stem + suffix)
        for path in candidates:
            if os.path.isfile(path):
                meta = discover_all().get(str(label)) or {}
                raw_config['initial_guess'] = {
                    'skill': meta.get('_dir_name') or str(label),
                    'field': field,
                    'path': os.path.abspath(path),
                }
                return raw_config
    return raw_config


# Jobtypes that never read the input geometry: read extracts finished
# artifacts, train and search fit a dataset.
_STRUCTURE_FREE_JOBTYPES = frozenset({'read', 'train', 'search'})

# Adaptive sampling resolves its starting structures from one of these
# sources instead of the input molecule block.
_ADAPTIVE_STRUCTURE_SOURCES = frozenset(
    {'read', 'load', 'wigner', 'boltzmann'})


def _jobtype_tokens(raw_config):
    """The declared jobtype tokens, before normalization or validation."""
    if not isinstance(raw_config, dict):
        return []
    control = raw_config.get('control')
    value = control.get('jobtype', '') if isinstance(control, dict) else ''
    if not value:
        value = (raw_config.get('control.jobtype')
                 or raw_config.get('jobtype') or '')
    if isinstance(value, (list, tuple)):
        value = ' '.join(str(item) for item in value)
    return str(value).lower().split()


def _needs_structure(raw_config):
    """Whether the interface must resolve atoms and coordinates.

    Only the declaration is inspected here: whether the named source
    really exists is the workflow's own check.
    """
    tokens = _jobtype_tokens(raw_config)
    if not tokens:
        return True
    if _STRUCTURE_FREE_JOBTYPES.intersection(tokens):
        return False
    if 'prediction' in tokens:
        return not _declares_value(raw_config, 'pred_data')
    if 'adaptive' in tokens:
        initcond = _section_value(raw_config, ('md', 'dynamics'), 'initcond')
        mode = str(initcond or '0').strip().lower()
        return mode not in _ADAPTIVE_STRUCTURE_SOURCES
    if 'md' in tokens:
        return _md_initcond_mode(raw_config) not in _ADAPTIVE_STRUCTURE_SOURCES
    return True


def _section_value(raw_config, names, key):
    """First non-empty `key` value in one of the named sections."""
    for name in names:
        section = raw_config.get(name)
        if isinstance(section, dict):
            value = section.get(key)
            if str(value if value is not None else '').strip():
                return value
    for name in names:
        value = raw_config.get('%s.%s' % (name, key))
        if str(value if value is not None else '').strip():
            return value
    return ''


def _declares_value(raw_config, key):
    """Whether any section (or dotted key) declares `key` non-empty."""
    if str(raw_config.get(key) or '').strip():
        return True
    for name, value in raw_config.items():
        if isinstance(value, dict):
            if str(value.get(key) or '').strip():
                return True
        elif (isinstance(name, str) and name.endswith('.' + key)
              and str(value or '').strip()):
            return True
    return False


def _validate_structure(raw_config):
    """Validate that coordinates are resolved before downstream processing.

    Parameters
    ----------
    raw_config : dict
        Raw configuration with potential coordinate data.

    Raises
    ------
    ValueError
        If atoms or coordinates are missing.
    """
    atoms = raw_config.get('atoms', [])
    coordinates = raw_config.get('coordinates', [])

    if not atoms:
        msg = (
            "\n  ERROR: No atomic coordinates found.\n"
            "  PyRAI3MD requires atomic coordinates to proceed.\n"
            "  Provide coordinates via one of:\n"
            "    - &molecule coord <file.xyz> in input file\n"
            "    - Same-basename .xyz file (e.g., input.xyz for input.inp)\n"
            "    - atoms/coordinates in config.json or customized pmd_env.yaml\n"
            "  Aborting."
        )
        raise ValueError(msg)

    if not coordinates:
        msg = (
            "\n  ERROR: Atoms are specified but coordinates are empty.\n"
            "  Check coordinate file format.\n"
            "  Aborting."
        )
        raise ValueError(msg)
