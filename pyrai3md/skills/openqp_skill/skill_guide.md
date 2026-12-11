# Skill Guide: openqp_skill

## Overview

openqp_skill runs OpenQP (open-source quantum chemistry package) via subprocess,
providing HF, TD-DFT (RPA/TDA) and MRSF-TDDFT calculations through the unified
PyRAI3MD skill interface. It never imports pyoqp; all interaction goes through
the `openqp` CLI and fixed-name text files.

## Setup Requirements

- OpenQP installed: the `openqp` command must be available in PATH.
  The current package resolves `liboqp` from the active interpreter's
  site-packages, so no `OPENQP_ROOT` is exported and no separate
  install-root setting is needed. Dependency library exports (MKL,
  GCC, MPI, ...) stay in the skill `shell` block.
- `use_mpi: true` additionally requires an MPI launcher (`mpirun` in PATH or a
  custom `mpi_command`).

## Supported Profiles

| Profile | Capability | runtype |
|---|---|---|
| hf_energy / tddft_energy / mrsf_energy | energy | energy |
| hf_gradient / tddft_gradient / mrsf_gradient | gradient | grad |
| mrsf_nac | nonadiabatic_coupling | nac |
| mrsf_soc | soc_coupling | soc |
| mrsf_soc_gradient | soc_coupling | data |
| mrsf_ssc | ssc_coupling | ssc |
| mrsf_all_in_one | soc_coupling | data (prop for dcm) |
| hf_geometry_optimization / tddft_geometry_optimization / mrsf_geometry_optimization | geometry_optimization | optimize |
| tddft_nonadiabatic_dynamics / mrsf_nonadiabatic_dynamics | nonadiabatic_dynamics | data (ktdc) / prop (dcm) |
| hf_frequency / tddft_frequency / mrsf_frequency | vibrational_frequency | hess |

`mrsf_nac` computes the **NAC vector** (runtype=nac) for single-point PES
analysis, not the dynamics NACME. OpenQP only supports one state pair per
NAC vector calculation (no batch): the first `nac_pair` from `coupling` is
used (`[nac]states`), and only the mrsf method is accepted (no `tddft_nac`).
With `nac_type=dcm` the mrsf_nac profile switches to runtype=prop (nacme /
MO overlap via `[guess]file2`).

Method mapping to OpenQP input:
- `hf`   -> `[input]method=hf`
- `tddft`-> `[input]method=tdhf` + `[tdhf]type=tda/rpa` (default tda) + `functional`
- `mrsf` -> `[input]method=tdhf` + `[tdhf]type=mrsf` + `[scf]type=rohf, multiplicity=3`
- `nc-mrsf` / `cv-mrsf` / `nc-cv-mrsf` -> the same `tdhf` input with
  `[tdhf]type` set to that spelling; OpenQP 1.4 expands the alias into the
  kernel switches (`nc_kernel=2`, `cv4os/cv4os_full`, and the nc-CV Q/P-Q
  kernels). Underscore spellings are accepted. `nccv=true` is the legacy
  alias for `nc-cv-mrsf`.  The alias also enables `nc_spc`, which OpenQP
  defines for excitation energies and gradients only; on `soc`/`ssc`/
  `data`/`prop`/`nac` the skill writes `type=mrsf` plus the same kernel
  switches explicitly, without `nc_spc`.

### Spin-orbit coupling (OpenQP 1.3)

`mrsf_soc` computes the singlet-triplet spin-orbit couplings and the two
ladder energies (runtype=soc). `mrsf_soc_gradient` adds the state gradients
to the same call (runtype=data). The framework's `&md dosoc` flag routes a
dynamics step to that same runtype=data path, so a NAMD step gets energies,
gradients and couplings in one call.

OpenQP answers SOC only under a specific shape, and the skill refuses
anything outside it instead of letting the job die remotely:

- reference must be triplet ROHF with an MRSF response (`method=mrsf` derives
  all of it);
- both ladders are addressed by their own selectors, `[properties]grad_s` and
  `grad_t`. The legacy combined `grad` is refused, because one index cannot
  say which ladder it counts;
- NAC **vectors** cannot share SOC/SSC: OpenQP refuses `properties.nac=nac`
  whenever SOC/SSC is on (the analytic route is singlet-only).  The prop/data
  all-in-one path can carry `nacme` (`nac_type=dcm`) instead, when previous
  step geometry is available; otherwise drop one of the two couplings.
- nc-CV NAC (`nccv=true`) uses the numerical overlap route and omits the
  c-cv contribution (OpenQP warns); treat that coupling as approximate.
- the two-electron mean-field term (`soc_2e`, OpenQP's default 1) is not
  available with spherical-harmonic functions, so a spin-orbit deck pins
  `ispher=false`.

`runtype=prop/data` is the all-in-one path: it writes `[input]system2` for
NACME (previous geometry) and can carry energies, gradients, NAC, SOC and
SSC in one run.  `runtype=prop` is the continuous-NAMD route; `runtype=data`
is the independent numerical-NAC or kTDC route.  Every deck also writes
`[input]result_format=json`, which is what keeps the orbital-continuation
`<project>.json` and the RESP readback working on the current OpenQP branch
(its default is `npz`).

The `prop/data` flow derives its ladders from `nstate_s/t/q`, `grad_s/t/q`
and `soc`/`ssc` (not from `[tdhf] multiplicity`, which only names the ladder
owning the unlabelled result).  Each requested ladder is solved and
differentiated in turn: S/T/Q gradients are all written as
`grad_<ladder>_<root>`, with `energies_<ladder>` for the ladder spectrum.
A QM/MM run shares one embedded reference SCF and writes one
`espf_<ladder>_<root>` charge file per differentiated state.  The skill
reads the standard `energies_*`/`grad_*` files for the surfaces and the
`espf_*` files for the charges; it does not read a `qmmm.json`.  Gas-phase
and QM/MM both differentiate every requested ladder; `export=true` writes
only the roots that were actually differentiated.

A standalone QM/MM energy or gradient is the unlabelled exception: OpenQP
writes its embedded ground-state charges as `espf_0`, and the skill maps
them to `computed_charges[0]`.  All three QM/MM paths (standalone energy,
standalone gradient, prop/data) are espf-only; OpenQP no longer writes a
`qmmm.json` anywhere.

A two-manifold NAC request is written as per-ladder selectors
(`[properties]nac_s` / `nac_t`), which OpenQP 1.4 answers with
`<project>.nac_<ladder>_<i>_<j>` vectors.  The analytic static-NAC driver
implements the singlet ladder only, so a triplet pair needs
`nac_algorithm=numerical`; the quintet ladder has no static-NAC route and
is refused before the deck is written.  A single-ladder `mrsf_nac` keeps
the `[nac] states` + `[properties]nac=nac` form and writes
`<project>.nac_<i>_<j>`.

### SSC, all-in-one and QM/MM embedding

- `mrsf_ssc` (runtype=ssc) is the standalone SOC+SSC state-interaction entry
  point; it computes no derivatives.  `<project>.sscme` (ns*nq*5 rows of
  `S_index Q_index M V_SQ(cm-1)`) is collapsed over the five M components to
  one value per declared S-Q pair and returned as `ssc`.
- `mrsf_all_in_one` (runtype=data, or prop for `nac_type=dcm`) writes
  `[properties] ssc=true`, `nac=nacme` for `nac_type=dcm`, `soc=true` and
  the per-ladder gradient selectors.  `nac=nac` is refused together with
  SOC/SSC; request NAC vectors without coupling instead.  Response methods treat `grad=[0]` as a sentinel;
  HF/DFT keep `grad=0` as the real ground-state gradient.
- `nstate_q` sizes the quintet ladder; an SSC request accepts `state_spin=4`
  rows.  T-Q/Q-Q per-pair results are not returned yet.
- QM/MM prop/data gradients are wired for the S/T ladders in OpenQP 1.4;
  a quintet gradient request is refused before the deck is written (its
  energy and SSC coupling still come from the same run).
- QMMM/ONIOM: the framework hands `external_potential` (V/E field) or
  `point_charges`; the skill writes `[qmmm]external_field` JSON (field or
  charge rows) and `qmmm_flag=true`.  `espf_<ladder>_<root>` supplies the
  per-state ESPF charges for the classical stage.  `charge_fit='resp'`
  requests `scf_prop=resp`; RESP is a post-embedding charge fit, never the
  embedding source.  NACME's overlap remains gas-phase in this branch.

State list convention for a two-manifold run: `state_spin` is sorted, so
singlets come first and triplets follow, `[tdhf]nstate_s` / `nstate_t` size
each ladder (0 means derive from the declared rows), and `[tdhf]nstate`
stays the configured ladder's count rather than the total.

`state_spin` and `nstate` are independent declarations: `state_spin` is the
declared ladder the framework follows and the reader reports, while `nstate`
is the calculation ladder written to `[tdhf]`. A finished calculation may
converge more roots than are extracted (for example `nstate 7` with three
declared states), so the reported arrays follow `state_spin` and the export
files are checked against `nstate`.

## Workflow

1. Build config (schema build -> normalize -> validate)
2. Compile workflow: profile -> runtype + input section chain
3. Write `$OPENQP_PROJECT.xyz` and `$OPENQP_PROJECT.inp` into the calcdir
4. Run `openqp $OPENQP_PROJECT.inp` via bash script (local) or sbatch (slurm)
5. Parse results from the exported fixed-name text files (see below)

## Query Available Methods

```python
from pyrai3md.skills.openqp_skill import query

query.list_profiles()          # all profile names
query.get_profiles()           # profiles with capability/method/sections
query.get_profile('tddft_gradient')
query.get_sections('tddft_gradient')
# ['input', 'guess', 'scf', 'tdhf', 'properties']
query.get_capabilities()
query.get_registry()           # standardized registry for the framework
```

## Python API

```python
from pyrai3md.skills.openqp_skill import OpenQPBackend

backend = OpenQPBackend(config)                    # default calcdir: tmp_OPENQP
backend = OpenQPBackend(config, execution_id='tmp_OPENQP')
backend = OpenQPBackend(config, calcdir='/abs/path/calcdir')

results = backend.calculate(atoms, coordinates)

# Multi-step dynamics: reuse the same backend instance (or the same
# execution_id across instances). The orbital json is automatically
# continued through the fixed file name mechanism.
results = backend.calculate(atoms, new_coordinates, target_states=[1])
```

## Configuration Schema

Key calculation fields (see `schema/config.py` for the full list):

- `profile`, `method` (hf/tddft/mrsf/nc-mrsf/cv-mrsf/nc-cv-mrsf),
  `basis`, `functional`
- `td_type` (tda/rpa for tddft; forced to the method spelling for the
  MRSF family, which OpenQP expands from `[tdhf] type`)
- `scf_type` (auto-derived: rhf/rohf; forced rohf for mrsf), `scf_maxit`, `scf_converge`
- `td_maxit`, `td_converge`, `nstate`, `target_states`
- Spin-orbit run controls: `dosoc` (the framework `&md` spelling; the
  `soc` jobtype token resolves it for a single point), `nstate_s` /
  `nstate_t` / `nstate_q` (ladder sizes, 0 = derive from the declared
  states), `grad_s` / `grad_t` / `grad_q` (explicit per-ladder gradient
  roots; empty means derive from `target_states` each step), `soc_2e`
  (1 = include the two-electron mean-field term, 0 = one-electron only;
  unset keeps OpenQP's default), `scal_rel` (0 none, 1 DKH1, 2 DKH2,
  3 X2C; >0 disables analytic gradients/NAC), `nccv` (nc-CV-MRSF),
  `charge_fit` (`espf` or `resp`), `scf_converger` (accepted as
  `converger_type`, OpenQP's own spelling) and `escalation` (a
  comma-separated fallback ladder; leave unset to keep OpenQP's
  `diis -> soscf -> trah`, since naming one stage replaces the chain).
- `guess_type` (default auto), `nac_type` (ktdc, dcm or nac; default
  ktdc; the framework spelling `nactype` is accepted as an alias).
- `nac_algorithm` ('' = leave OpenQP's auto route; `auto`, `analytical`
  or `numerical` renders `[nac] type`).  The analytic route requires a
  gas-phase plain MRSF singlet and conv <= 1e-8; the skill tightens the
  default 1e-6 thresholds and refuses an explicit looser value.
  In nonadiabatic_dynamics profiles: `ktdc` = runtype=data, per-step
  energies + gradients only (the framework kTDC integrator estimates
  the coupling from the energy curvature); `dcm` = runtype=prop
  nacme/MO overlap; `nac` = runtype=data plus `[properties]nac=nac`,
  the numerical NAC vectors that driver answers (they cannot be
  combined with `dosoc`, which refuses any NAC). In the `mrsf_nac`
  single-point profile: `nac` = runtype=nac NAC vector for one state
  pair (PES analysis), `dcm` = runtype=prop nacme.
- NAC vector settings (runtype=nac only): `nac_dt` (default 20.67),
  `nac_dx` (default 0.0001), `nac_bp` (default true)
- `opt_maxit`, `opt_optimizer`, `opt_rmsd_grad`, `opt_max_grad`, `hess_dx`

### Numerical differentiation parallelism: which knob decides what

The displaced structures of a numerical Hessian or a numerical NAC vector run
on as many **MPI ranks as the launcher starts**, one rank per displacement,
each rank using its own OpenMP threads. Two knobs cover it, and **neither is
written into the deck**:

- `openqp_nproc` -- the rank count (`mpirun -n N`; in slurm mode
  also `#SBATCH --ntasks`). OpenQP has no input keyword for this at all.
  One spelling only: the bare `nproc` other skills also accept is retired
  here, so the number a run writes is the number the launcher starts.
- `thread` / `openqp_thread` -- `OMP_NUM_THREADS`, threads per process/rank
  (OpenQP's own spelling is `[input] omp_threads`, also `--omp N`).

`hess_thread` and `nac_thread` are retired: they wrote `[hess]nproc` /
`[nac]nproc`, which OpenQP reads only when the run is not under MPI
(`_displacement_pool` takes `min(displacements, comm.size)` on the MPI branch),
so under a rank-launching scheduler the deck value silently was not the worker
count. Because the framework forwards an `&openqp` section without checking its
keys against any table, this skill is the only place that can still report a
retired keyword: writing either name raises with the replacement spelled out,
rather than being filtered away. `nproc` and `mpi_nproc` are refused the same
way; `openqp_nproc` is the only rank spelling this skill takes.

What a run actually used is readable from the engine's own `num_hess` /
`num_nacv` log block, which prints the worker count and `OMP_NUM_THREADS` side
by side; the CPU footprint OpenQP accounts for follows the same split
(`ranks x omp` under MPI, the deck's own `[hess]/[nac] nproc x omp`
otherwise -- this skill writes neither line, so there the engine uses its
default).

Environment fields:

- `openqp_project` (default OQP; fixes all file names)
- `use_mpi` (default false), `openqp_nproc`, `mpi_command`
- `thread` (OpenMP threads via OMP_NUM_THREADS; `openqp_thread` in the
  framework spelling), `keep_tmp`
- `execution_mode` (local/slurm), `slurm_time`, `slurm_partition`,
  `slurm_ntasks`, `slurm_memory`, `slurm_command`

## Parallel Execution

- Default no-MPI mode (OpenMP only): the run command is
  `openqp $OPENQP_PROJECT.inp --nompi`; threads come from `thread`.
- MPI mode (`use_mpi: true`): the run command becomes
  `mpirun -n <openqp_nproc> openqp $OPENQP_PROJECT.inp` (no `--nompi`);
  `mpi_command` overrides the launcher prefix (e.g. `mpiexec -n 4`).
  In slurm mode `openqp_nproc` is also mapped to `#SBATCH --ntasks`.

## Orbital Continuation (fixed file name mechanism)

Every calculation writes `[guess]save_mol=true`, so OpenQP stores the orbital
json next to the log file. Since the log is always `$OPENQP_PROJECT.log`, the
orbital json is always `$OPENQP_PROJECT.json`. `[guess]file` declares the same
file with `type=auto`: OpenQP reads it when present and falls back to the
huckel guess otherwise (first step).

For `nac_type=dcm` in NAC profiles (nac / nonadiabatic_dynamics, runtype=prop),
the builder additionally writes `[guess]file2=$OPENQP_PROJECT.json`: OpenQP
loads the previous-step orbitals from file2 to compute the MO overlap needed
for NACME. Other workflows (including the runtype=data ktdc dynamics path)
never write file2, so OpenQP cannot fail on a missing json. In the namd
workflow all steps share the same calcdir, so the json saved by the previous
step is found in place automatically. On the very first prop/dcm step the
json does not exist yet and OpenQP aborts the run: the backend now surfaces
this through the non-zero return code / missing-energies errors instead of
silently returning zero results, so a dcm dynamics run must be seeded with
an orbital json (or use ktdc, which needs no orbital continuation).

## Result Reading (export mechanism)

All profiles except frequency set `[properties]export=true` with an empty
title.  OpenQP 1.4 names every table

    <project>.<stem>[_<s|t|q>][_<i>[_<j>]]

where `<project>` is the calculation name (`[properties] title` is empty).
Frequency profiles set `export=false` because OpenQP's IR/Raman intensity
child runs with `log=/dev/null`; its Hessian/frequency block is read from
`<project>.json` instead.

- `<project>.energies` — state energies (one per line)
- `<project>.grad_<i>` — gradient of state index i (hf ground state =
  `grad_0`, other methods: framework state k -> `grad_{k+1}`)
- `<project>.nacme` / `<project>.dcme` — NACME / DCME matrices
  (`nac_type=dcm`, runtype=prop)
- `<project>.nac_<i>_<j>` — NAC vector for a single 1-based state pair
  (`nac_type=nac`, runtype=nac); a two-manifold run labels it
  `<project>.nac_s_<i>_<j>` / `nac_t_...`
- `<project>.socme` — spin-orbit table: one row per (singlet, triplet, Ms)
  with `S_index T_index Ms Re Im Absolute`, indices counting **from 0 within
  each ladder**, Ms over -1/0/+1, cm-1. Collapsed to one magnitude per
  declared pair, `sqrt(sum Ms Absolute^2)`, in `soc_pair_map` order.
- `<project>.sscme` — S-Q table: one row per (singlet, quintet, M=-2..+2)
  with `S_index Q_index M V_SQ(cm-1)`; collapsed over M to one value per
  declared pair.
- `opt.xyz`, `opt_status.txt` — optimized geometry and iteration table
  (bare names; ESPF charges are bare too, `espf_<ladder>_<root>`)
- `<project>.json` — hessian (`hess`), frequencies and normal modes
  (`frequency_modes`) for a frequency run; the older
  `<project>.hess.json` sidecar is read as a fallback

A run that solves both spin ladders does **not** write the unlabelled names
above. Each manifold is published under its own label - `<project>.energies_s`,
`energies_t`, `grad_s_<i>`, `grad_t_<i>`, `nacme_s`, `dcme_t` - and the
unlabelled stem is left for the numerical-differentiation parent to hand
results to its displaced workers. Row 0 of each energy file is that ladder's
internal MRSF reference, not a surface.

The parser reads these files only; the log is checked solely for
completion/convergence markers.

## Important Notes

- State index convention: hf ground state uses index 0 (`grad=0`,
  `energies[0]`); for tddft/mrsf the framework state k maps to OpenQP
  index k+1 (`energies[k+1]`), and in MRSF grad=1 is S0. A two-manifold run
  splits that one list by ladder instead: state k below `nstate_s` is
  `grad_s_{k+1}` / `energies_s[k+1]`, a state at or above it is
  `grad_t_{k-nstate_s+1}` / `energies_t[k-nstate_s+1]`.
- Advanced runtypes (MECI/MECP/MEP/TS) are not part of the current
  profile set; they can be added later by extending `method.py` maps.
  SOC is part of it as of OpenQP 1.3 (see the spin-orbit section above).
- Units: energies in hartree, gradients in hartree/bohr, spin-orbit
  couplings in cm-1 (OpenQP 1.3 writes `socme` already converted; the
  framework's FSSH integrator applies its own cm-1 to hartree factor).
