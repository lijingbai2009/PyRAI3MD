"""
======================================================================
This is a standalone OpenQP calculation skill
designed for AI agent orchestration,

It provides modular interfaces for workflow-driven AI system,
and supports for programmatic invocation,
capatible in subprocess and slurm execution environments

Aug 10 2026
By Jingbai Li

Hoffmann Institute of Advanced Materials
Shenzhen Polytechnic University
======================================================================

This module provides environment validation for OpenQP execution.

"""

import shutil


def validate_environment(config):
    """Check that the OpenQP installation is accessible.

    The 'openqp' command must be available in PATH (provided by a
    proper OpenQP installation). It resolves liboqp from the active
    interpreter's site-packages, so no install-root variable is needed.
    In MPI mode (use_mpi=True) an MPI launcher must also be available.

    Parameters
    ----------
    config : SkillConfig
        Validated configuration container.

    Raises
    ------
    RuntimeError
        If the openqp executable (or the MPI launcher) cannot
        be found.
    """
    if shutil.which('openqp') is None:
        raise RuntimeError(
            'openqp executable not found in PATH. '
            'Install OpenQP properly so that the openqp command '
            'is available in PATH.'
        )

    if config.use_mpi:
        mpi_command = str(config.mpi_command).strip()
        launcher = mpi_command.split()[0] if mpi_command else 'mpirun'
        if shutil.which(launcher) is None:
            raise RuntimeError(
                f'use_mpi is enabled but the MPI launcher '
                f'({launcher}) was not found in PATH.'
            )
