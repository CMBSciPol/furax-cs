"""Choice of the linear solver for the normal matrix A^T N^-1 A."""

import contextlib

import lineax as lx
from furax import Config

LINEAR_SOLVER_CHOICES = ("cg", "block")


def linear_solver_config(
    name: str, cg: lx.AbstractLinearSolver | None = None
) -> contextlib.AbstractContextManager:
    """Return the furax configuration context for the requested linear solver.

    Parameters
    ----------
    name : str
        ``"cg"`` keeps the conjugate gradient: ``cg`` if it is given, otherwise the furax
        default. ``"block"`` inverts the independent per-pixel blocks of A^T N^-1 A directly
        with ``furax.linalg.BlockDiagonalSolver``, valid without beams or pixel-coupling noise.
    cg : lineax solver, optional
        Conjugate gradient used for ``"cg"``. None keeps the furax default configuration.

    Returns
    -------
    context manager
        Enter it around the code that traces the likelihood.
    """
    if name == "block":
        from furax.linalg import BlockDiagonalSolver

        return Config(solver=BlockDiagonalSolver())
    if name == "cg":
        return contextlib.nullcontext() if cg is None else Config(solver=cg)
    raise ValueError(f"Unknown linear solver {name!r}, expected one of {LINEAR_SOLVER_CHOICES}")
