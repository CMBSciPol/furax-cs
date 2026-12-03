"""Tools shared by the revision analyses of RASTI-26-149.

* Offline access to the Hugging Face dataset of the paper (compute nodes have no internet:
  download with ``hf download`` beforehand, then read with ``local_files_only=True``).
* Loading of run folders written by ``kmeans-model``, ``ptep-model`` or ``kmeans-grid``.
* Residual spectra and the likelihood on r, with the definitions of ``r_analysis snap``
  (``residuals.py``, ``r_estimate.py``): anafast of maps with UNSEEN outside the mask,
  divided by f_sky, over ell = 2 .. 2 nside + 1.
* CMB realisations that contain B modes only, drawn from the templates of the likelihood
  on r, so that adding them to residual maps introduces no E-to-B leakage.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import healpy as hp
import numpy as np

from .r_estimate import (
    _get_camb_templates,
    _log_likelihood,
    camb_bb_templates_full,
    posterior_summary,
)

HF_REPO = "ASKabalan/furax-cs-results"
UNSEEN = hp.UNSEEN

# Parts of the dataset read by the revision analyses: the same patterns as the
# `hf download --include/--exclude` of slurm/runners/00-hf_download.sh. huggingface_hub checks
# that every file matching them is in the cache, so the two lists must stay identical.
HF_ALLOW = [
    "raw/c1d1s1/sweeps/BDXXX_TD500_BS500/*",
    "raw/c1d1s1/sweeps/BD10000_TDXXX_BS500/*",
    "raw/c1d1s1/sweeps/BD10000_TD500_BSXXX/*",
    "raw/c1d1s1/sweeps/BD10000_TD3500_BSXXX/*",
    "raw/c1d1s1/sweeps/BD10000_TDXXX_BS300/*",
    "raw/c1d1s1/best/*",
    "raw/c1d1s1/best_submitted/*",
    "raw/c1d1s1/multires/ptep1_*",
    "raw/d0s0_r3e-3/paper/kmeans_*",
]
HF_IGNORE = ["*.bk.npz", "*/traces/*"]


# ---------------------------------------------------------------------------
# Hugging Face dataset, offline
# ---------------------------------------------------------------------------
def hf_root(repo: str = HF_REPO, allow_patterns=HF_ALLOW, ignore_patterns=HF_IGNORE) -> Path:
    """Local snapshot folder of the dataset, from the cache only (no network access).

    The patterns select the downloaded subset; files outside them are not checked.
    """
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo,
            repo_type="dataset",
            local_files_only=True,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
        )
    )


def hf_raw_results(root: Path | None = None) -> Path:
    """``raw/`` of the dataset snapshot (run folders by sky and analysis)."""
    return (root if root is not None else hf_root()) / "raw"


def load_hf_parquet(pattern: str, root: Path | None = None):
    """Parquet files of the dataset snapshot as a ``datasets.Dataset`` (offline)."""
    from datasets import load_dataset

    root = root if root is not None else hf_root()
    return load_dataset("parquet", data_files=f"{root}/{pattern}", split="train")


# ---------------------------------------------------------------------------
# Run folders
# ---------------------------------------------------------------------------
@dataclass
class Run:
    """One region of one configuration: the outputs of one run folder."""

    folder: Path
    mask: np.ndarray  # (npix,) bool
    indices: np.ndarray  # (n_valid,)
    cmb_recon: np.ndarray  # (n_real, 2, n_valid) reconstructed CMB Q, U
    cmb_true: np.ndarray  # (2, n_valid) input CMB Q, U
    wd: np.ndarray | None  # (2, n_valid) W d_fg, CMB component (systematic residual map)
    value: np.ndarray | None  # (n_real,) Var(Q) + Var(U) of the reconstructed CMB
    patches: dict[str, np.ndarray]  # cluster index per valid pixel
    seeds: np.ndarray  # (n_real,) noise seeds


def load_run(folder: str | os.PathLike, seed_start: int = 0, require_wd: bool = True) -> Run:
    """Load a run folder (results.npz, best_params.npz, mask.npy).

    ``results.npz`` holds arrays with a leading axis of length 1 (grid convention), the
    reconstructed CMB in ``CMB_O`` (n_real, 2, n_valid) and, once ``r_analysis snap`` or
    ``kmeans-grid`` has computed it, the systematic map in ``W_D_FG_0``. Nothing is written.
    """
    folder = Path(folder)
    with np.load(folder / "results.npz") as res:
        keys = set(res.files)
        cmb_recon = np.asarray(res["CMB_O"][0], dtype=np.float64)
        value = np.asarray(res["value"][0], dtype=np.float64) if "value" in keys else None
        patches = {
            k: np.asarray(res[k][0])
            for k in ("beta_dust_patches", "temp_dust_patches", "beta_pl_patches")
        }
        wd = np.asarray(res["W_D_FG_0"], dtype=np.float64) if "W_D_FG_0" in keys else None
        seeds = (
            np.asarray(res["seeds"][0])
            if "seeds" in keys
            else np.arange(seed_start, seed_start + cmb_recon.shape[0])
        )
    if require_wd and wd is None:
        raise FileNotFoundError(
            f"{folder}/results.npz has no W_D_FG_0; run `r_analysis snap` on it first."
        )
    with np.load(folder / "best_params.npz") as bp:
        cmb_true = np.asarray(bp["I_CMB"], dtype=np.float64)
    mask = np.asarray(np.load(folder / "mask.npy")).astype(bool)
    (indices,) = np.where(mask)
    return Run(folder, mask, indices, cmb_recon, cmb_true, wd, value, patches, seeds)


def concat_runs(runs: list[Run]) -> Run:
    """Join runs of the same region and configuration that hold different noise seeds."""
    first = runs[0]
    for r in runs[1:]:
        if not np.array_equal(r.indices, first.indices):
            raise ValueError(f"{r.folder} and {first.folder} cover different pixels")
        for k in first.patches:
            if not np.array_equal(r.patches[k], first.patches[k]):
                raise ValueError(f"{r.folder} and {first.folder} have different {k}")
    order = np.argsort(np.concatenate([r.seeds for r in runs]))
    return Run(
        folder=first.folder,
        mask=first.mask,
        indices=first.indices,
        cmb_recon=np.concatenate([r.cmb_recon for r in runs])[order],
        cmb_true=first.cmb_true,
        wd=first.wd,
        value=None if first.value is None else np.concatenate([r.value for r in runs])[order],
        patches=first.patches,
        seeds=np.concatenate([r.seeds for r in runs])[order],
    )


def n_patches(labels: np.ndarray) -> int:
    """Number of distinct patches in a cluster array (UNSEEN entries excluded)."""
    labels = np.asarray(labels)
    return int(np.unique(labels[labels > UNSEEN / 2]).size)


# ---------------------------------------------------------------------------
# Full-sky maps and spectra (definitions of r_analysis snap)
# ---------------------------------------------------------------------------
def full_sky_qu(cutouts: list[np.ndarray], indices: list[np.ndarray], nside: int) -> np.ndarray:
    """Cut-outs (..., 2, n_valid_i) to a full-sky (..., 3, npix) IQU map.

    I is zero and Q, U are UNSEEN outside the union of the masks, as `expand_stokes` and
    `combine_masks` produce them in `r_analysis`. Where cut-outs overlap, the last one wins.
    """
    npix = hp.nside2npix(nside)
    lead = np.asarray(cutouts[0]).shape[:-2]
    out = np.zeros(lead + (3, npix))
    out[..., 1:, :] = UNSEEN
    for cut, idx in zip(cutouts, indices):
        out[..., 1:, idx] = np.asarray(cut)
    return out


def bb(maps: np.ndarray, ell: np.ndarray, maps2: np.ndarray | None = None) -> np.ndarray:
    """BB (cross-)pseudo-spectrum of IQU maps over ell; UNSEEN pixels count as zero."""
    cl = hp.anafast(maps, maps2) if maps2 is not None else hp.anafast(maps)
    return np.asarray(cl)[2][ell]


def masked_sum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a + b where a is observed, UNSEEN elsewhere."""
    return np.where(a == UNSEEN, UNSEEN, a + b)


def masked_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a - b where a is observed, UNSEEN elsewhere."""
    return np.where(a == UNSEEN, UNSEEN, a - b)


@dataclass
class GroupSpectra:
    """Residual maps and spectra of one configuration over one or several regions."""

    ell: np.ndarray
    f_sky: float
    mask: np.ndarray
    true_map: np.ndarray  # (3, npix)
    syst_map: np.ndarray  # (3, npix)
    res_maps: np.ndarray  # (n_real, 3, npix): reconstructed minus input CMB
    cl_syst: np.ndarray
    cl_stat: np.ndarray  # mean over realisations
    cl_total: np.ndarray  # mean over realisations
    seeds: np.ndarray


def group_spectra(
    runs: list[Run], nside: int, select: np.ndarray | slice | None = None
) -> GroupSpectra:
    """Residual spectra of a configuration, combining the regions of `runs`.

    Same definitions as `r_analysis/residuals.py` with default environment: total residual
    ŝ - s_true, systematic residual W d_fg, statistical residual ŝ - s_true - W d_fg; spectra
    averaged over realisations and divided by f_sky. `select` picks realisations.
    """
    select = slice(None) if select is None else select
    ell = np.arange(2, 2 * nside + 2)
    idx = [r.indices for r in runs]
    recon = full_sky_qu([r.cmb_recon[select] for r in runs], idx, nside)
    true_map = full_sky_qu([r.cmb_true for r in runs], idx, nside)
    syst_map = full_sky_qu([r.wd for r in runs], idx, nside)
    mask = np.logical_or.reduce([r.mask for r in runs])
    f_sky = float(mask.sum() / mask.size)

    res = masked_diff(recon, true_map[None])
    stat = masked_diff(res, syst_map[None])
    cl_syst = bb(syst_map, ell) / f_sky
    cl_total = np.mean([bb(m, ell) for m in res], axis=0) / f_sky
    cl_stat = np.mean([bb(m, ell) for m in stat], axis=0) / f_sky
    seeds = runs[0].seeds[select]
    return GroupSpectra(
        ell, f_sky, mask, true_map, syst_map, res, cl_syst, cl_stat, cl_total, seeds
    )


# ---------------------------------------------------------------------------
# Likelihood on r
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4)
def templates(nside: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ell, C_ell^BB(r = 1), C_ell^BB lensing) of the likelihood on r."""
    return _get_camb_templates(nside)


def r_posterior(
    cl_obs: np.ndarray,
    cl_noise: np.ndarray,
    f_sky: float,
    nside: int,
    r_min: float = -5e-3,
    r_max: float = 5e-3,
    n_points: int = 1000,
    transfer: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    """Likelihood on r of `r_estimate.estimate_r` for an observed spectrum with lensing.

    `cl_obs` already contains the lensing B modes (is_cl_obs=True in estimate_r); the model
    is r C^BB(r=1) + C^lens + max(cl_noise, 0). The default grid is the one of estimate_r.
    `transfer` = (T_r, T_lens) multiplies the two CMB templates by the mean B-power transfer
    of the mask (pseudo-spectrum / f_sky over input), for CMB B modes kept in the maps.
    """
    ell, cl_r1, cl_lens = templates(nside)
    if transfer is not None:
        cl_r1, cl_lens = cl_r1 * transfer[0], cl_lens * transfer[1]
    r_grid = np.linspace(r_min, r_max, n_points)
    logL = _log_likelihood(r_grid, ell, cl_obs, cl_r1, cl_lens, np.maximum(cl_noise, 0.0), f_sky)
    r_best, s_neg, s_pos, r_fin, L = posterior_summary(r_grid, logL)
    edge = float(max(L[0], L[-1]))
    return {
        "r_best": r_best,
        "sigma_neg": s_neg,
        "sigma_pos": s_pos,
        "r_grid": r_fin,
        "L": L,
        "edge": edge,
    }


def residual_r(spec: GroupSpectra, nside: int, **grid) -> dict:
    """r̂ and σ± of a configuration as `r_analysis snap` computes them (r = 0 input)."""
    _, _, cl_lens = templates(nside)
    return r_posterior(spec.cl_total + cl_lens, spec.cl_stat, spec.f_sky, nside, **grid)


# ---------------------------------------------------------------------------
# B-mode-only CMB realisations
# ---------------------------------------------------------------------------
@lru_cache(maxsize=2)
def _full_templates(lmax: int) -> tuple[np.ndarray, np.ndarray]:
    cl_r1, cl_lens = camb_bb_templates_full(max(lmax, 1024))
    return cl_r1[: lmax + 1], cl_lens[: lmax + 1]


def b_only_cmb(nside: int, r: float, seed: int, lensing: bool = True) -> np.ndarray:
    """Full-sky (3, npix) CMB map with B modes only: C^BB = r C^BB(r=1) + C^lens.

    TT, EE and TE are zero, so the map has no E modes to leak into B on a masked sky. The
    templates are those of the likelihood on r; no pixel window, lmax = 3 nside - 1.
    `lensing=False` drops the lensing term (tensor modes only).
    """
    lmax = 3 * nside - 1
    cl_r1, cl_lens = _full_templates(lmax)
    cl_bb = r * cl_r1 + (cl_lens if lensing else 0.0)
    zeros = np.zeros_like(cl_bb)
    state = np.random.get_state()
    np.random.seed(seed)
    alm = hp.synalm([zeros, zeros, cl_bb, zeros], lmax=lmax, new=True)
    np.random.set_state(state)
    return np.asarray(hp.alm2map(alm, nside, lmax=lmax, pixwin=False))


def mask_transfer(
    mask: np.ndarray, nside: int, n_real: int, seed_offset: int
) -> tuple[np.ndarray, np.ndarray]:
    """Mean B-power transfer of a mask for the f_sky estimator, for each CMB template.

    T_X(ell) = < anafast(masked map)_BB / f_sky > / C_X(ell), averaged over `n_real`
    B-mode-only realisations of the tensor template (r = 1, no lensing) and of the lensing
    template. The pseudo-spectrum is linear in the input spectrum, so r T_r C_r1 + T_lens C_lens
    is the expected f_sky-scaled pseudo-spectrum of a CMB with any r.
    """
    ell, cl_r1, cl_lens = templates(nside)
    f_sky = float(mask.mean())
    acc_r, acc_l = np.zeros(ell.size), np.zeros(ell.size)
    for j in range(n_real):
        acc_r += bb(mask_map(b_only_cmb(nside, 1.0, seed_offset + j, lensing=False), mask), ell)
        acc_l += bb(mask_map(b_only_cmb(nside, 0.0, seed_offset + n_real + j), mask), ell)
    return acc_r / n_real / f_sky / cl_r1, acc_l / n_real / f_sky / cl_lens


def mask_map(m: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """IQU map with Q, U set to UNSEEN outside the mask and I set to zero."""
    out = np.array(m, dtype=np.float64, copy=True)
    out[0] = 0.0
    out[1:, ~mask] = UNSEEN
    return out
