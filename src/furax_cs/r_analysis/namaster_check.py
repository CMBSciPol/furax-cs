"""Ranking of patch configurations with a NaMaster pseudo-C_ell likelihood (Referee 2, comment 3).

For every configuration, the f_sky-scaled likelihood of the paper (`r_estimate`) is compared
with a likelihood built on NaMaster bandpowers:

* the binary region mask is apodised (`mask_apodization`), and the residual maps, set to zero
  outside the mask, enter spin-2 fields with optional B-mode purification;
* the mode-coupling matrix and the coupling coefficients of the Gaussian covariance depend
  only on the mask, so they are computed once per mask and reused for every configuration;
* observed bandpowers: decoupled BB of the total residual, averaged over the noise
  realisations, plus the binned lensing spectrum (the lensing enters at spectrum level, as
  in the paper); model: r B[C^BB(r=1)] + B[C^lens] + decoupled BB of the statistical residual;
* Gaussian bandpower likelihood with the covariance at the r = 0 fiducial, from the
  improved narrow-kernel approximation (coupled spectra divided by the mean squared mask).

Requires the `pseudocl` extra (pymaster).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .r_estimate import posterior_summary
from .revision import (
    UNSEEN,
    _full_templates,
    group_spectra,
    load_run,
    masked_diff,
    n_patches,
    residual_r,
)


def _log(msg: str) -> None:
    import time

    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _qu(maps_iqu: np.ndarray) -> list[np.ndarray]:
    """Q, U with zeros where the map is UNSEEN (NaMaster needs finite values, zero outside).

    UNSEEN is detected by threshold: an average of UNSEEN pixels is not exactly UNSEEN."""
    return [np.where(m < UNSEEN / 2, 0.0, m) for m in maps_iqu[1:]]


class MaskSetup:
    """Apodised mask, bins, workspace and covariance workspace of one mask."""

    def __init__(self, mask: np.ndarray, nside: int, args, cl_r1: np.ndarray, cl_lens: np.ndarray):
        import pymaster as nmt

        self.nmt = nmt
        self.mask = mask
        self.purify_b = bool(args.purify_b)
        self.apo = nmt.mask_apodization(mask.astype(np.float64), args.aposize, apotype=args.apotype)
        self.w2 = float(np.mean(self.apo**2))
        # Bands cover 2 .. 3 nside - 1 (the bins must reach the lmax of the fields, so the
        # mode coupling includes the power above the likelihood range); the likelihood uses the
        # bands inside the range of the paper, ell = 2 .. 2 nside + 1.
        lmax_field = 3 * nside - 1
        lmax_like = 2 * nside + 1
        edges = list(np.arange(2, lmax_like + 2, args.nlb))
        if edges[-1] != lmax_like + 1:
            edges.append(lmax_like + 1)
        edges += list(np.arange(lmax_like + 1 + args.nlb, lmax_field + 2, args.nlb))
        if edges[-1] != lmax_field + 1:
            edges.append(lmax_field + 1)
        edges = np.array(edges)
        self.bins = nmt.NmtBin.from_edges(edges[:-1], edges[1:])
        self.ell_eff = self.bins.get_effective_ells()
        self.sel = edges[1:] <= lmax_like + 1  # bands used in the likelihood
        zeros = np.zeros(hp_npix(nside))
        f0 = self.field([zeros, zeros])
        self.w = nmt.NmtWorkspace.from_fields(f0, f0, self.bins)
        self.cw = nmt.NmtCovarianceWorkspace.from_fields(f0, f0, f0, f0)
        self.lmax = 3 * nside - 1
        self.b_r1 = self.bin_theory(cl_r1[: self.lmax + 1])[self.sel]
        self.b_lens = self.bin_theory(cl_lens[: self.lmax + 1])[self.sel]
        self.cl_lens = cl_lens[: self.lmax + 1]
        self.cl_r1 = cl_r1[: self.lmax + 1]

    def field(self, qu: list[np.ndarray]):
        return self.nmt.NmtField(self.apo, qu, purify_b=self.purify_b)

    def bin_theory(self, cl_bb: np.ndarray) -> np.ndarray:
        z = np.zeros_like(cl_bb)
        return self.w.decouple_cell(self.w.couple_cell([z, z, z, cl_bb]))[3]

    def spectra(self, maps_iqu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Decoupled BB bandpowers and coupled [EE, EB, BE, BB] pseudo-spectra of one map."""
        f = self.field(_qu(maps_iqu))
        coupled = self.nmt.compute_coupled_cell(f, f)
        return self.w.decouple_cell(coupled)[3][self.sel], coupled

    def covariance_bb(self, coupled_res: np.ndarray, r_fid: float = 0.0) -> np.ndarray:
        """BB-BB Gaussian covariance at r = r_fid: residual pseudo-spectra / <w^2> plus the
        coupled lensing and tensor spectra / <w^2> (improved narrow-kernel approximation)."""
        ee = coupled_res[0] / self.w2
        z = np.zeros_like(ee)
        cmb = self.cl_lens + max(r_fid, 0.0) * self.cl_r1
        lens_coupled = self.w.couple_cell([z, z, z, cmb])[3] / self.w2
        bb = coupled_res[3] / self.w2 + lens_coupled
        cl = [ee, z, z, bb]
        nb = self.bins.get_n_bands()
        cov = self.cw.gaussian_covariance(cl, cl, cl, cl, self.w, wb=self.w)
        return cov.reshape([nb, 4, nb, 4])[:, 3, :, 3][np.ix_(self.sel, self.sel)]


def hp_npix(nside: int) -> int:
    return 12 * nside**2


def coupled_of(setup: MaskSetup, maps_iqu: np.ndarray):
    """Field and coupled [EE, EB, BE, BB] pseudo-spectra of one map."""
    f = setup.field(_qu(maps_iqu))
    return f, setup.nmt.compute_coupled_cell(f, f)


def coupled_cross(setup: MaskSetup, f1, f2) -> np.ndarray:
    """Coupled cross-spectra C(1,2) + C(2,1) (EB and BE swapped in the second term)."""
    x = setup.nmt.compute_coupled_cell(f1, f2)
    return x + x[[0, 2, 1, 3]]


def bandpower_posterior(
    setup: MaskSetup,
    coupled_obs: np.ndarray,
    stat_b: np.ndarray,
    coupled_res: np.ndarray,
    r_grid: np.ndarray,
    r_fid: float | None = None,
) -> dict:
    """Gaussian bandpower likelihood on r for observed maps that contain the CMB B modes.

    Observed: decoupled BB of the coupled spectra; model: r B[C_r1] + B[C_lens] + stat_b.
    The covariance is evaluated at r_fid; with r_fid None, a first pass at r = 0 gives r̂ and
    the covariance is recomputed at max(r̂, 0).
    """
    obs = setup.w.decouple_cell(coupled_obs)[3][setup.sel]
    model0 = setup.b_lens[None] + np.maximum(stat_b, 0)[None]

    def post(cov):
        icov = np.linalg.inv(cov)
        d = obs[None] - (r_grid[:, None] * setup.b_r1[None] + model0)
        return posterior_summary(r_grid, -0.5 * np.einsum("ri,ij,rj->r", d, icov, d))

    if r_fid is None:
        r0 = post(setup.covariance_bb(coupled_res, 0.0))[0]
        r_fid = max(r0, 0.0)
    r_best, s_neg, s_pos, r_fin, L = post(setup.covariance_bb(coupled_res, r_fid))
    return {
        "r_best": r_best,
        "sigma_neg": s_neg,
        "sigma_pos": s_pos,
        "r_grid": r_fin,
        "L": L,
        "edge": float(max(L[0], L[-1])),
    }


def namaster_r(setup: MaskSetup, runs, nside: int, r_grid: np.ndarray) -> dict:
    """NaMaster bandpower likelihood on r for one configuration."""
    spec = group_spectra(runs, nside)
    stat = masked_diff(spec.res_maps, spec.syst_map[None])
    tot_b, stat_b, coupled = [], [], []
    for res, st in zip(spec.res_maps, stat):
        b, c = setup.spectra(res)
        tot_b.append(b)
        coupled.append(c)
        stat_b.append(setup.spectra(st)[0])
    tot_b, stat_b = np.mean(tot_b, axis=0), np.mean(stat_b, axis=0)
    cov = setup.covariance_bb(np.mean(coupled, axis=0))
    icov = np.linalg.inv(cov)
    obs = tot_b + setup.b_lens
    model = r_grid[:, None] * setup.b_r1[None] + setup.b_lens[None] + np.maximum(stat_b, 0)[None]
    d = obs[None] - model
    logL = -0.5 * np.einsum("ri,ij,rj->r", d, icov, d)
    r_best, s_neg, s_pos, _, _ = posterior_summary(r_grid, logL)
    fsky_post = residual_r(
        spec, nside, r_min=float(r_grid[0]), r_max=float(r_grid[-1]), n_points=r_grid.size
    )
    return {
        "namaster": {"r_best": r_best, "sigma_neg": s_neg, "sigma_pos": s_pos},
        "fsky": {k: fsky_post[k] for k in ("r_best", "sigma_neg", "sigma_pos")},
        "f_sky": spec.f_sky,
        "w2": setup.w2,
    }


def run_namaster_check(args) -> None:
    from scipy.stats import spearmanr

    from ..scripts.revision_analysis import resolve, sweep_folders, sweep_param

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    nside = args.nside
    cl_r1, cl_lens = _full_templates(3 * nside - 1)
    # wider than the grid of r_estimate (+-5e-3): the NaMaster posteriors are wider
    r_grid = np.linspace(-0.01, 0.02, 3001)
    setups: dict[bytes, MaskSetup] = {}

    def setup_for(mask: np.ndarray) -> MaskSetup:
        key = np.packbits(mask).tobytes()
        if key not in setups:
            _log(f"NaMaster workspaces for a mask with f_sky {mask.mean():.3f}")
            setups[key] = MaskSetup(mask, nside, args, cl_r1, cl_lens)
        return setups[key]

    ckpt_file = out / "namaster_check_checkpoint.json"
    rows = json.loads(ckpt_file.read_text()) if ckpt_file.exists() else []
    done = {r["name"] for r in rows}
    if done:
        _log(f"resuming: {len(done)} configurations done")

    def save_ckpt():
        tmp = ckpt_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, default=float))
        tmp.replace(ckpt_file)

    root = resolve(args.sweep_root)
    for sweep in args.sweeps:
        param = sweep_param(sweep)
        for region in args.regions:
            folders = sweep_folders(root / sweep, region)
            if args.max_configs:
                folders = folders[:: max(1, len(folders) // args.max_configs)]
            for folder in folders:
                if folder.name in done:
                    continue
                run = load_run(folder)
                res = namaster_r(setup_for(run.mask), [run], nside, r_grid)
                rows.append(
                    {
                        "group": f"{sweep}/{region}",
                        "sweep": sweep,
                        "param": param,
                        "region": region,
                        "name": folder.name,
                        "k": n_patches(run.patches[f"{param}_patches"]),
                        **res,
                    }
                )
                save_ckpt()
                _log(
                    f"{folder.name}: f_sky r+σ {res['fsky']['r_best'] + res['fsky']['sigma_pos']:.3e}, "
                    f"NaMaster r+σ {res['namaster']['r_best'] + res['namaster']['sigma_pos']:.3e}"
                )

    # multi-resolution and selected configurations, per region and combined over the regions
    for extra in args.extra_dirs:
        folders = sorted(
            p
            for p in resolve(extra).iterdir()
            if "ptep2" not in p.name and (p / "results.npz").exists()
        )
        runs = [load_run(f) for f in folders]
        for run in runs:
            if run.folder.name in done:
                continue
            res = namaster_r(setup_for(run.mask), [run], nside, r_grid)
            rows.append({"group": Path(extra).name, "name": run.folder.name, **res})
            save_ckpt()
        if f"{Path(extra).name}_COMBINED" in done:
            continue
        combined_mask = np.logical_or.reduce([r.mask for r in runs])
        res = namaster_r(setup_for(combined_mask), runs, nside, r_grid)
        rows.append({"group": Path(extra).name, "name": f"{Path(extra).name}_COMBINED", **res})
        save_ckpt()
        _log(
            f"{Path(extra).name} combined: f_sky r+σ {res['fsky']['r_best'] + res['fsky']['sigma_pos']:.3e}, "
            f"NaMaster r+σ {res['namaster']['r_best'] + res['namaster']['sigma_pos']:.3e}"
        )

    # rankings along each sweep
    ranking = {}
    for group in sorted({r["group"] for r in rows if "sweep" in r}):
        sub = [r for r in rows if r["group"] == group]
        a = [r["fsky"]["r_best"] + r["fsky"]["sigma_pos"] for r in sub]
        b = [r["namaster"]["r_best"] + r["namaster"]["sigma_pos"] for r in sub]
        rho = spearmanr(a, b).statistic if len(sub) > 2 else float("nan")
        ranking[group] = {
            "spearman": float(rho),
            "argmin_fsky": int(sub[int(np.argmin(a))]["k"]),
            "argmin_namaster": int(sub[int(np.argmin(b))]["k"]),
        }
        _log(
            f"{group}: Spearman {rho:.3f}, argmin f_sky {ranking[group]['argmin_fsky']}, "
            f"NaMaster {ranking[group]['argmin_namaster']}"
        )
    (out / "namaster_check.json").write_text(
        json.dumps(
            {
                "settings": {
                    "nlb": args.nlb,
                    "aposize": args.aposize,
                    "apotype": args.apotype,
                    "purify_b": bool(args.purify_b),
                },
                "ranking": ranking,
                "rows": rows,
            },
            indent=2,
            default=float,
        )
    )
