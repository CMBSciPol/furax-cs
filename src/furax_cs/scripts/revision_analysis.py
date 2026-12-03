#!/usr/bin/env python3
"""Analyses of the RASTI-26-149 revision, run on stored component-separation outputs.

Subcommands (each has its own runner in slurm/runners):

  check-cmb-r     Input r of a stored crN run: regenerate the CMB map for a grid of r with the
                  same seed and compare it pixel by pixel with the stored input (Sect. 4.4).
  injection-check Templates of the likelihood on r against the spectra the crN skies are drawn
                  from: r̂ of full-sky noise-free injected maps and of the Sect. 4.4 snapshots.
  coverage       Per-realisation r̂, σ± with B-mode-only CMB realisations added to the
                  residual maps of independent noise realisations: mean bias and 68% coverage.
  cmb-retained    Selection of the 1D sweeps redone with a B-mode-only CMB added to the
                  reconstructed maps, for many CMB realisations; r̂ of the selected
                  configuration with the CMB retained.
  metric-compare  r̂ + σ(r) against sqrt(r̂² + σ²(r)) along the 1D sweeps.
  plot-chain      Bias-variance chain of Fig. 7, axis label Var(Q) + Var(U).
  grid-select     Per-region optimum of a kmeans-grid run and slices through it.
  namaster-check  Ranking of configurations with a NaMaster pseudo-C_ell likelihood.
  plot-sweeps     Fig. 8a-c with the quadrature sum next to r̂ + σ(r) (metric-compare output).
  plot-bench      New Fig. 4: TNC and AdaTopK time per fit (bench-tnc-adatopk output).
  plot-tests      Figures of the coverage and CMB-retained tests (per-realisation intervals,
                  paired configuration difference, selected patch counts).

Inputs on the Hugging Face dataset are read offline from the local cache (download them first
with `hf download` on a machine with internet, see slurm/runners/00-hf_download.sh).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import healpy as hp
import numpy as np
from furax_cs.r_analysis.revision import (
    UNSEEN,
    Run,
    b_only_cmb,
    bb,
    concat_runs,
    group_spectra,
    load_run,
    mask_map,
    masked_diff,
    masked_sum,
    n_patches,
    r_posterior,
    residual_r,
    templates,
)

PARAMS = ("beta_dust", "temp_dust", "beta_pl")
PATCH_KEY = {p: f"{p}_patches" for p in PARAMS}
SWEEP_PARAM = {"BDXXX": "beta_dust", "TDXXX": "temp_dust", "BSXXX": "beta_pl"}
REGIONS = ("GAL020", "GAL040", "GAL060")
REGION_LABEL = {"GAL020": "hi-lat", "GAL040": "mid-lat", "GAL060": "low-lat"}
# Table 2 of the paper (patch counts per region: K_bd, K_Td, K_bs)
TABLE2 = {"GAL020": (7000, 300, 300), "GAL040": (9629, 500, 150), "GAL060": (9685, 2500, 150)}


def mean_map(maps: np.ndarray) -> np.ndarray:
    """Mean of masked maps that keeps UNSEEN exactly outside the mask."""
    return np.where(maps[0] < UNSEEN / 2, UNSEEN, np.mean(maps, axis=0))


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def resolve(path: str) -> Path:
    """`hf:<path>` is a path inside the local snapshot of the HF dataset."""
    if path.startswith("hf:"):
        from furax_cs.r_analysis.revision import hf_root

        return hf_root() / path[3:]
    return Path(path)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))


def sweep_param(sweep_dir: str) -> str:
    for token, p in SWEEP_PARAM.items():
        if token in sweep_dir:
            return p
    raise ValueError(f"Cannot tell the varied parameter of {sweep_dir}")


def sweep_folders(sweep_dir: Path, region: str) -> list[Path]:
    return sorted(
        p
        for p in sweep_dir.iterdir()
        if p.name.endswith(f"_{region}") and (p / "results.npz").exists()
    )


def best_per_count(xs: list[int], ys: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Smallest y per x, as `plotting/single.py` keeps the smallest r + σ per patch count."""
    best: dict[int, float] = {}
    for x, y in zip(xs, ys):
        if x not in best or y < best[x]:
            best[x] = y
    k = np.array(sorted(best))
    return k, np.array([best[x] for x in k])


# ---------------------------------------------------------------------------
# check-cmb-r
# ---------------------------------------------------------------------------
def cmd_check_cmb_r(args) -> None:
    from furax_cs.data.generate_maps import CMBLensedWithTensors

    folder = resolve(args.run_folder)
    with np.load(folder / "best_params.npz") as bp:
        stored = np.asarray(bp["I_CMB"], dtype=np.float64)  # (2, n_valid)
    mask = np.asarray(np.load(folder / "mask.npy")).astype(bool)
    (idx,) = np.where(mask)
    log(f"{folder.name}: stored input CMB on {idx.size} pixels (f_sky {idx.size / mask.size:.3f})")

    r_values = np.round(np.arange(args.r_min, args.r_max + 1e-12, args.r_step), 10)
    rows = []
    for r in r_values:
        m = CMBLensedWithTensors(nside=args.nside, r=float(r), cmb_seed=args.seed).map
        diff = m[1:, idx] - stored
        rel = float(np.sqrt(np.mean(diff**2)) / np.sqrt(np.mean(stored**2)))
        rows.append({"r": float(r), "rel_rms_diff": rel, "max_abs_diff": float(np.abs(diff).max())})
        log(f"r = {r:.4e}: relative rms difference {rel:.3e}")
    best = min(rows, key=lambda row: row["rel_rms_diff"])
    log(
        f"closest regenerated map: r = {best['r']:.4e} (relative rms difference {best['rel_rms_diff']:.3e})"
    )
    save_json(
        {"run": str(folder), "seed": args.seed, "rows": rows, "best": best},
        Path(args.output) / "check_cmb_r.json",
    )


# ---------------------------------------------------------------------------
# injection-check
# ---------------------------------------------------------------------------
def _posterior(r_grid, ell, cl_obs, t_r1, t_lens, cl_noise, f_sky) -> dict:
    from furax_cs.r_analysis.r_estimate import _log_likelihood, posterior_summary

    logL = _log_likelihood(r_grid, ell, cl_obs, t_r1, t_lens, np.maximum(cl_noise, 0.0), f_sky)
    r_best, s_neg, s_pos, r_fin, L = posterior_summary(r_grid, logL)
    return {"r_best": r_best, "sigma_neg": s_neg, "sigma_pos": s_pos, "r_grid": r_fin, "L": L}


def cmd_injection_check(args) -> None:
    """Is the CMB injected in the crN skies the one the likelihood on r assumes?

    The crN skies draw their CMB from `generate_custom_cmb` (CAMB, r C_tensor(r = 1, nt = 0) +
    lensing). The likelihood on r uses its own CAMB templates ("estimator", nt from the
    inflation consistency relation at r = 1). For each template set: the ratio of the
    templates, r̂ of full-sky noise-free CMB maps drawn exactly as the crN skies (seeds 0 ..
    n_seeds-1; seed 0 is the CMB of the Sect. 4.4 runs), and r̂ of the Sect. 4.4 snapshots
    recomputed from their stored spectra.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pyarrow.parquet as pq
    from furax_cs.data.generate_maps import CMBLensedWithTensors
    from furax_cs.r_analysis.r_estimate import camb_bb_templates_full

    out = Path(args.output)
    nside, lmax = args.nside, 3 * args.nside - 1
    ell = np.arange(2, 2 * nside + 2)  # the multipoles of the likelihood (_get_camb_templates)
    tpl = {s: camb_bb_templates_full(1024, source=s) for s in ("estimator", "injection")}
    tpl = {s: (t[0][ell], t[1][ell]) for s, t in tpl.items()}
    ratio_r = tpl["estimator"][0] / tpl["injection"][0]
    ratio_l = tpl["estimator"][1] / tpl["injection"][1]
    for l in (2, 5, 10, 30, 80, 2 * nside + 1):
        log(
            f"ell {l:3d}: C_r1 estimator / injection = {ratio_r[l - 2]:.4f}, "
            f"C_lens estimator / injection = {ratio_l[l - 2]:.4f}"
        )
    r_grid = np.linspace(args.r_min, args.r_max, args.n_points)
    result = {
        "ell": ell.tolist(),
        "ratio_r1": ratio_r.tolist(),
        "ratio_lens": ratio_l.tolist(),
        "full_sky": {},
        "snapshots": [],
    }

    # full-sky, noise-free maps drawn as the crN skies
    spectra = {}
    for r_in in args.r_values:
        cls, rows = [], []
        for seed in range(args.n_seeds):
            m = CMBLensedWithTensors(nside=nside, r=float(r_in), cmb_seed=seed).map
            cl = hp.anafast(m, lmax=lmax)[2][ell]  # pyright: ignore[reportOptionalSubscript]
            cls.append(cl)
            row = {"seed": seed}
            for s, (t_r1, t_lens) in tpl.items():
                post = _posterior(r_grid, ell, cl, t_r1, t_lens, np.zeros_like(cl), 1.0)
                row[s] = {k: post[k] for k in ("r_best", "sigma_neg", "sigma_pos")}
                row[f"L_{s}"] = np.interp(r_grid, post["r_grid"], post["L"], left=0.0, right=0.0)
            rows.append(row)
        spectra[r_in] = np.array(cls)
        summary = {}
        for s in tpl:
            rb = np.array([row[s]["r_best"] for row in rows])
            lo = rb - np.array([row[s]["sigma_neg"] for row in rows])
            hi = rb + np.array([row[s]["sigma_pos"] for row in rows])
            summary[s] = {
                "mean_r_hat": float(rb.mean()),
                "error_of_mean": float(rb.std(ddof=1) / np.sqrt(rb.size)),
                "coverage_68": float(np.mean((lo <= r_in) & (r_in <= hi))),
                "seed0": rows[0][s],
            }
            log(
                f"full sky, no noise, r_in = {r_in:.1e}, {s} templates: mean r̂ = {rb.mean():.4e} "
                f"± {summary[s]['error_of_mean']:.1e} over {rb.size} maps, 68% coverage "
                f"{summary[s]['coverage_68']:.2f}; seed 0: r̂ = {rows[0][s]['r_best']:.4e} "
                f"+{rows[0][s]['sigma_pos']:.1e} -{rows[0][s]['sigma_neg']:.1e}"
            )
        result["full_sky"][str(r_in)] = {"summary": summary, "rows": rows}

    # Sect. 4.4 snapshots, re-estimated from their stored spectra
    cols = ["name", "fsky", "ell_range", "cl_bb_obs", "cl_total_res", "cl_stat_res"]
    for f in sorted(resolve(args.snap_dir).glob("*.parquet")):
        for row in pq.read_table(f, columns=cols).to_pylist():
            e = np.asarray(row["ell_range"]).astype(int)
            obs, tot, stat = (
                np.asarray(row[k], dtype=float)
                for k in ("cl_bb_obs", "cl_total_res", "cl_stat_res")
            )
            cmb_kept = bool(np.allclose(obs, tot))  # snap with the CMB kept: cl_obs = total
            entry = {
                "file": f.name,
                "name": row["name"],
                "f_sky": row["fsky"],
                "cmb_kept": cmb_kept,
            }
            for s, (t_r1, t_lens) in tpl.items():
                assert np.array_equal(e, ell), f"{row['name']}: unexpected multipoles"
                cl_obs = tot if cmb_kept else tot + t_lens
                post = _posterior(r_grid, ell, cl_obs, t_r1, t_lens, stat, row["fsky"])
                entry[s] = {k: post[k] for k in ("r_best", "sigma_neg", "sigma_pos")}
                entry[f"L_{s}"] = np.interp(r_grid, post["r_grid"], post["L"], left=0.0, right=0.0)
                log(
                    f"snapshot {row['name']} ({'CMB kept' if cmb_kept else 'CMB subtracted'}), {s} templates: "
                    f"r̂ = {post['r_best']:.4e} +{post['sigma_pos']:.1e} -{post['sigma_neg']:.1e}"
                )
            result["snapshots"].append(entry)

    # figure: template ratio, spectra of the injected maps, likelihoods
    colors = {"estimator": "tab:red", "injection": "tab:green"}
    label = {"estimator": "estimator templates (paper)", "injection": "injection templates"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    ax = axes[0, 0]
    ax.semilogx(ell, ratio_r, color="k", label=r"$C_\ell^{\rm tensor}(r=1)$")
    ax.semilogx(ell, ratio_l, color="0.5", ls="--", label=r"$C_\ell^{\rm lens}$")
    ax.axhline(1, color="0.7", lw=0.8)
    ax.set(xlabel=r"$\ell$", ylabel="estimator / injection", title="BB templates")
    ax.legend()
    ax = axes[0, 1]
    r0 = args.r_values[0]
    for cl in spectra[r0][: min(30, args.n_seeds)]:
        ax.loglog(ell, cl, color="0.75", lw=0.5)
    ax.loglog(
        ell,
        spectra[r0].mean(axis=0),
        color="k",
        lw=1.5,
        label=f"mean of {args.n_seeds} injected maps",
    )
    for s, (t_r1, t_lens) in tpl.items():
        ax.loglog(
            ell,
            r0 * t_r1 + t_lens,
            color=colors[s],
            ls="--",
            label=f"$r C^{{r=1}} + C^{{lens}}$, {label[s]}",
        )
    ax.set(
        xlabel=r"$\ell$",
        ylabel=r"$C_\ell^{BB}$ [$\mu$K$^2$]",
        title=f"Full-sky BB of the injected CMB, r = {r0:g}",
    )
    ax.legend(fontsize=9)
    ax = axes[1, 0]
    for r_in, d in result["full_sky"].items():
        for row in d["rows"]:
            for s in tpl:
                ax.plot(r_grid, row[f"L_{s}"], color=colors[s], lw=0.4, alpha=0.3)
        ax.axvline(float(r_in), color="k", ls=":")
    for s in tpl:
        ax.plot([], [], color=colors[s], label=label[s])
    ax.set(
        xlabel="r",
        ylabel=r"$\mathcal{L}/\mathcal{L}_{\max}$",
        title=f"Full sky, no noise: {args.n_seeds} maps per input r (dotted)",
    )
    ax.legend()
    ax = axes[1, 1]
    for entry in result["snapshots"]:
        for s in tpl:
            ax.plot(
                r_grid,
                entry[f"L_{s}"],
                color=colors[s],
                ls="-" if entry["name"].endswith("BD1") else "--",
                label=f"{entry['name']}, {s}: " + r"$\hat r$" + f" = {entry[s]['r_best']:.2e}",
            )
    for r_in in (0.0, *args.r_values[:1]):
        ax.axvline(r_in, color="k", ls=":")
    ax.set(
        xlabel="r",
        ylabel=r"$\mathcal{L}/\mathcal{L}_{\max}$",
        title="Sect. 4.4 snapshots (stored spectra)",
        xlim=(-0.001, 0.006),
    )
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "injection_check.pdf")
    plt.close(fig)
    for d in result["full_sky"].values():
        for row in d["rows"]:
            for s in tpl:
                row.pop(f"L_{s}")
    for entry in result["snapshots"]:
        for s in tpl:
            entry.pop(f"L_{s}")
    save_json(result, out / "injection_check.json")
    log(f"wrote {out / 'injection_check.json'} and injection_check.pdf")


# ---------------------------------------------------------------------------
# coverage
# ---------------------------------------------------------------------------
def _load_blocks(dirs: list[str]) -> dict[str, list[Run]]:
    """Seed-block folders (name ending in _ss<start>) grouped by region (mask)."""
    by_mask: dict[str, list[Run]] = {}
    for d in dirs:
        folder = resolve(d)
        m = re.search(r"_ss(\d+)$", folder.name)
        if m is None:
            raise ValueError(f"{folder} does not end in _ss<seed start>")
        region = next((g for g in REGIONS if f"_{g}_" in folder.name + "_"), None)
        if region is None:
            raise ValueError(f"{folder} names no region among {REGIONS}")
        by_mask.setdefault(region, []).append(
            load_run(folder, seed_start=int(m.group(1)), require_wd=False)
        )
    return by_mask


def _systematic_map(run: Run, folder: Path, args) -> np.ndarray:
    """W d_fg of `r_analysis snap` (compute_w, N = 1), with the requested linear solver."""
    from furax.obs.stokes import Stokes
    from furax_cs.data.instruments import get_instrument
    from furax_cs.linear_solver import linear_solver_config
    from furax_cs.r_analysis.caching import compute_w

    with np.load(folder / "best_params.npz") as bp:
        fg = np.asarray(bp["I_D_NOCMB"], dtype=np.float64)  # (n_freq, 2, n_valid)
    fg_stokes = Stokes.from_stokes(q=fg[:, 0], u=fg[:, 1])
    patches = {k: np.asarray(v) for k, v in run.patches.items()}
    with linear_solver_config(args.linear_solver):
        wd = compute_w(
            nu=get_instrument(args.instrument).frequency,
            d=fg_stokes,
            patches=patches,
            max_iter=args.syst_max_iter,
            solver_name=args.syst_solver,
        )
    return np.stack([np.asarray(wd.q), np.asarray(wd.u)])


def get_transfer(
    mask: np.ndarray, name: str, nside: int, out: Path, n_real: int, seed_offset: int
) -> tuple[np.ndarray, np.ndarray]:
    """(T_r, T_lens) of a mask, computed once and cached in the output folder."""
    from furax_cs.r_analysis.revision import mask_transfer

    f = out / f"transfer_{name}.npz"
    if f.exists():
        with np.load(f) as z:
            if int(z["n_real"]) == n_real:
                return z["t_r"], z["t_lens"]
    log(f"B-power transfer of mask {name} from {n_real} realisations per template")
    t_r, t_lens = mask_transfer(mask, nside, n_real, seed_offset)
    np.savez(f, t_r=t_r, t_lens=t_lens, n_real=n_real)
    return t_r, t_lens


def summarise(r_hat, s_neg, s_pos, edge, r_in: float) -> dict:
    covered = (r_hat - s_neg <= r_in) & (r_in <= r_hat + s_pos)
    n, p = r_hat.size, covered.mean()
    return {
        "mean_bias": float(r_hat.mean() - r_in),
        "bias_error": float(r_hat.std(ddof=1) / np.sqrt(n)),
        "std_r_hat": float(r_hat.std(ddof=1)),
        "mean_sigma_neg": float(s_neg.mean()),
        "mean_sigma_pos": float(s_pos.mean()),
        "coverage_68": float(p),
        "coverage_error": float(np.sqrt(p * (1 - p) / n)),
        "n_edge_warning": int((edge > 1e-3).sum()),
    }


def cmd_coverage(args) -> None:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    by_mask = _load_blocks(args.run_dirs)
    runs = []
    for region in sorted(by_mask):
        run = concat_runs(by_mask[region])
        wd_file = out / f"{args.label}_{region}_W_D_FG.npy"
        if run.wd is None:
            if wd_file.exists():
                run.wd = np.load(wd_file)
            else:
                log(f"{args.label} {region}: computing W d_fg (N = 1)")
                run.wd = _systematic_map(run, by_mask[region][0].folder, args)
                np.save(wd_file, run.wd)
        log(f"{args.label} {region}: seeds {run.seeds.min()}-{run.seeds.max()} ({run.seeds.size})")
        runs.append(run)

    seeds = runs[0].seeds
    for r in runs[1:]:
        if not np.array_equal(r.seeds, seeds):
            raise ValueError("Regions hold different noise seeds")
    model_sel = (seeds >= args.model_seeds[0]) & (seeds < args.model_seeds[1])
    test_sel = (seeds >= args.test_seeds[0]) & (seeds < args.test_seeds[1])
    log(f"model seeds: {model_sel.sum()}, test seeds: {test_sel.sum()}")

    model = group_spectra(runs, args.nside, select=model_sel)
    ref = residual_r(model, args.nside)
    log(
        f"model set, r = 0 estimator of the paper: r̂ = {ref['r_best']:.3e} "
        f"+{ref['sigma_pos']:.3e} -{ref['sigma_neg']:.3e} (f_sky {model.f_sky:.3f})"
    )
    test = group_spectra(runs, args.nside, select=test_sel)
    test_seeds = test.seeds
    r_grid = np.linspace(-args.r_max, args.r_max, args.n_points)

    transfer, nmt_setup = None, None
    if "transfer" in args.estimators:
        transfer = get_transfer(
            model.mask,
            f"{args.label}_union",
            args.nside,
            out,
            args.transfer_real,
            args.transfer_seed_offset,
        )
    if "namaster" in args.estimators:
        from furax_cs.r_analysis.namaster_check import MaskSetup, coupled_of
        from furax_cs.r_analysis.revision import _full_templates

        cl_r1_full, cl_lens_full = _full_templates(3 * args.nside - 1)
        nmt_setup = MaskSetup(model.mask, args.nside, args, cl_r1_full, cl_lens_full)
        stat_maps = masked_diff(model.res_maps, model.syst_map[None])
        nmt_stat_b = np.mean([nmt_setup.spectra(m)[0] for m in stat_maps], axis=0)
        nmt_coupled_res = np.mean([coupled_of(nmt_setup, m)[1] for m in model.res_maps], axis=0)

    summary = {
        "label": args.label,
        "f_sky": model.f_sky,
        "n_test": int(test_sel.sum()),
        "model_seeds": list(args.model_seeds),
        "test_seeds": list(args.test_seeds),
        "estimators": list(args.estimators),
        "paper_estimator_model_set": {k: ref[k] for k in ("r_best", "sigma_neg", "sigma_pos")},
        "results": {},
    }
    arrays = {
        "ell": model.ell,
        "cl_stat_model": model.cl_stat,
        "cl_syst": model.cl_syst,
        "cl_total_model": model.cl_total,
        "test_seeds": test_seeds,
        "r_grid": r_grid,
    }
    ckpt_file = out / f"coverage_{args.label}_checkpoint.npz"
    ckpt = dict(np.load(ckpt_file, allow_pickle=True)) if ckpt_file.exists() else {}
    for r_in in args.r_values:
        rows = {e: [] for e in args.estimators}
        curves = {e: [] for e in args.estimators}
        i0 = 0
        if f"r{r_in:g}_done" in ckpt:
            i0 = int(ckpt[f"r{r_in:g}_done"])
            for e in args.estimators:
                rows[e] = [tuple(x) for x in ckpt[f"r{r_in:g}_{e}_rows"]]
                curves[e] = list(ckpt[f"r{r_in:g}_{e}_curves"])
            log(f"{args.label} r_in = {r_in:g}: resuming after realisation {i0}")
        for i, (res, n) in enumerate(zip(test.res_maps, test_seeds)):
            if i < i0:
                continue
            cmb = b_only_cmb(args.nside, r_in, seed=args.cmb_seed_offset + int(n))
            obs = masked_sum(res, cmb)
            cl_obs = bb(obs, model.ell) / model.f_sky
            for e in args.estimators:
                if e == "namaster":
                    from furax_cs.r_analysis.namaster_check import bandpower_posterior, coupled_of

                    post = bandpower_posterior(
                        nmt_setup,
                        coupled_of(nmt_setup, obs)[1],
                        nmt_stat_b,  # pyright: ignore[reportUnboundVariable] (set when namaster is an estimator)
                        nmt_coupled_res,  # pyright: ignore[reportUnboundVariable]
                        r_grid,
                    )
                else:
                    post = r_posterior(
                        cl_obs,
                        model.cl_stat,
                        model.f_sky,
                        args.nside,
                        r_min=-args.r_max,
                        r_max=args.r_max,
                        n_points=args.n_points,
                        transfer=transfer if e == "transfer" else None,
                    )
                rows[e].append((post["r_best"], post["sigma_neg"], post["sigma_pos"], post["edge"]))
                curves[e].append(np.interp(r_grid, post["r_grid"], post["L"], left=0.0, right=0.0))
            ckpt[f"r{r_in:g}_done"] = i + 1
            for e in args.estimators:
                ckpt[f"r{r_in:g}_{e}_rows"] = np.array(rows[e])
                ckpt[f"r{r_in:g}_{e}_curves"] = np.array(curves[e])
            np.savez(out / f"coverage_{args.label}_checkpoint.tmp.npz", **ckpt)
            os.replace(out / f"coverage_{args.label}_checkpoint.tmp.npz", ckpt_file)
            if (i + 1) % 10 == 0:
                log(f"{args.label} r_in = {r_in:g}: realisation {i + 1}/{test_seeds.size}")
        summary["results"][f"{r_in:g}"] = {}
        for e in args.estimators:
            r_hat, s_neg, s_pos, edge = (np.array(c) for c in zip(*rows[e]))
            res_r = summarise(r_hat, s_neg, s_pos, edge, r_in)
            summary["results"][f"{r_in:g}"][e] = res_r
            log(
                f"{args.label} r_in = {r_in:g} [{e}]: bias {res_r['mean_bias']:.2e} ± {res_r['bias_error']:.1e}, "
                f"coverage {res_r['coverage_68']:.2f} ± {res_r['coverage_error']:.2f}"
            )
            tag = f"r{r_in:g}_{e}"
            arrays.update(
                {
                    f"{tag}_r_hat": r_hat,
                    f"{tag}_sigma_neg": s_neg,
                    f"{tag}_sigma_pos": s_pos,
                    f"{tag}_L": np.array(curves[e]),
                }
            )
    np.savez(out / f"coverage_{args.label}.npz", **arrays)
    save_json(summary, out / f"coverage_{args.label}.json")
    _plot_coverage(arrays, summary, args, out)


def _plot_coverage(arrays, summary, args, out: Path) -> None:
    import matplotlib.pyplot as plt

    r_grid = arrays["r_grid"]
    nr, ne = len(args.r_values), len(args.estimators)
    fig, axes = plt.subplots(nr, ne, figsize=(5 * ne, 3.6 * nr), squeeze=False)
    for i, r_in in enumerate(args.r_values):
        for j, e in enumerate(args.estimators):
            ax = axes[i, j]
            for L in arrays[f"r{r_in:g}_{e}_L"]:
                ax.plot(r_grid, L, color="tab:blue", alpha=0.15, lw=0.8)
            ax.axvline(r_in, color="k", ls="--", label=f"input $r = {r_in:g}$")
            res = summary["results"][f"{r_in:g}"][e]
            ax.set_title(
                f"{e}: bias {res['mean_bias']:.1e}, coverage {res['coverage_68']:.2f}", fontsize=9
            )
            ax.set_xlabel("$r$")
            ax.set_ylabel("$\\mathcal{L}(r)/\\mathcal{L}_{\\max}$")
            ax.legend(fontsize=8)
    fig.suptitle(args.label)
    fig.tight_layout()
    fig.savefig(out / f"coverage_{args.label}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# helpers for the 1D sweeps of the HF c1d1s1 runs
# ---------------------------------------------------------------------------
def sweep_rows(
    sweep_root: Path,
    sweeps: list[str],
    regions: list[str],
    nside: int,
    keep_maps: bool = False,
    fine_points: int | None = None,
) -> list[dict]:
    """r̂, σ± and spectra of every run of the sweeps (r_analysis snap definitions)."""
    rows = []
    for sweep in sweeps:
        param = sweep_param(sweep)
        for region in regions:
            folders = sweep_folders(sweep_root / sweep, region)
            log(f"{sweep} {region}: {len(folders)} runs")
            for folder in folders:
                run = load_run(folder)
                spec = group_spectra([run], nside)
                post = residual_r(spec, nside)
                row = {
                    "sweep": sweep,
                    "param": param,
                    "region": region,
                    "name": folder.name,
                    "counts": {p: n_patches(run.patches[PATCH_KEY[p]]) for p in PARAMS},
                    "r_best": post["r_best"],
                    "sigma_pos": post["sigma_pos"],
                    "sigma_neg": post["sigma_neg"],
                    "variance": None if run.value is None else float(np.mean(run.value)),
                    "cl_syst": spec.cl_syst,
                    "cl_stat": spec.cl_stat,
                    "cl_total": spec.cl_total,
                    "f_sky": spec.f_sky,
                }
                if fine_points:  # same likelihood and range, finer grid on r
                    fine = residual_r(spec, nside, n_points=fine_points)
                    row.update(
                        fine_r_best=fine["r_best"],
                        fine_sigma_pos=fine["sigma_pos"],
                        fine_sigma_neg=fine["sigma_neg"],
                    )
                if keep_maps:
                    row["mean_res"] = mean_map(spec.res_maps)
                    row["mask"] = spec.mask
                rows.append(row)
    return rows


def select_from_rows(rows: list[dict], metric) -> dict:
    """Per region and swept parameter, the patch count that minimises `metric(row)`."""
    out: dict = {}
    for region in sorted({r["region"] for r in rows}):
        out[region] = {}
        for param in PARAMS:
            sub = [r for r in rows if r["region"] == region and r["param"] == param]
            if not sub:
                continue
            k, y = best_per_count([r["counts"][param] for r in sub], [metric(r) for r in sub])
            out[region][param] = {
                "k": k.tolist(),
                "metric": y.tolist(),
                "best": int(k[np.argmin(y)]),
            }
    return out


# ---------------------------------------------------------------------------
# metric-compare
# ---------------------------------------------------------------------------
def cmd_metric_compare(args) -> None:
    out = Path(args.output)
    rows = sweep_rows(
        resolve(args.sweep_root),
        args.sweeps,
        args.regions,
        args.nside,
        fine_points=args.fine_points,
    )
    lin = select_from_rows(rows, lambda r: r["r_best"] + r["sigma_pos"])
    quad = select_from_rows(rows, lambda r: float(np.hypot(r["r_best"], r["sigma_pos"])))
    fine = {}
    if args.fine_points:
        fine = {
            "linear": select_from_rows(rows, lambda r: r["fine_r_best"] + r["fine_sigma_pos"]),
            "quadrature": select_from_rows(
                rows, lambda r: float(np.hypot(r["fine_r_best"], r["fine_sigma_pos"]))
            ),
        }
    for region in lin:
        for param in lin[region]:
            msg = (
                f"{region} {param}: r̂+σ selects {lin[region][param]['best']}, "
                f"sqrt(r̂²+σ²) selects {quad[region][param]['best']}"
            )
            if fine:
                msg += (
                    f"; fine grid: {fine['linear'][region][param]['best']} and "
                    f"{fine['quadrature'][region][param]['best']}"
                )
            log(msg)
    table2 = {g: {p: {"best": k} for p, k in zip(PARAMS, counts)} for g, counts in TABLE2.items()}

    # Table 2 with the beta_s of the quadrature metric (the only parameter that it changes)
    def table2_with_bs(sel):
        return {g: {**table2[g], "beta_pl": {"best": sel[g]["beta_pl"]["best"]}} for g in table2}

    combined = combine_selected(
        args,
        {
            "table2": {
                "paper": table2,
                "quadrature_beta_s_paper_grid": table2_with_bs(quad),
                **(
                    {"quadrature_beta_s_fine_grid": table2_with_bs(fine["quadrature"])}
                    if fine
                    else {}
                ),
            },
            "paper_grid": {"linear": lin, "quadrature": quad},
            "fine_grid": fine,
        },
    )
    # multi-resolution configuration of LITEBIRD_PTEP_2022 (Table 3), combined over the regions
    mr_runs = [
        load_run(f)
        for f in sorted(resolve(args.multires_dir).iterdir())
        if f.name.startswith("ptep1_") and (f / "results.npz").exists()
    ]
    if mr_runs:
        post = residual_r(group_spectra(mr_runs, args.nside), args.nside)
        combined["multires"] = {
            "folders": [str(r.folder) for r in mr_runs],
            **{k: post[k] for k in ("r_best", "sigma_neg", "sigma_pos")},
        }
        log(
            f"multires: combined r̂ = {post['r_best']:.3e} +{post['sigma_pos']:.3e} -{post['sigma_neg']:.3e}, "
            f"r̂ + σ = {post['r_best'] + post['sigma_pos']:.3e}"
        )
    save_json(
        {
            "linear": lin,
            "quadrature": quad,
            "fine_grid": fine,
            "fine_points": args.fine_points,
            "combined": combined,
            "rows": [{k: v for k, v in r.items() if not k.startswith("cl_")} for r in rows],
        },
        out / "metric_compare.json",
    )
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    colors = {"GAL020": "tab:blue", "GAL040": "tab:orange", "GAL060": "tab:green"}
    for ax, param in zip(axes, PARAMS):
        for region in lin:
            if param not in lin[region]:
                continue
            a, b = lin[region][param], quad[region][param]
            ax.plot(
                a["k"],
                a["metric"],
                "-o",
                ms=3,
                color=colors.get(region),
                label=f"{REGION_LABEL.get(region, region)}, $\\hat r + \\sigma(r)$",
            )
            ax.plot(
                b["k"],
                b["metric"],
                "--s",
                ms=3,
                color=colors.get(region),
                label=f"{REGION_LABEL.get(region, region)}, $\\sqrt{{\\hat r^2 + \\sigma^2(r)}}$",
            )
        ax.set_xlabel(f"$K$ ({param})")
        ax.set_yscale("log")
    axes[0].set_ylabel("metric")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "metric_compare.pdf")
    plt.close(fig)


def run_index(dirs: list[Path]) -> dict:
    """(region, K_bd, K_Td, K_bs) -> run folder, for every run folder found under `dirs`."""
    index = {}
    for d in dirs:
        for folder in sorted(p for p in d.rglob("results.npz")):
            folder = folder.parent
            region = next((g for g in REGIONS if folder.name.endswith(g)), None)
            if region is None:
                continue
            with np.load(folder / "results.npz") as z:
                counts = tuple(n_patches(z[PATCH_KEY[p]][0]) for p in PARAMS)
            index.setdefault((region, *counts), folder)
    return index


def combine_selected(args, selections: dict) -> dict:
    """r̂, σ± on the combined footprint of the configuration selected in each region, assembled
    from the per-parameter selections; missing runs are reported."""
    index = run_index([resolve(d) for d in args.combine_dirs])
    out = {}
    for grid_name, by_metric in selections.items():
        for metric, sel in (by_metric or {}).items():
            picks = {
                g: tuple(sel[g][p]["best"] for p in PARAMS)
                for g in sel
                if all(p in sel[g] for p in PARAMS)
            }
            folders = {g: index.get((g, *k)) for g, k in picks.items()}
            key = f"{grid_name}/{metric}"
            if any(f is None for f in folders.values()):
                out[key] = {
                    "selection": picks,
                    "missing": [g for g, f in folders.items() if f is None],
                }
                log(f"{key}: no run for {out[key]['missing']}")
                continue
            spec = group_spectra([load_run(f) for f in folders.values()], args.nside)
            post = residual_r(spec, args.nside)
            out[key] = {
                "selection": picks,
                "folders": {g: str(f) for g, f in folders.items()},
                **{k: post[k] for k in ("r_best", "sigma_neg", "sigma_pos")},
            }
            log(
                f"{key}: {picks} -> combined r̂ = {post['r_best']:.3e} +{post['sigma_pos']:.3e} "
                f"-{post['sigma_neg']:.3e}, r̂ + σ = {post['r_best'] + post['sigma_pos']:.3e}"
            )
    return out


# ---------------------------------------------------------------------------
# cmb-retained
# ---------------------------------------------------------------------------
def _cmb_retained_config(folder: Path, nside: int, args, nmt_setups: dict) -> dict:
    """Per-configuration quantities of the CMB-retained selection, for each estimator."""
    run = load_run(folder)
    spec = group_spectra([run], nside)
    row = {
        "name": folder.name,
        "region": next(g for g in REGIONS if folder.name.endswith(g)),
        "counts": {p: n_patches(run.patches[PATCH_KEY[p]]) for p in PARAMS},
        "cl_total": spec.cl_total,
        "cl_stat": spec.cl_stat,
        "f_sky": spec.f_sky,
        "mask": spec.mask,
        "alm_m": hp.map2alm(mean_map(spec.res_maps)),
    }
    if "namaster" in args.estimators:
        from furax_cs.r_analysis.namaster_check import coupled_of

        setup = nmt_setups[row["region"]]
        stat = masked_diff(spec.res_maps, spec.syst_map[None])
        row["nmt_coupled_tot"] = np.mean([coupled_of(setup, m)[1] for m in spec.res_maps], axis=0)
        row["nmt_stat_b"] = np.mean([setup.spectra(m)[0] for m in stat], axis=0)
        row["nmt_field_m"] = setup.field(_nmt_qu(mean_map(spec.res_maps)))
    return row


def _nmt_qu(maps_iqu: np.ndarray):
    from furax_cs.r_analysis.namaster_check import _qu

    return _qu(maps_iqu)


def _nmt_icov(setup, coupled_res: np.ndarray, r_fid: float) -> np.ndarray:
    return np.linalg.inv(setup.covariance_bb(coupled_res, r_fid))


def _nmt_metric(setup, coupled_obs, stat_b, icov, r_grid):
    from furax_cs.r_analysis.r_estimate import posterior_summary

    obs = setup.w.decouple_cell(coupled_obs)[3][setup.sel]
    d = obs[None] - (
        r_grid[:, None] * setup.b_r1[None] + setup.b_lens[None] + np.maximum(stat_b, 0)[None]
    )
    return posterior_summary(r_grid, -0.5 * np.einsum("ri,ij,rj->r", d, icov, d))


def cmd_cmb_retained(args) -> None:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    nside = args.nside
    ell, _, cl_lens = templates(nside)
    grid = {"r_min": args.r_grid[0], "r_max": args.r_grid[1], "n_points": args.n_points}
    r_grid = np.linspace(*args.r_grid, args.n_points)
    root = resolve(args.sweep_root)
    region_masks = {
        g: np.asarray(load_run(sweep_folders(root / args.sweeps[0], g)[0]).mask)
        for g in args.regions
    }

    best_runs = [
        load_run(f)
        for f in sorted(resolve(args.best_dir).iterdir())
        if (f / "results.npz").exists()
    ]
    best = group_spectra(best_runs, nside)
    masks = dict(region_masks, COMBINED=best.mask)
    transfers = {}
    if "transfer" in args.estimators:
        transfers = {
            g: get_transfer(m, g, nside, out, args.transfer_real, args.transfer_seed_offset)
            for g, m in masks.items()
        }
    nmt_setups = {}
    if "namaster" in args.estimators:
        from furax_cs.r_analysis.namaster_check import MaskSetup
        from furax_cs.r_analysis.revision import _full_templates

        cl_r1_full, cl_lens_full = _full_templates(3 * nside - 1)
        nmt_setups = {
            g: MaskSetup(m, nside, args, cl_r1_full, cl_lens_full) for g, m in masks.items()
        }

    rows = []
    for sweep in args.sweeps:
        param = sweep_param(sweep)
        for region in args.regions:
            for folder in sweep_folders(root / sweep, region):
                row = _cmb_retained_config(folder, nside, args, nmt_setups)
                row.update(sweep=sweep, param=param)
                rows.append(row)
            log(
                f"{sweep} {region}: {sum(r['sweep'] == sweep and r['region'] == region for r in rows)} configurations"
            )
    best_row = {
        "cl_total": best.cl_total,
        "cl_stat": best.cl_stat,
        "f_sky": best.f_sky,
        "alm_m": hp.map2alm(mean_map(best.res_maps)),
        "region": "COMBINED",
    }
    if "namaster" in args.estimators:
        from furax_cs.r_analysis.namaster_check import coupled_of

        setup = nmt_setups["COMBINED"]
        stat = masked_diff(best.res_maps, best.syst_map[None])
        best_row["nmt_coupled_tot"] = np.mean(
            [coupled_of(setup, m)[1] for m in best.res_maps], axis=0
        )
        best_row["nmt_stat_b"] = np.mean([setup.spectra(m)[0] for m in stat], axis=0)
        best_row["nmt_field_m"] = setup.field(_nmt_qu(mean_map(best.res_maps)))

    # reference selection, CMB subtracted as in the paper, on the paper's grid and on this grid
    for r in rows:
        r["ref_paper"] = (lambda q: q["r_best"] + q["sigma_pos"])(residual_r_from(r, nside, {}))
        r["ref_grid"] = (lambda q: q["r_best"] + q["sigma_pos"])(residual_r_from(r, nside, grid))
    ref_paper = select_from_rows(rows, lambda r: r["ref_paper"])
    reference = select_from_rows(rows, lambda r: r["ref_grid"])
    summary = {
        "estimators": list(args.estimators),
        "n_cmb": args.n_cmb,
        "reference_selection_paper_grid": {
            g: {p: v["best"] for p, v in d.items()} for g, d in ref_paper.items()
        },
        "reference_selection": {
            g: {p: v["best"] for p, v in d.items()} for g, d in reference.items()
        },
        "r_values": {},
    }

    def observed(r, est, c_alm, c_field, cc, cc_nmt):
        if est == "namaster":
            from furax_cs.r_analysis.namaster_check import coupled_cross

            return (
                r["nmt_coupled_tot"]
                + cc_nmt
                + coupled_cross(nmt_setups[r["region"]], r["nmt_field_m"], c_field)
            )
        cross = np.asarray(hp.alm2cl(r["alm_m"], c_alm))[2][ell]
        # mean_n C(res_n + c) = C_total + C(c) + 2 C(mean res, c); c holds the lensing B modes
        return r["cl_total"] + (cc + 2 * cross) / r["f_sky"]

    ckpt_file = out / "cmb_retained_checkpoint.json"
    ckpt = json.loads(ckpt_file.read_text()) if ckpt_file.exists() else {}
    for r_in in args.r_values:
        icov = {}
        if "namaster" in args.estimators:
            icov = {
                id(r): _nmt_icov(nmt_setups[r["region"]], r["nmt_coupled_tot"], r_in)
                for r in rows + [best_row]
            }
        state = ckpt.get(f"{r_in:g}")
        if state and state["estimators"] == list(args.estimators):
            picks, best_post, j0 = state["picks"], state["best_post"], state["j_done"]
            log(f"r_in = {r_in:g}: resuming after CMB realisation {j0}")
        else:
            picks = {
                e: {g: {p: [] for p in reference[g]} for g in reference} for e in args.estimators
            }
            best_post = {e: [] for e in args.estimators}
            j0 = 0
        for j in range(j0, args.n_cmb):
            cmb = b_only_cmb(nside, r_in, seed=args.cmb_seed_offset + j)
            c_alm = {g: hp.map2alm(mask_map(cmb, m)) for g, m in masks.items()}
            cc = {g: np.asarray(hp.alm2cl(a))[2][ell] for g, a in c_alm.items()}
            c_field, cc_nmt = {}, {}
            if "namaster" in args.estimators:
                from furax_cs.r_analysis.namaster_check import coupled_of

                for g, m in masks.items():
                    c_field[g], cc_nmt[g] = coupled_of(nmt_setups[g], mask_map(cmb, m))
            for e in args.estimators:
                for r in rows + [best_row]:
                    g = r["region"]
                    obs = observed(r, e, c_alm[g], c_field.get(g), cc[g], cc_nmt.get(g))
                    if e == "namaster":
                        q = _nmt_metric(nmt_setups[g], obs, r["nmt_stat_b"], icov[id(r)], r_grid)
                        r_best, s_neg, s_pos = q[0], q[1], q[2]
                    else:
                        q = r_posterior(
                            obs,
                            r["cl_stat"],
                            r["f_sky"],
                            nside,
                            **grid,
                            transfer=transfers[g] if e == "transfer" else None,
                        )
                        r_best, s_neg, s_pos = q["r_best"], q["sigma_neg"], q["sigma_pos"]
                    r["metric_j"] = r_best + s_pos
                    if r is best_row:
                        best_post[e].append((r_best, s_neg, s_pos))
                sel = select_from_rows(rows, lambda r: r["metric_j"])
                for g in sel:
                    for p in sel[g]:
                        picks[e][g][p].append(sel[g][p]["best"])
            ckpt[f"{r_in:g}"] = {
                "estimators": list(args.estimators),
                "picks": picks,
                "best_post": best_post,
                "j_done": j + 1,
            }
            tmp = ckpt_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(ckpt, default=float))
            tmp.replace(ckpt_file)
            if (j + 1) % 10 == 0:
                log(f"r_in = {r_in:g}: CMB realisation {j + 1}/{args.n_cmb}")
        summary["r_values"][f"{r_in:g}"] = {}
        for e in args.estimators:
            r_hat, s_neg, s_pos = (np.array(c) for c in zip(*best_post[e]))
            same = {
                g: {
                    p: float(
                        np.mean(np.array(picks[e][g][p]) == summary["reference_selection"][g][p])
                    )
                    for p in picks[e][g]
                }
                for g in picks[e]
            }
            summary["r_values"][f"{r_in:g}"][e] = {
                "fraction_same_selection": same,
                "picks": picks[e],
                "selected_config_combined": summarise(
                    r_hat, s_neg, s_pos, np.zeros_like(r_hat), r_in
                ),
            }
            np.savez(
                out / f"cmb_retained_r{r_in:g}_{e}.npz",
                r_hat=r_hat,
                sigma_neg=s_neg,
                sigma_pos=s_pos,
            )
            res = summary["r_values"][f"{r_in:g}"][e]["selected_config_combined"]
            log(
                f"r_in = {r_in:g} [{e}]: same selection {same}; selected configuration r̂ bias "
                f"{res['mean_bias']:.2e} ± {res['bias_error']:.1e}, coverage {res['coverage_68']:.2f}"
            )
    save_json(summary, out / "cmb_retained.json")


def residual_r_from(row: dict, nside: int, grid: dict) -> dict:
    """r̂, σ± of a configuration with the CMB subtracted (r_analysis snap definitions)."""
    _, _, cl_lens = templates(nside)
    return r_posterior(row["cl_total"] + cl_lens, row["cl_stat"], row["f_sky"], nside, **grid)


# ---------------------------------------------------------------------------
# plot-chain (Fig. 7)
# ---------------------------------------------------------------------------
CHAIN_PHASES = (
    ("BDXXX_TD500_BS500", None),
    ("BD10000_TDXXX_BS500", {"temp_dust": range(1000, 3501, 500)}),
    ("BD10000_TD3500_BSXXX", {"beta_pl": range(1000, 10001, 500)}),
)


R_SYS_KEYS = (
    "r_sys_fisher_stat",
    "r_sys_fisher_lens",
    "r_sys_lsq",
    "r_sys_ratio",
    "r_sys_ml_fine",
    "r_sys_ml_fine_nostat",
)


def r_sys_candidates(spec, nside: int) -> dict[str, float]:
    """Candidate definitions of the systematic bias on r of one configuration.

    fisher_stat: sum_l w C_r1 C_syst / sum_l w C_r1^2, w = (2l+1) / (C_lens + C_stat)^2
    fisher_lens: the same with w = (2l+1) / C_lens^2
    lsq:         sum_l C_r1 C_syst / sum_l C_r1^2
    ratio:       sum_l (2l+1) C_syst / sum_l (2l+1) C_r1
    ml_fine:     maximum of the likelihood of the paper for C_obs = C_syst + C_stat + C_lens and
                 noise term C_stat, on a grid with step 1e-7
    ml_fine_nostat: the same for C_obs = C_syst + C_lens and no noise term
    """
    ell, cl_r1, cl_lens = templates(nside)
    w2l = 2 * ell + 1
    w_stat = w2l / (cl_lens + np.maximum(spec.cl_stat, 0)) ** 2
    w_lens = w2l / cl_lens**2
    fine = {"r_min": -5e-3, "r_max": 5e-3, "n_points": 100001}
    return {
        "r_sys_fisher_stat": float(
            np.sum(w_stat * cl_r1 * spec.cl_syst) / np.sum(w_stat * cl_r1**2)
        ),
        "r_sys_fisher_lens": float(
            np.sum(w_lens * cl_r1 * spec.cl_syst) / np.sum(w_lens * cl_r1**2)
        ),
        "r_sys_lsq": float(np.sum(cl_r1 * spec.cl_syst) / np.sum(cl_r1**2)),
        "r_sys_ratio": float(np.sum(w2l * spec.cl_syst) / np.sum(w2l * cl_r1)),
        "r_sys_ml_fine": r_posterior(
            spec.cl_syst + spec.cl_stat + cl_lens, spec.cl_stat, spec.f_sky, nside, **fine
        )["r_best"],
        "r_sys_ml_fine_nostat": r_posterior(
            spec.cl_syst + cl_lens, np.zeros_like(spec.cl_syst), spec.f_sky, nside, **fine
        )["r_best"],
    }


def _requested(name: str) -> dict[str, int]:
    bd, td, bs = (int(x) for x in re.findall(r"(?:BD|TD|BS)(\d+)", name)[:3])
    return {"beta_dust": bd, "temp_dust": td, "beta_pl": bs}


def cmd_plot_chain(args) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    nside = args.nside
    _, _, cl_lens = templates(nside)
    pts = []
    if args.grid_dir:  # chain through the rows of the kmeans-grid outputs (c1d10s5)
        from types import SimpleNamespace

        import pyarrow.parquet as pq
        from furax_cs import get_mask

        rows = []
        for f in sorted(Path(args.grid_dir).glob(f"*{args.region}*/chunk_*.parquet")):
            if ".tmp" not in f.name:
                rows += pq.read_table(f).to_pylist()
        f_sky = float(np.mean(np.asarray(get_mask(args.region, nside))))
        grid = {"r_min": args.r_min, "r_max": args.r_max, "n_points": args.r_points}
        td0, bs0, td1 = args.grid_chain
        bd_max = max(r["bd"] for r in rows)
        for r in rows:
            if r["td"] == td0 and r["bs"] == bs0:
                phase = 0
            elif r["bd"] == bd_max and r["bs"] == bs0 and td0 < r["td"] <= td1:
                phase = 1
            elif r["bd"] == bd_max and r["td"] == td1 and r["bs"] > bs0:
                phase = 2
            else:
                continue
            spec = SimpleNamespace(
                cl_syst=np.asarray(r["cl_syst"]), cl_stat=np.asarray(r["cl_stat"]), f_sky=f_sky
            )
            post = residual_r_from(
                {"cl_total": np.asarray(r["cl_total"]), "cl_stat": spec.cl_stat, "f_sky": f_sky},
                nside,
                grid,
            )
            pts.append(
                {
                    "name": f"BD{r['bd']}_TD{r['td']}_BS{r['bs']}",
                    "phase": phase,
                    "total": r["bd_eff"] + r["td_eff"] + r["bs_eff"],
                    "r_plus_sigma": post["r_best"] + post["sigma_pos"],
                    **r_sys_candidates(spec, nside),
                    "variance": r["variance_mean"],
                }
            )
            log(f"{pts[-1]['name']}: total {pts[-1]['total']}, r̂+σ {pts[-1]['r_plus_sigma']:.3e}")
    for phase, (sweep, allowed) in enumerate(CHAIN_PHASES if not args.grid_dir else ()):
        for folder in sweep_folders(resolve(args.sweep_root) / sweep, args.region):
            req = _requested(folder.name)
            if allowed and any(req[p] not in vals for p, vals in allowed.items()):
                continue
            run = load_run(folder)
            spec = group_spectra([run], nside)
            post = residual_r(spec, nside)
            counts = [n_patches(run.patches[PATCH_KEY[p]]) for p in PARAMS]
            pts.append(
                {
                    "name": folder.name,
                    "phase": phase,
                    "total": int(sum(counts)),
                    "r_plus_sigma": post["r_best"] + post["sigma_pos"],
                    **r_sys_candidates(spec, nside),
                    "variance": float(np.mean(run.value)),
                }
            )
            log(f"{folder.name}: total {pts[-1]['total']}, r̂+σ {pts[-1]['r_plus_sigma']:.3e}")
    pts.sort(key=lambda p: (p["phase"], p["total"]))
    save_json(pts, out / "chain_points.json")

    choice = args.r_sys
    if args.reference_csv:
        import csv

        ref = list(csv.DictReader(open(args.reference_csv)))
        up = {
            int(r["total_patches"]): float(r["value"]) * 1e-3 for r in ref if r["panel"] == "upper"
        }
        low = {int(r["total_patches"]): float(r["value"]) for r in ref if r["panel"] == "lower"}
        common = [p for p in pts if p["total"] in up]
        d_up = [min(p["r_plus_sigma"], 5e-3) - up[p["total"]] for p in common]
        report = {"n_matched": len(common), "upper_max_abs_diff": float(np.max(np.abs(d_up)))}
        for key in R_SYS_KEYS:
            v = [
                (np.log10(max(p[key], 1e-12)) - np.log10(low[p["total"]]))
                for p in common
                if p["total"] in low
            ]
            report[f"{key}_rms_dlog10"] = float(np.sqrt(np.mean(np.square(v))))
            report[f"{key}_median_ratio"] = float(10 ** np.median(v))
        save_json(report, out / "chain_reference_check.json")
        log(f"reference check: {report}")
        if choice == "auto":
            choice = min(R_SYS_KEYS, key=lambda k: report[f"{k}_rms_dlog10"])
    elif choice == "auto":
        choice = "r_sys_ml_fine"

    x = np.array([p["total"] for p in pts])
    up = np.array([min(p["r_plus_sigma"], args.clip) for p in pts])
    low = np.array([p[choice] for p in pts])
    var = np.array([p["variance"] for p in pts])
    norm = Normalize(var.min(), var.max())
    cmap = plt.cm.viridis
    i_best = int(np.argmin([p["r_plus_sigma"] for p in pts]))
    plt.rcParams.update({"font.size": 18})
    fig, (ax1, ax2) = plt.subplots(
        2, 1, sharex=True, figsize=(9, 7.5), gridspec_kw={"height_ratios": [1, 1], "hspace": 0.08}
    )
    ax1.plot(x, up * 1e3, color="0.6", lw=1.2, zorder=1)
    ax1.scatter(x, up * 1e3, c=var, cmap=cmap, norm=norm, s=90, edgecolors="k", lw=0.6, zorder=2)
    ax1.scatter(
        [x[i_best]],
        [up[i_best] * 1e3],
        s=380,
        facecolors="none",
        edgecolors="red",
        lw=2.5,
        zorder=3,
    )
    ax1.set_ylabel("total $(\\hat r + \\sigma) \\times 10^{3}$")
    ax2.plot(x, low, color="0.6", lw=1.2, zorder=1)
    ax2.scatter(x, low, s=90, facecolors="none", edgecolors=cmap(norm(var)), lw=1.8, zorder=2)
    ax2.set_yscale("log")
    ax2.set_ylabel("systematic bias $\\hat r_{\\rm sys}$")
    ax2.set_xlabel("Total number of patches")
    # broken-axis marks between the panels
    ax1.spines["bottom"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax1.tick_params(bottom=False)
    kw = dict(
        marker=[(-1, -0.5), (1, 0.5)],
        markersize=12,
        linestyle="none",
        color="k",
        mec="k",
        mew=1,
        clip_on=False,
    )
    ax1.plot([0, 1], [0, 0], transform=ax1.transAxes, **kw)
    ax2.plot([0, 1], [1, 1], transform=ax2.transAxes, **kw)
    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [], [], marker="o", ls="none", color="k", ms=9, label="total $\\hat r + \\sigma(r)$"
        ),
        Line2D([], [], marker="o", ls="none", mfc="none", mec="k", ms=9, label="systematic bias"),
        Line2D(
            [],
            [],
            marker="o",
            ls="none",
            mfc="none",
            mec="red",
            mew=2,
            ms=12,
            label="optimum (min $\\hat r + \\sigma$)",
        ),
    ]
    ax2.legend(handles=handles, loc="upper right", fontsize=15)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=[ax1, ax2], pad=0.02)
    cb.set_label("${\\rm Var}(Q) + {\\rm Var}(U)$ [$\\mu{\\rm K}^2$]")
    fig.savefig(out / "variance_vs_residual_r_total.pdf", bbox_inches="tight")
    plt.close(fig)
    log(f"Fig. 7 written with lower panel {choice}")


# ---------------------------------------------------------------------------
# grid-select (kmeans-grid outputs)
# ---------------------------------------------------------------------------
def cmd_grid_select(args) -> None:
    import pyarrow.parquet as pq
    from furax_cs import get_mask

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "grid_select.json"
    summary = (
        json.loads(path.read_text()) if path.exists() else {}
    )  # restart: regions done are kept
    for region in args.regions:
        if region in summary:
            log(f"{region}: already in {path}, skipped")
            continue
        files = sorted(
            f
            for f in Path(args.grid_dir).glob(f"*{region}*/chunk_*.parquet")
            if ".tmp" not in f.name
        )
        rows = []
        for f in files:
            rows += pq.read_table(f).to_pylist()
        if not rows:
            log(f"{region}: no rows")
            continue
        if (
            args.r_points is not None
        ):  # r̂ and σ± recomputed from the stored spectra on [r_min, r_max]
            f_sky = float(np.mean(np.asarray(get_mask(region, args.nside))))
            grid = {"r_min": args.r_min, "r_max": args.r_max, "n_points": args.r_points}
            for n, r in enumerate(rows, start=1):
                post = residual_r_from(
                    {
                        "cl_total": np.asarray(r["cl_total"]),
                        "cl_stat": np.asarray(r["cl_stat"]),
                        "f_sky": f_sky,
                    },
                    args.nside,
                    grid,
                )
                r["r_best"], r["sigma_neg"], r["sigma_pos"] = (
                    post["r_best"],
                    post["sigma_neg"],
                    post["sigma_pos"],
                )
                r["likelihood_edge"] = post["edge"]
                if n % 2000 == 0 or n == len(rows):
                    log(f"{region}: r recomputed for {n}/{len(rows)} rows")
            log(
                f"{region}: {sum(r['likelihood_edge'] > 1e-2 for r in rows)} rows with likelihood > 1e-2 "
                f"at an edge of [{args.r_min}, {args.r_max}]"
            )
        elif args.fine:  # r̂ and σ on the grid with step 1e-6 (no ties between neighbours)
            for r in rows:
                r["r_best"], r["sigma_pos"], r["sigma_neg"] = (
                    r["fine_r_best"],
                    r["fine_sigma_pos"],
                    r["fine_sigma_neg"],
                )
        metric = np.array([r["r_best"] + r["sigma_pos"] for r in rows])
        quad = np.array([np.hypot(r["r_best"], r["sigma_pos"]) for r in rows])
        i, iq = int(np.argmin(metric)), int(np.argmin(quad))
        best = rows[i]
        summary[region] = {
            "n_rows": len(rows),
            "best": {
                k: best[k]
                for k in (
                    "bd",
                    "td",
                    "bs",
                    "bd_eff",
                    "td_eff",
                    "bs_eff",
                    "r_best",
                    "sigma_pos",
                    "sigma_neg",
                )
            },
            "best_quadrature": {
                k: rows[iq][k]
                for k in (
                    "bd",
                    "td",
                    "bs",
                    "bd_eff",
                    "td_eff",
                    "bs_eff",
                    "r_best",
                    "sigma_pos",
                    "sigma_neg",
                )
            },
        }
        log(
            f"{region}: {len(rows)} configurations, optimum BD{best['bd']} TD{best['td']} BS{best['bs']} "
            f"r̂ + σ = {metric[i]:.3e}"
        )
        # slices through the optimum: vary one parameter, the two others at the optimum
        slices = {}
        for p, key in (("beta_dust", "bd"), ("temp_dust", "td"), ("beta_pl", "bs")):
            others = [k for k in ("bd", "td", "bs") if k != key]
            sub = [r for r in rows if all(r[o] == best[o] for o in others)]
            sub.sort(key=lambda r: r[key])
            slices[p] = {
                "k": [r[f"{key}_eff"] for r in sub],
                "metric": [r["r_best"] + r["sigma_pos"] for r in sub],
                "r_best": [r["r_best"] for r in sub],
                "sigma_pos": [r["sigma_pos"] for r in sub],
            }
        summary[region]["slices"] = slices
        summary[region]["r_grid"] = (
            [args.r_min, args.r_max, args.r_points] if args.r_points is not None else "stored"
        )
        summary[region]["r_template"] = os.environ.get("FURAX_CS_R_TEMPLATE", "estimator")
        save_json(summary, path)
    if args.print_best:
        for region, s in summary.items():
            b = s["best"]
            print(f"{region} {b['bd']} {b['td']} {b['bs']}")


# ---------------------------------------------------------------------------
# cmb-transfer
# ---------------------------------------------------------------------------
def cmd_cmb_transfer(args) -> None:
    """B-power transfer of the masks and r̂ of B-mode-only CMB realisations alone.

    For each mask, the pseudo-spectrum of masked B-mode-only CMB maps divided by f_sky (the
    estimator of the paper) is compared with the input C_ell^BB, and r is estimated from each
    realisation with the likelihood of the paper (no residuals, no statistical noise term).
    """
    from furax_cs import get_mask

    out = Path(args.output)
    nside = args.nside
    ell, cl_r1, cl_lens = templates(nside)
    zones = {g: np.asarray(get_mask(g)).astype(bool) for g in REGIONS}
    masks = dict(zones)
    masks["GAL060_union"] = np.logical_or.reduce(list(zones.values()))
    summary = {}
    arrays = {"ell": ell}
    transfers = {
        name: get_transfer(m, name, nside, out, args.transfer_real, args.transfer_seed_offset)
        for name, m in masks.items()
    }
    for name, (t_r, t_lens) in transfers.items():
        arrays[f"{name}_T_r"], arrays[f"{name}_T_lens"] = t_r, t_lens
    for r_in in args.r_values:
        cl_in = r_in * cl_r1 + cl_lens
        ratios = {name: [] for name in masks}
        posts = {name: [] for name in masks}
        posts_t = {name: [] for name in masks}
        for j in range(args.n_real):
            cmb = b_only_cmb(nside, r_in, seed=args.cmb_seed_offset + j)
            for name, m in masks.items():
                f_sky = float(m.mean())
                cl = bb(mask_map(cmb, m), ell) / f_sky
                ratios[name].append(cl / cl_in)
                post = r_posterior(
                    cl,
                    np.zeros_like(cl),
                    f_sky,
                    nside,
                    r_min=-args.r_max,
                    r_max=args.r_max,
                    n_points=args.n_points,
                )
                posts[name].append((post["r_best"], post["sigma_neg"], post["sigma_pos"]))
                post = r_posterior(
                    cl,
                    np.zeros_like(cl),
                    f_sky,
                    nside,
                    r_min=-args.r_max,
                    r_max=args.r_max,
                    n_points=args.n_points,
                    transfer=transfers[name],
                )
                posts_t[name].append((post["r_best"], post["sigma_neg"], post["sigma_pos"]))
            if (j + 1) % 50 == 0:
                log(f"r_in = {r_in:g}: realisation {j + 1}/{args.n_real}")
        summary[f"{r_in:g}"] = {}
        for name in masks:
            t = np.mean(ratios[name], axis=0)
            r_hat, s_neg, s_pos = (np.array(c) for c in zip(*posts[name]))
            covered = (r_hat - s_neg <= r_in) & (r_in <= r_hat + s_pos)
            summary[f"{r_in:g}"][name] = {
                "f_sky": float(masks[name].mean()),
                "transfer_ell2_10": float(np.mean(t[:9])),
                "transfer_ell11_30": float(np.mean(t[9:29])),
                "transfer_ell31_129": float(np.mean(t[29:])),
                "mean_r_hat": float(r_hat.mean()),
                "bias": float(r_hat.mean() - r_in),
                "bias_error": float(r_hat.std(ddof=1) / np.sqrt(r_hat.size)),
                "mean_sigma_pos": float(s_pos.mean()),
                "coverage_68": float(covered.mean()),
            }
            rt, st_neg, st_pos = (np.array(c) for c in zip(*posts_t[name]))
            summary[f"{r_in:g}"][name]["with_transfer"] = summarise(
                rt, st_neg, st_pos, np.zeros_like(rt), r_in
            )
            arrays[f"r{r_in:g}_{name}_transfer"] = t
            arrays[f"r{r_in:g}_{name}_r_hat"] = r_hat
            arrays[f"r{r_in:g}_{name}_r_hat_with_transfer"] = rt
            wt = summary[f"{r_in:g}"][name]["with_transfer"]
            log(
                f"r_in = {r_in:g} {name} with transfer: r̂ bias {wt['mean_bias']:.2e} ± {wt['bias_error']:.1e}, "
                f"coverage {wt['coverage_68']:.2f}"
            )
            log(
                f"r_in = {r_in:g} {name}: transfer ell 2-10 {np.mean(t[:9]):.3f}, 11-30 {np.mean(t[9:29]):.3f}, "
                f"31-129 {np.mean(t[29:]):.3f}; r̂ bias {r_hat.mean() - r_in:.2e} ± {r_hat.std(ddof=1) / np.sqrt(r_hat.size):.1e}, "
                f"coverage {covered.mean():.2f}"
            )
    np.savez(out / "cmb_transfer.npz", **arrays)
    save_json(summary, out / "cmb_transfer.json")


# ---------------------------------------------------------------------------
# namaster-check
# ---------------------------------------------------------------------------
def cmd_namaster_check(args) -> None:
    from furax_cs.r_analysis.namaster_check import run_namaster_check

    run_namaster_check(args)


# ---------------------------------------------------------------------------
def cmd_plot_sweeps(args) -> None:
    """Fig. 8a-c: r̂ + σ(r) (solid) and sqrt(r̂² + σ²(r)) (dashed) along the 1D sweeps."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    mc = json.loads(resolve(args.metric_json).read_text())
    out = Path(args.output)
    colors = {"GAL020": "blue", "GAL040": "orange", "GAL060": "red"}
    symbol = {"beta_dust": r"K_{\beta_d}", "temp_dust": r"K_{T_d}", "beta_pl": r"K_{\beta_s}"}
    plt.rcParams.update({"font.size": args.font_size})
    for i, p in enumerate(PARAMS):
        fig, ax = plt.subplots(figsize=(6, 4.2))
        for reg in REGIONS:
            lin, quad = mc["linear"][reg][p], mc["quadrature"][reg][p]
            ax.plot(
                lin["k"], np.asarray(lin["metric"]) * 1e3, "-o", color=colors[reg], ms=4, lw=1.2
            )
            ax.plot(quad["k"], np.asarray(quad["metric"]) * 1e3, "--", color=colors[reg], lw=1.2)
            log(f"{p} {reg}: argmin linear {lin['best']}, quadrature {quad['best']}")
        handles = [
            Line2D(
                [],
                [],
                color=colors[reg],
                marker="o",
                ms=4,
                label=f"{REGION_LABEL[reg]} (input at {TABLE2[reg][i]})",
            )
            for reg in REGIONS
        ]
        handles += [
            Line2D([], [], color="k", ls="-", label=r"$\hat r + \sigma(r)$"),
            Line2D([], [], color="k", ls="--", label=r"$\sqrt{\hat r^2 + \sigma^2(r)}$"),
        ]
        ax.legend(handles=handles, loc=args.legend_loc, fontsize=args.font_size - 4)
        ax.set_xlabel(f"Number of Patches (${symbol[p]}$)")
        ax.set_ylabel(r"Selection metric [$10^{-3}$]")
        ax.grid(True, ls=":", alpha=0.6)
        fig.savefig(out / f"gridding_{p}.pdf", bbox_inches="tight")
        plt.close(fig)
    log(f"Fig. 8a-c written to {out}")


def cmd_plot_bench(args) -> None:
    """New Fig. 4: wall-clock time per fit and TNC/AdaTopK time ratio against the total
    number of patches, one point per noise realisation and the median per K."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bench = resolve(args.bench_dir)
    ks = sorted(int(d.name[1:]) for d in bench.glob("K*") if (d / "evaluation.json").exists())
    per = {m: {} for m in ("tnc", "adatopk")}
    ratios, hardware, table = {}, {}, []
    for k in ks:
        e = json.loads((bench / f"K{k}" / "evaluation.json").read_text())
        for m in per:
            rows = [r for r in e["methods"][m]["rows"] if isinstance(r.get("seed"), int)]
            per[m][k] = np.array([r["time"] for r in rows])
            hardware[m] = json.loads(rows[0]["hardware"])
            for r in rows:
                hw = json.loads(r["hardware"])
                table.append(
                    {
                        "total_patches": k,
                        **{f"patches_{p}": e["counts"][p] for p in PARAMS},
                        "method": m,
                        "seed": r["seed"],
                        "time_s": r["time"],
                        "neg2lnL": r["nll"],
                        "pg_max": r["pg_max"],
                        "n_at_bounds": int(r["n_at_lower"] + r["n_at_upper"]),
                        "iterations": r.get("nit", r.get("info_iter_num")),
                        "failed": r["failed"],
                        "slurm_cpus": hw.get("slurm_cpus"),
                        "device": hw.get("jax_device"),
                    }
                )
        ratios[k] = np.array([q["time_ratio_tnc_over_adatopk"] for q in e["pairs"]])
        log(
            f"K={k}: TNC median {np.median(per['tnc'][k]):.1f} s, AdaTopK median "
            f"{np.median(per['adatopk'][k]):.1f} s, ratio median {np.median(ratios[k]):.0f} "
            f"({ratios[k].min():.0f}-{ratios[k].max():.0f}), n = {len(per['tnc'][k])}"
        )
    import csv

    with open(Path(args.output) / "runtime_comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    log(f"wrote runtime_comparison.csv ({len(table)} fits)")
    label = {
        "tnc": f"FGBuster TNC ({hardware['tnc'].get('slurm_cpus', '?')} CPU cores)",
        "adatopk": f"FURAX AdaTopK (1 {hardware['adatopk'].get('jax_device', 'GPU').split(' ')[1]} GPU)",
    }
    color = {"tnc": "tab:blue", "adatopk": "tab:green"}
    plt.rcParams.update({"font.size": args.font_size})
    fig, (ax1, ax2) = plt.subplots(
        2, 1, sharex=True, figsize=(6.4, 6.0), gridspec_kw={"height_ratios": [2, 1], "hspace": 0.08}
    )
    for m in per:
        for k in ks:
            ax1.scatter(
                np.full(per[m][k].size, k), per[m][k], s=12, color=color[m], alpha=0.4, lw=0
            )
        ax1.plot(ks, [np.median(per[m][k]) for k in ks], "-o", color=color[m], ms=5, label=label[m])
    for k in ks:
        ax2.scatter(np.full(ratios[k].size, k), ratios[k], s=12, color="k", alpha=0.4, lw=0)
    ax2.plot(ks, [np.median(ratios[k]) for k in ks], "-o", color="k", ms=5)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_ylabel("Time per fit [s]")
    ax1.legend(fontsize=args.font_size - 2)
    ax2.set_ylabel("TNC / AdaTopK")
    ax2.set_xlabel("Total number of patches")
    ax2.set_xticks(ks)
    ax2.set_xticklabels(
        [f"{k:,}" for k in ks], rotation=30, ha="right"
    )  # 3,000 and 5,000 overlap flat
    ax2.minorticks_off()
    for ax in (ax1, ax2):
        ax.grid(True, which="major", ls=":", alpha=0.6)
    fig.align_ylabels([ax1, ax2])
    fig.savefig(Path(args.output) / "runtime_comparison.pdf", bbox_inches="tight")
    plt.close(fig)
    log(f"Fig. 4 written to {args.output}")


def _intervals(ax, r_hat, s_neg, s_pos, r_in: float, title: str) -> None:
    """One horizontal 68% interval per realisation, sorted by r̂; green if it contains r_in."""
    order = np.argsort(r_hat)
    lo, hi, rh = (r_hat - s_neg)[order], (r_hat + s_pos)[order], r_hat[order]
    cover = (lo <= r_in) & (r_in <= hi)
    y = np.arange(rh.size)
    ax.hlines(y[cover], lo[cover], hi[cover], color="tab:green", lw=1)
    ax.hlines(y[~cover], lo[~cover], hi[~cover], color="tab:red", lw=1)
    ax.plot(rh, y, "k.", ms=2)
    ax.axvline(r_in, color="k", ls=":")
    ax.set_title(
        f"{title}\nmean bias {rh.mean() - r_in:+.1e}, coverage {cover.mean():.2f}", fontsize=12
    )
    ax.set_yticks([])


def cmd_plot_tests(args) -> None:
    """Figures of the coverage (R2-1) and CMB-retained (R1-M3) tests, from their outputs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.output)
    pct = r"\%" if plt.rcParams["text.usetex"] else "%"  # % starts a comment in LaTeX
    est_label = {
        "fsky": r"$f_{\rm sky}$ (paper)",
        "transfer": r"$f_{\rm sky}$ + mask transfer",
        "namaster": "NaMaster",
    }
    cov_dir, ret_dir = resolve(args.coverage_dir), resolve(args.cmb_retained_dir)
    configs = {"kmeans_c1d1s1": "Table 2 (K-means)", "multires_c1d1s1": "multi-resolution"}
    cov = {c: dict(np.load(cov_dir / f"coverage_{c}.npz")) for c in configs}
    r_vals = (0.0, 3e-3)

    # 1. coverage: one interval per test realisation
    fig, axes = plt.subplots(4, 3, figsize=(13, 16))
    for i, (c, r_in) in enumerate([(c, r) for c in configs for r in r_vals]):
        for j, e in enumerate(est_label):
            d = cov[c]
            k = f"r{r_in:g}_{e}"
            _intervals(
                axes[i, j],
                d[f"{k}_r_hat"],
                d[f"{k}_sigma_neg"],
                d[f"{k}_sigma_pos"],
                r_in,
                f"{configs[c]}, r = {r_in:g}, {est_label[e]}",
            )
    for ax in axes[-1]:
        ax.set_xlabel("r")
    fig.suptitle(
        f"R2-1: 68{pct} intervals of 100 test realisations (noise seeds 40-139, independent CMB)"
    )
    fig.tight_layout()
    fig.savefig(out / "coverage_intervals.pdf")
    plt.close(fig)

    # 2. coverage: multi-resolution minus Table 2, same noise seed and CMB per realisation
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    for j, e in enumerate(est_label):
        ax = axes[j]
        for r_in, col in zip(r_vals, ("0.5", "tab:blue")):
            k = f"r{r_in:g}_{e}_r_hat"
            a, b = ({int(n): v for n, v in zip(cov[c]["test_seeds"], cov[c][k])} for c in configs)
            common = sorted(set(a) & set(b))  # pair by noise seed (the CMB seed follows it)
            diff = np.array([b[n] - a[n] for n in common])
            ax.hist(
                diff, bins=25, color=col, alpha=0.6, label=f"r = {r_in:g}: mean {diff.mean():+.1e}"
            )
            ax.axvline(diff.mean(), color=col, ls="--")
        ax.axvline(0, color="k", lw=0.8)
        ax.set(xlabel=r"$\hat r$(multi-res) $-$ $\hat r$(Table 2)", title=est_label[e])
        ax.legend(fontsize=8)
    ax = axes[3]
    ell, cl_r1, cl_lens = templates(args.nside)
    for c, col in zip(configs, ("tab:orange", "tab:purple")):
        ax.loglog(
            cov[c]["ell"], cov[c]["cl_stat_model"], color=col, label=f"stat. model, {configs[c]}"
        )
        ax.loglog(
            cov[c]["ell"],
            np.abs(cov[c]["cl_syst"]),
            color=col,
            ls=":",
            label=f"abs. syst., {configs[c]}",
        )
    ax.loglog(ell, 3e-3 * cl_r1, color="k", ls="--", label=r"$3\times10^{-3}\,C_\ell^{r=1}$")
    ax.loglog(ell, cl_lens, color="0.5", label="lensing")
    ax.set(
        xlabel=r"$\ell$",
        ylabel=r"$C_\ell^{BB}$ [$\mu$K$^2$]",
        title="spectra of the two configurations",
    )
    ax.legend(fontsize=7)
    fig.suptitle(
        "R2-1: paired difference between the configurations (same noise seed and CMB realisation)"
    )
    fig.tight_layout()
    fig.savefig(out / "coverage_paired.pdf")
    plt.close(fig)

    # 3. CMB retained: patch counts selected with a CMB in the maps
    summary = json.loads((ret_dir / "cmb_retained.json").read_text())
    ref = summary["reference_selection"]
    fig, axes = plt.subplots(3, 3, figsize=(16, 11))
    for i, g in enumerate(REGIONS):
        for j, p in enumerate(PARAMS):
            ax = axes[i, j]
            picks = {
                r: summary["r_values"][r][args.estimator]["picks"][g][p] for r in ("0", "0.003")
            }
            values = sorted(set(picks["0"]) | set(picks["0.003"]) | {ref[g][p]})
            x = np.arange(len(values))
            for off, (r, col) in zip((-0.2, 0.2), zip(picks, ("0.5", "tab:blue"))):
                n = [picks[r].count(v) for v in values]
                ax.bar(x + off, n, width=0.4, color=col, label=f"r = {r}")
            ax.set_xticks(x)
            ax.set_xticklabels([str(v) for v in values], rotation=60, fontsize=7)
            k = values.index(ref[g][p])
            ax.get_xticklabels()[k].set_color("tab:red")
            ax.get_xticklabels()[k].set_fontweight("bold")
            ax.set_title(
                f"{REGION_LABEL[g]} ({g}), {p.replace('_', ' ')}: without CMB {ref[g][p]} (red)",
                fontsize=12,
            )
            if j == 0:
                ax.set_ylabel(f"realisations (of {summary['n_cmb']})")
    axes[0, 0].legend()
    fig.suptitle(
        f"R1-M3: patch count selected per region with a CMB realisation in the maps "
        f"({est_label[args.estimator]} estimator)"
    )
    fig.tight_layout()
    fig.savefig(out / "cmb_retained_picks.pdf")
    plt.close(fig)

    # 4. CMB retained: r of the combined map at the configuration selected in each realisation
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for i, r_in in enumerate(r_vals):
        for j, e in enumerate(est_label):
            d = np.load(ret_dir / f"cmb_retained_r{r_in:g}_{e}.npz")
            _intervals(
                axes[i, j],
                d["r_hat"],
                d["sigma_neg"],
                d["sigma_pos"],
                r_in,
                f"r = {r_in:g}, {est_label[e]}",
            )
    for ax in axes[-1]:
        ax.set_xlabel("r")
    fig.suptitle(
        f"R1-M3: combined-map 68{pct} intervals at the configuration selected with the CMB in the maps"
    )
    fig.tight_layout()
    fig.savefig(out / "cmb_retained_r.pdf")
    plt.close(fig)
    log(
        f"wrote coverage_intervals.pdf, coverage_paired.pdf, cmb_retained_picks.pdf, cmb_retained_r.pdf to {out}"
    )


def add_estimator_args(p) -> None:
    """Estimators of the likelihood on r when the CMB B modes are kept in the maps."""
    p.add_argument(
        "--estimators",
        nargs="+",
        default=["fsky", "transfer", "namaster"],
        choices=["fsky", "transfer", "namaster"],
        help="fsky: likelihood of the paper; transfer: with the mean B-power transfer of "
        "the mask in the CMB templates; namaster: NaMaster bandpowers.",
    )
    p.add_argument("--transfer-real", type=int, default=500)
    p.add_argument("--transfer-seed-offset", type=int, default=900000)
    # 20-multipole bands, 2 deg C2 apodisation, no purification: unbiased and stable lowest
    # bandpowers for B-mode-only CMB realisations on the region masks (debug scan, 50 realisations)
    p.add_argument("--nlb", type=int, default=20)
    p.add_argument("--aposize", type=float, default=2.0)
    p.add_argument("--apotype", default="C2")
    p.add_argument("--purify-b", action=argparse.BooleanOptionalAction, default=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-n", "--nside", type=int, default=64)
    parser.add_argument("-o", "--output", type=str, required=True)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check-cmb-r")
    p.add_argument("--run-folder", default="hf:raw/d0s0_r3e-3/paper/kmeans_cr4d0s0_BD1_TD1_BS1_ALL")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--r-min", type=float, default=0.0)
    p.add_argument("--r-max", type=float, default=6e-3)
    p.add_argument("--r-step", type=float, default=2.5e-4)

    p = sub.add_parser("coverage")
    p.add_argument("--label", required=True)
    p.add_argument("--run-dirs", nargs="+", required=True)
    p.add_argument("--model-seeds", type=int, nargs=2, default=[0, 40])
    p.add_argument("--test-seeds", type=int, nargs=2, default=[40, 140])
    p.add_argument("--r-values", type=float, nargs="+", default=[0.0, 3e-3])
    p.add_argument("--cmb-seed-offset", type=int, default=100000)
    p.add_argument("--r-max", type=float, default=0.015)
    p.add_argument("--n-points", type=int, default=30001)
    p.add_argument("-i", "--instrument", default="LiteBIRD")
    p.add_argument("--linear-solver", default="block", choices=["cg", "block"])
    p.add_argument("--syst-solver", default="optax_lbfgs")
    p.add_argument("--syst-max-iter", type=int, default=2000)
    add_estimator_args(p)

    sweeps_default = ["BDXXX_TD500_BS500", "BD10000_TDXXX_BS500", "BD10000_TD500_BSXXX"]
    for name in ("metric-compare", "cmb-retained"):
        p = sub.add_parser(name)
        p.add_argument("--sweep-root", default="hf:raw/c1d1s1/sweeps")
        p.add_argument("--sweeps", nargs="+", default=sweeps_default)
        p.add_argument("--regions", nargs="+", default=list(REGIONS))
        if name == "metric-compare":
            p.add_argument(
                "--fine-points",
                type=int,
                default=10001,
                help="Also select on a grid of this many points over the same r range.",
            )
            p.add_argument(
                "--combine-dirs",
                nargs="+",
                default=["hf:raw/c1d1s1/best", "hf:raw/c1d1s1/sweeps"],
                help="Run folders searched for the selected configurations.",
            )
            p.add_argument("--multires-dir", default="hf:raw/c1d1s1/multires")
        if name == "cmb-retained":
            p.add_argument("--best-dir", default="hf:raw/c1d1s1/best")
            p.add_argument("--r-values", type=float, nargs="+", default=[0.0, 3e-3])
            p.add_argument("--n-cmb", type=int, default=100)
            p.add_argument("--cmb-seed-offset", type=int, default=200000)
            p.add_argument("--r-grid", type=float, nargs=2, default=[-0.01, 0.015])
            p.add_argument("--n-points", type=int, default=25001)
            add_estimator_args(p)

    p = sub.add_parser("plot-chain")
    p.add_argument("--sweep-root", default="hf:raw/c1d1s1/sweeps")
    p.add_argument("--region", default="GAL060")
    p.add_argument("--reference-csv", default=None)
    p.add_argument(
        "--r-sys",
        default="auto",
        choices=[
            "auto",
            "r_sys_fisher_stat",
            "r_sys_fisher_lens",
            "r_sys_lsq",
            "r_sys_ratio",
            "r_sys_ml_fine",
            "r_sys_ml_fine_nostat",
        ],
    )
    p.add_argument("--clip", type=float, default=5e-3)
    p.add_argument(
        "--grid-dir",
        default=None,
        help="Chain through the rows of kmeans-grid outputs instead of the sweep folders: "
        "K_bd up at (TD0, BS0), K_Td up to TD1 at K_bd max, then K_bs up at (K_bd max, TD1).",
    )
    p.add_argument(
        "--grid-chain", type=int, nargs=3, default=[400, 400, 3600], metavar=("TD0", "BS0", "TD1")
    )
    p.add_argument("--r-points", type=int, default=10001)
    p.add_argument("--r-min", type=float, default=-0.02)
    p.add_argument("--r-max", type=float, default=0.08)

    p = sub.add_parser("grid-select")
    p.add_argument("--grid-dir", required=True)
    p.add_argument("--regions", nargs="+", default=list(REGIONS))
    p.add_argument("--print-best", action="store_true")
    p.add_argument("--fine", action="store_true", help="Select on the r grid with step 1e-6.")
    p.add_argument(
        "--r-points",
        type=int,
        default=None,
        help="Recompute r̂ and σ± of every row from its stored spectra on this many points "
        "of [--r-min, --r-max] (template from FURAX_CS_R_TEMPLATE) before selecting.",
    )
    p.add_argument("--r-min", type=float, default=-0.02)
    p.add_argument("--r-max", type=float, default=0.08)

    p = sub.add_parser("cmb-transfer")
    p.add_argument("--r-values", type=float, nargs="+", default=[0.0, 3e-3])
    p.add_argument("--n-real", type=int, default=200)
    p.add_argument("--cmb-seed-offset", type=int, default=300000)
    p.add_argument("--r-max", type=float, default=0.015)
    p.add_argument("--n-points", type=int, default=30001)
    p.add_argument("--transfer-real", type=int, default=500)
    p.add_argument("--transfer-seed-offset", type=int, default=900000)

    p = sub.add_parser("namaster-check")
    p.add_argument("--sweep-root", default="hf:raw/c1d1s1/sweeps")
    p.add_argument("--sweeps", nargs="+", default=sweeps_default)
    p.add_argument("--regions", nargs="+", default=list(REGIONS))
    p.add_argument(
        "--extra-dirs", nargs="*", default=["hf:raw/c1d1s1/best", "hf:raw/c1d1s1/multires"]
    )
    p.add_argument("--nlb", type=int, default=20)
    p.add_argument("--aposize", type=float, default=2.0)
    p.add_argument("--apotype", default="C2")
    p.add_argument("--purify-b", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--max-configs", type=int, default=None)

    p = sub.add_parser("injection-check")
    p.add_argument("--r-values", type=float, nargs="+", default=[3e-3, 4e-3])
    p.add_argument("--n-seeds", type=int, default=100)
    p.add_argument("--snap-dir", default="RESULTS/REVISION/TENSOR_TO_SCALAR_CR3/SNAP")
    p.add_argument("--r-min", type=float, default=-5e-3)
    p.add_argument("--r-max", type=float, default=0.012)
    p.add_argument("--n-points", type=int, default=3401)

    p = sub.add_parser("plot-tests")
    p.add_argument("--coverage-dir", default="RESULTS/REVISION/COVERAGE_C1D1S1/ANALYSIS")
    p.add_argument("--cmb-retained-dir", default="RESULTS/REVISION/CMB_RETAINED")
    p.add_argument("--estimator", default="fsky", help="estimator of the patch-count figure")

    p = sub.add_parser("plot-sweeps")
    p.add_argument("--metric-json", default="RESULTS/REVISION/METRIC_COMPARE/metric_compare.json")
    p.add_argument("--font-size", type=int, default=16)
    p.add_argument("--legend-loc", default="best")

    p = sub.add_parser("plot-bench")
    p.add_argument("--bench-dir", default="RESULTS/REVISION/BENCH_TNC_ADATOPK")
    p.add_argument("--font-size", type=int, default=12)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    log(f"revision-analysis {args.cmd}: {' '.join(sys.argv[1:])}")
    {
        "check-cmb-r": cmd_check_cmb_r,
        "injection-check": cmd_injection_check,
        "coverage": cmd_coverage,
        "metric-compare": cmd_metric_compare,
        "cmb-retained": cmd_cmb_retained,
        "plot-chain": cmd_plot_chain,
        "grid-select": cmd_grid_select,
        "namaster-check": cmd_namaster_check,
        "cmb-transfer": cmd_cmb_transfer,
        "plot-sweeps": cmd_plot_sweeps,
        "plot-bench": cmd_plot_bench,
        "plot-tests": cmd_plot_tests,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
