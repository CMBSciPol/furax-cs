#!/usr/bin/env python3
"""FGBuster TNC (CPU) against FURAX AdaTopK (GPU) on the same problem (Referee 2, comment 5).

Both minimisers receive the same data (sky, mask, noise seed), the same K-means patches, the
same start point and the same bounds. Settings follow notebooks/tnc_vs_adatopk/common.py,
with the production AdaTopK objective of kmeans-model (plain negative log-likelihood).

  prepare   K-means patches of one K and noisy data of the seeds, written once to disk so that
            the CPU (TNC) and GPU (AdaTopK) jobs read identical inputs.
  fit       one fit: --method tnc|adatopk, --total-patches K, --seed s (or --syst for the
            noise-free fit of the foreground-only maps with N = 1). Writes one npz.
  evaluate  for one K, both methods: -2 ln L of every final point with one common furax
            function (block solve) and with FGBuster's own function, the projected-gradient
            norm (KKT residual), parameters at bounds, failure flags, timings, and the
            statistical and systematic residual spectra and r of each method.

Patches: K-means on the mask with 50% of K for beta_d, 30% for T_d and 20% for beta_s
(scripts/bench_clusters.py). A TNC fit cannot resume mid-run (scipy TNC keeps no restorable
state), so every fit is its own job; its iterations are logged and its iterate is saved
regularly for diagnostics.
"""

from __future__ import annotations

import os

if "--xla_gpu_deterministic_ops" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (
        os.environ.get("XLA_FLAGS", "") + " --xla_gpu_deterministic_ops=true"
    ).strip()
os.environ.setdefault("EQX_ON_ERROR", "nan")

import argparse
import json
import platform
import time
from functools import partial
from pathlib import Path

import healpy as hp
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from furax import HomothetyOperator  # noqa: E402
from furax.obs import negative_log_likelihood, sky_signal  # noqa: E402
from furax.obs.operators import NoiseDiagonalOperator  # noqa: E402
from furax.obs.stokes import Stokes  # noqa: E402
from furax_cs import (  # noqa: E402
    generate_noise_operator,
    get_instrument,
    get_mask,
    kmeans_clusters,
    load_cmb_map,
    load_fg_map,
    load_from_cache,
    minimize,
)
from furax_cs.linear_solver import linear_solver_config  # noqa: E402

PARAMS = ("beta_dust", "temp_dust", "beta_pl")
DUST_NU0, SYNC_NU0 = 160.0, 20.0
START = {"beta_dust": 1.54, "temp_dust": 20.0, "beta_pl": -3.0}
LOWER = {"beta_dust": 0.5, "temp_dust": 10.0, "beta_pl": -7.0}
UPPER = {"beta_dust": 3.0, "temp_dust": 40.0, "beta_pl": -0.5}
TOL = 1e-18
TNC_SUCCESS = {0, 1, 2}  # scipy TNC: local minimum, f converged, x converged

NLL = partial(
    negative_log_likelihood, dust_nu0=DUST_NU0, synchrotron_nu0=SYNC_NU0, analytical_gradient=True
)
NLL_EVAL = partial(
    negative_log_likelihood, dust_nu0=DUST_NU0, synchrotron_nu0=SYNC_NU0, analytical_gradient=False
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def hardware() -> dict:
    return {
        "host": platform.node(),
        "n_cpu": os.cpu_count(),
        "slurm_cpus": os.environ.get("SLURM_CPUS_PER_TASK"),
        "jax_backend": jax.default_backend(),
        "jax_device": str(jax.devices()[0].device_kind),
    }


# ---------------------------------------------------------------------------
# Problem
# ---------------------------------------------------------------------------
def split_patches(k: int) -> dict[str, int]:
    n_bd = max(1, int(k * 0.5))
    n_td = max(1, int(k * 0.3))
    return {"beta_dust": n_bd, "temp_dust": n_td, "beta_pl": max(1, k - n_bd - n_td)}


def prepare(args) -> dict:
    nside = args.nside
    instrument = get_instrument(args.instrument)
    _, freq_maps = load_from_cache(nside, instrument_name=args.instrument, sky=args.tag)
    _, fg_maps = load_fg_map(nside, instrument_name=args.instrument, sky=args.tag)
    cmb_map = np.asarray(load_cmb_map(nside, sky=args.tag), dtype=np.float64)
    mask = get_mask(args.mask)
    (indices,) = np.where(np.asarray(mask) == 1)
    counts = split_patches(args.total_patches)
    patch_file = Path(args.output) / f"K{args.total_patches}" / "patches.npz"
    if not patch_file.exists():
        raise FileNotFoundError(f"{patch_file} missing: run the prepare action first")
    with np.load(patch_file) as z:
        patches = {p: np.asarray(z[p], dtype=np.int64) for p in PARAMS}
    freq_maps, fg_maps = np.asarray(freq_maps, np.float64), np.asarray(fg_maps, np.float64)
    return {
        "data_dir": Path(args.output) / "data",
        "nside": nside,
        "instrument": instrument,
        "nu": np.asarray(instrument.frequency),
        "mask": mask,
        "indices": indices,
        "npix": hp.nside2npix(nside),
        "counts": counts,
        "patches": patches,
        "d": Stokes.from_stokes(freq_maps[:, 1, indices], freq_maps[:, 2, indices]),
        "d_fg": Stokes.from_stokes(fg_maps[:, 1, indices], fg_maps[:, 2, indices]),
        "cmb": np.stack([cmb_map[1, indices], cmb_map[2, indices]]),
    }


def noisy(sky: dict, seed: int):
    """Noisy data of one seed, read from the file written by the prepare action."""
    with np.load(sky["data_dir"] / f"seed{seed}.npz") as z:
        d = Stokes.from_stokes(jnp.asarray(z["d_q"]), jnp.asarray(z["d_u"]))
        small_n = Stokes.from_stokes(jnp.asarray(z["n_q"]), jnp.asarray(z["n_u"]))
    return d, NoiseDiagonalOperator(small_n, in_structure=d.structure)


def cmd_prepare(args) -> None:
    """K-means patches of K and noisy data of the seeds (generate_noise_operator, PRNGKey(seed))."""
    mask = get_mask(args.mask)
    (indices,) = np.where(np.asarray(mask) == 1)
    base = Path(args.output) / f"K{args.total_patches}"
    base.mkdir(parents=True, exist_ok=True)
    if not (base / "patches.npz").exists():
        regions = {f"{p}_patches": c for p, c in split_patches(args.total_patches).items()}
        clusters = kmeans_clusters(jax.random.key(0), mask, jnp.asarray(indices), regions, regions)
        np.savez(
            base / "patches.tmp.npz", **{p: np.asarray(clusters[f"{p}_patches"]) for p in PARAMS}
        )
        os.replace(base / "patches.tmp.npz", base / "patches.npz")
        log(f"wrote {base / 'patches.npz'}")
    data_dir = Path(args.output) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    instrument = get_instrument(args.instrument)
    _, freq_maps = load_from_cache(args.nside, instrument_name=args.instrument, sky=args.tag)
    freq_maps = np.asarray(freq_maps, np.float64)
    d0 = Stokes.from_stokes(freq_maps[:, 1, indices], freq_maps[:, 2, indices])
    for s in args.seeds:
        f = data_dir / f"seed{s}.npz"
        if f.exists():
            continue
        d, _, small_n = generate_noise_operator(
            jax.random.PRNGKey(s), 1.0, jnp.asarray(indices), args.nside, d0, instrument
        )
        np.savez(
            data_dir / f"seed{s}.tmp.npz",
            d_q=np.asarray(d.q),
            d_u=np.asarray(d.u),
            n_q=np.asarray(small_n.q),
            n_u=np.asarray(small_n.u),
        )
        os.replace(data_dir / f"seed{s}.tmp.npz", f)
        log(f"wrote {f}")


def data_for(sky: dict, seed: int | None):
    if seed is None:
        return sky["d_fg"], HomothetyOperator(1.0, in_structure=sky["d_fg"].structure)
    return noisy(sky, seed)


def patch_indices(sky: dict) -> dict:
    return {f"{p}_patches": jnp.asarray(sky["patches"][p]) for p in PARAMS}


def box(counts: dict):
    full = lambda v, c: jnp.full((c,), v)  # noqa: E731
    return (
        {p: full(START[p], counts[p]) for p in PARAMS},
        {p: full(LOWER[p], counts[p]) for p in PARAMS},
        {p: full(UPPER[p], counts[p]) for p in PARAMS},
    )


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------
def make_adatopk(sky: dict, args):
    """Jitted AdaTopK fit of (d, N); compiled once per data structure and reused across seeds."""
    init, lower, upper = box(sky["counts"])
    nu = jnp.asarray(sky["nu"])
    pidx = patch_indices(sky)

    def fit(d, N):
        params, state = minimize(
            fn=NLL,
            init_params=init,
            solver_name="ADABK0",
            max_iter=args.adatopk_max_iter,
            atol=TOL,
            rtol=TOL,
            lower_bound=lower,
            upper_bound=upper,
            precondition=False,
            options={"cooldown": 50},
            progress=False,
            nu=nu,
            N=N,
            d=d,
            patch_indices=pidx,
        )
        info = {
            k: getattr(state, k)
            for k in (
                "iter_num",
                "kkt",
                "exhausted",
                "n_evals",
                "n_ls_fail",
                "n_restart",
                "n_safeguard",
            )
            if hasattr(state, k)
        }
        return params, info

    return jax.jit(fit)


def fit_adatopk(fit, compiled: dict, sky: dict, seed: int | None, args) -> dict:
    d, N = data_for(sky, seed)
    key = "syst" if seed is None else "noisy"
    compile_time = 0.0
    if key not in compiled:
        t0 = time.perf_counter()
        compiled[key] = fit.lower(d, N).compile()
        compile_time = time.perf_counter() - t0
    jax.block_until_ready(d)
    t0 = time.perf_counter()
    params, info = jax.block_until_ready(compiled[key](d, N))
    fit_time = time.perf_counter() - t0
    info = {k: np.asarray(v).item() for k, v in info.items()}
    failed = (
        not all(np.all(np.isfinite(np.asarray(params[p]))) for p in PARAMS)
        or info.get("iter_num", 0) >= args.adatopk_max_iter
    )
    log(
        f"AdaTopK K={args.total_patches} seed={seed}: {fit_time:.1f} s (compile {compile_time:.1f} s), {info}"
    )
    return {
        "params": {p: np.asarray(params[p]) for p in PARAMS},
        "time": fit_time,
        "compile_time": compile_time,
        "failed": bool(failed),
        "termination": json.dumps(info),
        **{f"info_{k}": v for k, v in info.items()},
    }


def _fgbuster_inputs(sky: dict, d: Stokes, uniform: bool):
    from fgbuster import CMB, Dust, Synchrotron
    from furax._instruments.sky import FGBusterInstrument

    n_freq = sky["nu"].size
    data = np.full((n_freq, 2, sky["npix"]), hp.UNSEEN)
    data[:, 0, sky["indices"]] = np.asarray(d.q)
    data[:, 1, sky["indices"]] = np.asarray(d.u)
    ids = []
    for p in PARAMS:  # masked pixels take the largest index (fgbuster_model.py)
        full = np.full(sky["npix"], int(np.max(sky["patches"][p])), dtype=np.int64)
        full[sky["indices"]] = sky["patches"][p]
        ids.append(full)
    inst = sky["instrument"]
    if uniform:
        ones = np.ones_like(np.asarray(inst.depth_p, dtype=np.float64))
        inst = FGBusterInstrument(np.asarray(inst.frequency), ones, ones)
    comps = [CMB(), Dust(DUST_NU0), Synchrotron(SYNC_NU0)]
    comps[1]._set_default_of_free_symbols(beta_d=START["beta_dust"], temp=START["temp_dust"])
    comps[2]._set_default_of_free_symbols(beta_pl=START["beta_pl"])
    return comps, inst, data, ids


def fit_tnc(sky: dict, seed: int | None, args, ckpt: Path) -> dict:
    from fgbuster import adaptive_comp_sep

    d, _ = data_for(sky, seed)
    comps, inst, data, ids = _fgbuster_inputs(sky, d, uniform=seed is None)
    n_params = sum(sky["counts"].values())
    maxfun = max(20000, args.tnc_maxfun_factor * n_params)
    state = {"nit": 0, "t0": time.perf_counter(), "last_log": 0.0, "last_ckpt": 0.0}

    def callback(xk):
        state["nit"] += 1
        now = time.perf_counter() - state["t0"]
        if now - state["last_log"] > args.log_every:
            log(f"TNC K={args.total_patches} seed={seed}: iteration {state['nit']}, {now:.0f} s")
            state["last_log"] = now
        if now - state["last_ckpt"] > args.checkpoint_every:
            np.save(ckpt, np.asarray(xk))
            state["last_ckpt"] = now

    options = {"disp": False, "gtol": TOL, "eps": TOL, "maxfun": maxfun, "ftol": TOL, "xtol": TOL}
    t0 = time.perf_counter()
    res = adaptive_comp_sep(
        comps,
        inst,
        data,
        ids,
        bounds=[(LOWER[p], UPPER[p]) for p in PARAMS],
        options=options,
        method="TNC",
        tol=TOL,
        callback=callback,
    )
    fit_time = time.perf_counter() - t0
    status = int(getattr(res, "status", -99))
    params = {p: np.asarray(x, dtype=np.float64) for p, x in zip(PARAMS, res.x)}
    failed = status not in TNC_SUCCESS or not all(np.all(np.isfinite(v)) for v in params.values())
    log(
        f"TNC K={args.total_patches} seed={seed}: {fit_time:.1f} s, nit={getattr(res, 'nit', -1)}, "
        f"nfev={getattr(res, 'nfev', -1)}, status={status} ({getattr(res, 'message', '')})"
    )
    return {
        "params": params,
        "time": fit_time,
        "failed": bool(failed),
        "status": status,
        "termination": str(getattr(res, "message", "")),
        "nit": int(getattr(res, "nit", -1)),
        "nfev": int(getattr(res, "nfev", -1)),
        "fun_own": float(res.fun),
        "maxfun": maxfun,
    }


def cmd_fit(args) -> None:
    """Fits of the requested seeds (and of the noise-free maps with --syst), skipping finished ones."""
    sky = prepare(args)
    jobs = [None] if args.syst else []
    jobs += [] if args.syst and not args.seeds_given else list(args.seeds)
    fit, compiled = None, {}
    with linear_solver_config(args.linear_solver):
        for seed in jobs:
            tag = "syst" if seed is None else f"seed{seed}"
            out = Path(args.output) / f"K{args.total_patches}" / args.method / f"{tag}.npz"
            if out.exists():
                log(f"skip {out} (done)")
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            if args.method == "tnc":
                res = fit_tnc(sky, seed, args, out.with_suffix(".x_checkpoint.npy"))
            else:
                fit = fit or make_adatopk(sky, args)
                res = fit_adatopk(fit, compiled, sky, seed, args)
            d, _ = data_for(sky, seed)
            params = res.pop("params")
            tmp = out.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                **{f"param_{p}": v for p, v in params.items()},
                **{k: np.asarray(v) for k, v in res.items()},
                data_checksum=float(
                    np.sum(np.abs(np.asarray(d.q))) + np.sum(np.abs(np.asarray(d.u)))
                ),
                counts=json.dumps(sky["counts"]),
                hardware=json.dumps(hardware()),
            )
            os.replace(tmp, out)
            log(f"wrote {out}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def make_furax_eval(sky: dict):
    nu = jnp.asarray(sky["nu"])
    pidx = patch_indices(sky)
    _, lower, upper = box(sky["counts"])

    @jax.jit
    def evaluate(params, d, N):
        value, grad = jax.value_and_grad(
            lambda q: NLL_EVAL(q, nu=nu, N=N, d=d, patch_indices=pidx)
        )(params)
        at_lo = {p: params[p] <= lower[p] + 1e-7 * (jnp.abs(lower[p]) + 1.0) for p in PARAMS}
        at_up = {p: params[p] >= upper[p] - 1e-7 * (jnp.abs(upper[p]) + 1.0) for p in PARAMS}
        pg = jnp.concatenate(
            [
                jnp.where(
                    at_lo[p],
                    jnp.minimum(grad[p], 0.0),
                    jnp.where(at_up[p], jnp.maximum(grad[p], 0.0), grad[p]),
                )
                for p in PARAMS
            ]
        )
        cmb = sky_signal(
            params, nu=nu, d=d, N=N, dust_nu0=DUST_NU0, synchrotron_nu0=SYNC_NU0, patch_indices=pidx
        )["cmb"]
        return {
            "nll": value,
            "pg_norm": jnp.linalg.norm(pg),
            "pg_max": jnp.max(jnp.abs(pg)),
            "n_at_lower": sum(jnp.sum(at_lo[p]) for p in PARAMS),
            "n_at_upper": sum(jnp.sum(at_up[p]) for p in PARAMS),
            "cmb": jnp.stack([cmb.q, cmb.u]),
        }

    return evaluate


def cmd_evaluate(args) -> None:
    from furax_cs.r_analysis.revision import Run, group_spectra, residual_r

    sky = prepare(args)
    base = Path(args.output) / f"K{args.total_patches}"
    evaluate = make_furax_eval(sky)
    summary, arrays = {"K": args.total_patches, "counts": sky["counts"], "methods": {}}, {}
    with linear_solver_config(args.linear_solver):
        for method in ("tnc", "adatopk"):
            files = sorted((base / method).glob("seed*.npz"))
            seeds = sorted(int(f.stem[4:]) for f in files)
            rows, cmbs = [], []
            for s in seeds:
                with np.load(base / method / f"seed{s}.npz") as z:
                    params = {p: jnp.asarray(z[f"param_{p}"]) for p in PARAMS}
                    meta = {
                        k: z[k].item()
                        for k in z.files
                        if not k.startswith("param_") and z[k].ndim == 0
                    }
                d, N = noisy(sky, s)
                e = jax.device_get(evaluate(params, d, N))
                cmbs.append(np.asarray(e.pop("cmb")))
                rows.append({"seed": s, **{k: float(v) for k, v in e.items()}, **meta})
            syst_file = base / method / "syst.npz"
            wd = None
            if syst_file.exists():
                with np.load(syst_file) as z:
                    params = {p: jnp.asarray(z[f"param_{p}"]) for p in PARAMS}
                d_fg, N1 = data_for(sky, None)
                wd = np.asarray(jax.device_get(evaluate(params, d_fg, N1))["cmb"])
            res_r = None
            if wd is not None and cmbs:
                run = Run(
                    Path("."),
                    np.asarray(sky["mask"]).astype(bool),
                    sky["indices"],
                    np.array(cmbs),
                    sky["cmb"],
                    wd,
                    None,
                    {f"{p}_patches": sky["patches"][p] for p in PARAMS},
                    np.array(seeds),
                )
                spec = group_spectra([run], sky["nside"])
                # wide grid: with few patches the foreground bias exceeds the +-5e-3 of r_estimate
                post = residual_r(spec, sky["nside"], r_min=-0.01, r_max=0.05, n_points=6001)
                res_r = {k: post[k] for k in ("r_best", "sigma_neg", "sigma_pos")}
                arrays.update(
                    {
                        f"{method}_cl_syst": spec.cl_syst,
                        f"{method}_cl_stat": spec.cl_stat,
                        f"{method}_cl_total": spec.cl_total,
                        f"{method}_r_grid": post["r_grid"],
                        f"{method}_L": post["L"],
                        "ell": spec.ell,
                    }
                )
            summary["methods"][method] = {
                "rows": rows,
                "r": res_r,
                "n_runs": len(rows),
                "n_failed": int(sum(r["failed"] for r in rows)),
            }
            arrays[f"{method}_cmb"] = np.array(cmbs)
            log(
                f"K={args.total_patches} {method}: {len(rows)} runs, {summary['methods'][method]['n_failed']} failed, r {res_r}"
            )
    # pairwise differences on common seeds
    t = {r["seed"]: r for r in summary["methods"]["tnc"]["rows"]}
    a = {r["seed"]: r for r in summary["methods"]["adatopk"]["rows"]}
    common = sorted(set(t) & set(a))
    summary["pairs"] = [
        {
            "seed": s,
            "dnll_adatopk_minus_tnc": a[s]["nll"] - t[s]["nll"],
            "same_data": abs(a[s]["data_checksum"] - t[s]["data_checksum"])
            < 1e-9 * abs(t[s]["data_checksum"]),
            "time_ratio_tnc_over_adatopk": t[s]["time"] / a[s]["time"],
        }
        for s in common
    ]
    (base / "evaluation.json").write_text(json.dumps(summary, indent=2, default=float))
    np.savez(base / "evaluation_arrays.npz", **arrays)
    log(f"wrote {base / 'evaluation.json'}")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("action", choices=["prepare", "fit", "evaluate"])
    p.add_argument("--method", choices=["tnc", "adatopk"])
    p.add_argument("--total-patches", type=int, required=True)
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Noise seeds (prepare, fit). Default 0..9 for prepare.",
    )
    p.add_argument(
        "--syst", action="store_true", help="Noise-free fit of the foreground maps with N = 1."
    )
    p.add_argument("-n", "--nside", type=int, default=64)
    p.add_argument("-tag", "--tag", default="c1d1s1")
    p.add_argument("-m", "--mask", default="ALL-GALACTIC")
    p.add_argument("-i", "--instrument", default="LiteBIRD")
    p.add_argument("--linear-solver", default="block", choices=["cg", "block"])
    p.add_argument("--adatopk-max-iter", type=int, default=15000)
    p.add_argument("--tnc-maxfun-factor", type=int, default=100)
    p.add_argument("--log-every", type=float, default=120.0)
    p.add_argument("--checkpoint-every", type=float, default=600.0)
    p.add_argument("-o", "--output", required=True)
    args = p.parse_args()
    args.seeds_given = args.seeds is not None
    if args.seeds is None:
        args.seeds = list(range(10)) if args.action == "prepare" else []
    log(f"bench-tnc-adatopk {args.action}: {vars(args)} on {hardware()}")
    {"prepare": cmd_prepare, "fit": cmd_fit, "evaluate": cmd_evaluate}[args.action](args)


if __name__ == "__main__":
    main()
