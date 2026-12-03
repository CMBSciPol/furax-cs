#!/usr/bin/env python3
"""Full 3D grid of K-means patch counts, scored with r̂ + σ(r), for one Galactic region.

For every configuration (K_βd, K_Td, K_βs) of the grid, in one region:

1. spherical K-means patches (key 0, as kmeans-model);
2. AdaTopK fits of the noisy data for each noise seed (as kmeans-model);
3. one noise-free fit of the foreground-only maps with N = 1 (settings of
   `r_analysis.caching.compute_w`, which `r_analysis snap` uses), giving the systematic map;
4. residual spectra and the likelihood on r with the definitions of `r_analysis snap`.

One row per configuration goes to a parquet file per chunk; the file is rewritten every few
configurations and finished configurations are skipped on restart. The grid is split into
contiguous chunks (Slurm array index). With --save-runs, the given configurations are written
instead as kmeans-model run folders (results.npz with W_D_FG_0, best_params.npz, mask.npy),
ready for `r_analysis snap`, with the same patches and fits as the grid rows.

Each configuration is compiled with parameter vectors and K-means sized to its own counts, as
in kmeans-model. Padding them to the largest counts of the grid changed the K-means partition
and made AdaTopK stop early at a worse likelihood.
"""

from __future__ import annotations

import os

os.environ.setdefault("EQX_ON_ERROR", "nan")

import argparse
import itertools
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from furax import HomothetyOperator
from furax.obs import negative_log_likelihood, sky_signal
from furax.obs.stokes import Stokes
from furax_cs import (
    generate_noise_operator,
    get_instrument,
    get_mask,
    kmeans_clusters,
    load_cmb_map,
    load_fg_map,
    load_from_cache,
    minimize,
    sanitize_mask_name,
)
from furax_cs.linear_solver import LINEAR_SOLVER_CHOICES, linear_solver_config
from furax_cs.r_analysis.revision import Run, group_spectra, n_patches, residual_r
from jax_healpy.clustering import get_cutout_from_mask

jax.config.update("jax_enable_x64", True)

PARAMS = ("beta_dust", "temp_dust", "beta_pl")
DUST_NU0, SYNC_NU0 = 160.0, 20.0
LOWER = {"beta_dust": 0.5, "temp_dust": 10.0, "beta_pl": -7.0}  # kmeans-model
UPPER = {"beta_dust": 3.0, "temp_dust": 40.0, "beta_pl": -0.5}
SYST_LOWER = {"beta_dust": 0.5, "temp_dust": 5.0, "beta_pl": -6.0}  # compute_w
SYST_UPPER = {"beta_dust": 3.0, "temp_dust": 50.0, "beta_pl": -1.0}
SYST_START = {"beta_dust": 1.54, "temp_dust": 20.0, "beta_pl": -3.0}


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("-n", "--nside", type=int, default=64)
    p.add_argument("-ns", "--noise-sim", type=int, default=40)
    p.add_argument("-nr", "--noise-ratio", type=float, default=1.0)
    p.add_argument("-ss", "--seed-start", type=int, default=0)
    p.add_argument("-tag", "--tag", type=str, default="c1d10s5")
    p.add_argument("-m", "--mask", type=str, required=True)
    p.add_argument("-i", "--instrument", type=str, default="LiteBIRD")
    p.add_argument("--bd-values", type=int, nargs="+", required=True)
    p.add_argument("--td-values", type=int, nargs="+", required=True)
    p.add_argument("--bs-values", type=int, nargs="+", required=True)
    p.add_argument("-sp", "--starting-params", type=float, nargs=3, default=[1.54, 20.0, -3.0])
    p.add_argument("-s", "--solver", type=str, default="ADABK0")
    p.add_argument("-mi", "--max-iter", type=int, default=2000)
    p.add_argument("--atol", type=float, default=1e-18)
    p.add_argument("--rtol", type=float, default=1e-18)
    p.add_argument("--cooldown", type=int, default=50)
    p.add_argument("--linear-solver", type=str, default="block", choices=LINEAR_SOLVER_CHOICES)
    p.add_argument("--syst-solver", type=str, default="optax_lbfgs")
    p.add_argument("--syst-max-iter", type=int, default=2000)
    p.add_argument(
        "--vmap-batch",
        type=int,
        default=None,
        help="Noise realisations per vmap call (default: all at once). 1 runs one jitted "
        "fit per realisation in a loop, as kmeans-model does.",
    )
    p.add_argument("--chunk-index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--n-chunks", type=int, default=1)
    p.add_argument("--flush-every", type=int, default=5)
    p.add_argument("--max-configs", type=int, default=None, help="Stop after this many (trials).")
    p.add_argument(
        "--save-runs",
        type=str,
        nargs="*",
        default=None,
        help="Write full run folders for these configurations, given as BD,TD,BS.",
    )
    p.add_argument(
        "--save-best-from",
        type=str,
        default=None,
        help="grid_select.json of `revision-analysis grid-select`: write the run folder "
        "of the optimum of this region.",
    )
    p.add_argument("-o", "--output", type=str, required=True)
    return p.parse_args()


def grid_configs(args) -> list[tuple[int, int, int]]:
    return list(itertools.product(args.bd_values, args.td_values, args.bs_values))


def chunk_slice(n: int, k: int, p: int) -> slice:
    return slice((k * n) // p, ((k + 1) * n) // p)


class Evaluator:
    """Compiled pieces of one region: patches, noisy fits, systematics fit."""

    def __init__(self, args):
        self.args = args
        nside = args.nside
        self.mask = get_mask(args.mask)
        (self.indices,) = jnp.where(self.mask == 1)
        npix = int(self.indices.size)
        self.instrument = get_instrument(args.instrument)
        self.nu = self.instrument.frequency

        _, freqmaps = load_from_cache(nside, instrument_name=args.instrument, sky=args.tag)
        _, fg_maps = load_fg_map(nside, instrument_name=args.instrument, sky=args.tag)
        cmb_map = load_cmb_map(nside, sky=args.tag)
        d = Stokes.from_stokes(freqmaps[:, 1], freqmaps[:, 2])
        fg = Stokes.from_stokes(fg_maps[:, 1], fg_maps[:, 2])
        cmb = Stokes.from_stokes(cmb_map[1], cmb_map[2])
        self.masked_d = get_cutout_from_mask(d, self.indices, axis=-1)
        self.masked_fg = get_cutout_from_mask(fg, self.indices, axis=-1)
        self.masked_cmb = get_cutout_from_mask(cmb, self.indices, axis=-1)

        self.npix = npix
        self.start = dict(zip(PARAMS, args.starting_params))
        self.sized = None

        self.nll = partial(
            negative_log_likelihood,
            dust_nu0=DUST_NU0,
            synchrotron_nu0=SYNC_NU0,
            analytical_gradient=True,
        )
        self.signal = partial(sky_signal, dust_nu0=DUST_NU0, synchrotron_nu0=SYNC_NU0)
        self.options = {"verbose_print": False, "cooldown": args.cooldown}

        self.syst = jax.jit(
            self._syst
        )  # sized by the pixel count, the same for every configuration

    def _size_for(self, bd: int, td: int, bs: int) -> None:
        """Size the parameter vectors and the K-means of one configuration to its own counts.

        This is what kmeans-model does. Padding them to the largest counts of the grid changes the
        K-means partition and makes AdaTopK stop early (as early as the first iteration) at a
        worse likelihood, so each configuration is compiled with its own sizes.
        """
        counts = (min(bd, self.npix), min(td, self.npix), min(bs, self.npix))
        if self.sized == counts:
            return
        self.max_count = dict(zip(PARAMS, counts))
        self.max_patches = {f"{p}_patches": c for p, c in self.max_count.items()}
        full = lambda v, c: jnp.full((c,), v)  # noqa: E731
        self.guess = {p: full(self.start[p], self.max_count[p]) for p in PARAMS}
        self.lower = {p: full(LOWER[p], self.max_count[p]) for p in PARAMS}
        self.upper = {p: full(UPPER[p], self.max_count[p]) for p in PARAMS}
        # new jit objects: the traced functions read the sizes above from self
        self.clusters = jax.jit(self._clusters)
        self.fit_batch = jax.jit(jax.vmap(self._single_run, in_axes=(None, 0)))
        self.fit_single = jax.jit(self._single_run)
        self.sized = counts

    def _clusters(self, bd, td, bs):
        n_regions = {"beta_dust_patches": bd, "temp_dust_patches": td, "beta_pl_patches": bs}
        return kmeans_clusters(
            jax.random.key(0), self.mask, self.indices, n_regions, self.max_patches
        )

    def _single_run(self, clusters, seed):
        a = self.args
        noised_d, N, _ = generate_noise_operator(
            jax.random.PRNGKey(seed),
            a.noise_ratio,
            self.indices,
            a.nside,
            self.masked_d,
            self.instrument,
        )
        params, state = minimize(
            fn=self.nll,
            init_params=self.guess,
            solver_name=a.solver,
            max_iter=a.max_iter,
            atol=a.atol,
            rtol=a.rtol,
            lower_bound=self.lower,
            upper_bound=self.upper,
            precondition=False,
            options=self.options,
            nu=self.nu,
            N=N,
            d=noised_d,
            patch_indices=clusters,
        )
        cmb = self.signal(params, nu=self.nu, d=noised_d, N=N, patch_indices=clusters)["cmb"]
        return {
            "value": jnp.var(cmb.q) + jnp.var(cmb.u),
            "CMB_O": jnp.stack([cmb.q, cmb.u]),
            "NLL": self.nll(params, nu=self.nu, d=noised_d, N=N, patch_indices=clusters),
            "beta_dust": params["beta_dust"],
            "temp_dust": params["temp_dust"],
            "beta_pl": params["beta_pl"],
            "iter_num": state.iter_num,
        }

    def _syst(self, clusters):
        """W d_fg with N = 1: settings of r_analysis.caching.compute_w."""
        d = self.masked_fg
        N = HomothetyOperator(1.0, in_structure=d.structure)
        size = {p: self.npix for p in PARAMS}  # compute_w sizes the vectors by the pixel count
        full = lambda v, c: jnp.full((c,), v)  # noqa: E731
        params, _ = minimize(
            fn=self.nll,
            init_params={p: full(SYST_START[p], size[p]) for p in PARAMS},
            solver_name=self.args.syst_solver,
            max_iter=self.args.syst_max_iter,
            atol=1e-15,
            rtol=1e-15,
            lower_bound={p: full(SYST_LOWER[p], size[p]) for p in PARAMS},
            upper_bound={p: full(SYST_UPPER[p], size[p]) for p in PARAMS},
            precondition=True,
            nu=self.nu,
            N=N,
            d=d,
            patch_indices=clusters,
        )
        cmb = self.signal(params, nu=self.nu, d=d, N=N, patch_indices=clusters)["cmb"]
        return jnp.stack([cmb.q, cmb.u])

    def evaluate(self, bd: int, td: int, bs: int) -> dict:
        a = self.args
        t0 = time.perf_counter()
        self._size_for(bd, td, bs)
        clusters = self.clusters(
            jnp.int64(min(bd, self.npix)),
            jnp.int64(min(td, self.npix)),
            jnp.int64(min(bs, self.npix)),
        )
        seeds = np.arange(a.seed_start, a.seed_start + a.noise_sim)
        batch = a.vmap_batch or seeds.size
        if batch == 1:  # one compiled single-realisation fit, called per seed
            parts = [
                jax.tree.map(
                    lambda x: np.asarray(x)[np.newaxis], self.fit_single(clusters, jnp.int64(seed))
                )
                for seed in seeds
            ]
        else:
            parts = [
                self.fit_batch(clusters, jnp.asarray(seeds[i : i + batch]))
                for i in range(0, seeds.size, batch)
            ]
        res = jax.tree.map(lambda *x: np.concatenate([np.asarray(v) for v in x]), *parts)
        t_fit = time.perf_counter() - t0
        wd = np.asarray(self.syst(clusters))
        res["W_D_FG_0"] = wd
        res["patches"] = {k: np.asarray(v) for k, v in clusters.items()}
        res["seeds"] = seeds
        res["t_fit"] = t_fit
        res["t_total"] = time.perf_counter() - t0
        return res

    def run_object(self, res: dict) -> Run:
        cmb_true = np.stack([np.asarray(self.masked_cmb.q), np.asarray(self.masked_cmb.u)])
        return Run(
            folder=Path("."),
            mask=np.asarray(self.mask).astype(bool),
            indices=np.asarray(self.indices),
            cmb_recon=res["CMB_O"],
            cmb_true=cmb_true,
            wd=res["W_D_FG_0"],
            value=res["value"],
            patches=res["patches"],
            seeds=res["seeds"],
        )


def write_rows(rows: list[dict], path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    tmp = path.with_suffix(".tmp.parquet")
    pq.write_table(pa.Table.from_pylist(rows), tmp)
    os.replace(tmp, path)


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def save_run_folder(ev: Evaluator, res: dict, folder: Path) -> None:
    """kmeans-model layout: arrays with a leading axis of 1, W_D_FG_0 last, as snap caches it."""
    folder.mkdir(parents=True, exist_ok=True)
    out = {
        k: np.asarray(res[k])[np.newaxis]
        for k in ("value", "CMB_O", "NLL", "beta_dust", "temp_dust", "beta_pl", "iter_num", "seeds")
    }
    for k, v in res["patches"].items():
        out[k] = np.asarray(v)[np.newaxis]
    out["W_D_FG_0"] = res["W_D_FG_0"]
    np.savez(folder / "results.npz", **out)
    np.savez(
        folder / "best_params.npz",
        I_CMB=np.stack([np.asarray(ev.masked_cmb.q), np.asarray(ev.masked_cmb.u)], axis=0),
        I_D=np.stack([np.asarray(ev.masked_d.q), np.asarray(ev.masked_d.u)], axis=1),
        I_D_NOCMB=np.stack([np.asarray(ev.masked_fg.q), np.asarray(ev.masked_fg.u)], axis=1),
    )
    np.save(folder / "mask.npy", np.asarray(ev.mask))


def main() -> None:
    args = parse_args()
    region = sanitize_mask_name(args.mask)
    out_dir = Path(args.output) / f"kmeans_grid_{args.tag}_{region}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log(
        f"kmeans-grid {args.tag} {region}: linear solver {args.linear_solver}, {args.noise_sim} seeds "
        f"from {args.seed_start}, devices {jax.devices()}"
    )

    with linear_solver_config(args.linear_solver):
        ev = Evaluator(args)
        log(f"{region}: {ev.npix} pixels, arrays sized per configuration")

        if args.save_best_from is not None:
            import json

            best = json.loads(Path(args.save_best_from).read_text())[region]["best"]
            args.save_runs = [f"{best['bd']},{best['td']},{best['bs']}"]
            log(f"{region}: optimum of the grid BD{best['bd']} TD{best['td']} BS{best['bs']}")
        if args.save_runs is not None:
            for spec in args.save_runs:
                bd, td, bs = (int(v) for v in spec.split(","))
                folder = Path(args.output) / f"kmeans_{args.tag}_BD{bd}_TD{td}_BS{bs}_{region}"
                if (folder / "best_params.npz").exists():
                    log(f"skip {folder.name} (done)")
                    continue
                res = ev.evaluate(bd, td, bs)
                save_run_folder(ev, res, folder)
                post = residual_r(group_spectra([ev.run_object(res)], args.nside), args.nside)
                log(
                    f"{folder.name}: r̂ = {post['r_best']:.3e} +{post['sigma_pos']:.3e}, "
                    f"fit {res['t_fit']:.0f} s, iterations mean {res['iter_num'].mean():.0f}"
                )
            return

        configs = grid_configs(args)[
            chunk_slice(len(grid_configs(args)), args.chunk_index, args.n_chunks)
        ]
        path = out_dir / f"chunk_{args.chunk_index:04d}.parquet"
        rows = read_rows(path)
        done = {(r["bd"], r["td"], r["bs"]) for r in rows}
        todo = [c for c in configs if c not in done]
        if args.max_configs is not None:
            todo = todo[: args.max_configs]
        log(
            f"chunk {args.chunk_index}/{args.n_chunks}: {len(configs)} configurations, "
            f"{len(done)} done, {len(todo)} to run"
        )
        t_start = time.perf_counter()
        for i, (bd, td, bs) in enumerate(todo, start=1):
            res = ev.evaluate(bd, td, bs)
            spec = group_spectra([ev.run_object(res)], args.nside)
            post = residual_r(spec, args.nside)
            fine = residual_r(spec, args.nside, n_points=10001)  # same range, step 1e-6
            it = np.asarray(res["iter_num"])
            rows.append(
                {
                    "region": region,
                    "tag": args.tag,
                    "bd": bd,
                    "td": td,
                    "bs": bs,
                    "bd_eff": n_patches(res["patches"]["beta_dust_patches"]),
                    "td_eff": n_patches(res["patches"]["temp_dust_patches"]),
                    "bs_eff": n_patches(res["patches"]["beta_pl_patches"]),
                    "r_best": post["r_best"],
                    "sigma_neg": post["sigma_neg"],
                    "sigma_pos": post["sigma_pos"],
                    "likelihood_edge": post["edge"],
                    "fine_r_best": fine["r_best"],
                    "fine_sigma_neg": fine["sigma_neg"],
                    "fine_sigma_pos": fine["sigma_pos"],
                    "cl_syst": spec.cl_syst.tolist(),
                    "cl_stat": spec.cl_stat.tolist(),
                    "cl_total": spec.cl_total.tolist(),
                    "variance_mean": float(np.mean(res["value"])),
                    "nll_mean": float(np.mean(res["NLL"])),
                    "iter_mean": float(it.mean()),
                    "iter_max": int(it.max()),
                    "n_at_max_iter": int((it >= args.max_iter).sum()),
                    "seed_start": args.seed_start,
                    "n_seeds": args.noise_sim,
                    "t_fit": res["t_fit"],
                    "t_total": res["t_total"],
                }
            )
            elapsed = time.perf_counter() - t_start
            log(
                f"{region} chunk {args.chunk_index}: {i}/{len(todo)} BD{bd} TD{td} BS{bs}: "
                f"r̂+σ = {post['r_best'] + post['sigma_pos']:.3e}, fit {res['t_fit']:.0f} s, "
                f"iter {it.mean():.0f}/{it.max()}, eta {elapsed / i * (len(todo) - i) / 60:.0f} min"
            )
            if i % args.flush_every == 0 or i == len(todo):
                write_rows(rows, path)
        if rows:
            write_rows(rows, path)
        done = {(r["bd"], r["td"], r["bs"]) for r in rows}
        if all(c in done for c in configs):
            path.with_suffix(".done").touch()
            log(f"chunk {args.chunk_index} complete: {len(rows)} rows in {path}")
        else:
            log(f"chunk {args.chunk_index} partial: {len(rows)}/{len(configs)} rows in {path}")


if __name__ == "__main__":
    main()
