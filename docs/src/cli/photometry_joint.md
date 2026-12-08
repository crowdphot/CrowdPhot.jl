# [`photometry joint`](@id cli_photometry_joint)

!!! warning "Built; `merge` is not"
    The stage is built as this page describes. `merge`, which joins each cell's tiles, is not built yet.

```
crowdphot photometry joint <config.toml> [--job j | --task i/n]
```

`photometry joint` fits all the images together, tile by tile, as [`plan`](@ref cli_plan) divided them. Each star
gets one position and one flux per band, measured from every image that covers it at once, so the catalog goes deeper
than any single image and its fluxes use all the data. [`merge`](@ref cli) then joins each cell's tiles into the
cell's catalog and maps.

Each star has one position. The stage fits no motions: `register` measures the stars' motions
([Stars' motions](@ref cli_register_motions)) to place each image as well as possible, and the joint fit then uses
those placements with every star fixed in position across the images. For images spread over a long time, a fast-moving
star is fitted at its mean position.

## What it does, per job

A job is one cell of the plan with all its tiles ([Outputs](@ref cli_plan_outputs) of `plan`).

1. **Find the job** by reading `run_jobs.toml`, which gives each job's region, and the region's plan folder gives
   its tiles (`plan/<region>/jobs.toml` and the shards it names).
2. **Load the images** the tiles need, each read once for the whole job, and kept for the next job when it reads them too
   (consecutive jobs are neighboring cells, which share most of their images). Each image is found by its name through
   `[images].list` and loaded with the loader options the plan carries ([The fit's options](@ref cli_plan_options)).
   Its calibration comes from the plan ([Each image's calibration](@ref cli_plan_calibration)): its ePSF, calibrated
   to total fluxes as in `photometry image`; its astrometric map, applied before the file's WCS; and its flux scale.
   The image file, its ePSF file, and its map file must have the content hashes the plan recorded.
3. **Fit each tile** that isn't finished: claim it, fit it with the plan's options on the parts of the images it
   covers, and write its outputs ([below](@ref cli_photometry_joint_outputs)).

How a tile is fitted (the detection passes, the fit, and the statistics) is described with the functions that do it:
[`fit_tile`](@ref CrowdPhot.Joint.fit_tile) and [Joint Output](@ref joint_output).

## Requirements

- **A current plan.** `plan` must have run, and its plan must match the configuration and its inputs. If it doesn't
  (the fitting options or an image's calibration changed since), the stage stops and names the change: run `plan`
  again with `--rerun-stale`. Tiles the change didn't affect keep their identity hashes, so their results are kept.
- **The image files the plan was made from,** unchanged. An image reprocessed under the same name changes its content
  hash, which makes the plan stale.
- **Each image's ePSF and map files,** as the plan recorded them: by default `photometry image`'s `psf.fits` and
  `register`'s maps.

## Running it

There are three ways to run the stage, as for `photometry image`: `--job j` for one unit, and `--task i/n` for a
share of the units.

- **Every job in one process**: `crowdphot photometry joint config.toml`. It runs the jobs one after another and skips
  the finished tiles. Several processes started this way share the tiles through their claims, as a pool.
- **One job**: `--job j`, with `j` the job's number in `run_jobs.toml`. It suits rerunning or inspecting one cell.
- **A share of the jobs**: `--task i/n`, with `i` from 1 to `n`. Of `N` jobs, task `i` runs a block of consecutive
  ones, `(i - 1)N/n + 1` to `iN/n` (rounded down), so that each next job is a neighboring cell whose images are mostly
  loaded already. This suits a job array. A block keeps crowded cells together, so the tasks may finish unevenly.

A process pays a fixed cost before its first fit: starting Julia and compiling CrowdPhot's code, which takes minutes
on a GPU, about as long as one cell's fit. A large program has many cells, each of which is a job: a Roman skycell is 264″ on a
side, so one WFI pointing covers about 60 cells, large surveys will cover about 190 cells per square
degree. So `--task` is the way to run a large program: a job array of 1000 tasks, each running a thousandth of the
jobs, pays the start-up cost 1000 times, no matter how many cells there are. A job array over `--job` pays it once *per cell*;
large programs can have many thousands of cells, and some SLURM implementations limit the size of job arrays to 1001.

A process uses one device: run one process per GPU (see [Backend and precision](@ref cli_backend)). At the start of
each job, the process compares its tiles' memory estimates (from the plan, for the kind of backend it runs on) with
the device's memory, and warns when a tile may not fit. A tile that runs out of memory fails ([below](@ref
cli_photometry_joint_failures)).

The claims need Julia's interactive thread, which keeps a claim alive while a long tile computes
([Threads](@ref cli_threads)): run with `crowdphot -t N,1 -- ...`, as below, not with `--threads=N,0`.

### SLURM

The script of [`photometry image`](@ref cli_photometry_image_parallel) with the stage's name, more time, and
more memory, divides the jobs between the array's tasks:

```bash
#!/bin/bash
#SBATCH --job-name=crowdphot-joint
#SBATCH --array=1-1000      # 1000 tasks; each runs a block of a thousandth of the jobs
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G           # host memory: the job's images and the tile's fit
#SBATCH --time=24:00:00
#SBATCH --signal=TERM@120
#SBATCH --output=logs/%x_%A_%a.out
srun crowdphot -t $SLURM_CPUS_PER_TASK,1 -- photometry joint config.toml --task $SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT
```

The rules for the array's numbering are those of `photometry image`'s script. Submitting the same script again after
some tasks failed or ran out of time fits only the tiles left.

## Configuration

`photometry joint` takes everything it computes from the plan: the fitting options, the products, the catalog's
columns, and the precision ([The fit's options](@ref cli_plan_options)). They are set in `[photometry.joint]` and
the run-wide tables, which `plan` reads ([Configuration](@ref cli_plan) of `plan`). Changing one makes the plan stale.

At run time the stage reads one key itself, the backend to run on:

```toml
[photometry.joint]
backend = "gpu"     # for example; if unspecified, the run-wide backend
```

| Key | Default | Meaning |
|:--|:--|:--|
| `backend` | the run-wide `backend` | where this process's fits run ([Backend and precision](@ref cli_backend)) |

The `backend` list is also one of the plan's settings, since `plan` estimates each tile's memory for every kind of
backend it lists, so changing the list makes the plan stale. Each machine resolves the same list to what it has: with
`backend = ["gpu", "cpu"]`, machines with GPUs and without can run the same plan's jobs, and a finished tile is not
stale for having run on another kind of device.

Per-image products (each image's residual, model, background, and rms) are not written by this stage: they belong to
images, not to sky positions, and a cell's tiles cut each image into pieces. `photometry image` writes them for each
image ([Products](@ref cli_photometry_image_products)), and `fit_joint_tiled` assembles them for a joint fit run in one
Julia process. So `[photometry.joint].products` takes the detection maps and the coadds only, and `plan` rejects the
others.

## [Failures](@id cli_photometry_joint_failures)

A tile that fails writes its `.failed` file ([How Runs Work](@ref cli_runs)), and the job goes on with its other
tiles. The process exits with an error at the end, naming the tiles that failed. Running the same command again fits
only the tiles that failed or never finished. A tile that runs out of device memory fails the same way, with a message
that points to `[plan].max_memory`: lower it and run `plan` again, and the cell is split into more tiles.

## [Outputs](@id cli_photometry_joint_outputs)

```
<run_dir>/photometry/joint/tiles/<hash>/   one folder per tile, named by its identity hash
  record.toml          the tile's record
  catalog.parquet      every source the tile's fit kept, its ring included
  forced.parquet       with :flux_forced in columns: each source's flux in each image
  maps.fits            with map products: the detection maps over the tile's core
  coadd_<band>.fits    with coadd products: each band's coadd over the tile's core
```

A tile's folder is named by its identity hash, which covers everything its fit depends on, so a tile that a re-plan
leaves unchanged keeps its folder and its result. Its job number does not appear: jobs only group tiles for
scheduling. These files are what `merge` reads; the cell's catalog and maps, which users read, are `merge`'s.

### `catalog.parquet`

Every source the tile's fit kept, over the whole padded tile, so the sources of its ring are there too: `merge` keeps
each source once, from the tile whose core holds it. The columns are the joint catalog's ([Joint Output](@ref
joint_output)), named as in `photometry image`'s catalog ([`catalog.parquet`](@ref cli_photometry_image_catalog)), with
magnitudes beside the fluxes, plus

| Column | Unit | Meaning |
|:--|:--|:--|
| `u`, `v` | frame px | the position on the region's frame, 1-based, the convention of the frame's FITS WCS |
| `depth` | frame px | how far the source is inside the tile's core: negative in the ring |

and no pixel positions, since a source lies in several images. The file's metadata holds the tile's identity hash
(`tile_hash`), the plan's hash (`plan_hash`), the `region`, the `cell`, the `bands`, each band's `flux_unit_<band>`,
`mag_system_<band>`, and `zeropoint_<band>`, the `frame`, and `pixel_indices` (`"1-based"`), as strings.

### `forced.parquet`

With `:flux_forced` in `[photometry.joint].columns`: one row per source and image, with the source's flux measured in
that image alone at its joint position ([Joint Output](@ref joint_output)): the image's number in the plan (`image`)
and its name (`image_name`).

### `maps.fits` and `coadd_<band>.fits`

The products `[photometry.joint].products` asks for, over the tile's core only, one quantity per HDU named by it, on
the tile's part of the frame's detection grid, with its WCS. `merge` joins the cores into each cell's files, and writes
those as FITS or ASDF.

### `record.toml`

As every unit's ([How Runs Work](@ref cli_runs)), plus the tile's identity hash, the plan's hash, the job and cell it
ran in, the images it read with their pixel ranges, the passes and whether the fit converged, the device it ran on
with its memory beside the plan's estimate for that kind of device, and the timings. A tile that no image's pixels
reach (every cutout masked) has a record
with status `empty` and no other files, so `merge` can tell a tile with nothing to fit from one that failed or never
ran.
