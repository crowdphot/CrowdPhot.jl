# [`photometry joint`](@id cli_photometry_joint)

```
crowdphot photometry joint <config.toml> [--cell c | --task i/n]
```

`photometry joint` fits all the images together, cell by cell, as [`plan`](@ref cli_plan) divided them. Each star
gets one position and one flux per band, measured from every image that covers it at once, so the catalog goes deeper
than any single image and its fluxes use all the data. Each cell's catalog and coadds are the run's final products:
every source the joint fit found appears in exactly one cell.

Each star has one position. The stage fits no motions: `register` measures the stars' motions
([Stars' motions](@ref cli_register_motions)) to place each image as well as possible, and the joint fit then uses
those placements with every star fixed in position across the images. For images spread over a long time, a fast-moving
star is fitted at its mean position.

## What it does, per cell

The unit of work is a cell of the plan, with all its tiles ([Outputs](@ref cli_plan_outputs) of `plan`): a cell is
fitted as one tile unless its memory estimate exceeds `[plan].max_memory`, and then as several.

1. **Find the cell** in `run_cells.toml`, which gives each cell's region, and the region's plan folder gives its tiles
   (`plan/<region>/cells.toml` and the shards it names).
2. **Load the images** the tiles need, each read once for the whole cell, and kept for the next cell when it reads them
   too (consecutive cells are neighbors, which share most of their images). Each image is found by its name through
   `[images].list` and loaded with the loader options the plan carries ([The fit's options](@ref cli_plan_options)).
   Its calibration comes from the plan ([Each image's calibration](@ref cli_plan_calibration)): its ePSF, calibrated
   to total fluxes as in `photometry image`; its astrometric map, applied before the file's WCS; and its flux scale.
   The image file, its ePSF file, and its map file must have the content hashes the plan recorded.
3. **Fit each tile** with the plan's options on the parts of the images it covers
   ([`fit_tile`](@ref CrowdPhot.Joint.fit_tile)), and write its result to a working folder
   ([Working files](@ref cli_photometry_joint_tiles)). A tile finished by an earlier attempt is not fitted again.
4. **Join the tiles** into the cell's outputs ([`merge_tiles`](@ref CrowdPhot.Joint.merge_tiles)), and write them
   ([below](@ref cli_photometry_joint_outputs)). Each source is kept once: by the cell whose core holds its position on
   the sky, as [`skycell_at`](@ref CrowdPhot.Roman.skycell_at) finds it, so every source is in exactly one cell of
   the run, also where projection regions meet; and within the cell, from the tile whose core holds it. The coadds are
   the tiles' cores placed at their offsets on the region's frame, with no resampling.
5. **Remove the working files** of the cell's tiles, once the cell's outputs are in place (unless `keep_tiles`).

How a tile is fitted (the detection passes, the fit, and the statistics) is described with the functions that do it:
[`fit_tile`](@ref CrowdPhot.Joint.fit_tile) and [Joint Output](@ref joint_output).

## Requirements

- **A current plan.** `plan` must have run, and its plan must match the configuration and its inputs. If it doesn't
  (the fitting options or an image's calibration changed since), the stage stops and names the change: run `plan`
  again with `--rerun-stale`. Cells the change didn't affect keep their tiles' identity hashes, so their outputs are
  kept.
- **The image files the plan was made from,** unchanged. An image reprocessed under the same name changes its content
  hash, which makes the plan stale.
- **Each image's ePSF and map files,** as the plan recorded them: by default `photometry image`'s `psf.fits` and
  `register`'s maps.

## Running it

There are three ways to run the stage, as for `photometry image`: `--cell c` for one unit, and `--task i/n` for a
share of the units. The unit is the cell.

- **Every cell in one process**: `crowdphot photometry joint config.toml`. It fits the cells one after another and skips
  the finished ones. Several processes started this way share the cells through their claims, as a pool.
- **One cell**: `--cell c`, with `c` the cell's name (`249p38x37y29`) or its number in `run_cells.toml`. It suits
  rerunning or inspecting one cell.
- **A share of the cells**: `--task i/n`, with `i` from 1 to `n`. Of `N` cells, task `i` fits a block of consecutive
  ones, `(i - 1)N/n + 1` to `iN/n` (rounded down), so that each next cell is a neighbor whose images are mostly loaded
  already. This suits a job array. A block keeps crowded cells together, so the tasks may finish unevenly.

A process pays a fixed cost before its first fit: starting Julia and compiling CrowdPhot's code, which takes minutes
on a GPU, about as long as one cell's fit. A large program has many cells, each a unit of its own: a Roman skycell is 264″ on a
side, so one WFI pointing covers about 60 cells, large surveys will cover about 190 cells per square
degree. So `--task` is the way to run a large program: a job array of 1000 tasks, each fitting a thousandth of the
cells, pays the start-up cost 1000 times, no matter how many cells there are. A job array over `--cell` pays it once *per cell*;
large programs can have many thousands of cells, and some SLURM implementations limit the size of job arrays to 1001.

A process uses one device: run one process per GPU (see [Backend and precision](@ref cli_backend)). At the start of
each cell, the process compares its tiles' memory estimates (from the plan, for the kind of backend it runs on) with
the device's memory, and warns when a tile may not fit. A tile that runs out of memory fails ([below](@ref
cli_photometry_joint_failures)).

The claims need Julia's interactive thread, which keeps a claim alive while a long tile computes
([Threads](@ref cli_threads)): run with `crowdphot -t N,1 -- ...`, as below, not with `--threads=N,0`.

### SLURM

The script of [`photometry image`](@ref cli_photometry_image_parallel) with the stage's name, more time, and
more memory, divides the cells between the array's tasks:

```bash
#!/bin/bash
#SBATCH --job-name=crowdphot-joint
#SBATCH --array=1-1000      # 1000 tasks; each fits a block of a thousandth of the cells
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G           # host memory: the cell's images and the tile's fit
#SBATCH --time=24:00:00
#SBATCH --signal=TERM@120
#SBATCH --output=logs/%x_%A_%a.out
export JULIA_CPU_TARGET=$(julia --startup-file=no -e 'print(Sys.CPU_NAME)')   # compiled code kept per CPU type
srun crowdphot -t $SLURM_CPUS_PER_TASK,1 -- photometry joint config.toml --task $SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT
```

The rules for the array's numbering are those of `photometry image`'s script, and its `export` line keeps Julia's
compiled code for each kind of CPU apart, which clusters whose nodes have different CPUs need
([Nodes with different CPUs](@ref cli_slurm_cpus)). Submitting the same script again after
some tasks failed or ran out of time fits only the cells left, and of a cell left unfinished, only its tiles left.

## Configuration

`photometry joint` takes everything it computes from the plan: the fitting options, the products, the catalog's
columns, and the precision ([The fit's options](@ref cli_plan_options)). They are set in `[photometry.joint]` and
the run-wide tables, which `plan` reads ([Configuration](@ref cli_plan) of `plan`). Changing one makes the plan stale.

At run time the stage reads three keys itself: the backend to run on, and how the cells' outputs are written.

```toml
[photometry.joint]
backend = "gpu"     # for example; if unspecified, the run-wide backend
# format = "fits"     # or "asdf": the coadds' and maps' file format
# keep_tiles = false  # keep each tile's working files after its cell is joined
```

| Key | Default | Meaning |
|:--|:--|:--|
| `backend` | the run-wide `backend` | where this process's fits run ([Backend and precision](@ref cli_backend)) |
| `format` | `"fits"` | the coadds' and maps' format: `"fits"` or `"asdf"` (both with equivalent WCS) |
| `keep_tiles` | `false` | keep each tile's working files after the cell's outputs are written ([Working files](@ref cli_photometry_joint_tiles)) |

The `backend` list is also one of the plan's settings, since `plan` estimates each tile's memory for every kind of
backend it lists, so changing the list makes the plan stale. Each machine resolves the same list to what it has: with
`backend = ["gpu", "cpu"]`, machines with GPUs and without can fit the same plan's cells, and a finished cell is not
stale for having run on another kind of device.

**Choose `format` before the run.** A cell's outputs depend on it, so changing it makes the finished cells stale, and
since their tiles' working files are gone (without `keep_tiles`), redoing a cell refits it. Because the WCS of the cells
are simple tangent planes, they are exactly convertible between the FITS and GWCS standards with a little post-processing
code without rerunning the whole fit.

ASDF files are compressed with lz4, as Roman's own files are; reading them in Python needs the `lz4` package, which
is standard for Roman ASDF workflows (e.g., `roman_datamodels` also requires it). FITS files are not compressed.
A compressed array is read whole, so FITS suits applications that want to make cutouts of the coadds.

Per-image products (each image's residual, model, background, and rms) are not written by this stage: they belong to
images, not to sky positions, and a cell's tiles cut each image into pieces. `photometry image` writes them for each
image ([Products](@ref cli_photometry_image_products)), and `fit_joint_tiled` assembles them for a joint fit run in one
Julia process. So `[photometry.joint].products` takes the detection maps and the coadds only, and `plan` rejects the
others.

## [Failures](@id cli_photometry_joint_failures)

A cell with a failed tile is not joined: the process writes the cell's `.failed` file ([How Runs Work](@ref cli_runs)),
naming the tile and its error, keeps the working files of the tiles that finished, and goes on with the next cell. The
process exits with an error at the end, naming the cells that failed. Running the same command again fits only the
tiles that failed or never finished, then joins the cell. A tile that runs out of device memory fails the same way,
with a message that points to `[plan].max_memory`: lower it and run `plan` again, and the cell is split into more tiles.

## [Outputs](@id cli_photometry_joint_outputs)

```
<run_dir>/photometry/joint/cells/<cell>/   one folder per cell, named by its skycell
  record.toml          the cell's record: its tiles, their identity hashes and fits, and its counts
  catalog.parquet      the cell's sources, each once
  forced.parquet       with :flux_forced in columns: each source's flux in each image
  coadd_<band>.fits    with coadd products: each band's coadds over the cell (.asdf with format = "asdf")
  maps.fits            with map products: the detection maps over the cell (.asdf with format = "asdf")
```

A finished cell is current while its tiles' identity hashes and `format` are unchanged, so a re-plan that leaves a
cell's tiles unchanged keeps the cell. The hashes need no working files: the plan computes each tile's from what its fit
depends on (the fitting options and precision, the tile's place and pixel ranges, and each image's name, size, band and
calibration), and the cell's record keeps those its outputs were made from. Equal hashes say that fitting the tiles again
would give the same results. As in every stage, the backend (results agree between devices to rounding) and
CrowdPhot's version are not part of them.

### `catalog.parquet`

The cell's sources, each once. The columns are the joint catalog's ([Joint Output](@ref joint_output)), named as in
`photometry image`'s catalog ([`catalog.parquet`](@ref cli_photometry_image_catalog)), with magnitudes beside the
fluxes, `source_id` numbered from 1 in the cell, plus

| Column | Unit | Meaning |
|:--|:--|:--|
| `u`, `v` | frame px | the position on the region's frame, 1-based, the convention of the frame's FITS WCS |
| `depth` | frame px | how far inside the cell's core the source is, for selecting sources away from the cell's edge, where a blend may be split differently by the neighboring cell |

and no pixel positions, since a source lies in several images.

Every cell's catalog has the same columns: a band without data in the cell has its fluxes and magnitudes `NaN`. The
file's metadata holds the bands with data in the cell, each one's `flux_unit_<band>`, `mag_system_<band>`, and
`zeropoint_<band>`, which are the same in every cell of a run, the format version, and the `cell`, its projection `region`, the region's
`frame`, and `pixel_indices` (`"1-based"`), as strings.

A cell no image reaches, which happens only when the target names cells or an area beyond the images, has a folder
holding only its record, with status `uncovered`. A cell whose images have no usable pixel in it has the same, with
status `empty`.

With `spike_ratio` in `[photometry.joint].columns`, each image whose loader supports it (each loader's page says) carries
an extended model of its PSF, and the catalog has `spike_ratio`, which flags the chains of faint sources along bright
stars' diffraction spikes ([Diffraction spikes](@ref joint_spike_ratio)). `plan` stops if no image of the run has one. In a
run that mixes loaders, the ratio describes the bands whose images have one, and it is `NaN` where none of those reaches.

### `forced.parquet`

With `:flux_forced` in `[photometry.joint].columns`: one row per source and image, with the source's flux measured in
that image alone at its joint position ([Joint Output](@ref joint_output)): the image's number in the plan (`image`)
and its name (`image_name`).

### Coadds and maps

Each band's coadd file holds the coadd quantities the plan's products name (`data`, `model`, `residual`, ...), one array
each, in the band's flux unit per pixel of the detection grid (nJy/pixel), so that a star's sum over the coadd is its
flux. `model` is the stars and the background, so that `data = model + residual` and the three compare side by side;
`model - background` is the stars alone. Each array's unit is beside it: its HDU's `BUNIT` in FITS, the `units` table in
ASDF (none for `nimg`, a count). The arrays cover the cell's core only (the region's detection grid with no border, so that neighboring cells' files meet
without overlapping), with the frame's WCS; the maps file holds the detection maps the same way. Pixels no image reaches
are `NaN`, and a band no image reaches in the cell has no coadd file.

### `record.toml`

As every unit's ([How Runs Work](@ref cli_runs)), plus the plan's hash, the cell's number, the region, and per tile its identity
hash, whether it was fitted or reused from its working files, the images it read with their pixel ranges, its passes
and whether its fit converged, the device it ran on with its memory beside the plan's estimate, and its timings; and the
cell's counts: its sources, those removed as duplicates between its tiles, and those its tiles found outside the cell,
which are left to the neighboring cells.

### [Working files](@id cli_photometry_joint_tiles)

While a cell is fitted, each tile's result is in `photometry/joint/tiles/<hash>/`, named by the tile's identity hash, as
[`write_tile`](@ref CrowdPhot.Joint.write_tile) saves what [`fit_tile`](@ref CrowdPhot.Joint.fit_tile) returns: the
catalog of every source the fit kept over the whole padded tile (its ring included, with each source's `depth` inside
the tile's core), the forced fluxes, and the products over the padded tile, always in FITS. A tile no image has a usable
pixel in has only `empty.toml`. They are what the join reads for a tile an earlier attempt finished, and are removed once the cell's
outputs are in place. With `keep_tiles = true` they are kept for diagnostic purposes (e.g., checking fits in the ring
of a tile against its neighbor's), and a re-plan reuses a cell's unchanged tiles from them instead of refitting them.

## [Beyond one cell](@id cli_photometry_joint_beyond)

The stage makes no products larger than a cell, but it is possible to read the cells' catalogs as one table,
and join the cells' coadds a larger mosaic without CrowdPhot.

**Catalogs.** The cells' catalogs have the same columns and metadata, so some tools that read Parquet can read them as one table,
without joining the files first. Give them the catalogs' paths with a pattern, not the folder, which also holds the
coadds:

```python
import pyarrow.dataset as ds, glob
cells = ds.dataset(glob.glob("run/photometry/joint/cells/*/catalog.parquet"), format="parquet")
bright = cells.to_table(columns=["ra", "dec", "mag_F146"], filter=ds.field("mag_F146") < 22).to_pandas()
```

DuckDB (`read_parquet('run/photometry/joint/cells/*/catalog.parquet')`) and Polars
(`pl.scan_parquet("run/photometry/joint/cells/*/catalog.parquet")`) read them the same way, and only the columns and
rows a query needs. For a very large program, you should be able to load these catalogs into a database in a similar
fashion. Each catalog's folder names its cell; to keep each row's cell, DuckDB's `read_parquet(..., filename = true)`
and Polars' `scan_parquet(..., include_file_paths = "path")` add each row's file path, and with `pyarrow`, the
dataset's fragments read one at a time each carry their `path`.

**Coadds.** The cells of one projection region share its frame: the same tangent point and pixel scale, each cell at a
whole number of pixels from the others, which its WCS's `CRPIX` gives. A mosaic of neighboring cells is their arrays
placed at those offsets, with no resampling. Cells of different regions lie on different frames, and joining them
needs resampling. When reprojecting these coadds across cells, use a flux-conserving reprojection that does not require
a border, for example `reproject_exact` from the Python package `reproject`: the cells' files hold their cores only,
which meet without overlapping, and methods that interpolate leave a seam a few pixels wide where cells meet. The
Roman command-line example ([`examples/roman/cli/m13/`](https://github.com/crowdphot/CrowdPhot.jl/tree/main/examples/roman/cli/m13))
stitches its cells' coadds this way.
