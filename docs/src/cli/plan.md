# [`plan`](@id cli_plan)

!!! warning "Design, not yet implemented"
    Part of the command-line contract, being built to. Items marked **Open** are not decided.

```
crowdphot plan <config.toml>
```

The plan of the joint fit: the *cells* whose sources are reported, the *tiles* each cell is fitted in, which pixels of
which images each tile reads, and each image's calibration. It is written as a plan folder, which every later unit
reads: a `photometry joint` job needs only the plan and the image files. Planning reads no pixels and takes seconds.

The stage's unit is the run's target, so it takes no unit flag. It runs in one process on the CPU.

## What it does

1. **Read**, per image: its footprint through the run's loader (size, WCS and band, without the pixels), its ePSF,
   its astrometric map, and, with `apply_flux_scales`, its flux scale (below).
2. **Choose the cells**: the target's skycells (below), grouped by the projection region they lie in.
3. **Plan each region**: on the region's frame, split each of its cells into tiles small enough for the memory
   budget, and cut out each tile's pixels from each image that reaches it, through the image's registered WCS, the
   one the fit uses. An image that reaches several regions is in each of their plans, with its own cutouts in each.
4. **Write** one plan folder per region, and the list of every region's jobs.

## [Cells and frames](@id cli_plan_cells)

The cells are the skycells of the Roman skymap, for every instrument: a fixed tessellation of the whole sky, in
projection regions of about 3.2° each divided into skycells of 4.6′. A cell is a skycell's *core* (4.4′ square,
without the 100-pixel border neighboring skycells share), named by its skycell (`270m27x50y29`), and the archive's
Roman mosaics are stored on the same cells. A source belongs to the cell whose core holds it, whatever program, run or
plan fitted it, so catalogs from different runs of the same sky divide it the same way.

Each projection region is planned on its own frame: its tangent plane, north-up, on a lattice of the region's pixels,
so that every core is a whole number of frame pixels and tiles stitch exactly. A region is small enough (about 3.2°)
for its tangent plane to stay accurate, which a single plane over a large program would not. A region is named as its
skycells are, by its tangent point's rounded RA and Dec (`270m27`); the names are unique, and are the ones romancal
uses to find a region from a skycell's name.

A *tile* is a cell, or part of one, padded by a ring (`overlap`) so that sources near its edge see all their data.

| Key | Default | Meaning |
|:--|:--|:--|
| `skycells` | `"all"` | the cells to report: skycell names, or `"all"`: every skycell an image reaches |
| `area` | none | the area to report, as `[query].area` gives it (`{cone = [ra, dec, radius]}` or `{polygon = [...]}`): the skycells it touches, whole |
| `frame_scale` | the finest pixel of the run's images | arcsec per frame pixel, one for every region (below) |

Set at most one of `skycells` and `area`. A skycell named that no image reaches is reported as uncovered: it has no
tiles, and its merge is empty.

The frame carries positions (`u`, `v`), each image's map onto it, and the tiles' geometry; the fit itself runs in each
image's own pixels. Detection and the products (maps and coadds) are on a grid finer than the frame by the joint fit's
detection oversampling, `[detection].detection_oversampling` (2 by default), or
`[photometry.joint.detection].detection_oversampling` to override it for this fit. So Roman's frame of 0.11″ gives them 0.055″, the skycells' own pixel.

The frame's scale must divide a core (264″) into a whole number of pixels: it is 264″/n for a whole number n (0.11″ is
n = 2400). A requested `frame_scale` is rounded to the nearest such scale, with a message when that changes it. The
products line up with the skycells' pixels, and so with the archive's Roman mosaics, when their grid's scale
(`frame_scale / detection_oversampling`) is 0.055″ multiplied or divided by a whole number.

By default the frame's scale is the finest pixel scale among all the run's images (each at its center), rounded as
above, so the images that resolve finest set it, and detection and the products are at half of it. It is one scale for
the whole run, so the frames of every projection region, and so their products, share it. For Roman alone that is 0.11″
exactly. Images with coarser pixels lose nothing: they are fitted in their own pixels.

## Tiles and memory

A cell is fitted as one tile unless its estimated peak memory exceeds `max_memory`; then it is split evenly into the
fewest tiles that fit, none narrower than the ring. The estimate counts the tile's cutout pixels and its sources and
their pairs, in `photometry joint`'s `precision`.

**Every backend a tile may run on.** The jobs don't fix their backend ([Backend and precision](@ref cli_backend)): a
`backend` list lets any node run any job. So a tile must fit every backend in `photometry joint`'s `backend`, and each
is estimated against its own budget, since they count different memories: a GPU's estimate is its device memory, the
CPU's is the host memory, which on the CPU holds everything. `max_memory` gives one budget for all, or one per kind,
`{gpu = "22GB", cpu = "56GB"}`, for the smallest device of that kind the jobs may land on. A table that leaves out the
kind of a listed backend is an error naming the kind.

A budget is a number of bytes, or a string with a unit: `"22GB"` is 22 × 10⁹ bytes and `"22GiB"` 22 × 2³⁰, the 7 %
between them mattering near a GPU's limit; `MB`, `MiB`, `TB` and `TiB` likewise.

`max_memory` is set by hand. The plan can't measure the devices: on a cluster it is made on a login node, not on the
nodes that fit, and on a personal computer other programs share the memory. A deep cell can need more than a GPU holds
(about 15–17 GB on Roman's deepest fields so far), so without `max_memory` a plan can succeed and its fits run out of
memory. The record lists each cell's estimates, to choose a value from.

**Checked again when a job starts.** Before fitting a tile, `photometry joint` compares its estimate with the free
memory its device reports, where the device can report it, and warns if the tile may not fit (`tile 12: estimated
30 GB, the device reports 22 GB free`). It runs anyway: with swap, or a GPU that shares the system's memory, a tile
over the estimate can still finish, only slower. A tile that does run out of memory fails, and its record keeps each
pass's estimate, to raise `max_memory` from.

| Key | Default | Meaning |
|:--|:--|:--|
| `max_memory` | none | the most memory a tile may need (bytes, or `"16GB"`, `"16GiB"`), for every backend, or a table by kind: `{gpu = "22GB", cpu = "56GB"}`; without it, every cell is one tile |
| `density` | `"catalogs"` | sources per frame px² for the estimate: a number, or `"catalogs"`: from the `photometry image` catalogs |
| `density_factor` | `1.3` | with `"catalogs"`: the joint fit's sources per source of the richest image |
| `overlap` | `"auto"` | the ring, frame px: `"auto"` is the reach of a core pixel's inputs (the background mesh, and the PSF stamps read from the images' ePSFs) |

With `"catalogs"`, the density at a tile is the largest over the images reaching it of each image's catalog density
there, times `density_factor`: the joint fit finds more sources than any single image (about 1.3 times the richest on
Roman data so far).

## Each image's calibration

The plan's image table carries what the earlier stages decided for each image, so that the fit reads nothing else:

- **The ePSF**: by default `photometry image`'s (`photometry/image/<image>/psf.fits`), or the file `psf` names, by
  path and content hash.
- **The astrometric map**: `register`'s (`register/astrometry/<image>.toml`) when that stage has run, otherwise the
  image's `astrometry.toml` from `photometry image`, by path and content hash; which one is recorded. With an
  astrometric reference configured, an image with neither is an error naming it: it would be the one unregistered
  image among registered ones. With no reference configured, every image's file WCS is used as it is ([using the
  files' WCSs](@ref cli_astrometry_none)).
- **The flux scale**: with `apply_flux_scales` (the default), ``10^{-0.4\,\mathrm{dmag}}`` from `register`'s
  `images.parquet` (1, with a warning, where `dmag` is `NaN`); with `apply_flux_scales = false`, 1. Without a `register`
  output (no astrometric reference, or `register` not run) every image's scale is 1, with a message saying so; when
  the configuration itself sets `apply_flux_scales = true`, that is an error instead.
- **The image file's content hash** ([images as inputs](@ref cli_image_inputs)), so that a file reprocessed under the
  same name changes the tiles it reaches.

These enter each tile's identity hash, so a re-registered or re-refined image changes exactly the tiles it reaches,
and only those are fitted again.

| Key | Default | Meaning |
|:--|:--|:--|
| `psf` | `"photometry/image/{name}/psf.fits"` | each image's ePSF, in a [PSF format](@ref cli_psf_files): a path, relative to `run_dir`, in which `{name}` is replaced by the image's name (and `{band}`, `{detector}` as in [`[photometry.image.psf]`](@ref cli_starting_psf)) |
| `apply_flux_scales` | `true` | give each image the flux scale `register` measured; `false` gives every image 1 |
| `exclude` | none | images left out of every tile: an array of names, or the path of a text file with one name per line (as [`register`'s](@ref cli_register)) |

An excluded image stays in the image table (cutouts index it), and the plan lists the excluded ones. The record holds
the resolved names.

The plan refers to each image by its name, not its path: `photometry joint` finds the file through the run's image
list (`[images].list`), so a plan does not depend on where the data are mounted.

## The fit's options

The plan carries the joint fit's options, so that every tile and cell is fitted with the same ones, and a unit needs
nothing but the plan. They are configured where they belong, in `photometry joint`'s tables: the fitting options
(`[loop]`, `[fit]`, `[detection]` and their overrides in `[photometry.joint.loop]`, ...), the products and their
options, and the fit's `precision`. `plan` reads them and writes them into the plan; `photometry joint` takes them from the plan, not from the
configuration. So changing one of them makes the plan stale, and through it every tile.

The plan says what is computed; the configuration and the machine say where. So `precision` is in the plan and the
[backend](@ref cli_backend) is not: each unit reads the backend from the configuration on the machine it runs on, so
the same jobs can run on machines with GPUs and without. `plan` reads `photometry joint`'s `backend` only for its
memory estimate, but changing it makes the plan stale, since it can change the tiling; a re-plan keeps every tile whose
split did not change, and its result with it. Changing `precision` changes every tile's identity hash, so every tile is
fitted again, into new folders.

## Outputs

`<run_dir>/plan/`:

| File | Content |
|:--|:--|
| `jobs.toml` | every job of the run, numbered from 1 across the regions: its region and its job there. `photometry joint --job j` takes this number, so one job array covers every region |
| `<region>/` | the region's plan folder (below), named by the region (`270m27`) |
| `record.toml` | as every stage's (the [rules](@ref cli)), plus the regions and their cells, per cell its tiles and memory estimates, and per image the fraction of its footprint inside the target |

A region's plan folder:

| File | Content |
|:--|:--|
| `plan.toml` | the index: the region and its frame, the options, the precision, the products, the bands, the overlap, the image table, the excluded images, the cells (and the uncovered ones), and one row per tile with its core, padded and offset ranges, cell, memory estimate, shard and identity hash. No cutouts |
| `tiles/shard_<k>.toml` | up to 256 tiles each, with their cutouts and everything their fits need: a unit reads only its shard |
| `jobs.toml` | the region's jobs: one per cell, with its tiles and their shards |

Each file carries a hash of its content, checked when it is read. Each tile carries an identity hash of what its fit
depends on: the options and precision, its geometry, and its cutouts with each image's name, size, band and
calibration (above).
A re-plan keeps the hash of every tile it does not change, so their finished results (`photometry/joint/tiles/<hash>/`)
are reused.

**Re-planning while jobs run is not supported.** A re-plan replaces the plan folder and can renumber the jobs, and a
job from the old plan that is still queued or running is not tied to the new one. Nothing is corrupted: a job reads
the plan current when it starts and skips finished tiles, a job that reads parts of two plans stops with an error,
since every plan file carries its plan's hash, and results belong to tiles, not to job numbers. But which tiles such a
job runs is not defined. In practice, to re-plan: cancel the run's queued and running `photometry joint` jobs,
re-plan, then submit the jobs again; tiles already finished are kept (those the re-plan did not change) and skipped.

**Pixel indices.** The plan's pixel positions are 1-based indices, not the [output convention](@ref cli) of catalogs: a
cutout's `rows` and `cols` index the image's pixel array, and a tile's `core`, `padded` and `offset` the region's
frame. The plan is read by CrowdPhot, not by users' tools, and states its convention in its index.

An image mostly outside the target is kept: it adds only its cutouts of the tiles it reaches. Leaving it out would cost
the sources it does cover an exposure, and save little here; its real cost is its `photometry image` run, already
spent by the time the plan is made. The record's fraction inside lets a runner script leave such images out of the
image list before `photometry image`, in a later run.
