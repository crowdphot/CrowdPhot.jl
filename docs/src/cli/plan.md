# [`plan`](@id cli_plan)

```
crowdphot plan <config.toml>
```

`plan` decides how the joint fit is divided up. It chooses the *cells* whose sources are reported, splits each cell
into *tiles* small enough for the memory of the machines that will fit them, and lists for each tile the pixels of each
image it reads. It also fixes each image's calibration from the earlier stages and the fit's options. The joint fit of
a cell then needs only the plan and the image files, so the cells can be fitted anywhere, in any order, at once.

Planning reads no pixels and takes seconds. It runs once for the whole run, in one process on the CPU, so it takes none
of the `--image`, `--cell`, or `--task` flags.

## What it does

1. It reads each image's size, WCS, and band through the run's loader (not its pixels), its astrometric map, its ePSF,
   and its flux scale ([Each image's calibration](@ref cli_plan_calibration)).
2. It finds the cells to report: by default every skycell an image reaches ([Cells and frames](@ref cli_plan_cells)).
3. For each projection region holding cells, it splits each cell into tiles within the memory budgets. For each image
   that reaches a tile, it records the range of the image's rows and columns the tile's fit will read, found through
   the image's map. It reads no pixels.
4. It writes one plan folder per region, and the list of every cell of the run ([Outputs](@ref cli_plan_outputs)).

The tiling itself is CrowdPhot's [`plan_tiles`](@ref CrowdPhot.Joint.plan_tiles), and each region's folder is written
by [`write_plan`](@ref CrowdPhot.Joint.write_plan). Their documentation describes the tiles, their rings, how a cell is
split, and the files' formats in full.

## Requirements

- **`photometry image` finished for every image**, by default: `plan` reads each image's refined PSF
  (`photometry/image/<image>/psf.fits`) and, for its memory estimate, its catalog. `psf` and `density` can point
  elsewhere.
- **Each image's astrometric map**, when the run has an astrometric reference. `plan` uses the map `register` fitted
  or, if `register` hasn't run, the one `photometry image` wrote (`astrometry.toml`). An image with neither stops the
  stage with an error that names it, unless `[plan].exclude` lists it: an excluded image is fitted in no tile, and
  `plan` uses only its footprint, for the frame's pixel scale and the plan's list of excluded images, taken from its
  file's WCS. Without an astrometric reference, each image's own WCS is used.
- **`register`'s flux scales**, when the configuration sets `apply_flux_scales = true`. By default they are used when
  `register` has run, and otherwise every scale is 1, with a message.

## [Cells and frames](@id cli_plan_cells)

```@setup plan_layout
using CrowdPhot, CairoMakie
using Statistics: mean
const R = CrowdPhot.Roman
using CrowdPhot.Joint: TanGrid, world_to_grid, grid_to_world, ImageFootprint, plan_tiles

# Left: the meridian RA = 103.5 deg near Dec +72 deg, where regions 099p72 (west) and 108p72 (east) meet.
ra_b, dec_c = 103.5, 72.0
rw, re = R.projection_region(ra_b - 0.01, dec_c), R.projection_region(ra_b + 0.01, dec_c)
# a tangent plane at 1 arcmin per pixel, plotted as (east, north) with east to the left
loc = TanGrid(ra_b, dec_c, 60.0, 1, 1, 0.0, 0.0)
sky(ra, dec) = (p = world_to_grid(loc, ra, dec); Point2f(-p[2], p[1]))
half = 10.0                                          # arcmin: the patch is 20′ across
# a cell's core is one pixel of its region's frame at one pixel per core
function core_poly(r, i, j)
    f = R.skycell_frame(r, 1); rows, cols = R.skycell_core(r, 1, i, j)
    return [sky(grid_to_world(f, only(rows) + a, only(cols) + b)...) for (a, b) in ((-0.5, -0.5), (-0.5, 0.5), (0.5, 0.5), (0.5, -0.5))]
end
near(r) = [c for c in R.skycells(r) if all(abs.(sky(c.ra_center, c.dec_center)) .< half + 3)]
colw, cole = "#0072B2", "#D55E00"                    # Okabe-Ito blue and vermillion
src = grid_to_world(loc, 1.0, -1.5)                  # 1.5′ east and 1′ north of the center, in both regions' cores
owner = R.skycell_at(src...)                         # (region, i, j)
named = R.parse_skycell("099p72x32y52")              # labeled here, split into tiles on the right

fig = Figure(size = (960, 620), fontsize = 15)
ax1 = Axis(fig[1, 1]; aspect = DataAspect(), xreversed = true, limits = (-half, half, -half, half),
           xlabel = "east (arcmin)", ylabel = "north (arcmin)", title = "Projection regions and their cells")
for (r, col) in ((rw, colw), (re, cole)), c in near(r)
    poly!(ax1, core_poly(r, c.i, c.j); color = (col, 0.12), strokecolor = col, strokewidth = 1.5)
end
poly!(ax1, core_poly(named...); color = (colw, 0.4), strokecolor = colw, strokewidth = 2.5)
text!(ax1, sum(core_poly(named...)) / 4; text = R.skycell_name(named...), align = (:center, :center), fontsize = 11, glowwidth = 2, glowcolor = :white)
lines!(ax1, [sky(ra_b, d) for d in (dec_c - 0.3, dec_c + 0.3)]; color = :black, linewidth = 4, label = "region boundary")
poly!(ax1, core_poly(owner...); color = :transparent, strokecolor = :black, strokewidth = 3, linestyle = :dash,
      label = "the cell that owns the source,\n$(R.skycell_name(owner...))")
scatter!(ax1, [sky(src...)]; marker = :star5, markersize = 20, color = :black, strokecolor = :white, strokewidth = 1, label = "a source in both regions' cores")
text!(ax1, 9.6, 9.6; text = R.region_name(re), align = (:left, :top), color = cole, font = :bold, fontsize = 17, glowwidth = 4, glowcolor = :white)
text!(ax1, -9.6, 9.6; text = R.region_name(rw), align = (:right, :top), color = colw, font = :bold, fontsize = 17, glowwidth = 4, glowcolor = :white)
text!(ax1, 0.4, -9.4; text = "cores of both\nregions overlap", align = (:center, :bottom), fontsize = 12, glowwidth = 3, glowcolor = :white)
# one cell enlarged, with its border widened to be seen (to scale it is 2% of the side)
ins = Axis(fig[1, 1]; width = Relative(0.34), height = Relative(0.34), halign = 0.98, valign = 0.02, aspect = 1,
           limits = (-0.05, 1.05, -0.05, 1.05), backgroundcolor = :white)
hidedecorations!(ins)
poly!(ins, Rect2f(0, 0, 1, 1); color = (:gray, 0.5))
poly!(ins, Rect2f(0.14, 0.14, 0.72, 0.72); color = :white, strokecolor = :black, strokewidth = 2)
text!(ins, 0.5, 0.5; text = "core\n$(round(Int, R.SKYCELL_CORE))″", align = (:center, :center), fontsize = 12)
text!(ins, 0.5, 0.93; text = "border $(R.SKYCELL_BORDER * R.SKYCELL_SCALE)″ (widened)", align = (:center, :center), fontsize = 10)
Legend(fig[2, 1], ax1; framevisible = false, labelsize = 14, rowgap = 0, tellheight = true, tellwidth = false)

# Right: that cell on its region's frame at 0.11″ (2400 px per core), split by memory into four tiles. Two synthetic
# images (2400 px square, 0.11″ pixels, rotated) cover it.
k = 2400
frame = R.skycell_frame(named[1], k); core = R.skycell_core(named[1], k, named[2], named[3])
y0, x0 = first.(core) .- 0.5                        # plotted from the core's corner
yc, xc = (first.(core) .+ last.(core)) ./ 2
function footprint(name, dy, dx, θ, n)
    c = (n + 1) / 2
    to_sky(y, x) = grid_to_world(frame, yc + dy + cosd(θ) * (y - c) - sind(θ) * (x - c), xc + dx + sind(θ) * (y - c) + cosd(θ) * (x - c))
    return ImageFootprint((n, n), to_sky; band = :F146, name)
end
fps = [footprint("image A", 1000, 1100, 15, 2400), footprint("image B", -300, -200, -25, 2400)]
plan = plan_tiles(fps, frame; cores = [core], max_memory = 4.5e8, density = 0, overlap = 150)
# image pixels (rows, cols) to the plot, through the sky and the frame
function img_poly(fp, rows, cols)
    corners = ((first(rows) - 0.5, first(cols) - 0.5), (first(rows) - 0.5, last(cols) + 0.5), (last(rows) + 0.5, last(cols) + 0.5), (last(rows) + 0.5, first(cols) - 0.5))
    return [(p = world_to_grid(frame, fp.to_sky(y, x)...); Point2f(p[2] - x0, p[1] - y0)) for (y, x) in corners]
end
box(rows, cols) = Rect2f(first(cols) - 0.5 - x0, first(rows) - 0.5 - y0, length(cols), length(rows))
t = plan.tiles[4]                                    # the north-west tile
ax2 = Axis(fig[1, 2]; aspect = DataAspect(), limits = (-350, 2750, -350, 2750), xlabel = "frame column (px)", ylabel = "frame row (px)",
           title = "$(R.skycell_name(named...)) split into $(length(plan.tiles)) tiles")
colimg = ("#009E73", "#CC79A7")                      # Okabe-Ito green and purple
for (e, fp) in enumerate(fps)
    poly!(ax2, img_poly(fp, 1:fp.dims[1], 1:fp.dims[2]); color = :transparent, strokecolor = colimg[e], strokewidth = 2.5, label = fp.name)
end
for c in t.cutouts
    poly!(ax2, img_poly(fps[c.image], c.rows, c.cols); color = (colimg[c.image], 0.3), strokewidth = 0, label = "pixels of $(c.name) that tile 4 reads")
end
for (n, tile) in enumerate(plan.tiles)
    poly!(ax2, box(tile.core...); color = :transparent, strokecolor = :black, strokewidth = 1.5)
    text!(ax2, Point2f(mean(tile.core[2]) - x0, mean(tile.core[1]) - y0); text = "tile $n", align = (:center, :center), fontsize = 15, font = :bold)
end
poly!(ax2, box(core...); color = :transparent, strokecolor = :black, strokewidth = 3.5, label = "the cell's core")
poly!(ax2, box(t.padded...); color = :transparent, strokecolor = :black, strokewidth = 2.5, linestyle = :dash, label = "tile 4 with its ring")
Legend(fig[2, 2], ax2; framevisible = false, labelsize = 14, rowgap = 0, tellheight = true, tellwidth = false)
```

```@example plan_layout
fig # hide
```

*Left: a 20′ patch of sky, north up and east left, where projection regions 108p72 and 099p72 meet (thick line). Each region has its own lattice of cells, tilted against its neighbor's. Near the boundary the two regions' cell cores overlap, and a source there (the star) belongs to the cell of the region whose bounds hold it (dashed). The inset shows one cell: its 264″ core and the 5.5″ border it shares with its neighbors, widened here so it can be seen. Right: cell 099p72x32y52, split by a memory budget into four tiles. Tile 4's ring (dashed) reaches into its neighbors. For each of two synthetic images, the plan records the range of the image's pixels that tile 4 reads (shaded); `plan` itself reads no pixels.*

The cells are the skycells of the [Roman skymap](https://roman-docs.stsci.edu/data-handbook/wfi-data-levels-and-products/skymap-tessellation),
for every instrument. The skymap is a fixed tessellation of the whole
sky into projection regions of about 3.2°, each divided into skycells of 4.6′; the archive's Roman mosaics are stored
on the same cells. A cell is a skycell's *core*: its central 4.4′ (264″) square, without the border it shares with its
neighbors. Cells are named by their skycell (`270m27x71y50`), and regions by their tangent point's rounded RA and Dec
(`270m27`, the start of their skycells' names). They follow the CRDS reference `roman_wfi_skycells_0002.asdf`, whose
cells' pixel x runs west, as on the sky.

A source belongs to the cell whose core holds it, so catalogs from different runs, programs, or plans of the same sky
divide it the same way. Within a projection region, the cells' cores tile the sky without overlapping; neighboring
cells overlap only by their borders. Two neighboring projection regions have separate lattices, and the cells along
each region's edge reach past its bounds, so near the boundary the cores of the two regions' cells overlap. A source
there belongs to the projection region whose bounds hold it, and to that region's cell whose core holds it. In rare
spots near a region's edge at high declination, that region has no cell there; the source then belongs to the
neighboring region's cell that holds it.

Each region is planned on its own *frame*: its tangent plane, north up, with pixels laid out so that every core is a
whole number of frame pixels. Neighboring cells' tiles then stitch exactly. A region is small enough for its tangent
plane to stay accurate, which one plane over a large program would not be. Positions on the frame are `u` and `v`; the
fit itself runs in each image's own pixels. Detection and the pixel-level products are on a grid finer than the frame by
`[detection].detection_oversampling` (2 by default; `[photometry.joint.detection]` overrides it).

The frame has *one* fixed scale for the whole run, so every region's frame and products share it. By default it is the finest
pixel scale among the run's images, each measured at its center. Excluded
images count too, so that adding or removing an exclusion doesn't change the frame, and so every tile. Images with
coarser pixels lose nothing, since they are fitted in their own pixels. The scale is always rounded to 264″/n for a
whole number n of pixels per core (Roman's 0.11″ is n = 2400). The products line up with the archive's Roman mosaics
(0.055″ pixels) when the frame's scale divided by the detection oversampling is 0.055″ times or divided by a whole
number.

A *tile* is a cell, or part of one, padded by a ring (`overlap`) so that sources near its edge see all their data.

## Tiles and memory

A cell is fitted as one tile unless its estimated peak memory exceeds `max_memory`. Then it is split evenly into the
fewest tiles that fit, none narrower than the ring. The estimate counts the image pixels the tile reads, and its sources and
their pairs, in `photometry joint`'s `precision`. The sources come from `density`: by default the `photometry image`
catalogs' density over the tile (in each part of it, the densest image there), times `density_factor`, since the joint
fit finds more sources than any single image.

The backend a cell is fitted on is not fixed by the plan ([Backend and precision](@ref cli_backend)): with a `backend`
list, any node can fit any cell. So each tile must fit every kind of backend in `photometry joint`'s `backend`, each against its own
budget, since a GPU's estimate is its device memory and the CPU's is the host's. `max_memory` gives one budget for
every kind, or one per kind, `{gpu = "22GB", cpu = "56GB"}`, each for the smallest device of that kind the cells may
be fitted on.

The CPU's estimate covers the whole process, so its budget can be the memory a job is given. Besides the tile's fit,
it counts the tile's products and the `spike_ratio` column's tables, the cell's images, which `photometry joint` loads
whole and keeps for all of the cell's tiles (8 bytes per pixel, about 0.13 GB for each Roman detector image, plus its
PSF), and 4 GB for Julia itself and the rest. A cell
whose images alone exceed the budget cannot be fitted on the CPU within it, however it is tiled, and `plan` says so.
A GPU's estimate counts only its own memory. The host memory of a GPU node is not budgeted, and on a machine whose
GPU shares the host's memory (Apple silicon) the process needs room beyond the GPU's budget.

`max_memory` is set by hand: the plan is often made on a login node, not the nodes that fit, and on a personal computer
other programs share the memory. Without it every cell is one tile, and a deep cell can need more than a GPU holds
(about 15 to 17 GB on Roman's deepest fields so far). The record lists each cell's estimates, to choose a value from.

## Configuration

Every key at its default; all are optional.

```toml
[plan]
# skycells = "all"                        # or names: ["270m27x71y50", ...]
# area = {cone = [270.1, -27.5, 5.0]}     # instead of skycells: the cells it touches ([query].area's form)
# frame_scale = 0.11                      # default: the finest of the images' scales
# max_memory = "16GB"                     # or {gpu = "22GB", cpu = "56GB"}; default: none, every cell one tile
# density = "catalogs"                    # or a number of sources per frame px²
# density_factor = 1.3
# overlap = "auto"
# psf = "photometry/image/{name}/psf.fits"
# apply_flux_scales = true
# exclude = ["r0061_wfi02_f146_cal"]      # or a file's path, one name per line

[photometry.joint]                        # read by plan: what the plan carries and the backends it estimates for
# products = []
# columns = []
# backend = "gpu"                         # for example; if unspecified, the run-wide backend
# precision = "float32"                   # for example; if unspecified, the run-wide precision
```

| Key | Default | Meaning |
|:--|:--|:--|
| `skycells` | `"all"` | the cells to report: skycell names, or `"all"`, every skycell an image reaches |
| `area` | none | the area to report, as `[query].area` gives it (`{cone = [ra, dec, radius]}`, radius in arcmin, or `{polygon = [[ra, dec], ...]}`): the skycells it touches, whole |
| `frame_scale` | the finest of the images' | arcsec per frame pixel, rounded to 264″/n (a message says when that changes it) |
| `max_memory` | none | the most memory a tile may need: bytes, or a string with a unit (`B`, `MB`, `MiB`, `GB`, `GiB`, `TB`, `TiB`; `"22GB"` is 22 × 10⁹ bytes, `"22GiB"` 22 × 2³⁰, 7% more), for every backend, or a table by kind, `{gpu = ..., cpu = ...}` |
| `density` | `"catalogs"` | sources per frame px² for the estimate: a number, or `"catalogs"`, from the `photometry image` catalogs |
| `density_factor` | `1.3` | with `"catalogs"`: the joint fit's sources per source of the richest image |
| `overlap` | `"auto"` | the ring, in frame px: `"auto"` is the reach of a core pixel's inputs (the background mesh, and the PSF stamps read from the images' ePSFs) |
| `psf` | `"photometry/image/{name}/psf.fits"` | each image's ePSF, in a [PSF format](@ref cli_psf_files): a path, relative to `run_dir`, in which `{name}`, `{band}`, and `{detector}` are replaced by the image's |
| `apply_flux_scales` | `true` | give each image the flux scale `register` measured; `false` gives every image 1 |
| `exclude` | none | images left out of every tile: names, or the path of a text file with one name per line (as [`register`'s](@ref cli_register)) |

From `[photometry.joint]`, `plan` reads the fit's `products`, its catalog's `columns`, and its `precision`, which it
carries; the `backend` list, whose kinds (CPU, GPU) each need a budget; and the fitting options, `[loop]`, `[fit]`, and
`[detection]` with their overrides in `[photometry.joint.loop]` and so on. Set at most one of `skycells` and `area`.

Tips:

- **To fit part of a program**, name its cells in `skycells`, or give an `area`. A named cell no image reaches is
  reported as uncovered: it has no tiles. The record's fraction of each image inside the target shows which images
  barely reach it, to leave out of a later run's image list before `photometry image`, where they cost runtime unnecessarily.
- **For a cluster with GPUs**, set `max_memory` per kind, each for the smallest device of that kind, a little under its
  memory. A tile that runs out of memory fails, and the record's estimates show what to raise or lower.
- **To leave an image out of the joint fit** but keep it in the run, add it to `[plan].exclude`. Each stage's `exclude` is
  its own, and `plan` doesn't inherit `register`'s:

  | Where it is listed | What the image is left out of | What still happens to it |
  |:--|:--|:--|
  | `[register].exclude` | the astrometric solve: its stars constrain no other image | it gets a map, fitted after the solve against the others, and a flux scale; the joint fit uses it |
  | `[plan].exclude` | every tile: `photometry joint` never fits it, so no cell's catalog has its light | `photometry image` and `register` process it; each plan lists it as excluded in its image table |
  | not in `[images].list` | every stage | nothing |

  An image `register` leaves out of its solve (a guiding failure, say) is still fitted jointly unless it is also in
  `[plan].exclude`.
- **`overlap`** below the `"auto"` value is accepted with a warning, for studies of tile boundaries.

## [Each image's calibration](@id cli_plan_calibration)

The plan carries what the earlier stages decided for each image, so that the fit reads nothing else:

- **Its ePSF**: the file `psf` names, by path and content hash, with its format, and for a Roman CRDS ePSF file, which
  of its PSFs is used (`[photometry.image.psf]`'s `spectral_type`, `defocus`, `ipc`, and `pixel_integration`).
- **Its astrometric map**: `register`'s (`register/astrometry/<image>.toml`) when that stage has run, otherwise
  `photometry image`'s `astrometry.toml`, by path and content hash, and which one it is. With no reference configured,
  every image's file WCS is used as it is ([using the files' WCSs](@ref cli_astrometry_none)).
- **Its flux scale**: ``10^{-0.4\,\mathrm{dmag}}`` from `register`'s `images.parquet` (1, with a warning, where `dmag`
  is `NaN`), or 1 without `register` or with `apply_flux_scales = false`.
- **The image file's content hash** ([images as inputs](@ref cli_image_inputs)), so that a file reprocessed under the
  same name changes the tiles it reaches.

These enter the identity hash of each tile using the image, so a re-registered or re-refined image changes exactly the
tiles it reaches, and only their cells are fitted again. The plan names each image, not its path: `photometry joint` finds
the file through `[images].list`, so a plan does not depend on where the data are mounted.

## [The fit's options](@id cli_plan_options)

The plan carries the joint fit's options, so that every tile and cell is fitted with the same ones and a cell's fit needs
nothing but the plan: the fitting options, the products, the catalog's columns, the precision, and the options of the
loaders the run may use (`[images.roman]` and so on), which set how the images' pixels are loaded. `photometry joint`
takes them from the plan, not from the configuration. Changing one makes the plan stale, and with it every tile.

The plan says what is computed; the configuration and the machine say where. So `precision` is in the plan, and the
backend is not: each process reads its backend from the configuration on the machine it runs on. `plan` reads the
`backend` list only for its estimates, but changing it makes the plan stale, since it can change the tiling. Changing
`precision` changes every tile's identity hash, so every tile is fitted again.

## [Outputs](@id cli_plan_outputs)

```
<run_dir>/plan/
  record.toml            the stage's record: the estimates, each image's fraction inside the target, ...
  run_cells.toml         every cell of the run, numbered across the regions; photometry joint --cell c takes this number
  270m27/                one plan folder per projection region, written by write_plan
    plan.toml            the index: the plan table, the image table, the excluded images, the cells, and one row per tile
    cells.toml           the region's cells, each with its tiles and the shards holding them
    tiles/shard_1.toml   each tile's pixel ranges in each image: a cell's fit reads only its shards
```

`<run_dir>/plan/`:

| File | Content |
|:--|:--|
| `run_cells.toml` | every cell of the run, numbered from 1 across the regions, the regions in name order and each region's cells in name order (by `x`, then `y`), so that consecutive cells are neighbors: its `region`, its number there (`region_cell`), its name (`cell`), its number of `tiles`, and whether it is `uncovered`; and each region's plan hash. The named cells of regions that no image the plan fits comes near are numbered with the others, uncovered and with no tiles. `photometry joint --cell c` takes this number (or the name), so one job array covers every region |
| `<region>/` | the region's plan folder (below), named by the region (`270m27`) |
| `record.toml` | as every stage's ([How Runs Work](@ref cli_runs)), plus the frame's scale and pixels per core, per region its cells, each with its tiles, whether it is uncovered, and its tiles' memory estimates by kind, and per image the fraction of its footprint inside the target, its map's source, and its flux scale |

A region's plan folder, written by [`write_plan`](@ref CrowdPhot.Joint.write_plan):

| File | Content |
|:--|:--|
| `plan.toml` | the index: the region's frame, the options, the products, the bands, the overlap, the image table with each image's calibration, the excluded images, the cells (each with its name, core, and whether it is uncovered), and one row per tile with its core, padded and offset ranges, cell, memory estimates, shard, and identity hash; no pixel ranges. Its `meta` table, in every tile's identity hash, holds the precision and the loaders' options; its `info` table, in none, holds the region's name and the skycells reference the cells' names follow |
| `tiles/shard_<k>.toml` | up to 256 tiles each, with the pixel ranges each reads in each image (the `cutouts` table) and everything their fits need: a cell's fit reads only its shards |
| `cells.toml` | the region's cells: each one's name, its tiles, and their shards |

**A plan is written once and never edited.** Its files record decisions that later stages rely on: each cell's joint
fit reads its tiles from them, and a finished cell is matched to its tiles by their identity hashes. To change a plan,
change the configuration or the plan's inputs and run `plan` again (with `--rerun-stale`, since the change makes the
finished plan stale). `plan` writes a new plan folder, and the tiles the change didn't affect keep their identity
hashes, so their cells' finished outputs are still used. An edited plan file no longer matches its hash, and a stage that
reads it stops with an error.

Each file carries a hash of its content, checked when it is read. A cell that no image reaches has no tiles;
a named cell in a region that no image the plan fits comes near (within 10°) has no plan folder, and `run_cells.toml`
and the record list it as uncovered.

**Re-planning while cells are fitted is not supported.** A re-plan replaces the plan folder and can renumber the
cells, and a `photometry joint` process from the old plan that is still queued or running is not tied to the new one.
Nothing is corrupted: a process reads the plan current when it starts, one that reads parts of two plans stops with an
error, since every plan file carries its plan's hash, and a cell's output is identified by its tiles' identity hashes,
not by its number. To re-plan,
cancel the run's queued and running `photometry joint` jobs, re-plan, and submit the jobs again; finished cells whose
tiles the re-plan did not change are kept and skipped.

**Pixel indices.** The plan's pixel positions are 1-based; [How Runs Work](@ref cli_runs) describes them.
