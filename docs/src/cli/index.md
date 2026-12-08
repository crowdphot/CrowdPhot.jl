# [Command-Line Interface](@id cli)

!!! warning "Design, partly implemented"
    This section is the contract the command-line interface is being built to. The rules on this page, the
    commands `check` and `backends`, and the stages [`query`](@ref cli_query),
    [`photometry image`](@ref cli_photometry_image), [`register`](@ref cli_register), [`plan`](@ref cli_plan), and
    [`photometry joint`](@ref cli_photometry_joint) are implemented, each with the limits its page lists. `merge` and
    `report` are not built yet.
    Items marked **Open** are not decided.

CrowdPhot runs as a sequence of *stages*, each of which can be run from the command line. A stage reads its inputs
from disk and writes everything the next stage needs, so a run can be driven from any language: a shell script,
Python, or a SLURM job array. The same stages are Julia functions in the package; a command is a thin wrapper around
its function and gives the same results.

## Stages

| Command | What it does | How it runs |
|:--|:--|:--|
| `crowdphot query` | the reference catalog (Gaia) for the run's area, from a TAP service ([page](@ref cli_query)) | once for the run |
| `crowdphot photometry image` | photometry of each image alone, with PSF refinement and, given a reference catalog, astrometry ([page](@ref cli_photometry_image)) | per image |
| `crowdphot register` | registration across the images, from their single-image catalogs ([page](@ref cli_register)) | once for the run |
| `crowdphot plan` | the tile plan of a joint fit ([page](@ref cli_plan)) | once for the run |
| `crowdphot photometry joint` | the joint fit of all images, tile by tile ([page](@ref cli_photometry_joint)) | per job (one cell) |
| `crowdphot merge` | each cell's catalog and products from its tiles | per cell |
| `crowdphot report` | the status of every unit | |

```@setup cli_pipeline
using CairoMakie

# Okabe-Ito blue (built stages), vermillion (optional stages), and gray (planned stages)
c_built, c_opt, c_plan, ink = "#0072B2", "#D55E00", "#888888", "#222222"
stages = [
    (name = "query", mode = "once for the run", kind = :optional, note = ("optional: runs only to fetch", "Gaia as the reference"),
     out = ("query/gaia_dr3/", "catalog.parquet: the Gaia catalog")),
    (name = "photometry image", mode = "per image: --image k or --task i/n", kind = :built,
     out = ("photometry/image/<image>/", "catalog.parquet, psf.fits, and astrometry.toml (with a reference)")),
    (name = "register", mode = "once for the run", kind = :optional, note = ("optional: runs only with an", "astrometric reference"),
     out = ("register/", "astrometry/<image>.toml (maps) and images.parquet (flux scales)")),
    (name = "plan", mode = "once for the run", kind = :built,
     out = ("plan/", "run_jobs.toml and one plan folder per region")),
    (name = "photometry joint", mode = "per job: --job j or --task i/n", kind = :built,
     out = ("photometry/joint/tiles/<hash>/", "one result per tile")),
    (name = "merge", mode = "per cell: --cell c or --task i/n", kind = :planned,
     out = ("merge/cells/<cell>/", "each cell's catalog and products")),
]

W, bh, gh, ih, g0 = 800, 52, 54, 36, 34          # width, stage box height, gap height, input box height and gap
H = 16 + ih + g0 + length(stages) * (gh + bh)
x0, x1 = 120, 400                                # stage boxes' left and right edges
cx = (x0 + x1) / 2
fig = Figure(size = (W, H), figure_padding = 0, fontsize = 14)
ax = Axis(fig[1, 1]; limits = (0, W, 0, H))
hidedecorations!(ax); hidespines!(ax)

# an arrow from p along d, its tip at p + d
function arrow!(p, d; color = ink, linestyle = :solid)
    u = d / hypot(d...)
    lines!(ax, [p, p + d - 8u]; color, linewidth = 1.6, linestyle)
    scatter!(ax, [p + d - 5u]; marker = :utriangle, markersize = 12, color, rotation = atan(u[2], u[1]) - pi / 2)
end

# the input: the image files, read by every stage but merge
ytop = H - 12
poly!(ax, Rect2f(x0, ytop - ih, x1 - x0, ih); color = (ink, 0.06), strokecolor = ink, strokewidth = 1.2)
text!(ax, cx, ytop - ih / 2; text = "the image files, listed in [images].list", align = (:center, :center), color = ink)
text!(ax, x1 + 16, ytop - ih / 2; text = "read by every stage except merge", align = (:left, :center), color = ink, font = :italic, fontsize = 13)
tops = [ytop - ih - g0 - (k - 1) * (gh + bh) for k in eachindex(stages)]   # each stage box's top
boxmid, gapmid = tops .- bh / 2, tops .- bh .- gh / 2                   # mid-heights of each box and the gap below it
for (k, s) in enumerate(stages)
    planned = s.kind === :planned
    col = planned ? c_plan : ink
    yb = tops[k]
    arrow!(Point2f(cx, yb + (k == 1 ? g0 : gh)), Point2f(0, -(k == 1 ? g0 : gh)); color = col, linestyle = planned ? :dash : :solid)
    edge = planned ? c_plan : s.kind === :optional ? c_opt : c_built
    poly!(ax, Rect2f(x0, yb - bh, x1 - x0, bh); color = (planned ? c_plan : c_built, planned ? 0.08 : 0.14), strokecolor = edge,
          strokewidth = 1.8, linestyle = planned ? :dash : :solid)
    text!(ax, cx, yb - 17; text = s.name, align = (:center, :center), font = :bold, fontsize = 17, color = col)
    text!(ax, cx, yb - 38; text = s.mode, align = (:center, :center), fontsize = 13, color = col)
    note = planned ? "planned, not built yet" : s.kind === :optional ? join(s.note, "\n") : ""
    text!(ax, x1 + 16, yb - bh / 2; text = note, align = (:left, :center), color = edge, font = :italic, fontsize = 13)
    # the files this stage writes, beside the arrow below it
    text!(ax, cx + 14, gapmid[k]; text = rich(rich(s.out[1]; font = :bold), "\n", s.out[2]), align = (:left, :center), fontsize = 13, color = col)
end
arrow!(Point2f(cx, tops[end] - bh), Point2f(0, -gh + 10); color = c_plan, linestyle = :dash)

# outputs read past the next stage: the Gaia catalog by register, and photometry image's files by plan
for (from, to, xa) in ((1, 3, 70), (2, 4, 40))
    pts = Point2f[(cx, gapmid[from]), (xa, gapmid[from]), (xa, boxmid[to])]
    lines!(ax, pts; color = :white, linewidth = 7)  # a gap where the two paths cross
    lines!(ax, pts; color = ink, linewidth = 1.6)
    arrow!(Point2f(xa, boxmid[to]), Point2f(x0 - xa, 0))
end
scatter!(ax, Point2f[(cx, gapmid[1]), (cx, gapmid[2])]; color = ink, markersize = 7)
```

```@example cli_pipeline
fig # hide
```

*The stages of a run, in order, with how each one runs and the main files it writes under `run_dir`. Each arrow carries a stage's outputs to the stages that read them: `register` also reads the Gaia catalog from `query`, and `plan` also reads each image's PSF, catalog, and, when `register` has not run, astrometric correction from `photometry image`. The orange stages run only with an astrometric reference; without one, each image's file WCS is used as it is. The gray, dashed stages are planned and not built yet.*

`photometry image` stands alone: its outputs are finished per-image catalogs. The later stages build a joint
catalog from them.

## Invocation

```
crowdphot <command> <config.toml> [--image k | --job j | --cell c | --task i/n] [--rerun-stale | --keep-stale]
```

Without a unit, a command runs every unit of its stage and skips those already finished. With one, it runs only
that unit, as a job-array task does. `--rerun-stale` and `--keep-stale` choose what happens to finished units that
no longer match the configuration ([stale units](@ref cli_stale)). `--image` takes either the image's 1-based
index in the run's image list (a value of digits only, as a SLURM `--array=1-100` gives) or its name (anything
else). The index counts the whole list, so `--image 7` is the list's seventh image even when a stage leaves some
images out. To run without any network access (on compute nodes, after downloading a run's references), set the
environment variable `CROWDPHOT_OFFLINE=1` ([Working offline](@ref reference_data_offline)).

`--task i/n` makes the process task `i` of `n` tasks that divide a stage between them, with `i` from 1 to `n`. Of the
stage's `N` units (the images of `photometry image`, the jobs of `photometry joint`, the cells of `merge`), task `i`
takes a block of consecutive ones, `(i - 1)N/n + 1` to `iN/n` (rounded down), in the order of the run's image list, of
`run_jobs.toml`, or of the cells. A block keeps neighbors together: in `photometry joint`, a task's next job is a
neighboring cell whose images are mostly loaded already. A task skips its finished
units and claims each one it works on (below), so it can be run again after a failure, and alongside other processes
running the same stage. `--task` serves job arrays, whose `n` tasks then divide the stage without contending for the
same units. `--image`, `--job`, `--cell` and `--task` are exclusive.

Two commands are not stages:

| Command | What it does |
|:--|:--|
| `crowdphot check <config.toml>` | reads the configuration and reports every problem it finds in it: unknown keys, wrong types, conflicting keys, a missing required key, fitting options the fitter would refuse. It also shows the fitting options that differ from the defaults, for each stage, and what each backend resolves to on this machine (shown, not checked: a cluster's login node may lack the GPUs its compute nodes have) |
| `crowdphot backends [<config.toml>]` | what this machine offers: the CPU, each GPU vendor's device and its memory, and what `"gpu"` resolves to; with a configuration, what its backends resolve to here, by the same code every stage uses |

`crowdphot --help` lists the commands, and `crowdphot --version` gives the versions of the command line, CrowdPhot and
Julia. A mistake in what the user gave (the configuration, an input) is one line, `crowdphot: error: ...`, and exit
code 1; a mistake in the command line itself shows the usage, with exit code 2. An error of CrowdPhot's own is shown
with its stack trace, as an error that stops a command is with `CROWDPHOT_DEBUG=1`. A command whose units ran, some of
them failing, reports each failure (an error of CrowdPhot's own with its trace) and exits with code 1.

### [Installing](@id cli_install)

The command line is the package CrowdPhotCLI, an app of Julia's package manager (Julia 1.12 or later), kept in the
same repository as CrowdPhot. It installs the command `crowdphot` into `~/.julia/bin`, which must be on the `PATH`:

```
pkg> app add CrowdPhotCLI
pkg> app update CrowdPhotCLI
```

The app has an environment of its own, with CrowdPhot and the GPU packages (CUDA.jl, AMDGPU.jl and Metal.jl), so it
does not depend on, or change, any project's. `app update` brings in a newer CrowdPhot within CrowdPhotCLI's compat
without a new release of the command line. A local development clone installs with `pkg> app develop path/to/CrowdPhot.jl/CrowdPhotCLI`.
Using CrowdPhot from Julia is an ordinary `Pkg.add("CrowdPhot")`, which installs neither the command line nor the GPU
packages.

### [Threads](@id cli_threads)

By default, `crowdphot` runs with Julia's automatically chosen number of threads (on a SLURM cluster, the task's
allocation). Arguments before a `--` go to Julia, so `crowdphot -t 4,1 -- photometry image config.toml` runs with 4
threads for the work and 1 interactive thread, which the stages that run in parallel need for their claims: without
one (`-t 1`, or `-t N,0`), they stop with an error. `JULIA_NUM_THREADS` has no effect on `crowdphot`. Each unit's
record states the threads it ran with. BLAS (the linear algebra library) runs on one thread: the stages parallelize
over their own work with Julia's threads, and BLAS's own threads would compete with them for the cores (fitting
images in parallel measured 31% faster with BLAS on one thread).

### [Messages](@id cli_messages)

A stage's results are its file outputs. The progress updates it prints while it runs go through Julia's logging to
the terminal's diagnostic stream, *stderr*. `check` and `backends` print
their reports to *stdout*, so `crowdphot check config.toml > report.txt` saves the report alone. Redirecting stdout
therefore captures none of a stage's progress update messages; to keep them in a file, redirect stderr too:

```bash
crowdphot photometry image config.toml > run.log 2>&1    # both streams in run.log
crowdphot photometry image config.toml 2> run.log        # the messages alone
```

`2>&1` sends stderr wherever stdout goes at that point, so it must come after `> run.log`. On a SLURM cluster, a
job's log (`--output`) holds both streams by default; only `--error` gives stderr a log of its own. Either way, each
unit's record keeps the warnings it gave.

## Configuration

One configuration file holds every option of a run. Each command reads the tables it uses; no stage needs a runner
that knows the others.

```toml
run_dir = "runs/field1"
backend = ["gpu", "cpu"]      # where the fits run: the first of these that works
precision = "float32"

[images]                      # the run's images, read the same way by every stage
list = "images.txt"
data_dir = "data"
loader = "auto"

[images.roman]                # the loader's options
dq_flags = ["DO_NOT_USE", "SATURATED"]

[astrometry.reference.gaia_dr3]   # the astrometric reference
g_max = 20.5

[loop]                        # fitting options every stage starts from
max_iter = 20

[fit]
fit_rad = 3

[photometry.image.loop]       # one stage's overrides
min_growth = 0.002
```

**Notation.** These pages name a table by its full path in brackets, as its TOML header would be: `[images]`,
`[photometry.image.loop]`. A key is written with its table, `[images].list`, or, in a table of options, as a bare
name (`list`), a key of the table that section describes.

- The file is TOML. TOML has no null: the string `"nothing"` stands for `nothing` wherever an option allows it.
- A relative path in the file is relative to the folder the file is in, wherever the command is run from, unless the
  key says otherwise (`[plan].psf`'s template is relative to `run_dir`).
- A missing key takes its default, except the keys marked required (`run_dir`, `backend`, `precision` and
  `[images].list`). An unknown key, or a value of the wrong type, is an error naming the key, in each table the
  command reads. Every command also checks the top level, so a misspelled table name is caught whatever is run, and
  `crowdphot check` reads every table it knows (a stage not yet built: only its backend, precision and fitting
  options).
- Two keys that make the same choice in different ways (`file` and `model` of `[photometry.image.psf]`, say) are an
  error naming both: which one was meant can't be told.
- A key that the chosen mode ignores (`kernel_rad` with `[detection].method = "dolphot"`, say) gives a warning naming
  the key, the table it was set in and why it has no effect, and the run goes on. Only keys written in the file are
  checked, so a default never warns. An ignored key is left out of the options the stage records, written or not, so
  changing it does not make a finished unit [stale](@ref cli_stale). So far these are `kernel_rad` unless
  `[detection].method` is `"matched_filter"`, and with the matched filter, whose aperture is its box and which
  computes no χ², `aperture_rad_fwhm`, `chi2_rad_fwhm` and `model_error`.
- Option tables mirror the Julia option types (`JointLoopOptions`, `JointFitOptions`, `JointDetectionOptions`,
  `PSFRefineOptions`), and are read by the same code that reads a plan file's options, so the two can't differ.
  The reference of every key, type and default will be generated from those types. The fitter's own checks of its
  options (an `accept` or a PSF refinement `gauge` it doesn't know, say) run when the configuration is read, so a
  mistake shows before any work.

**Run-wide settings**, at the top level:

| Key or table | Meaning |
|:--|:--|
| `run_dir` | required: the run folder, the root of every output ([below](@ref cli_run_folder)) |
| `backend` | required: where the fits run ([below](@ref cli_backend)). A stage may set its own |
| `precision` | required: `"float32"` or `"float64"`, the floating-point type of the fits ([below](@ref cli_backend)). A stage may set its own |
| `[images]` | `list`, a text file of image paths, one per line (required); `data_dir`, the folder paths are relative to (default `""`); `loader`, how each image's loader is chosen (`"auto"`, the default: by the file's content; or a loader's name for every image) ([Images](@ref cli_images)) |
| `[images.<loader>]` | each loader's options, for the images it reads ([Loaders](@ref cli_loaders)) |
| `[astrometry]` | how the images are tied to an astrometric reference: the reference (`[astrometry.reference.gaia_dr3]`, for example) and the options of the fits ([Astrometry](@ref cli_astrometry)). Without a reference, no stage fits astrometry, and every image's file WCS is used as it is ([using the files' WCSs](@ref cli_astrometry_none)) |
| `fit_proper_motions` | `true` (the default) or `false`: where the images span two or more epochs, fit each star's motion, in `register` ([Stars' motions](@ref cli_register_motions)); `photometry joint` fits one position per star; `false` keeps every star fixed |
| `[loop]`, `[fit]`, `[detection]` | the fitting options every fitting stage starts from |

The images and their loader are run-wide because every stage that reads pixels (`photometry image`, `photometry
joint`) must read them the same way: the same masks, the same errors. The astrometric reference and the fit
options are run-wide because `photometry image` and `register` both use them.

**Stage tables** (`[photometry.image]`, `[register]`, ...) hold each stage's own settings, and its overrides of the
fitting options in subtables of the same names (`[photometry.image.loop]` overrides single keys of `[loop]`, and so
on). A stage's options start from the defaults of its Julia function, which are those of the Julia option types;
then the top-level tables apply; then its own tables. Each stage writes its fully merged options into its record, so
the options a stage used are always stated in one place.

Tables merge key by key, including the tables of options inside them (`[loop.background]`): a
stage's `[photometry.image.loop.background]` that sets `bkg_box_size` keeps the run-wide `bkg_estimator`. An option
whose value is itself a table, such as `band_weights` or an estimator given with its parameters (`{type =
"MMMBackground", median_factor = 3.0}`), is one value, and a stage's table replaces it whole: the parameters of two
estimators are never mixed.

A table exists at the top level only when more than one stage uses it. For example, PSF refinement is configured in
`photometry image` alone (`[photometry.image.psf.refine]`): `photometry joint` fits with the ePSFs that stage
refined but does not refine further.

### [Backend and precision](@id cli_backend)

Both are required, since they decide how fast a run is and how much memory it needs, and are best chosen, not
defaulted. Both are run-wide, and a stage may set its own (`[photometry.image].backend`, say).

`backend` is a name or an ordered list of names; a unit uses the first that works on the machine it runs on:

| Name | Runs on |
|:--|:--|
| `"cpu"` | the CPU, with Julia's threads ([Threads](@ref cli_threads)) |
| `"gpu"` | a GPU of any vendor: among the vendors present whose package works, the one whose device has the most memory |
| `"cuda"`, `"amdgpu"`, `"metal"` | that vendor's GPU |

A single name, or a list of one, is strict: `backend = "gpu"` on a machine without a GPU is an error, so a run never
drops to the much slower CPU path unasked. A list states the fallback: with `backend = ["gpu", "cpu"]`, a unit on a
machine without a GPU runs on the CPU, with a warning. Each unit's record states the backend it ran on.

`"gpu"` takes the device with the most memory because a machine with GPUs of two vendors most often pairs integrated
graphics with a dedicated GPU, and the larger memory picks the dedicated one. Where that picks the wrong one (Metal's
memory, shared with the system, can be the larger), name the vendor instead. Each vendor's device is its package's
default device (the first, for CUDA). Which vendors' GPUs are present is read from the operating system, without
loading any package, and only the packages of the vendors found are loaded (for a vendor's name, that vendor's
alone); where the operating system can't tell (Windows), the vendors' packages are loaded to find out.

The backend is resolved when the first unit that has work starts, so a command with nothing left to do needs no GPU
and loads no GPU package. A backend that is not available stops the command with one error, before any unit runs.

On the CPU, the kernels are compiled by PoCL at run time, and PoCL keeps the compiled kernels in a cache on disk that
it never prunes. The command line puts that cache inside the run, in `<run_dir>/.cache/pocl/`, so the run's units
share it and it goes away with the run, unless `POCL_CACHE_DIR` is already set in the environment.

`precision` is `"float32"` or `"float64"`, whichever backend runs. The fits are mostly limited by memory, and `"float32"`
halves it; `"float64"` serves validation. Positions on the plan's frame stay in `Float64` either way. Metal has no
`Float64`, so a `backend` naming `"metal"` with `precision = "float64"` is an error.

Unlike `backend`, `precision` changes the results: it is part of what is computed, not where. So the joint fit's
precision is written into the plan and into each tile's identity hash, like the fit's options: a plan has one
precision, so a cell's tiles are never fitted at different ones, and changing it gives every tile a new hash, so the
new results are written beside the old, which are kept ([orphaned](@ref cli_orphans)) and used again if the precision
is changed back. In the other stages that fit (`photometry image`), changing it makes finished units stale.

Results on different backends agree to rounding, which the multipass fit can grow into small catalog differences
([Reproducibility](@ref reproducibility)): a run that mixed backends is not bit-for-bit reproducible on one, and its records say which unit
ran where.

## [The run folder](@id cli_run_folder)

`run_dir` is the run's output folder, required (a relative path is relative to the configuration's folder). Every
stage writes into its own subfolder of it, with a fixed name, so each command finds the previous stage's outputs
without being told. An explicit path in the configuration overrides it.

```
<run_dir>/
  query/<catalog>/              the reference catalog
  photometry/image/<image>/     one folder per image, named by the image's name
  register/
  plan/                         the plan folder
  photometry/joint/tiles/<hash>/   one folder per tile, named by its identity hash
  merge/cells/<cell>/           one folder per cell
  images/<image>.toml           each image file's content hash, size and modification time ([below](@ref cli_image_inputs))
  .cache/pocl/                  the CPU backend's compiled kernels (above), unless POCL_CACHE_DIR is set
```

A stage's folder follows its configuration table: `[photometry.image]` writes into `photometry/image/`.

Joint results are kept per tile, not per job: a job only groups tiles for scheduling, and may run several, so the
tile is the unit a result belongs to. Naming a tile's folder by its identity hash means a tile that a re-plan leaves
unchanged already has its result, and is skipped as finished.

A cell's folder is named by its skycell, for every instrument (`merge/cells/270m27x71y50/`).
`merge/cells/` leaves room for merges over larger areas beside it.

## Images

The run's images and how they are named are on their own page, [Images](@ref cli_images), and the loaders that
read them for every stage under [Loaders](@ref cli_loaders). Every stage that reads an image file counts it as an
input: a file reprocessed under the same name makes every output made from it stale ([below](@ref cli_stale)).

## [What a run guarantees](@id cli_guarantees)

- **A run resumes.** Rerunning a command skips the units that finished, so a run picks up again after a crash, a
  cancellation, or a time limit. A unit's output appears only once it is complete.
- **Units can run at once.** Several processes can run the same stage together, on one machine or a cluster's
  nodes, without redoing each other's work.
- **Nothing goes silently stale.** If a stage's options or its inputs change, the finished outputs they affect are
  stale, and the command stops and says what changed ([below](@ref cli_stale)).
- **Failures are recorded.** A unit that fails leaves a record of its error beside its output, and a redo that fails
  leaves the old output in place.
- **Nothing is deleted for you.** Outputs that the current run no longer uses are kept, since they can take hours to
  remake.

[How Runs Work](@ref cli_runs) describes how a run does all this.

### [Stale units](@id cli_stale)

A finished unit is *stale* when it is no longer what the current configuration and inputs would make: one of the
stage's options differs from what the unit was made with, or one of its inputs (an image, or an earlier stage's
output) has changed since. Redoing an image in `photometry image`, for example, makes the `register` output that read
it stale in turn. ([What makes a unit stale](@ref cli_stale_rules) has the exact rules.) What happens to stale units:

| | stale units | units without outputs |
|:--|:--|:--|
| default | an error naming each stale unit and what changed (`[loop].max_iter: 20 → 30`), before any work | not run |
| `--rerun-stale` | redone; the old output is replaced only once the new one is finished | run |
| `--keep-stale` | kept as they are, with one line naming them and what changed | run |

`--keep-stale` serves a run that is mostly done when a few units need different settings: the finished units keep
their results, and only the units without outputs run with the current configuration. Each unit's record still
states the options it was made with, so a run mixing settings says so.

## Pixel coordinates in outputs

Inside CrowdPhot, pixel coordinates are 1-based `(y, x)`, row then column ([Pixel Coordinate
Conventions](@ref pixel_coords)). Outputs instead use the convention of the image's WCS, so a pixel position can be
passed straight to that WCS:

- Columns are named `x` (the column) and `y` (the row), as in astropy.
- The origin is the WCS's: 0 for a GWCS (Roman L2 files), 1 for a FITS WCS. Integer coordinates are pixel centers
  either way. The record states it as `pixel_origin`. The loader sets it from the kind of WCS; it is not
  configurable.
- The rule covers every pixel quantity a stage writes, catalog positions and polynomial centers alike, except
  inside a file written in another tool's format (a PSF file, for example), whose positions follow that format's
  convention, so that the tool reads it correctly.
- Positions are in the file's own pixels (the whole detector), never a cutout's.
- A source fitted just past an image edge can have a coordinate outside the image (below the origin, or past the
  last pixel). That is a valid position, not an error.

A joint catalog has no pixel columns: a source seen in many images has no single pixel position. Its positions are
on the plan's frame (`u`, `v`) and on the sky.

## Units

Each image's loader sets its units, and every record states them in three fields: `flux_unit`, `mag_system`
and `zeropoint`. Magnitudes are ``m = \mathrm{zeropoint} - 2.5 \log_{10} f``.

- **Calibrated data** (a loader for an observatory, such as Roman's or WFC3/IR's): fluxes in nJy (`flux_unit = "nJy"`)
  from the files' photometric calibration, and by default AB magnitudes (`mag_system = "AB"`, `zeropoint = 31.4`,
  since ``2.5 \log_{10}(3631 \times 10^9) = 31.4``). A loader's `mag_system` option chooses another system the
  observatory publishes a conversion to; the zeropoint's source is in the catalog (`zeropoint_source`). Each loader's
  section says where its calibration comes from and which systems it offers.
- **Other data** (the generic FITS loader): fluxes in the images' own data units, such as counts/s (`flux_unit` the
  file's `BUNIT` if it has one, else `"data"`), and instrumental magnitudes (`mag_system = "instrumental"`), with
  `zeropoint` from the configuration, 0 by default.

**Magnitude systems.** Fluxes are the physical quantity; magnitudes are a convenience in the system asked for.
CrowdPhot converts between systems only with an observatory's own published conversion, recorded with the result.
It chooses no reference spectrum itself, since a "Vega" mag differs by several millimagnitudes depending on the Vega
spectrum used (CALSPEC's has had many versions). There are also non-standard "Vega" definitions, like how JWST's "Vega"
zeropoints are tied to Sirius. A system the observatory publishes no conversion for is not offered: Roman publishes no
conversion to ST magnitudes, which need each filter's pivot wavelength.

A joint fit shares each band's flux across its images, so the images of a band must be in consistent units. That is
the user's responsibility for generic data.

Positions on the sky are degrees (ICRS).
