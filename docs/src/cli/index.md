# [Command-Line Interface](@id cli)

!!! warning "Design, partly implemented"
    This section is the contract the command-line interface is being built to. The rules on this page, the
    commands `check` and `backends`, and the stage [`query`](@ref cli_query) are implemented, and
    [`photometry image`](@ref cli_photometry_image) in part; the other stages are not yet. Items marked **Open** are
    not decided.

CrowdPhot runs as a sequence of *stages*, each of which can be run from the command line. A stage reads its inputs
from disk and writes everything the next stage needs, so a run can be driven from any language: a shell script,
Python, or a SLURM job array. The same stages are Julia functions in the package; a command is a thin wrapper around
its function and gives the same results.

## Stages

| Command | What it does | Unit |
|:--|:--|:--|
| `crowdphot query` | the reference catalog (Gaia) for the run's area, from a TAP service ([page](@ref cli_query)) | the run |
| `crowdphot photometry image` | photometry of each image alone, with PSF refinement and, given a reference catalog, astrometry ([page](@ref cli_photometry_image)) | image |
| `crowdphot register` | registration across the images, from their single-image catalogs ([page](@ref cli_register)) | the image set |
| `crowdphot plan` | the tile plan of a joint fit ([page](@ref cli_plan)) | the target |
| `crowdphot photometry joint` | the joint fit of all images, tile by tile | job |
| `crowdphot merge` | each cell's catalog and products from its tiles | cell |
| `crowdphot report` | the status of every unit | |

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

`--task i/n` makes the process task `i` of `n` tasks that divide a stage between them, with `i` from 1 to `n`. In
`photometry image` and `merge`, whose units are independent images and cells, task `i` takes the units `i`, `i + n`,
`i + 2n` and so on, in the order of the run's image list or of the cells. Taking every `n`th unit, rather than a block
of them, spreads costly neighbors (the images of a crowded detector, say) over the tasks. A task skips its finished
units and claims each one it works on (below), so it can be run again after a failure, and alongside other processes
running the same stage. `--task` serves job arrays, whose `n` tasks then divide the stage without contending for the
same units. `--image`, `--job`, `--cell` and `--task` are exclusive. `photometry joint` takes `--job` instead, since its
plan already groups tiles into jobs by memory.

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
| `fit_proper_motions` | `true` (the default) or `false`: where the images span two or more epochs, fit each star's motion, in `register` ([Stars' motions](@ref cli_register_motions)) and, planned, `photometry joint`; `false` keeps every star fixed |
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

A cell's folder is named by its skycell for Roman targets (`merge/cells/270m27x50y29/`), and `cell_<k>` otherwise.
`merge/cells/` leaves room for merges over larger areas beside it.

## Images

The run's images and how they are named are on their own page, [Images](@ref cli_images), and the loaders that
read them for every stage under [Loaders](@ref cli_loaders).

### [Images as inputs](@id cli_image_inputs)

Every stage that reads an image file (`query` for the images' footprints, `photometry image`, `register`, `plan`, and
`photometry joint`) counts it as an input: the record of each unit that read it holds the file's content hash
(SHA-256). A file reprocessed under the same name, with new pixels or a new WCS, therefore makes every unit that read
it stale ([below](@ref cli_stale)), and through their outputs everything made from them.

Hashing a file means reading all of it: about half a second for a 200 MB Roman file on a local disk, and longer on a
slow network filesystem. So the run keeps each image's hash in `images/<image>.toml`, with the file's path, size and
modification time when it was hashed. A stage that reads an image takes the hash from there when the file's size and
modification time are unchanged, and otherwise hashes the file again. If the content is the same (a file copied without
its times, say), only the size and time are updated. If it is new, the new hash replaces the old one, and the units
that read the old content become stale. The first stage to read an image makes its file. Each image has its own file,
so units running at once never write the same one, and no stage has to run first.

The one change this misses is a file whose content changed while its size and its modification time stayed the same,
which takes restoring old timestamps onto different content. An image must not change while a stage runs: one that
changes while it is hashed is an error naming it, and one that changes later in a unit's work is not noticed.
Deleting `images/`, or one image's file in it, makes the
next stage hash every file it reads again.

An image is identified by its content, and its path is only where to find it, so an image given by a symbolic link is
hashed through the link. Two images of the run with the same content are an error naming both, in the stages that
read every image (`query`, `plan`): one exposure listed twice would count its measurements twice.

## Rules every output follows

- **Finished by content, and resumable.** A unit's output is finished when its `record.toml` exists, was written
  last, and lists every output file's size and content hash, and they match the files. The test depends on no
  filesystem feature: a unit that crashed at any point leaves no record, or one that doesn't match, so it counts as
  unfinished and is redone. Rerunning skips finished units, comparing sizes, which is cheap; a stage reading an output
  checks its hashes (below). A unit writes into a temporary folder of its own beside its output folder and moves it
  into place when finished, so a run that is still writing never appears at the final name: where the filesystem
  renames in one step the move is instant, and where it copies instead, an interrupted copy fails the test above.
  The record carries a hash of its own content (all of it but that hash), so a record cut short, or edited, fails
  the test too. A redo moves the old output aside only once the new one is finished, and moves the new one in; a
  crash between the two leaves the old one beside its folder, and the next run puts it back before doing anything
  else.
- **Claimed while running.** In the stages whose units run in parallel (`photometry image`, `photometry joint`,
  `merge`), a unit claims each output before working on it, so that two units don't do the same work: it creates a
  `.running` file beside the output folder (`photometry/joint/tiles/<hash>.running`). The file holds the unit's host,
  process ID and start time, and a counter the unit increments while it works. A unit that finds the file reads it,
  waits one interval (60 seconds; the holder increments its counter every 15), and reads it again: if it changed,
  another unit is working and this one skips the output; if not, the other unit died, and this one takes over the
  claim, deletes the dead unit's temporary folder, and does the work. A file that a crash left empty or cut short is
  judged the same way. Claims found are waited on together, one interval for all of them. This compares no clocks and
  reads no file metadata. A unit that finishes or fails removes its file. A unit that is interrupted or cancelled
  (Ctrl-C, or the SIGTERM with which SLURM cancels a job or ends it at its time limit) removes it too, but only on a
  best-effort basis: SLURM follows its SIGTERM with a SIGKILL after a grace period the cluster sets, and a killed
  process can do nothing. One that is killed or crashes leaves its file, which is what the counter is for. The counter is kept on Julia's
  interactive thread, which Julia 1.12 starts by default, so that a unit busy computing on the others still counts;
  a process started without one (`--threads=N,0`) can be taken for dead while it computes.
  Claims are best effort. Where the filesystem can create a file only if it doesn't exist (local disks, NFS), two
  units never hold one claim; where it can't (some S3 mounts), two can, and then both do the work, each in its own
  temporary folder: the first to finish moves its folder into place, and the second finds a finished output and
  discards its copy. Results are right either way, since being finished is judged by content (above); only time is
  lost. `crowdphot report` lists the claims, live and dead.
- **What an attempt leaves, cleared by the next.** Beside each output, the run keeps its bookkeeping under the output's
  name: its claim (`<output>.running`), the record of a failure (`<output>.failed`, below), the temporary folder a unit
  builds the output in (`<output>.tmp-` and 8 random letters or digits) and, while a replacement moves in, the finished
  output moved aside (`<output>.old-` and 8 random letters or digits). An image can't be given one of these names
  ([Images](@ref cli_images)). A temporary folder is partial, and only an output whose record matches is finished, so a
  script that reads results should check their records, or use `crowdphot report`. A unit that takes a claim, free or
  taken over, first deletes every temporary folder of that output, since no other live unit can be working on it. So
  what a killed or interrupted unit left is deleted by the next attempt at the same output, with no cleanup by hand.
  Where the filesystem can't create a file atomically and two units hold one claim (above), one can delete the other's
  folder, which makes that unit fail; the other finishes, so only time is lost. A temporary folder of an output that
  is never attempted again stays, and `crowdphot report` lists such leftovers apart from the orphaned outputs
  ([below](@ref cli_orphans)), which are finished results kept on purpose.
- **Failures recorded where possible.** A unit that fails with an error (rather than being killed) writes an
  `<output>.failed` file beside its output folder, holding its host, the time, the error and its trace, so that the reason survives the
  logs. Taking a claim on an output removes its `.failed` file, and so does finishing it, so a `.failed` file
  always describes the most recent attempt. Beside a finished output, it describes a failed attempt to replace it (a redo of a stale output, say),
  which left the finished output in place. Writing it is best effort, since a killed unit can't. `crowdphot report`
  shows an unfinished unit in one of three states: failed (a `.failed` file, with its error), running or killed (a
  claim, live or dead), or not started (neither).
- **Recorded.** Each output folder has a `record.toml`: the format version, the versions of CrowdPhot, the command
  line and Julia, the host, the backend the unit ran on and its threads, the outputs with their sizes and content hashes, the options
  used (every one, defaults included), the inputs with their content hashes, timings and status, and every warning
  the unit gave (those given before the units started, such as a backend's fallback, included), so that `crowdphot
  report` can list them after the logs are gone.
- **Checked.** A content hash covers each output; a stage refuses inputs whose hash doesn't match, or whose format
  version it doesn't know.
- **Formats.** Records are TOML. Catalogs are Parquet: flat columns of numbers and strings, with units and other values
  in the file's metadata and the record. Arrays (ePSFs, coadds, maps) are FITS, in the usual layout (axis 1 is the
  column, so they read back with `permutedims(read(hdu))` into CrowdPhot's `[y, x]`), with a WCS where they have one.
- **Never silently stale** (below).

### [Stale units](@id cli_stale)

A finished unit is *stale* when it is no longer what the current configuration and inputs would make. Before
skipping a finished unit, a command compares its record with the present:

- **Options.** The options recorded (fully merged) against those the stage would use now. Any difference counts,
  whether it changes the fit or only what is written. Only the stage's own options are compared, so a change to
  another stage's table makes nothing stale here. An option given as a file of values (an `exclude` file) is recorded
  as the values it holds, compared as a set, so editing the file makes the unit stale, and reordering or commenting
  it does not. The one exception is `backend`, which says where a unit runs: the record states the backend that ran,
  but a different one now does not make the unit stale, so that one run can mix machines with GPUs and without. In
  `plan` it is an ordinary option, since there the backends listed set the memory estimates, and so the tiling.
- **Inputs.** The content hashes recorded for its inputs against those of the inputs now, the image files among
  them ([images as inputs](@ref cli_image_inputs)). A unit made from an upstream output that has since been redone is
  stale, so redoing an image in `photometry image` makes the `register` output that read it stale in turn.

What happens to stale units:

| | stale units | units without outputs |
|:--|:--|:--|
| default | an error naming each stale unit and what changed (`[loop].max_iter: 20 → 30`), before any work | not run |
| `--rerun-stale` | redone; the old output is replaced only once the new one is finished | run |
| `--keep-stale` | kept as they are, with one line naming them and what changed | run |

`--keep-stale` serves a run that is mostly done when a few units need different settings: the finished units keep
their results, and only the units without outputs run with the current configuration. Each unit's record still
states the options it was made with, so a run mixing settings says so.

A redone unit is built in its own temporary folder, like any other, so a redo that fails or is interrupted leaves the
old output in place.

The same rule applies to an output another unit finished while this one waited for its claim or computed (with
other settings, say): a current one is kept and this unit's copy discarded; a stale one is replaced with
`--rerun-stale`, kept with a line naming what changed with `--keep-stale`, and otherwise this unit fails: naming what changed when it
found the output on taking its claim, and naming the output, with other settings, when the output appeared while it
computed.

### [Orphaned outputs](@id cli_orphans)

An output that nothing in the current run refers to is *orphaned*, not stale: a tile's result after a re-plan changed
that tile (its identity hash changed, so the new tile has a new folder and the old one is no longer used), a
`photometry/image/<name>/` for an image since removed from the list, a `merge/cells/<cell>/` for a cell since dropped
from the target. Orphans are never removed automatically. They cost only disk, they become current again if the
change is undone (the old hashes return), and some took hours of fitting. `crowdphot report` lists them with their
total size; removing them is a separate command, run on request (planned). Until `report` exists, a stage run for
all its units (no unit flag) gives the number of its orphaned outputs and their size in its summary line, when it
has any.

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
