# [`photometry image`](@id cli_photometry_image)

!!! warning "Partly implemented"
    The contract of the first stage, being built to. Not built yet: astrometric references other than Gaia DR3.
    Items marked **Open** are not decided.

```
crowdphot photometry image <config.toml> [--image k | --task i/n]
```

Photometry of each image alone: detection, PSF fitting and PSF refinement, then, given a reference catalog, the
image's astrometric correction. The result is a finished catalog per image, with calibrated magnitudes and positions on the
sky, for users who want single-image photometry only. The same outputs are what `crowdphot register` reads.

## What it does, per image

1. **Load** the image with the run's loader ([Loaders](@ref cli_loaders)): data, weights, masks and
   pixel-to-sky map.
2. **The starting PSF** (`[photometry.image.psf]`): its loader's default PSF, a PSF file, or an analytic profile
   tabulated as an ePSF.
3. **Fit** with the joint fitter on this one image (`fit_joint_multipass`), with PSF refinement when the
   configuration asks for it.
4. **Astrometry**, when the [reference](@ref cli_astrometry_reference) is a catalog: its stars (for Gaia, carried to
   the exposure's epoch with their full covariance) matched to the image's isolated, unsaturated stars, and a
   polynomial correction of the image's pixel coordinates fitted to them (its order chosen by held-out stars, its
   error model by REML). Otherwise this step is skipped and positions stay on the file's WCS.
   An image with no matches at all is not fitted: it gets a warning and no `astrometry.toml`, its record says why, and
   `register` can still place it. Any other number is fitted, with the order chosen and few stars handled as in every
   astrometric fit ([the order](@ref cli_astrometry_order), [few stars](@ref cli_astrometry_few)). Then the
   [pixel-phase correction](@ref cli_astrometry_phase): a bias of the positions that depends on each star's sub-pixel
   phase, measured on the reference's stars and corrected where it is significant.
5. **Write** the outputs below.

The fitted pixel positions do not depend on the astrometry, except for the pixel-phase correction, which moves each
source by its phase's bias without a refit: the astrometry otherwise changes only the map from pixels to the sky. The file's WCS is never rewritten; the correction is written as data (`astrometry.toml`), and
applied to the catalog's sky positions and their errors ([below](@ref cli_photometry_image_catalog)).

## What it prints

For each image, the stage reports its loading, then the fit's own table of passes as each pass ends (the same as
`fit_joint_multipass`'s `show_trace` in Julia), then the writing of its outputs. These messages go to stderr
([Messages](@ref cli_messages)).

With PSF refinement, each pass's row is followed by a line per PSF group: its stars
(at most `max_stars`, of which the reserved ones only check the PSF) and the χ²/dof of the fitted and of the reserved
stars. Each is the median over the stars of their χ² per degree of freedom. The fitted stars' value usually falls as
refinement proceeds, but it is not independent evidence: those stars constrain the PSF, and the value can stall or
rise slightly between passes (pass 9 below), since each pass refines a regularized, robust objective on a catalog and a
background that change. The reserved stars never constrain the PSF, so their χ²/dof measures its goodness-of-fit
out of sample: if it falls over the passes, it says the refined PSF fits stars it was not fitted to better,
and when it levels off, the refinement has converged. A value above 1 at
convergence says the residuals exceed what the pixel errors allow: PSF model error, unmodeled neighbors (common in
crowded fields), or pixel errors that are too small.

```
[ Info: photometry image image_b (2 of 18)
[ Info:   loaded in 15.2 s: F213, 4088 x 4088 px; ePSF roman_wfi_epsf_0412.asdf (CRDS context roman_0093.pmap), 9 nodes
[ Info:   setup 15.9 s: 1 image, bands F213, frame 4083 x 4250 px
[ Info:   pass    peaks      new   pruned   catalog   growth  seconds
[ Info:      1   155793   152893     1270    151623   100.0%     10.0
[ Info:         PSF F213: 100000 stars (15065 reserved, 107 rejected), χ²/dof fit 3.42, reserved 4.56
[ Info:      2   109340    56774      539    207858    27.1%      0.5
[ Info:         PSF F213: 100000 stars (15049 reserved, 108 rejected), χ²/dof fit 2.48, reserved 2.51
  ...
[ Info:      8    25361     3644      589    320905     1.1%      0.4
[ Info:         PSF F213: 100000 stars (14984 reserved, 96 rejected), χ²/dof fit 1.76, reserved 1.79
[ Info:      9    24747     2918      542    323281     0.9%      0.5
[ Info:         PSF F213: 100000 stars (14948 reserved, 107 rejected), χ²/dof fit 1.77, reserved 1.75
[ Info:   converged after 9 passes; the final fit follows
[ Info:   final fit and statistics 3.0 s: 323157 sources
[ Info:   astrometry in 8.4 s: 8505 matches, 7779 used, order 2 (auto), rms 105.3 x 76.2 mpx, the map's error 1.2 x 1.0 mpx (y x)
[ Info:   pixel-phase correction: applied, 1 harmonic, rms 1.5 x 1.2 mpx (y x), p = 6.8e-5
[ Info:   wrote 323157 sources in 4.3 s
[ Info: photometry image: 1 finished
```

With a reference catalog, the astrometric fit's line gives its matches to the reference, the stars it used after
clipping, the polynomial order and how it was chosen, the rms of the used stars' offsets about the fitted map, and the
map's own error over the image, each in milli-pixels (y, then x); the record holds the rest of its statistics. The
next line is the [pixel-phase correction](@ref cli_astrometry_phase): when applied, the harmonics kept, the bias's rms
over phase (y, then x), and the test's p-value against no bias; otherwise why it was not applied. In F087, where the
bias is largest, it reads `applied, 3 harmonics, rms 12.5 x 12.7 mpx (y x)`.

`growth` is the pass's new sources that survived pruning as a fraction of the catalog; from the third pass, the
passes stop once it is at most `min_growth`. A first run on a machine also compiles CrowdPhot's code for the fit, which
the loading and setup times include.

## [Running in parallel](@id cli_photometry_image_parallel)

Each image is fitted alone, so the images can be fitted at the same time, in separate processes. A process pays a fixed
cost before its first fit: starting Julia and compiling CrowdPhot's code, which can take minutes. One image's fit takes
about a minute on a GPU, so the cost is worth spreading over several images per process. There are three ways to run
the stage.

- **One process for every image**: `crowdphot photometry image config.toml`. It fits the images one after another and
  skips those already finished.
- **Several processes, each running the whole stage**: the same command, started `n` times. Each process takes the next
  image no other process has claimed ([claims](@ref cli_runs)), so together they work through the list as a pool, each
  paying its start-up cost once. A process that finds an image claimed moves on, and at the end waits one interval
  (60 seconds) on the claims it found, to take over any whose process died.
- **A fixed set of images per process**: `crowdphot photometry image config.toml --task i/n`, with `i` from 1 to `n`.
  Task `i` takes a block of consecutive images of the list, the `i`th of `n`. The tasks never contend for an image, and
  they divide the work correctly even on a filesystem that cannot create a file atomically, where claims are not
  reliable. This suits a job array. `--image k` runs a single image instead, which is the simplest job array but pays
  the start-up cost once per image.

A process uses one device: run one process per GPU (see [Backend and precision](@ref cli_backend)). Any of these can be
run again after some images failed or were cut short: finished images are skipped, and only the rest are fitted.

A process uses Julia's automatically chosen number of threads unless told otherwise ([Threads](@ref cli_threads)). The examples below give
each process its threads with `crowdphot -t N,1 -- ...`, `N` for the work and the interactive thread, since dividing a machine between processes is a choice of how
many threads each gets.

### On one machine

A fit uses a process's threads well but not perfectly: some of its work runs on one thread (loading an image, writing
its outputs), and Julia's garbage collector pauses all of a process's threads at once. On a machine with many cores,
several processes with a few threads each therefore usually finish a long list of images sooner than one process with
all the cores. Choose the number of processes and the threads of each so that their product is about the machine's
cores, 4 processes of 4 threads on 16 or 18 cores, say; a trial on a few images shows the best split. Each process
holds its own images and fit, a few GB for a full Roman detector.

[GNU parallel](https://www.gnu.org/software/parallel/) runs the tasks, here 4 at a time, each with its own log:

```bash
parallel -j 4 'crowdphot -t 4,1 -- photometry image config.toml --task {}/4 > task_{}.log 2>&1' ::: {1..4}
```

`{}` is replaced by each of the values after `:::`, so the four commands are tasks `1/4` to `4/4`. `{1..4}` is the
shell's own shorthand for `1 2 3 4` (in bash and zsh, not in `sh` or fish), expanded before `parallel` runs. In a
script, where the number of tasks is a variable, `$(seq $n)` gives the values in any of those shells but fish, and
writing the number once keeps the list and `--task` in step:

```bash
n=4
parallel -j $n "crowdphot -t 4,1 -- photometry image config.toml --task {}/$n > task_{}.log 2>&1" ::: $(seq $n)
```

The command is in double quotes there, so that the shell replaces `$n` and leaves `{}` to `parallel`. GNU parallel is
not installed on macOS by default (`brew install parallel`). `xargs`, which every Unix-like system has, does the same:

```bash
seq 4 | xargs -P 4 -I{} sh -c 'crowdphot -t 4,1 -- photometry image config.toml --task {}/4 > task_{}.log 2>&1'
```

`seq 4` gives the values 1 to 4, one per line, for `xargs` to read; `-I{}` puts each in place of `{}`, and `-P 4` runs four
at a time. `xargs` runs a command without a shell, so `sh -c` starts one for each task, to give each its own log.

On a machine with one GPU, as a Mac has, the processes would compete for it, and so splitting the work into multiple processes
is not recommended in one-GPU configurations.

### SLURM

SLURM runs a batch script (submitted with `sbatch`) on a cluster's compute nodes. Its *job
array* option runs the same script many times as separate *tasks*, each with its own number, which the script reads
from an environment variable. A script that divides `photometry image` between 20 tasks, one GPU each:

```bash
#!/bin/bash
#SBATCH --job-name=crowdphot-image   # a label for the job in SLURM's listings and logs
#SBATCH --array=1-20        # 20 tasks, numbered 1 to 20 (append %5, as 1-20%5, to run at most 5 at once)
#SBATCH --gpus=1            # one GPU per task (some clusters spell this --gres=gpu:1)
#SBATCH --cpus-per-task=8   # threads for the CPU work beside the GPU
#SBATCH --mem=16G           # memory per task: one full Roman detector's fit needs a few GB
#SBATCH --time=04:00:00     # each task's time limit
#SBATCH --signal=TERM@120   # the SIGTERM 120 s before the time limit, not at it, so a task can stop cleanly
#SBATCH --output=logs/%x_%A_%a.out   # each task's log: job name, array number, task number (make logs/ first)
srun crowdphot -t $SLURM_CPUS_PER_TASK,1 -- photometry image config.toml --task $SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT
```

`SLURM_ARRAY_TASK_ID` is the task's number, and `SLURM_ARRAY_TASK_COUNT` the number of tasks, which are the `i` and `n`
of `--task`, and `SLURM_CPUS_PER_TASK` the CPUs `--cpus-per-task` gave the task, which `-t` makes its threads. `srun`
runs the command as a *job step*, which is what `--signal` sends its early SIGTERM to; a command
started by the script without it would not receive that signal. Each task then fits about one twentieth of the images, and pays the start-up cost once. If some tasks fail,
or run out of time, submitting the same script again fits only the images left.

SLURM writes each task's output to a log, by default `slurm-<array number>_<task number>.out` in the folder the job was
submitted from, or where `--output` says (as in the script above, which also names the logs after the job). A log
holds both what a task writes to stdout and its messages on stderr ([Messages](@ref cli_messages)), unless `--error`
names a separate log for stderr. These logs are SLURM's: each submission writes new ones, and CrowdPhot never reads them, since each image's record keeps its
warnings and a failed image's `<image>.failed` file its error, so they can be deleted at any time. SLURM does not create the
folder `--output` names, so it must exist before the job is submitted. A cluster's own documentation gives
its partitions, GPU types and limits, which set the values above; `--partition` chooses where the tasks run.

- The array must be numbered from 1 (`--array=1-20`, not `0-19`), since `--task` numbers its tasks from 1.
- The numbers must have no gaps or steps (not `--array=1-20:2` or `--array=1,3,7`), since `SLURM_ARRAY_TASK_COUNT` counts
  the tasks rather than giving the largest number.
- The resource lines differ between clusters: some ask for GPUs with `--gres` rather than `--gpus`, and some require a
  `--partition` or an `--account`.

#### Nodes with different CPUs

Julia compiles packages for the CPU it runs on and keeps them in its depot (`~/.julia/compiled`), under file names that
do not depend on that CPU. On a cluster whose nodes have different CPU architectures, this causes costly recompiling.
Consider: node *A* has an Intel CPU and compiles CrowdPhot and its dependencies for it. You then send a job to node *B*,
which has an AMD CPU; it cannot use the code node *A* compiled, so it recompiles, overwriting node *A*'s files in place.
The next job, on node *C*, an Intel node like *A*, finds node *B*'s files and recompiles in turn. Each switch costs
several minutes at the start of a task. **Naming the node's CPU keeps a set of files for each CPU side by side in the
depot, each compiled once.** One line in the script, after the `#SBATCH` lines, does it:

```bash
export JULIA_CPU_TARGET=$(julia --startup-file=no -e 'print(Sys.CPU_NAME)')
```

It belongs in each script, so that every task sets it on its own node, and not in a shell startup file such as
`~/.bashrc`: `sbatch` gives a job the environment of the shell that submitted it, so a value set on a login node would
reach nodes with other CPUs. The first task on each kind of CPU still compiles; running `crowdphot --version` once on
each partition before a large job array does that ahead of time. Files compiled for an older CPU of the same family
still run on a newer one, with warnings from HostCPUFeatures that "Runtime invalidation was disabled, but the CPU info
is out-of-date": the code is correct there, but does not use the newer CPU's added instructions.

## Configuration

This stage reads the run-wide settings ([Configuration](@ref cli)): the images and their loader (`[images]`), the
astrometry ([`[astrometry]`](@ref cli_astrometry)), the backend and precision, and the fitting options. Its own settings are the `[photometry.image]` table:

```toml
[photometry.image]
products = ["residual"]
columns = ["qfit"]

[photometry.image.psf]          # the PSF the fit starts from
file = "psf_f158.fits"

[photometry.image.psf.bootstrap]   # build the ePSF from the stars, starting from the PSF above
oversampling = 4
size = 9

[photometry.image.psf.refine]   # PSF refinement during the fit, this stage only
reserve_frac = 0.15

[photometry.image.astrometry]   # the per-image astrometric fit
max_order = 3
```

| Key or table | Default | Meaning |
|:--|:--|:--|
| `products` | none | per-image arrays to write ([below](@ref cli_photometry_image_products)): `residual`, `model`, `background`, `rms` |
| `columns` | none | catalog statistics to add to the default ones, by name ([below](@ref cli_photometry_image_columns)) |
| `backend`, `precision` | the run's | override the run-wide ones ([Backend and precision](@ref cli_backend)) |
| `[photometry.image.psf]` | the loader's default PSF | the PSF the fit starts from ([below](@ref cli_starting_psf)) |
| `[photometry.image.psf.bootstrap]` | off | build the ePSF from the image's stars, starting from that PSF; adding the table turns it on ([below](@ref cli_bootstrap)) |
| `[photometry.image.loop]` | | overrides `[loop]` (`JointLoopOptions`, including its `background` table); its `background_covariance` is off by default, as `JointLoopOptions`' |
| `[photometry.image.fit]` | | overrides `[fit]` (`JointFitOptions`) |
| `[photometry.image.detection]` | | overrides `[detection]` (`JointDetectionOptions`) |
| `[photometry.image.psf.refine]` | off | PSF refinement during the fit (`PSFRefineOptions`, but `band_limit`; with `band_prior`), configured here only, adding the table turns it on ([below](@ref cli_psf_refine)) |
| `[photometry.image.astrometry]` | | the per-image astrometric fit (below); it runs only when the [reference](@ref cli_astrometry_reference) is a catalog |

### [The starting PSF](@id cli_starting_psf)

The `[photometry.image.psf]` table chooses the PSF the fit starts from. Only this stage uses it: the later stages fit
with the ePSF this stage writes ([`psf.fits`](@ref cli_psf_output)).

| Key | Default | Meaning |
|:--|:--|:--|
| `file` | none | the PSF files, in a [PSF format](@ref cli_psf_files): a path, which may name each image's own file (below), or a table of paths by band (`{F606W = "...", F814W = "..."}`) |
| `format` | detected | overrides the detected format of `file` |
| `model` | none | an analytic profile to tabulate as an ePSF (below): `{profile = "CircularMoffatPSF", fwhm = 4.2, beta = 2.8}`, with its tabulation's `oversampling` and `size` |
| `broaden` | `0` | a Gaussian convolved into the starting PSF: σ (native px), `[σy, σx]`, or a table of either by band (below) |
| `band_limit` | the loader's, if it has one | the PSF's optical cutoff (cycles per native pixel): a number, a table by band, or `"none"` (below) |
| `spectral_type` | `"G2V"` | Roman, CRDS ePSF: its spectral type |
| `defocus` | `0` | Roman, CRDS ePSF: its defocus (waves; `0` is in focus) |
| `ipc` | `true` | Roman, CRDS ePSF: with interpixel capacitance (`psf`), or without (`psf_noipc`) |
| `pixel_integration` | `"exact"` | Roman, an older CRDS file whose stamps are optical PSFs: the pixel response integrated `"exact"`ly, or as `"box"`, which reproduces romancal |
| `extended` | `true` | Roman: the CRDS file's extended PSF grafted onto its nodes (the CRDS start, or a CRDS file as `file`) and onto the bootstrap's ePSF, so bright stars are subtracted out to their far wings and spikes (below) |
| `extent` | `45` | with `extended`, how far the grafted PSF reaches (native px; the older CRDS files' nodes reached 45) |
| `extended_orientation` | none | Roman: a table from a CRDS ePSF file's name to its extended PSF's orientation, `"stored"` or `"rotated"` (by 180 degrees), for a file whose orientation CrowdPhot cannot decide (below) |

Set at most one of `file` and `model`. With neither, an image starts from its loader's default PSF, which its
loader's page ([Loaders](@ref cli_loaders)) describes (for Roman, the keys marked Roman choose which
CRDS ePSF); an image whose loader has none (a generic FITS image) is an error. A PSF from a file is used as the
file gives it.

**Roman's extended PSF** (`extended`). A CRDS ePSF file's nodes hold the PSF within about 12 px (the newer, empirical
ones taper to zero beyond); its extended PSF, one model of the whole detector, reaches hundreds of pixels. With
`extended` (the default) the reader grafts it onto every node out to `extent`, so that a bright star's far wings and
spikes are in its model, not left in the data where they raise the background and are detected as sources
([`crds_gridded_epsf`](@ref CrowdPhot.Roman.crds_gridded_epsf)). Sources are rendered that
far only when bright enough for it (`model_rad = "auto"`), and the PSF's flux calibration, within 12 px, is
unaffected. The bootstrap of a Roman image grafts the same extended PSF onto the ePSF it builds (`wings`, below),
which needs the bootstrap's `oversampling` to be the CRDS file's, 4. `extended = false` keeps the nodes as the file
stores them, as romancal uses them, and a bootstrap's ePSF ends at its `size`.

The extended PSFs of some CRDS files are stored rotated by 180 degrees against their nodes. CrowdPhot decides which
from the file's description or, when that names no STPSF version, by comparing the two
([`crds_epsf_orientation`](@ref CrowdPhot.Roman.crds_epsf_orientation)). When the comparison is unclear, the image
fails with an error naming the file, and `extended_orientation` decides it, for example
`extended_orientation = {"roman_wfi_epsf_0354.asdf" = "rotated"}`. An entry applies wherever that file's extended PSF
is read: the start, the bootstrap's wings, and `spike_ratio`'s, in this stage and in `photometry joint`. Each entry is
an input of the images that read its file, so changing it makes only those images stale. An entry for a file that no
image reads is not used, with a warning, so a run cut down to some of its images keeps its configuration.

**A table by band** need not name every band: an image whose band it lacks starts from its loader's default, and the
stage says so for each such image. A key that names none of the run's bands is an error, so a misspelled band is not
silently replaced by the default.

**A PSF file per image.** A path in `file` may contain `{name}`, replaced by each image's name, and `{band}`, by its
band; for Roman images, also `{detector}`, by its detector (`WFI02`, say). So
`file = "other_run/photometry/image/{name}/psf.fits"` starts each image from the ePSF another run refined for it,
and `file = "psfs/{band}_{detector}.fits"` gives each Roman detector and band its own file. Every image's file must
exist; one missing is an error naming it, and so is a file in no known format, before any image is fitted. Each
file's content hash is among the image's inputs in its record, so changing a file, or the file `file` names for an
image, makes that image's output stale, and no other image's.

**An analytic start** (`model`) suits data without a published PSF, such as ground-based images. `profile` is one of
CrowdPhot's analytic PSF types, by its Julia name: `CircularGaussianPSF`, `GaussianPSF`, `CircularMoffatPSF`,
`MoffatPSF` or `AiryPSF`. Its other keys give its shape. CrowdPhot takes every profile's size as a FWHM (native px),
which it converts into the profile type's own parameter; the second column of the following table lists each
profile's keys, and the third the type's parameters they become and how.

| `profile` | Keys | Type's parameters |
|:--|:--|:--|
| `CircularGaussianPSF` | `fwhm` | `fwhm` |
| `GaussianPSF` | `y_fwhm`, `x_fwhm`, `theta` | `y_fwhm`, `x_fwhm`, `theta` |
| `CircularMoffatPSF` | `fwhm`, `beta` | ``\alpha = \mathrm{fwhm} / (2 \sqrt{2^{1/\beta} - 1})``, ``\beta`` |
| `MoffatPSF` | `y_fwhm`, `x_fwhm`, `theta`, `beta` | `y_α`, `x_α` (each as `α` above), `theta`, ``\beta`` |
| `AiryPSF` | `fwhm` | `radius` ``\approx \mathrm{fwhm} / 0.8437`` (the first dark ring) |

The conversions from a FWHM belong to the types themselves: their keyword constructors accept `fwhm` (or `y_fwhm`,
`x_fwhm`) in place of their width parameter, and the configuration's keys are passed to them; `theta` (degrees)
defaults to 0.
The profile is not fitted: it is tabulated once as an ePSF, integrated over the detector's pixels, and from then on
is an ePSF like one read from a file. Its only purpose is to be close enough to the real PSF for the first detection
pass to find good stars; PSF refinement then makes the PSF.

The model's own `oversampling` (default 4) and `size` (default 4) set its tabulation: the ePSF's oversampling, and
the half-width of its stamp in units of the model's FWHM (the larger of `y_fwhm` and `x_fwhm` for an elliptical one),
`ceil(size × FWHM)` native px. With the bootstrap, the model only has to find the stars, and the bootstrap's own
`oversampling` and `size` set the ePSF it builds ([below](@ref cli_bootstrap)). Without it, the tabulated model is
the PSF, a single node at the image's center.

The analytic profiles are also available in Julia, tabulated with [`CrowdPhot.PSF.tabulate_epsf`](@ref).

**Broadening the start** (`broaden`). The starting PSF, whichever it is (the CRDS ePSF, a file's, or a tabulated
`model`), convolved with a normalized Gaussian, for a start known to be narrower than the stars.
The Gaussian's σ is in native pixels, given as
- a number: the same σ for every image, in both directions;
- a pair `[σy, σx]`: one σ per axis, for every image;
- a table by band, each value a number or a pair: `broaden = {F087 = [0.4, 0.25], F146 = 0.3}`. A band the table
  lacks is not broadened, and a key that names none of the run's bands is an error.

`0`, the default, leaves the PSF as it is. The Gaussian is truncated at 4σ and the stamps keep their size, so the
light it carries past a stamp's edge is lost, which is negligible for a σ well below the stamp's half-width.
Broadening a PSF that a run has already refined (a `file` naming another run's `psf.fits`) widens it again, which is
typically undesirable. Each image's σ is in its record, so changing `broaden` makes stale only the images whose σ it changes.
In Julia, the same is [`CrowdPhot.PSF.broaden`](@ref)`(psf, σ)`, with `σ` a number or `(σy, σx)`.

**The PSF's cutoff** (`band_limit`): the highest spatial frequency an optical PSF has, `D θ / λ` cycles per native
pixel for the aperture's diameter `D`, the pixel scale `θ` in radians, and the filter's short-wavelength edge `λ`.
In an undersampled image it lies above the pixel grid's Nyquist frequency, within the reach of an oversampled ePSF,
and a prior that the ePSF has no power beyond it removes noise and the per-phase grid of sparsely constrained samples.
It is a number, a table of numbers by band (a band the table lacks goes without; a key that names none of the run's
bands is an error), or `"none"`. Without it, an image has its loader's cutoff for its filter, when the loader gives
one (its page under [Loaders](@ref cli_loaders) says), and otherwise none. The bootstrap uses it; the fit's refinement uses it only with `band_prior = true`
([below](@ref cli_psf_refine)).

### [The bootstrap](@id cli_bootstrap)

The `[photometry.image.psf.bootstrap]` table, when present, builds the ePSF from the image's own stars, starting from
the PSF of `[photometry.image.psf]` (a file, a model, or the loader's default, broadened if asked), which then only has
to find the stars. The stage calls [`bootstrap_psf`](@ref CrowdPhot.Joint.bootstrap_psf) on the image ([PSF
Bootstrap](@ref joint_bootstrap)), then runs its own fit, with its passes and refinement, from the ePSF it returns.
Without the table, the start goes straight into the fit and refinement (with `model`, the tabulated profile itself is
the PSF). Its keys are `bootstrap_psf`'s, and those of the refinement steps it runs, all in the one table:

| Key | Default | Meaning |
|:--|:--|:--|
| `oversampling` | required | the built ePSF's oversampling: undersampled space data want 4, well-sampled ground data 2 or less (at 4 the stars are split over 16 sub-pixel phases for nothing) |
| `size` | required | the built ePSF's half-width in units of the start's FWHM (below); `bootstrap_psf`'s `size_fwhm` |
| `nodes` | `[1, 1]` | the grid of ePSF nodes over the image, `[ny, nx]`, for a PSF that varies (below) |
| `snr_min`, `snr_max` | `100`, no limit | the PSF stars' S/N: above `snr_min`, at most `snr_max` (to leave out stars bright enough to saturate, say) |
| `iso_ratio`, `iso_pad` | `30`, `1.5` | isolation: no source within the stamp's half-width plus `iso_pad` px brighter than `1 / iso_ratio` of the star |
| `k_mad`, `locus_window` | `3`, `25` | the stellar-locus cuts: `k_mad` robust sigma from the running median of the `locus_window` stars nearest in magnitude |
| `max_masked` | `0.25` | the largest fraction of a PSF star's stamp that may be masked: in choosing the stars (at least one image's cutout) and in the refinement steps (over the star's pixels in every image) |
| `model_rad`, `model_rad_nsigma` | `"auto"`, `0.5` | how far each source is rendered in the second detection pass and the refinement fits (steps 4 and 5 below), up to the stamp's half-width: `"auto"` to where its light falls below `model_rad_nsigma` times the image's noise, or a number of native px. The bootstrap's own: `[fit]`'s keys of these names are the main fit's |
| `redetect` | `true` | the second detection pass with the median ePSF (step 4 below) |
| `smooth` | `"auto"` | the builder's smoothing: chosen on held-out stars, or `true`, `false` |
| `steps`, `step_tol` | `15`, `1e-3` | the refinement steps: at most `steps`, stopping once one changes the PSF by at most `step_tol` of its peak |
| `band_prior_width` | `1e-4` | the band prior's width, as a fraction of the peak per Fourier coefficient (with a `band_limit`) |
| `reserve_frac`, `seed` | `0`, `1` | the fraction of the PSF stars held out to score the build, and the seed that draws them |
| `check_constant` | `false` | with `nodes`, also build a constant ePSF and compare the two on the reserved stars (needs `reserve_frac` > 0) |
| `start_fwhm` | measured | the start's FWHM (native px), when measuring it from the start (`core_fwhm`) is wrong |
| `cg_iterations`, `cg_tol` | `1000`, `1e-4` | the refinement's conjugate-gradient solve |
| `prior_width`, `node_prior_width`, `prior_floor`, `huber_z`, `model_error`, `reject_z`, `irls`, `max_step`, `star_nsigma`, `star_max_remove` | the bootstrap's | the refinement steps' `PSFRefineOptions` (its priors, robust weights and rejection); only those written are passed, over the bootstrap's own settings |

The other `PSFRefineOptions` keys are the bootstrap's to set (`window`, `gauge`, `passes`, `reserve_seed`,
`max_stars`, `star_selection`; `band_limit` is `[photometry.image.psf]`'s), and naming one is an error that says
so. The table as written is among the recorded options, so a change makes every image stale; each image's record
holds the bootstrap's report.

- `size`: `ceil(size × FWHM)` native px, the stamps `2 ceil(size × FWHM) + 1` native pixels across, the half-width of
  the ePSF the bootstrap builds, which carries the PSF's wings. Required, since the right value differs about twofold
  between data: about 9 for a space PSF with diffraction wings (12 px at Roman's F146 and F158), about 4 for a
  seeing-limited one (a Moffat with beta 3 leaves 0.3% of its light beyond 4 FWHM). Too small loses the light beyond
  the stamp: the ePSF is normalized within it, so every flux comes out low by about that light, silently (about 8% for
  Roman at 4 FWHM). As in DAOPHOT, whose PSF RADIUS sets the extent of its empirical PSF, it should reach somewhat
  beyond the visible extent of the brightest stars of interest.
- wings: with `[photometry.image.psf].extended` (the default) a Roman image's bootstrap grafts its CRDS file's extended
  PSF beyond the ePSF's half-width ([`bootstrap_psf`](@ref CrowdPhot.Joint.bootstrap_psf)'s `wings`): onto the median
  ePSF for the second detection pass and the refinement steps, and onto the result, out to `extent`. The neighbors'
  light beyond the half-width is then modeled while the ePSF is built, and the ePSF the fit starts from has wings.
- `nodes`: the nodes are placed as STPSF places a grid's, evenly from the image's first pixel to its last in each
  direction, so a grid of CrowdPhot's looks like one of STPSF's; a single node sits at the image's center. With more
  than one, the bootstrap builds each node: every node starts as the median ePSF, and the refinement steps fit them
  together, each from the stars near it, with a wider prior for each node's departure from the median (the whole
  spatial variation, not only a reference's error). At an even oversampling the nodes share one center
  ([PSF Bootstrap](@ref joint_bootstrap)); at an odd one they may drift apart by tens of mpx, and the bootstrap warns.

The bootstrap:
1. runs one detection pass of the joint fitter with the starting PSF and no refinement (with the stage's fitting
   options, `[fit]` and `[detection]` included), whose catalog gives each source's S/N and its quality and shape
   statistics;
2. chooses the PSF stars: S/N above `snr_min` (100) and at most `snr_max` (no limit), a cutout of the stamp's size inside
   the image with at most a quarter of the pixels within the stamp masked (`max_masked`; a detector's bad-pixel mask leaves
   few stamps entirely clean), and isolated (no source within the stamp's half-width plus 1.5 px brighter than a
   thirtieth of the star; fainter neighbors are allowed, so thousands of bright stars still pass on a confusion-limited
   Roman detector); then not outliers from the stellar locus in sharpness (low), the reduced χ² `chisq` (high, in log), or
   `compactness_core` (low), each 3 robust sigma from the running median of the 25 candidates nearest in magnitude.
   The statistics are measured against the start, so the locus trends with magnitude; on a sparse Roman detector these
   cuts removed the galaxies and fragments of bright stars among the candidates;
3. builds a median ePSF (CrowdPhot.PSF's ePSF builder, `fit_psf`, one vote per star) from the stars' cutouts of the
   data less the detection pass's background, with no per-star background (`fit_psf`'s `local_bkg = false`: each
   star's own sky, the median of its cutout's edge, holds its wings and unresolved stars, and stripped the ePSF's
   wings, by up to 16% of the flux in a confusion-limited field). Whether to smooth it is chosen on held-out stars:
   the stars are split in seeded halves, one half builds a smoothed and an unsmoothed ePSF, the other half's fits score
   them, and the better choice builds the median ePSF from all the stars;
4. runs a second detection pass with that median ePSF, every source rendered by `model_rad` within the stamp's half-width, and repeats
   steps 2 and 3 on its catalog and background (the held-out stars drawn again). The starting PSF lacks structure the
   stars have, such as a Roman PSF's diffraction features, and a deep detection takes that structure for faint
   sources around every bright star, whose fitted fluxes would then take its light out of the ePSF; with the median
   ePSF it is in the model instead, and the star statistics are measured against a closer PSF;
5. refines that median ePSF in a series of fits warm-started from the second detection pass's catalog, every source rendered
   as in step 4, so that the stars' bright neighbors are subtracted to their wings, each fit with one step of the
   PSF refinement in builder mode on the PSF stars (its window the stamp's half-width; with the image's `band_limit`,
   a prior that the PSF has no power beyond the filter's optical cutoff, `D θ / λ` cycles per pixel for the
   aperture's diameter `D`, the pixel scale `θ` in radians and the filter's short-wavelength edge `λ`, which removes
   the noise and the per-phase grid of the sparsely constrained samples; an image without one goes without it). Each fit
   starts from the last one's catalog and PSF and re-estimates the background with them: the wings and a background
   mesh near the stamp's size are degenerate, and with the background held, the light the median ePSF's wings lack
   stays in it. The fits stop once one changes the PSF by at most 1e-3 of its peak within the stamp, after at most 15.
   The last refined PSF is the built ePSF.

The bootstrap reports its star counts after each cut, the smoothing choice, the refinement's steps, and the PSF stars'
reduced χ² in the refined fit, as DAOPHOT reports a PSF's fit. The builder's smoothing kernel spans 5 cells of the
oversampled grid, so 5 / oversampling native pixels: on Roman's F158 (FWHM 1.3 px) it helped a noisy stack at
oversampling 4, did nothing for a good one, and biased the core at 2.

The builder needs enough bright stars on every sub-pixel phase of the ePSF's oversampling: its error is roughly
20% / sqrt(stars per phase). With fewer than about 15 usable stars per phase (60 at oversampling 2, 240 at 4), the
stage warns and advises a lower `oversampling`.

Tested on simulated images whose PSF is known (a Moffat, FWHM 4 px, one image at a time; experiments/psf/bootstrap):
refining an analytic start directly was unreliable (a Gaussian start converged in a crowded image and diverged in a
sparse one, its missing wing light detected as spurious sources), while the bootstrap came within 1.2-3.5% of the true
PSF (Σ|fitted - true| / Σ true) with unbiased fluxes, the same as the builder alone; refinement's default priors
served (wider ones changed nothing), and its steps settled within 1-3 passes.

### [Refinement during the fit](@id cli_psf_refine)

`[photometry.image.psf.refine]`, when present, refines the ePSF during the fit's passes, from the stars of its own
catalog in its S/N range (`snr_min`, `snr_max`, defaults 20 and no limit), whether or not the bootstrap ran. Its keys are
`PSFRefineOptions`', but `band_limit`: the cutoff is `[photometry.image.psf].band_limit`, and `band_prior = true`
(default `false`) applies it here. It is off by default because the prior works on the refinement's window, by
default `fit_rad`, and where the PSF is still bright at the window's edge it suppresses real corrections (on tests,
held-out χ² several times worse); it suits a window wide enough that the PSF has faded at its edge.

**The refinement window** (`[photometry.image.psf.refine].window`) defaults to `fit_rad`, whatever the start: the
built ePSF (half-width `size`) carries the wings, and refinement corrects it only within the window during the fit.
Refinement keeps each sub-pixel phase's light within its window, so a start whose light within the window is wrong
keeps that error; a bootstrapped start had it right (within 0.7%), and the `fit_rad` window gave unbiased fluxes
(1.2-4% from the true PSF). A wider window improved the shape in the tests (crowded image: 2.8% to 1.2%), but on real
crowded fields refining beyond `fit_rad` diverged over many passes, the fit seeing the wings only through the
neighbors' subtraction; it remains an option.

```@setup refine_window
using CrowdPhot, CairoMakie
using CrowdPhot.PSF: CircularMoffatPSF, evaluate

# A model PSF (a Moffat, not the observatory's) sampled on a 4x oversampled grid, with the default refinement window
# (fit_rad = 3 px), a wider one whose refined region's corners leave the calibration circle, and that circle.
os = 4                                        # samples per native pixel
reach = 2 / os                                # the interpolation's reach beyond the window: 2 samples, in native px
fit_rad = 3                                   # JointFitOptions' default, the window's default
blue, green, verm = "#0072B2", "#009E73", "#D55E00"   # Okabe-Ito
panels = [(; name = "WFC3/IR", fwhm = 1.2, radius = 0.705, scale = 0.128243, wide = 4, half = 7.5, ticks = -6:2:6),
          (; name = "Roman", fwhm = 1.3, radius = 1.32, scale = 0.11, wide = 9, half = 14.5, ticks = -12:4:12)]

fig = Figure(size = (900, 570), fontsize = 15)
for (k, p) in enumerate(panels)
    r_px = p.radius / p.scale                 # the calibration radius in native px
    offs = -p.half:1/os:p.half                # sample offsets from the center (native px)
    m = CircularMoffatPSF(; y = 0.0, x = 0.0, fwhm = p.fwhm, beta = 2.5, flux = 1.0, bkg = 0.0)
    stamp = [evaluate(m, dy, dx) for dy in offs, dx in offs]   # (y, x)
    rel = log10.(max.(stamp ./ maximum(stamp), 1e-5))
    corners(w) = round(sqrt(2) * (w + reach); digits = 2)   # the refined region's corners' distance from the center
    sub = rich("calibration circle r = $(p.radius)″ ($(round(r_px; digits = 1)) px)\n",
               rich("window $fit_rad px: corners at $(corners(fit_rad)) px", color = green), ";  ",
               rich("window $(p.wide) px: $(corners(p.wide)) px", color = verm))
    ax = Axis(fig[1, k]; aspect = DataAspect(), limits = (-p.half, p.half, -p.half, p.half), xticks = p.ticks, yticks = p.ticks,
              xlabel = "x offset (native px)", ylabel = k == 1 ? "y offset (native px)" : "", title = p.name, subtitle = sub)
    heatmap!(ax, offs, offs, permutedims(rel); colormap = :Greys, colorrange = (-5, 0))
    arc = range(0, 2 * pi; length = 200)
    lines!(ax, r_px .* cos.(arc), r_px .* sin.(arc); color = blue, linewidth = 3)
    for (w, col) in ((fit_rad, green), (p.wide, verm))
        poly!(ax, Rect2f(-w, -w, 2w, 2w); color = :transparent, strokecolor = col, strokewidth = 2.5)
        e = w + reach
        lines!(ax, [-e, e, e, -e, -e], [-e, -e, e, e, -e]; color = col, linewidth = 2, linestyle = :dash)
        marker = sqrt(2) * e < r_px ? :circle : :xcross
        scatter!(ax, [-e, e, e, -e], [-e, -e, e, e]; color = col, marker, markersize = 13, strokecolor = :white, strokewidth = 1)
    end
end
Colorbar(fig[1, 3]; colormap = :Greys, limits = (-5, 0), label = "log₁₀ (PSF / peak)", height = Relative(0.7))
Legend(fig[2, 1:3], [LineElement(color = blue, linewidth = 3), PolyElement(color = :transparent, strokecolor = green, strokewidth = 2.5),
                     PolyElement(color = :transparent, strokecolor = verm, strokewidth = 2.5), LineElement(color = :black, linestyle = :dash, linewidth = 2),
                     MarkerElement(marker = :circle, color = :black, markersize = 11), MarkerElement(marker = :xcross, color = :black, markersize = 11)],
       ["calibration circle", "default refinement window (fit_rad = 3 px)", "wider refinement window",
        "refined region (window + interpolation reach)", "refined region's corner inside the circle", "refined region's corner outside the circle"];
       nbanks = 2, framevisible = false, labelsize = 14, rowgap = 0, tellwidth = false)
rowsize!(fig.layout, 1, Aspect(1, 1))   # square panels
```

```@example refine_window
fig # hide
```

*The refinement window against the encircled-energy calibration circle, for WFC3/IR (left) and Roman (right), drawn over a model PSF (a Moffat with a FWHM of 1.2 and 1.3 px, not the observatory's PSF) on a 4× oversampled grid. The refined region (dashed) is the window plus the interpolation's reach of 2 samples, half a pixel at 4×, so its corners are √2 (`window` + 0.5) px from the center. With the default window, `fit_rad` = 3 px, the corners are 4.95 px out, inside both circles, and the flux calibration is unaffected. A 4 px window on WFC3/IR and a 9 px window on Roman put the corners outside the circle, where refinement can move light across it.*

**Refinement with a calibrated PSF.** A loader that calibrates the starting PSF for total fluxes (e.g.,
[Roman](@ref cli_roman_loader), [WFC3/IR](@ref cli_wfc3ir_loader)) scales it so that its light within a circle is the
observatory's encircled energy. Refinement keeps the light within its own window, not within that circle; therefore,
if the refinement window reaches beyond the radius at which the encircled energy normalization is defined, the refinement
may redistribute light between the interior and exterior of that circle, which affects the flux calibration. Generally
we recommend keeping the refined region's corners inside the circle for this reason: the region is the window plus the
interpolation's reach, 2 samples of the PSF's grid (half a pixel at 4× oversampling), so at 4× its corners are
√2 (`window` + 0.5) px from the center. In the event you wish to
refine the PSF outside the calibration radius, we perform an approximate re-calibration, exact at the PSF's nodes (and for
PSFs without spatial variation), where each source's flux
(and its error, `qfit`, and `qfit_expected`) is divided by the factor that calibrates the
refined PSF anew at its position: this factor is the record's `node_scale_after_refinement`, interpolated between nodes as the PSF is,
with the range applied returned as `flux_correction`. The factor is 1 while the refined region stays inside the circle, as it does by
default. A node's factor more than 0.1% from 1 warns that the fluxes are only approximately calibrated. The written `psf.fits` is
in the normalization the fit started from, the calibration undone ([`psf.fits`](@ref cli_psf_output)).

The bootstrap's refinement defaults (at most 15 fits, the 1e-3 stop, the band prior at 1e-4 of the peak per Fourier
coefficient, the refinement's robust weights with a model error of 0.2%) were validated on simulated Roman images
whose PSF is known and on real Roman images of a dense star cluster, one exposure and six of one detector at a time:
the built ePSF fitted held-out stars better than the median ePSF it starts from in every build, and it keeps the
diffraction features a Roman PSF shows. The outer wings may still be converging at the stop (about 0.1% of the
flux).

In a confusion-limited field the bootstrap can fail. At a stamp half-width of 12 px, the isolation cut left about 16
stars on the most crowded Roman field tried, and the light of the neighbors beyond the isolation radius averaged into
a floor in the median ePSF that the refinement keeps. The stage warns below 15 cutouts per sub-pixel phase but does
not detect this; such a field should start from a good ePSF (a file or Roman's CRDS ePSF) without the bootstrap.

### The per-image astrometric fit

`[photometry.image.astrometry]` overrides single keys of [`[astrometry]`](@ref cli_astrometry_options) for this
stage; it has no keys of its own. Its `max_order` defaults to 3.

## Outputs

`<run_dir>/photometry/image/<image>/`, one folder per image, named by the image's name:

| File | Content |
|:--|:--|
| `catalog.parquet` | the image's sources (below) |
| `psf.fits` | the ePSF fitted, as an STPSF grid ([below](@ref cli_psf_output)) |
| `astrometry.toml` | with a reference catalog: the polynomial correction (below) |
| `record.toml` | as every stage's ([How Runs Work](@ref cli_runs)), plus the image's calibration (Jy per data unit), the PSF it started from (its file and content hash, or for Roman the CRDS file, spectral type and defocus), CRDS files, `pixel_origin`, the band, the image's epoch ([its loader's](@ref cli_images_epoch)), convergence, and the astrometric fit's statistics |
| `history.parquet` | one row per detection pass |
| `psf_stars.parquet` | with PSF refinement: one row per star of the last refinement step, by its `source_id` ([below](@ref cli_photometry_image_refine)) |
| `refine.parquet`, `refine_profiles.parquet` | with PSF refinement: each step's statistics, and its residual profiles ([below](@ref cli_photometry_image_refine)) |
| `<product>.fits` or `<product>.asdf` | each requested per-image array, on the image's pixels, in the image file's format ([below](@ref cli_photometry_image_products)) |

### [`psf.fits`](@id cli_psf_output)

The ePSF the fit ended with, as an STPSF grid, the one PSF format CrowdPhot writes, so STPSF and photutils read it as
they read STPSF's own:

- The primary HDU is a cube of the node stamps, `(n, ny, nx)` (axis 1 the stamp's x). A PSF the same everywhere is a
  cube of one node, not a 2-D image, which some readers misread.
- Its header holds `OVERSAMP`, `NUM_PSFS`, and per node `DET_YX<i>`, the node's `(y, x)` position in 0-based detector
  pixels, STPSF's convention whatever the image's `pixel_origin`; and `INSTRUME`, `DETECTOR` and `FILTER` as STPSF
  writes them, with `ORIGIN = 'CrowdPhot'` and CrowdPhot's version (`CRPHTVER`).
- `WINDOW` is the half-width (native pixels) of the part of each stamp the refinement fitted; outside it, the stamp
  is the PSF the fit started from. Without refinement, `WINDOW` is 0.
- Each stamp is in the normalization the fit started from ([PSF files](@ref cli_psf_files)), so the file can start
  another fit as it is. For a loader that calibrates its PSF for total fluxes (e.g., [Roman](@ref cli_roman_loader)),
  multiply each node by the record's `psf_calibration.node_scale`, and after a refined fit by its
  `node_scale_after_refinement` too, to get the PSF the catalog's fluxes are calibrated to.
- With the [pixel-phase correction](@ref cli_astrometry_phase) applied, each stamp is shifted by it, phase by phase,
  so that a star fitted with this PSF lands where the catalog puts it, by the harmonics its sampling holds (the
  record's `astrometry.phase.psf_terms`).
- Further HDUs may follow the primary one; the readers above read only the primary HDU.

The PSF the fit started from is not repeated here: the record names it. photutils reads the file with
`GriddedPSFModel.read(path, format="webbpsf")`, correctly from version 3.1; earlier versions swap each node's x and y.

### [`catalog.parquet`](@id cli_photometry_image_catalog)

Every CrowdPhot catalog follows one naming rule: a quantity measured per band carries the band in its name
(`flux_F158`), and a quantity of the source does not (`x`, `ra`). A single-image catalog is then named as a joint
catalog with one band, so catalogs of different bands stacked together keep each band's columns apart.

| Column | Unit | Meaning |
|:--|:--|:--|
| `source_id` | | the source's number in the catalog, from 1 |
| `x`, `y` | px | position in the file's pixels, in `pixel_origin`, with the [pixel-phase correction](@ref cli_astrometry_phase) when it was applied |
| `x_err`, `y_err`, `xy_cov` | px, px, px² | position errors and their covariance |
| `ra`, `dec` | deg | position on the sky: through the astrometric correction when there is one, else the file's WCS (`sky_map`, below) |
| `ra_err`, `dec_err`, `radec_cov` | deg, deg, deg² | the position's errors on the sky and their covariance, with `ra_err` the error of α times cos δ, as Gaia's `ra_error` |
| `flux_<band>`, `flux_err_<band>` | `flux_unit` | |
| `mag_<band>`, `mag_err_<band>` | `mag_system` | `NaN` where the flux is not positive |
| `significance_<band>` | | the detection significance in the band |
| `significance` | | the source's detection significance (for one band, equal to `significance_<band>`) |
| `pass_number` | | the detection pass that found it |
| `chisq_<band>`, `npix_<band>`, `crowding_<band>` | | the fit's χ² per pixel, the pixels that measured the source, and the neighbors' light (mag) ([Joint Output](@ref joint_output)) |
| `sharpness`, `sharpness_err` | | the source's concentration compared with the PSF: 1 for a point source, below 1 extended, far from 1 a hot pixel ([Joint Output](@ref joint_output)) |
| `spread_model`, `spread_model_err` | | the source's extent compared with the PSF: 0 for a point source, above 0 extended ([Joint Output](@ref joint_output)) |
| `bkg_struct_<band>` | | with `background_covariance`: the smooth background structure's standard deviation per frame pixel at the source's mesh cell divided by the median pixel noise there; above about 1 the structure exceeds the noise |
| `bkg_flag_<band>` | | with `background_covariance` (Int8): 0 corrected, 1 corrected approximately (the flux error may be slightly too large), 2 no background covariance estimate at the source, 3 not corrected, -1 no data in the band |

The positions come from the fit's frame through the same polynomial map from frame to pixels that the fit used, so
`x, y` are where the model was evaluated (to 1e-4 px), less the pixel-phase correction when it was applied (the record's
`astrometry.phase`). The position errors are carried through its Jacobian
``J``: ``C_{xy} = J\, C_{uv}\, J^\mathsf{T}``.

The sky positions are the file's WCS at the corrected pixels (``y + \delta y``, ``x + \delta x``,
[`astrometry.toml`](@ref cli_photometry_image_astrometry)), or at `x, y` when there is no correction. Their errors are
the fit's frame covariance carried to the sky through the Jacobian of that whole map, from the fit's frame to the sky,
which central differences of half a frame pixel give to about 1e-9 of itself. They are the measurement's errors
only: the error of the astrometric correction itself is the record's (the map's error over the detector).

Band names are used as given: a band read from a header (such as `HSC-G`) can make a column name that is not a
Julia identifier, read as `var"flux_HSC-G"`. Parquet, pandas and astropy accept such names.

The catalog has no sky position through the file's WCS beside the corrected one: it is the file's WCS evaluated at
`x, y`, which are in that WCS's convention.

**The catalog's metadata.** The file's key-value metadata holds `band`, `flux_unit`, `mag_system`, `zeropoint`,
`pixel_origin`, `epoch` (the image's, [its loader's](@ref cli_images_epoch)), `phase_correction` (`"applied"` or why not), `sky_map` (the map `ra, dec` came from: the reference table's name, such as `"gaia_dr3"`, or `"wcs"`), the image's name and the format
version, and the loader's own where it has them (the WFC3/IR loader's `pixel_area_map` and `psf_calibration`, and for
a subarray its `detector_offset`, `"y x"`), as strings (Parquet's metadata values are strings), so the
file says what it holds without its record. The same values are also written in the forms astropy and pandas read
on their own: `table_meta_yaml` (astropy: each column's unit, and the values as the table's `meta`) and
`PANDAS_ATTRS` (pandas: the values as `DataFrame.attrs`). The record remains the full statement.

### [Further statistics: `columns`](@id cli_photometry_image_columns)

`columns` adds statistics to the catalog's default columns by name. The [table of statistics](@ref
joint_statistics_table) lists every one, whether it is a default, and what it tells you.
The defaults (`chisq_<band>`, `npix_<band>`, `crowding_<band>`, `spread_model`, and
`sharpness`) are always returned. Statistics with error estimates also
gives their error (e.g., `spread_model_err`). A per-band variant such as `spread_model_b` gives `spread_model_<band>` beside the pooled
`spread_model`; this is the same value in the `photometry image` stage, so it fits only a single image at a time,
so it adds no additional information, but the `<band>`
suffix may be useful so that catalogs of different bands can be joined more easily. With
`background_covariance` enabled, `bkg_err_ratio` (the flux error over the one without the background covariance) and
`bkg_shift` (the flux change it made, in units of the final error) are available this way. 
Each stage has its own `columns`; there is no run-wide shared option, since the statistics
that make sense differ between stages. A change of `columns` makes the finished images stale.

With one image, some statistics have nothing to compare: `flux_chi2_<band>` (the band's images' fluxes about their
mean) and `shift_chi2` (the bands' positions about the shared one) would always be `NaN`, so the catalog leaves them
out, and naming them is an error. So is naming `flux_forced` (each image's own flux, but here there is only one image) or
`position_steps` (each image's own position step). `epoch` gives the image's epoch on every row, which the catalog's
metadata already holds once: it is allowed, with a warning, and an image without an epoch is then an error.

`spike_ratio` flags the chains of faint sources that bright stars' diffraction spikes leave beyond the PSF's extent
([Diffraction spikes](@ref joint_spike_ratio)). It needs an extended model of the PSF, which the image's loader provides;
each loader's page says whether it supports `spike_ratio`. Asking for it for an image whose loader does not is an error.

### [The PSF refinement's files](@id cli_photometry_image_refine)

`psf_stars.parquet` holds one row per star of the last refinement step: its `source_id` in the catalog, its PSF
`group`, whether it was `reserved`, `rejected`, or `fitted`, its `snr`, and its `chi2` and degrees of freedom (`dof`). `refine.parquet` holds one row per
refinement step (one per pass) and PSF group: the step's star counts, iterations, and the median χ² per degree of
freedom of the fitting and the reserved stars. `refine_profiles.parquet` holds the step's residual profiles, one row
per step, group, sample (`"fit"` or `"reserve"`), ring, and S/N bin: the mean residual over the star's flux per pixel,
in rings 1 native pixel wide about the star (`ring` the radius, 0 at the center), for the stars of S/N from `snr_min`
to `snr_max` (bins of 20 to 50, 50 to 200, and above 200). Profiles near 0 at every radius say the refined PSF describes the stars; the reserved stars, which did not
constrain it, make this a held-out check.

### [Products](@id cli_photometry_image_products)

Each requested product is one array on the image's own pixels, in the catalog's flux unit per pixel (nJy for a
calibrated Roman image; for an image without a calibration, its own data units), so that a source's sum over a
product's pixels is in the catalog's units. `model` is the fit's model of the image, the stars and the background, so
that `model + residual` is the image as loaded, converted to those units, and the two compare side by side;
`model - background` is the stars alone. The unit is written with each array (`"nJy/pixel"`, say): `BUNIT` in FITS,
`unit` in ASDF. It is written
in the image file's format with the image file's own WCS:

- for a FITS image, `<product>.fits`: the array in the primary HDU, whose header holds the image's WCS keywords as
  its file has them;
- for an ASDF image (Roman), `<product>.asdf`: the array at `roman/data` and the image's GWCS at `roman/meta/wcs`,
  the paths of a Roman L2 file, so that code written for L2 files finds them.

Either file also names the image, the product, its unit, the `pixel_origin`, and the CrowdPhot version that made it (in the FITS header, or under
`roman/meta/crowdphot`). In an ASDF product, `roman/meta/crowdphot` holds those and nothing else: `image` (its name),
`product`, `pixel_origin`, `unit`, and `version` (CrowdPhot's, which made the file). In a FITS product they are the
cards `IMAGE`, `PRODUCT`, `PIXORIG`, `BUNIT`, and `CRPHTVER`, with `ORIGIN = 'CrowdPhot'`, beside the image's WCS keywords
(the FITS WCS standard's and SIP's). The WCS is the file's own, without
the astrometric correction, so a product lines up with the image it came from, as a frame locked on image
coordinates or on the WCS in an image viewer. CrowdPhot writes no corrected WCS: the correction is the data in
`astrometry.toml`.

### [`astrometry.toml`](@id cli_photometry_image_astrometry)

The correction is added to the image's pixel coordinates before the file's WCS is applied, as distortion
corrections such as SIP are: the sky position at the image's pixel ``(y, x)`` is the file's WCS evaluated at
``(y + \delta y, x + \delta x)``, with the offsets evaluated at ``(y, x)``:
```math
\delta y = \sum_{i + j \le k} c^y_{ij} \left(\frac{y - y_0}{h}\right)^i \left(\frac{x - x_0}{h}\right)^j,
```
and ``\delta x`` likewise, with coefficients in pixels. Pairs of pixel quantities are written ``(y, x)``, row first, as
everywhere in CrowdPhot ([Pixel Coordinate Conventions](@ref pixel_coords)); the catalog's columns are named, so their order
doesn't matter.

**The center and scale** come from the image's own dimensions, ``n_y \times n_x``: ``y_0 = o + (n_y - 1)/2`` and
``x_0 = o + (n_x - 1)/2``, with ``o`` the `pixel_origin`, and ``h = \max(n_y, n_x)/2``. Every order of polynomial spans
the same maps whatever the center, so this choice does not change the fit. It keeps the powers well conditioned, and
it makes the low-order coefficients readable: the constant is the shift at the image's center, and the linear terms
are a rotation and scale about it.

**The file holds the map and nothing else**, so that its content hash changes only when the map does:

| Key | Meaning |
|:--|:--|
| `format_version` | the format's version |
| `image`, `pixel_origin` | the image's name, and the origin of every pixel quantity in the file |
| `image_hash` | the content hash (SHA-256, in hex) of the image file the map was fitted to ([images as inputs](@ref cli_image_inputs)). Applying the map to an image whose file has a different hash (a file reprocessed since) is an error naming the image |
| `order` | ``k`` |
| `y0`, `x0`, `h` | the center and scale |
| `terms` | the terms ``[i, j]``, in order, with ``i`` the power of ``(y - y_0)/h`` and ``j`` that of ``(x - x_0)/h`` |
| `cy`, `cx` | the coefficients of ``\delta y`` and ``\delta x``, one per term |
| `covariance` | the covariance of the coefficients, in the order `cy` then `cx` |

```toml
format_version = 1
image = "image_a"
pixel_origin = 0
image_hash = "8a99c8b9..."
order = 1
y0 = 2043.5
x0 = 2043.5
h = 2044.0
terms = [[0, 0], [1, 0], [0, 1]]
cy = [-0.0087, 0.0002, 0.0009]
cx = [0.0213, -0.0011, 0.0004]
covariance = [[...], ...]
```

The fit's statistics (stars matched and used, the clipped rms, the fitted floor and scale, the map's error over the
detector, and the held-out error of each order) are in the image's `record.toml`.

A corrected WCS that other tools apply directly (an ASDF GWCS with the correction composed in, or a fitted FITS
TAN-SIP) is not part of CrowdPhot (deferred).
