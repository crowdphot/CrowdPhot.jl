# Roman WFI photometry: single image

A minimal end-to-end photometry run. Point it at one Roman WFI Level 2 (`_cal.asdf`)
exposure and it resolves the matching reference files from CRDS, runs photometry,
and writes a flat table of results.

| file | what it does |
|---|---|
| `photometry.jl` | `main(l2_path)` — one exposure, start to finish |
| `photometry_distributed.jl` | runs `main` over a directory, several workers at a time |
| `crds_query_pythoncall.jl` | resolves reference files by calling CRDS through Python |

## Setup

Copy the contents of this directory to wherever you want to run from. `Project.toml`
pulls CrowdPhot straight from GitHub, so the project configuration is portable.

From that directory, start Julia on this project and instantiate it once:

```
julia --project=.
```
```julia
julia> ]                       # enter the package manager
(single-image) pkg> instantiate
```

This clones CrowdPhot and resolves the rest of the dependencies. It takes a few
minutes the first time. Backspace leaves the package manager.

Two paths in the scripts to check before you run:

| where | default | what to change it to |
|---|---|---|
| `outdir` keyword of `main` in `photometry.jl` | `"results"`, relative to your working directory | directory to write the Parquet catalogs |
| `l2dir` at the top of `photometry_distributed.jl` | `l2_asdf/` next to the script | the directory holding your `_cal.asdf` exposures |

`photometry.jl` takes the exposure path as an argument, so it needs no editing.
`photometry_distributed.jl` finds its inputs with `readdir(l2dir)`, so it does.

## Running it

```
julia --project=. photometry.jl /path/to/r0100601001001001001_0001_wfi01_f087_cal.asdf
```

Output is a Parquet file under `results/`, named after the input. Any Parquet
reader should be able to open it; e.g., from Python, `pandas.read_parquet`.

**Prefer a REPL while you are experimenting.** Due to Julia's just-in-time compilation
process, the first `main` call each time you restart the `julia` process recompiles
a lot of code. That cost is paid once per session, not once per file, making multiple
`main` calls to test different keyword arguments from the same session is much faster
than re-running the script from the shell like `julia --project=. photometry.jl 
/path/to/r0100601001001001001_0001_wfi01_f087_cal.asdf`. Prefer this workflow:

```julia
julia --project=.

julia> include("photometry.jl")
julia> main("/path/to/exposure.asdf")
# Try another set of parameters, from the same REPL session
julia> main("/path/to/exposure.asdf"; fit_rad = 4, detect_sigma = 3.0)
```

Most of the relevant keyword arguments to tune the photometry routine
are keyword arguments on `main`, listed with their defaults at the top of `photometry.jl`.
If you edit the `main` function in `photometry.jl` on disk, the change does not
immediately get picked up from an active REPL session, you need to re-include it
`include("photometry.jl")` to get the updated `main` definition.

### Choosing a fitter

`fit_type` picks between the two multipass fitters. Both take the same keyword arguments
from `main` and return the same result, so you can switch freely. Note that each fitter
*also* has keyword arguments adjusting their behavior that are **unique**; these are not
parsed or passed through from `main`, so to adjust these you should edit the call sites
for `fit_all_stars_simultaneous_multipass` and `fit_all_stars_multipass`
within the `mp = ...` line in `photometry.jl` directly. If in an active REPL session,
remember to issue `include("photometry.jl")` after changing the file on disk to refresh
the loaded definition of the `main` function.

| `fit_type` | function | how a pass updates sources |
|---|---|---|
| `:simultaneous` (default) | `fit_all_stars_simultaneous_multipass` | one damped step moves every source at once, solving the coupled system |
| `:sequential` | `fit_all_stars_multipass` | sources are visited one at a time, each fit against the current model of its neighbors |

```julia
julia> main("/path/to/exposure.asdf"; fit_type = :sequential)
```

The output filename does not encode the
choice, so pass a different `outdir` if you want to keep both.

For many exposures, edit `l2dir` at the top of `photometry_distributed.jl` and
run it. It uses 6 worker processes by default; budget about 6 GB of memory each.

## CRDS setup

Reference files (the ePSF and the pixel area map) are resolved by CRDS, the
same service the Roman pipeline uses. There is no Julia implementation, so this
example calls the `crds` Python package through
[PythonCall.jl](https://github.com/JuliaPy/PythonCall.jl).

### Two environment variables you must set

These are needed no matter which Python is used:

```sh
export CRDS_PATH=/somewhere/with/space/crds-cache
export CRDS_SERVER_URL=https://roman-crds.stsci.edu
```

`CRDS_PATH` is a local cache directory. Reference files are large — a single
ePSF is roughly 180 MB, and there is a distinct one per (detector, filter)
pair — so point it somewhere with room. The example checks both variables at
load time and fails with a clear message rather than a Python traceback.

### Where Python comes from

**By default, you do not have to do anything.** `CondaPkg.toml` declares `crds`
as a dependency, and on first run CondaPkg downloads a private Python
environment and installs CRDS into it. This is self-contained and does not
touch any Python you already have. A full installation is ~1.4 GB.

**To use a Python you already have**, one with `crds` installed, set both of:

```sh
export JULIA_CONDAPKG_BACKEND=Null
export JULIA_PYTHONCALL_EXE=/path/to/your/python
```

These should be set in the environment *before* Julia starts. PythonCall picks
its interpreter when the module initializes, so they cannot be set after
you execute `using PythonCall`. If you
want them set from Julia, they have to be assigned at the very top of a script,
above the `include` of `crds_query_pythoncall.jl`.

## What the example does

1. CRDS resolves the ePSF and pixel area map for this exposure.
2. `Roman.load_l2` reads the science array, error array and DQ flags,
   transposing into CrowdPhot's `(y, x)` convention, and multiplies the pixel
   area map into the data and errors (here CRDS's, given as `area`; by default
   it is computed from the file's GWCS). Roman L2 data are in surface brightness
   units, so this is required for correct fluxes.
3. Its `weight` is the inverse variance from the error array, zero at DQ-flagged
   and invalid pixels. Zero weight means "ignore this pixel", which is how bad
   pixels are excluded from detection, fitting, and the sky estimate.
4. The multipass fitter selected by `fit_type` iterates background estimation,
   detection, deblending, fitting and pruning, until it converges.
5. `Roman.jansky_per_flux_unit` reads the exposure's photometric calibration
   information and turns the fitted fluxes into AB magnitudes.
6. `to_table` flattens the result to the columns most analyses want, with the
   PSF-referencing already applied to the morphology statistics, and the `ABmag`
   and `ABmag_err` columns appended.

## What it leaves out

Everything that is analysis rather than pipeline: no plots, no crossmatching
against an input catalog, no completeness or bias modeling. It also uses the
calibrated error array directly rather than adding an empirical confusion term,
which matters in the most crowded fields.
