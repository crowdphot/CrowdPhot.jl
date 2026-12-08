# CrowdPhot.jl
<!-- [![](https://img.shields.io/badge/docs-stable-blue.svg)](https://crowdphot.github.io/CrowdPhot.jl/stable/) -->
[![](https://img.shields.io/badge/docs-dev-blue.svg)](https://crowdphot.github.io/CrowdPhot.jl/dev/)
[![Build Status](https://github.com/crowdphot/CrowdPhot.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/crowdphot/CrowdPhot.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![codecov](https://codecov.io/github/crowdphot/CrowdPhot.jl/graph/badge.svg?token=L69R23H29M)](https://codecov.io/github/crowdphot/CrowdPhot.jl)
[![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

CrowdPhot measures the brightnesses and positions of stars in crowded fields by fitting them with point-spread function
(PSF) models. It reads images from the Roman Wide Field Instrument, from HST's WFC3/IR, and in a generic FITS format.

## Why use CrowdPhot?

- **Every exposure at once.** The joint fit detects sources in all the exposures of a field together, and fits each
  star's position and its flux in every band to every exposure that covers it, each through that exposure's own PSF
  and astrometric map. Simultaneous fitting of dithered images is the primary way to suppress the pixel-phase bias
  characteristic of the undersampled PSFs of many space telescopes.
- **The PSFs space telescopes use.** CrowdPhot reads spatially varying effective PSFs in the formats their authors
  publish: STPSF's gridded PSFs, J. Anderson's STDPSF libraries, and Roman's CRDS ePSF reference files. It interpolates
  between the grid's nodes at each star's position, on the CPU or a GPU. Precise photometry and astrometry from space
  need PSFs like these.
- **PSFs that match the data.** It can refine each image's PSF from its own stars during the fit, or build PSF models
  from scratch when no good PSF exists. It calibrates the PSFs to the observatory's encircled-energy curves, so the fluxes it
  measures are total fluxes, in nanojanskys.
- **Astrometry tied to Gaia.** Before the joint fit, a registration step aligns all the overlapping images on Gaia DR3
  by fitting a distortion correction for each image. When the images span several epochs, it also fits the motions of
  the stars it aligns them with, so that stars that moved between epochs don't bend the corrections. The joint fit then
  measures every star through these corrected maps.
- **From a laptop to a cluster.** The same code runs on NVIDIA, AMD, and Apple GPUs. Its results are identical for any
  number of threads. Between the CPU and a GPU only the floating-point rounding differs, though over several passes
  that can change which of the faintest peaks are detected. The `crowdphot` command line splits a
  reduction into stages that can be spread over a SLURM cluster's nodes and restarted after a failure.

## Installation

### Julia

If you need to install Julia, it is recommended to do so through [Juliaup](https://github.com/julialang/juliaup),
which is Julia's version multiplexer (similar to how `uv` lets you manage multiple Python versions).

Once `juliaup` is installed it should install the most recent stable version. You can install other versions if
needed with `juliaup add <X.X.X>` such as `juliaup add 1.13.0`. To set a default version that will be used when
you launch `julia`, set `juliaup default <X.X.X>`. To launch a non-default version of julia, execute, for example,
`julia +1.13.0`.

### Projects

Julia has built-in "projects" which serve the same purpose as virtual environments in Python, allowing for
self-contained dependency resolution on a per-project basis. When you start Julia as `julia`, it launches into
the **global** environment. Launching with `julia --project=my_project/` will start Julia using the Project.toml
dependency file located in the directory `my_project` (e.g., `julia --project=.` to use the
Project.toml in the current directory, or make a new one if none exists). The Project.toml is the user-facing file
where project dependencies are recorded and can have loose version specifiers for package dependencies, or no
version specifiers at all. The Manifest.toml is computer-generated and records the **exact versions** of the dependencies
that actually got installed. Only the Manifest.toml guarantees an **exactly** reproducible environment, but in practice
Project.toml is what people typically host and share.

We recommend installing CrowdPhot.jl into specific projects where you need it rather than into the global environment.

### CrowdPhot

Start Julia (preferably pointing it to a project via the `julia --project=<path to project>` syntax) and enter
the package manager by hitting `]` at the REPL prompt. You will see the prompt change from `julia> ` to
`(my_project) pkg>` or similar, indicating you are in the package manager. Add CrowdPhot to your project:

```
pkg> add CrowdPhot
```

Return to the main Julia REPL prompt by hitting backspace at the package manager prompt. Type `using CrowdPhot` at the
REPL prompt and it should complete successfully. You can update CrowdPhot and every other package in the project with
`update` at the package manager prompt. CrowdPhot works with Julia 1.10 or later.

### The command line

The command line is a separate package, CrowdPhotCLI, installed as an app of Julia's package manager (Julia 1.12 or
later). It has an environment of its own, with CrowdPhot and the GPU packages, and puts the command `crowdphot` in
`~/.julia/bin`, which must be on your `PATH`:

```
pkg> app add CrowdPhotCLI
```

The documentation's [Installing](https://crowdphot.github.io/CrowdPhot.jl/dev/cli/#cli_install) section has the details.

## Getting started

- [Documentation](https://crowdphot.github.io/CrowdPhot.jl/dev/): the [command-line overview](https://crowdphot.github.io/CrowdPhot.jl/dev/cli/), which shows the stages of a run and the files that
  connect them, and the [Julia API overview](https://crowdphot.github.io/CrowdPhot.jl/dev/api/), a map of the package's functions by task.
- [`examples/`](examples/): worked examples on real data, from Julia and from the command line.

## The repository

CrowdPhot is the package at the root of this repository. The command line, CrowdPhotCLI, is a separate package in
[`CrowdPhotCLI/`](CrowdPhotCLI/), registered on its own, so that using CrowdPhot from Julia installs neither the command
line nor the GPU packages.

Questions and bug reports are welcome as [issues](https://github.com/crowdphot/CrowdPhot.jl/issues).
