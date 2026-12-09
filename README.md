# CrowdPhot.jl
<!-- [![](https://img.shields.io/badge/docs-stable-blue.svg)](https://crowdphot.github.io/CrowdPhot.jl/stable/) -->
[![](https://img.shields.io/badge/docs-dev-blue.svg)](https://crowdphot.github.io/CrowdPhot.jl/dev/)
[![Build Status](https://github.com/crowdphot/CrowdPhot.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/crowdphot/CrowdPhot.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![codecov](https://codecov.io/github/crowdphot/CrowdPhot.jl/graph/badge.svg?token=L69R23H29M)](https://codecov.io/github/crowdphot/CrowdPhot.jl)
[![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

CrowdPhot measures the brightnesses and positions of stars in crowded fields by fitting them with point-spread function
(PSF) models. It reads images from the Roman Wide Field Instrument, from HST's WFC3/IR, and in a generic FITS format.

> **Status:** CrowdPhot is under active development and has not been released yet. Its first version is being
> registered in Julia's General registry; until then, install it from GitHub as described below. The command line's
> last stages are still being built, and interfaces may change. Questions, bug reports, and feedback are welcome as
> [issues](https://github.com/crowdphot/CrowdPhot.jl/issues).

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

CrowdPhot works with Julia 1.10 or later, and its command line needs Julia 1.12 or later; we recommend installing
Julia with [Juliaup](https://github.com/JuliaLang/juliaup). Until CrowdPhot is registered, install it from GitHub. The
package, in Julia's package manager (press `]` at the `julia>` prompt):

```
pkg> add https://github.com/crowdphot/CrowdPhot.jl
```

The command line, `crowdphot`, from a clone of this repository (it puts `crowdphot` in `~/.julia/bin`, which must be on
your `PATH`):

```
git clone https://github.com/crowdphot/CrowdPhot.jl
cd CrowdPhot.jl
julia -e 'using Pkg; Pkg.Apps.develop(path="CrowdPhotCLI")'
```

The documentation's [Installing](https://crowdphot.github.io/CrowdPhot.jl/dev/installing/) page has the details:
installing Julia, Julia's projects, updating, and changing to the registered versions once they are released.

## Getting started

- [Documentation](https://crowdphot.github.io/CrowdPhot.jl/dev/): the [command-line overview](https://crowdphot.github.io/CrowdPhot.jl/dev/cli/), which shows the stages of a run and the files that
  connect them, and the [Julia API overview](https://crowdphot.github.io/CrowdPhot.jl/dev/api/), a map of the package's functions by task.
- [`examples/`](examples/): worked examples on real data, from Julia and from the command line.

## The repository

CrowdPhot is the package at the root of this repository. The command line, CrowdPhotCLI, is a separate package in
[`CrowdPhotCLI/`](CrowdPhotCLI/), registered on its own, so that using CrowdPhot from Julia installs neither the command
line nor the GPU packages.

Questions and bug reports are welcome as [issues](https://github.com/crowdphot/CrowdPhot.jl/issues).
