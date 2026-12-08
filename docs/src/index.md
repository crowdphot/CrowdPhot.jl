# CrowdPhot.jl

CrowdPhot measures the brightnesses and positions of stars in crowded fields by fitting them with point-spread function
(PSF) models. It fits many overlapping exposures of a field together, so each star's flux and position are measured
from every exposure that covers it at once. It runs on CPUs and GPUs, on a single computer or across the nodes of a
SLURM cluster. It reads images from the Roman Wide Field Instrument, from HST's WFC3/IR, and in a generic FITS format.

## Two ways to use it

**The command line.** The `crowdphot` command runs a whole reduction as a sequence of stages: photometry of each image
alone, registration of the images on Gaia, and a joint fit of all of them, with large mosaics broken up into smaller
chunks for parallel processing. Each stage reads its inputs
from disk and writes everything the next one needs, so a run can be spread over the nodes of a cluster and picked up
again after a failure. Use the CLI for standard photometric processing. Start with the [command-line overview](@ref cli), whose diagram
shows the stages and the files that connect them.

**The Julia API.** The stages of the CLI are built from functions in the package: PSF models and PSF fitting, background
estimation and detection, joint photometry of many images, astrometric registration, and so on. You can use them to build
a pipeline of your own, or to study one step of a reduction. Start with the [Julia API overview](@ref api).

## Installing

CrowdPhot is a Julia package. In Julia's package manager (press `]` at the `julia>` prompt), add it to a project:

```
pkg> add CrowdPhot
```

The command line is a separate package, CrowdPhotCLI, installed as an app through Julia's package manager. It puts the
command `crowdphot` in `~/.julia/bin`, which must be on your `PATH`:

```
pkg> app add CrowdPhotCLI
```

CrowdPhot works with Julia 1.10 or later, and the command line needs Julia 1.12 or later. The command line's
[Installing](@ref cli_install) section has the details, including its GPU support.

## How these pages are organized

The pages read in order from top to bottom. [Reference Data](@ref reference_data) comes first: the calibrated loaders,
used by the command line and the Julia API alike, download the calibration files it describes. The command line's pages follow, then the Julia API's,
and last the design notes, such as what makes a run [reproducible](@ref reproducibility).
