```@meta
CurrentModule = CrowdPhot.Joint
```

# [Joint Photometry](@id joint_index)

`CrowdPhot.Joint` fits many images in several bands at once with one position per source, shared by every image, and
one flux per band, shared by that band's images. Each image keeps its own PSF, calibration, noise, and map to the
sky. The entry points are

- [`fit_joint_multipass`](@ref): the multipass fit of a set of images (detection, fitting, and pruning passes, then
  a terminal fit and the finalize step);
- [`fit_joint_tiled`](@ref), [`plan_tiles`](@ref), [`fit_tile`](@ref), and [`merge_tiles`](@ref): the same over a
  large area, fitted in overlapping tiles and merged;
- [`fit_joint_region`](@ref): the fit of one region of the images, with a ring around it so that the region's
  sources are fitted with their neighbors.
- [`bootstrap_psf`](@ref): an ePSF built from the images' own stars: runs a detection pass, selects the
  bright, isolated stars on the stellar locus, builds the median ePSF, and runs the PSF refinement in builder mode.
  [PSF Bootstrap](@ref joint_bootstrap) describes its spatially varying builds and their accuracy.

All of them return the same catalog. Its columns, the statistics that describe each source's fit and shape, and the
forced-photometry table are described in [Joint Output](@ref joint_output).

This section of the documentation is new and will grow.

## API

```@autodocs
Modules = [CrowdPhot.Joint]
Private = false
```
