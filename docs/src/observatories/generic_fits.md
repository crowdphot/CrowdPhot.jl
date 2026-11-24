```@meta
CurrentModule = CrowdPhot.GenericFITS
```

# Generic FITS

The `CrowdPhot.GenericFITS` submodule reads FITS images without instrument-specific calibration: the loader the
command line calls `generic_fits` ([Images and loaders](@ref cli_images)). Like every loader module, its functions are
not exported, and are called qualified (`GenericFITS.load_metadata`). So far it reads an image's metadata without its
pixels; reading its pixels (`load_image`) is planned.

```@docs
recognizes
load_metadata
```
