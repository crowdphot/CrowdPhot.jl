```@meta
CurrentModule = CrowdPhot.GenericFITS
```

# Generic FITS

The `CrowdPhot.GenericFITS` submodule reads FITS images without instrument-specific calibration: the loader the
command line calls `generic_fits` ([Images and loaders](@ref cli_images), where its options and the error models are
described). Like every loader module, its functions are not exported, and are called qualified
(`GenericFITS.load_image`). The image's facts (its band, times, gain, read noise and saturation level) come from header
keywords the caller names; its choices (the HDU, the masks, how the errors are made) are given as values.

```julia
using CrowdPhot: GenericFITS

im = GenericFITS.load_image("D00350139_i_c12_r2149p01_immasked.fits.fz"; science = "SCI", band_key = "BAND",
                            saturate_key = "SATURATE", bad_pixels = "MSK",
                            errors = (; source = :map, map = "WGT", type = :inverse_variance))
im.data, im.weight     # Float32, (y, x); weight 0 where the pixel is unusable
im.band, im.epoch      # "i", the middle of the exposure (UTC MJD)
```

```@docs
recognizes
load_metadata
load_image
```
