```@meta
CurrentModule = CrowdPhot
```

# Choosing a loader

Each kind of image is read by a loader module ([Roman](roman.md), [Generic FITS](generic_fits.md)),
and every loader module provides the same functions, called with qualified names (`Roman.load_image`). Each
module documents its own version of the functions. A summary of what these functions do is given below:

- `recognizes(path) -> Bool`: whether the file belongs to this loader, from a cheap look at its content, without
  reading the image ([`Roman.recognizes`](@ref CrowdPhot.Roman.recognizes),
  [`GenericFITS.recognizes`](@ref CrowdPhot.GenericFITS.recognizes)).
- `load_metadata(path; ...) -> NamedTuple`: returns image metadata, read without its pixels. The metadata inclues
  at least the image's size
  (`ny`, `nx`) and its map to the sky, `to_sky(y, x) -> (ra, dec)` (1-based pixels, degrees), with `nothing`
  or `NaN` for what the file lacks ([`Roman.load_metadata`](@ref CrowdPhot.Roman.load_metadata),
  [`GenericFITS.load_metadata`](@ref CrowdPhot.GenericFITS.load_metadata)).
- `load_image(path; ...) -> NamedTuple`: every field of `load_metadata`, read by the same code, and the
  pixels: `data`, and `weight`, each pixel's inverse variance, 0 where the pixel is unusable
  ([`Roman.load_image`](@ref CrowdPhot.Roman.load_image), [`GenericFITS.load_image`](@ref CrowdPhot.GenericFITS.load_image)).

Their keyword arguments are the loader's options, the keys of its table in the command line's configuration
([Images and loaders](@ref cli_images)). The functions below choose a file's loader by its content, as the
command line's `[images].loader = "auto"` does, and call its function.

```@docs
image_loader
load_metadata
load_image
image_name
```
