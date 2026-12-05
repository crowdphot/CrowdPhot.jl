```@meta
CurrentModule = CrowdPhot.Astrometry
```

# [Astrometric correction](@id astrometry)

The `CrowdPhot.Astrometry` submodule fits an image's astrometric correction as a polynomial ``(\delta y, \delta x)`` added
to the image's pixel coordinates before its file WCS is applied, so that the sky position of pixel ``(y, x)`` is the
WCS at ``(y + \delta y, x + \delta x)``. In the CLI, this is what `crowdphot photometry image` fits and writes as `astrometry.toml`
([the per-image fit](@ref cli_astrometry), [the file](@ref cli_photometry_image_astrometry)). [`register_images`](@ref)
registers many images' catalogs in one solve, and is used by the `crowdphot register` [CLI stage](@ref cli_register).

Pixel positions, offsets, and their covariances are ``(y, x)``, row first, as everywhere in CrowdPhot ([Pixel
Coordinate Conventions](@ref pixel_coords)): `m(y, x)` returns `(dy, dx)`.

```julia
using CrowdPhot
using CrowdPhot.Astrometry

image = CrowdPhot.Roman.load_metadata("image_cal.asdf")
gaia = CrowdPhot.Sky.query_gaia_dr3(CrowdPhot.Sky.SkyArea([CrowdPhot.Sky.footprint_polygon(image)]; margin = 1 / 60)).columns
# `stars`: the image's catalog in its pixels (1-based) with its fluxes, from a fit of the image alone, `R0`
c = R0.catalog
stars = merge(CrowdPhot.Joint.image_positions(c, only(R0.maps)), (; flux_F158 = c.flux_F158, flux_err_F158 = c.flux_err_F158))
R = fit_image_astrometry(stars, gaia, image; observer_fallback = :l2)
R.map(2044.5, 2044.5)                       # (dy, dx) at the detector's center, px
to_sky = corrected_to_sky(R.map, image.to_sky)
write_astrometry("astrometry.toml", R.map; image = image.name)
```

## How the fit works

1. **The reference at the image's epoch.** Each Gaia star moves by its proper motion from the catalog's epoch to the
   image's, and by its parallax as seen from the observatory ([`CrowdPhot.Sky.gaia_at_epoch`](@ref)). Gaia's parallaxes
   are relative to the solar system's barycenter, so the observatory's barycentric position is needed. For Roman it is
   the file's ephemeris. For other images it is Earth's center, from SOFA's `epv00` [SOFA2023](@cite), unless the loader gives
   one. The five parameters' covariance is carried through the same shifts. The epoch conversions use CrowdPhot's own
   time code, which reads the leap seconds from LeapSeconds.jl.
2. **On the image's pixels.** The stars are placed on the image through its file WCS, and their covariance through its
   Jacobian.
3. **Matching.** The image's isolated, bright stars are matched to Gaia as mutual nearest neighbors, around the peak of
   all their offsets, so a WCS that is off by more than the match radius still matches. Each match gives an offset, the
   correction there: where the WCS puts the Gaia star minus where the image sees it.
4. **The error model.** Each offset's covariance is ``a\, C_\mathrm{Gaia} + C_\mathrm{image} + f^2 I``: Gaia's covariance
   with a scale ``a``, the image's measurement covariance, and an isotropic floor ``f``. The model has two free terms, ``a``
   and ``f``, which are fitted by restricted maximum likelihood (REML), so that they account for the polynomial's
   coefficients fitted alongside them. When Gaia's covariances are all alike, the scale can't be told from the floor, and
   the floor is fitted alone. They are first fitted once, on all the matches with an affine map (order 1). With fewer than 10
   matches they are not fitted but held at ``a = 1`` and ``f = 0`` ([few stars](@ref cli_astrometry_few)).
5. **The order.** With ``a`` and ``f`` held at those values, each candidate order is fitted with one fifth of the image's
   area left out in turn, and scored on the stars left out. The lowest order within one standard error of the best is
   taken ([the rule](@ref cli_astrometry_order)).
6. **The fit.** The chosen order is fitted on all the matches, with ``a`` and ``f`` fitted again alongside it, and stars
   beyond `clip` (2-D χ²) are dropped until the set settles. These values of ``a`` and ``f`` are the ones reported.

The fit is deterministic. Everything is in the image's pixels, and it takes under a second for an image
with a few thousand matches.

## The map

```@docs
AstrometricMap
corrected_to_sky
offset_covariance
map_error
poly_terms
write_astrometry
read_astrometry
```

## The fit

```@docs
fit_image_astrometry
AstrometryOptions
GaiaDR3Reference
observer_position
gaia_years
```

## Registering many images

[`register_images`](@ref) takes each image's catalog, its metadata (a loader's `load_metadata`), and its map from the
per-image fit, and returns every image's final map with the statistics of `crowdphot register`'s outputs.

```julia
images = [CrowdPhot.load_metadata(f) for f in files]
catalogs = [first(CrowdPhot.read_catalog(c)) for c in catalog_files]        # needs `using Parquet2`
maps = [read_astrometry(a).map for a in map_files]
R = register_images(catalogs, images, gaia; maps, register = RegisterOptions(exclude = ["image_7"]))
R.maps[1](2044.5, 2044.5)                   # the final correction at the detector's center, px
R.report.images.err_rel_x                   # each map's statistical error relative to the others, mpx
```

```@docs
register_images
RegisterOptions
```
