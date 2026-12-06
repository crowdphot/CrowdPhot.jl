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

## [Registering many images](@id register)

[`register_images`](@ref) takes each image's catalog, its metadata (a loader's `load_metadata`), and its map from the
per-image fit, and returns every image's final map with the statistics of `crowdphot register`'s outputs. The
[`register` page](@ref cli_register) describes the stage and its outputs; this section is how the solve works.

```julia
images = [CrowdPhot.load_metadata(f) for f in files]
catalogs = [first(CrowdPhot.read_catalog(c)) for c in catalog_files]        # needs `using Parquet2`
maps = [read_astrometry(a).map for a in map_files]
R = register_images(catalogs, images, gaia; maps, register = RegisterOptions(exclude = ["image_7"]))
R.maps[1](2044.5, 2044.5)                   # the final correction at the detector's center, px
R.report.images.err_rel_x                   # each map's statistical error relative to the others, mpx
```

### [How `register_images` works](@id register_how)

Each image's correction, in the additive form of [`astrometry.toml`](@ref cli_photometry_image), becomes
```math
\delta_e(y, x) = P_e(y, x) + \Delta_e(y, x),
```
with ``P_e`` the image's polynomial from `photometry image`, held fixed (zero for an image without one), and ``\Delta_e`` the increment fitted here,
a polynomial in the same basis. The sky position at the image's pixel ``(y, x)`` is the file's WCS evaluated at
``(y + \delta y, x + \delta x)``.

The steps:

1. It filters the catalogs for stars that pass the configured astrometric fit cuts (`options`, an [`AstrometryOptions`](@ref)).
2. It puts every star on one plane: each star's `x, y` goes through its image's `astrometry.toml` correction, if any,
   and its WCS onto a tangent plane centered on the images. The plane is only where offsets are computed. The plan is
   recorded, but it is separate from the plan's frame.
3. It roughly aligns the images that have no starting map: those without an `astrometry.toml` (they matched no
   reference stars), and every image with a `mean` or `image` reference (planned). Such an image may be too far off for
   its stars to be matched. Starting from the images that do have a map (the named one with `image`, any one with
   `mean`) and working outward through the overlaps, it shifts each image by the peak of its offsets from its aligned
   neighbors within `coarse_rad`. This shift is only for matching stars at the beginning; the solve fits the whole correction.
4. It takes the reference stars that pass its table's cuts. For Gaia, it computes their positions at the middle of the
   exposures' times, as seen from the solar system's barycenter, with their full covariance.
5. It matches detections across images. Detections in different images closer than `crossmatch_rad` are linked, and
   links chain across images (friends of friends): detections linked together, directly or through others, are one
   star. A star appears at most once in an image, so linked detections that include two from the same image must be
   two stars run together (a close pair), and they are left out of the solve. Each star's mean position is matched to
   the reference, by mutual nearest neighbor within `reference_match_rad`. A star needs two members: two images, or
   one image and a reference star. Each detection of a Gaia star is then corrected for the
   star's parallax, from where its image's observatory was at the image's [epoch](@ref cli_images_epoch) to the
   reference's viewpoint. When stars' motions are not fitted ([below](@ref register_motions_model)), it is also moved by
   the star's proper motion to the reference's time, so that a Gaia star has one position however long the exposures
   span.
6. It sorts the images into groups. Two images are connected when they share a star, and a group is a set of images
   connected to each other, directly or through other images. Images in different groups share no stars, so each
   group is solved on its own and tied to the others only through the reference. Usually all the images form one group.
7. It solves for an increment to every image's polynomial, fitting each star's position (and its motion, when motions
   are fitted) at the same time (below).

**The solve.** All the increments are fitted together in one weighted least-squares fit. Each detection is weighted
by its position covariance from the catalog (`x_err`, `y_err`, `xy_cov`), and each reference star by its own covariance.

Each image's increment gets its own polynomial order, chosen by [the rule every astrometric fit
uses](@ref cli_astrometry_order) from 0 to `max_order`, unless `order` fixes it. A first fit, with each image at
`max_order` (or the highest order it can be solved for), settles the error model and the clipping. Then each candidate
order is solved and scored on how well it fits held-out stars, and each image takes its order by that rule. Reference
stars are never held out in this step, since they anchor every solve. The final fit uses the chosen orders: each
image's own, and the order of the common part, which is chosen in the same way ([below](@ref register_common)).

The error model is fitted by REML: an error floor for each image, added to its detections' errors
(`detection_floor`), and a scale and a floor for the reference's covariance (`reference_scale`, `reference_floor`).
With stars' motions, the populations of the motions are fitted as well ([below](@ref register_motions_model)). After
each solve, fitting the error model and clipping are alternated until a clipping pass removes at most `clip_tol` of
what is left. A detection is clipped against its star's other detections and the reference, and a reference star
against its star's detections. What is clipped stays out.

### [The common part](@id register_common)

Every exposure from one detector shares its distortion model (for
WFC3/IR, the same SIP polynomial in every file's WCS). An error in that model needs the same correction, as a function
of pixel position, in every image, whatever its pointing or roll. So each image's increment is written as the group's
common part, shared by every image, plus the image's own part, that may depend on its pointing, roll, and anything else
particular to that exposure. For each polynomial term, the common part is the average of that term's coefficient over
the group's images. Writing the increments this way assumes nothing by itself; it separates the two parts because the
data constrain them differently.

To see how, take one dimension. A star lands on pixel ``p`` in image ``a`` and on pixel ``p + D`` in image ``b``, ``D``
the dither between them, and each image's increment is ``\Delta_e(p) = c(p) + \epsilon_e(p)``, with ``c`` the common
part and ``\epsilon_e`` the image's own. Requiring both images to put the star in one place constrains
```math
c(p) - c(p + D) + \epsilon_a(p) - \epsilon_b(p + D),
```
so the stars the images share see the common part only through how it changes across the dithers. It's not constrained at all for a
shift every image shares, and is better constrained as the dithers or rolls grow larger. A reference star constrains
``c(p) + \epsilon_e(p)`` directly. The many stars the images share therefore fix the images' own parts, how the images
sit against each other, while the reference fixes the common part.

The common order sets how far the reference is trusted for the shared distortion. It is chosen like the images' own
orders, by how well the solve predicts held-out reference stars, up to `common_max_order` and to the highest order an
image took. Up to the common order, every coefficient is fitted. Above it, the increments are held to average zero
over the group's images: only the images' own parts are fitted, and the shared distortion stays as `photometry image`
fitted it against the reference. An image whose own order is below the common order takes the common part for the
terms it lacks, so a shared distortion is corrected in every image. The common part is formed over all of a group's
images, so it describes a real distortion only when they come from one detector.

### [Few reference stars](@id register_few)

The part common to all images is at most the order a group's reference stars can fix (as
many stars as its terms), with a warning when that lowers `common_max_order`. With fewer than 10 reference stars
matched, the reference's scale and floor are held (1 and 0) and its stars are never clipped: so few can't tell the
terms apart, and they are what anchors the frame.

### [Stars' motions in the solve](@id register_motions_model)

With motions (`RegisterOptions(proper_motions = true)`, the CLI's `fit_proper_motions`) and images in two or more
epochs, each star's unknowns are its position at the reference's time and its motion.

- *Gaia stars.* For a star matched to Gaia, Gaia's position and proper motion count as one more measurement of the
  star's position and motion, with Gaia's covariance scaled by the fitted `reference_scale` (and `reference_floor` added
  to the position). The star's detections are corrected only for its parallax; its motion is fitted.
- *The prior.* The motions are given priors based on membership to coherent proper motion populations within the dataset. 
  Up to four populations can be identified per dataset, each with a mean, a spread (a 2 x 2 covariance) and a share
  of stars belonging to it, plus an outlier component, which is fixed and as wide as the measured motions' whole extent.
  (spans 1-99 percentile of PM distribution). The populations are fitted to the
  motions of the stars with sufficient data for a PM measurement (detections in two or more epochs, or a reference match), each with its
  error (extreme deconvolution, [Bovy2011](@citet)). The number of populations is chosen once, on the first fit, by the Bayesian
  information criterion. The means are unknowns of the solve, fitted with the maps, so that a drift of a later epoch's
  maps and the stars' mean motion are fitted together. The shares and spreads alternate with the solve, as the error
  model does, and a population whose share falls below 1 % is dropped. In typical cluster fields, the main population is the
  cluster's, narrow, and another the field's, broad.
- *Per-star measurements.* Each star's motion is a posterior estimate (the mode, fitted jointly with the maps): the
  likelihood from its detections and any Gaia measurement, times its prior. The prior is one Gaussian per star, built
  from the populations weighted by the star's probabilities of belonging to each (the expectation of the mixture's log
  prior), so that the solve stays linear. A star whose detections measure its motion (seen in several epochs, with
  sufficient S/N) is barely moved by the prior: a field star moving far from a cluster belongs to the broad
  population, whose broad prior barely influences it. A star whose motion the images cannot constrain
  (seen in one epoch, too faint, or the epochs too close in time) follows the prior set by the fit populations, weighted by their shares;
  they do not inherit PMs from their close neighbors. So with too few images, or images too poor to measure motions, the stars still gain
  the motion the populations hold, and which Gaia measures, and the solve is no worse than with every star fixed.
- *The frame.* A motion every star shares can't be differentiated, from the images alone, from a drift of every later epoch's
  maps. Gaia's proper motions fix it.

### [The stars' errors](@id register_errors_model)

The `_frame` part of a star's errors ([the outputs](@ref cli_register_star_errors)) is what the uncertainty of the maps
and the populations' means adds. The solve estimates the maps and the means with every star, so it knows their
covariance: the inverse of its normal equations after the stars are eliminated, under its gauge. Each star's frame part
is that covariance carried to the star through how its estimate depends on them. It is nearly the same for neighboring
stars, so it does not average down over a set of stars.

### The API

```@docs
register_images
RegisterOptions
```
