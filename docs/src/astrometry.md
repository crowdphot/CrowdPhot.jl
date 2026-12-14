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

using Parquet2                               # query_gaia_dr4 reads the mirror's Parquet files
image = CrowdPhot.Roman.load_metadata("image_cal.asdf")
area = CrowdPhot.Sky.SkyArea([CrowdPhot.Sky.footprint_polygon(image)]; margin = 1 / 60)
gaia = CrowdPhot.Sky.query_gaia_dr4(area; cache = "gaia_dr4_files").columns
# or Gaia DR3: query_gaia_dr3(area).columns, with `reference = GaiaDR3Reference()` in the fit below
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
GaiaReference
GaiaDR4Reference
GaiaDR3Reference
observer_position
gaia_years
CrowdPhot.Astrometry.select_stars
```

### [The pixel-phase correction](@id astrometry_phase)

The per-image fit's step 5 ([the CLI's description](@ref cli_astrometry_phase)).

An image's fitted positions can be off by ``b(φ_y, φ_x)``, a function of each star's sub-pixel phase
``φ = p - \mathrm{round}(p)`` along each axis ([`pixel_phase`](@ref CrowdPhot.Astrometry.pixel_phase), the same in any
integer pixel origin). The effective PSF fixes where a star sits at each phase, and one image's pixels can't tell that
convention from a shifted one: moving every star by ``b(φ)`` and the PSF to match leaves the pixels nearly unchanged.
A PSF refined from one image keeps its starting PSF's convention (the refinement's `:moment` gauge holds each phase
sub-lattice's first moments at the reference's). It differs from the data's only through the PSF's transfer at 1 cycle
per pixel and above, where the pixel's response vanishes: in bands whose optics reach less than that, every PSF places
stars alike. The reference's positions don't depend on the image's pixels, so its residuals measure ``b``.

The bias is modeled as ``b_y = \sum_{k=1}^{K} a_k \sin 2πkφ_y + c_k \cos 2πkφ_y``, and likewise ``b_x`` in ``φ_x``
([`PhaseBias`](@ref)), with no constant term: a constant offset is the map's. It is fitted to the kept matches'
residuals from the map (each detection minus where the map puts its reference star), weighted by each match's
covariance under the fitted error model ([`fit_phase_bias`](@ref CrowdPhot.Astrometry.fit_phase_bias)), after the map:
the phases are effectively random over the detector, so ``b`` is orthogonal to the map's polynomial (on the M13
example, fitting the two together changed ``b`` by under 0.2 mpx).

The number of harmonics is chosen by nested tests. With ``K`` harmonics, ``T_K = \hat c^\mathsf{T} F \hat c`` (``F`` the coefficients' information) is how
much the fit's ``χ^2`` drops from no bias. Each harmonic, up to `phase_terms` and while there are 10 stars per
coefficient, is tested given those below it: the drop it brings, ``T_K - T_{K-1}``, is ``χ^2``-distributed with 4
degrees of freedom when it is zero ([`select_phase_bias`](@ref CrowdPhot.Astrometry.select_phase_bias)). The first
harmonic's test decides whether there is a correction at all, at `phase_p`, so that with no bias a correction comes in
a fraction `phase_p` of images (0.1% of 3,000 simulated, at 0.001). Only then are higher harmonics kept, up to the
highest one significant at `phase_p` with any below it, since a higher harmonic can matter where a lower one doesn't.
The first harmonic dominates: in Roman's F087 the second and third are under a sixth of it. The tests are not made,
and the report says why, when the map's error model was not fitted (its terms held by the options or by few stars,
whose stated errors can't support a test), when the map rests on fewer than 40 stars, or when the stars' phases can't
determine a harmonic (all at nearly one phase).

When a correction is applied, the matches are moved by ``-b(φ)`` and the map is fitted again (its order chosen again); the result's
`phase` is the [`PhaseBias`](@ref) for the image's positions, which [`phase_bias`](@ref) evaluates at a position. The
CLI moves every catalog source by it (its position errors unchanged: a fixed offset per source, not part of the
measurement) and writes the PSF shifted with [`shift_phases`](@ref CrowdPhot.PSF.shift_phases):
``P'(Δ) = P(Δ - b(φ(Δ)))``, each sample standing for the phase of a star seen at that offset from a pixel's center.
The PSF holds the correction at its sampled phases (4 per axis at oversampling 4) and its interpolant carries it between
them, rendering a first harmonic about 12% low midway: a star fitted with it lands within about a tenth of the bias of
the corrected catalog position. Harmonic ``k`` needs more than ``2k`` samples per pixel (at oversampling 4,
``\sin 4πφ`` is zero at every sampled phase and ``\sin 6πφ`` takes ``-\sin 2πφ``'s values), so the PSF takes only the
harmonics below half its oversampling ([`psf_harmonics`](@ref CrowdPhot.Astrometry.psf_harmonics),
[`phase_harmonics`](@ref CrowdPhot.Astrometry.phase_harmonics)).

How many reference stars the test needs depends on their precision, which it takes from each match's covariance. With Gaia
DR3 about 10 years from its epoch in a crowded field (M13, residuals near 0.1 px per star), an F087 bias of 0.017 px
is found with about 300 stars or more. The number needed grows as the square of each star's residual: with residuals
three times smaller (0.03 px), about 30 stars would suffice, though the test is never made on fewer than 40.

The bias also depends on a star's brightness, by a few mpx between S/N 100 and S/N 1000 (in WFC3/IR's
F110W, −14 mpx faint and −9 bright before the correction; in Roman's F087 the other way). A faint star's fit weighs its
pixels about evenly, a bright star's by its own Poisson noise, and a PSF whose per-phase structure is wrong biases the
two differently; effects that grow with flux, such as the brighter-fatter effect, may add to it. The correction is one
function of phase per image, fitted to the reference's stars, which are mostly bright: where they are much brighter than
most of the image's stars, it leaves part of the faint stars' bias, or adds a little where the faint stars had none
(about 2 to 3 mpx in WFC3/IR's F160W). [`register`'s check](@ref register_phase_check) sees every brightness.

```@docs
PhaseBias
phase_bias
CrowdPhot.Astrometry.fit_phase_bias
CrowdPhot.Astrometry.select_phase_bias
CrowdPhot.Astrometry.phase_harmonics
CrowdPhot.Astrometry.psf_harmonics
CrowdPhot.Astrometry.pixel_phase
CrowdPhot.Astrometry.phase_rms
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
`max_order` (or the highest order it can be solved for), settles the error model and the clipping. An image can be
solved for an order when it has at least as many stars shared with other images or the reference as the order has
terms, spread over enough of the detector that each term adds information the lower ones don't. Stars on a line, or
bunched in one corner or a narrow strip, can't fix the higher terms.

Clipping can remove some of an image's stars after its order was chosen. If too few are left for that order, the next
solve lowers it to what the remaining stars support. Clipping can also cut a few images off from the rest of their
group, so that they share stars only with each other. Their stars then fix where those images sit relative to each
other, but not where the set as a whole sits. Only reference stars among them can do that, so their order is lowered
to what those reference stars support. An image that ends up with nothing tying it to the reference takes its
detector's common part alone, with a warning.

After the first fit, each candidate order is solved and scored on how well it fits held-out stars, and each image takes its order by that rule. Reference
stars are never held out in this step, since they anchor every solve. The final fit uses the chosen orders: each
image's own, and the order of the common part, which is chosen in the same way ([below](@ref register_common)).

The error model is fitted by REML: an error floor for each image, added to its detections' errors
(`detection_floor`), and a scale and a floor for the reference's covariance (`reference_scale`, `reference_floor`).
An image resting on fewer than 10 stars can't fit a floor of its own, so it takes the median floor of its band's
fitted images, or of all fitted images when none of its band's is fitted.
With stars' motions, the populations of the motions are fitted as well ([below](@ref register_motions_model)). After
each solve, fitting the error model and clipping are alternated until a clipping pass removes at most `clip_tol` of
what is left. A detection is clipped against its star's other detections and the reference, and a reference star
against its star's detections. What is clipped stays out.

**Dense and sparse.** Each star's position is eliminated from the fit, which leaves a system of equations in the
images' coefficients alone, with a block for every pair of images that share a star. In a deep stack nearly every pair
does, and the system is solved as one dense matrix. In a mosaic most pairs don't, and with `solver = :sparse` (chosen by
`:auto` for a group of 64 images or more whose median star is in under a tenth of them) only those blocks are stored.
The constraints that tie each detector's images together (an image without a term of the common part takes the mean
of the detector's images with it, and above the detector's common order each term's coefficients sum to zero over its
images) then become a few extra equations around
the images' own coefficients, which CHOLMOD factors. The solution and its covariance are the same to rounding. The
covariance is computed only for the image pairs that share stars, which is all the outputs read.

### [The common part](@id register_common)

Every exposure from one detector shares its distortion model (for
WFC3/IR, the same SIP polynomial in every file's WCS). An error in that model needs the same correction, as a function
of pixel position, in every image from that detector, whatever its pointing or roll. So each image's increment is
written as its detector's common part, shared by the detector's images, plus the image's own part, that may depend on
its pointing, roll, and anything else particular to that exposure. For each polynomial term, the common part is the
average of that term's coefficient over the detector's images in the group. Writing the increments this way assumes
nothing by itself. It separates the two parts because the data constrain them differently.

An image's detector is its loader's `instrument` and `detector` together ([`detector_key`](@ref
CrowdPhot.Astrometry.detector_key)), such as `WFI/WFI07` for a Roman detector or `WFC3/IR`. Each Roman detector, and
each chip of a camera with several, has its own distortion and so its own common part. Images whose metadata names no
detector share one.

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

The common order sets how far the reference is trusted for the shared distortion, and each detector has its own. It is
chosen like the images' own orders, by how well the solve predicts held-out reference stars, up to `common_max_order`
and to the highest order an image took. Each candidate order is solved with every detector at it, and each detector
takes its order from the reference stars its own images detect. Up to a detector's common order, every coefficient is
fitted. Above it, its images' increments are held to average zero, so only their own parts are fitted, and the shared
distortion stays as `photometry image` fitted it against the reference. An image whose own order is below its
detector's common order takes the common part for the terms it lacks, so a shared distortion is corrected in every
image from that detector.

### [Few reference stars](@id register_few)

A detector's common part is at most the order its images' reference stars can fix, in each group it is in (as many
stars as the order's terms). A warning says so when that lowers `common_max_order`, or when the detector's images
detect fewer than 10 reference stars. With fewer than 10 reference stars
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

### [The pixel-phase check](@id register_phase_check)

The per-image fit corrects each image's positions for a [pixel-phase bias](@ref astrometry_phase) measured on its
reference stars. `register_images` checks what is left, from data that correction did not use: each detection's offset
from the mean of its star's other detections, which the dithers put at other phases (the report's `phase` per band, and
`phase_rms_y`, `phase_rms_x`, `phase_p` per image in `images`).

- Each offset is weighted by its detection's covariance with its band's median floor, not its image's (a
  bias inflates its own image's floor, which would weigh that image down and hide it), plus the covariance of the other
  detections' mean it is taken from.
- Per image, it fits the first harmonic and gives its rms over phase per axis and its test's p-value against no bias.
  Per band (its images in the solve), it gives the harmonics chosen by the same nested tests as the correction's (`phase_terms`,
  `phase_p`), with the coefficients, ``T`` and its p-value, the rms over phase per axis (mpx), each test, the detections
  used, and the floor they were weighted with.
- A band or an image whose bias is significant at `phase_p` and above 2 mpx rms over phase on either axis gets a warning
  (2 mpx is about half the astrometric floor of the best bands in the Roman and WFC3/IR examples). With ``10^4`` or more precise
  detections the test finds a fraction of a mpx, so the threshold decides. The p-values treat the offsets as independent,
  though those of one star share its other detections: with noisy detections or few distinct phases they can let
  through a spurious warning now and then. A band's fit averages its images, so an image the correction missed shows
  in its own columns more clearly than in its band's.
- The check sees only what the dithers can. An offset is a detection's bias less its star's other detections', and the fit models
  only the first, so the amplitudes depend on how the dithers place each star's phases and are not calibrated measures
  of the bias left. A bias a star has alike in every image cancels: with dithers of small fractions of a pixel, or of
  whole pixels, the check reads low or nothing. With two images half a pixel apart, the first harmonic reads double.
  With dithers that spread each star's phases widely (the mean resultant length of a star's phases 0.2 to 0.5 in the
  Roman and WFC3/IR examples), it reads about right.

The check changes nothing: no catalog, PSF, or map.

### The API

```@docs
register_images
RegisterOptions
CrowdPhot.Astrometry.capped_stars
CrowdPhot.Astrometry.detector_key
```
