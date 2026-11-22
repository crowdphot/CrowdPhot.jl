```@meta
CurrentModule = CrowdPhot.Joint
```

# [Joint Output](@id joint_output)

[`fit_joint_multipass`](@ref) returns, among other things, a source `catalog` and, on request, a `forced` table of
forced photometry. [`fit_joint_tiled`](@ref), [`merge_tiles`](@ref) and [`fit_joint_region`](@ref) return the same
two, merged or limited to their area. This page describes their columns and how the statistics in them are measured.

## The catalog

The catalog is a `StructArray`, which is a Tables.jl table with one row per source. Its columns come in this order.

| Column | Meaning |
|:--|:--|
| `source_id` (Int32) | the source's row, `1:N`; a key that survives filtering and sorting (see [Forced Photometry](@ref forced_photometry)) |
| `u`, `v` | the position on the fit's frame (frame px) |
| `ra`, `dec` | the position on the sky (deg) |
| `u_err`, `v_err`, `uv_cov` | the position's errors and their covariance (frame px, frame px²) |
| `flux_<band>`, `flux_err_<band>` | the source's flux in each band, in that band's flux units, and its error |
| `significance`, `significance_<band>` | the detection significance, over all bands and per band |
| `nimg` (Int32) | the number of images with data at the source |
| `pass_number` | the detection pass that found the source |
| statistics | the joint statistics below: the default set, then those requested by `columns` |
| `bkg_*_<band>` | with `options.background_covariance` (below) |

A quantity measured per band carries the band in its name (`chisq_F146`); a quantity of the source as a whole does
not (`spread_model`). An error column is the statistic's name with `_err` before the band (`flux_err_F146`,
`spread_model_err_F146`).

The keyword `columns` adds statistics to the default set by name. A name ending in `_b` asks for the per-band
version of a statistic that is pooled by default, such as `:spread_model_b`, which gives `spread_model_<band>` and
`spread_model_err_<band>` for every band. An unknown name throws, listing the names available.

## [Joint Statistics](@id joint_statistics)

The joint statistics describe how well each source's model matches the data and how its light is distributed
compared with its PSF. They extend the single-image statistics of [`MultiPassPhotResult`](@ref CrowdPhot.MultiPassPhotResult) to many images and
bands. With one image, a band's statistic and the pooled one are the same.

### When and where they are measured

The statistics are measured once, at the end of the fit, at the catalog's final positions and fluxes: after the
terminal fit and, with `options.background_covariance`, after its final step. The model of every source is rendered
at those values, and the statistics read

- the **residual** ``r_i`` = data − background − the model of every source, at each pixel ``i``;
- the **clean cutout** ``c_i``: the residual with this source's own model added back where it was subtracted (inside
  its model box). Its neighbors stay subtracted, so their light does not bias the source's shape;
- the **reference** ``f_e P_i``: this source's own model in image ``e``, where ``P_i`` is the image's PSF at the
  source's position (unit flux, integrated over the pixel) and ``f_e = s_e F_b`` its flux in the image's units
  (``F_b`` the band flux, ``s_e`` the image's flux scale);
- the fit's **weights** ``w_i`` (inverse variances), except the aperture moments, which use the background-only
  weights ``1/\mathrm{rms}_i^2`` (see below).

Each statistic is a function of a few sums over pixels. For every source in every image the sums are accumulated
over a small box about the source's pixel. The **fit box** is the box of half-width `fit.fit_rad` the fit itself
used; the core, sharpness and aperture statistics use the boxes their definitions give.

### Pooling over images and bands

Images differ in their units, noise and PSF. Each image's sums are taken in units of the source's own flux: a sum
that is linear in the data is multiplied by the image's flux ``f_e``, and one that is quadratic in the model by
``f_e^2``. In those units, a band's statistic is formed from the sums of that band's images, and a **pooled**
statistic from the sums of every image. This has three consequences.

- **Images count by their S/N.** An image where the source is faint, or the noise high, contributes little.
- **A source that is its PSF reads exactly the PSF-like value,** 1 for a ratio and 0 for a difference, whatever the
  mix of images and PSFs, because the reference is pooled with the same weights as the data.
- **The pooled value is not an average of per-image values.** Ratios of noisy per-image sums are biased at low S/N.
  Pooling the sums first keeps the bias to that of the source's total S/N, which matters most for the faint
  sources that make up most of a catalog.

Positions and shapes are taken in the frame's ``(u, v)`` axes, in arcsec: each pixel's offset from the source is
mapped through the image's local map to the frame, so rotated images and images with different pixel scales add
directly.

Sharpness and the core statistics are centered on the pixel where the source's **model** peaks (within one pixel of
its position), not on the brightest pixel of the data. Centering on the brightest data pixel selects a pixel whose
noise is high, which biases faint sources toward a sharper reading. Centered on the model's peak, the pixels used do
not depend on the noise. `sharpness` is then linear in the data (its denominator is the noiseless model), so it is
unbiased and its error is exact for the pixel noise; the core statistics are ratios of noisy sums and keep a small
bias at low S/N.

### The default statistics

| Columns | Group | Meaning |
|:--|:--|:--|
| `chisq_<band>` | fit | the reduced χ² of the source's fit boxes in the band |
| `npix_<band>` (Int32) | fit | the good pixels of those fit boxes: the pixels that entered the fit |
| `crowding_<band>` | fit | how much of the source's measured flux is its neighbors' light (mag) |
| `flux_chi2_<band>` | fit | the reduced χ² of the band's images' fluxes about their mean: a defect or cosmic ray in one exposure, or variability |
| `shift_chi2` | shift | the reduced χ² of the bands' positions about the shared one: a blend of two stars of different colors |
| `spread_model`, `spread_model_err` | spread | extendedness: 0 for a point source, positive when extended |
| `sharpness`, `sharpness_err` | sharp | the core's peakedness: 1 for a point source, below 1 when broader, above 1 when sharper (a hot pixel) |

### The fit-quality statistics

For a band ``b`` with ``N_b`` good pixels in its images' fit boxes, out of ``N`` over every band,
```math
\mathrm{chisq}_b = \frac{\sum_{i \in b} w_i r_i^2}{N_b - p_b}, \qquad p_b = 1 + 2\,\frac{N_b}{N},
```
where ``p_b`` charges the band its flux and its share of the position. `npix_<band>` is ``N_b``.

Crowding compares the source's flux measured with its neighbors present and with them subtracted, by the same
matched filter, ``q_i = s_e P_i`` (the model per unit band flux):
```math
\mathrm{crowding}_b = 2.5 \log_{10} \frac{\sum_i w_i q_i\, d_i}{\sum_i w_i q_i\, c_i},
```
with ``d_i`` = data − background. It is 0 for an isolated source and grows as neighbors' light enters its fit
boxes.

The flux consistency compares the flux each image measures on its own, at the shared position with the neighbors
subtracted, with their weighted mean:
```math
F_e = \frac{\sum_i w_i q_i c_i}{\sum_i w_i q_i^2}, \quad \sigma_e^2 = \frac{1}{\sum_i w_i q_i^2}, \qquad
\mathrm{flux\_chi2}_b = \frac{1}{n_b - 1} \sum_{e \in b} \frac{(F_e - \bar F_b)^2}{\sigma_e^2},
```
where ``\bar F_b`` is the inverse-variance mean of the band's ``F_e`` and ``n_b`` the number of the band's images with
data. These ``F_e`` are the forced-photometry fluxes (below). `flux_chi2_<band>` is `NaN` for a band seen in one image.

`:qfit`, `:qfit_expected` and `:qfit_z`, available by name, are L1 versions of the χ² (as in
[`MultiPassPhotResult`](@ref CrowdPhot.MultiPassPhotResult)) over a band's fit boxes, with ``\sigma_i = w_i^{-1/2}``:
```math
\mathrm{qfit}_b = \frac{\sum_i |r_i|}{\sum_{e \in b} f_e}, \qquad
\mathrm{qfit\_expected}_b = \sqrt{2/\pi}\, \frac{\sum_i \sigma_i}{\sum_{e \in b} f_e}, \qquad
\mathrm{qfit\_z}_b = \frac{\sum_i |r_i|/\sigma_i - \sqrt{2/\pi}\, N_b \sqrt{1 - p_b/N_b}}{\sqrt{(1 - 2/\pi) N_b}\, \sqrt{1 - p_b/N_b}}.
```
`qfit_z` is close to a standard normal for a good fit. These rank sources almost exactly as `chisq_<band>` does.

### Position consistency

A joint fit gives a source one position. If the source is a blend of two stars of different colors, a blue band sees
the blue star's light and a red band the red one's, so the bands would put it in different places. For each band,
the step in position (with the band's flux free) that its images ask for, from the derivatives of the source's model
``f_e \nabla P_i`` and the residual against the untruncated model ``c_i - f_e P_i``, is ``\delta_b`` with
information ``S_b`` (2×2, the band's flux eliminated). With ``p`` the step all bands ask for together,
```math
\mathrm{shift\_chi2} = \frac{1}{2(n_B - 1)} \sum_b (\delta_b - p)^\mathsf{T} S_b\, (\delta_b - p),
```
over the ``n_B`` bands with data. It is `NaN` for a source seen in one band.

### Extendedness: `spread_model`

SExtractor's star/galaxy discriminant, in the joint fit's pooled form. With the clean cutout ``c_i``, the PSF
``P_i`` and the PSF convolved with a small circular exponential disk (scale length FWHM/16) ``G_i``,
```math
\mathrm{spread\_model} = \frac{\sum f_e w_i G_i c_i}{\sum f_e w_i P_i c_i} - \frac{\sum f_e^2 w_i P_i G_i}{\sum f_e^2 w_i P_i^2},
```
over the fit boxes of every image (pooled) or of a band's images (`:spread_model_b`). It is near 0 for a point
source, positive for an extended one and negative for a source sharper than the PSF. Its error comes from the pixel
noise, ``\sigma_i^2 = 1/w_i``, propagated through the ratio.

### Peakedness: `sharpness`

DAOPHOT's SHARP, measured on the clean cutout and referenced to the model. About the model's peak pixel ``k``, the
footprint is the box of half-width ``h = \max(2, \lfloor 0.72\, \mathrm{FWHM} \rfloor)`` (FWHM the image PSF's
effective FWHM, native px), less ``k`` itself, with ``n`` good pixels. Each image contributes
```math
N_e = \omega_e \Big(c_k - \tfrac{1}{n} \sum_{j} c_j\Big), \qquad
D_e = \omega_e \Big(f_e P_k - \tfrac{1}{n} \sum_{j} f_e P_j\Big), \qquad \omega_e = f_e \bar w_e,
```
with ``\bar w_e`` the footprint's mean weight, and
```math
\mathrm{sharpness} = \frac{\sum_e N_e}{\sum_e D_e}, \qquad
\sigma^2 = \frac{\sum_e \omega_e^2 \big(1/w_k + \sum_j (1/w_j)/n^2\big)}{\big(\sum_e D_e\big)^2}.
```
The reference ``D_e`` is noiseless, so the error is exact for the pixel noise. A point source reads 1. A galaxy, or
any source broader than the PSF, reads below 1. A hot pixel or a cosmic ray at the source's center reads above 1, but
one beside the center raises the footprint's mean and reads below 1: on single images, look for departures from 1 in
either direction.

### The core and the aperture moments

These are available by name, pooled by default and per band with `_b`. They are weaker star/galaxy separators than
`spread_model` and `sharpness`, but useful for mapping PSF residuals over a field and for comparison with the
single-image catalogs.

**The 3×3 core** (group core), about the model's peak pixel. A quadratic surface is fitted to the clean cutout's nine
pixels and to the reference's, and its curvature taken in the frame's axes (``L = -\operatorname{tr}(M^\mathsf{T} H M)``,
``H`` the surface's pixel Hessian and ``M`` the image's pixel-per-arcsec Jacobian). Each image weighs in by
``\omega_e = f_e \bar w_e``.
- `curvature_core`: ``(L_c / a_c) / (L_r / a_r)``, the clean core's curvature over its amplitude ``a`` relative to the
  reference's: 1 for a point source, below 1 when broader.
- `compactness_core`: the reference's second-moment trace over the clean cutout's, from the nine pixels' moments in
  the frame's axes: 1 for a point source.
- `ellipticity1_core`, `ellipticity2_core`: the clean core's ellipticity minus the reference's, ``e_1 =
  (s_{uu} - s_{vv})/(s_{uu} + s_{vv})``, ``e_2 = 2 s_{uv}/(s_{uu} + s_{vv})``.

**The aperture moments** (group aperture): moments of the clean cutout and of the reference under a Gaussian window
matched to each image's PSF (``\sigma_w`` = FWHM/2.355, out to ``5\sigma_w``), with the background-only weights
``1/\mathrm{rms}^2``, so that a bright source does not down-weight its own core. Their errors come from the fit weights.
- `compactness_aperture`: the reference's windowed second-moment trace over the clean cutout's: 1 for a point source,
  below 1 when extended;
- `ellipticity1_aperture`, `ellipticity2_aperture`: the clean cutout's windowed ellipticity minus the reference's;
- `ellipticity_sq_resid`: ``\Delta e_1^2 + \Delta e_2^2`` less its noise expectation, near 0 for a point source.

### Groups and what a request computes

Statistics are computed in groups: requesting any statistic of a group computes the whole group, and the other
statistics of the group then cost almost nothing more to write. The groups share one render of each source's model per
image, so each group's cost is what it adds to that render.

| Group | Statistics |
|:--|:--|
| fit | `chisq`, `npix`, `crowding`, `flux_chi2`, `qfit`, `qfit_expected`, `qfit_z`, and the forced fluxes of `:flux_forced` |
| shift | `shift_chi2` |
| spread | `spread_model`, `:spread_model_b` |
| sharp | `sharpness`, `:sharpness_b` |
| core | `curvature_core`, `compactness_core`, `ellipticity1_core`, `ellipticity2_core`, and their `_b` versions |
| aperture | `compactness_aperture`, `ellipticity1_aperture`, `ellipticity2_aperture`, `ellipticity_sq_resid`, and their `_b` versions |

The fit group always runs, since the default set includes it. A pooled statistic and its per-band version come from the
same sums, so asking for both costs no more than one. The aperture group also needs a host copy of the background RMS
when the fit runs on a GPU. 
On a crowded field (18 images in 4 bands, 600,000 sources, 10.8 million source-image stamps, 18 threads), where the
whole fit took 78 s:

| Request | Time | Added to the fit group |
|:--|--:|--:|
| fit group only | 2.8 s | |
| `:flux_forced` | 3.0 s | 0.1 s |
| shift | 3.9 s | 1.0 s |
| sharp | 3.2 s | 0.3 s |
| core | 3.7 s | 0.9 s |
| spread | 9.4 s | 6.6 s |
| aperture | 11.7 s | 8.9 s |
| the default set (fit, shift, spread, sharp) | 10.3 s | |
| every statistic | 14.9 s | |

Spread and aperture cost the most because they need the PSF over a larger stamp: spread convolves the PSF with the disk
over the fit box, and aperture reaches out to five times the window's width. The costs do not add, since every group
shares the largest stamp the request needs.

### Using the statistics

- **Point sources and galaxies.** `spread_model` (or `spread_model / spread_model_err`, a significance) and
  `sharpness` are the best separators, and carry nearly the same information; either one serves. They work over all
  bands at once, and are at least as good as the best single band. Shapes (the ellipticities) add little: at low S/N
  the shape is too noisy, and a small galaxy convolved with the PSF is nearly round.
- **Bad fits.** `chisq_<band>` grows with brightness, because a bright star's model error (its PSF's imperfection) is
  large compared with its noise. Cut relative to its trend with magnitude rather than at a fixed value.
- **Cosmic rays and defects in one exposure.** `flux_chi2_<band>` finds them: one image's flux disagrees with the
  others'. Pooled shape statistics cannot, since one exposure of many barely moves them.
- **Blends.** `shift_chi2` finds blends of stars of different colors. Blends of similar colors read as extended
  (`spread_model`, `sharpness`).
- **Neighbors' light.** `crowding_<band>` says how much of a source's raw flux in each band belongs to its neighbors.
- **Coverage.** `npix_<band>` says how many pixels measured the source in each band: few at an image's edge or on a
  masked area.
- **Single images** (`photometry image`, one image). The pooled statistics equal the image's own. `sharpness` is the
  hot-pixel test: a hot pixel reads far from 1, in either direction. `flux_chi2` and `shift_chi2` are `NaN`.

The statistics' errors, and the χ² values, take the noise as the only error. Where the PSF model or neighbors leave
structure in the residual, they read high for every source alike, so set thresholds from the catalog's own population
(the stellar locus at each magnitude) rather than from their nominal distributions.

## [Forced Photometry](@id forced_photometry)

`columns = (:flux_forced,)` returns a separate table, `forced`, of each source's flux measured in every image on its
own, at the catalog's position, with its neighbors subtracted at their catalog fluxes. It is the light version of
per-image photometry: it adds no fit, since these are the fluxes ``F_e`` the flux-consistency statistic already
computes, and it serves time-series work that needs a flux per exposure.

| Column | Type | Meaning |
|:--|:--|:--|
| `source_id` | Int32 | the source's `source_id` in the catalog |
| `image` | Int32 | the image's index in the `images` the fit was given (for a tile or region, in the caller's `images`) |
| `flux`, `flux_err` | Float32 | ``F_e`` and ``\sigma_e`` above, in the band's flux units (the image's flux scale applied) |
| `npix` | Int16 | the good pixels of the source's fit box in the image |
| `chisq` | Float32 | the fit box's χ² in the image, reduced by ``n_e - n_e/N_b - 2n_e/N`` for its ``n_e`` pixels' share of the fit's parameters |
| `x`, `y` | Float32 | the source's position in the image's parent pixels, 1-based (as the image's `to_sky` takes them) |

There is one row per source and image where the source's fit box has a good pixel, sorted by source and then image.

- **The flux** is a linear quantity: it can be negative for a faint source in a noisy exposure, and averages directly.
  The inverse-variance mean of a source's fluxes over a band's images is close to the catalog's flux, which also uses
  the band's images together.
- **The error** is the pixel noise's only. It does not include the uncertainty of the neighbors' fluxes or of the
  background covariance, so it is smaller than the catalog's error would suggest for one image.
- **A variable neighbor** is subtracted at its catalog flux, so its variability leaks into the source's fluxes, as in
  any forced photometry; `chisq` flags exposures where the subtraction or the source misfits.
- **`source_id`** joins the table to the catalog, also after either has been filtered or sorted. Tile merges and
  regions renumber both together.

Per-image catalogs with positions fitted per image, and per-image statistics, are planned as a separate step that
starts from a joint catalog.

## Background covariance columns

With `options.background_covariance` (see [`JointLoopOptions`](@ref)) the catalog always has

- `bkg_struct_<band>` (Float32): the smooth background structure's standard deviation per frame pixel at the
  source's mesh cell, over the median pixel noise there; above about 1 the structure exceeds the noise;
- `bkg_flag_<band>` (Int8): 0 corrected, 1 corrected approximately (the flux error may be slightly too large), 2 no
  background covariance estimate at the source (only the PSF-model error is applied), 3 not corrected (the fit's
  values are kept), −1 no data in the band;

and `columns` may add `:bkg_err_ratio` (the band's flux error over the one without the background covariance) and
`:bkg_shift` (the flux change it made, in units of the final error). These are `NaN` where the flag is not 0 or 1.

## Tips

Here we summarize tips for using CrowdPhot's outputs, including cuts you can apply to the output catalogs to get
"clean" samples of stars in different conditions.

### Crowded fields

### Sparse fields

In sparse fields, typical of high Galactic latitudes, galaxies can outnumber stars which creates problems for
software designed to operate in crowded fields. CrowdPhot has a tendency to shred such galaxies
into many point sources -- this occurs even when their light profiles are smooth, as stars are fitted to noise
peaks in the galaxy profiles. Effective cuts for removing such sources, calibrated on Roman data, are described
below.

On a high-latitude Roman WFI field (18 images in 4 bands, one detector), 84% of the catalog's sources had another
source within 3 frame pixels (0.3″): most of the catalog was pieces of galaxies, and of one saturated star's halo
and diffraction spikes. Of the 13,873 sources detected in every band, three cuts in this order left 629 point
sources.

1. **SNR.** Keep sources with `flux_<band> / flux_err_<band>` at least 5 in every band you will use.
2. **Extended sources.** Remove a source when
   ```math
   |\mathrm{sharpness} - 1| > \max(3\,\sigma_\mathrm{sharpness},\ 0.25) \quad \text{or} \quad
   \mathrm{spread\_model} > \max(3\,\sigma_\mathrm{spread\_model},\ 0.005).
   ```
   We find this to be very effective, removing 92% of the detected sources, most of which are the galaxies and
   their pieces, which form a
   cloud near `sharpness` 0.7 and `spread_model` +0.012, well apart from the point sources near 1 and 0.
   `spread_model` alone flagged 12,586 of them, and `sharpness` added 191. The fixed floors matter for bright stars,
   whose errors are so small that small PSF model imperfections would otherwise reject them. Isolated bright stars
   in this scene read `sharpness` 1.0 to 1.2 and `spread_model` within ±0.003.
3. **Pieces beside a brighter source.** Remove a source that has a brighter catalog source within about 3 frame
   pixels. A galaxy's compact knots, and the spurious sources around a star's imperfectly modeled wings, can read
   point-like and survive the previous cut, but they sit next to their parent. Of the point sources left after cut 2,
   62% had a neighbor that close, where chance alignments at this field's density account for 13%. The cut also
   removes real stars that happen to lie beside a brighter source, about that 13%. This cut should only be done **if
   necessary** and should not be applied in crowded fields.

In code, with the catalog `c` and its bands `bands`:
```julia
using NearestNeighbors: KDTree, inrange
detected = reduce(.&, [getproperty(c, Symbol(:flux_, b)) ./ getproperty(c, Symbol(:flux_err_, b)) .>= 5 for b in bands])
point = @. (abs(c.sharpness - 1) <= max(3 * c.sharpness_err, 0.25)) & (c.spread_model <= max(3 * c.spread_model_err, 0.005))
flux = getproperty(c, Symbol(:flux_, first(bands)))
near = inrange(KDTree(permutedims(hcat(c.u, c.v))), permutedims(hcat(c.u, c.v)), 3.0)
alone = [all(j -> j == i || !(flux[j] > flux[i]), near[i]) for i in eachindex(flux)]
good = detected .& point .& alone
```
A source without the shape statistics (`NaN`, for example with no usable pixel) fails `point`. Saturated stars and
the sources around them are best removed separately, since their halos and spikes break into many sources over a
large area, some of them point-like.

The other statistics added little here. A cut on the largest `chisq_<band>`, relative to the point sources' own
trend with magnitude (it grows steeply for bright stars), removed 23 more sources, and one on `shift_chi2` none.

**Use fewer detection passes.** The later passes exist for crowded fields, where faint stars appear only once their
bright neighbors are fitted and subtracted. In a sparse field they mostly split extended sources further. On this
field, the first pass found 96% of the point sources that survived the cuts. Passes 2 to 10 added 62,724 sources, of
which 27 survived, and those 27 sat a median 1.8 frame pixels from another source. Worse, the extra passes make
galaxy cores look like stars: the pieces split off a galaxy absorb its extended light, so its core reads nearly
point-like and passes cut 2. A single pass (`JointLoopOptions(max_iter = 1)`) gave 21,300 sources instead of 83,501,
523 point sources after the cuts, and the same photometry for the point sources both runs kept (median differences
of 0.002 mag or less, about 0.05 of their errors). Of the 629 point sources the 10-pass run kept, 127 failed the
cuts in the single pass, nearly all as extended: with nothing split off them, they read `spread_model` +0.016
against +0.004 with their pieces around them. On sparse fields, limit the number of passes to 1 or 2.

## Bright stars

