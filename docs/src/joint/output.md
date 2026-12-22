```@meta
CurrentModule = CrowdPhot.Joint
```

# [Joint Output](@id joint_output)

[`fit_joint_multipass`](@ref) returns, among other things, a source `catalog` and, on request, a `forced` table of
forced photometry. [`fit_joint_tiled`](@ref), [`merge_tiles`](@ref), and [`fit_joint_region`](@ref) return the same
two, merged or limited to their area. This page describes their columns, then how to use the statistics in them, and
last how the statistics are measured.

## The catalog

The catalog is a `StructArray`, which is a Tables.jl table with one row per source. Its columns come in this order.

| Column | Meaning |
|:--|:--|
| `source_id` (Int32) | the source's row, `1:N`; a key that survives filtering and sorting (see [Forced Photometry](@ref forced_photometry)) |
| `u`, `v` | the position on the fit's frame (frame px) |
| `u_err`, `v_err`, `uv_cov` | the position's errors and their covariance on the frame (frame px, frame px²) |
| `ra`, `dec` | the position on the sky (deg) |
| `ra_err`, `dec_err`, `radec_cov` | the position's errors and their covariance on the sky (deg, deg²); `ra_err` is ``\cos\delta`` times the error of ``\alpha`` (see [Sky errors](@ref joint_sky_errors)) |
| `flux_<band>`, `flux_err_<band>` | the source's flux in each band, in that band's flux units, and its error |
| `significance`, `significance_<band>` | the detection significance, over all bands and per band |
| `nimg` (Int32) | the number of images with data at the source |
| `pass_number` | the detection pass that found the source, or 0 for a source of the `initial_catalog` |
| `initial_row` (Int32) | with an `initial_catalog` only: the source's row in it, or 0 for a source the run detected (see [Warm starts](@ref joint_warm_starts)) |
| statistics | the joint statistics ([below](@ref joint_statistics)): the default set, then those requested by `columns` |
| `bkg_*_<band>` | with `options.background_covariance` ([below](@ref joint_bkgcov_columns)) |

A quantity measured per band carries the band in its name (`chisq_F146`); a quantity of the source as a whole does
not (`spread_model`). An error column is the statistic's name with `_err` before the band (`flux_err_F146`,
`spread_model_err_F146`).

### [Sky errors](@id joint_sky_errors)

`ra_err` is ``\cos\delta`` times the error of ``\alpha``, as in Gaia's catalogs, so it is an angle on the sky. With
`radec_cov`, `ra_err` and `dec_err` form the position's 2×2 covariance matrix on the sky. They include everything the
frame errors include: the pixel noise, and with `options.background_covariance` its corrections. They do not include
the error of the images' maps to the sky (their registration).

The frame position's covariance is carried to the sky through the frame's local Jacobian at the source, computed
exactly from the frame's projection,
```math
J = \begin{pmatrix}
\cos\delta \, \frac{\partial \, \alpha}{\partial \, u} & \cos\delta \, \frac{\partial \, \alpha}{\partial \, v} \\
\frac{\partial \, \delta}{\partial \, u} & \frac{\partial \, \delta}{\partial \, v}
\end{pmatrix},
```
as
```math
\begin{pmatrix} \mathrm{ra\_err}^2 & \mathrm{radec\_cov} \\ \mathrm{radec\_cov} & \mathrm{dec\_err}^2 \end{pmatrix}
= J \begin{pmatrix} \mathrm{u\_err}^2 & \mathrm{uv\_cov} \\ \mathrm{uv\_cov} & \mathrm{v\_err}^2 \end{pmatrix} J^\mathsf{T}.
```

### Positions in one image's pixels

A catalog's positions are on the frame. [`image_positions`](@ref CrowdPhot.Joint.image_positions)`(catalog,
R.maps[e]; origin)` gives them in image `e`'s pixels, `x`, `y`, `x_err`, `y_err`, and `xy_cov`, the frame covariance
carried by the map's Jacobian. For a fit of one image, this is its catalog in the image's pixels, which
[`fit_image_astrometry`](@ref CrowdPhot.Astrometry.fit_image_astrometry) takes. A source seen in several images has a
position in each, so a joint catalog has no pixel columns of its own.

## [Joint Statistics](@id joint_statistics)

The joint statistics describe how well each source's model matches the data and how its light is spread compared with
its PSF. They are measured once, at the end of the fit, and they extend the single-image statistics of
[`MultiPassPhotResult`](@ref CrowdPhot.MultiPassPhotResult) to many images and bands.

### [The statistics at a glance](@id joint_statistics_table)

Every statistic is listed below. The default ones are always in the catalog. The others are added by name with the
`columns` keyword, for example `columns = (:epoch, :spike_ratio)` (the CLI's `columns` setting takes the same names
as strings). A statistic of the whole source is pooled over all of its images; its `_b` name gives one value per band
instead (`:spread_model_b` gives `spread_model_<band>` and `spread_model_err_<band>`). An unknown name throws, listing
the names available.

| Statistic | Default | Per band | What it tells you |
|:--|:--|:--|:--|
| [`chisq_<band>`](@ref joint_fit_quality) | yes | always | how well the model fits the source's pixels (reduced χ²) |
| [`npix_<band>`](@ref joint_fit_quality) | yes | always | how many good pixels measured the source; few at an image's edge or on masked pixels |
| [`crowding_<band>`](@ref joint_fit_quality) | yes | always | how much brighter (mag) the source would read if its neighbors were not modeled |
| [`flux_chi2_<band>`](@ref joint_fit_quality) | yes | always | whether the band's exposures agree on the flux; high for a cosmic ray or defect in one exposure, or a variable source |
| [`shift_chi2`](@ref joint_shift) | yes | no | whether the bands agree on the position; high for a blend of stars of different colors |
| [`spread_model`](@ref joint_spread) | yes | `_b` | extendedness: 0 for a point source, positive when extended |
| [`sharpness`](@ref joint_sharpness) | yes | `_b` | peakedness: 1 for a point source, below 1 when broader, above 1 when sharper (a hot pixel) |
| [`qfit`](@ref joint_fit_quality), `qfit_expected`, `qfit_z` | no | always | fit quality from absolute residuals, so one bad pixel counts for less |
| [`epoch`](@ref joint_epoch) | no | no | the time the source's position refers to; needs every image's `epoch` |
| [`spike_ratio`](@ref joint_spike_ratio) | no | no | whether the source could be light of a bright star's diffraction spike; needs an extended PSF model (`wings`) |
| [the core set](@ref joint_core_aperture) | no | `_b` | the shape of the source's central 3×3 pixels compared with the PSF's |
| [the aperture set](@ref joint_core_aperture) | no | `_b` | the source's shape under a window matched to the PSF, compared with the PSF's |
| [`bkg_struct`, `bkg_flag`](@ref joint_bkgcov_columns) | yes | always | with `background_covariance` on: the background structure near the source, and how its correction went |
| [`bkg_err_ratio`, `bkg_shift`](@ref joint_bkgcov_columns) | no | always | with `background_covariance` on: how much it changed the flux error and the flux |
| [`flux_forced`](@ref forced_photometry) | no | | a separate `forced` table: each source's flux in every image |
| [`position_steps`](@ref forced_photometry) | no | | adds each image's own position step to the `forced` table |

A statistic with an error also gives the error (`spread_model_err`, `sharpness_err`, and the aperture set's). The core
set is `curvature_core`, `compactness_core`, `ellipticity1_core`, and `ellipticity2_core`. The aperture set is
`compactness_aperture`, `ellipticity1_aperture`, `ellipticity2_aperture`, and `ellipticity_sq_resid`. A "`_b`" in
the per-band column means the per-band values are requested by the name with `_b` appended, such as
`:spread_model_b`. `position_steps` implies `flux_forced`.

With only one image, a band's value and the pooled one are the same.

### Using the statistics

- **Point sources and galaxies.** `spread_model` (or `spread_model / spread_model_err`, a significance) and
  `sharpness` are the best separators, and carry nearly the same information; either one serves. They work over all
  bands at once, and are at least as good as the best single band. Shapes (the ellipticities) add little, since at
  low S/N the shapes are too noisy.
- **Bad fits.** `chisq_<band>` grows with brightness, because a bright star's model error (its PSF's imperfection) is
  large compared with its noise. Cut relative to its trend with magnitude rather than at a fixed value.
- **Cosmic rays and defects in one exposure.** A high `flux_chi2_<band>` means the band's images disagree on the
  source's flux, most often because one exposure has a cosmic ray or defect on the source, or because the source
  varies. The catalog's flux in that band includes every exposure, the bad one too. Either treat the band's flux as
  suspect, or request `:flux_forced`, find the discrepant image (its `flux` far from the others, usually with a high
  `chisq`), and recompute the band's flux without it as the inverse-variance mean of the other images' `flux`. Pooled
  shape statistics cannot find these defects, since one exposure of many barely moves them.
- **Blends.** `shift_chi2` finds blends of stars of different colors. Blends of similar colors read as extended
  (`spread_model`, `sharpness`).
- **Neighbors' light.** `crowding_<band>` says how much brighter (mag) the source would be in each band if its
  neighbors were not modeled.
- **Diffraction spikes.** `spike_ratio > 1` removes most of the chains of sources along bright stars' spikes. It also
  removes real low-significance stars on a spike, so the threshold trades off completeness (keeping all the real
  stars) against purity (removing all the spurious sources fitted to the spikes); a lower threshold removes more of
  both.
- **Coverage.** `npix_<band>` says how many pixels measured the source in each band: few at an image's edge or on a
  masked area.
- **Single images** (`photometry image`, one image). With only one image there is nothing to pool, so each statistic
  is just that image's value. `sharpness` is the hot-pixel test: a hot pixel reads far from 1, in either direction.
  `flux_chi2` and `shift_chi2` are `NaN`.

The statistics' errors, and the χ² values, take the pixel noise as the only error. Where the PSF model or neighbors
leave structure in the residual, they read high for every source alike, so set thresholds from the catalog's own
population (the stellar locus at each magnitude) rather than from their nominal distributions. The [Tips](@ref
joint_output_tips) below give tested cuts for crowded and sparse fields.

### What a request costs

Statistics are computed in groups. Requesting any statistic of a group computes the whole group, and its other
statistics then cost almost nothing more.

| Group | Statistics |
|:--|:--|
| fit | `chisq`, `npix`, `crowding`, `flux_chi2`, the `qfit` set, and `flux_forced` |
| shift | `shift_chi2` and `position_steps` |
| epoch | `epoch` (it uses the shift group's sums) |
| spread | `spread_model` |
| sharp | `sharpness` |
| core | the core set |
| aperture | the aperture set |
| spike | `spike_ratio` |

The groups share one render of each source's model per image, so each group's cost is what it adds to that render. The fit group always runs, since the default set includes
it. A pooled statistic and its per-band version come from the same sums, so asking for both costs no more than one.
The aperture group also needs a host copy of the background RMS when the fit runs on a GPU. `spike_ratio` makes its own
render, of the PSFs' `wings`.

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

Spread and aperture cost the most because they need the PSF over a larger stamp: spread convolves the PSF with a
small disk over the fit box, and aperture reaches out to five times its window's width. The costs do not add, since
every group shares the largest stamp the request needs. `spike_ratio` took about 2 s on a GPU for 270,000 sources.

## [Forced Photometry](@id forced_photometry)

`columns = (:flux_forced,)` returns a separate table, `forced`, of each source's flux measured in every image on its
own, at the catalog's position, with its neighbors subtracted at their catalog fluxes. It is the light version of
per-image photometry: it adds no fit, since these are the fluxes ``F_e`` the flux-consistency statistic already
computes ([Fit quality](@ref joint_fit_quality)), and it serves time-series work that needs a flux per exposure.
`columns = (:position_steps,)` returns the same table with four more columns, each image's own position step (it
implies `:flux_forced`).

| Column | Type | Meaning |
|:--|:--|:--|
| `source_id` | Int32 | the source's `source_id` in the catalog |
| `image` | Int32 | the image's index in the `images` the fit was given (for a tile or region, in the caller's `images`) |
| `flux`, `flux_err` | Float32 | the image's own flux ``F_e`` and its error ``\sigma_e``, in the band's flux units (the image's flux scale applied) |
| `npix` | Int16 | the good pixels of the source's fit box in the image |
| `chisq` | Float32 | the fit box's χ² in the image, divided by its degrees of freedom: its ``n_e`` pixels less their share of the fitted parameters (``n_e/N_b + 2n_e/N``) |
| `x`, `y` | Float32 | the source's position in the image's parent pixels, 1-based (as the image's `to_sky` takes them) |
| `dy`, `dx`, `dy_err`, `dx_err` | Float32 | with `:position_steps` only: the step this image alone would move the source from its shared position, its flux free, and the step's standard errors, in the image's pixels |

There is one row per source and image where the source's fit box has a good pixel, sorted by source and then image.

- **The flux** is a linear quantity: it can be negative for a faint source in a noisy exposure, and averages directly.
  The inverse-variance weighted mean of a source's fluxes over a band's images is close to the catalog's flux, which
  also uses the band's images together.
- **The position steps** (`:position_steps`) show how each image's own view of a source differs from the shared
  position. Averaged over many sources, an image whose steps share an offset or a gradient across it has a map to the
  sky that disagrees with the other images' ([`bootstrap_psf`](@ref) reports this for its PSF stars). They are
  linearized at the shared position, so they are accurate only for steps small next to the PSF.
- **The error** is the pixel noise's only. It does not include the uncertainty of the neighbors' fluxes or of the
  background covariance, so it is underestimated.
- **A variable neighbor** is subtracted at its catalog flux, so its variability leaks into the source's fluxes, as in
  any forced photometry. `chisq` flags exposures where the subtraction or the source misfits.
- **`source_id`** joins the table to the catalog, which is useful after filtering the catalog on the joint-level
  statistics. Tile merges and regions renumber both together.

Per-image catalogs with positions fitted per image, and per-image statistics, are planned as a separate step that
starts from a joint catalog.

## [Background covariance columns](@id joint_bkgcov_columns)

With `options.background_covariance` (see [`JointLoopOptions`](@ref)) the catalog always has

- `bkg_struct_<band>` (Float32): how strong the unresolved background structure is near the source, relative to
  the pixel noise; above about 1 the structure exceeds the noise;
- `bkg_flag_<band>` (Int8): 0 means successfully corrected, 1 corrected approximately (the flux error may be
  slightly too large), 2 no background covariance estimate at the source (only the PSF-model error is applied),
  3 not corrected (the fit's values are kept), −1 no data in the band;

and `columns` may add `:bkg_err_ratio` (the band's flux error over the one without the background covariance) and
`:bkg_shift` (the flux change it made, in units of the final error). These are `NaN` where the flag is not 0 or 1.

## [Tips](@id joint_output_tips)

Here we summarize tips for using CrowdPhot's outputs, including cuts you can apply to the output catalogs to get
"clean" samples of stars in different conditions.

### Crowded fields

The examples below are from the core of a globular cluster (18 images in 4 bands, one detector, about 600,000
sources).

**Turn on the background covariance** (`JointLoopOptions(background_covariance = true)`). In a crowded field the
background is not smooth. Between and beneath the fitted stars lies light at scales smaller than the background
estimate can follow, from stars too faint to detect, and the parts of brighter stars' wings the PSF model misses. Without
the background covariance the fit treats that light as if it were not there. Where that residual light is positive it
adds to the fluxes of the sources that fall on top of it, and where the residual light is negative it takes flux away.
It also pulls their positions, making centroids less accurate. Additionally, without this option, the reported
errors count only the independent (diagonal) pixel noise. With `background_covariance` on, CrowdPhot estimates how that
leftover light is correlated from pixel to pixel. The same stars produce it in every image of a band, so the band's
images share this structure, and CrowdPhot measures it from what their residuals have in common. It then refits each
source's flux and position treating the shared structure as correlated noise, so the source is no longer pulled by it,
and the reported errors include it. We tested this method using
artificial star tests in crowded images of a globular cluster (the same field discussed above).
At F146 24-25 mag, we find the bias of injected stars'
fluxes varied with the light around them, from 0.06 mag too faint to 0.03 too bright; with the background covariance
it stayed within 0.01. The errors also became realistic: the
scatter of the fluxes about their true values, in units of their reported errors, fell from 4.4 to 1.3 for crowded
stars (`crowding > 0.6` mag), where 1 means the errors describe the scatter. The positions improved too -- their
median offset from the truth fell from 0.087 to 0.065 pixels at 24-25 mag, and so did their errors (scatter in
units of the error fell from 2.7 to 1.4). The main cost is fitting time; on this field, turning `background_covariance`
on cost an additional minute of compute (18 threads, Apple M5 Max).
Additionally, `sharpness` becomes a bit worse as a star/galaxy separator, as some of a galaxy's extended light goes
to the background structure. We find that `spread_model` is not affected in the same way, remaining a robust star/galaxy
discriminator.

**Cut on crowding, not on shape, at the faint end.** Faint sources in a crowded field often read extended
(`sharpness` below 1, `spread_model` above 0), most likely because they are unresolved blends of faint stars rather
than galaxies. On the cluster field, the faint sources with the most residual light around them read a median
`sharpness` of 0.66 and `spread_model` +0.020, against 1.0 and 0.0 for uncrowded sources of the same brightness. A
star/galaxy cut on shape would remove many of them. `crowding_<band>` measures the neighbors' light directly, and
cutting on it cleans a color-magnitude diagram well. With both bands of a diagram required below the threshold
(sources 20 to 22.5 mag in the redder band):

| `crowding_<band>` below | Sources kept | Off the main sequence (by more than 0.2 mag) | Main-sequence width (mag) |
|:--|--:|--:|--:|
| no cut | 100% | 15.1% | 0.050 |
| 0.75 | 61% | 1.4% | 0.040 |
| 0.6 | 54% | 0.9% | 0.038 |
| 0.5 | 49% | 0.7% | 0.037 |
| 0.1 | 18% | 0.4% | 0.031 |

A threshold near 0.5 to 0.6 mag keeps about half of the stars and removes most of the sources off the sequence.
Adapt the threshold for your science case.

**Cut `chisq_<band>` against its trend.** It grows steeply for bright stars, whose PSF-model error is large compared
with their noise, so cut sources well above the stellar locus at their magnitude rather than above a fixed value.

### Sparse fields

In sparse fields, typical of high Galactic latitudes, galaxies can outnumber stars, which creates problems for
software designed to operate in crowded fields. CrowdPhot has a tendency to shred such galaxies
into many point sources -- this occurs even when their light profiles are smooth, as point sources are fitted to noise
peaks in the galaxy profiles.

The examples below are from a high-latitude Roman WFI field (18 images in 4 bands, one detector), fitted with 10
detection passes. There, 84% of the catalog's sources had another source within 3 frame pixels (0.3″): most of the
catalog was pieces of galaxies, and of one saturated star's halo and diffraction spikes.

**Use fewer detection passes.** The later passes exist for crowded fields, where faint stars appear only once their
bright neighbors are fitted and subtracted. In a sparse field they mostly split extended sources further. On this
field, the first pass found 96% of the point sources that survived the cuts below. Passes 2 to 10 added 62,724
sources, of which 27 survived, and those 27 sat a median 1.8 frame pixels from another source. Worse, the extra passes
make galaxy cores look like stars: the pieces split off a galaxy absorb its extended light, so its core reads nearly
point-like and passes the extended-source cut below. A single pass (`JointLoopOptions(max_iter = 1)`) gave 21,300
sources instead of 83,501, 523 point sources after the cuts, and the same photometry for the point sources both runs kept (median differences
of 0.002 mag or less, about 0.05 of their errors). Of the 629 point sources the 10-pass run kept, 127 failed the
cuts in the single pass, nearly all as extended: with nothing split off them, they read `spread_model` +0.016
against +0.004 with their pieces around them. On sparse fields, limit the number of passes to 1 or 2.

Of the 13,873 sources detected in every band, three cuts in this order left 629 point sources.

1. **S/N.** Keep sources with `flux_<band> / flux_err_<band>` at least 5 in every band you will use.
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

###  Bright stars

## [Warm starts](@id joint_warm_starts)

With an `initial_catalog`, [`fit_joint_multipass`](@ref) also returns `initial_dropped`, a table with one row for
each given source that is not in the catalog. Its columns are `initial_row`, the `pass` the source was dropped in (0
before the fit), and the `reason`. A reason is one of `:no_support` (no usable pixel near the source in any image,
so it is dropped before the fit), `:pruned_snr` or `:pruned_close` (the passes' pruning), `:nonpositive` (the final
fit's combined flux is not positive), `:unconstrained` (the source lost every usable pixel during the fit, or its usable pixels cannot determine its
position and fluxes), and
`:nonfinite` (a numerical failure). Every row of the `initial_catalog` is in exactly one of `catalog.initial_row` and
`initial_dropped.initial_row`. A starting catalog may therefore cover more sky than the images, and the result keeps
only the sources inside them.

With `initial_fixed_positions`, a given source's `u` and `v` are its given values exactly, and its position errors
(`u_err`, `v_err`, `uv_cov`, and the sky's) are 0. Its flux error is then conditional on that position, except with
`background_covariance`, which treats the fixed positions as free while it corrects the errors, so the flux errors
there include the position's uncertainty.

## How the statistics are measured

This section defines each statistic, in the order of [the table above](@ref joint_statistics_table). It starts with
what they all share: where they are measured, and how images and bands are combined.

### When and where the statistics are measured

The statistics are measured once, at the end of the fit, at the catalog's final positions and fluxes. This occurs after
the last fitting pass and, with `options.background_covariance`, after its final step. The model of every source is rendered
at those values, and the statistics read the quantities below. Each statistic describes one source, so the source's
index is left out: ``i`` runs over the pixels of an image ``e``, which belongs to band ``b``.

- the **residual** ``r_i`` = data − background − the model of every source, at each pixel ``i``;
- the **clean cutout** ``c_i``: the residual with this source's own model added back where it was subtracted (inside
  its model box). Its neighbors stay subtracted, so their light does not bias the source's shape;
- the **reference** ``f_e P_i``: this source's own model in image ``e``, where ``P_i`` is the image's PSF at the
  source's position (unit flux, integrated over the pixel) and ``f_e = s_e F_b`` its flux in the image's units
  (``F_b`` the band flux, ``s_e`` the image's flux scale);
- the fit's **weights** ``w_i`` (inverse variances), except the aperture moments, which use the background-only
  weights ``1/\mathrm{rms}_i^2`` (see below).

The sums run over a small box around the source in each image: the **fit box** (half-width `fit.fit_rad`, the box
the fit itself used), or for the core, sharpness, and aperture statistics, the boxes their definitions give.

### Pooling over images and bands

Each statistic is built from sums over pixels, and every term of a sum carries the factor ``f_e w_i``: the source's
flux in that image times the pixel's inverse variance. Multiplied by a data value or by the source's model, that
factor makes each term unitless, so sums from images with different units and noise add directly. A band's statistic
is formed from the sums of that band's images, and a **pooled** statistic from the sums of every image. This has
three consequences.

- **Images count by their S/N.** An image where the source is faint, or the noise high, contributes little.
- **A perfect point source reads exactly as a point source should**: 1 for `sharpness` and the other ratios, 0 for
  `spread_model` and the other differences, however many images and PSFs are combined. The source's model is combined
  across images in the same way as the data, so they always agree.
- **The pooled value is not an average of per-image values.** A ratio of noisy sums is biased when its S/N is low, and
  each image alone has less S/N than all of them together. Averaging per-image ratios would carry each image's larger
  bias. Pooling the sums first forms a single ratio at the source's full S/N, so its bias is much smaller. This
  matters most for faint sources, which make up most of a catalog.

### [Fit quality](@id joint_fit_quality)

For a band ``b`` with ``N_b`` good pixels in its images' fit boxes, out of ``N`` over every band,
```math
\mathrm{chisq}_b = \frac{\sum_{i \in b} w_i r_i^2}{N_b - p_b}, \qquad p_b = 1 + 2\,\frac{N_b}{N},
```
where ``p_b`` counts the fitted parameters attributed to the band: its own flux (1) and a share of the two position
parameters in proportion to its share of the pixels (``2 N_b / N``), since the position is fitted to every band's
pixels together. `npix_<band>` is ``N_b``.

Crowding compares two measurements of the source's flux, both made as a PSF-weighted sum over its fit boxes: one on
the data with its neighbors present, and one with them subtracted. With ``q_i = s_e P_i`` the source's model per unit
band flux,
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
data. These ``F_e`` are the forced-photometry fluxes ([Forced Photometry](@ref forced_photometry)).
`flux_chi2_<band>` is `NaN` for a band seen in one image.

`:qfit`, `:qfit_expected`, and `:qfit_z` are versions of the χ² over a band's fit boxes that sum absolute residuals
instead of squared ones (L1 rather than L2 norm), so a single bad pixel counts for less. They follow
[`MultiPassPhotResult`](@ref CrowdPhot.MultiPassPhotResult)'s, with ``\sigma_i = w_i^{-1/2}``:
```math
\mathrm{qfit}_b = \frac{\sum_i |r_i|}{\sum_{e \in b} f_e}, \qquad
\mathrm{qfit\_expected}_b = \sqrt{2/\pi}\, \frac{\sum_i \sigma_i}{\sum_{e \in b} f_e}, \qquad
\mathrm{qfit\_z}_b = \frac{\sum_i |r_i|/\sigma_i - \sqrt{2/\pi}\, N_b \sqrt{1 - p_b/N_b}}{\sqrt{(1 - 2/\pi) N_b}\, \sqrt{1 - p_b/N_b}}.
```
`qfit_z` is close to a standard normal for a good fit. These rank sources almost exactly as `chisq_<band>` does.

### [Position consistency](@id joint_shift)

A joint fit gives a source one position. If the source is a blend of two stars of different colors, a blue band sees
the blue star's light and a red band the red one's, so the bands would put it in different places. For each band,
we find where that band's images alone would place the source, relative to the shared position (``\delta_b``), and
how precisely they place it (``S_b``, a 2×2 matrix). Both come from the derivatives of the source's model
``f_e \nabla P_i`` and the residual against its untruncated model ``c_i - f_e P_i``, with the band's flux fitted
too. `shift_chi2` measures how much the bands' preferred positions scatter about the combined one (``p``), in units
of their errors:
```math
\mathrm{shift\_chi2} = \frac{1}{2(n_B - 1)} \sum_b (\delta_b - p)^\mathsf{T} S_b\, (\delta_b - p),
```
over the ``n_B`` bands with data. It is `NaN` for a source seen in one band.

### [Extendedness: `spread_model`](@id joint_spread)

SExtractor's star/galaxy discriminant, in the joint fit's pooled form. With the clean cutout ``c_i``, the PSF
``P_i``, and the PSF convolved with a small circular exponential disk (scale length FWHM/16) ``G_i``,
```math
\mathrm{spread\_model} = \frac{\sum f_e w_i G_i c_i}{\sum f_e w_i P_i c_i} - \frac{\sum f_e^2 w_i P_i G_i}{\sum f_e^2 w_i P_i^2},
```
over the fit boxes of every image (pooled) or of a band's images (`:spread_model_b`). The disk's kernel extends
`fit_rad` pixels or the FWHM rounded up, whichever is smaller, from its center. It is near 0 for a point
source, positive for an extended one, and negative for a source sharper than the PSF. Its error comes from the pixel
noise, ``\sigma_i^2 = 1/w_i``, propagated through the ratio.

### [Peakedness: `sharpness`](@id joint_sharpness)

#### Centering on the model's peak

Sharpness and the core statistics are centered on the pixel where the source's **model** peaks (within one pixel of
its position), not on the brightest pixel of the data. Centering on the brightest data pixel selects a pixel whose
noise is high, which biases faint sources toward a sharper reading. Centered on the model's peak, the pixels used do
not depend on the noise, which removes most of that bias. A little remains for faint sources, because the fitted
position itself follows the noise (about +5% at S/N 10 in our tests), and the errors leave out the uncertainty of the
fitted flux and position. In crowded fields the opposite effect usually dominates: median `sharpness` drifts low
(below 1) at low S/N, because faint undetected stars and imperfectly subtracted wings of brighter neighbors can form a
pedestal of light beneath faint sources, which makes their profiles look flatter and more extended than they are.

#### Definition

DAOPHOT's SHARP, measured on the clean cutout and referenced to the model. The footprint is the box of half-width
``h = \max(2, \lfloor 0.72\, \mathrm{FWHM} \rfloor)`` (FWHM the image PSF's effective FWHM, native px) centered on
the model's peak pixel ``k``, without ``k`` itself, with ``n`` good pixels. Each image contributes
```math
N_e = \omega_e \Big(c_k - \tfrac{1}{n} \sum_{j} c_j\Big), \qquad
D_e = \omega_e \Big(f_e P_k - \tfrac{1}{n} \sum_{j} f_e P_j\Big), \qquad \omega_e = f_e \bar w_e,
```
with ``\bar w_e`` the footprint's mean weight, and
```math
\mathrm{sharpness} = \frac{\sum_e N_e}{\sum_e D_e}, \qquad
\sigma^2 = \frac{\sum_e \omega_e^2 \big(1/w_k + \sum_j (1/w_j)/n^2\big)}{\big(\sum_e D_e\big)^2}.
```
A point source reads 1. A galaxy, or
any source broader than the PSF, reads below 1. A hot pixel or a cosmic ray at the source's center reads above 1, but
such a defect beside the center raises the footprint's mean and reads below 1. On single images, look for departures from 1 in
either direction.

### [The effective epoch](@id joint_epoch)

With each image's `epoch` set (a keyword of [`JointImage`](@ref)), `columns = (:epoch,)` adds `epoch`: the images'
epochs averaged with weights the position information each image gives the source,
```math
\mathrm{epoch} = \frac{\sum_e \operatorname{tr}(A_e)\, t_e}{\sum_e \operatorname{tr}(A_e)},
```
where ``\operatorname{tr}(A_e)`` measures how strongly image ``e`` pins down the source's position in the fit.
``A_e`` is image ``e``'s position information after allowing for the band flux that all of the band's images share.
It is built from the sums the fit's own normal equations use (the Gauss–Newton approximation to the Hessian of the
fit's χ² for this source). With the source's model ``m_i = f_e P_i``, its derivatives with respect to the position,
``\mathbf{g}_i = \left( \frac{\partial \, m_i}{\partial \, u}, \frac{\partial \, m_i}{\partial \, v} \right)^\mathsf{T}``,
and its derivative with respect to the band flux, ``q_i = \frac{\partial \, m_i}{\partial \, F_b} = s_e P_i``, image
``e``'s sums over its fit box are
```math
H^{uv}_e = \sum_i w_i \, \mathbf{g}_i \, \mathbf{g}_i^\mathsf{T}, \qquad
H^{uF}_e = \sum_i w_i \, q_i \, \mathbf{g}_i, \qquad
H^{FF}_e = \sum_i w_i \, q_i^2,
```
and ``H^{uF}_b`` and ``H^{FF}_b`` are the same sums over all of band ``b``'s images. Then
```math
A_e = H^{uv}_e - \frac{H^{uF}_b \, H^{uF\mathsf{T}}_e}{H^{FF}_b},
```
and summed over a band's images, ``\sum_{e \in b} A_e = S_b``, the band's position information in `shift_chi2`. A
joint position is an average over images taken at different times, and the epoch is the time that average position
refers to.

This single epoch is exact when every image constrains the source's RA and Dec in the same ratio. Images can differ
in how strongly they constrain the position overall, as long as each favors the two directions equally, or in the
same way. If they don't, for example when one image measures the source's RA much better than its Dec and another the
reverse, the fitted RA and Dec refer to different times. The reported epoch then averages the two. This happens when
the images' PSFs are elongated and the images are rotated relative to each other, or when masked pixels or a bright
neighbor cut off the source on one side in some images. For most stars the difference is small.

`epoch` is off by default, since it needs every image's epoch (a request with an image that has none throws), and it
is in whatever time scale the epochs are given in. The fit itself assumes the sources do not move between the images.

### [Diffraction spikes: `spike_ratio`](@id joint_spike_ratio)

The fit renders each source only as far as its PSF's table reaches. The diffraction spikes of bright stars reach much
farther, and beyond the table the diffraction spikes can be split into spurious chains of faint sources. These stars
will typically have high `crowding` values (as the spikes are split into many close sources), but trying to exclude
these spurious sources with a `crowding` cut will invariably remove real sources in high `crowding` regions.
With an extended model of each image's PSF (the `wings` keyword of
[`JointImage`](@ref)), `columns = (:spike_ratio,)` adds `spike_ratio`, which compares the significance that this
unmodeled light could give a source with the significance the source has.

The light is each image's `wings` beyond its PSF's table with the smooth halo subtracted through annular averages.
What remains is the PSF's non-round structure, chiefly the spikes. We remove the smooth halo
because the fit's background absorbs it, so it does not make chains of sources. Every source of the final catalog is
rendered with this structure, as far as it stays above the fit's own render threshold
([`JointFitOptions`](@ref)' `model_rad_nsigma` times the image's noise) and as far as the `wings` reach.

Let ``W`` be the bands whose images carry `wings`. For a source with flux ``f_b`` and flux error ``\sigma_b`` in band
``b``, let ``s_b`` be the flux the detection statistic measures from the rendered structure alone at the source's
position (without the detection's local level, which would take up part of a spike's light). Then
```math
\mathrm{spike\_ratio} = \frac{\sum_{b \in W} s_b / \sigma_b}{\sum_{b \in W} f_b / \sigma_b},
```
summed over the bands of ``W`` in which the source has data and a finite error. Both sums are the Stouffer
combination of `significance`, so the ratio compares the significance the spikes would give the source in those bands
with its own. A source of a spike chain reads about 1, since the spike's light is all there is. A real star reads
near 0, unless a spike under it is about as significant as the star is. `spike_ratio` is `NaN` when none of the bands
with an extended wing model has data and a finite flux error for the source, or when the denominator is not positive.

Every image of a band must carry `wings`, or none may; otherwise the request throws, since a band's far light would be
missing from some of its images. A band without them (another instrument's, for example) is left out of the ratio, so
the statistic describes the bands that have them. A request for `spike_ratio` without `wings` present on any image
throws. In a tiled fit a tile whose images carry no `wings` gives `NaN`. Only the sources of a tile (its core and its
overlap) are rendered, so a bright star outside a tile whose spikes reach into it is not counted there.

`spike_ratio` is off by default. It costs one render of the catalog with the structure, out to the `wings`' reach for
the brightest stars, and one evaluation of the detection statistic per source.

### [The core and the aperture moments](@id joint_core_aperture)

These are available by name, pooled by default, with per-band values available by appending `_b` to their names.
They are weaker star/galaxy separators than `spread_model` and `sharpness`, but useful for mapping PSF residuals over
a field and for comparison with the single-image catalogs.

**The 3×3 core** (group core), about the model's peak pixel. A quadratic surface is fitted to the clean cutout's nine
pixels and to the PSF reference's, and its curvature taken in the frame's axes (``L = -\operatorname{tr}(M^\mathsf{T} H M)``,
``H`` the surface's pixel Hessian and ``M`` the image's pixel-per-arcsec Jacobian). Each image is weighted by
``\omega_e = f_e \bar w_e``.
- `curvature_core`: ``(L_c / a_c) / (L_r / a_r)``, the clean core's curvature over its amplitude ``a`` relative to the
  reference's: 1 for a point source, below 1 when broader.
- `compactness_core`: the model's size over the data's size, from the nine pixels' second moments: 1 for a point
  source. A size is ``s_{uu} + s_{vv}``, where ``s_{uu}``, ``s_{vv}``, and ``s_{uv}`` are the light's second moments
  about its centroid along the frame's axes (``u`` north and ``v`` west on the north-up frame), in arcsec²: the
  light-weighted means of ``\Delta u^2``, ``\Delta v^2``, and ``\Delta u \, \Delta v``.
- `ellipticity1_core`, `ellipticity2_core`: the clean core's ellipticity minus the reference's, from the same moments,
  ``e_1 = (s_{uu} - s_{vv})/(s_{uu} + s_{vv})`` and ``e_2 = 2 s_{uv}/(s_{uu} + s_{vv})``, so ``e_1 > 0`` is elongated
  north–south.

**The aperture moments** (group aperture): moments of the clean cutout and of the reference under a Gaussian window
matched to each image's PSF (``\sigma_w`` = FWHM/2.355, out to ``5\sigma_w``), with the background-only weights
``1/\mathrm{rms}^2``, so that a bright source does not down-weight its own core. Their errors come from the fit weights.
- `compactness_aperture`: the model's windowed size (``s_{uu} + s_{vv}``, as for the core, with the moments weighted
  by the window) over the data's: 1 for a point source, below 1 when extended;
- `ellipticity1_aperture`, `ellipticity2_aperture`: the clean cutout's windowed ellipticity (``e_1`` and ``e_2`` as for
  the core) minus the reference's;
- `ellipticity_sq_resid`: ``\Delta e_1^2 + \Delta e_2^2`` less its noise expectation, near 0 for a point source.
