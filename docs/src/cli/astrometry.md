# [Astrometry: references and fit options](@id cli_astrometry)

!!! warning "Partly implemented"
    Part of the command-line contract, being built to. The per-image fit of `photometry image` and `register` are
    implemented with a Gaia reference, DR4 or DR3. Items marked **planned** come after the first release.

`photometry image` and `register` tie the images to an astrometric reference, and `query` fetches it. All of them read
the run-wide `[astrometry]` table: its keys are the [options of the fits](@ref cli_astrometry_options), and its
`[astrometry.reference]` subtable names the reference.

```toml
[astrometry]
snr_min = 50.0

[astrometry.reference.gaia_dr4]
g_max = 20.5
```

## [The reference](@id cli_astrometry_reference)

`[astrometry.reference]` holds one table, whose name chooses the reference; two is an error naming both. With none,
no stage fits astrometry, and every image's file WCS is used as it is ([below](@ref cli_astrometry_none)). A run has one frame,
so a stage's overrides (`[photometry.image.astrometry]`, `[register.astrometry]`) can't contain a `reference`. Each
release of a survey is its own table, with its own columns and defaults: `gaia_dr4` and `gaia_dr3`.

| Table | The frame comes from | Per-image fit in `photometry image` | In `register` | Status |
|:--|:--|:--|:--|:--|
| [`gaia_dr4`](@ref cli_reference_gaia_dr4) | Gaia DR4 | yes | a term of the solve | implemented |
| [`gaia_dr3`](@ref cli_reference_gaia) | Gaia DR3 | yes | a term of the solve | first release |
| [`catalog`](@ref cli_reference_catalog) | another catalog | yes | a term of the solve | planned |
| [`mean`](@ref cli_reference_gauge) | the mean of the images' file WCSs | none | fixes the common correction | planned |
| [`image`](@ref cli_reference_gauge) | one image's file WCS | none | fixes the common correction | planned |

### [`[astrometry.reference.gaia_dr4]`](@id cli_reference_gaia_dr4)

Gaia DR4 ([Gaia Collaboration, 2026](https://www.cosmos.esa.int/web/gaia/dr4)), read by [`crowdphot query`](@ref cli_query)
from a mirror of the release's bulk download. Its keys are `gaia_dr3`'s (below), with DR4's epoch and source, and one
more:

| Key | Default | Meaning |
|:--|:--|:--|
| `file` | [`crowdphot query`](@ref cli_query)'s output | a Parquet file with [`query`'s DR4 columns](@ref cli_query_columns) and units, in place of `query`'s output |
| `source` | `"flatiron"` | where `query` fetches DR4 from: `"flatiron"`, the Flatiron Institute's mirror, is the only one so far |
| `epoch` | `2017.5` | the Julian year of the catalog's positions |
| `g_max` | `20.5` | the faintest Gaia stars used |
| `ruwe_max` | `1.4` | the highest RUWE used |
| `isolation` | `1.0` | arcsec: no other Gaia source closer |
| `unreliable` | `false` | whether sources DR4 flags `unreliable_astrometry` are used too |

A source flagged `unreliable_astrometry` is not used by default; it still counts as a neighbor in the isolation test,
as a high-RUWE source does. DR4 leaves the flag null only where `ruwe` is null too (sources without a five- or
six-parameter solution of `gaia_source`'s own), so the `ruwe_max` cut drops those whatever `unreliable` is.
DR4's RUWE is renormalized differently from DR3's, so the same `ruwe_max` does not select the same stars.

In a crowded field the flag drops many stars: in M13 it flags 24,490 of the 84,483 DR4 sources within 1° (most in
the core), and the reference then has 7,319 stars matched in `register` instead of 10,423. Fewer stars can lower the
order `register` chooses for the common part of the maps.

### [`[astrometry.reference.gaia_dr3]`](@id cli_reference_gaia)

| Key | Default | Meaning |
|:--|:--|:--|
| `file` | [`crowdphot query`](@ref cli_query)'s output | a Parquet file with [`query`'s columns](@ref cli_query_columns) and units, in place of `query`'s output |
| `source` | `"s3"`, or `"tap"` when `[query].where` is set | where `query` fetches DR3 from: `"s3"`, a public bucket of Amazon S3, which AWS serves, or `"tap"`, the TAP service, which MAST serves ([which to use](@ref cli_query_sources)). An error with `file`. Changing it leaves finished work as it is, since both give the same catalog |
| `epoch` | `2016.0` | the Julian year of the catalog's positions |
| `g_max` | `20.5` | the faintest Gaia stars used |
| `ruwe_max` | `1.4` | the highest RUWE used |
| `isolation` | `1.0` | arcsec: no other Gaia source closer |

Gaia stars are carried to the image's [epoch](@ref cli_images_epoch) with their full covariance: by their proper
motion, and by their parallax as seen from the observatory. For Roman, the observatory's position is the file's
ephemeris (`meta.ephemeris`); a file without one is taken to be 1.01 times Earth's distance from the Sun, near L2, with
a warning. For a generic image it is Earth's center, which serves for any observatory on Earth or in low Earth orbit:
where on Earth changes a star's parallax shift by less than 1e-4 of the parallax.

### [`[astrometry.reference.catalog]`](@id cli_reference_catalog) (planned)

A fixed catalog other than Gaia, used as it is, with no epoch propagation.

| Key | Default | Meaning |
|:--|:--|:--|
| `file` | required | a Parquet file with columns `ra`, `dec` (deg), and optionally `ra_error`, `dec_error` (mas) |

### [`[astrometry.reference.mean]` and `[astrometry.reference.image]`](@id cli_reference_gauge) (planned)

For fields with no usable external catalog. Neither adds a term to the solve; each fixes what the images have in
common, which the images alone cannot determine.

- **`mean`** has no keys. The increments average to zero over the images at every polynomial order, so the frame is
  the average of the images' file WCSs. One badly pointed image shifts the frame by ``1/N`` of its error.
- **`image`** has one key, `name`, the [name](@ref cli_images) of an image in the run's list. That image's map is held
  at zero, so the frame is its file WCS, along with that WCS's error and the centering of that image's PSF.

With either, `photometry image` fits no astrometry: there is nothing it could match to, since many images of a mosaic
don't overlap any one image. Its catalogs stay on the file's WCS, and `register` makes every map, so it must run.

### [Using the files' WCSs as they are](@id cli_astrometry_none)

When the images' WCSs are already good enough and consistent with each other (registered by another tool, say),
configure no reference: leave out every `[astrometry.reference.*]` table. Then:

- `photometry image` fits no astrometry and writes no `astrometry.toml`; its catalogs' `ra, dec` are through the file's
  WCS (`sky_map = "wcs"`);
- `query` and `register` are not run (each is an error without a reference: neither has anything to do);
- `plan` gives every image its file WCS, and the joint fit uses those as they are.

Every image is then treated alike, so the images stay consistent with each other, as far as their WCSs are. Their
errors relative to each other go straight into the joint fit, and nothing measures them: check the WCSs before
trusting them.

It is all or nothing. With a reference configured, every image needs a map, from `register` or its own
`astrometry.toml`, and an image with neither is an error rather than left on its file WCS: it would be the one
unregistered image among registered ones.

## [Options of the fits](@id cli_astrometry_options)

The keys of `[astrometry]` itself, shared by the per-image fit and [`register`](@ref cli_register). Each stage can
override single keys (`[photometry.image.astrometry]`, `[register.astrometry]`).

| Key | Default | Meaning |
|:--|:--|:--|
| `snr_min` | `50.0` | the stars used: `flux / flux_err` at least this |
| `mag_min` | none | the brightest magnitude used, a table by band (`{F158 = 16.5}`); a band it lacks is not cut |
| `isolation_px`, `isolation_flux` | `2.0`, `0.1` | no catalog neighbor within `isolation_px` brighter than `isolation_flux` times the star |
| `order` | `"auto"` | the polynomial order of each image's map (in `register`, of its increment): `"auto"`, [chosen by held-out stars](@ref cli_astrometry_order) from 0 to `max_order`, or a fixed order from `0` to `5`, used for every image |
| `max_order` | `3` in `photometry image`, `5` in `register` | the highest order `"auto"` tries |
| `reference_match_rad` | `0.1` | arcsec: the match to the reference |
| `coarse_rad` | `2.0` | arcsec: how far a WCS may be off. A match is centered on the peak of all offsets within this |
| `clip`, `clip_tol` | `3.0`, `0.01` | clipping at `clip` (2-D χ²), until a pass drops at most `clip_tol` of what is left |
| `reference_scale` | `true` | fit a scale on the reference's covariance by REML |
| `reference_floor`, `detection_floor` | `true`, `true` | fit isotropic error floors by REML, on the reference side and on the image's detections |
| `phase_terms` | `3` | the most harmonics of the [pixel-phase correction](@ref cli_astrometry_phase) per axis, chosen by nested tests; `0` turns the correction off (in `register`, the [check](@ref cli_register_phase)'s, at least 1) |
| `phase_p` | `0.001` | the level of those tests: a harmonic is kept, and the correction applied, when its test rejects at this level |

`max_order` defaults differ because each stage's defaults are its function's: `register`'s increments are
constrained by every star the images share, not only the reference's, and support higher orders. Setting `max_order`
in `[astrometry]` sets it for both. Without `mag_min`, no star is cut for brightness. The per-image fit has one residual per star, so it cannot tell
which side an error comes from: its floor and its scale correct a general mismatch between the stated errors and the
scatter, whether Gaia's errors or the image's are too small; it fits one floor, when either floor key is on. Where a key has nothing to fit (`reference_scale` and
`reference_floor` with `mean` or `image`, `reference_scale` with a catalog without errors), setting it gives a warning, as
for any key its mode ignores ([Configuration](@ref cli)).

### [How the order is chosen](@id cli_astrometry_order)

Both fits choose each image's polynomial order the same way, from stars held out of the fit:

- The stars are dealt into five folds by their position, in blocks about an eighth of an image across, so that every
  fold has stars all over every image.
- Each candidate order is fitted with each fold left out in turn, and scored on that fold's stars: each star's χ²,
  capped at `clip`². An order that can't be solved with some fold left out is not a candidate.
- The image takes the lowest candidate whose mean held-out loss is within one standard error of the best one's.
- When no order can be solved with every fold left out in turn (very few stars, or all of them in one area), the
  image takes order 0 on all its matches, with a warning that held-out stars did not choose it; its record says so.
  A fixed `order` has no such fallback ([few stars](@ref cli_astrometry_few)).

Holding out blocks rather than single stars makes the fit predict whole areas from the rest, which is where too high an
order fails. With few stars the losses are noisy and the standard error is large, so the choice stays low unless a
higher order clearly predicts better. No fixed number of stars per coefficient is required.

### [Few stars](@id cli_astrometry_few)

- **A map resting on fewer than 10 stars** gets a warning, however its order was chosen: with so few, clipping can't
  tell which star is the bad one. Its error model's terms are then held rather than fitted. In the per-image fit they
  are held at scale 1 and floor 0. In `register` the image's floor is held at its band's median floor, so that its
  detections aren't judged by their catalog errors alone, which would clip the stars tying it to the others. The
  stars counted are those kept after clipping that constrain the image's map: in the per-image fit, its reference
  matches; in `register`, its detections whose star has another detection or a reference match.
- **A fixed order** (`order` set to a number) is an error for an image
  it can't be solved for, naming the image, and gets a warning below 10 stars per coefficient. An order ``k`` has
  ``(k + 1)(k + 2) / 2`` coefficients per axis.
- An order chosen automatically gets no warning about its number of stars per coefficient: the held-out stars chose it.

### [The pixel-phase correction](@id cli_astrometry_phase)

An image's fitted positions can be off by an amount that depends on where each star falls within its pixel, its
sub-pixel phase. The image's own pixels can't measure this bias, and a PSF refined from one image keeps whatever its
starting PSF implies. It matters in bands whose PSF is sharp enough to reach 1 cycle per pixel, such as Roman's F087
and WFC3/IR's F110W, where it reaches up to a few hundredths of a pixel (in the M13 example, F087's astrometric floor
was 15 mpx with it and 5.5 mpx without, in line with the other bands).

`photometry image` measures it on the reference's stars, whose positions don't depend on the image's pixels, after
fitting the map, and corrects it only when it is significant. A correction that is applied moves every source of the
catalog (`x`, `y`, and so `ra`, `dec`), refits the map, and shifts the PSF written to `psf.fits` to match, so that
`photometry joint` fitting with that PSF places stars where the catalog does. The log's "pixel-phase correction" line
and the record's `astrometry.phase` say whether it was applied, and why not when it wasn't. `register`
[checks what is left](@ref cli_register_phase).

- `phase_terms` sets the most harmonics of phase the correction may use (3); the first is nearly all of it. `0` turns
  the correction off.
- `phase_p` sets how significant the bias must be (0.001: with no bias, one image in a thousand is corrected).

Limits to know:

- With few or imprecise reference stars, the bias can't be measured, and the image is left as it is. In the M13
  example, F087's bias needs about 300 Gaia stars; stars three times more precise would need about a tenth as many, though
  the correction is never tried on fewer than 40.
- The correction fits bright stars best, because the bias differs somewhat between faint and bright stars and the
  reference's stars are mostly bright. Where they are much brighter than most of the image's stars, part of the faint
  stars' bias can remain, which `register`'s check reports.
- `psf.fits` carries the correction a little less exactly than the catalog does, to within about 10% of the bias
  between its sampled phases.

For more information on how it is fitted, tested, and applied, see [the pixel-phase correction](@ref astrometry_phase).
