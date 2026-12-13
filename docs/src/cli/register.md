# [`register`](@id cli_register)

!!! warning "Partly implemented"
    Part of the command-line contract, being built to. Not built yet: the `catalog`, `mean` and `image` references
    (planned), and a distortion correction shared by all of a detector's images beyond its common part (planned).

```
crowdphot register <config.toml>
```

`register` fits all the images' astrometry together and gives each image its final astrometric map. The map is a
polynomial correction to the image's pixel coordinates, applied before the file's WCS takes them to the sky frame.

[`photometry image`](@ref cli_photometry_image) fits each image to the [astrometric reference](@ref cli_astrometry_reference)
on its own, so two images line up only as well as their reference stars allow. `register` instead uses every star the
images share to line them up with each other, and uses the reference to place the whole set on the sky.

It runs once over all the images, in one process on the CPU, so it takes none of the `--image`, `--cell`, or
`--task` flags. It uses Julia's threads and computes in `Float64`; `backend` and `precision` do not apply (set in `[register]`, they warn).

The later stages use this stage's maps when it has run, and otherwise each image's `astrometry.toml` from
`photometry image`. With a reference configured, an image with neither is an error. With no reference, they use each
file's WCS.

## What it does

1. It reads each image's `catalog.parquet`, `record.toml` and, if there is one, `astrometry.toml` from
   `photometry/image/<image>/`, and the image's WCS through the run's loader (not its pixels).
2. It keeps the stars that pass the [astrometric fit cuts](@ref cli_astrometry_options).
3. It matches the stars across images (detections closer than `crossmatch_rad`) and to the reference (within
   `reference_match_rad`).
4. It fits every image's map together, along with every star's position, and, depending on the data and user-configured
   options, each star's motion ([below](@ref cli_register_motions)).
5. It writes each image's map, every star's position and motion, and the fit's statistics ([Outputs](@ref cli_register_outputs)).

How each step works (the matching, the solve, how each image's polynomial order and the part every image shares are
chosen, the error model, and the clipping) is on the astrometry page: [How `register_images` works](@ref register_how).

## Requirements

Each of these is required, and without one an error is reported before the solve:

- **A [reference](@ref cli_astrometry_reference)** that fixes the common frame; without it the solve is singular.
- **Every listed image finished in `photometry image`.** `register` reads every image's catalog, even an excluded
  one's, since excluded images are fitted after the solve. An image that failed there must be rerun, or removed from
  `[images].list`, which takes it out of the whole run. To keep an image in the run but out of the solve, use
  `exclude` ([Leaving an image out](@ref cli_register_exclude)).
- **Every group of images anchored.** Images connected through shared stars form a group. With a catalog as the
  reference, each group needs stars matched to it. With `mean` or `image` (planned), all the images must form one group. A group
  with no anchor is an error naming its images.

A solve that is singular, for too few stars or reference matches, is also an error. So is an `exclude` that names an
image not in the run, or that leaves no image in the solve; an excluded image is anchored by the stars it shares with
the others, or by the reference.

With few reference stars the solve still runs, with two changes: the order of the part every image shares is capped
at what the reference stars can fix, with a warning, and with fewer than 10 matched the reference's error terms are
held and its stars are never clipped ([details](@ref register_few)).

### [Stars' motions](@id cli_register_motions)

With `fit_proper_motions` (run-wide, `true` by default, [Configuration](@ref cli)) and images in two or more
[epochs](@ref cli_register_epochs), `register` fits each star's motion along with its position. A star's position is
at the solve's reference time, `reference_time`: the midpoint between the earliest and the latest image's middle times
([Epochs](@ref cli_images_epoch)), an MJD in UTC. A detection's position in an image is then the star's position plus
its motion multiplied by the time from `reference_time` to the image's middle time; the reference catalog's stars are
moved to `reference_time` before they are matched. This keeps the stars' motions between the epochs from being absorbed into the later epochs'
maps, and it gives every star a proper motion: `pmra`, `pmdec` and their errors in `stars.parquet`, the motion from the
star's own data alone (`pmra_data`, `pmdec_data`), and the populations of motions the solve found
(`populations.parquet`). The typical use case for this is when the target population has detectable proper motion
(e.g., Galactic globular clusters) and the observations being analyzed are far enough apart that neglecting the proper
motions of the images' stars would result in a biased astrometric solution (note that the proper motion of stars detected
in the reference are always used, when available).

A Gaia star's position and proper motion count as one more measurement of the star. Every star's motion has a prior
from the populations of motions in the field: in a cluster's field, typically a narrow cluster population and a broad
field population, plus an outlier component for a few outliers. Each star's motion is then a posterior estimate: the
likelihood from its detections (and its Gaia measurement, if it has one) times that prior. A star whose data measure its
motion well is barely moved by the prior, while a star whose data say little (seen in one epoch, or too faint) gets the
populations' motion, so the solve is no worse than with every star fixed. The motion every star
shares is tied to Gaia's proper motions. How the populations are fitted and the prior is built:
[Stars' motions in the solve](@ref register_motions_model).

With `fit_proper_motions = false`, or with one epoch, each star has one position. Stars matched to Gaia are moved by
their Gaia proper motion to the reference's time; any other stellar motions are clipped or absorbed by the fitted floors, and a motion that unmatched
stars share, a cluster's, remains as an offset between the epochs, which the epoch check shows. Exposures more than
`epoch_gap` days apart then give a warning stating the span.

**When to turn motions off.** Fit motions when the target's stars move measurably between the epochs, as a Galactic
cluster's do. When they don't, as for a nearby galaxy whose stars are too faint for Gaia, set `fit_proper_motions =
false`. The populations are fitted to every star whose own data measure its motion (detections in two or more epochs,
or a Gaia match), so the target's brighter stars can form a population of their own near zero motion. But a star whose
data say little gets the populations' motion, weighted by their shares. Where the foreground stars Gaia measures
dominate those shares, many of the target's faint stars would be given foreground motions they don't have. With
motions off, each star has one position, which is right for a target that doesn't move, and the Gaia stars are still
moved by their own proper motions.

[**Epochs.**](@id cli_register_epochs) The images are grouped into epochs by time: sorted by their middle times ([Epochs](@ref cli_images_epoch)), a new epoch starts wherever two
consecutive exposures are more than `epoch_gap` days apart (30 by default; a year suits fields whose stars move a few
mas a year, where visits weeks apart measure no motion). Epochs decide whether stars' motions are fitted (two or more)
and how the epoch check groups the images; the motions themselves use each image's own time. With `epoch_check`
and two or more epochs, each epoch is solved alone and compared with the solve over all of them (`epoch_x`, `epoch_y`
in `images.parquet`): a large difference says that stars that moved, or sources whose centroids differ between the
epochs, pulled the solution. An epoch whose solve alone is singular gets `NaN`, and the record says why.

## Configuration

This stage reads the run-wide settings ([Configuration](@ref cli)): the images and their loader (`[images]`) and
the astrometric reference and fit options ([`[astrometry]`](@ref cli_astrometry)). Its own
settings are the `[register]` table, here with every key at its default and the optional ones commented out:

```toml
[register]                 # optional: every key has a default, and the table can be left out
# common_max_order = 5     # default: this stage's max_order (5 in register, unless [astrometry] or [register.astrometry] sets it)
crossmatch_rad = 0.1       # arcsec
epoch_gap = 30.0           # days
max_solves = 8
# max_stars_per_image = 30000   # default: none, every selected star
solver = "auto"            # or "dense", or "sparse"
exclude = []               # or the path of a file with one image name per line
band_check = true
epoch_check = true
full_memberships = false

# optional: this stage's overrides of [astrometry] (meanings there), shown at register's defaults; a key
# set in [astrometry] applies here too unless overridden
[register.astrometry]
# snr_min = 50.0
# mag_min = {F160W = 16.5}       # default: none, no star cut for brightness
# isolation_px = 2.0
# isolation_flux = 0.1
# order = "auto"
# max_order = 5                  # 3 in photometry image
# reference_match_rad = 0.1      # arcsec
# coarse_rad = 2.0               # arcsec
# clip = 3.0
# clip_tol = 0.01
# reference_scale = true
# reference_floor = true
# detection_floor = true
# phase_terms = 3                # the pixel-phase check's most harmonics (below)
# phase_p = 0.001                # and its tests' level
```

| Key or table | Default | Meaning |
|:--|:--|:--|
| `common_max_order` | `max_order` (5 in `register` unless set) | the highest order tried for the part common to a detector's images; not used with `mean` or `image` |
| `crossmatch_rad` | `0.1` | arcsec: detections in different images closer than this are the same star |
| `epoch_gap` | `30.0` | days: consecutive exposures farther apart than this are in different [epochs](@ref cli_register_epochs) |
| `full_memberships` | `false` | also write `memberships.parquet`, every star's probability of belonging to each population |
| `max_solves` | `8` | the most solves of each fit; a warning if one is not settled by then |
| `max_stars_per_image` | none | about the most stars an image brings to the solve, to bound its memory ([large runs](@ref cli_register_large)) |
| `solver` | `"auto"` | how each group's equations are solved: `"dense"`, `"sparse"` (for a mosaic), or `"auto"`, sparse for a group of 64 images or more whose median star is in under a tenth of them ([large runs](@ref cli_register_large)) |
| `exclude` | none | images left out of the solve, fitted afterwards on their own (below): an array of names, `["image_a", "image_b"]`, or the path of a text file with one name per line |
| `band_check` | `true` | also solve each band alone, and report its difference from the all-band solve |
| `epoch_check` | `true` | with two or more epochs, also solve each epoch alone, and report its difference from the all-epoch solve |
| `[register.astrometry]` | `[astrometry]`'s, `max_order` 5 | overrides single keys of [`[astrometry]`](@ref cli_astrometry) for this stage (all but `reference`) |

[**Leaving an image out.**](@id cli_register_exclude) Use `exclude` to keep an image whose astrometry looks wrong (from `images.parquet`, say)
out of the solve without removing it from the run. An excluded image's detections constrain no other image; after the
solve, it is fitted alone, by the same rules, against its stars' positions from the solve and the reference, with every
other image held fixed. So it still gets a registered map and stays in the later stages, but cannot pull the others'
maps. In an exclude file, blank lines are ignored and `#` starts a comment, which is where to note why an image is
excluded. Each image's error floor already lowers the weight of a noisy image, and its own increment absorbs a smooth
error of its own, so `exclude` is for what those miss.

**The common order.** `common_max_order` caps the order of the part of the correction a detector's images share, which
is mostly an error in that detector's distortion model. Each detector (the loader's instrument and detector, such as
`WFI/WFI07` or `WFC3/IR`) has its own common part. The reference fixes it, and its order is chosen by how well held-out
reference stars on that detector's images are predicted ([the common part](@ref register_common)). A detector whose
images detect few reference stars gets a lower order, with a warning below 10. Lower `common_max_order` when the
reference has few stars across the field.

[**Large runs.**](@id cli_register_large) `register` holds every image's selected stars at once, about 0.5 KB per
detection, and for each group of images a system of equations of about 40 KB times the square of its number of images
(about 40 GB at 1,000 images). In a deep stack, where every star is in every image, the detections grow with the stars
times the images. `max_stars_per_image` bounds them: an image with more stars than this brings only about that many to
the solve. The cut comes after the detections are matched across images, so it bounds the memory of the solve and
its diagnostics, where the peak is, but not of reading the catalogs and matching them.

- The stars are chosen in a fixed pseudo-random order spread over the field, without regard to brightness or to the
  reference. The brightest stars, the reference's among them, carry brightness-dependent centroid offsets: keeping them
  first shifted the maps by several times their errors in tests.
- A star is kept or dropped in every image that sees it, so the images' overlaps stay. An image with fewer stars than
  the cap keeps all of them, and an image sharing stars with it keeps those too, even beyond the cap.
- It is an approximation: the maps rest on fewer stars, so they are noisier. In the M13 example, 30,000 stars per
  image, a fifth of the detections, moved the maps by about 1 mpx rms against a floor of 4.6 mpx. In NGC 6752's
  WFC3/IR images, 1,000 per image, a third of the detections, moved them by about 6 mpx against a floor of 14 mpx. The
  diagnostics that use the detections, the pixel-phase check and `dmag`, rest on fewer stars too.

Leave it unset unless memory requires it. The log and the record's `capped_images` say how many images it cut.

In a mosaic, where each image shares stars only with the images that overlap it, most of that system is zero.
`solver = "auto"` then stores and factors only the image pairs that share stars, which takes about 10 GB rather than
several hundred at 4,000 images, and gives the same maps to rounding. It is chosen for a group of 64 images or more whose median
star is in under a tenth of them; in a deep stack, where most stars are in most images, the system is dense and is solved
as one. `"dense"` and `"sparse"` force one or the other.

**Planned references.** With a `mean` or `image` reference the solve has no reference term, and there is no common part to
choose, so `common_max_order` is not used. `mean` makes the increments average to zero over the images at every order.
`image` holds the named image's increment at zero, and writes its map as a zero polynomial, so every image has a map.
Every map is made here, so this stage must run.


## [Outputs](@id cli_register_outputs)

`<run_dir>/register/`:

| File | Content |
|:--|:--|
| `astrometry/<image>.toml` | the image's final map (below) |
| `stars.parquet` | every star of the solve: its position and, with motions, its motion (below) |
| `populations.parquet` | with motions, each group's populations of motions (below) |
| `memberships.parquet` | with motions and `full_memberships`, every star's probability of belonging to each of its group's populations: `star`, `population`, `probability` |
| `images.parquet` | per image: the fit's statistics and checks (below) |
| `matches.parquet` | every detection in the solve (below) |
| `record.toml` | as every stage's ([How Runs Work](@ref cli_runs)), plus the resolved `exclude` list (and the file it came from, if any), the orders chosen and their held-out losses (each detector's common order and its losses under `common_order` and `common_heldout`), the reference's fitted scale and floor, the plane, the time the reference is propagated to, each epoch's time range and number of images, with motions each group's number of populations and the criterion of each number tried, the number of solves, and the [pixel-phase check](@ref cli_register_phase) per band (`phase`) |

**Photometric offsets.** `images.parquet` always reports each image's offset from its band (`dmag`), as a check on the
images: a large one flags an image worth looking at. With
`[plan].apply_flux_scales = true` (the default), the plan gives each image the flux scale ``10^{-0.4\,\mathrm{dmag}}``; an image whose `dmag` is
`NaN` gets 1, with a warning.

### [The pixel-phase check](@id cli_register_phase)

`photometry image` corrects each image's positions for a bias with their sub-pixel phase, measured on its reference
stars ([the pixel-phase correction](@ref cli_astrometry_phase)). `register` checks what is left, from its own offsets
between images, which see stars of every brightness at the phases the dithers give them. It changes nothing.

- `images.parquet` gives each image's remaining bias, `phase_rms_y` and `phase_rms_x` (its rms over phase, mpx), and
  `phase_p`, how significant it is. The record's `phase.<band>` gives each band's.
- A band or an image whose bias is significant and above 2 mpx gets a warning. For an image, look at its record's
  `astrometry.phase`: why it was not corrected (too few reference stars, say), or how much was. For a band whose images
  were all corrected, part of the bias is likely the faint stars' (see [the correction's limits](@ref cli_astrometry_phase)).
- The amplitudes depend on how the dithers move each star across the pixel: with dithers that spread each star's phases
  widely, as in the Roman and WFC3/IR examples, they read about right; with dithers of small fractions of a pixel, or of
  whole pixels, the check reads low or nothing.

The log's "pixel-phase check" line gives each band's remaining rms. How it is computed: [the pixel-phase
check](@ref register_phase_check).

### `astrometry/<image>.toml`

The map ``\delta_e = P_e + \Delta_e``, in the format of [`astrometry.toml`](@ref cli_photometry_image), so one reader
serves both: the polynomial's order (the higher of ``P_e``'s and ``\Delta_e``'s), center (in `pixel_origin`) and
scale (from the image's dimensions), and its coefficients, additive. The coefficients' covariance is that of
``\Delta_e``, with ``P_e`` taken as exact. The fit's statistics are in `images.parquet`, not in the map files.

One file per image, so that the plan can record each image's map by its own content hash. The file holds only the map,
so an option that changes only the diagnostics (`band_check`, say) leaves every map, and so every tile, unchanged.

### `images.parquet`

One row per image. Offsets are in image pixels, statistics in mpx, and each pair of columns is per axis.

| Column | Unit | Meaning |
|:--|:--|:--|
| `image`, `band` | | the image's name and band |
| `detector`, `common_order` | | its detector (instrument and detector, `unknown` when its metadata names neither), and that detector's common order |
| `n_det`, `n_ref` | | its detections kept in the solve, and those with a reference match |
| `floor` | mpx | the image's fitted error floor, added in quadrature to each of its detections' quoted errors on both axes (`sigma_total` in `matches.parquet`) |
| `rms_int_x`, `rms_int_y` | mpx | rms of its detections against the star's other detections |
| `rms_ref_x`, `rms_ref_y` | mpx | rms of its detections against the reference |
| `inc_x`, `inc_y`, `inc_err_x`, `inc_err_y` | px | ``\Delta_e`` at the detector's center, and its error |
| `inc_rms_x`, `inc_rms_y` | mpx | rms of ``\Delta_e`` over the detector: how far this stage moved the map |
| `err_rel_x`, `err_rel_y` | mpx | the statistical error of this map minus the mean of its detector's images' maps, rms over the detector |
| `err_common_x`, `err_common_y` | mpx | the statistical error of that mean map, rms over the detector, up to the detector's common order |
| `band_x`, `band_y` | mpx | with `band_check`: the band-alone increment minus the all-band one, rms over the detector |
| `excluded` | | whether the image was in `exclude`: fitted after the solve, against the others; its `band_x`, `band_y`, `epoch_x`, `epoch_y` are `NaN` |
| `epoch` | | the image's epoch, numbered from 1 in time order |
| `epoch_x`, `epoch_y` | mpx | with `epoch_check`: the epoch-alone increment minus the all-epoch one, rms over the detector; `NaN` with one epoch |
| `dmag`, `dmag_err` | mmag | the image's median magnitude offset from its stars' means over the solve's images, less the band's offset (the median over the solve's images); positive is fainter; `NaN` for an image sharing no stars within its band. An excluded image is measured against those means but enters neither |
| `dmag_bf` | mmag | that offset over the band's brighter half minus its fainter half |
| `dmag_rms`, `dmag_rms_bright`, `n_bright` | mmag, mmag, | robust scatter of the detections about `dmag`: all, and at S/N of 200 or more (`n_bright` of them) |
| `phase_rms_y`, `phase_rms_x`, `phase_p` | mpx, mpx, | the [pixel-phase check](@ref cli_register_phase): the rms over phase of the first harmonic fitted to the image's detections' offsets from their stars' other detections, and the test's p-value against no bias; `NaN` below 40 detections |

### `matches.parquet`

One row per detection. A row is one image's measurement in one band, not a source, so the band is a column and the
columns carry no band suffix.

| Column | Unit | Meaning |
|:--|:--|:--|
| `image`, `band` | | the image and its band |
| `star` | | the star this detection belongs to, numbered within this file |
| `ref_id` | | the star's identifier in the reference (Gaia's `source_id`), 0 without a match |
| `used`, `ref_used` | | whether the detection, and the star's reference position, stayed in after clipping |
| `x`, `y` | px | the detection's position in `pixel_origin` |
| `mag`, `snr` | `mag_system`, | its magnitude and `flux / flux_err` |
| `dx_int`, `dy_int` | px | this detection minus the mean of the star's other detections |
| `sigma` | px | its quoted position error (the catalog's), the root-mean-square of the two axes |
| `sigma_total` | px | `sigma` with its image's `floor` added in quadrature: the error the solve gives the detection |

### `stars.parquet`

One row per star of the solve. Positions and motions are on the sky, as seen from the solar system's barycenter;
the positions are at the solve's `reference_time` ([Stars' motions](@ref cli_register_motions)), which the file's
metadata and the stage's record (`register.reference_time`) give as an MJD.

| Column | Unit | Meaning |
|:--|:--|:--|
| `star` | | the star's number, as in `matches.parquet` |
| `ref_id` | | its identifier in the reference (Gaia's `source_id`), 0 without a match |
| `ra`, `dec` | deg | its position |
| `ra_err`, `dec_err` | mas | the position's errors (``\alpha^*``, as Gaia's `ra_error`), with the maps taken as exact |
| `ra_err_frame`, `dec_err_frame` | mas | what the maps' uncertainty adds ([below](@ref cli_register_star_errors)) |
| `pmra`, `pmdec` | mas/yr | its motion (``\mu_{\alpha^*}``, ``\mu_\delta``); `NaN` without motions |
| `pmra_err`, `pmdec_err`, `pm_corr` | mas/yr, mas/yr, | the motion's errors and their correlation, with the maps and the populations' means taken as exact |
| `pmra_err_frame`, `pmdec_err_frame` | mas/yr | what the maps' and the populations' means' uncertainty adds ([below](@ref cli_register_star_errors)) |
| `pmra_data`, `pmdec_data` | mas/yr | its motion from its own detections and reference match alone, without the prior; `NaN` where they do not measure it (one epoch and no match) |
| `pmra_data_err`, `pmdec_data_err`, `pm_data_corr` | mas/yr, mas/yr, | their errors and correlation |
| `pm_prior` | | the share of the motion's information that comes from the prior: 1 for a star whose detections and reference say nothing of its motion (it has the populations' motion), near 0 for one they measure |
| `population` | | its most likely population in `populations.parquet` (0 the outlier component); -1 without motions or without a solved position |
| `p_population` | | the probability that it belongs to that population; a star whose motion is not measured has the shares |
| `n_det`, `n_epochs` | | its detections kept in the solve, and the epochs they are in |
| `group` | | its group of images, numbered from 1 |

[**Errors.**](@id cli_register_star_errors) A star's errors come in two parts.

- *Its own* (`ra_err`, `pmra_err`, ...): from its detections, its reference match and its prior, with the maps and the
  populations' means taken as exact. The maps' own errors stay apart, in `astrometry/<image>.toml`, as the per-image
  catalogs' do. These are the errors a later fit with the same maps needs, and the ones that tell stars apart (the
  scatter of a cluster's motions, say).
- *The frame's* (`_frame`): what the uncertainty of the maps and the populations' means adds, from the solve's
  covariance of them ([how](@ref register_errors_model)). It is nearly the same for neighboring stars, so it does not
  average down over a set of stars.

Both parts hold only under the solve's model. Detections' errors are the catalogs' with each image's fitted floor
added in quadrature, independent between detections. The reference's are as Gaia states them, scaled by the
fitted `reference_scale` (with `reference_floor` on positions), independent between stars. And each map is a
polynomial of its order, with any distortion beyond it left to the floors. Errors outside that model are in neither
part, chiefly the reference catalog's own systematic errors, which are correlated across a field. They are why the
frame part can be smaller than a reference's known limits: with hundreds of reference stars it averages their
independent errors down, which a correlated error does not. For Gaia EDR3 (and DR3, whose astrometry is the same)
[Vasiliev2021](@citet) find that the proper motions of a field the size of a globular cluster share a systematic
error of about 0.025 mas/yr.

For a star's error against an outside frame (another catalog, or a model of the Galaxy), add the parts in quadrature
with the reference's systematic error ``\sigma_\mathrm{sys}`` for a field of this size:
``\sigma^2 = \sigma_\mathrm{err}^2 + \sigma_\mathrm{frame}^2 + \sigma_\mathrm{sys}^2``. For the mean motion of
``N`` stars of the field, only the first part averages down by ``\sqrt{N}``; the other two stay as they are.

### `populations.parquet`

One row per population of motions per group, on the sky at the plane's center, populations numbered by share (1 the
largest) and the outlier component last.

| Column | Unit | Meaning |
|:--|:--|:--|
| `group` | | the group of images, as in `stars.parquet` |
| `population` | | its number, 0 for the outlier component |
| `share` | | its share of the group's stars |
| `pmra`, `pmdec` | mas/yr | its mean motion |
| `pmra_sd`, `pmdec_sd`, `pm_corr` | mas/yr, mas/yr, | its spread (the stars' motions, their errors removed) and its correlation |
| `stars` | | the stars it holds: the sum of their probabilities of belonging to it |
| `outlier` | | true for the outlier component, whose mean and spread are fixed |
