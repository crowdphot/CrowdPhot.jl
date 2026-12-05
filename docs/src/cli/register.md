# [`register`](@id cli_register)

!!! warning "Partly implemented"
    Part of the command-line contract, being built to. Not built yet: the `catalog`, `mean` and `image` references
    (planned).

```
crowdphot register <config.toml>
```

One solve over every image's single-image catalog and the run's [astrometric reference](@ref cli_astrometry_reference),
which gives each image its final astrometric map: the polynomial correction added to the image's pixel coordinates
before its file's WCS, which together take a pixel to the sky. After [`photometry image`](@ref cli_photometry_image) each image is
tied to the reference alone, so two images agree only as well as the reference stars each one sees allow. Here every
star the images share constrains how they sit against each other, and the reference fixes only what they have in
common.

The stage's unit is the whole image set, so it takes no unit flag. It runs in one process on the CPU, with Julia's
threads, in `Float64`; `backend` and `precision` do not apply (set in `[register]`, they warn).

The later stages use this stage's maps when it has run, and otherwise each image's `astrometry.toml` from
`photometry image`. With a reference configured, an image with neither is an error. With no reference, they use each
file's WCS.

## What it does

1. **Read**, per image: `catalog.parquet`, `record.toml` and, when it has one, `astrometry.toml` from
   `photometry/image/<image>/`, and the image's WCS through the run's loader, without its pixels.
2. **Select** each image's stars: those passing the [astrometric fit options](@ref cli_astrometry_options).
3. **Carry the stars to one plane.** Each star's `x, y` goes through the image's `astrometry.toml` correction, if
   it has one, and its WCS onto a tangent plane centered on the images. The plane is only where the offsets are
   computed; it is recorded, and is not the plan's frame.
4. **Align the images without a starting map**: those with no `astrometry.toml` (no reference matches), and every image
   with a `mean` or `image` reference (planned). Such an image can be further off than the link below allows. Working
   outward through the overlaps from the images that have a map (the named one with `image`, any one with `mean`),
   each is shifted by the peak of its offsets from its aligned neighbors within `coarse_rad`. The shift serves only
   to identify stars; the solve measures the whole correction.
5. **The reference.** For Gaia, its stars at the middle of the exposures' times, as seen from the solar system's
   barycenter, with their full covariance, through the cuts of its table.
6. **Cross-identify.** Detections in different images closer than `crossmatch_rad` are linked as the same star, and links
   chain (friends of friends); a group holding two detections from one image is dropped. The reference is matched to each group's mean, by mutual nearest neighbor within
   `reference_match_rad`. A star needs two members: two images, or one image and a reference star. Each detection matched
   to a Gaia star is then moved by that star's proper motion and parallax, from its image's [epoch](@ref cli_images_epoch)
   (as seen from its observatory) to the reference's time and place, so a Gaia star has one position however long the
   exposures span.
7. **Solve** for an increment to every image's polynomial, with each star's position eliminated (below).
8. **Write** the outputs below.

Each image's correction, in the additive form of [`astrometry.toml`](@ref cli_photometry_image), becomes
```math
\delta_e(y, x) = P_e(y, x) + \Delta_e(y, x),
```
with ``P_e`` the image's polynomial from `photometry image`, held fixed (zero for an image without one), and ``\Delta_e`` the increment fitted here,
a polynomial in the same basis. The sky position at the image's pixel ``(y, x)`` is the file's WCS evaluated at
``(y + \delta y, x + \delta x)``.

**The solve.** One weighted least-squares fit over all the increments, with each detection weighted by its position
covariance from the catalog (`x_err`, `y_err`, `xy_cov`) and each reference star by its covariance:

- *Orders.* Each image gets its own order for its increment, by [the rule every astrometric fit
  uses](@ref cli_astrometry_order), from 0 to `max_order` (or `order`, when it is fixed). A base fit, with each image at
  `max_order` or the highest order it can be solved for, settles the error model and the clipping. Then, for each candidate order, the solve is repeated with
  each fold left out (each image at that order, or the highest it can be solved for if lower), and every image is
  scored on its own held-out detections, image to image. The equations are built once: leaving a fold out subtracts
  its share. A final solve uses the orders the images chose. Next the order of the part common to all images
  (up to `common_max_order`, and to the highest order an image took) is chosen the same way, scored on the reference. Above the
  common order the increments average to zero over each group's images: only the reference constrains the common
  part, so it stays what the per-image fits made it. An image whose own order is below the common order still takes
  the common part's terms between them (the mean of the images that have their own), so every map reaches at least the
  common order: a distortion every image shares is corrected in all of them.
- *Error model.* Fitted by REML: an isotropic floor per image on its detections (`detection_floor`), and a scale and a
  floor on the reference's covariance (`reference_scale`, `reference_floor`).
- *Clipping.* Alternated with the error model after each solve until a pass drops at most `clip_tol` of what is left:
  a detection against its star's other members and the reference, a reference star against its star's detections.
  What is clipped stays out.

Images joined by shared stars form a group, and each group is solved on its own: images that share no stars with
the others are tied to the rest through the reference alone.

**Excluded images** (`exclude`) take no part in the solve: their detections constrain no other image. After it, each
is fitted alone, by the same rules, against its stars' positions from the solve and the reference, with every other
image held fixed. So an excluded image still gets a registered map and stays in the later stages, but cannot pull the
others' maps. This is the way to keep an image whose astrometry looks wrong (from `images.parquet`, say) out of the
registration without removing it from the run. In an exclude file, blank lines are ignored and `#` starts a comment,
which is where to note why an image is excluded; comments are not part of the option. Each image's error floor already lowers the weight of a noisy image,
and its own increment absorbs a smooth error of its own, so `exclude` is for what those miss.

**With a `mean` or `image` reference** (planned) the solve has no reference term, and there is no common part to
choose, so `common_max_order` is not used. `mean` makes the increments average to zero over the images at every order.
`image` holds the named image's increment at zero, and writes its map as a zero polynomial, so every image has a map.
Every map is made here, so this stage must run.

## Requirements

Each of these is an error, reported before the solve:

- **A [reference](@ref cli_astrometry_reference).** It is what fixes the common frame; without it the solve is singular.
- **Every listed image finished in `photometry image`.** To leave an image out, remove it from `[images].list`.
- **Every group of images anchored.** Images connected through shared stars form a group. With a catalog as the
  reference, each group needs stars matched to it. With `mean` or `image`, all the images must form one group. A group
  with no anchor is an error naming its images.

A solve that is singular, for too few stars or reference matches, is also an error. So is an `exclude` that names an
image not in the run, or that leaves no image in the solve; an excluded image is anchored by the stars it shares with
the others, or by the reference.

**Long time spans.** Each star has one position in the solve. Exposures more than 30 days apart give a warning stating
the span, and the solve goes on. Stars matched to Gaia are corrected for their motion (above); any other star that
moved is clipped or absorbed by the fitted floors. If unmatched foreground stars share a mean motion, it can remain as
an offset between epochs.

**Epochs.** The images are grouped into epochs by time: sorted by their middle times ([Epochs](@ref cli_images_epoch)), a new epoch starts wherever two
consecutive exposures are more than 30 days apart. The 30 days are fixed, as in the warning above. With `epoch_check`
and two or more epochs, each epoch is solved alone and compared with the solve over all of them (`epoch_x`, `epoch_y`
in `images.parquet`): a large difference says that stars that moved, or sources whose centroids differ between the
epochs, pulled the solution. An epoch whose solve alone is singular gets `NaN`, and the record says why.

## Configuration

This stage reads the run-wide settings ([Configuration](@ref cli)): the images and their loader (`[images]`) and
the astrometric reference and fit options ([`[astrometry]`](@ref cli_astrometry)). Its own
settings are the `[register]` table:

```toml
[register]
common_max_order = 1

[register.astrometry]           # this stage's overrides of [astrometry]
snr_min = 20.0
```

| Key or table | Default | Meaning |
|:--|:--|:--|
| `common_max_order` | `max_order` | the highest order tried for the part common to all images; not used with `mean` or `image` |
| `crossmatch_rad` | `0.1` | arcsec: detections in different images closer than this are the same star |
| `max_solves` | `8` | the most solves of each fit; a warning if one is not settled by then |
| `exclude` | none | images left out of the solve, fitted afterwards on their own (above): an array of names, `["image_a", "image_b"]`, or the path of a text file with one name per line |
| `band_check` | `true` | also solve each band alone, and report its difference from the all-band solve |
| `epoch_check` | `true` | with two or more epochs, also solve each epoch alone, and report its difference from the all-epoch solve |
| `[register.astrometry]` | | overrides single keys of `[astrometry]` |

## Outputs

`<run_dir>/register/`:

| File | Content |
|:--|:--|
| `astrometry/<image>.toml` | the image's final map (below) |
| `images.parquet` | per image: the fit's statistics and checks (below) |
| `matches.parquet` | every detection in the solve (below) |
| `record.toml` | as every stage's (the [rules](@ref cli)), plus the resolved `exclude` list (and the file it came from, if any), the orders chosen and their held-out losses, the reference's fitted scale and floor, the plane, the time the reference is propagated to, each epoch's time range and number of images, and the number of solves |

**Photometric offsets.** `images.parquet` always reports each image's offset from its band (`dmag`), as a check on the
images: a large one flags an image worth looking at. They are not applied by default. With
`[plan].apply_flux_scales = true` (off by default), the plan gives each image the flux scale ``10^{-0.4\,\mathrm{dmag}}``; an image whose `dmag` is
`NaN` gets 1, with a warning.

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
| `n_det`, `n_ref` | | its detections kept in the solve, and those with a reference match |
| `floor` | mpx | the image's fitted error floor |
| `rms_int_x`, `rms_int_y` | mpx | rms of its detections against the star's other detections |
| `rms_ref_x`, `rms_ref_y` | mpx | rms of its detections against the reference |
| `inc_x`, `inc_y`, `inc_err_x`, `inc_err_y` | px | ``\Delta_e`` at the detector's center, and its error |
| `inc_rms_x`, `inc_rms_y` | mpx | rms of ``\Delta_e`` over the detector: how far this stage moved the map |
| `err_rel_x`, `err_rel_y` | mpx | the statistical error of this map minus the images' mean, rms over the detector |
| `err_common_x`, `err_common_y` | mpx | the statistical error of the images' mean map, rms over the detector, up to the common order |
| `band_x`, `band_y` | mpx | with `band_check`: the band-alone increment minus the all-band one, rms over the detector |
| `excluded` | | whether the image was in `exclude`: fitted after the solve, against the others; its `band_x`, `band_y`, `epoch_x`, `epoch_y` are `NaN` |
| `epoch` | | the image's epoch, numbered from 1 in time order |
| `epoch_x`, `epoch_y` | mpx | with `epoch_check`: the epoch-alone increment minus the all-epoch one, rms over the detector; `NaN` with one epoch |
| `dmag`, `dmag_err` | mmag | the image's median magnitude offset from its stars' means, with the band's mean offset removed (positive is fainter); `NaN` for an image sharing no stars within its band |
| `dmag_bf` | mmag | that offset over the band's brighter half minus its fainter half |
| `dmag_rms`, `dmag_rms_bright`, `n_bright` | mmag, mmag, | robust scatter of the detections about `dmag`: all, and at S/N of 200 or more (`n_bright` of them) |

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
| `sigma` | px | its quoted position error, the root-mean-square of the two axes |
