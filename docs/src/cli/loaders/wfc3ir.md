```@meta
CurrentModule = CrowdPhot.WFC3IR
```
# [HST WFC3/IR](@id cli_wfc3ir_loader)

The WFC3/IR loader reads a calibrated HST WFC3/IR exposure, full-frame or a subarray, an `_flt.fits` file from calwf3. It takes the
data (e⁻/s) and errors from the `SCI` and `ERR` extensions, the WCS from `SCI` (TAN with SIP distortion), and the band
and times from the primary header, which `SCI` inherits; its epoch is `EXPSTART` (an MJD, UTC) plus half of `EXPTIME`.
Weights are `1 / ERR²`, and zero where the `DQ` flags a pixel or its data or error is not usable. An exposure whose
header reports a problem (an `EXPFLAG` other than `NORMAL`, or a `QUALITY` flag such as `GSFAIL`, a failed guide-star
acquisition) is read with a warning quoting the header's comments, which the image's record keeps: its stars may be
trailed. A subarray takes its region of the pixel area map, and a PSF given on the full frame's pixels (the STDPSFs,
and every PSF file) is moved onto it, both placed by the `SCI` header's `LTV1` and `LTV2`; the image's record and catalog
give its place (`detector_offset`, `y x`). The loader is the `CrowdPhot.WFC3IR` submodule. Its default PSFs (J. Anderson's STDPSFs) and its calibration
files (STScI's pixel area map, encircled energies, and zeropoints) come from CrowdPhot's
[reference data](@ref reference_data).

## Configuration

The loader's options are the `[images.wfc3ir]` table:

| Key | Default | Meaning |
|:--|:--|:--|
| `dq_flags` | `["SOFTERR", "DATALOST", "DETECTORPROB", "SATPIXEL", "BADZERO", "HOTPIX", "UNSTABLE", "BADBIAS"]` | the DQ bits that mask a pixel, by the names calwf3's source gives them (below) |
| `mag_system` | `"ab"` | the magnitudes' system: `"ab"`, `"vega"`, or `"st"` ([Units](@ref cli)) |
| `reference_set` | the newest | the [reference set](@ref reference_data) of the PSFs, encircled energies, and zeropoints (`"wfc3ir_v1"`) |
| `total_fluxes` | `true` | fluxes returned are calibrated totals: the PSF a fit starts from is calibrated with STScI's encircled energies (below); `false` uses the PSF in its own normalization |

## How it works

**The DQ.** WFC3/IR's `DQ` is a set of bits, each of which says something different about the pixel. The bits are
calwf3's ([hstcal's `wf3dq.h`](https://github.com/spacetelescope/hstcal/blob/main/pkg/wfc3/include/wf3dq.h); their IR
meanings are in [`DQ_FLAGS`](@ref)). By default the loader masks the pixels that hold no measurement (`SOFTERR`, 1;
`DATALOST`, 2; `DETECTORPROB`, 4; `SATPIXEL`, 256) and those whose value calwf3 marks as unreliable (`BADZERO`, 8;
`HOTPIX`, 16; `UNSTABLE`, 32; `BADBIAS`, 128), as DOLPHOT does. Masking the latter makes no measurable difference to
the photometry ([Validation](@ref cli_wfc3ir_validation)), and matching DOLPHOT keeps the two programs' catalogs
comparable. It also raises the errors of the stars those pixels touch slightly, toward the extra scatter those stars
show. The other bits (`WARMPIX`, 64; `BADFLAT`, 512; `SPIKE`, 1024; `ZEROSIG`, 2048; `DATAREJECT`, 8192;
`CROSSTALK`, 16384) mark pixels that are still usable; add any of them to `dq_flags` to mask those pixels too.

Two facts come from calwf3's ramp fitting
([`cridcalc.c`](https://github.com/spacetelescope/hstcal/blob/main/pkg/wfc3/lib/wf3ir/cridcalc.c)). In an `_flt.fits`
file, `SATPIXEL` marks a pixel saturated from its first read, whose data calwf3 sets to 0; a pixel that saturates
partway up its ramp is not flagged, since its rate is fitted from its reads before saturation. And the fit removes a
cosmic ray's reads from the ramp, flagging the hit (`DATAREJECT`) only in the `_ima.fits` file's reads, not in the
`_flt.fits` file, whose cosmic-ray pixels therefore need no mask. Bit 4096 is set only by AstroDrizzle's cosmic-ray
rejection, which a calwf3 `_flt.fits` file has not had.

**Calibration.** calwf3's flat field makes the sky uniform, so a star's counts depend on the area on the sky of the
pixels it falls on, by up to 4.1% across WFC3/IR. The loader multiplies the data and errors by STScI's pixel area
map (from the reference set), after which STScI's zeropoints apply, as STScI's
[Pixel Area Maps](https://www.stsci.edu/hst/instrumentation/wfc3/data-analysis/pixel-area-maps) page describes (the
map's normalization is in [Kalirai2010](@citet)). Fluxes are in nJy, by the exposure's own `PHOTFNU`,
which calwf3 computes for the exposure's date: WFC3/IR's sensitivity has declined by 1 to 2% since 2009, depending on
wavelength [Marinelli2024](@cite), and calwf3 3.7.2 and later apply the time-dependent inverse sensitivities of
[Calamida2024](@citet). AB and ST magnitudes come from `PHOTFNU` and `PHOTFLAM` (ST's zeropoint is
``1.4 - 2.5 \log_{10}(\mathrm{PHOTFLAM} / \mathrm{PHOTFNU})``);
Vega magnitudes take the band's AB-Vega offset from STScI's published zeropoints (ABMAG - VEGAMAG), which the catalog
names (`zeropoint_source`). The time dependence scales each filter's throughput by one factor, so the offset does not
change with the date.

**Total fluxes.** A PSF fit measures the light the PSF holds. Most library PSFs are *not* normalized such that a PSF fit
with that model will give a true, total flux. Our implementation uses reference data to calibrate the fluxes so that
they are returned as totals when `total_fluxes = true` (the default). In this mode, the PSF a fit starts from is scaled,
node by node, so that its light within 0.705″ of its center on the sky (about 5.5 px) is the fraction of a star's light
STScI's encircled-energy table puts there for the image's band [Hartig2009](@cite) ([`calibrate_psf`](@ref)). A PSF that
does not reach that circle is an error: a model or a bootstrap needs a `size` of at least about 5.5 px divided by its
FWHM. The totals are only as accurate as STScI's table beyond 0.705″. With `total_fluxes = false`, a PSF is used in its
own normalization, as for a PSF a user has already calibrated. When `total_fluxes = true`, the record holds the radius
(arcsec), the encircled energy, and each node's multiplicative factor (`psf_calibration`). After a refined fit, the fluxes are corrected for the refinement as
[Refinement during the fit](@ref cli_psf_refine) describes.

The image's starting PSF is chosen by the stage that fits it, `[photometry.image.psf]`
([The starting PSF](@ref cli_starting_psf)); by default it is the reference set's PSF for the image's band, J.
Anderson's STDPSF. Its cutoff for the band prior is the filter's, from HST's 2.4 m aperture, the larger pixel axis
(0.1354″), and the filter's short-wavelength edge.

**`spike_ratio`: not yet supported.** The loader has no extended model of the PSF yet, so asking for the catalog's
`spike_ratio` ([Diffraction spikes](@ref joint_spike_ratio)) for its images is an error.

## [Validation](@id cli_wfc3ir_validation)

The tests behind the loader's choices, on real data; nothing here is needed to use the loader. The data are ten
dithered 143 s F160W exposures of a field in NGC 6752 (HST program 15096), and F110W exposures of the same field.

### Data quality

Whether to mask `BADZERO` (8), `HOTPIX` (16), `UNSTABLE` (32), and `BADBIAS` (128) was tested by fitting the
exposures twice, with those pixels kept (weighted by calwf3's `ERR`, as every other pixel) and masked. The bits are
common, but the choice makes no measurable difference to the photometry. DOLPHOT's `wfc3mask` (version 3.1) masks
them, as does the loader's default. (It also masks bits 4096 and 8192, which these files never hold.)

| Bit | Pixels flagged (F160W exposure `idho07guq`) | Sources with it in their 7 × 7 fit stamp (F160W / F110W) |
|:--|:--|:--|
| 8 `BADZERO` | 3,085 (0.30%) | 9.7% / 9.8% |
| 16 `HOTPIX` | 8,478 (0.82%) | 31% / 32% |
| 32 `UNSTABLE` | 14,599 (1.42%) | 43% / 48% |
| 128 `BADBIAS` | 0 | none |
| any of 8, 16, 32 | about 2.5% | 58% / 62% (56% / 69% at S/N > 100) |

- **Bias:** none. A star's residual from its mean over the exposures has a median of 0.0000 mag whether its stamp
  holds such a pixel or not.
- **Scatter:** slightly more. Over the ten exposures, stars with such a pixel scatter by 0.0075 mag (rms, F160W
  14–18.5) against 0.0065 for stars without; 0.0167 against 0.0159 at 18.5–21. With the pixels kept, their reported errors are the same
  (`ERR` is not larger at these pixels), so the errors do not carry this extra 0.004 mag.
- **The same star** scatters more in the exposures whose stamp holds such a pixel than in those whose stamp does not
  (0.0075 against 0.0066 mag at 14–18.5, for 670 stars with at least two of each), so the extra scatter comes with the
  flagged pixel, not with the star or its surroundings.
- **Masking them** neither reduces that scatter nor adds to it (0.0076 against 0.0066 mag for the same stars), and
  the exposure offsets ([Repeatability](@ref cli_wfc3ir_repeatability)) move by less than 0.001 mag. The reported errors of those stars grow by about 2%, as the
  fit has a pixel or two fewer of its 49 to use, which brings them slightly closer to the scatter: at F160W 18.5–21,
  where the errors otherwise describe the scatter, from 1.09 times the errors to 1.07, against 1.06 for clean
  exposures. What adds the scatter is not known.

**`GOODMIN` and `GOODMAX`.** DOLPHOT also treats a pixel above the header's `GOODMAX` as saturated and one below
`GOODMIN` as bad. The [WFC3 Data Handbook](https://hst-docs.stsci.edu/wfc3dhb/chapter-2-wfc3-data-structure/2-4-headers-and-keywords)
(Table 2.9; and [section 3.3](https://hst-docs.stsci.edu/wfc3dhb/chapter-3-wfc3-data-calibration/3-3-ir-data-calibration-steps))
defines them as image statistics, the minimum and maximum of the good pixels, beside `NGOODPIX`, `GOODMEAN` and the
signal-to-noise statistics. The good pixels are those without a bit of `SDQFLAGS`, "serious data quality flags",
which in these files is every bit but 1024: it defines calwf3's statistics, not masking for photometry. The loader
reads neither.

### Subarrays

Three IRSUB256 exposures (4.2 s, F160W) of NGC 6752's core were compared with full-frame exposures of the same visit
(HST program 11664; 49 s and 399 s), star by star:

- **The placement is right.** The subarray's stars agree with the full frame's alike across it (its quadrants within
  0.008 mag of each other, a plane fitted across it under 0.007 mag edge to center). Placing the subarray at the full frame's corner instead would have made its stars 0.035
  mag fainter, by the pixel area map alone.
- **The calibrated data agree.** In a 3 px aperture, on each file's data times the area map, the subarray's stars are
  0.003 ± 0.0015 mag from the 399 s exposures'.

### Bright stars

The same visit's exposures of different depth (the subarrays' 4.2 s, and full-frame 49 s and 399 s) measure the same
bright stars differently. Fits to stars brighter than about F160W 16 give systematically brighter measurements on
shorter exposures, subarray or not. The 49 s full-frame exposures measure them 0.011 mag brighter than the 399 s ones
do, and the subarrays 0.026 mag brighter, with greater differences for brighter stars. The differences stay when the
subarrays are fitted with a full-frame exposure's refined PSF. These stars' cores saturate partway up the ramp in the
deeper exposures: nearly every star brighter than 17 in the 399 s exposures, those brighter than about 14.5 in the 49 s
ones, and in the subarrays only those brighter than about 12.5. Where a core saturates, the same star's light is less
concentrated (its light within 2 px against within 5 px is 0.9% lower in a 49 s exposure than in the subarrays, and
0.5% lower in the 399 s exposures than in the 49 s ones), as from the detector's nonlinearity near saturation or a
brighter-fatter effect, and the fit, which weighs a star's core most, follows it. For these stars the subarrays'
fluxes, nearly free of saturation, are likely the more accurate measurement.

### [Repeatability](@id cli_wfc3ir_repeatability)

Over the same ten exposures, 2903 stars with S/N > 20 in at least five. An exposure's *offset* is the median, over its
stars, of how much brighter or fainter they measure in it than their mean over all the exposures: a property of the
fitted fluxes, not of the photometric calibration, which comes from the header alone. Each star's residual is its
magnitude less its mean and its exposure's offset.

- **The exposure offsets** are −0.006 to +0.008 mag, 0.004 mag rms. HST's focus changes from exposure to
  exposure, and with it the PSF: fitting every exposure with one library PSF leaves offsets of about
  ±0.02 mag, and adjusting the PSF to each exposure reduces them to about ±0.005 mag ([Anderson2022hst1pass](@citet),
  section 3.3 and appendix P). These runs refine the PSF on each exposure
  ([Refinement during the fit](@ref cli_psf_refine), off by default), which corrects its shape for that exposure when
  the frame has enough stars to constrain it.
- **A star's scatter between exposures** is 0.0065 mag at F160W 16–18 and follows the reported errors at fainter
  magnitudes (1.1 times them at 19–20, 1.0 at 20–21): the errors leave out a floor of about 0.6% per measurement.
  Brighter than 16, where stars' cores saturate partway up the ramp, the scatter rises to 0.01 mag.
- **An aperture correction measured per exposure** (an 8 px aperture's total, over STScI's encircled energy there,
  against the fitted total, for about 110 bright isolated stars each) comes out at 0.9916 on average and differs
  between exposures by 0.0010 rms: the PSF's calibration needs no correction measured on each image.

## In Julia

```julia
import CrowdPhot
using CrowdPhot: WFC3IR

im = WFC3IR.load_image("idho07guq_flt.fits"; mag_system = :vega)
im.data, im.weight              # e-/s times the pixel area map, and inverse variances, (y, x); weight 0 where the DQ or the error rules a pixel out
im.flux_scale, im.zeropoint     # e-/s per nJy (from PHOTFNU), and the Vega zeropoint of nJy
psf = CrowdPhot.PSF.read_stdpsf(WFC3IR.default_psf(im.band).path)
cal = WFC3IR.calibrate_psf(psf, im)
cal.psf                         # each node scaled to STScI's encircled energy within 0.705″: fits with it give total fluxes
cal.calibration.node_scale      # each node's factor
```

A command-line run streams its images from MAST's archive with `[images].source = "mast"`, listing the files' names
as they are ([Streaming from MAST](@ref cli_images_mast)). The loader reads each file over the network into memory
instead of from disk, with the same results as from a local copy of it. In Julia, the path `mast:<file name>` names
such a file. [`provenance`](@ref) gives the values that say how a file was made, `cal_ver`,
`crds_ctx` and `opus_ver`, from its primary header.

```julia
im = WFC3IR.load_image("mast:idho07guq_flt.fits")
WFC3IR.provenance("idho07guq_flt.fits").crds_ctx     # "hst_1339.pmap"
```

```@docs
recognizes
load_metadata
load_image
provenance
DQ_FLAGS
DEFAULT_DQ_FLAGS
band_limit
default_psf
encircled_energy
calibrate_psf
```
