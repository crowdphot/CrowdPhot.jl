## [PSF files](@id cli_psf_files)

PSF files are read for an image's starting PSF (`[photometry.image.psf].file`) and, by the later stages, for the
ePSF `photometry image` wrote (its [`psf.fits`](@ref cli_psf_output)). The format of a file is detected from its
contents:

| Format | Detected by | Read as |
|:--|:--|:--|
| STPSF grid (as STPSF's `psf_grid` writes, and as CrowdPhot writes its own) | FITS: `OVERSAMP` and `DET_YX0` in the primary header | the nodes of the primary HDU's cube, at their `DET_YX` positions, as they are |
| Roman CRDS ePSF | ASDF: the `roman` tag of an ePSF reference file (`…/reference_files/epsf-…`) | its nodes for the chosen spectral type and defocus ([`photometry image`](@ref cli_photometry_image)) |
| STDPSF (Anderson's ePSFs, one detector) | FITS: `NXPSFS`, `NYPSFS` and `IPSFX01` in the primary header | the nodes of the primary HDU's cube at the `IPSFX`, `JPSFY` grid (1-based image pixels), oversampling 4 ([`read_stdpsf`](@ref CrowdPhot.PSF.read_stdpsf)) |

A file matching no format, or more than one, is an error naming what was found; `[photometry.image.psf].format`
(`"stpsf"`, `"stdpsf"` or `"roman"`) overrides the detection.

**A PSF the same everywhere on the image** is a grid of one node: from STPSF, `psf_grid` with `num_psfs = 1`, which
puts the node at `psf_location` and writes a cube of one stamp. STPSF's single PSFs (`calc_psf`'s files) are not
read: they are optical PSFs, not yet integrated over the detector's pixels, while `psf_grid` makes a node ready to
use.

- **Positions.** `DET_YX<i>` is `(y, x)` in 0-based detector pixels, converted when read (for Roman, STPSF's detector
  includes the 4-pixel reference border an L2 image lacks, so L2 pixel = value + 1 − 4). How the positions are matched
  to the stamps is in [`read_stpsf`](@ref CrowdPhot.PSF.read_stpsf). A PSF file's positions are the detector's full
  frame: on a subarray (a WFC3/IR one), its loader's `detector_offset` moves them onto the image, and `psf.fits` is
  written back on the full frame.
- **Normalization.** A PSF file is used in its own normalization, and CrowdPhot writes an ePSF in the normalization
  its fit started from: a file's own, or stamps summing to the oversampling factor squared, as STPSF grids' do, for
  a model or a bootstrap. A loader's calibration of the PSF for total fluxes (e.g., the [Roman loader](@ref cli_roman_loader)'s) is
  applied when a fit starts, and undone before the file is written.
- **An STPSF grid is used as it is.** STPSF builds each node from one of `calc_psf`'s images, chosen when the grid is
  made (with distortion or without; its header's `DISTORT` says which), convolves it with the detector's pixel
  response, adds interpixel capacitance where it adds distortion, and scales it to sum to the oversampling factor
  squared: each node is already an effective PSF.
- **Centering.** A stamp's star is at its central sample, between two samples when the stamp has an even number of
  them (as with Roman's oversampling of 4), which is where photutils and CrowdPhot's `ImagePSF` put it. For stamps an
  even number of native pixels across, STPSF adds half a pixel to `DET_YX` (only the node's position, not where its
  star is in its stamp). Checked on STPSF's own Roman grids: evaluated where every pixel center falls on a sample,
  CrowdPhot and photutils agree to 1e-17.

Chromatic PSFs (one per source spectrum, as Roman's CRDS ePSFs hold) are not supported: an image has one PSF.
