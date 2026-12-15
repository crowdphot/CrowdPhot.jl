```@meta
CurrentModule = CrowdPhot
```

# [Julia API](@id api)

Every stage of the [command line](@ref cli) is built from functions in CrowdPhot, and they can be used on their own: to
build a pipeline of your own, or to study one step of a reduction. This page is a map of them by task. Each section
links to the pages that document the functions in full.

!!! note "Pixel pairs are (y, x)"
    CrowdPhot orders every pixel pair as (y, x), row first, in its arguments, return values, and files, so that a
    position `(y, x)` indexes the image as `image[y, x]`. The quantities are the usual ones: our `x` is the `x` of
    photutils or DS9, only listed second. [Pixel coordinate conventions](@ref pixel_coords) gives the details.

## Joint photometry of many images

The joint fit measures every star from all the images that cover it at once, on the CPU or a GPU.
[`fit_joint_multipass`](@ref CrowdPhot.Joint.fit_joint_multipass) fits a set of images on one frame: it detects
sources in all of them together, fits their fluxes in every band and their positions jointly, refines the PSFs if asked,
and returns one catalog with per-image products such as models and residuals. A large field is fitted in tiles:
[`plan_tiles`](@ref CrowdPhot.Joint.plan_tiles) splits it within a memory budget, [`fit_tile`](@ref CrowdPhot.Joint.fit_tile)
fits one tile, and [`merge_tiles`](@ref CrowdPhot.Joint.merge_tiles) joins the tiles' catalogs;
[`fit_joint_tiled`](@ref CrowdPhot.Joint.fit_joint_tiled) does all three in one process, and
[`write_plan`](@ref CrowdPhot.Joint.write_plan) writes a plan that separate processes can share.
[`bootstrap_psf`](@ref CrowdPhot.Joint.bootstrap_psf) builds a PSF from an image's own stars when no good PSF exists.

Pages: [Joint Photometry](@ref joint_index), [PSF Bootstrap](@ref joint_bootstrap), [Joint Output](joint/output.md), and
[Reproducibility](@ref reproducibility).

## PSF models

The PSF interface is [`AbstractPSFModel`](@ref): evaluation, gradients, fluxes, extents, and rendering into images.
The models are analytic ones (Gaussian, Moffat, and Airy, sampled or integrated over pixels), [`ImagePSF`](@ref) for a
tabulated, oversampled PSF, and [`GriddedPSFModel`](@ref) for a PSF that varies across the detector, interpolated
between tabulated nodes. [`fit_psf`](@ref) builds an image-backed PSF from stellar cutouts, and
[`calibrate_psf`](@ref) scales a PSF so that the fluxes it fits are an observatory's total fluxes.

Pages: [PSF API](psf/psf_api.md), [Parametric PSF Models](psf/parametric_models.md),
[Effective PSF Models](psf/empirical/epsf_overview.md), [ImagePSF](psf/empirical/image_psf.md),
[GriddedPSFModel](@ref gridded_psf), and [Picking PSF Stars](psf/picking.md).

## Photometry of a single image

[`fit_star`](@ref) fits a PSF model to one star's cutout, with any of its parameters held fixed and per-pixel weights.
[`fit_all_stars_multipass`](@ref) fits every star in an image over several passes of detection and fitting, one star at
a time or all of them together, and [`to_table`](@ref) turns its result into a flat table. [`curve_of_growth`](@ref)
measures the flux within concentric apertures, around a star in an image or for a PSF model.

Pages: [PSF Fitting Photometry](photometry/psf_fitting.md), [Curves of Growth](photometry/curve_of_growth.md), and the
[HST ACS DRC tutorial](tutorials/HST-DRC.md).

## Background, detection, and centroids

[`estimate_background`](@ref) gives a scalar background and noise, and [`Background2D`](@ref) a background map that
varies across the image. [`matched_filter`](@ref) detects point sources, with uniform or inverse-variance weights.
[`centroid_poly`](@ref) and [`choose_centroid`](@ref) refine positions below a pixel, and the morphology functions
measure shapes.

Pages: [Background Estimation](background.md), [Detection](detection.md), and
[Centroid Refinement and Morphology](morphology.md).

## Astrometry and the sky

[`register_images`](@ref CrowdPhot.Astrometry.register_images) fits a map from each image's pixels to the sky for a set
of overlapping images at once, tied to a reference catalog such as Gaia, and, across epochs, the stars' proper motions.
The sky tools describe areas and image footprints on the sky and query Gaia DR3 and DR4.

Pages: [Astrometric Correction](@ref astrometry) and [Sky Areas and Gaia](@ref sky).

## Observatories and reference data

Each supported instrument has a loader that reads its images and their metadata, chooses its PSFs, and converts its
fluxes. The Roman tools also read CRDS ePSF reference files and the Roman skymap of projection regions and skycells.
Reference data are the calibration files CrowdPhot downloads, and where it keeps them.

Pages: [Roman Tools](@ref roman), [Reference Data](@ref reference_data), and the command line's
[loader pages](cli/loaders/index.md), which describe each loader's calibration.

## Fitting and simulation

The [Levenberg-Marquardt fitter](lm_fitter.md) behind the single-star fits supports several damping strategies,
iteratively reweighted least squares with robust losses such as [`TukeyLoss`](@ref), robust scale estimators, and
covariance estimates. [`simulate_sources`](@ref) and [`simulate_image`](@ref) make synthetic images for tests and
examples, and [`flux_for_snr`](@ref) and [`snr_for_flux`](@ref) convert between a star's flux and its S/N.

Pages: [Levenberg-Marquardt Fitter](lm_fitter.md), [Simulation](simulation.md), and [Utilities](utilities.md), which
include [catalog files](@ref catalog_files).

The [API index](doc_index.md) lists every documented name.
