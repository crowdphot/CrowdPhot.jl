using SafeTestsets
using Test

# Documenter evaluates @meta blocks in documentation source files
# (CurrentModule, etc.) via Core.eval(Main, ...).
# When run under @safetestset, each test file gets its own anonymous module, so
# imports in doctests.jl don't create bindings in Main.  We import here so that
# CrowdPhot is visible where Documenter expects it.
import CrowdPhot

# Run the PSF API, parametric fitting, and empirical PSF coverage together.
@safetestset "PSF API tests" include("psf/common_psf_tests.jl")
@safetestset "PSF Fitting" include("psf/psf_fitting_tests.jl")
@safetestset "PSF Fit Parity" include("psf/psf_fit_parity_tests.jl")
@safetestset "Empirical PSF models" include("psf/empirical_model_tests.jl")
@safetestset "Gridded PSF model" include("psf/gridded_psf_tests.jl")
@safetestset "STPSF grid files" include("psf/stpsf_tests.jl")
@safetestset "Tabulated ePSFs" include("psf/tabulate_tests.jl")
@safetestset "Grafted ePSFs" include("psf/graft_tests.jl")
@safetestset "PSF autocorrelation" include("psf/autocorrelation_tests.jl")
@safetestset "Loaders: names and times" include("observatories/common_tests.jl")
@safetestset "Roman" include("observatories/roman_tests.jl")
@safetestset "Roman: streaming from MAST" include("observatories/mast_tests.jl")
@safetestset "Generic FITS loader" include("observatories/generic_fits_tests.jl")
@safetestset "WFC3/IR loader" include("observatories/wfc3ir_tests.jl")
@safetestset "Roman skycells" include("observatories/skycells_tests.jl")
@safetestset "Sky areas, HEALPix and Gaia" include("sky_tests.jl")
@safetestset "Reference data registry" include("reference_data_tests.jl")
@safetestset "Astrometry" include("astrometry_tests.jl")
@safetestset "Register" include("register_tests.jl")
@safetestset "Catalog files" include("catalogs_tests.jl")
@safetestset "Simulation tests" include("simulation_test.jl")
@safetestset "Background estimation" include("background_tests.jl")
@safetestset "Centroids" include("centroids_tests.jl")
@safetestset "Morphology" include("morphology_tests.jl")
@safetestset "Correlation" include("correlation_tests.jl")
@safetestset "Apertures" include("apertures_tests.jl")
@safetestset "Curve of Growth" include("curve_of_growth_tests.jl")
@safetestset "Detection" include("detection_tests.jl")
@safetestset "Utilities" include("utilities/calc_total_error_tests.jl")
@safetestset "AB magnitudes" include("utilities/abmag_tests.jl")
@safetestset "Bessel functions" include("bessels.jl")
@safetestset "Multi-pass simultaneous photometry" include("photometry/psf_photometry_simultaneous_multipass.jl")
@safetestset "Multi-pass sequential photometry" include("photometry/psf_photometry_sequential_multipass.jl")
@safetestset "Joint multi-image fitting" include("jointfit/joint_fit_tests.jl")
@safetestset "Coaddition" include("jointfit/coadd_tests.jl")
@safetestset "Joint tiling" include("jointfit/tiling_tests.jl")
@safetestset "Joint neighbor lists" include("jointfit/neighbors_tests.jl")
@safetestset "Joint PSF refinement" include("jointfit/psfrefine_tests.jl")
@safetestset "Joint cutouts" include("jointfit/cutout_tests.jl")
@safetestset "Joint background covariance" include("jointfit/bkgcov_tests.jl")
@safetestset "Joint statistics" include("jointfit/statistics_tests.jl")
@safetestset "Joint warm start" include("jointfit/warmstart_tests.jl")
@safetestset "Joint PSF builder mode" include("jointfit/builder_tests.jl")
@safetestset "Joint PSF bootstrap" include("jointfit/bootstrap_tests.jl")
@safetestset "Doctests" include("doctests.jl")
