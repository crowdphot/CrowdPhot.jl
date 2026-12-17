module CrowdPhot

import ConstructionBase
using Dates: Dates, DateTime
import LeapSeconds
using FillArrays: Fill
import Krylov
using LinearAlgebra: cholesky, cholesky!, ldiv!, mul!, diag, dot, norm, I, Symmetric, pinv, PosDefException, SingularException, svd, issuccess
import LinearOperators
import LoopVectorization as LV
import LossFunctions
using Printf: @sprintf
import Random
import SparseArrays
using StaticArrays: SMatrix, SVector, @SMatrix, @SVector
using Statistics: median, median!, mean, std, quantile
using StructArrays: StructArray

export Background2D
export sigma_clip, sigma_clip!, calc_total_error, abmag, abmag_err
export simulate_sources, simulate_image, make_gaussians_image, centroid_poly, choose_centroid
export matched_filter, MatchedFilterResult
export measure_star_shape, measure_star_shape_ref, measure_star_shapes, FlatWindow, GaussianWindow
export MultiPassPhotResult, fit_all_stars_multipass, fit_all_stars_simultaneous_multipass, to_table
export CurveOfGrowth, curve_of_growth, encircled_energy, radius_at_energy, normalize, reference_cog
# public, not exported: the catalog files' writer and reader (their methods are the Parquet2 extension's), and the
# choice of an image's loader, its provenance and streaming from MAST, and its calibration of a PSF
@static if VERSION >= v"1.11.0-DEV.469"
    eval(Expr(:public, :write_catalog, :read_catalog, :image_name, :image_loader, :mast_loader, :mast_identity, :provenance, :MAST, :load_metadata, :load_image, :calibrate_psf))
end

include("correlation.jl")
include("utilities.jl")
include("bessels.jl")
using .Bessels
include("levenberg_marquardt.jl")
include("apertures.jl")             # before PSF: the ePSF builder sums its initial fluxes in apertures
include("psf/PSF.jl")
using .PSF
include("detection.jl")
include("simulation.jl")
include("background/background.jl")
using .Background
include("centroids.jl")
include("morphology.jl")
include("curve_of_growth.jl")
include("photometry/psf_photometry_diagnostics.jl")
include("photometry/multipass.jl")
include("photometry/psf_photometry_simultaneous_multipass.jl")
include("photometry/psf_photometry_sequential_multipass.jl")
include("sky/Sky.jl")
include("reference_data.jl")
include("jointfit/Joint.jl")
include("catalogs.jl")
# Observatory-specific code is grouped by observatory to keep
# specialized code organized within their respective observatory submodules.
include("observatories/common.jl")
include("observatories/mast.jl")    # streaming from MAST: before the loaders that use it
include("observatories/roman/Roman.jl")
include("observatories/generic_fits/GenericFITS.jl")
include("observatories/wfc3ir/WFC3IR.jl")   # after GenericFITS: it reads FITS files by its code
include("observatories/loaders.jl")
include("astrometry/Astrometry.jl")   # after the loaders: it converts their UTC epochs with their time code
include("precompile.jl")

end # module CrowdPhot
