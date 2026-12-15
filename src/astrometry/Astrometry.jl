"""
    CrowdPhot.Astrometry

An image's astrometric correction: a polynomial added to its pixel coordinates before its file WCS is applied
([`AstrometricMap`](@ref)), fitted to a reference catalog carried to the image's epoch ([`fit_image_astrometry`](@ref)),
its file, `astrometry.toml`, and the registration of many images' catalogs in one solve ([`register_images`](@ref)).
"""
module Astrometry

import ..CrowdPhot
import ..Joint
import ..Sky
using ..Joint: TanGrid, world_to_grid, grid_to_world, PolyMap, ImageFootprint, pairs_within, cross_pairs, nearest_within
import KernelAbstractions as KA
import Random
import LinearAlgebra
using LinearAlgebra: BLAS, LAPACK, cholesky, cholesky!, cond, diag, dot, det, eigen, inv, logdet, lu, mul!, norm, tr, Symmetric, UpperTriangular, issuccess
import SparseArrays
import SOFA
import SpecialFunctions
using StaticArrays: MMatrix, SMatrix, SVector
using Statistics: mean, median, quantile
import TOML

export AstrometricMap, AstrometryOptions, PhaseBias, phase_bias, GaiaReference, GaiaDR3Reference, GaiaDR4Reference, RegisterOptions, register_images, fit_image_astrometry, corrected_to_sky, offset_covariance, write_astrometry, read_astrometry

include("map.jl")
include("phase.jl")
include("fit.jl")
include("register.jl")

@static if VERSION >= v"1.11.0-DEV.469"
    eval(Expr(:public, :poly_terms, :map_error, :select_stars, :capped_stars, :detector_key, :observer_position, :gaia_years, :fit_phase_bias, :select_phase_bias, :phase_harmonics, :psf_harmonics, :pixel_phase, :phase_rms))
end

end
