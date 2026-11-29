"""
    CrowdPhot.Astrometry

An image's astrometric correction: a polynomial added to its pixel coordinates before its file WCS is applied
([`AstrometricMap`](@ref)), fitted to a reference catalog carried to the image's epoch ([`fit_image_astrometry`](@ref)),
and its file, `astrometry.toml`.
"""
module Astrometry

import ..CrowdPhot
import ..Joint
import ..Sky
using ..Joint: TanGrid, world_to_grid, PolyMap, ImageFootprint, pairs_within, cross_pairs, nearest_within
import KernelAbstractions as KA
using LinearAlgebra: cholesky, diag, dot, det, inv, logdet, norm, tr, Symmetric, issuccess
import SOFA
using StaticArrays: SMatrix, SVector
using Statistics: mean, median
import TOML

export AstrometricMap, AstrometryOptions, GaiaDR3Reference, fit_image_astrometry, corrected_to_sky, offset_covariance, write_astrometry, read_astrometry

include("map.jl")
include("fit.jl")

@static if VERSION >= v"1.11.0-DEV.469"
    eval(Expr(:public, :poly_terms, :map_error, :observer_position, :gaia_years))
end

end
