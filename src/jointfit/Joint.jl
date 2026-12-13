"""
    CrowdPhot.Joint

Joint photometry of many images (dithers, epochs, bands) with one parameter set per source:
sky position on a common [`TanGrid`](@ref) frame and one flux per band.  Built on
KernelAbstractions, so the same kernels run on the CPU (threaded) and on GPUs; pass
`backend = MetalBackend()` (or another KA backend) where a function takes one.
"""
module Joint

import Adapt
import Atomix
using KernelAbstractions
const KA = KernelAbstractions
using SpecialFunctions: erf, erfc, gamma_inc_inv
using StaticArrays: SMatrix, SVector, MVector
using StructArrays: StructArrays, StructArray
using SHA: sha256
import TOML
import FITSIO
import ASDF
import GWCS
import ConstructionBase
using LinearAlgebra: opnorm, dot, svd, Diagonal, cross, eigen, Symmetric, eigvals, det, tr, pinv, mul!, I
import Random
using Statistics: median, median!

import ..CrowdPhot
import ..PSF
using ..Sky: SkyArea, SkyPolygon, SkyCone
using ..PSF: CircularGaussianPRF, ImagePSF, GriddedPSFModel
using ..Background: MeanBackground, MedianBackground, SExtractorBackground, MMMBackground, StdRMS, MADStdRMS

export TanGrid, world_to_grid, grid_to_world, oversample, fits_wcs, write_fits, write_asdf, PolyMap, image_positions, JointImage, JointScene, cutout
export JointDetectionOptions, JointFitOptions, JointLoopOptions, PSFRefineOptions, fit_joint_multipass, fit_joint_tiled, fit_joint_region, plan_tiles, coadd
export ImageFootprint, fit_tile, merge_tiles, write_tile, read_tile, write_plan, read_plan, read_cell, bootstrap_psf
export NeighborList, pairs_within, cross_pairs, nearest_within
# Public but not exported (Julia 1.11+; on 1.10 they are simply internal): the options reader and writer, for the
# command line (CrowdPhotCLI), which may use only public API since it can be installed with a later CrowdPhot.
@static if VERSION >= v"1.11.0-DEV.469"
    eval(Expr(:public, :read_options, :options_table, :check_options, :option_subtables))
end

include("frame.jl")
include("polymap.jl")
include("launch.jl")
include("psfs.jl")
include("scene.jl")
include("render.jl")
include("neighbors.jl")
include("linearize.jl")
include("solve.jl")
include("detect.jl")
include("background.jl")
include("finalize.jl")
include("psfrefine.jl")
# CROWDPHOT_MEMLOG=1: the process's memory at each phase of a fit, to find what sets its peak (a diagnostic): Julia's
# live heap, the resident memory (Linux), and the peak so far
# diagnostic: CROWDPHOT_PROFILE=<prefix> runs f() under the sampling profiler (Profile, found on the load path) and writes
# <prefix>_<what>_flat.txt and <prefix>_<what>_tree.txt; without it, just f()
function profiled(f, what)
    pre = get(ENV, "CROWDPHOT_PROFILE", ""); isempty(pre) && return f()
    Prof = Base.require(Base.PkgId(Base.UUID("9abbd945-dff8-562f-b5e8-e1ebf5ef1b79"), "Profile"))
    Base.invokelatest(Prof.init; n = 2 * 10^7, delay = 0.02)
    Base.invokelatest(Prof.clear)
    t0 = time()
    Base.invokelatest(Prof.start_timer)
    r = try
        f()
    finally
        Base.invokelatest(Prof.stop_timer)
    end
    @info "  profiled $what: $(round(time() - t0; digits = 1)) s on $(Threads.nthreads()) threads"
    for (fmt, suffix) in ((:flat, "flat"), (:tree, "tree"))
        open("$(pre)_$(what)_$(suffix).txt", "w") do io
            Base.invokelatest(Prof.print, IOContext(io, :displaysize => (100000, 1000)); format = fmt, sortedby = :count, mincount = 10, C = false)
        end
    end
    return r
end

const MEMLOG_T = Ref(time())   # the last memlog's time: each line gives the seconds since
function memlog(what)
    haskey(ENV, "CROWDPHOT_MEMLOG") || return nothing
    gb(x) = round(x / 1e9; digits = 2)
    rss = Sys.islinux() ? gb(parse(Int, split(read("/proc/self/statm", String))[2]) * ccall(:getpagesize, Cint, ())) : "?"
    t = time(); dt = round(t - MEMLOG_T[]; digits = 1); MEMLOG_T[] = t
    @info "  memory, $what (+$dt s): live heap $(gb(Base.gc_live_bytes())) GB, resident $rss GB, peak $(gb(Sys.maxrss())) GB"
    return nothing
end
include("loop.jl")
include("catalog.jl")
include("coadd.jl")
include("bkgcov.jl")
include("statistics.jl")
include("spikes.jl")
include("tiling.jl")
include("region.jl")
include("bootstrap.jl")
include("planfile.jl")

end # module Joint
