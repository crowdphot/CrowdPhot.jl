"""
    CrowdPhotCLI

The `crowdphot` command line: one command per stage of a CrowdPhot run, all configured by one TOML file
(the contract: CrowdPhot's docs, "Command-Line Interface").  [`main`](@ref) is what the app runs and the tests call.
"""
module CrowdPhotCLI

using CrowdPhot
using CrowdPhot: write_catalog, read_catalog      # their methods: CrowdPhot's Parquet2 extension, loaded with Parquet2 and Tables below
using CrowdPhot.Joint: JointLoopOptions, JointFitOptions, JointDetectionOptions, PSFRefineOptions, image_positions, read_options, options_table, check_options, option_subtables,
    ImageFootprint, TanGrid, plan_tiles, write_plan, world_to_grid, grid_to_world
using CrowdPhot.PSF: write_stpsf, shift_nodes
using CrowdPhot.Astrometry: AstrometryOptions, GaiaDR3Reference, GaiaDR4Reference, RegisterOptions, fit_image_astrometry, register_images, corrected_to_sky, write_astrometry, read_astrometry
using CRDSClient: CRDSError, CRDSOfflineError, CRDSLookupError, get_references, flatten_header, resolve_context, default_mode
using CrowdPhot.Sky: SkyArea, SkyCone, SkyPolygon, footprint_polygon, healpix_cover, query_gaia_dr3, query_gaia_dr3_s3, query_gaia_dr4, gaia_pixel, gaia_source_range, gaia_source_ranges, tap_request, sky_errors
import Dates
import KernelAbstractions
using LinearAlgebra: BLAS, cross, normalize
using Logging: Logging, AbstractLogger, ConsoleLogger, current_logger, with_logger, @warn, @info, @error, @debug
import Parquet2
using PrecompileTools: @setup_workload, @compile_workload
using Random: randstring
using SHA: sha256
import Tables
import TOML

# The BLAS threads for a step that runs alone in its process (`register`'s factorizations), which uses them for its
# call with `with_blas_threads`; `main` sets them, then BLAS to one thread for the whole process, since the stages
# parallelize with Julia's threads.  Julia's default-pool threads, or BLAS's starting count when a variable sets it.
const STARTUP_BLAS_THREADS = Ref(1)

function with_blas_threads(f, n)
    old = BLAS.get_num_threads(); BLAS.set_num_threads(n)
    try
        return f()
    finally
        BLAS.set_num_threads(old)
    end
end

include("messages.jl")
include("config.jl")
include("images.jl")
include("astrometry.jl")
include("backend.jl")
include("outputs.jl")
include("image_index.jl")
include("claims.jl")
include("stale.jl")
include("stage.jl")
include("query.jl")
include("photometry_image.jl")
include("register.jl")
include("plan.jl")
include("photometry_joint.jl")
include("commands.jl")
include("main.jl")

(@main)(args) = main(args)

# Claims are released on every exit: errors and interrupts by `main`'s `finally`, SIGTERM (Slurm's cancel) and
# SIGINT by this hook, which Julia runs where it runs no `finally` blocks.
__init__() = atexit(release_all)

@setup_workload begin
    @compile_workload begin
        mktempdir() do dir
            write(joinpath(dir, "images.txt"), "a.fits\nb.fits\n")
            write(joinpath(dir, "run.toml"), """
                run_dir = "run"
                backend = ["cpu"]
                precision = "float32"
                [images]
                list = "images.txt"
                [loop]
                max_iter = 3
                [loop.background]
                bkg_box_size = 30
                [detection]
                kernel_rad = 4
                [photometry.image.fit]
                fit_rad = 4
                """)
            redirect_stdout(devnull) do
                redirect_stderr(devnull) do
                    main(["check", joinpath(dir, "run.toml")])
                    main(["--help"])
                end
            end
        end
    end
end

end
