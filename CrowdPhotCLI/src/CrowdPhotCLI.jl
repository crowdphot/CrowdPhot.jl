"""
    CrowdPhotCLI

The `crowdphot` command line: one command per stage of a CrowdPhot run, all configured by one TOML file
(the contract: CrowdPhot's docs, "Command-Line Interface").  [`main`](@ref) is what the app runs and the tests call.
"""
module CrowdPhotCLI

using CrowdPhot
using CrowdPhot: write_catalog, read_catalog      # their methods: CrowdPhot's Parquet2 extension, loaded with Parquet2 and Tables below
using CrowdPhot.Joint: JointLoopOptions, JointFitOptions, JointDetector, PSFRefineOptions, read_options, options_table, check_options, option_subtables
using CrowdPhot.Sky: SkyArea, SkyCone, SkyPolygon, footprint_polygon, load_fits_footprint, query_gaia_dr3, gaia_pixel, gaia_source_range, tap_request
import FITSIO          # loads CrowdPhot's FITS methods (a generic image's footprint)
import Dates
import KernelAbstractions
using Logging: Logging, AbstractLogger, ConsoleLogger, current_logger, with_logger, @warn, @info, @error, @debug
import Parquet2
using PrecompileTools: @setup_workload, @compile_workload
using Random: randstring
using SHA: sha256
import Tables
import TOML

include("messages.jl")
include("config.jl")
include("images.jl")
include("backend.jl")
include("outputs.jl")
include("claims.jl")
include("stale.jl")
include("stage.jl")
include("query.jl")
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
                [detector]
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
