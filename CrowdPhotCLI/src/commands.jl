# The commands that are not stages: `check` (read and check a configuration) and `backends` (what this machine offers,
# and what a configuration's backends resolve to here).

# What `check` knows of every stage, built or not: whether it fits (a backend, a precision, the fitting options), and
# whether its table turns PSF refinement on.
const STAGE_KINDS = Dict("query" => (fits = false, psf_refine = false), "photometry.image" => (fits = true, psf_refine = true),
                         "register" => (fits = false, psf_refine = false), "plan" => (fits = false, psf_refine = false),
                         "photometry.joint" => (fits = true, psf_refine = false), "merge" => (fits = false, psf_refine = false))

_bytes(n) = Base.format_bytes(n)
_device(d::Device) = "$(d.kind) ($(d.name), $(_bytes(d.total_memory)))"
_setting(b) = b isa String ? repr(b) : "[" * join(repr.(b), ", ") * "]"

"""
    check(path; io = stdout) -> Int

Read the configuration at `path` and check everything a stage would read from it: the run folder, the images, the
astrometric reference, the backends and precisions, the fitting options of every fitting stage, and the tables of the
stages built so far.  Prints what it found and every problem; the exit code is 1 if there was one.  What a backend
resolves to on this machine is shown, not checked: a cluster's login node may have no GPU its compute nodes have.
"""
function check(path::AbstractString; io::IO = stdout)
    cfg = load_config(path)
    problems = String[]
    noted = RecordingLogger(Logging.NullLogger())     # warnings, reported once each at the end
    function attempt(f)
        try
            with_logger(f, noted)
        catch err
            err isa Union{CLIError, ArgumentError} || rethrow()
            push!(problems, sprint(showerror, err))
        end
    end
    println(io, "configuration: ", cfg.file)
    attempt(() -> println(io, "run_dir: ", run_dir(cfg)))
    attempt() do
        s = images_settings(cfg)
        println(io, "images: $(length(read_images(cfg))) from $(s.list), loader $(repr(s.loader))")
    end
    attempt() do
        r = astrometry_reference(cfg)
        println(io, "astrometric reference: ", r === nothing ? "none (the files' WCSs are used as they are)" : "[astrometry.reference.$(r[1])]")
    end
    defaults = fitting_options(Config(cfg.file, cfg.root, Dict{String, Any}()), "")[2]
    function show_options(record)
        d = copy(defaults)
        # PSF refinement on: compared with its own defaults
        for (k, v) in record
            endswith(k, ".psf.refine") && v isa AbstractDict && (d[k] = merge(options_table(PSFRefineOptions()), Dict{String, Any}("band_prior" => false)))
        end
        ch = option_changes(d, as_recorded(record))
        println(io, "  fitting options: ", isempty(ch) ? "the defaults" : "the defaults but\n    " * join(ch, "\n    "))
    end
    println(io, "run-wide:")
    # each setting checked on its own, so that one given without the other is checked too
    attempt(() -> haskey(cfg.data, "backend") && backend_names(setting(cfg.data, "", "backend", Union{String, Vector{String}})))
    attempt(() -> haskey(cfg.data, "precision") && precision_of(setting(cfg.data, "", "precision", String)))
    attempt() do
        haskey(cfg.data, "backend") && haskey(cfg.data, "precision") &&
            _show_backend(io, setting(cfg.data, "", "backend", Union{String, Vector{String}}), setting(cfg.data, "", "precision", String))
    end
    attempt(() -> show_options(fitting_options(cfg, "")[2]))
    tables = sort!(union(collect(keys(STAGE_KINDS)), (s.table for s in values(STAGES))))
    for t in tables
        built = findfirst(s -> s.table == t, collect(values(STAGES)))
        stage = built === nothing ? nothing : collect(values(STAGES))[built]
        kind = get(STAGE_KINDS, t, stage === nothing ? (fits = false, psf_refine = false) : (fits = stage.fits, psf_refine = false))
        # a fitting stage needs its backend and precision whether or not it has a table
        (subtable(cfg, t) === nothing && stage === nothing && !kind.fits) && continue
        (stage !== nothing && !stage.used(cfg)) && continue
        println(io, "[$t]:" * (stage === nothing ? " (stage not built yet: only its backend, precision and fitting options are checked)" : ""))
        if kind.fits
            attempt(() -> _show_backend(io, stage_setting(cfg, t, "backend", Union{String, Vector{String}}), stage_setting(cfg, t, "precision", String)))
            attempt(() -> show_options(fitting_options(cfg, t; psf_refine = kind.psf_refine)[2]))
        end
        stage === nothing || attempt(() -> (stage.settings(cfg); println(io, "  its settings: ok")))
    end
    warnings = unique(noted.warnings)
    isempty(warnings) || println(io, "warning$(length(warnings) > 1 ? "s" : ""):\n  " * join(warnings, "\n  "))
    unique!(problems)
    if isempty(problems)
        println(io, "no problems found")
        return 0
    end
    println(io, "$(length(problems)) problem$(length(problems) > 1 ? "s" : ""):\n  " * join(problems, "\n  "))
    return 1
end

function _show_backend(io::IO, backend, precision)
    check_backend(backend, precision)
    r = try
        # a fallback's warning would repeat what the result shows
        "→ " * _device(with_logger(() -> resolve_backend(backend, precision), Logging.NullLogger()))
    catch err
        err isa CLIError || rethrow()
        "→ not available here: $(err.msg)"
    end
    println(io, "  backend $(_setting(backend)), precision $(repr(precision)) $r")
end

"""
    backends(path = nothing; io = stdout) -> Int

What this machine offers each backend name (the CPU, each GPU vendor, and `"gpu"`), with the device's memory; with a
configuration at `path`, what its backends resolve to here.  Uses the same functions as every stage.
"""
function backends(path::Union{Nothing, AbstractString} = nothing; io::IO = stdout)
    c = cpu_device()
    println(io, "cpu: $(c.name), $(_bytes(c.total_memory)) ($(_bytes(c.free_memory)) free), ",
            "$(Threads.nthreads(:default)) threads and $(Threads.nthreads(:interactive)) interactive")
    for k in keys(GPU_PACKAGES)
        r = gpu_device(k, Float32)
        println(io, "$k: ", r isa Device ? "$(r.name), $(_bytes(r.total_memory)) ($(_bytes(r.free_memory)) free)" : r)
    end
    g = any_gpu_device(Float32)
    println(io, "gpu: ", g isa Device ? "→ " * _device(g) : g)
    path === nothing && return 0
    cfg = load_config(path)
    println(io, "configuration: ", cfg.file)
    ok = true
    # each setting on its own line, a bad one reported there and the rest still shown
    function show(label, b, p)
        print(io, label)
        try
            _show_backend(io, b(), p())
        catch err
            err isa CLIError || rethrow()
            println(io, "  ", err.msg)
            ok = false
        end
    end
    haskey(cfg.data, "backend") && haskey(cfg.data, "precision") &&
        show("run-wide:", () -> setting(cfg.data, "", "backend", Union{String, Vector{String}}), () -> setting(cfg.data, "", "precision", String))
    for t in sort!(union(collect(keys(STAGE_KINDS)), (s.table for s in values(STAGES) if s.fits)))
        st = subtable(cfg, t)
        (st !== nothing && (haskey(st, "backend") || haskey(st, "precision"))) || continue
        show("[$t]:", () -> stage_setting(cfg, t, "backend", Union{String, Vector{String}}), () -> stage_setting(cfg, t, "precision", String))
    end
    return ok ? 0 : 1
end
