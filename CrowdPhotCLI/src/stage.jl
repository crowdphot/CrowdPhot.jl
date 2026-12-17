# Stages and the driver every stage command shares: choose the units, tell finished from stale from missing, claim
# outputs in parallel stages, build each unit in its temporary folder, record it and move it into place.

"""
A unit of a stage: its name (an image's, a cell's, `\"run\"`), its output folder, and its index in the list its flag
counts (the run's image list for `--image`, `run_cells.toml` for `--cell`), so that `--image k` is the k-th image of
the list whether or not the stage left some images out.
"""
struct Unit
    name::String
    output::String
    index::Int
end
Unit(name::AbstractString, output::AbstractString) = Unit(name, output, 0)

"""
A stage, as its command runs it.

- `name`: the command (`"photometry image"`); `table`: its configuration table (`"photometry.image"`), which is
  also its folder in the run (`photometry/image/`); `unit`: the flag that picks one unit (`:image`,
  `:cell`), or `:run` for a stage that is one unit.
- `parallel`: its units claim their outputs, as several processes run them at once; `tasks`: `--task i/n` divides
  its units between `n` processes (docs: "Invocation").
- `fits`: it resolves a backend and has a precision, which is one of its options; `backend_is_option`: the backends
  listed are an option too, so that changing them makes a unit stale (`plan`, whose tiling they set).
- `settings(cfg) -> (settings, options)`: what its units use, checked, and its options as recorded (a table of tables:
  `"loop" => ...`, its own table's name `=> ...`); `used(cfg)`: whether the configuration uses the stage at all, so
  that `check` reads its settings (a run without an astrometric reference has no `query`).
- `units(ctx) -> Vector{Unit}`, in order; `unit_dir(ctx)`: the folder their outputs are in (where orphans are
  looked for; the stage's folder by default); `inputs(ctx, unit)`: the content hashes of what the unit reads, by
  name; `run(ctx, unit, dir)`: write the unit's outputs into `dir` and return what its record adds.  It is called
  through `invokelatest`, so that it sees the GPU package resolving the backend loaded.  `after(ctx, unit)`: what to do
  once the unit's output is in place (`photometry joint` removes its cell's working files); a failure there is a warning,
  since the output is finished.
"""
Base.@kwdef struct Stage
    name::String
    table::String
    unit::Symbol = :run
    parallel::Bool = false
    tasks::Bool = false
    fits::Bool = false
    backend_is_option::Bool = false
    settings::Function
    used::Function = cfg -> true
    units::Function
    unit_dir::Function = ctx -> stage_dir(ctx.run_dir, ctx.stage)
    inputs::Function = (ctx, u) -> Dict{String, Any}()
    run::Function
    after::Function = (ctx, u) -> nothing
end

"The stages, by command."
const STAGES = Dict{String, Stage}()
register_stage!(s::Stage) = (STAGES[s.name] = s)

"A stage's folder in the run: its table's path (`photometry.image` → `photometry/image`)."
stage_dir(run_dir::AbstractString, s::Stage) = joinpath(run_dir, split(s.table, '.')...)

"What a stage's units share in one process."
mutable struct Context
    const cfg::Config
    const stage::Stage
    const run_dir::String
    const settings::Any
    const options::Dict{String, Any}       # as recorded
    const backend::Union{Nothing, String, Vector{String}}
    const precision::Union{Nothing, String}
    device::Union{Nothing, Device}          # resolved when the first unit runs
end

"The device a fitting stage's units run on, resolved once per process, when the first unit needs it."
function device!(ctx::Context)
    ctx.stage.fits || return nothing
    ctx.device === nothing && (ctx.device = resolve_backend(ctx.backend, ctx.precision))
    return ctx.device
end

"The floating-point type of a fitting stage's fits."
precision_type(ctx::Context) = PRECISIONS[ctx.precision]

# A unit picked by its flag's value: an index (digits only: the unit's `index`, its position when it has none) or a name.
function _select(units::Vector{Unit}, value::AbstractString, flag::Symbol)
    if !isempty(value) && all(isdigit, value)
        k = parse(Int, value)
        i = findfirst(((j, u),) -> (u.index > 0 ? u.index : j) == k, collect(enumerate(units)))
        i === nothing && cli_error("--$flag $value: no $flag $k in this run (out of range, or left out by the stage's settings)")
        return units[i]
    end
    k = findfirst(u -> u.name == value, units)
    k === nothing && cli_error("--$flag $(repr(value)): no $flag of that name")
    return units[k]
end

# Task `i` of `n`: the units numbered in the i-th of n consecutive blocks of 1:N, (i - 1)N/n + 1 to iN/n (rounded down),
# so that a task's units follow each other in the stage's order (a joint cell's next one shares most of its images).  A
# unit's number is its `index` (an image's place in the list, a cell's in run_cells.toml), or its position without one.
# By number, so that units the stage leaves out don't shift the others between tasks.
function _task_units(units::Vector{Unit}, i::Int, n::Int)
    num = [u.index > 0 ? u.index : j for (j, u) in enumerate(units)]
    N = maximum(num; init = 0)
    lo, hi = fld((i - 1) * N, n) + 1, fld(i * N, n)
    return units[lo .<= num .<= hi]
end

# A unit flag the stage doesn't take is a mistake in the command line: a usage error, reported before the
# configuration is read (`main` checks it first too).
function check_unit_flag(stage::Stage, unit)
    unit === nothing && return nothing
    flag, value = unit
    if flag === :task
        stage.tasks || throw(UsageError("$(stage.name) takes no --task" * (stage.unit === :run ? ": it is one unit" : "; it takes --$(stage.unit)")))
        _task(value)
    else
        flag === stage.unit || throw(UsageError("$(stage.name) takes " * (stage.unit === :run ? "no unit flag" : "--$(stage.unit)") * ", not --$flag"))
    end
    return nothing
end

# Units by name for a message: all of up to 10, else the first 5 and how many more.
_names(units) = length(units) <= 10 ? join((u.name for u in units), ", ") : join((u.name for u in units[1:5]), ", ") * ", and $(length(units) - 5) more"

# `--task i/n`: task `i` of `n`, from 1.
function _task(value::AbstractString)
    m = match(r"^(\d+)/(\d+)$", value)
    m === nothing && throw(UsageError("--task takes i/n, task i of n tasks (2/8, say), not $(repr(value))"))
    i, n = parse(Int, m[1]), parse(Int, m[2])
    1 <= i <= n || throw(UsageError("--task $value: i must be from 1 to n"))
    return i, n
end

_iso(t::Dates.DateTime) = Dates.format(t, "yyyy-mm-ddTHH:MM:SS.sss") * "Z"

function _record(ctx::Context, u::Unit, inputs, started, seconds, warnings)
    rec = Dict{String, Any}("stage" => ctx.stage.name, "unit" => u.name, "status" => "finished",
                            "crowdphot" => string(pkgversion(CrowdPhot)), "crowdphot_cli" => string(pkgversion(@__MODULE__)),
                            "julia" => string(VERSION), "host" => gethostname(), "started" => _iso(started), "seconds" => seconds,
                            "threads" => Dict{String, Any}("default" => Threads.nthreads(:default), "interactive" => Threads.nthreads(:interactive)),
                            "options" => ctx.options, "inputs" => inputs, "warnings" => warnings)
    d = device!(ctx)
    d === nothing || (rec["backend"] = device_record(d))
    # how each image the unit read was made (a Roman file's sdf_software_version, calibration_software_version and
    # crds_context), as its index recorded it when the unit's inputs were hashed
    prov = Dict{String, Any}()
    for k in keys(inputs)
        startswith(k, "image ") || continue
        p = image_provenance(ctx.run_dir, k[7:end])
        isempty(p) || (prov[k[7:end]] = p)
    end
    isempty(prov) || (rec["image_provenance"] = prov)
    return rec
end

"""
    run_stage(stage, cfg; unit = nothing, mode = :default, claim_interval = CLAIM_INTERVAL) -> Int

Run `stage`'s units under configuration `cfg`, or with `unit = (flag, value)` only the one it picks, and return the
exit code (1 if a unit failed).  Finished units are skipped; finished units that are stale are an error before any
work (`mode = :default`), redone (`:rerun`: the old output is replaced only once the new one is finished) or kept with
a warning (`:keep`).
"""
function run_stage(stage::Stage, cfg::Config; unit = nothing, mode::Symbol = :default, claim_interval::Real = CLAIM_INTERVAL)
    mode in (:default, :rerun, :keep) || throw(ArgumentError("mode must be :default, :rerun or :keep"))
    check_unit_flag(stage, unit)
    stage.parallel && check_interactive()
    rd = run_dir(cfg)
    setup = RecordingLogger(current_logger())       # warnings before any unit starts belong to every unit's record
    ctx = with_logger(setup) do
        backend = precision = nothing
        if stage.fits
            backend = stage_setting(cfg, stage.table, "backend", Union{String, Vector{String}})
            precision = stage_setting(cfg, stage.table, "precision", String)
            check_backend(backend, precision)
        end
        settings, options = stage.settings(cfg)
        options = Dict{String, Any}(options)
        stage.fits && (options["precision"] = precision)
        stage.backend_is_option && (options["backend"] = backend isa String ? [backend] : backend)
        Context(cfg, stage, rd, settings, options, backend, precision, nothing)
    end
    units = stage.units(ctx)
    if unit !== nothing
        flag, value = unit
        if flag === :task
            i, n = _task(value)
            units = _task_units(units, i, n)
            @info "$(stage.name): task $i of $n, $(length(units)) of its units"
        else
            units = [_select(units, value, flag)]
        end
    end
    # tell finished, stale and missing apart before any work
    todo = Unit[]
    stale = Tuple{Unit, Vector{String}}[]
    fresh = Unit[]
    # a crash during a replacement: put the finished output back first, so it is classified like any other
    _recover_all!(stage, units, claim_interval)
    for u in units
        rec = finished_record(u.output)
        if rec === nothing
            push!(todo, u)
            continue
        end
        changes = unit_changes(rec, ctx.options, stage.inputs(ctx, u))
        isempty(changes) ? push!(fresh, u) : push!(stale, (u, changes))
    end
    describe((u, ch)) = "$(stage.name) $(u.name): " * join(ch, "; ")
    if !isempty(stale)
        mode === :default && cli_error("$(length(stale)) finished unit$(length(stale) > 1 ? "s are" : " is") stale; rerun with --rerun-stale to redo, " *
                                       "or --keep-stale to keep:\n  " * join(describe.(stale), "\n  "))
        if mode === :rerun
            append!(todo, first.(stale))
        else
            # asked for, so information, once: the units, and what changed (one edit usually changes them all alike)
            @info "$(stage.name): $(length(stale)) stale unit$(length(stale) > 1 ? "s" : "") kept, as --keep-stale asks: $(_names(first.(stale))); " *
                  "changed: $(join(unique(Iterators.flatten(last.(stale))), "; "))"
        end
    end
    isempty(fresh) || @info "$(stage.name): $(length(fresh)) already finished, skipped: $(_names(fresh))"
    counts = Dict(:finished => 0, :failed => 0, :elsewhere => 0, :skipped => 0)
    deferred = Tuple{Unit, ClaimSeen}[]
    for u in todo
        r = run_unit(ctx, u, setup; mode, claim_interval)
        r isa ClaimSeen || (counts[r] += 1; continue)
        push!(deferred, (u, r))
        # said now, since the check comes only after the other units, possibly hours later (#90)
        @info "$(stage.name) $(u.name): claimed by $(_holder(r)); checked after this run's other units, to tell whether that process is still working"
    end
    # claims held by others: wait one interval (the longest of theirs) for all of them at once, then judge each
    if !isempty(deferred)
        wait_s = maximum(seen_interval(c, claim_interval) for (_, c) in deferred)
        @info "$(length(deferred)) unit$(length(deferred) > 1 ? "s are" : " is") claimed by another process; checking again in $(round(Int, wait_s)) s"
        sleep(wait_s)
        for (u, seen) in deferred
            j = judge_claim(seen)
            if j === :alive
                counts[:elsewhere] += 1
                continue
            end
            j === :dead && @warn "$(stage.name) $(u.name): the unit that claimed it ($(_holder(seen))) stopped; taking it over"
            r = run_unit(ctx, u, setup; mode, claim_interval)
            counts[r isa ClaimSeen ? :elsewhere : r] += 1
        end
    end
    parts = ["$(counts[:finished]) finished"]
    length(fresh) + counts[:skipped] > 0 && push!(parts, "$(length(fresh) + counts[:skipped]) already finished")
    (mode === :keep && !isempty(stale)) && push!(parts, "$(length(stale)) stale kept")
    counts[:elsewhere] > 0 && push!(parts, "$(counts[:elsewhere]) running elsewhere")
    counts[:failed] > 0 && push!(parts, "$(counts[:failed]) failed")
    if stage.unit !== :run && unit === nothing
        o = orphans(stage.unit_dir(ctx), stage.units(ctx))
        isempty(o) || push!(parts, "$(length(o)) orphaned output$(length(o) > 1 ? "s" : "") ($(Base.format_bytes(sum(last, o)))) kept: no unit of the run uses them")
    end
    @info "$(stage.name): " * join(parts, ", ")
    return counts[:failed] > 0 ? 1 : 0
end

"The bytes of the files under `path`."
du(path::AbstractString) = isfile(path) ? filesize(path) : sum((filesize(joinpath(r, f)) for (r, _, fs) in walkdir(path) for f in fs); init = 0)

"""
    orphans(dir, units) -> Vector{Tuple{String, Int}}

The outputs in `dir` (where a stage's unit outputs are) that none of the run's `units` is any more, with their size
in bytes: an image since removed from the list, a tile whose identity changed.  They are never removed automatically
(docs: "Orphaned outputs").  The run's bookkeeping beside the outputs (working folders, markers) is not an output.
"""
function orphans(dir::AbstractString, units::AbstractVector{Unit})
    isdir(dir) || return Tuple{String, Int}[]
    current = Set(_strip.(u.output for u in units))
    found = Tuple{String, Int}[]
    for n in readdir(dir)
        p = joinpath(dir, n)
        (startswith(n, ".") || reserved_name(n) || !isdir(p) || p in current) && continue
        push!(found, (p, du(p)))
    end
    return found
end

# Whether a crash interrupted a replacement of `u`'s output: a finished output moved aside, none in its place.
function _needs_recovery(u::Unit)
    o = _strip(u.output)
    finished_record(o) === nothing || return false
    return isdir(dirname(o)) && any(n -> _is_work(joinpath(dirname(o), n), o, "old"), readdir(dirname(o)))
end

function _recover_claimed!(u::Unit, claim_interval)
    c = try_claim(u.output, temp_dir(u.output); interval = claim_interval)
    c isa Claim || return c
    try
        recover_swap!(u.output)
    finally
        release!(c)
    end
    return nothing
end

# Recover the replacements a crash interrupted, before any unit is classified, so that a stale output it hid is an
# error before any work.  A parallel stage's are recovered under each unit's claim; a claim found is waited on one
# interval (all at once): a dead unit's is taken over, a live one's left to it (it recovers the output itself).
function _recover_all!(stage::Stage, units, claim_interval)
    pending = filter(_needs_recovery, units)
    isempty(pending) && return
    stage.parallel || return foreach(u -> recover_swap!(u.output), pending)
    seen = Tuple{Unit, ClaimSeen}[]
    for u in pending
        c = _recover_claimed!(u, claim_interval)
        c isa ClaimSeen && push!(seen, (u, c))
    end
    isempty(seen) && return
    sleep(maximum(seen_interval(c, claim_interval) for (_, c) in seen))
    for (u, c) in seen
        judge_claim(c) === :alive || _recover_claimed!(u, claim_interval)
    end
    return
end

"The backend not being available here: the whole command stops (every unit would fail the same way)."
struct BackendUnavailable <: Exception
    msg::String
end
Base.showerror(io::IO, e::BackendUnavailable) = print(io, e.msg)

# The device, resolved when the first unit that computes needs it (so a run with nothing to compute loads no GPU
# package, nor needs one), with PoCL's cache pointed into the run before any kernel; its warnings are the setup's.
function _ensure_device!(ctx::Context, setup::RecordingLogger)
    ctx.stage.fits || return nothing
    ctx.device === nothing || return ctx.device
    with_logger(setup) do
        use_run_cache!(ctx.run_dir)
        try
            device!(ctx)
        catch err
            err isa CLIError || rethrow()
            throw(BackendUnavailable(err.msg))
        end
    end
end

_holder(seen::ClaimSeen) = seen.info === nothing ? "unknown" : "host $(get(seen.info, "host", "?")), process $(get(seen.info, "pid", "?")), started $(get(seen.info, "started", "?"))"

"""
Run one unit: claim it (a parallel stage), build it in its temporary folder, record it and move it into place.
Returns `:finished`, `:skipped` (finished, by another unit meanwhile), `:failed`, or the `ClaimSeen` of a claim
another unit holds.
"""
function run_unit(ctx::Context, u::Unit, setup::RecordingLogger; mode::Symbol = :default, claim_interval::Real = CLAIM_INTERVAL)
    stage = ctx.stage
    tmp = temp_dir(u.output)
    claim = nothing
    if stage.parallel
        c = try_claim(u.output, tmp; interval = claim_interval)
        c isa ClaimSeen && return c
        claim = c
    end
    current(rec) = isempty(unit_changes(rec, ctx.options, stage.inputs(ctx, u)))
    try
        # now that no other unit works on it (claimed): clear what earlier attempts left (their temporary folders, a
        # `.failed` file); a finished output current is done; a stale one, as the mode says
        claim === nothing || (recover_swap!(u.output); clear_attempts!(u.output))
        if (rec = finished_record(u.output)) !== nothing
            changes = unit_changes(rec, ctx.options, stage.inputs(ctx, u))
            isempty(changes) && (@info("$(stage.name) $(u.name): finished meanwhile by another process, skipped"); return :skipped)
            describe = "$(stage.name) $(u.name): " * join(changes, "; ")
            mode === :keep && (@info("$(stage.name) $(u.name): finished meanwhile by another process, with other settings; kept, as --keep-stale asks: " *
                                     join(changes, "; ")); return :skipped)
            mode === :default && (@error("finished meanwhile by another unit, with other settings (--rerun-stale to redo, --keep-stale to keep): " * describe); return :failed)
        end
        _ensure_device!(ctx, setup)
        mkpath(dirname(_strip(u.output)))
        mkdir(tmp)
        logger = RecordingLogger(current_logger())
        started = Dates.now(Dates.UTC)
        t0 = time()
        record = with_logger(logger) do
            inputs = stage.inputs(ctx, u)
            added = Base.invokelatest(stage.run, ctx, u, tmp)
            merge!(_record(ctx, u, inputs, started, round(time() - t0; digits = 3), vcat(setup.warnings, logger.warnings)), something(added, Dict{String, Any}()))
        end
        write_record(tmp, record)
        on_stale = mode === :rerun ? :replace : mode === :keep ? :keep : :fail
        installed = install!(tmp, u.output; current, on_stale)
        # a stage without claims cleared no earlier failure when it started: its finished output now has none
        installed && rm(failed_file(u.output); force = true)
        installed && try
            Base.invokelatest(stage.after, ctx, u)
        catch err
            err isa InterruptException && rethrow()
            @warn "$(stage.name) $(u.name): finished, but what follows its output failed: $(sprint(showerror, err))"
        end
        installed || @info "$(stage.name) $(u.name): finished meanwhile by another process; this run's output is discarded"
        return installed ? :finished : :skipped
    catch err
        bt = catch_backtrace()
        rm(tmp; recursive = true, force = true)
        # an interrupt, or a backend the run can't use, stops the run rather than failing this unit
        err isa Union{InterruptException, BackendUnavailable} && rethrow()
        write_failed(u.output, err, bt)
        if err isa Union{CLIError, ArgumentError}
            @error "$(stage.name) $(u.name) failed: $(sprint(showerror, err))"
        else
            @error "$(stage.name) $(u.name) failed" exception = (err, bt)
        end
        return :failed
    finally
        claim === nothing || release!(claim)
    end
end
