# The dispatcher: `crowdphot <command> ...` in, an exit code out.  `main` is what the app runs and the tests call.

function usage()
    built = sort!(collect(keys(STAGES)))
    return """
    usage: crowdphot <stage> <config.toml> [--image k | --cell c | --task i/n] [--rerun-stale | --keep-stale]
           crowdphot check <config.toml>        read a configuration and report every problem in it
           crowdphot backends [<config.toml>]   what this machine offers, and what the configuration's backends resolve to
           crowdphot --version

    stages: $(isempty(built) ? "(none built yet)" : join(built, ", "))
    """
end

const UNIT_FLAGS = ("--image" => :image, "--cell" => :cell, "--task" => :task)

"The parsed command line: the command, its positional arguments, the unit flag, and the stale mode."
function parse_args(args::Vector{String})
    commands = union(keys(STAGES), ("check", "backends"))
    cmd = nothing
    rest = args
    for n in (2, 1)          # the longest command first: `photometry image`
        if length(args) >= n && join(args[1:n], ' ') in commands
            cmd, rest = join(args[1:n], ' '), args[(n + 1):end]
            break
        end
    end
    cmd === nothing && throw(UsageError("unknown command $(repr(isempty(args) ? "" : args[1]))"))
    positional = String[]
    unit = nothing
    mode = :default
    i = 1
    while i <= length(rest)
        a = rest[i]
        name, value = occursin('=', a) && startswith(a, "--") ? split(a, '='; limit = 2) : (a, nothing)
        k = findfirst(p -> first(p) == name, UNIT_FLAGS)
        if k !== nothing
            unit === nothing || throw(UsageError("one unit flag at most"))
            if value === nothing
                i < length(rest) || throw(UsageError("$name needs a value"))
                value = rest[i += 1]
            end
            unit = (last(UNIT_FLAGS[k]), String(value))
        elseif a in ("--rerun-stale", "--keep-stale")
            mode === :default || throw(UsageError("--rerun-stale and --keep-stale are each other's opposite: give one"))
            mode = a == "--rerun-stale" ? :rerun : :keep
        elseif startswith(a, "-")
            throw(UsageError("unknown option $(repr(a))"))
        else
            push!(positional, a)
        end
        i += 1
    end
    return (; cmd, positional, unit, mode)
end

function dispatch(args::Vector{String})
    if isempty(args) || any(in(("-h", "--help")), args)
        print(usage())
        return 0
    end
    if args == ["--version"]
        println("crowdphot $(pkgversion(@__MODULE__)) (CrowdPhot $(pkgversion(CrowdPhot)), Julia $VERSION)")
        return 0
    end
    a = parse_args(args)
    if a.cmd in ("check", "backends")
        (a.unit === nothing && a.mode === :default) || throw(UsageError("$(a.cmd) takes no unit or stale flags"))
        if a.cmd == "check"
            length(a.positional) == 1 || throw(UsageError("check takes one configuration file"))
            return check(only(a.positional))
        end
        length(a.positional) <= 1 || throw(UsageError("backends takes at most one configuration file"))
        return backends(isempty(a.positional) ? nothing : only(a.positional))
    end
    length(a.positional) == 1 || throw(UsageError("$(a.cmd) takes one configuration file"))
    check_unit_flag(STAGES[a.cmd], a.unit)
    return run_stage(STAGES[a.cmd], load_config(only(a.positional)); a.unit, a.mode)
end

"""
    main(args) -> Int

Run the command line `crowdphot args...` and return its exit code: 0 on success, 1 if something failed, 2 for a
mistake in the command line itself.  A problem with what the user gave is one line, `crowdphot: error: ...`; an error
of CrowdPhot's own is shown with its stack trace (always, with `CROWDPHOT_DEBUG=1`).  BLAS runs on one thread, for the
whole process: the stages parallelize over their own units with Julia's threads, and BLAS's threads would contend with
them (docs/src/cli/index.md, "Threads").  `register`'s one large factorization, which runs alone in its process, gets
Julia's default-pool thread count (`-t N`) instead (`STARTUP_BLAS_THREADS`), or BLAS's starting count when
`OPENBLAS_NUM_THREADS`, `GOTO_NUM_THREADS` or `OMP_NUM_THREADS` sets it: left to itself, Julia starts BLAS on half the
CPUs, off Apple silicon.
"""
function main(args::Vector{String})
    blas_env = any(k -> haskey(ENV, k), ("OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "OMP_NUM_THREADS"))
    STARTUP_BLAS_THREADS[] = blas_env ? BLAS.get_num_threads() : Threads.nthreads(:default)
    BLAS.set_num_threads(1)
    with_logger(console_logger()) do
        try
            return dispatch(args)
        catch err
            debug = get(ENV, "CROWDPHOT_DEBUG", "") in ("1", "true")
            if err isa UsageError
                println(stderr, "crowdphot: ", err.msg, "\n\n", usage())
                return 2
            elseif err isa InterruptException
                println(stderr, "crowdphot: interrupted")
                return 130
            elseif err isa Union{CLIError, ArgumentError, BackendUnavailable} && !debug
                println(stderr, "crowdphot: error: ", sprint(showerror, err))
                return 1
            end
            println(stderr, "crowdphot: internal error (please report it):")
            showerror(stderr, err, catch_backtrace())
            println(stderr)
            return 1
        finally
            release_all()
        end
    end
end
