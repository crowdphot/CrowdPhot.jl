# The configuration: one TOML file with every option of a run (docs/src/cli/index.md, "Configuration").  Each
# command reads the tables it uses; the top level is checked by every command, so a misspelled table is caught
# whatever is run.

"A run's configuration: the file, the folder its relative paths are taken from, and its parsed tables."
struct Config
    file::String
    root::String
    data::Dict{String, Any}
end

const RUN_KEYS = ("run_dir", "backend", "precision", "fit_proper_motions")
const RUN_TABLES = ("images", "astrometry", "loop", "fit", "detection")
# every stage's table, built or not, so that every command knows them all
const STAGE_TABLES = ["query", "photometry.image", "register", "plan", "photometry.joint", "merge"]

"""
    load_config(path) -> Config

Parse the configuration file `path` and check its top level: each key is a run-wide setting or table, or a
stage's table.  Relative paths in the file are relative to the file's folder.
"""
function load_config(path::AbstractString)
    isfile(path) || cli_error("configuration $(repr(path)) not found")
    file = abspath(path)
    data = try
        TOML.parsefile(file)
    catch err
        err isa TOML.ParserError || rethrow()
        cli_error("$file is not valid TOML: $(sprint(showerror, err))")
    end
    cfg = Config(file, dirname(file), data)
    check_top_level(cfg)
    return cfg
end

"""
    command(cfg, cmd) -> String

The command line that runs `cmd` (`"query"`, say) on this configuration, `crowdphot <cmd> <file>`, for a message that
tells the user what to run: the file as the current folder reaches it, quoted for a POSIX shell where it needs it, or
its absolute path when no relative path reaches it (another drive).
"""
function command(cfg::Config, cmd::AbstractString)
    p = try
        # the folders resolved (pwd's is, and the configuration's may go through a link), the file's name kept: a
        # configuration that is itself a link reads its paths from the link's folder, so the command must name the link
        relpath(joinpath(realpath(dirname(cfg.file)), basename(cfg.file)), realpath(pwd()))
    catch err
        err isa Union{ArgumentError, Base.IOError} || rethrow()
        cfg.file
    end
    return "crowdphot $cmd " * Base.shell_escape(p)
end

"`p` from the configuration as an absolute path: relative paths are relative to the configuration's folder."
resolve_path(cfg::Config, p::AbstractString) = (q = expanduser(p); normpath(isabspath(q) ? q : joinpath(cfg.root, q)))

"A key as the docs write it: `run_dir` at the top level, `[images].list` in a table."
keyname(table::AbstractString, key::AbstractString) = isempty(table) ? String(key) : "[$table].$key"

function check_top_level(cfg::Config)
    stages = union(STAGE_TABLES, (s.table for s in values(STAGES)))
    roots = unique(first.(split.(stages, '.')))
    valid = join(sort!(collect(union(RUN_KEYS, RUN_TABLES, roots))), ", ")
    for (k, v) in cfg.data
        if k in RUN_KEYS
            v isa AbstractDict && cli_error("$k is a setting, not a table")
        elseif k in RUN_TABLES || k in roots
            v isa AbstractDict || cli_error("[$k] must be a table, not $(repr(v))")
            (k in RUN_TABLES || k in stages) && continue
            # a folder of stages (`photometry`): only its stages' tables
            subs = unique(split(s, '.')[2] for s in stages if startswith(s, k * "."))
            for j in keys(v)
                j in subs || cli_error("unknown table [$k.$j]; valid: $(join("[$k." .* sort(subs) .* "]", ", "))")
            end
        else
            cli_error("unknown key $(repr(k)) at the top level of $(cfg.file); valid: $valid")
        end
    end
    return nothing
end

"The table at the dotted `path` (`\"photometry.image.loop\"`), or `nothing` if the file has none."
function subtable(cfg::Config, path::AbstractString)
    t = cfg.data
    parts = split(path, '.')
    for i in eachindex(parts)
        haskey(t, parts[i]) || return nothing
        t = t[parts[i]]
        t isa AbstractDict || cli_error("[$(join(parts[1:i], '.'))] must be a table, not $(repr(t))")
    end
    return t
end

"Unknown keys of table `t` (at `table`) are an error naming them."
function check_keys(t, table::AbstractString, valid)
    t === nothing && return nothing
    bad = sort!([k for k in keys(t) if k ∉ valid])
    isempty(bad) || cli_error("unknown key$(length(bad) > 1 ? "s" : "") $(join(keyname.(table, bad), ", ")); valid: $(join(sort(collect(valid)), ", "))")
    return nothing
end

_kind(::Type{String}) = "a string"
_kind(::Type{Bool}) = "true or false"
_kind(::Type{Int}) = "an integer"
_kind(::Type{Float64}) = "a number"
_kind(::Type{Vector{String}}) = "an array of strings"
_kind(::Type{Union{String, Vector{String}}}) = "a string or an array of strings"
_kind(::Type{Union{String, Int}}) = "an HDU's name or number (from 1), or a file's path"

_as(::Type{String}, v) = v isa String ? v : nothing
_as(::Type{Bool}, v) = v isa Bool ? v : nothing
_as(::Type{Int}, v) = v isa Integer && !(v isa Bool) ? Int(v) : nothing
_as(::Type{Float64}, v) = v isa Real && !(v isa Bool) ? Float64(v) : nothing
_as(::Type{Vector{String}}, v) = v isa AbstractVector && all(x -> x isa String, v) ? String.(v) : nothing
_as(::Type{Union{String, Vector{String}}}, v) = v isa String ? v : _as(Vector{String}, v)
_as(::Type{Union{String, Int}}, v) = v isa String ? v : v isa Integer && !(v isa Bool) && v >= 1 ? Int(v) : nothing

"""
    setting(t, table, key, T; default = nothing, required = false)

The value of `key` in table `t` (named `table` in messages; `t` may be `nothing`) as a `T`: `default` when it is
missing, unless `required`, which makes a missing key an error.  A value of the wrong type is an error naming the key.
"""
function setting(t, table::AbstractString, key::AbstractString, ::Type{T}; default = nothing, required::Bool = false) where {T}
    if t === nothing || !haskey(t, key)
        required && cli_error("$(keyname(table, key)) is required")
        return default
    end
    v = _as(T, t[key])
    v === nothing && cli_error("$(keyname(table, key)) must be $(_kind(T)), not $(repr(t[key]))")
    return v
end

"The run folder, `run_dir` (required by every stage)."
run_dir(cfg::Config) = resolve_path(cfg, setting(cfg.data, "", "run_dir", String; required = true))

"""
    stage_setting(cfg, stage_table, key, T)

A run-wide setting a stage may set its own (`backend`, `precision`): the stage table's value, else the top
level's.  It is required one way or the other.
"""
function stage_setting(cfg::Config, stage_table::AbstractString, key::AbstractString, ::Type{T}) where {T}
    v = setting(subtable(cfg, stage_table), stage_table, key, T)
    v === nothing || return v
    haskey(cfg.data, key) || cli_error("$key is required (at the top level, or for this stage as $(keyname(stage_table, key)))")
    return setting(cfg.data, "", key, T)
end

"""
    check_conflicts(t, table, groups)

Each group in `groups` lists keys of table `t` that make the same choice in different ways: setting more than one of
them is an error naming them, since which was meant can't be told.
"""
function check_conflicts(t, table::AbstractString, groups)
    t === nothing && return nothing
    for g in groups
        set = [k for k in g if haskey(t, k)]
        length(set) > 1 && cli_error("$(join(keyname.(table, set), " and ")) make the same choice: set one of them")
    end
    return nothing
end

"""
    name_list(cfg, value, where) -> Vector{String}

A list of names given as an array, or as the path of a text file with one name per line (blank lines and
everything after a `#` ignored): the names sorted and without repeats, as a record holds them, so that reordering
or commenting the file changes nothing.
"""
function name_list(cfg::Config, value, where::AbstractString)
    names = if value isa AbstractVector
        String[strip(x) for x in value]
    else
        file = resolve_path(cfg, value)
        isfile(file) || cli_error("$where: the file $(repr(file)) is not found")
        String[strip(first(split(l, '#'; limit = 2))) for l in eachline(file)]
    end
    return sort!(unique!(filter!(!isempty, names)))
end

# ---- the fitting options ----

# The tables of fitting options every fitting stage starts from, and the option type each mirrors.  `[loop]` is
# `JointLoopOptions` without its `fit`, `detection` and `psf_refine`, which have tables of their own.
const FIT_TABLES = ("loop" => JointLoopOptions, "fit" => JointFitOptions, "detection" => JointDetectionOptions)
const LOOP_ELSEWHERE = ("fit" => "[fit]", "detection" => "[detection]", "psf_refine" => "the stage's [<stage>.psf.refine] table")

# The keys of each table that are tables of options (merged key by key across tables), as opposed to options whose
# value is a table (`band_weights`, an estimator with parameters), which a stage's table replaces whole.
const NESTED_OPTIONS = Dict(name => option_subtables(T) for (name, T) in FIT_TABLES)

"""
A key that has no effect in some mode: written in `table` (or a stage's override of it), it gives a warning
naming why, and it is left out of the recorded options whenever `ignored(options)`, so that changing it never
makes a unit stale.
"""
struct IgnoredKey
    table::String
    key::String
    ignored::Function
    why::String
end
# From JointDetectionOptions's docstring and its banks (`_bank` in detect.jl): `kernel_rad` sets the matched filter's box and
# nothing else; the matched filter's aperture is that box (not `aperture_rad_fwhm`), and it computes no χ², which is
# all `chi2_rad_fwhm` and `model_error` enter.
const _MF = "[detection].method is \"matched_filter\""
const IGNORED_KEYS = [
    IgnoredKey("detection", "kernel_rad", o -> o.detection.method !== :matched_filter, "it is the matched filter's, and [detection].method is not \"matched_filter\""),
    IgnoredKey("detection", "aperture_rad_fwhm", o -> o.detection.method === :matched_filter, "$_MF, whose aperture is its box (kernel_rad)"),
    IgnoredKey("detection", "chi2_rad_fwhm", o -> o.detection.method === :matched_filter, "$_MF, which computes no χ²"),
    IgnoredKey("detection", "model_error", o -> o.detection.method === :matched_filter, "$_MF, which computes no χ²"),
]

# t2's keys over t1's, recursing into the nested option tables `nested` (dotted paths relative to here).
function _merge_options(t1, t2, nested, prefix = "")
    out = Dict{String, Any}(t1 === nothing ? () : t1)
    t2 === nothing && return out
    for (k, v) in t2
        p = isempty(prefix) ? k : "$prefix.$k"
        out[k] = p in nested && v isa AbstractDict && get(out, k, nothing) isa AbstractDict ? _merge_options(out[k], v, nested, p) : v
    end
    return out
end

# Read table `t` (named `table`) as option type T, so that a bad key or value is reported in the table that has it:
# the reader names the key after the table (`option [loop].x: ...`), and an option type's own check (JointDetectionOptions's
# `method`, say) is given the table here.
function _read_options(::Type{T}, t, table::AbstractString) where {T}
    try
        return read_options(T, t; prefix = "[$table].")
    catch err
        err isa ArgumentError || rethrow()
        (startswith(err.msg, "option [") || startswith(err.msg, "unknown option")) && cli_error(err.msg)
        cli_error("[$table]: $(err.msg)")
    end
end

"""
    fitting_options(cfg, stage_table; psf_refine = false) -> (options, record)

The fitting options of the stage whose table is `stage_table` (`""`: the run-wide ones alone): the `JointLoopOptions` from the option types'
defaults, then the top-level `[loop]`, `[fit]` and `[detection]`, then the stage's own `[<stage>.loop]`, ... over
single keys.  With `psf_refine`, the stage's `[<stage>.psf.refine]` table turns PSF refinement on: `PSFRefineOptions`'
keys but `band_limit` (the PSF's cutoff is `[<stage>.psf].band_limit`), and `band_prior`, which the stage reads to apply
that cutoff (its `band_limit` per image).  `record` is the options as the stage records them: every one, defaults
included, by table (`loop`, `fit`, `detection`, and `<stage>.psf.refine`, `"nothing"` when off, with `band_prior`),
without the keys the chosen mode ignores (each of which, if written in the file, gives a warning).
"""
function fitting_options(cfg::Config, stage_table::AbstractString; psf_refine::Bool = false)
    merged = Dict{String, Any}()
    written = Dict{String, Vector{String}}()      # table name => the tables of the file that set it
    for (name, T) in FIT_TABLES
        top = subtable(cfg, name)
        over = isempty(stage_table) ? nothing : subtable(cfg, "$stage_table.$name")
        for (t, tname) in ((top, name), (over, "$stage_table.$name"))
            t === nothing && continue
            if name == "loop"
                for (k, where) in LOOP_ELSEWHERE
                    haskey(t, k) && cli_error("$(keyname(tname, k)): set these options in $where")
                end
            end
            check_keys(t, tname, [string(f) for f in fieldnames(T) if !(name == "loop" && string(f) in first.(LOOP_ELSEWHERE))])
            _read_options(T, t, tname)
            push!(get!(written, name, String[]), tname)
        end
        merged[name] = _merge_options(top, over, get(NESTED_OPTIONS, name, String[]))
    end
    full = merged["loop"]
    full["fit"] = merged["fit"]
    full["detection"] = merged["detection"]
    band_prior = false
    if psf_refine
        subtable(cfg, "$stage_table.psf_refine") === nothing || cli_error("[$stage_table.psf_refine] is now [$stage_table.psf.refine]")
        tn = "$stage_table.psf.refine"
        pr = subtable(cfg, tn)
        if pr !== nothing
            haskey(pr, "band_limit") && cli_error("$(keyname(tn, "band_limit")): the PSF's cutoff is [$stage_table.psf].band_limit; band_prior = true applies it in this refinement")
            check_keys(pr, tn, (string.(fieldnames(PSFRefineOptions))..., "band_prior"))
            band_prior = setting(pr, tn, "band_prior", Bool; default = false)
            pr = Dict{String, Any}(k => v for (k, v) in pr if k != "band_prior")
            _read_options(PSFRefineOptions, pr, tn)
        end
        full["psf_refine"] = pr === nothing ? "nothing" : pr
    end
    options = _read_options(JointLoopOptions, full, "loop")
    # the fitter's own checks of its options (an `accept` or a PSF refinement `gauge` it doesn't know), before any work
    try
        check_options(options)
    catch err
        err isa ArgumentError || rethrow()
        cli_error("the fitting options$(isempty(stage_table) ? "" : " of [$stage_table]"): $(err.msg)")
    end
    rec = options_table(options)
    record = Dict{String, Any}("loop" => Dict{String, Any}(k => v for (k, v) in rec if k ∉ ("fit", "detection", "psf_refine")),
                               "fit" => rec["fit"], "detection" => rec["detection"])
    if psf_refine
        r = rec["psf_refine"]
        record["$stage_table.psf.refine"] = r isa AbstractDict ? merge(Dict{String, Any}(r), Dict{String, Any}("band_prior" => band_prior)) : r
    end
    for r in IGNORED_KEYS
        r.ignored(options) || continue
        delete!(record[r.table], r.key)
        for tname in get(written, r.table, String[])
            haskey(subtable(cfg, tname), r.key) && @warn "$(keyname(tname, r.key)) has no effect: $(r.why)"
        end
    end
    return options, record
end
