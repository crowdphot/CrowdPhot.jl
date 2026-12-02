# A unit's output (docs/src/cli/index.md, "Rules every output follows").  A unit builds its output in a temporary
# folder of its own beside the final one, writes `record.toml` last, listing every file with its size and content
# hash, and moves the folder into place.  Being finished is judged by content alone, so it depends on no filesystem
# feature: Julia's `mv` copies where it can't rename, and an interrupted copy fails the check.

"The version of the record format: a record of another version is refused."
const RECORD_VERSION = 1
const RECORD = "record.toml"

_strip(p) = rstrip(p, ['/', '\\'])

# The run's bookkeeping beside an output: its working folders (the temporary folder a unit builds it in, `.tmp-`; an
# output moved aside while its replacement moves in, `.old-`), each the output's name, the kind and 8 random letters or
# digits, and its markers (`.running`, `.failed`).  No image may be named in these forms (`reserved_name`), so none of
# them is another output.
_work_dir(output, kind) = _strip(output) * "." * kind * "-" * randstring(8)
_is_work(path, output, kind) =
    (p = _strip(output) * "." * kind * "-"; q = _strip(path); startswith(q, p) && occursin(r"^[A-Za-z0-9]{8}$", SubString(q, ncodeunits(p) + 1)))

"""
Whether the name `n` has the form of the run's bookkeeping (`<x>.running`, `<x>.failed`, `<x>.tmp-` or `<x>.old-` and 8
letters or digits), which an image's name can't have.  In any case, since filesystems that ignore case (macOS's and
Windows' defaults) would make `x.FAILED` the same file as `x.failed`.
"""
reserved_name(n::AbstractString) = occursin(r"\.(running|failed|(tmp|old)-[a-z0-9]{8})$"i, n)

"The temporary folder a unit builds `output` in: beside it, so the move is a rename where possible."
temp_dir(output::AbstractString) = _work_dir(output, "tmp")

"Whether `dir` is one of `output`'s temporary folders, the only kind a takeover or a new attempt deletes."
is_temp_dir(dir::AbstractString, output::AbstractString) = _is_work(dir, output, "tmp")

"The file beside `output` that describes its latest attempt, when that attempt failed with an error."
failed_file(output::AbstractString) = _strip(output) * ".failed"

"""
    clear_attempts!(output)

Delete what earlier attempts at `output` left: every temporary folder of it (a killed unit leaves its own, and so does
one interrupted after its exit hook released its claim) and its `.failed` file.  Only for an output whose claim the
caller holds: nothing else stops another process from working on it (two runs of a stage without claims, say).
"""
function clear_attempts!(output::AbstractString)
    o = _strip(output); d = dirname(o)
    isdir(d) || return nothing
    for n in readdir(d)
        p = joinpath(d, n)
        is_temp_dir(p, o) && rm(p; recursive = true, force = true)
    end
    rm(failed_file(o); force = true)
    return nothing
end

"""
    write_failed(output, err, backtrace)

Record that the attempt at `output` failed with `err`: its host, process, time, error and trace, in `output`'s
`.failed` file, written in one step so a reader never sees half of it.  Best effort: a failure to write it is a
warning, not an error, since the unit has failed already.
"""
function write_failed(output::AbstractString, err, backtrace)
    file = failed_file(output)
    info = Dict{String, Any}("host" => gethostname(), "pid" => getpid(), "time" => Dates.format(Dates.now(Dates.UTC), "yyyy-mm-ddTHH:MM:SS") * "Z",
                             "error" => sprint(showerror, err), "trace" => sprint(Base.show_backtrace, backtrace))
    try
        mkpath(dirname(file))
        tmp = file * ".tmp-" * randstring(8)
        open(io -> TOML.print(io, info; sorted = true), tmp, "w")
        Base.Filesystem.rename(tmp, file)
    catch e
        @warn "could not record the failure in $file: $(sprint(showerror, e))"
    end
    return nothing
end

# The name an output is moved aside to while its replacement is moved in.
_old_dir(output) = _work_dir(output, "old")

"""
    recover_swap!(output) -> Bool

Put back a finished output that a replacement moved aside and that a crash left there (between, or during, the two
moves of [`install!`](@ref)), when no finished output is at `output`: what is there, a replacement's partial copy,
is removed.  Returns whether it put one back.  Only for an output no live unit is working on: its caller holds the
output's claim, or the stage runs in one process.  If another process put it back first, that counts as done.
"""
function recover_swap!(output::AbstractString)
    output = _strip(output)
    isdir(dirname(output)) || return false
    finished_record(output) === nothing || return false
    for n in readdir(dirname(output))
        old = joinpath(dirname(output), n)
        _is_work(old, output, "old") || continue
        finished_record(old) === nothing && continue
        try
            ispath(output) && rm(output; recursive = true, force = true)
            mv(old, output)
        catch
            finished_record(output) === nothing && rethrow()
        end
        @warn "$output: put back the finished output a replacement had moved aside ($n) and not replaced"
        return true
    end
    return false
end

"A TOML file's table, or `nothing` if it is missing (another process may delete it at any moment) or doesn't parse."
function read_toml(file::AbstractString)
    s = try
        read(file, String)
    catch err
        err isa Union{SystemError, Base.IOError} || rethrow()
        return nothing
    end
    d = TOML.tryparse(s)
    return d isa TOML.ParserError ? nothing : d
end

"The SHA-256 of a file's bytes, in hex."
file_hash(path::AbstractString) = open(io -> bytes2hex(sha256(io)), path)

"The SHA-256 of a table in canonical form (sorted TOML), so that reformatting doesn't change it."
toml_hash(d::AbstractDict) = bytes2hex(sha256(sprint(io -> TOML.print(io, d; sorted = true))))

"A record's hash of itself: of everything in it but this hash."
record_hash(rec::AbstractDict) = toml_hash(Dict{String, Any}(k => v for (k, v) in rec if k != "record_hash"))

"Every file under `dir` but the record, as `/`-separated paths relative to `dir`, sorted."
function output_files(dir::AbstractString)
    files = String[]
    for (root, _, fs) in walkdir(dir), f in fs
        rel = join(splitpath(relpath(joinpath(root, f), dir)), '/')
        rel == RECORD || startswith(rel, ".record.toml") || push!(files, rel)
    end
    return sort!(files)
end

"""
    write_record(dir, record)

Write `dir`'s `record.toml`, last: `record`'s fields, the format version, every other file in `dir` with its size and
SHA-256 (`outputs`), and the record's hash of itself.  It is written beside its final name and renamed into place.
"""
function write_record(dir::AbstractString, record::AbstractDict)
    rec = Dict{String, Any}(record)
    rec["format_version"] = RECORD_VERSION
    rec["outputs"] = Dict{String, Any}(f => Dict{String, Any}("size" => filesize(joinpath(dir, f)), "sha256" => file_hash(joinpath(dir, f)))
                                       for f in output_files(dir))
    rec["record_hash"] = record_hash(rec)
    tmp = joinpath(dir, ".record.toml.partial")
    open(io -> TOML.print(io, rec; sorted = true), tmp, "w")
    Base.Filesystem.rename(tmp, joinpath(dir, RECORD))
    return rec
end

"""
    finished_record(output; hashes = false) -> Union{Dict, Nothing}

`output`'s record if the output is finished: its `record.toml` parses, matches its own hash, and every file it lists
exists with its recorded size (and, with `hashes`, its content hash); `nothing` if not.  A record of another format
version is an error, since this CrowdPhot can't tell whether that output is finished.
"""
function finished_record(output::AbstractString; hashes::Bool = false)
    rec = read_toml(joinpath(output, RECORD))
    rec === nothing && return nothing
    get(rec, "record_hash", nothing) == record_hash(rec) || return nothing
    v = get(rec, "format_version", nothing)
    v == RECORD_VERSION || cli_error("$(joinpath(output, RECORD)) has format version $(repr(v)); this CrowdPhot reads version $RECORD_VERSION")
    outs = get(rec, "outputs", nothing)
    outs isa AbstractDict || return nothing
    for (f, m) in outs
        p = joinpath(output, f)
        (isfile(p) && filesize(p) == m["size"]) || return nothing
        hashes && file_hash(p) != m["sha256"] && return nothing
    end
    return rec
end

"""
    read_output(output) -> Dict

The record of the finished output `output`, for a stage that reads it: every file is checked against its content
hash, and an output that is missing or doesn't match its record is an error.
"""
function read_output(output::AbstractString)
    rec = finished_record(output; hashes = true)
    rec === nothing && cli_error("$output is not a finished output (missing, unfinished, damaged or edited): run its stage again")
    return rec
end

"An input's content hash: a finished output's own hash (which covers its files' hashes), or a file's SHA-256."
input_hash(path::AbstractString) = isdir(path) ? read_output(path)["record_hash"] : file_hash(path)

"""
    install!(tmp, output; current = rec -> true, on_stale = :replace) -> Bool

Move the finished unit in `tmp` into place at `output`, returning whether it was (`false`: `tmp` was discarded).  An
output already at `output` is replaced only now that the new one is finished.  A finished one there decides: if
`current(its record)`, it is as good as this one, which is discarded (as where two units ran at once); if not (made
with other options or inputs), `on_stale` says what to do, as the stale modes do: `:replace` it (`--rerun-stale`),
`:keep` it, saying so (`--keep-stale`), or `:fail` (the default: a stale output is replaced only when asked).
"""
function install!(tmp::AbstractString, output::AbstractString; current::Function = rec -> true, on_stale::Symbol = :replace)
    output = _strip(output)
    discard() = (rm(tmp; recursive = true, force = true); false)
    # what a finished output already there decides: `nothing` to go on and replace it
    function theirs()
        rec = finished_record(output)
        (rec === nothing || on_stale === :replace && !current(rec)) && return nothing
        current(rec) && return discard()
        discard()
        on_stale === :keep && (@info("kept the output another unit finished meanwhile with other settings, as --keep-stale asks: $output"); return false)
        cli_error("$output was finished by another unit, with other settings, while this one ran: rerun with --rerun-stale to replace it, or --keep-stale to keep it")
    end
    if ispath(output)
        r = theirs()
        r === nothing || return r
        old = _old_dir(output)
        mv(output, old)
        try
            mv(tmp, output)
        catch
            # a copy that failed partway leaves an unfinished output: put the previous one back in its place
            ispath(output) && finished_record(output) === nothing && rm(output; recursive = true, force = true)
            ispath(output) ? rm(old; recursive = true, force = true) : mv(old, output)
            rethrow()
        end
        rm(old; recursive = true, force = true)
        return true
    end
    mkpath(dirname(output))
    try
        mv(tmp, output)
    catch
        ispath(output) || rethrow()
        return install!(tmp, output; current, on_stale)     # another unit moved its output into place first
    end
    return true
end
