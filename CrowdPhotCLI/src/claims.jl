# Claims (docs/src/cli/index.md, "Claimed while running"): in a stage whose units run in parallel, a unit claims each
# output with a `.running` file beside it, holding its host, process ID, start time and a counter it increments while
# it works.  A unit that finds a claim reads it, waits one interval and reads it again: a change (the counter moved)
# means a live unit, none a dead one, whose claim and temporary folder it takes over.  The file is compared as it is,
# so one a crash left empty or cut short is judged the same way.  No clocks are compared and no file metadata is read.  Claims are best effort: correctness rests on outputs being finished by
# content, never on the claim.

"Seconds a unit waits to tell a live claim from a dead one.  The holder increments its counter four times as often."
const CLAIM_INTERVAL = 60.0

claim_file(output::AbstractString) = _strip(output) * ".running"

"A claim this process holds."
mutable struct Claim
    const file::String
    const info::Dict{String, Any}       # what the file holds; info["counter"] increments
    const lock::ReentrantLock
    active::Bool
    task::Union{Nothing, Task}
end

"A claim another unit holds, as read: its file, its bytes (`nothing` if it couldn't be read), and their table (`nothing` if they don't parse)."
struct ClaimSeen
    file::String
    raw::Union{Nothing, String}
    info::Union{Nothing, Dict{String, Any}}
    output::String
end

function _read_raw(file)
    try
        return read(file, String)
    catch err
        err isa Union{SystemError, Base.IOError} || rethrow()
        return nothing
    end
end

function ClaimSeen(file::AbstractString, output::AbstractString)
    raw = _read_raw(file)
    info = raw === nothing ? nothing : TOML.tryparse(raw)
    return ClaimSeen(file, raw, info isa Dict ? info : nothing, _strip(output))
end

"The interval a claim's holder gave (to wait before judging it), or `default` if it doesn't say."
function seen_interval(seen::ClaimSeen, default::Real)
    i = seen.info === nothing ? nothing : get(seen.info, "interval", nothing)
    return i isa Real && !(i isa Bool) && i > 0 ? Float64(i) : Float64(default)
end

"""
    check_interactive(n = Threads.nthreads(:interactive))

Stop with an error unless this process has an interactive thread, which a claim's counter runs on.  Without one the
counter can stall while a unit computes, and another process would take the unit for dead and take over its claim.
"""
function check_interactive(n::Integer = Threads.nthreads(:interactive))
    n > 0 || cli_error("this stage shares its units with other processes through claims, which need Julia's interactive " *
                       "thread; start crowdphot with one, as `crowdphot -t 4,1 -- ...` (`-t 1` and `-t N,0` start none)")
    return nothing
end

# The claims this process holds, released on exit (SIGTERM and SIGINT run atexit hooks, not `finally` blocks).
const HELD = Set{Claim}()
const HELD_LOCK = ReentrantLock()
release_all() = foreach(release!, lock(() -> collect(HELD), HELD_LOCK))

read_claim(file::AbstractString) = read_toml(file)

# Replace the claim file's contents in one step, so a reader never sees half of it.
function _write_claim(file, info)
    tmp = file * ".tmp-" * randstring(8)
    open(io -> TOML.print(io, info; sorted = true), tmp, "w")
    Base.Filesystem.rename(tmp, file)
end

"""
    try_claim(output, temp; interval = CLAIM_INTERVAL) -> Union{Claim, ClaimSeen}

Claim `output` for this process, whose temporary folder for it is `temp`: create its `.running` file, only if it
doesn't exist (where the filesystem allows), and start incrementing its counter.  If another unit's claim is there,
return what it holds instead.
"""
function try_claim(output::AbstractString, temp::AbstractString; interval::Real = CLAIM_INTERVAL)
    file = claim_file(output)
    mkpath(dirname(file))
    info = Dict{String, Any}("host" => gethostname(), "pid" => getpid(), "started" => Dates.format(Dates.now(Dates.UTC), "yyyy-mm-ddTHH:MM:SS") * "Z",
                             "counter" => 0, "interval" => Float64(interval), "token" => randstring(16), "temp" => temp)
    io = try
        Base.Filesystem.open(file, Base.Filesystem.JL_O_CREAT | Base.Filesystem.JL_O_EXCL | Base.Filesystem.JL_O_WRONLY, 0o644)
    catch err
        (err isa Base.IOError && err.code == Base.UV_EEXIST) || rethrow()
        return ClaimSeen(file, output)
    end
    try
        write(io, sprint(io -> TOML.print(io, info; sorted = true)))
        close(io)
    catch
        close(io)
        rm(file; force = true)          # not left half written, to look like a claim
        rethrow()
    end
    c = Claim(file, info, ReentrantLock(), true, nothing)
    lock(() -> push!(HELD, c), HELD_LOCK)
    # on the interactive thread (Julia 1.12 starts one) so that a unit computing on the others still beats
    c.task = Threads.nthreads(:interactive) > 0 ? Threads.@spawn(:interactive, _heartbeat(c)) : Threads.@spawn(_heartbeat(c))
    return c
end

function _heartbeat(c::Claim)
    while true
        sleep(c.info["interval"] / 4)
        lock(c.lock) do
            c.active || return
            now = read_claim(c.file)
            # taken over (this unit looked dead): stop, and leave the new holder's claim alone
            if now !== nothing && get(now, "token", nothing) != c.info["token"]
                c.active = false
                return
            end
            c.info["counter"] += 1
            try
                _write_claim(c.file, c.info)
            catch err
                @debug "couldn't update the claim $(c.file)" exception = err
            end
        end
        c.active || return
    end
end

"Release a claim: stop its counter and remove its file, if it is still this unit's."
function release!(c::Claim)
    lock(c.lock) do
        if c.active
            c.active = false
            now = read_claim(c.file)
            (now === nothing || get(now, "token", nothing) == c.info["token"]) && rm(c.file; force = true)
        end
    end
    lock(() -> delete!(HELD, c), HELD_LOCK)
    return nothing
end

"""
    judge_claim(seen) -> Symbol

Whether the claim `seen`, read one interval ago, is held by a live unit (`:alive`: the file changed) or a dead one
(`:dead`: unchanged, including one a crash left empty or cut short), or is gone (`:gone`).  A dead unit's claim file
and temporary folder are deleted, so that the output can be claimed again.  A file that exists but couldn't be read
counts as live.
"""
function judge_claim(seen::ClaimSeen)
    now = _read_raw(seen.file)
    now === nothing && return isfile(seen.file) ? :alive : :gone
    (seen.raw === nothing || now != seen.raw) && return :alive
    # read it again just before deleting, to narrow the window in which another unit takes it over too
    _read_raw(seen.file) == now || return :alive
    rm(seen.file; force = true)
    temp = seen.info === nothing ? nothing : get(seen.info, "temp", nothing)
    temp isa String && is_temp_dir(temp, seen.output) && rm(temp; recursive = true, force = true)
    return :dead
end
