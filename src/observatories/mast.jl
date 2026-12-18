"""
    CrowdPhot.MAST

Image files streamed from MAST's archive on S3 instead of read from local files (docs/src/cli/images.md, "Streaming
from MAST").  An image `mast:<product name>` is located through MAST's locator for its mission, which answers with an
S3 URL, and read over HTTP into memory, nothing written to disk.  What this module does is the same for every mission:
locating a file, reading byte ranges of it, retrying, and keeping each file's identity.  Reading a file's content is its
loader's (`Roman`, `WFC3IR`): a loader that can stream names its mission (`MAST_MISSION`), the file names it reads
(`MAST_NAME`), and the values that say how a file was made (`PROVENANCE_KEYS`).

The first identity a process sees of a file (its name, size, the archive's MD5 of it, and its loader's provenance
values) is kept, and every later read is checked against it: a file replaced on MAST while a process uses it is an
error, never a mix of two versions.  Across processes, the command line keeps each file's identity in the run's image
index, and hashes it as each unit's input (CrowdPhotCLI's image_index.jl).
"""
module MAST

import ASDF
import Dates
using Dates: DateTime
import Downloads
import MD5
using ..CrowdPhot: _offline

"The prefix of an image streamed from MAST: `mast:<product name>`."
const PREFIX = "mast:"

# MAST's locators, one per mission: `LOCATOR[] * mission * LOCATE * name`.  A `Ref`, so that tests can point it at a
# local server.
const LOCATOR = Ref("https://mast.stsci.edu/search/")
const LOCATE = "/api/v0.1/get_product_dl_info?product_name="

# How many ranged requests fetch a whole file at once: 8 measured 5 times faster than one, in AWS's us-east-1.
const PARTS = 8

# Each file's identity, as the process first read it, by `mast:` path.
const PINNED = Dict{String, NamedTuple}()
# Each file's S3 URL, by `mast:` path, so that MAST's locator is asked about each file only once.  A file in MAST's
# public bucket has a URL that keeps working.  URLS holds these, and the command line also saves them in the run's
# image index.  A file not yet released to the public bucket is still in MAST's own archive, and its URL there is
# presigned and stops working after a few minutes.  SIGNED holds these within the process only, each with the time it
# expires, and a URL is used until SIGNED_MARGIN before that time.  The locator can give one with less left (`url`).
const URLS = Dict{String, String}()
const SIGNED = Dict{String, Tuple{String, DateTime}}()
const SIGNED_MARGIN = Ref(Dates.Second(60))   # a `Ref`, so that tests can shorten it
# How long after a presigned URL expires the locator is asked for its successor; how often after that, while it gives
# the expired one still; and for how long in all, longer than the 300 s for which the locator holds a URL (`Ref`s, so
# that tests can shorten them).
const SIGNED_WAIT = Dates.Millisecond(2000)
const SIGNED_POLL = Ref(Dates.Millisecond(10_000))
const SIGNED_PATIENCE = Ref{Dates.Period}(Dates.Minute(6))
const LOCK = ReentrantLock()
const REFRESH_LOCKS = Dict{String, ReentrantLock}()   # one new URL at a time per file (`_refresh_url`), under LOCK
const REFRESH_FAILED = Dict{String, DateTime}()       # when a file's refresh last gave up, under LOCK

# The headers in which MAST's buckets give a file's MD5: the public bucket's Roman files have the first, its HST files
# the second.
const MD5_HEADERS = ("x-amz-meta-content-md5", "x-amz-meta-x-amz-meta-content-md5")

const NEW_FILE = "a crowdphot run keeps to the version it first read: to use a new one, delete the image's file in the run's images/ folder"

"""
    is_mast(path) -> Bool

Whether `path` names an image streamed from MAST (`mast:<product name>`) rather than a local file.
"""
is_mast(path::AbstractString) = startswith(path, PREFIX)

"The product name of `path`, `mast:<product name>`, checked to be one file's name."
function product_name(path::AbstractString)
    name = chopprefix(path, PREFIX)
    occursin(r"^[^/\\?&#\s]+$", name) || throw(ArgumentError("$(repr(path)): an image streamed from MAST is mast: and a product's file name"))
    return String(name)
end

# `f()`, tried again after 1, 2 and 4 seconds when the network or the server (a 5xx) fails.  When the server answers that it
# has too many requests (429), as when many processes start at once, for up to 10 minutes more, at times that differ between
# processes.
_retry(f) = retry(f; delays = (1.0, 2.0, 4.0, ((30, 60, 120, 240) .* (1 + rand() / 2))...),
                  check = (next, e) -> e isa Downloads.RequestError && (e.response.status == 429 || next <= 4 && (e.code != 0 || e.response.status >= 500)))()

"""
    url(path, mission; fresh = false, refused = nothing) -> String

The S3 URL of the file `path` (`mast:<product name>`) in `mission`'s archive: the one kept (a presigned one until
shortly before it expires), or from MAST's locator.  `fresh`: from the locator, whatever is kept (a kept URL that S3
refused); `refused`, that URL, which the locator may give again.
"""
function url(path, mission; fresh::Bool = false, refused = nothing)
    _offline() && throw(ArgumentError("$path is streamed from MAST, and CROWDPHOT_OFFLINE forbids network access"))
    kept = lock(LOCK) do
        fresh && (delete!(URLS, path); delete!(SIGNED, path); return nothing)
        u = get(URLS, path, nothing)
        u === nothing || return u
        s = get(SIGNED, path, nothing)
        s !== nothing && Dates.now(Dates.UTC) < s[2] - SIGNED_MARGIN[] ? s[1] : nothing
    end
    kept === nothing || return kept
    name = product_name(path)
    j, u, expires = _locate(name, mission)
    # The locator holds each file's presigned URL for 300 s and gives it to every asker meanwhile (measured 2026-12-18).
    # So one can come with seconds left; and it signs with temporary credentials, so a URL made near their end lasts
    # only as long as they do (20 s, seen), and is given out after it has expired, or after S3 refused it, until the
    # 300 s are up.  Then wait for its successor, asking every SIGNED_POLL, for at most SIGNED_PATIENCE.
    deadline = Dates.now(Dates.UTC) + SIGNED_PATIENCE[]
    while !(get(j, "type", nothing) == "public" || expires === nothing ||
            (u != refused && expires - Dates.now(Dates.UTC) >= SIGNED_MARGIN[])) && Dates.now(Dates.UTC) < deadline
        left = expires - Dates.now(Dates.UTC)
        sleep(left > Dates.Millisecond(0) && u != refused ? left + SIGNED_WAIT : SIGNED_POLL[])
        j, u, expires = _locate(name, mission)
    end
    if get(j, "type", nothing) != "public" && expires !== nothing && (u == refused || expires <= Dates.now(Dates.UTC))
        lock(() -> REFRESH_FAILED[path] = Dates.now(Dates.UTC), LOCK)
        throw(ArgumentError("$path: for $(SIGNED_PATIENCE[]), MAST's locator gave only a URL that had expired or that S3 refused"))
    end
    return lock(LOCK) do
        # a public URL lasts; any other (presigned, or of a type this doesn't know) until it expires, or for this read alone
        # when the locator doesn't say when
        get(j, "type", nothing) == "public" && expires === nothing ? (URLS[path] = u) :
            (SIGNED[path] = (u, something(expires, Dates.now(Dates.UTC))); u)
    end
end

# The locator's answer for the product `name`: its table, the URL, and when the URL expires (`nothing` if never).
function _locate(name, mission)
    body = _retry(() -> String(take!(Downloads.download(LOCATOR[] * mission * LOCATE * name, IOBuffer()))))
    j = ASDF.YAML.load(body)                # JSON is YAML
    u = j isa AbstractDict ? get(j, "url", nothing) : nothing
    u isa AbstractString || throw(ArgumentError("MAST's $mission locator gave no URL for $name: $(first(body, 300))"))
    return j, String(u), _utc(get(j, "expires_at", nothing))
end

"The public S3 URL kept for `path` (one that lasts, which a run's image index can keep), or `nothing`."
public_url(path) = lock(() -> get(URLS, path, nothing), LOCK)

"Keep `u` as `path`'s public S3 URL (from a run's image index), so that the locator isn't asked for it."
keep_public_url!(path, u) = lock(() -> (URLS[path] = String(u)), LOCK)

# A new URL for `path`, in place of `stale`, which S3 refused.  The ranges of one read are refused together, so the first
# to get here asks MAST's locator, and the others take the URL it got.
function _refresh_url(path, mission, stale)
    # per file, since getting a new URL can wait a minute (`url`), and other files' reads shouldn't wait with it
    lock(lock(() -> get!(ReentrantLock, REFRESH_LOCKS, path), LOCK)) do
        # another range of the file waited out the locator already, in vain: so does this one
        failed = lock(() -> get(REFRESH_FAILED, path, nothing), LOCK)
        failed !== nothing && Dates.now(Dates.UTC) - failed < SIGNED_PATIENCE[] &&
            throw(ArgumentError("$path: MAST's locator gave no URL that S3 accepts (another read of it gave up at $failed)"))
        kept = lock(() -> get(URLS, path, first(get(SIGNED, path, (nothing,)))), LOCK)
        kept !== nothing && kept != stale && return kept
        return url(path, mission; fresh = true, refused = stale)
    end
end

# A time the locator gives (ISO 8601, `2026-12-17T00:01:23.039060+00:00`), in UTC; `nothing` when it gives none or one
# this can't read.
function _utc(s)
    s isa AbstractString || return nothing
    m = match(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.\d+)?(Z|[+-]\d\d:\d\d)?$", s)
    m === nothing && return nothing
    t = DateTime(m[1])
    (m[2] === nothing || m[2] == "Z") && return t
    off = Dates.Hour(parse(Int, m[2][2:3])) + Dates.Minute(parse(Int, m[2][5:6]))
    return m[2][1] == '+' ? t - off : t + off
end

# Where a ranged request writes: the range's place in the buffer, and what doesn't fit is dropped.  A refusal's body
# (S3's XML) can be longer than a small range, and an output that refused it would end the request before its status
# could be read.
mutable struct _Clip{T <: AbstractVector{UInt8}} <: IO
    out::T
    n::Int
end
function Base.unsafe_write(io::_Clip, p::Ptr{UInt8}, nb::UInt)
    k = min(Int(nb), length(io.out) - io.n)
    k > 0 && GC.@preserve io unsafe_copyto!(pointer(io.out, io.n + 1), p, k)
    io.n += max(k, 0)
    return nb
end
Base.write(io::_Clip, x::UInt8) = (io.n < length(io.out) && (io.out[io.n += 1] = x); 1)

"""
    read_range!(buf, path, mission, u, a, b) -> (; size, md5)

The bytes `a:b` (0-based, inclusive; `b` clipped to the file's end) of the file `path` at the URL `u` (one read's, so
that its ranges share it), written in place into `buf[a+1:b+1]`.  Returns the file's size and the archive's MD5 of it.
When S3 refuses the URL (a presigned one expired, or the file moved from MAST's archive to its public bucket), the
range is read at the URL another range has got since, or at a new one from the locator.
"""
function read_range!(buf::Vector{UInt8}, path, mission, u, a::Integer, b::Integer)
    out = view(buf, (a + 1):(b + 1))
    fetch_range(v) = _retry() do
        io = _Clip(out, 0)
        r = Downloads.request(v; output = io, headers = ["Range" => "bytes=$a-$b"])
        r.status >= 500 && throw(Downloads.RequestError(v, 0, "HTTP $(r.status)", r))
        r, io.n
    end
    r, n = fetch_range(u)
    for _ in 1:2            # the first may give a URL another range got, which has expired since; the second then a new one
        r.status == 403 || break
        u = _refresh_url(path, mission, u)
        r, n = fetch_range(u)
    end
    r.status == 206 || throw(ArgumentError("$path: S3 answered $(r.status) to a request for bytes $a-$b" *
                                           (r.status == 403 ? ", also at the URL MAST's locator gave just now: MAST doesn't give the file" : "")))
    h = Dict(lowercase(k) => v for (k, v) in r.headers)
    total = parse(Int, last(split(h["content-range"], '/')))
    n == min(b + 1, total) - a || throw(ArgumentError("$path: S3 sent $n bytes for bytes $a-$b of $total"))
    k = findfirst(in(keys(h)), MD5_HEADERS)
    k === nothing && throw(ArgumentError("$path: the archive gives no MD5 of the file"))
    return (; size = total, md5 = lowercase(h[MD5_HEADERS[k]]))
end

"""
    head(path, mission, n) -> (; bytes, size, md5)

The first `n` bytes of the file `path` (all of it, when smaller), the file's size, and the archive's MD5 of it.
"""
function head(path, mission, n::Integer)
    buf = Vector{UInt8}(undef, n)
    r = read_range!(buf, path, mission, url(path, mission), 0, n - 1)
    return (; bytes = resize!(buf, min(n, r.size)), r.size, r.md5)
end

"""
    fetch_file(path, mission) -> (; bytes, size, md5)

The whole file `path` in memory, read in `PARTS` ranged requests at once, its MD5 checked against the archive's, and
against the identity the process pinned, when it has one.
"""
function fetch_file(path, mission)
    u = url(path, mission)
    id = pinned(path)
    if id === nothing                     # its size and MD5 from one byte; the URL again, should that have refreshed it
        nbytes, md5 = read_range!(UInt8[0], path, mission, u, 0, 0)
        u = url(path, mission)
    else
        nbytes, md5 = id.size, id.md5
    end
    bytes = Vector{UInt8}(undef, nbytes)
    edges = round.(Int, range(0, nbytes; length = PARTS + 1))
    @sync for k in 1:PARTS           # tasks, not threads: they wait on the network, and threads measured 2-3 times slower
        @async read_range!(bytes, path, mission, u, edges[k], edges[k + 1] - 1)
    end
    got = bytes2hex(MD5.md5(bytes))
    got == md5 || throw(ArgumentError("$path: the bytes read have MD5 $got, not $md5: the file changed on MAST since its identity was read, or was damaged on the way (run the stage again); $NEW_FILE"))
    return (; bytes, size = nbytes, md5)
end

"""
    pin!(path, id)

Keep `id` as the file's identity, or check it against the one kept: a difference is an error naming what changed.
"""
function pin!(path, id)
    old = lock(() -> get!(PINNED, path, id), LOCK)
    changed = ["$k $(repr(old[k])) → $(repr(id[k]))" for k in keys(id) if old[k] != id[k]]
    isempty(changed) || throw(ArgumentError("$path changed on MAST since its identity was read: $(join(changed, ", ")); $NEW_FILE"))
    return
end

"The identity the process pinned for `path`, or `nothing`."
pinned(path) = lock(() -> get(PINNED, path, nothing), LOCK)

"""
    file_identity(path, nbytes, md5, provenance) -> NamedTuple

A file's identity: `name`, `size` (`nbytes`), `md5` (the archive's), and then the values `provenance` holds (a
`NamedTuple`, its loader's `PROVENANCE_KEYS` in order).
"""
file_identity(path, nbytes, md5, provenance::NamedTuple) = (; name = product_name(path), size = nbytes, md5 = lowercase(md5), provenance...)

end # module MAST
