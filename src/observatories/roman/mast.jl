# Roman WFI files streamed from MAST's archive on S3 instead of read from local files (docs/src/cli/images.md,
# "Streaming from MAST").  An image `mast:<product name>` is located through MAST's locator, which answers with an S3
# URL, and read over HTTP into memory: its metadata from the file's head alone (the ASDF tree, about 70 kB of a 200 MB
# file), its pixels by fetching the whole file in parallel ranged requests.  Nothing is written to disk.
#
# The first identity a process sees of a file (`mast_identity`) is kept, and every later read is checked against it: a
# file replaced on MAST while a process uses it is an error, never a mix of two versions.  Across processes, the command
# line keeps each file's identity in the run's image index, and hashes it as each unit's input (CrowdPhotCLI's
# image_index.jl).

"The prefix of an image streamed from MAST: `mast:<product name>`."
const MAST_PREFIX = "mast:"

# MAST's locator for Roman WFI files, to which a product's name is appended.  A `Ref`, so that tests can point it at a
# local server.
const MAST_LOCATOR = Ref("https://mast.stsci.edu/search/roman_wfi/api/v0.1/get_product_dl_info?product_name=")

# How many ranged requests fetch a whole file at once: 8 measured 5 times faster than one, in AWS's us-east-1.
const MAST_PARTS = 8

# Each file's identity, as the process first read it, by `mast:` path.
const MAST_PINNED = Dict{String, NamedTuple}()
# Each file's S3 URL, by `mast:` path, so that MAST's locator is asked about each file only once.  A file in MAST's
# public bucket has a URL that keeps working.  MAST_URLS holds these, and the command line also saves them in the run's
# image index.  A file not yet released to the public bucket is still in MAST's own archive, and its URL there is
# presigned and stops working after a few minutes.  MAST_SIGNED holds these within the process only, each with the time
# it expires, and a URL is used until SIGNED_MARGIN before that time.
const MAST_URLS = Dict{String, String}()
const MAST_SIGNED = Dict{String, Tuple{String, DateTime}}()
const SIGNED_MARGIN = Dates.Second(60)
const MAST_PIN_LOCK = ReentrantLock()
const MAST_REFRESH_LOCK = ReentrantLock()   # one new URL at a time (`_refresh_url`)

const NEW_FILE = "a crowdphot run keeps to the version it first read: to use a new one, delete the image's file in the run's images/ folder"

"""
    is_mast(path) -> Bool

Whether `path` names an image streamed from MAST (`mast:<product name>`) rather than a local file.
"""
is_mast(path::AbstractString) = startswith(path, MAST_PREFIX)

# `f()`, tried again after 1, 2 and 4 seconds when the network or the server (a 5xx) fails.  When the server answers that it
# has too many requests (429), as when many processes start at once, for up to 10 minutes more, at times that differ between
# processes.
_retry(f) = retry(f; delays = (1.0, 2.0, 4.0, ((30, 60, 120, 240) .* (1 + rand() / 2))...),
                  check = (next, e) -> e isa Downloads.RequestError && (e.response.status == 429 || next <= 4 && (e.code != 0 || e.response.status >= 500)))()

# The S3 URL of the file `path`: the one kept (a presigned one until shortly before it expires), or from MAST's locator.
# `fresh`: from the locator, whatever is kept (a kept URL that S3 refused).
function _mast_url(path; fresh::Bool = false)
    _offline() && throw(ArgumentError("$path is streamed from MAST, and CROWDPHOT_OFFLINE forbids network access"))
    kept = lock(MAST_PIN_LOCK) do
        fresh && (delete!(MAST_URLS, path); delete!(MAST_SIGNED, path); return nothing)
        u = get(MAST_URLS, path, nothing)
        u === nothing || return u
        s = get(MAST_SIGNED, path, nothing)
        s !== nothing && Dates.now(Dates.UTC) < s[2] - SIGNED_MARGIN ? s[1] : nothing
    end
    kept === nothing || return kept
    name = chopprefix(path, MAST_PREFIX)
    occursin(r"^[^/\\?&#\s]+$", name) || throw(ArgumentError("$(repr(path)): an image streamed from MAST is mast: and a product's file name"))
    body = _retry(() -> String(take!(Downloads.download(MAST_LOCATOR[] * name, IOBuffer()))))
    j = ASDF.YAML.load(body)                # JSON is YAML
    url = j isa AbstractDict ? get(j, "url", nothing) : nothing
    url isa AbstractString || throw(ArgumentError("MAST's locator gave no URL for $name: $(first(body, 300))"))
    url = String(url)
    expires = _utc(get(j, "expires_at", nothing))
    return lock(MAST_PIN_LOCK) do
        # a public URL lasts; any other (presigned, or of a type this doesn't know) until it expires, or for this read alone
        # when the locator doesn't say when
        get(j, "type", nothing) == "public" && expires === nothing ? (MAST_URLS[path] = url) :
            (MAST_SIGNED[path] = (url, something(expires, Dates.now(Dates.UTC))); url)
    end
end

# A new URL for `path`, in place of `stale`, which S3 refused.  The ranges of one read are refused together, so the first
# to get here asks MAST's locator, and the others take the URL it got.
function _refresh_url(path, stale)
    lock(MAST_REFRESH_LOCK) do
        kept = lock(() -> get(MAST_URLS, path, first(get(MAST_SIGNED, path, (nothing,)))), MAST_PIN_LOCK)
        kept !== nothing && kept != stale && return kept
        return _mast_url(path; fresh = true)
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

# The bytes `a:b` (0-based, inclusive; b clipped to the file's end) of the file `path` at `url` (one read's, so that its
# ranges share it), written in place into `buf[a+1:b+1]`.  Returns the file's size and the archive's MD5 of it.  When S3
# refuses the URL (a presigned one expired, or the file moved from MAST's archive to its public bucket), the locator is
# asked again, once.
function _get_range!(buf::Vector{UInt8}, path, url, a::Integer, b::Integer)
    out = view(buf, (a + 1):(b + 1))
    fetch_range(url) = _retry() do
        io = IOBuffer(out; read = false, write = true, maxsize = length(out))
        r = Downloads.request(url; output = io, headers = ["Range" => "bytes=$a-$b"])
        r.status >= 500 && throw(Downloads.RequestError(url, 0, "HTTP $(r.status)", r))
        r, position(io)
    end
    r, n = fetch_range(url)
    r.status == 403 && ((r, n) = fetch_range(_refresh_url(path, url)))
    r.status == 206 || throw(ArgumentError("$path: S3 answered $(r.status) to a request for bytes $a-$b" *
                                           (r.status == 403 ? ", also at the URL MAST's locator gave just now: MAST doesn't give the file" : "")))
    h = Dict(lowercase(k) => v for (k, v) in r.headers)
    size = parse(Int, last(split(h["content-range"], '/')))
    n == min(b + 1, size) - a || throw(ArgumentError("$path: S3 sent $n bytes for bytes $a-$b of $size"))
    haskey(h, "x-amz-meta-content-md5") || throw(ArgumentError("$path: the archive gives no MD5 of the file"))
    return (; size, md5 = lowercase(h["x-amz-meta-content-md5"]))
end

# The ASDF tree of the file `path`, from its head alone, without its arrays' blocks.  The file's identity is kept, or
# checked against the one kept.
function _mast_tree(path)
    url = _mast_url(path)
    n = 128 * 1024
    while true
        buf = Vector{UInt8}(undef, n)
        (; size, md5) = _get_range!(buf, path, url, 0, n - 1)
        e = findfirst(b"\n...\n", view(buf, 1:min(n, size)))         # the end of the tree
        if e !== nothing
            af = _asdf_from_bytes(buf[1:last(e)], path; blocks = false)
            _pin!(path, (; name = String(chopprefix(path, MAST_PREFIX)), size, md5, _provenance(af, path)...))
            return af
        end
        n >= min(size, 2^24) && throw(ArgumentError("$path: no end of an ASDF tree in its first $(Base.format_bytes(min(n, size)))"))
        n *= 2
    end
end

# Keep `id` as the file's identity, or check it against the one kept.
function _pin!(path, id)
    old = lock(() -> get!(MAST_PINNED, path, id), MAST_PIN_LOCK)
    changed = ["$k $(repr(old[k])) → $(repr(id[k]))" for k in keys(id) if old[k] != id[k]]
    isempty(changed) || throw(ArgumentError("$path changed on MAST since its identity was read: $(join(changed, ", ")); $NEW_FILE"))
    return
end

"""
    mast_identity(path) -> NamedTuple

The identity of the file `path` (`mast:<product name>`), from its head: `name`, `size`, `md5` (the archive's), and the
three values that say how it was made ([`provenance`](@ref)).  The first identity a process reads of a file is kept, and
returned again without asking MAST: every later read of the file in the process is checked against it.
"""
function mast_identity(path::AbstractString)
    kept() = lock(() -> get(MAST_PINNED, path, nothing), MAST_PIN_LOCK)
    kept() === nothing && _mast_tree(path)
    return kept()
end

# The whole file `path` in memory, its MD5 checked against its identity's.
function _mast_fetch(path)
    id = mast_identity(path)
    url = _mast_url(path)
    bytes = Vector{UInt8}(undef, id.size)
    edges = round.(Int, range(0, id.size; length = MAST_PARTS + 1))
    @sync for k in 1:MAST_PARTS           # tasks, not threads: they wait on the network, and threads measured 2-3 times slower
        @async _get_range!(bytes, path, url, edges[k], edges[k + 1] - 1)
    end
    md5 = bytes2hex(MD5.md5(bytes))
    md5 == id.md5 || throw(ArgumentError("$path: the bytes read have MD5 $md5, not $(id.md5): the file changed on MAST since its identity was read, or was damaged on the way (run the stage again); $NEW_FILE"))
    return bytes
end

# An ASDF file in memory, read as ASDF.load_file reads one from disk (its tree, then its blocks' headers), with the
# same options as `_load_asdf`.  `blocks = false`: the tree alone (from a file's head).
function _asdf_from_bytes(b::Vector{UInt8}, label::AbstractString; blocks::Bool = true)
    String(b[1:min(5, end)]) == "#ASDF" || throw(ArgumentError("$label is not an ASDF file"))
    lbh = ASDF.LazyBlockHeaders()
    io = IOBuffer(b)
    tree = Logging.with_logger(Logging.ConsoleLogger(stderr, Logging.Error)) do
        ASDF.YAML.load(io, ASDF.yaml_constructors(lbh; extensions = true); dicttype = ASDF.OrderedDict{Any, Any})
    end
    blocks && (lbh.block_headers = ASDF.find_all_blocks(io; validate_checksum = false))
    return ASDF.ASDFFile(label, tree, lbh, blocks ? io : nothing)
end

# load_metadata of a file streamed from MAST: from its head alone, as a Roman L2 file's GWCS has its arrays in the tree,
# else (an array in a block, as ASDF.jl writes one) from the whole file.
function _mast_metadata(path)
    try
        return _metadata(_roman_tree(_mast_tree(path), path), path)
    catch err
        err isa BoundsError && err.a isa Vector{ASDF.BlockHeader} || rethrow()
        return _metadata(_roman_tree(_load_asdf(path), path), path)
    end
end
