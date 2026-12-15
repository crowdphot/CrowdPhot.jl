# Roman WFI files streamed from MAST's archive on S3 instead of read from local files (docs/src/cli/images.md,
# "Streaming from MAST").  An image named `mast:<product name>` (`mast:r0105501001001001001_0001_wfi02_f213_cal.asdf`)
# is located through MAST's locator, which answers with an S3 URL, and read over HTTP into memory: its
# metadata from the file's head alone (the ASDF tree, about 70 kB of a 200 MB file), its pixels by fetching the whole
# file in parallel ranged requests.  Nothing is written to disk.
#
# A file in the open data bucket (most L2) has a static URL, which never expires.  Any other has a presigned one, which
# says in its signature when it expires, and lives differ.  The locator caches those, and can hand one out with seconds
# left, or minutes after it expired.  A URL is never kept beyond one read: each read asks the locator, waits for a new
# URL when the one given has under 5 s left, and replaces a presigned one S3 refuses (403).
#
# A file's identity (`mast_identity`): its size, its MD5 (S3's `x-amz-meta-content-md5`, the archive's own; else its
# ETag), and the three values in its metadata that say how it was made: `meta.sdf_software_version`,
# `meta.calibration_software_version` and `meta.ref_file.crds.context`.  The first identity a process sees of a file
# is kept (pinned), and every later read of the file in the process is checked against it, the whole file's MD5
# computed from the bytes read: a file replaced on MAST while a process uses it is an error, never a mix of two
# versions.  Across processes and stages, the command line's image index records the identity, and its hash is each
# unit's input, so that what one stage made from one version is never used with another (CrowdPhotCLI's image_index.jl).

"The prefix of an image streamed from MAST: `mast:<product name>`."
const MAST_PREFIX = "mast:"

"""
The URL of MAST's locator for Roman WFI files, to which a product's name is appended; it answers with JSON whose `url`
is an S3 URL of the file.  A `Ref`, so that tests can point it at a local server.
"""
const MAST_LOCATOR = Ref("https://mast.stsci.edu/search/roman_wfi/api/v0.1/get_product_dl_info?product_name=")

"How many ranged requests fetch a whole file at once ([`mast_fetch`](@ref)): 8 measured 5 times faster than one, in AWS's us-east-1."
const MAST_PARTS = Ref(8)

"""
How many seconds a read waits for MAST's locator to replace a URL that has expired, or that S3 refuses, before it fails
([`mast_url`](@ref)): 600.  Only a limit: a new URL is used as soon as the locator gives one.
"""
const MAST_WAIT = Ref(600.0)

"""
    is_mast(path) -> Bool

Whether `path` names an image streamed from MAST (`mast:<product name>`) rather than a local file.
"""
is_mast(path::AbstractString) = startswith(path, MAST_PREFIX)

# The product name of `mast:<name>`, checked: a file's name, without folders.
function _mast_product(path::AbstractString)
    name = path[(length(MAST_PREFIX) + 1):end]
    (isempty(name) || occursin(r"[/\\?&#\s]", name)) &&
        throw(ArgumentError("$(repr(path)): an image streamed from MAST is mast: and a product's file name, such as mast:r0105501001001001001_0001_wfi02_f213_cal.asdf"))
    return name
end

function _check_online(path)
    _offline() && throw(ArgumentError("$path is streamed from MAST, and CROWDPHOT_OFFLINE forbids network access"))
end

"""
    mast_url(path; min_life = 5, refused = nothing, wait = MAST_WAIT[]) -> String

An S3 URL of the file `path` (`mast:<product name>`) from MAST's locator: a static one, or a presigned one with at least
`min_life` seconds left before it expires (by its signature), and not `refused` (one S3 just refused).  A static URL that
S3 refused is an error at once, as the locator has no other.  The locator keeps answering with the same presigned URL
for a while, even past its expiry, so one too close to its end, or refused, is asked for again after the time it has
left (1 to 15 s), until the locator gives a new one or `wait` seconds ([`MAST_WAIT`](@ref)) have passed.
"""
function mast_url(path::AbstractString; min_life::Real = 5, refused::Union{Nothing, AbstractString} = nothing, wait::Real = MAST_WAIT[])
    _check_online(path)
    name = _mast_product(path)
    deadline = time() + wait
    told = false
    while true
        url, expires = _locate(name)
        left = expires === nothing ? Inf : Dates.value(expires - Dates.now(Dates.UTC)) / 1000
        url != refused && left >= min_life && return url
        expires === nothing &&            # only a refused one gets here: a URL that doesn't expire isn't replaced
            throw(ArgumentError("S3 refused (403) the URL MAST's locator gives for $name, which doesn't expire, so waiting for a new one wouldn't help: $(first(split(url, '?')))"))
        pause = clamp(left + 2, 1, 15)
        time() + pause > deadline &&
            throw(ArgumentError("MAST's locator gave no new URL with $(min_life) s to live for $name in $(round(Int, wait)) s"))
        told || @info "MAST's locator gave a URL for $name that has $(url == refused ? "been refused" : "$(round(Int, left)) s left"); waiting for a new one, up to $(round(Int, wait)) s"
        told = true
        sleep(pause)
    end
end

# The locator's answer for the product `name`: its URL, and when the URL expires (UTC; nothing when unknown).
function _locate(name)
    body = String(take!(_with_retries(() -> Downloads.download(MAST_LOCATOR[] * name, IOBuffer(); headers = ["Cache-Control" => "no-cache"]),
                                      "MAST's locator for $name")))
    j = try
        ASDF.YAML.load(body)                # JSON is YAML: the locator's answer needs no parser of its own
    catch
        nothing
    end
    url = j isa AbstractDict ? get(j, "url", nothing) : nothing
    url isa AbstractString && !isempty(url) ||
        throw(ArgumentError("MAST's locator gave no URL for $name (is it a Roman WFI product's file name?): $(first(body, 300))"))
    return String(url), something(_signed_expiry(url), _expires_at(get(j, "expires_at", nothing)), Some(nothing))
end

# When a presigned URL's signature expires: its X-Amz-Date (UTC) plus X-Amz-Expires seconds; nothing without them.  The
# signature is what S3 checks; the locator's `expires_at`, which has agreed with it to a second, is the fallback.
function _signed_expiry(url)
    d, e = match(r"[?&]X-Amz-Date=(\d{8}T\d{6})Z", url), match(r"[?&]X-Amz-Expires=(\d+)", url)
    (d === nothing || e === nothing) && return nothing
    t = tryparse(DateTime, d[1], Dates.dateformat"yyyymmdd\THHMMSS")
    return t === nothing ? nothing : t + Dates.Second(parse(Int, e[1]))
end
_expires_at(e::AbstractString) = tryparse(DateTime, first(e, 23))     # "2026-12-14T15:09:21.843634+00:00", in UTC
_expires_at(e) = nothing

# `f()`, tried again after 1, 2 and 4 seconds when the network fails (a timeout, a reset connection, a server's 5xx), as
# a long run meets now and then; any other error at once.
function _with_retries(f, what; attempts::Integer = 4)
    for k in 1:attempts
        try
            return f()
        catch err
            transient = err isa Downloads.RequestError && (err.code != 0 || err.response.status >= 500)
            (transient && k < attempts) || rethrow()
            @warn "$what: $(sprint(showerror, err)); trying again in $(2^(k - 1)) s"
            sleep(2^(k - 1))
        end
    end
end

# An IO that writes into `buf[start:stop]` and refuses more: a ranged response written in place in the whole file's
# buffer, with no copy.
mutable struct _Window <: IO
    buf::Vector{UInt8}
    start::Int
    pos::Int
    stop::Int
end
_Window(buf, start, stop) = _Window(buf, start, start, stop)
function Base.unsafe_write(w::_Window, p::Ptr{UInt8}, n::UInt)
    n > w.stop - w.pos + 1 && throw(ArgumentError("the server sent more bytes than the range asked for"))
    GC.@preserve w unsafe_copyto!(pointer(w.buf, w.pos), p, n)
    w.pos += Int(n)
    return n
end
function Base.write(w::_Window, x::UInt8)
    w.pos > w.stop && throw(ArgumentError("the server sent more bytes than the range asked for"))
    w.buf[w.pos] = x
    w.pos += 1
    return 1
end

# The bytes `a:b` (0-based, inclusive) of the file `path` written into `buf[a+1:b+1]`, from `url` (a fresh one from the
# locator when nothing); a URL S3 refuses (403: it expired) is replaced by a new one, once, unless it is static.
# Returns the response's headers, by lowercase name.
function _get_range!(buf::Vector{UInt8}, path, a::Integer, b::Integer; url::Union{Nothing, String} = nothing)
    name = _mast_product(path)
    for renew in (false, true)
        url = url === nothing ? mast_url(path) : renew ? mast_url(path; refused = url) : url
        w = _Window(buf, a + 1, b + 1)
        resp = _with_retries("$name, bytes $a-$b") do
            w.pos = w.start
            r = Downloads.request(url; output = w, headers = ["Range" => "bytes=$a-$b"], throw = false)
            r isa Downloads.RequestError && throw(r)
            r.status >= 500 && throw(Downloads.RequestError(url, 0, "HTTP $(r.status)", r))    # tried again, as a failed connection is
            r
        end
        resp.status == 403 && !renew && continue
        resp.status == 206 || throw(ArgumentError("$name: S3 answered $(resp.status) to a request for bytes $a-$b"))
        h = Dict(lowercase(k) => v for (k, v) in resp.headers)
        # the range S3 sent: the one asked for, or less at the end of the file (bytes a-e/size, e = size - 1)
        m = match(r"^bytes (\d+)-(\d+)/(\d+)$", strip(get(h, "content-range", "")))
        m === nothing && throw(ArgumentError("$name: S3's answer to a request for bytes $a-$b has no Content-Range"))
        s0, e, total = parse.(Int, (m[1], m[2], m[3]))
        (s0 == a && e == min(b, total - 1) && w.pos - w.start == e - a + 1) ||
            throw(ArgumentError("$name: S3 sent $(w.pos - w.start) bytes ($(m.match)) for bytes $a-$b"))
        return h
    end
    throw(ArgumentError("$name: S3 refused the locator's URL twice (403)"))
end

# The file's size from a ranged response's Content-Range (`bytes a-b/size`).
function _total_size(h, name)
    m = match(r"/(\d+)$", get(h, "content-range", ""))
    m === nothing && throw(ArgumentError("$name: S3's answer has no Content-Range"))
    return parse(Int, m[1])
end

# The archive's MD5 of the whole file (S3's x-amz-meta-content-md5), lowercase; "" when the object has none.
_s3_md5(h) = lowercase(strip(get(h, "x-amz-meta-content-md5", "")))
_s3_etag(h) = strip(get(h, "etag", ""), ['"', ' '])

"""
    mast_head(path) -> (; bytes, size, md5, etag, url)

The head of the file `path` (`mast:<product name>`): its bytes up to the end of its ASDF tree (read in ranges from
128 kB, doubling, up to 16 MB), the file's size, the archive's MD5 of the whole file (`""` when S3 holds none), its
ETag, and the URL it was read from (valid for a few minutes at most).
"""
function mast_head(path::AbstractString)
    name = _mast_product(path)
    n = 128 * 1024
    url = mast_url(path)
    while true
        buf = Vector{UInt8}(undef, n)
        h = _get_range!(buf, path, 0, n - 1; url)
        total = _total_size(h, name)
        length(buf) > total && resize!(buf, total)          # S3 clips a range past the end
        String(buf[1:min(5, end)]) == "#ASDF" || throw(ArgumentError("$name is not an ASDF file"))
        e = _tree_end(buf)
        e === nothing || return (; bytes = resize!(buf, e), size = total, md5 = _s3_md5(h), etag = _s3_etag(h), url)
        (n >= total || n >= 16 * 2^20) && throw(ArgumentError("$name: no end of its ASDF tree (a line \"...\") in its first $(Base.format_bytes(min(n, total)))"))
        n = min(2n, total)
    end
end

# The index past the line `...` that ends an ASDF file's YAML tree, or nothing when `b` doesn't reach it.
function _tree_end(b::AbstractVector{UInt8})
    for r in findall(b"\n...", b)
        k = last(r) + 1
        k > length(b) && return nothing
        b[k] == UInt8('\n') && return k
        b[k] == UInt8('\r') && k < length(b) && b[k + 1] == UInt8('\n') && return k + 1
        (b[k] == UInt8(' ') || b[k] == UInt8('#')) && (e = findnext(==(UInt8('\n')), b, k); return e)   # "... # comment"
    end
    return nothing
end

"""
    mast_fetch(path) -> (; bytes, identity)

The whole file `path` (`mast:<product name>`) in memory, fetched in [`MAST_PARTS`](@ref) ranged requests at once, and
its identity as read from them ([`mast_identity`](@ref)'s, with `md5` computed from the bytes).  The bytes' MD5 must be the archive's, every range must come from the same
object (one ETag), and the identity must be the one the process pinned for the file, if any (else it is pinned).
"""
function mast_fetch(path::AbstractString)
    name = _mast_product(path)
    # the size from the identity pinned (the command line's stages pin every image's before reading it), else from the head
    pinned = lock(() -> get(MAST_PINNED, path, nothing), MAST_PIN_LOCK)
    ref = pinned === nothing ? mast_head(path) : (; pinned.size, pinned.md5, url = mast_url(path))
    total = ref.size
    bytes = Vector{UInt8}(undef, total)
    n = max(1, min(MAST_PARTS[], cld(total, 2^20)))
    edges = round.(Int, range(0, total; length = n + 1))
    heads = Vector{Dict{String, String}}(undef, n)
    @sync for k in 1:n           # tasks, not threads: they wait on the network, and threads measured 2-3 times slower
        @async heads[k] = _get_range!(bytes, path, edges[k], edges[k + 1] - 1; ref.url)
    end
    etags = unique(_s3_etag.(heads))
    length(etags) == 1 && _total_size(heads[1], name) == total ||
        throw(ArgumentError("$name changed on MAST while it was read (its ranges came from objects with ETags $(join(etags, ", "))); read it again"))
    md5 = bytes2hex(MD5.md5(bytes))
    archive = _s3_md5(heads[1])
    archive == "" || md5 == archive ||
        throw(ArgumentError("$name: the bytes read have MD5 $md5, and the archive's is $archive"))
    e = _tree_end(bytes)
    e === nothing && throw(ArgumentError("$name: no end of its ASDF tree"))
    id = _identity(view(bytes, 1:e), path, total, md5, only(etags))
    _pin!(path, id)
    return (; bytes, identity = id)
end

# A file's identity from its ASDF tree (`af`, an ASDFFile, or the bytes of its head).
_identity(tree_bytes::AbstractVector{UInt8}, path, size, md5, etag) = _identity(_asdf_from_bytes(tree_bytes, path; blocks = false), path, size, md5, etag)
_identity(af, path, size, md5, etag) = (; name = _mast_product(path), size, md5, etag, _provenance(af, path)...)

"""
    mast_identity(path) -> NamedTuple

The identity of the file `path` (`mast:<product name>`), from its head: `name`, `size`, `md5` (the archive's, `""`
when S3 holds none), `etag`, and the three values that say how it was made, `sdf_software_version`,
`calibration_software_version` and `crds_context` (`meta.ref_file.crds.context`; each `""` when the file lacks it).
The first identity a process reads of a file is kept, and returned again without asking MAST: every later read of
the file in the process is checked against it.
"""
function mast_identity(path::AbstractString)
    id = lock(() -> get(MAST_PINNED, path, nothing), MAST_PIN_LOCK)
    id === nothing || return id
    head = mast_head(path)
    return _pin!(path, _identity(head.bytes, path, head.size, head.md5, head.etag))
end

"Each MAST file's identity, as the process first read it ([`mast_identity`](@ref)), by `mast:` path."
const MAST_PINNED = Dict{String, NamedTuple}()
const MAST_PIN_LOCK = ReentrantLock()

# Keep `id` as the file's identity, or check it against the one kept: a file whose identity changed is an error naming
# what changed.  The identity kept never changes, so that the hash made of it is the same at every call in the process:
# the MD5 computed from a whole file's bytes, when the head had none (S3 held none), is compared with nothing, and the
# ETag stands for the content.
function _pin!(path, id)
    lock(MAST_PIN_LOCK) do
        old = get(MAST_PINNED, path, nothing)
        old === nothing && (MAST_PINNED[path] = id; return id)
        # the archive's MD5 when both have one (an object uploaded again with the same bytes has a new ETag, and is the same file)
        both = old.md5 != "" && id.md5 != ""
        changed = [k for k in keys(id) if !(k === :md5 || (k === :etag && both)) && getfield(old, k) != getfield(id, k)]
        both && old.md5 != id.md5 && push!(changed, :md5)
        isempty(changed) || throw(ArgumentError("$(id.name) changed on MAST while this process used it: " *
                                                join(("$k $(repr(getfield(old, k))) → $(repr(getfield(id, k)))" for k in changed), ", ") *
                                                "; run the stage again, to use the new file throughout"))
        return old
    end
end

"""
    mast_metadata_tree(path) -> ASDFFile

The ASDF tree of the file `path` (`mast:<product name>`) from its head alone, without its arrays' blocks (an array's
shape and type are known, its data not): what [`load_metadata`](@ref) reads.  The file's identity is checked against
the one the process pinned, if any (else it is pinned).
"""
function mast_metadata_tree(path::AbstractString)
    head = mast_head(path)
    af = _asdf_from_bytes(head.bytes, path; blocks = false)
    _pin!(path, _identity(af, path, head.size, head.md5, head.etag))
    return af
end

# An ASDF file in memory, read as ASDF.load_file reads one from disk (its tree, then its blocks' headers), with the
# same options as `_load_asdf`.  `blocks = false`: the tree alone (from a file's head).  Its arrays read their data from
# `b`, which they keep alive as long as they are.
function _asdf_from_bytes(b::AbstractVector{UInt8}, label::AbstractString; blocks::Bool = true)
    lbh = ASDF.LazyBlockHeaders()
    io = IOBuffer(b)
    tree = Logging.with_logger(Logging.ConsoleLogger(stderr, Logging.Error)) do
        ASDF.YAML.load(io, ASDF.yaml_constructors(lbh; extensions = true); dicttype = ASDF.OrderedDict{Any, Any})
    end
    blocks && (lbh.block_headers = ASDF.find_all_blocks(io; validate_checksum = false))
    return ASDF.ASDFFile(label, tree, lbh, blocks ? io : nothing)
end

# load_metadata of a file streamed from MAST: from the file's head alone when its metadata needs none of its blocks, as
# a Roman L2 file's doesn't (its GWCS's arrays are written in its tree), else from the whole file (a GWCS with an
# array in a block, as ASDF.jl writes one).
function _mast_metadata(path)
    try
        return _metadata(_roman_tree(mast_metadata_tree(path), path), path)
    catch err
        err isa BoundsError && err.a isa Vector{ASDF.BlockHeader} || rethrow()
        @debug "$path: its metadata reads an array from a block, so the whole file is read"
        return _metadata(_roman_tree(_load_asdf(path), path), path)
    end
end
