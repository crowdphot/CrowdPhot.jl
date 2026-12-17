# Gaia DR3 from a public bucket of Amazon S3, which AWS serves.  MAST publishes `gaia_source` there as a HATS catalog:
# Parquet files each of one nested HEALPix pixel, at the order its density asks for
# (`dataset/Norder=<N>/Dir=<d>/Npix=<p>.parquet`, listed in `partition_info.csv`).  A file's rows are sorted by `_healpix_29`, the level-29 pixel of the DR3 position, so its row
# groups, and from the footer their columns, can be read without the rest.
#
# The files were uploaded in parts (8 MiB), and S3 keeps each part's CRC-32, which it sends with a range that is exactly
# one part.  So the parts holding what is needed are fetched, whole, and every byte used has been checked.

"""
The copy of Gaia DR3's `gaia_source`, a HATS catalog, that MAST publishes in a public bucket of Amazon S3:
its base `url` and the name of its index, the file listing the HEALPix order and pixel of every Parquet file.
"""
const GAIA_DR3_S3 = (url = "https://stpubdata.s3.us-east-1.amazonaws.com/gaia/gaia_dr3/public/hats/gaia", index = "partition_info.csv")

# The units of DR3's columns, as the TAP service gives them.
const _GAIA_DR3_UNITS = Dict(k => replace(v, " " => "") for (k, v) in _GAIA_DR4_UNITS)

"""
    s3_request(url; method = "GET", headers = []) -> (; headers, body)

One HTTP request of a public S3 file: the response's headers (a Dict, names in lowercase) and body.  A connection that
fails, also partway, and HTTP 5xx and 429 throw a transient [`TAPError`](@ref), any other HTTP error one that is not.
With `CROWDPHOT_OFFLINE` set, it is an error, not a request.
"""
function s3_request(url::AbstractString; method::AbstractString = "GET", headers = Pair{String, String}[])
    _offline() && throw(ArgumentError("reading $url needs the network, and CROWDPHOT_OFFLINE forbids it"))
    out = IOBuffer()
    r = Downloads.request(url; method, headers, output = out, throw = false)
    r isa Downloads.RequestError && throw(TAPError("$url: $(r.message)", true))
    r.status in (200, 206) || throw(TAPError("$url: HTTP $(r.status)", r.status >= 500 || r.status == 429))
    return (; headers = Dict(lowercase(k) => v for (k, v) in r.headers), body = take!(out))
end

# The CRC-32 of `bytes` (zlib's, which S3 uses; Julia's own CRC32c is another polynomial), in hex.
_crc32(bytes::Vector{UInt8}) =
    string(UInt32(@ccall Zlib_jll.libz.crc32_z(0::Culong, bytes::Ptr{UInt8}, length(bytes)::Csize_t)::Culong); base = 16, pad = 8)

# How a file was uploaded: its version (`etag`), its size, and the size of its parts (all but the last).  Kept in `dir`
# for working offline.
function _s3_layout(url, dir; request, attempts, wait)
    kept = joinpath(dir, "layout")
    if _offline() && isfile(kept)
        etag, total, part = split(read(kept, String))
        return (; etag = String(etag), total = parse(Int, total), part = parse(Int, part))
    end
    h = _with_retries(() -> request(url * "?partNumber=1"; method = "HEAD"), "the request of $url"; attempts, wait).headers
    part = parse(Int, h["content-length"])
    total = haskey(h, "content-range") ? parse(Int, last(split(h["content-range"], '/'))) : part
    _put_in_place(tmp -> write(tmp, "$(h["etag"]) $total $part\n"), kept)
    return (; etag = String(h["etag"]), total, part)
end

# Part `k` (from 1) of a file, from `dir` or else from S3 into it.  A part is kept under its checksum,
# `<version>/part<k>.<crc32>`, so that one in the cache is checked as one just fetched is.
function _s3_part(url, dir, layout, k; request, attempts, wait)
    a = (k - 1) * layout.part
    n = min(layout.part, layout.total - a)
    dir = joinpath(dir, strip(layout.etag, '"'))
    for f in (isdir(dir) ? readdir(dir) : String[])
        occursin(Regex("^part$k\\.[0-9a-f]{8}\$"), f) || continue
        bytes = read(joinpath(dir, f))
        length(bytes) == n && f == "part$k." * _crc32(bytes) && return bytes
        @warn "Gaia DR3: the cached $(joinpath(dir, f)) does not match its checksum; downloading it again"
    end
    return _with_retries("the download of part $k of $url"; attempts, wait) do
        r = request(url; headers = ["Range" => "bytes=$a-$(a + n - 1)", "If-Match" => layout.etag, "x-amz-checksum-mode" => "ENABLED"])
        crc = get(r.headers, "x-amz-checksum-crc32", nothing)
        crc === nothing && throw(TAPError("$url: S3 gave no checksum of part $k", false))
        want, got = bytes2hex(Base64.base64decode(crc)), _crc32(r.body)
        length(r.body) == n && got == want || throw(TAPError("$url: part $k came as $(length(r.body)) bytes with the CRC-32 $got, not $n with $want", true))
        _put_in_place(tmp -> write(tmp, r.body), joinpath(dir, "part$k.$got"))
        r.body
    end
end

# A column as the catalog keeps it, and as a TAP service gives it: its own type, with NaN for null.
function _dr3_column(v)
    T = nonmissingtype(eltype(v))
    return T <: AbstractFloat ? T[x === missing ? T(NaN) : x for x in v] : Vector{T}(v)
end

"""
    query_gaia_dr3_s3(area; cache, bucket = GAIA_DR3_S3, level = 10, concurrency = 8, request = s3_request,
                      attempts = 5, wait = 2.0) -> NamedTuple

Every Gaia DR3 source in `area` (a [`SkyArea`](@ref)), as [`query_gaia_dr3`](@ref) gives from a TAP service, from
the copy in a public bucket of Amazon S3 (`bucket`):

1. The nested HEALPix pixels at `level` that cover the area, and the files that hold them, by the copy's index,
   whose files must cover the sky once.  With `CROWDPHOT_OFFLINE` set, the index and the files come from `cache` alone.
2. From each file, its footer, and then the columns ([`GAIA_DR3_COLUMNS`](@ref)) of the row groups that can hold
   those pixels.  They, and the index, are fetched as the parts the file was uploaded in, `concurrency` at a time, each checked
   against the CRC-32 that S3 keeps of it, and kept in `cache`.  A part in `cache` is used if its sum matches.  A
   transient failure, a part whose sum does not match among them, is tried again, `attempts` times in all, waiting
   `wait` seconds and twice as long each time after.
3. Filtered to the area by position, one file at a time, and sorted by `source_id`.
4. Copies of a source removed: two of the files (near ra 73°, dec 51° and ra 83°, dec 54°, in the version of 2025-07) hold
   some sources three times. Copies that are not the same in every column are an error.

Reading needs Parquet2 loaded.  `request(url; method, headers)` makes one request ([`s3_request`](@ref)).

Returns `(; columns, units, files, bucket, rows)`: the catalog as a NamedTuple of vectors, each column's unit, the files
read as `(; path, etag, rows)` (the version S3 gives, and the rows read, before filtering), the bucket, and the row count.
"""
function query_gaia_dr3_s3(area::SkyArea; cache::AbstractString, bucket = GAIA_DR3_S3, level::Integer = 10, concurrency::Integer = 8,
                           request = s3_request, attempts::Integer = 5, wait::Real = 2.0)
    0 <= level <= 12 || throw(ArgumentError("level must be 0 to 12, not $level"))
    concurrency >= 1 || throw(ArgumentError("concurrency must be at least 1"))
    attempts >= 1 || throw(ArgumentError("attempts must be at least 1"))
    url(p) = rstrip(bucket.url, '/') * "/" * p
    layout_of(path) = _s3_layout(url(path), joinpath(cache, path); request, attempts, wait)
    part_of(path, layout, k) = _s3_part(url(path), joinpath(cache, path), layout, k; request, attempts, wait)
    il = layout_of(bucket.index)
    index = String(reduce(vcat, [part_of(bucket.index, il, k) for k in 1:cld(il.total, il.part)]))
    # the pixels, and so the files, as ranges [first, stop) of `_healpix_29`
    hats_range(order, p, q) = (s = 2 * (29 - order); (Int64(p) << s, Int64(q + 1) << s))
    cover = healpix_cover(area, level)
    ranges = [hats_range(level, first(r), last(r)) for r in healpix_ranges(collect(keys(cover)))]
    lines = split(index)
    !isempty(lines) && lines[1] == "Norder,Npix" || throw(ArgumentError("$(url(bucket.index)) is not a HATS catalog's list of Norder,Npix"))
    files = sort!([(hats_range(o, p, p)..., o, p) for (o, p) in (parse.(Int, split(l, ',')) for l in lines[2:end])])
    # the files cover the sky, each place once; an index that lacks a file would otherwise leave sources out without a word
    [0; getindex.(files, 2)] == [getindex.(files, 1); Int64(12) << 58] ||
        throw(ArgumentError("the files of $(url(bucket.index)) do not cover the whole sky once: a file is missing, or listed twice"))
    paths = ["dataset/Norder=$o/Dir=$(p ÷ 10_000 * 10_000)/Npix=$p.parquet" for (a, b, o, p) in files if any(r -> r[1] < b && a < r[2], ranges)]
    @info "Gaia DR3: $(length(cover)) level-$level HEALPix pixels in $(length(paths)) file$(length(paths) == 1 ? "" : "s") of $(bucket.url)"

    parts = map(paths) do path
        layout = layout_of(path)
        have = Set{Int}()
        # puts the parts that hold the byte ranges `spans` (from 1) at their places in `buf`
        function load!(buf, spans)
            todo = setdiff(sort!(unique(k for (a, b) in spans for k in cld(a, layout.part):cld(b, layout.part))), have)
            _each(todo, concurrency) do k
                copyto!(buf, (k - 1) * layout.part + 1, part_of(path, layout, k))
            end
            union!(have, todo)
        end
        t = parentmodule(@__MODULE__)._read_catalog_bytes(load!, layout.total; ranges = "_healpix_29" => ranges, columns = GAIA_DR3_COLUMNS)
        keep = _in_area(area, cover, level, t.ra, t.dec)
        (; path, layout.etag, rows = length(keep), columns = [_dr3_column(getproperty(t, Symbol(c))[keep]) for c in GAIA_DR3_COLUMNS])
    end
    ids = reduce(vcat, [p.columns[1] for p in parts])
    order = sortperm(ids)
    copies = [k for k in 2:length(order) if ids[order[k]] == ids[order[k - 1]]]
    once = deleteat!(copy(order), copies)
    # one column at a time, its pieces let go as it is joined, as in query_gaia_dr4
    columns = map(GAIA_DR3_COLUMNS) do name
        c = reduce(vcat, [popfirst!(p.columns) for p in parts])
        all(k -> isequal(c[order[k]], c[order[k - 1]]), copies) || throw(ArgumentError("a Gaia DR3 source_id came twice in $(bucket.url), with different values of $name"))
        c[once]
    end
    @info "Gaia DR3: $(length(once)) of the $(sum(p -> p.rows, parts)) sources read are in the area" * (isempty(copies) ? "" : " ($(length(copies)) repeated rows left out)")
    return (; columns = NamedTuple{Tuple(Symbol.(GAIA_DR3_COLUMNS))}(Tuple(columns)), units = copy(_GAIA_DR3_UNITS),
            files = [(; p.path, p.etag, p.rows) for p in parts], bucket, rows = length(once))
end
