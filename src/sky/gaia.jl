# Gaia DR3 and DR4 for an area of any size.  Gaia's `source_id` (made the same way in both releases, though a source's
# identifier may differ between them) is 2^35 times the source's
# level-12 nested HEALPix pixel plus a smaller number, so a level-N pixel p is exactly the source_ids from
# p 2^(59 - 2N) to (p + 1) 2^(59 - 2N).
#
# DR3 is fetched from a TAP service by ranges of `source_id`: ranges of the table's key are fast to count and fetch,
# where a region is slow.

"""
A TAP service holding Gaia DR3's `gaia_source`: its base `url` and the table's name there.
"""
const GAIA_DR3_MAST = (url = "https://mast.stsci.edu/vo-tap/api/v0.1/gaiadr3", table = "dbo.gaia_source")

"The columns of Gaia DR3 a query fetches: identifier, astrometry with its errors and correlations, photometry, RUWE."
const GAIA_DR3_COLUMNS = ["source_id", "ra", "dec", "parallax", "pmra", "pmdec",
                          "ra_error", "dec_error", "parallax_error", "pmra_error", "pmdec_error",
                          "ra_dec_corr", "ra_parallax_corr", "ra_pmra_corr", "ra_pmdec_corr", "dec_parallax_corr",
                          "dec_pmra_corr", "dec_pmdec_corr", "parallax_pmra_corr", "parallax_pmdec_corr", "pmra_pmdec_corr",
                          "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "ruwe"]

"Gaia DR3's reference epoch, the Julian year (TCB) of its positions."
const GAIA_DR3_EPOCH = 2016.0

"The `source_id` range of the nested HEALPix pixel `p` at `level` (12 or less): `[first, stop)`."
gaia_source_range(level::Integer, p::Integer) = (s = 59 - 2level; (Int64(p) << s, Int64(p + 1) << s))

"""
    gaia_source_ranges(pixels, level) -> Vector{Tuple{Int64, Int64}}

The `source_id` ranges `[first, stop)` of the nested HEALPix `pixels` at `level` (any order, repeats allowed), runs of
consecutive pixels merged into one range: in a catalog sorted by `source_id`, the rows those pixels hold.
"""
gaia_source_ranges(pixels, level::Integer) =
    [(gaia_source_range(level, first(r))[1], gaia_source_range(level, last(r))[2]) for r in healpix_ranges(collect(pixels))]

"The nested HEALPix pixel at `level` (12 or less) that a Gaia `source_id` encodes."
gaia_pixel(source_id::Integer, level::Integer) = Int(source_id >> (59 - 2level))

# Which sources (`ra`, `dec`, degrees) are in `area`, by position: a source is looked up in the area's `cover` (from
# `healpix_cover` at `level`) by the pixel it lies in, not its identifier's.
function _in_area(area::SkyArea, cover, level, ra, dec)
    reach = deg2rad(area.margin)
    return map(eachindex(ra)) do i
        x = sky_vector(ra[i], dec[i])
        shapes = get(cover, healpix_pixel(level, x[3], atan(x[2], x[1])), nothing)
        shapes !== nothing && any(s -> _within(area.shapes[s], x, reach), shapes)
    end
end

# One query, tried again after a transient failure, waiting longer each time.
function _with_retries(f, what; attempts, wait)
    for k in 1:attempts
        try
            return f()
        catch err
            (err isa TAPError && err.transient && k < attempts) || rethrow()
            w = wait * 2^(k - 1)
            @warn "$what failed ($(err.msg)); trying again in $(round(w; digits = 1)) s ($k of $(attempts - 1) retries)"
            sleep(w)
        end
    end
end

# asyncmap that starts nothing more once one item failed, and rethrows that failure itself, not wrapped.
function _each(f, items, ntasks)
    failed = Ref(false)
    out = asyncmap(items; ntasks) do x
        failed[] && return nothing
        try
            f(x)
        catch err
            err isa InterruptException && rethrow()
            failed[] = true
            CapturedException(err, catch_backtrace())
        end
    end
    i = findfirst(x -> x isa CapturedException, out)
    i === nothing || throw(out[i].ex)
    return out
end

"""
    query_gaia_dr3(area; level = 10, where = nothing, concurrency = 4, service = GAIA_DR3_MAST, request = tap_request,
                   limit = 100_000, pad = 1/60, attempts = 5, wait = 2.0) -> NamedTuple

Every Gaia DR3 source in `area` (a [`SkyArea`](@ref)), from a TAP service, by ranges of `source_id`:

1. The nested HEALPix pixels at `level` that cover the area grown by `pad` (degrees), as runs of consecutive pixels:
   each a range of `source_id`.  A `source_id` encodes the pixel of the position the source had when the identifier
   was made, which can differ a little from its DR3 position: of 29,868 sources in a Galactic bulge field (2026-11-17),
   168 were outside the level-12 pixel their identifier encodes, all within 49″ of its center.  The default `pad`,
   1′, is more than a level-12 pixel's radius (54″), so that such a source near the area's edge is still fetched.
2. Each run's rows counted per pixel by the service (one grouped count); a pixel over `limit` (the service's rows
   per query) counted per child at the next level, down to level 12.  The counts are packed into ranges of at most
   `limit` rows.
3. Each range's columns ([`GAIA_DR3_COLUMNS`](@ref)) fetched, `concurrency` queries at a time.
4. Checked: each range returns exactly the rows it counted, and every `source_id` is unique.  Any failure throws.
5. Filtered to the area by position, and sorted by `source_id`.

`where` is an extra ADQL condition, applied to the counts and the fetches alike.  A transient failure
([`TAPError`](@ref)) is tried again, `attempts` times in all, waiting `wait` seconds and twice as long each time
after.  `request(url, adql)` runs one query and returns its VOTable ([`tap_request`](@ref)).

Returns `(; columns, units, ranges, adql, service, rows)`: the catalog as a NamedTuple of vectors, each column's unit
as the service gave it, the ranges fetched as `(first, stop, rows)` (rows counted before filtering), the ADQL of the
count and the fetch with `{first}`, `{stop}` and `{shift}` for the numbers, the service, and the row count.
"""
function query_gaia_dr3(area::SkyArea; level::Integer = 10, where::Union{Nothing, AbstractString} = nothing, concurrency::Integer = 4,
                        service = GAIA_DR3_MAST, request = tap_request, limit::Integer = 100_000, pad::Real = 1 / 60,
                        attempts::Integer = 5, wait::Real = 2.0)
    0 <= level <= 12 || throw(ArgumentError("level must be 0 to 12 (source_id encodes level-12 pixels), not $level"))
    concurrency >= 1 || throw(ArgumentError("concurrency must be at least 1"))
    attempts >= 1 || throw(ArgumentError("attempts must be at least 1"))
    cond = where === nothing ? "" : " AND ($where)"
    count_adql = "SELECT FLOOR(source_id / {shift}) AS pixel, COUNT(*) AS n FROM $(service.table) WHERE source_id >= {first} AND source_id < {stop}$cond GROUP BY FLOOR(source_id / {shift})"
    fetch_adql = "SELECT $(join(GAIA_DR3_COLUMNS, ", ")) FROM $(service.table) WHERE source_id >= {first} AND source_id < {stop}$cond"
    fill(t, a, b, l) = replace(t, "{first}" => string(a), "{stop}" => string(b), "{shift}" => string(Int64(1) << (59 - 2l)))
    query(adql, what) = _with_retries(() -> read_votable(request(service.url, adql)), what; attempts, wait)

    # the rows of [a, b) per pixel at level l, nonempty pixels only: (first, stop, rows), dense pixels split
    function counts(a, b, l)
        t = query(fill(count_adql, a, b, l), "a count of source_id $a to $b")
        length(t.names) == 2 || throw(TAPError("a count returned $(length(t.names)) columns, not 2", false))
        length(t.columns[1]) < limit || throw(TAPError("a count of source_id $a to $b has $(length(t.columns[1])) pixels, the service's limit: use a coarser level", false))
        cells = Tuple{Int64, Int64, Int}[]
        for (pix, n) in zip(t.columns...)
            isinteger(pix) || throw(TAPError("a count returned pixel $pix, not an integer", false))
            p = Int(pix)
            lo, hi = gaia_source_range(l, p)
            (lo >= a && hi <= b) || throw(TAPError("a count of source_id $a to $b returned pixel $p, outside it", false))
            if n <= limit
                push!(cells, (lo, hi, Int(n)))
            elseif l < 12
                append!(cells, counts(lo, hi, l + 1))
            else
                throw(TAPError("level-12 pixel $p holds $n sources, over the service's $limit rows per query", false))
            end
        end
        return sort!(cells)
    end

    cover = healpix_cover(area, level; pad)
    runs = gaia_source_ranges(keys(cover), level)
    @info "Gaia DR3: $(length(cover)) level-$level HEALPix pixels in $(length(runs)) runs; counting"
    # each run's counts packed into ranges of at most `limit` rows, which together span the run
    ranges = Tuple{Int64, Int64, Int}[]
    for ((a, b), cells) in zip(runs, _each(((a, b),) -> counts(a, b, level), runs, concurrency))
        lo, n = a, 0
        for (clo, _, cn) in cells
            if n + cn > limit
                push!(ranges, (lo, clo, n))
                lo, n = clo, 0
            end
            n += cn
        end
        push!(ranges, (lo, b, n))
    end
    filter!(r -> r[3] > 0, ranges)
    total = sum(r -> r[3], ranges; init = 0)
    @info "Gaia DR3: $total sources in $(length(ranges)) ranges; fetching"

    parts = _each(ranges, concurrency) do (a, b, n)
        t = query(fill(fetch_adql, a, b, level), "a fetch of source_id $a to $b")
        t.names == GAIA_DR3_COLUMNS || throw(TAPError("a fetch returned the columns $(join(t.names, ", ")), not those asked for", false))
        m = length(t.columns[1])
        m == n || throw(TAPError("source_id $a to $b returned $m rows, but $n were counted: the result is incomplete", false))
        all(id -> a <= id < b, t.columns[1]) || throw(TAPError("source_id $a to $b returned a source outside the range", false))
        t
    end
    # nothing in the area: the columns' types and units still come from the service
    isempty(parts) && (parts = [query("SELECT TOP 0 $(join(GAIA_DR3_COLUMNS, ", ")) FROM $(service.table)", "the columns' types")])
    columns = [reduce(vcat, [p.columns[k] for p in parts]) for k in eachindex(GAIA_DR3_COLUMNS)]
    ids = columns[1]
    allunique(ids) || throw(TAPError("a source_id came twice, though the ranges are disjoint", false))
    keep = _in_area(area, cover, level, columns[2], columns[3])
    order = sortperm(ids[keep])
    columns = [c[keep][order] for c in columns]
    units = Dict(n => u for (n, u) in zip(parts[1].names, parts[1].units) if !isempty(u))
    @info "Gaia DR3: $(length(order)) of the $total sources fetched are in the area"
    return (; columns = NamedTuple{Tuple(Symbol.(GAIA_DR3_COLUMNS))}(Tuple(columns)), units, ranges,
            adql = (count = count_adql, fetch = fetch_adql), service, rows = length(order))
end

# Gaia DR4, from a mirror of the release's bulk download: its `gaia_source` is split into Parquet files by nested
# HEALPix region (`data/region=<name>/sector_<k>/GaiaSource_*.parquet`), listed with their MD5 sums in the mirror's
# `_MD5SUM.txt`.  The files an area needs are downloaded (once, into a cache), read, and cut to the area by position,
# so the catalog is written and read by `source_id` ranges as DR3's is.

"""
A mirror of Gaia DR4's `gaia_source` bulk download: its base `url` (the folder holding `data/` and `index`) and the
name of its index, the file listing every file with its MD5 sum.  The default is the Flatiron Institute's (CCA)
public mirror.
"""
const GAIA_DR4_FLATIRON = (url = "https://users.flatironinstitute.org/~gaia/dr4/GaiaSource", index = "_MD5SUM.txt")

"""
The columns of Gaia DR4 a query keeps: DR3's ([`GAIA_DR3_COLUMNS`](@ref), all in DR4's `gaia_source` under the same
names) and DR4's `unreliable_astrometry` flag.
"""
const GAIA_DR4_COLUMNS = [GAIA_DR3_COLUMNS; "unreliable_astrometry"]

"Gaia DR4's reference epoch, the Julian year (TCB) of its positions."
const GAIA_DR4_EPOCH = 2017.5

# The units of DR4's columns (as its datamodel gives them; the mirror's Parquet files carry none).
const _GAIA_DR4_UNITS = Dict("ra" => "deg", "dec" => "deg", "parallax" => "mas", "pmra" => "mas / yr", "pmdec" => "mas / yr",
                             "ra_error" => "mas", "dec_error" => "mas", "parallax_error" => "mas", "pmra_error" => "mas / yr",
                             "pmdec_error" => "mas / yr", "phot_g_mean_mag" => "mag", "phot_bp_mean_mag" => "mag", "phot_rp_mean_mag" => "mag")

"""
    gaia_dr4_region(name) -> (level, pixel)

The nested HEALPix pixel a region of the DR4 bulk download is: `name` is the base pixel (0 to 11) in one hexadecimal
digit, then one base-4 digit per level, the child taken at each (`"2103"` is level 3, pixel `0x2 * 64 + 1 * 16 + 0 * 4 + 3`).
"""
function gaia_dr4_region(name::AbstractString)
    (!isempty(name) && isxdigit(name[1]) && all(c -> c in "0123", name[2:end])) ||
        throw(ArgumentError("$(repr(name)) is not a Gaia DR4 region name (a hexadecimal base pixel, then base-4 digits)"))
    base = parse(Int, name[1:1]; base = 16)
    base < 12 || throw(ArgumentError("$(repr(name)): HEALPix has base pixels 0 to 11, not $base"))
    level = length(name) - 1
    level <= 12 || throw(ArgumentError("$(repr(name)): deeper than level 12"))
    return level, foldl((p, c) -> 4p + (c - '0'), name[2:end]; init = base)
end

"""
    gaia_dr4_index(text) -> Vector{NamedTuple}

The files of the DR4 bulk download's index (`_MD5SUM.txt`: one `<md5>  <path>` per line), each as `(; md5, path,
level, pixel)`: its MD5 sum, its path in the mirror (`data/region=<name>/...`), and its region's HEALPix pixel.  Lines
of files outside `data/region=...` are skipped.
"""
function gaia_dr4_index(text::AbstractString)
    files = NamedTuple{(:md5, :path, :level, :pixel), Tuple{String, String, Int, Int}}[]
    for line in eachline(IOBuffer(text))
        isempty(strip(line)) && continue
        parts = split(strip(line))
        length(parts) == 2 || throw(ArgumentError("the Gaia DR4 index has a line that is not `<md5>  <path>`: $(repr(line))"))
        md5, path = parts[1], lstrip(parts[2], ['.', '/'])
        m = match(r"^data/region=([^/]+)/", path)
        m === nothing && continue
        level, pixel = gaia_dr4_region(m[1])
        push!(files, (; md5 = String(md5), path = String(path), level, pixel))
    end
    return files
end

"""
    gaia_dr4_files(index, pixels, level) -> Vector{NamedTuple}

The files of the DR4 index (from [`gaia_dr4_index`](@ref)) that hold the nested HEALPix `pixels` at `level` (12 or
less): each pixel's region is the one pixel of the index containing it.  The regions are as deep as level 6, so a
pixel at `level` 6 or more is in exactly one; a pixel in none is an error (the index is not the whole sky).
"""
function gaia_dr4_files(index, pixels, level::Integer)
    0 <= level <= 12 || throw(ArgumentError("level must be 0 to 12, not $level"))
    regions = Dict{Tuple{Int, Int}, Vector{Int}}()
    for (k, f) in enumerate(index)
        push!(get!(regions, (f.level, f.pixel), Int[]), k)
    end
    deepest = maximum(f -> f.level, index; init = 0)
    deepest <= level || throw(ArgumentError("the index has regions at level $deepest, deeper than the pixels' level $level"))
    need = Set{Int}()
    for p in pixels
        hit = false
        for l in 0:level
            ks = get(regions, (l, p >> (2 * (level - l))), nothing)
            ks === nothing && continue
            union!(need, ks); hit = true
            break
        end
        hit || throw(ArgumentError("the level-$level HEALPix pixel $p is in no region of the Gaia DR4 index"))
    end
    return index[sort!(collect(need))]
end

"""
    download_file(url, path; timeout = Inf)

Download `url` to `path`, put in place only when the whole file arrived.  A connection that fails, also partway through the
file, and HTTP 5xx and 429 throw a transient [`TAPError`](@ref), any other HTTP error one that is not.  `timeout` limits
the whole download, in seconds (no limit by default, as [`tap_request`](@ref)'s responses, the files are large).  With
`CROWDPHOT_OFFLINE` set, it is an error, not a download.
"""
function download_file(url::AbstractString, path::AbstractString; timeout::Real = Inf)
    _offline() && throw(ArgumentError("downloading $url needs the network, and CROWDPHOT_OFFLINE forbids it"))
    try
        _put_in_place(tmp -> Downloads.download(url, tmp; timeout), path)
    catch err
        err isa Downloads.RequestError || rethrow()
        # a connection cut partway has the status of its headers, 200, and curl's error code
        throw(TAPError("$url: $(err.message)", err.code != 0 || err.response.status >= 500 || err.response.status == 429))
    end
    return path
end

# A file's MD5 sum, as lowercase hex (the form of the DR4 index's sums).
_md5(path) = bytes2hex(open(MD5.md5, path))

# A column as the catalog keeps it: floats as Float64 with NaN for null, the flag as Bool with false for null (DR4 has
# it null only where `ruwe` is null, and a reference cut on `ruwe` drops those), source_id as Int64.
function _dr4_column(name, v)
    if name == "source_id"
        any(ismissing, v) && throw(ArgumentError("a Gaia DR4 file has a null source_id"))
        return Vector{Int64}(v)
    elseif name == "unreliable_astrometry"
        return Bool[coalesce(x, false) for x in v]
    end
    return Float64[x === missing ? NaN : Float64(x) for x in v]
end

"""
    query_gaia_dr4(area; cache, mirror = GAIA_DR4_FLATIRON, level = 10, pad = 1/60, concurrency = 2,
                   download = download_file, attempts = 5, wait = 2.0) -> NamedTuple

Every Gaia DR4 source in `area` (a [`SkyArea`](@ref)), from a mirror of DR4's bulk download (`mirror`, the
Flatiron Institute's by default):

1. The mirror's index (`mirror.index`) downloaded into `cache`, or with `CROWDPHOT_OFFLINE` set read from it.
2. The nested HEALPix pixels at `level` that cover the area grown by `pad` (degrees; 1′ by default, more than a
   level-12 pixel's radius, so that a source whose `source_id` encodes a pixel a little away from its position is
   still found, as [`query_gaia_dr3`](@ref) explains), and the index's files whose regions hold them.
3. Each file not in `cache` (at its path in the mirror) downloaded, `concurrency` at a time, and checked against its
   MD5 sum in the index.  A file in `cache` is used if its sum matches (the release's files do not change), and
   downloaded again if not.  A transient failure, a download whose sum does not match among them, is tried again,
   `attempts` times in all, waiting `wait` seconds and twice as long each time after.
4. Each file's columns ([`GAIA_DR4_COLUMNS`](@ref)) read (`CrowdPhot.read_catalog`, which needs Parquet2 loaded),
   and its sources in the area kept, by position, one file at a time: floats as Float64 with NaN for null,
   `unreliable_astrometry` with false for null (it is null only where `ruwe` is, which a reference's `ruwe_max` cut drops).
5. Checked that every `source_id` is unique, and sorted by `source_id`.

`download(url, path)` fetches one file ([`download_file`](@ref)).

Returns `(; columns, units, files, mirror, rows)`: the catalog as a NamedTuple of vectors, each column's unit, the
files read as `(; path, md5, rows)` (rows before filtering; `md5` as the index gives it, and checked), the mirror, and the row count.
"""
function query_gaia_dr4(area::SkyArea; cache::AbstractString, mirror = GAIA_DR4_FLATIRON, level::Integer = 10, pad::Real = 1 / 60,
                        concurrency::Integer = 2, download = download_file, attempts::Integer = 5, wait::Real = 2.0)
    6 <= level <= 12 || throw(ArgumentError("level must be 6 to 12 (DR4's regions are as deep as level 6), not $level"))
    concurrency >= 1 || throw(ArgumentError("concurrency must be at least 1"))
    attempts >= 1 || throw(ArgumentError("attempts must be at least 1"))
    url(p) = rstrip(mirror.url, '/') * "/" * p
    # a file the index lists is checked against its MD5 sum: one in the cache that fails is downloaded again, and a
    # download that fails is a transient error, tried again.  The index itself has no sum to check, so it is downloaded
    # each time, and the cache's is only for working offline.
    function fetch(p, md5 = nothing)
        dest = joinpath(cache, p)
        if isfile(dest)
            (md5 === nothing ? _offline() : _md5(dest) == lowercase(md5)) && return dest
            md5 === nothing || @warn "Gaia DR4: the cached $dest does not match its MD5 sum in the index; downloading it again"
        end
        _with_retries("the download of $(url(p))"; attempts, wait) do
            _put_in_place(dest) do tmp
                download(url(p), tmp)
                md5 === nothing || (got = _md5(tmp)) == lowercase(md5) || throw(TAPError("$(url(p)): its MD5 sum is $got, not the index's $md5", true))
            end
        end
    end
    index = gaia_dr4_index(read(fetch(mirror.index), String))
    isempty(index) && throw(ArgumentError("the Gaia DR4 index $(url(mirror.index)) lists no region files"))
    cover = healpix_cover(area, level; pad)
    files = gaia_dr4_files(index, keys(cover), level)
    @info "Gaia DR4: $(length(cover)) level-$level HEALPix pixels in $(length(files)) file$(length(files) == 1 ? "" : "s") of $(mirror.url)"
    paths = _each(f -> fetch(f.path, f.md5), files, concurrency)
    parts = map(paths) do path
        t, _ = parentmodule(@__MODULE__).read_catalog(path; columns = GAIA_DR4_COLUMNS)
        missing_cols = setdiff(Symbol.(GAIA_DR4_COLUMNS), keys(t))
        isempty(missing_cols) || throw(ArgumentError("the Gaia DR4 file $path has no column $(join(missing_cols, ", "))"))
        # only the area's sources are kept from each file: a large area's files hold several times as many
        keep = _in_area(area, cover, level, _dr4_column("ra", t.ra), _dr4_column("dec", t.dec))
        (length(keep), [_dr4_column(c, getproperty(t, Symbol(c))[keep]) for c in GAIA_DR4_COLUMNS])
    end
    counts = first.(parts)
    isempty(parts) && (parts = [(0, [c == "source_id" ? Int64[] : c == "unreliable_astrometry" ? Bool[] : Float64[] for c in GAIA_DR4_COLUMNS])])
    ids = reduce(vcat, [p[2][1] for p in parts])
    allunique(ids) || throw(ArgumentError("a Gaia DR4 source_id came twice in the files read"))
    order = sortperm(ids)
    # one column at a time, its pieces let go as it is joined, so that the catalog is not held three times over
    columns = [reduce(vcat, [popfirst!(p[2]) for p in parts])[order] for _ in GAIA_DR4_COLUMNS]
    @info "Gaia DR4: $(length(order)) of the $(sum(counts; init = 0)) sources read are in the area"
    return (; columns = NamedTuple{Tuple(Symbol.(GAIA_DR4_COLUMNS))}(Tuple(columns)), units = copy(_GAIA_DR4_UNITS),
            files = [(; path = f.path, md5 = f.md5, rows = n) for (f, n) in zip(files, counts)], mirror, rows = length(order))
end
