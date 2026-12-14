# Gaia DR4 for an area of any size, from a mirror of the release's bulk download: its `gaia_source` is split into
# Parquet files by nested HEALPix region (`data/region=<name>/sector_<k>/GaiaSource_*.parquet`), listed with their MD5
# sums in the mirror's `_MD5SUM.txt`.  The files an area needs are downloaded (once, into a cache), read, and cut to
# the area by position.  DR4's `source_id` encodes the level-12 nested HEALPix pixel as DR3's does, so the catalog is
# written and read by `source_id` ranges as DR3's is.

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
    download_file(url, path; timeout = 3600)

Download `url` to `path`, through `path * ".part"`, so that `path` exists only when the whole file arrived.  With
`CROWDPHOT_OFFLINE` set, it is an error, not a download.
"""
function download_file(url::AbstractString, path::AbstractString; timeout::Real = 3600)
    _offline() && throw(ArgumentError("downloading $url needs the network, and CROWDPHOT_OFFLINE forbids it"))
    mkpath(dirname(path))
    part = path * ".part"
    try
        Downloads.download(url, part; timeout)
    catch err
        rm(part; force = true)
        err isa Downloads.RequestError && throw(TAPError("$url: $(err.message)", err.response.status == 0 || err.response.status >= 500))
        rethrow()
    end
    mv(part, path; force = true)
    return path
end

# A column as the catalog keeps it: floats as Float64 with NaN for null, the flag as Bool with false for null (DR4 has
# it null exactly where `ruwe` is null, and a reference cut on `ruwe` drops those), source_id as Int64.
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

1. The mirror's index (`mirror.index`) read from `cache`, or downloaded into it.
2. The nested HEALPix pixels at `level` that cover the area grown by `pad` (degrees; 1′ by default, more than a
   level-12 pixel's radius, so that a source whose `source_id` encodes a pixel a little away from its position is
   still found, as [`query_gaia_dr3`](@ref) explains), and the index's files whose regions hold them.
3. Each file not in `cache` (at its path in the mirror) downloaded, `concurrency` at a time.  A file in `cache` is
   used as it is: the release's files do not change.  A transient failure is tried again, `attempts` times in all,
   waiting `wait` seconds and twice as long each time after.
4. Each file's columns ([`GAIA_DR4_COLUMNS`](@ref)) read (`CrowdPhot.read_catalog`, which needs Parquet2 loaded):
   floats as Float64 with NaN for null, `unreliable_astrometry` with false for null (it is null exactly where
   `ruwe` is, which a reference's `ruwe_max` cut drops).
5. Filtered to the area by position, checked that every `source_id` is unique, and sorted by `source_id`.

`download(url, path)` fetches one file ([`download_file`](@ref)).

Returns `(; columns, units, files, mirror, rows)`: the catalog as a NamedTuple of vectors, each column's unit, the
files read as `(; path, md5, rows)` (rows before filtering; `md5` as the index gives it), the mirror, and the row count.
"""
function query_gaia_dr4(area::SkyArea; cache::AbstractString, mirror = GAIA_DR4_FLATIRON, level::Integer = 10, pad::Real = 1 / 60,
                        concurrency::Integer = 2, download = download_file, attempts::Integer = 5, wait::Real = 2.0)
    6 <= level <= 12 || throw(ArgumentError("level must be 6 to 12 (DR4's regions are as deep as level 6), not $level"))
    concurrency >= 1 || throw(ArgumentError("concurrency must be at least 1"))
    attempts >= 1 || throw(ArgumentError("attempts must be at least 1"))
    url(p) = rstrip(mirror.url, '/') * "/" * p
    fetch(p) = (dest = joinpath(cache, p); isfile(dest) ? dest :
                _with_retries(() -> download(url(p), dest), "the download of $(url(p))"; attempts, wait))
    index = gaia_dr4_index(read(fetch(mirror.index), String))
    isempty(index) && throw(ArgumentError("the Gaia DR4 index $(url(mirror.index)) lists no region files"))
    cover = healpix_cover(area, level; pad)
    files = gaia_dr4_files(index, keys(cover), level)
    @info "Gaia DR4: $(length(cover)) level-$level HEALPix pixels in $(length(files)) file$(length(files) == 1 ? "" : "s") of $(mirror.url)"
    paths = _each(f -> fetch(f.path), files, concurrency)
    parts = map(paths) do path
        t, _ = parentmodule(@__MODULE__).read_catalog(path; columns = GAIA_DR4_COLUMNS)
        missing_cols = setdiff(Symbol.(GAIA_DR4_COLUMNS), keys(t))
        isempty(missing_cols) || throw(ArgumentError("the Gaia DR4 file $path has no column $(join(missing_cols, ", "))"))
        NamedTuple{Tuple(Symbol.(GAIA_DR4_COLUMNS))}(Tuple(_dr4_column(c, getproperty(t, Symbol(c))) for c in GAIA_DR4_COLUMNS))
    end
    counts = [length(p.source_id) for p in parts]
    columns = isempty(parts) ? [c == "source_id" ? Int64[] : c == "unreliable_astrometry" ? Bool[] : Float64[] for c in GAIA_DR4_COLUMNS] :
              [reduce(vcat, [getproperty(p, Symbol(c)) for p in parts]) for c in GAIA_DR4_COLUMNS]
    ids = columns[1]
    keep = _in_area(area, cover, level, columns[2], columns[3])
    allunique(ids[keep]) || throw(ArgumentError("a Gaia DR4 source_id came twice in the files read"))
    order = sortperm(ids[keep])
    columns = [c[keep][order] for c in columns]
    @info "Gaia DR4: $(length(order)) of the $(sum(counts; init = 0)) sources read are in the area"
    return (; columns = NamedTuple{Tuple(Symbol.(GAIA_DR4_COLUMNS))}(Tuple(columns)), units = copy(_GAIA_DR4_UNITS),
            files = [(; path = f.path, md5 = f.md5, rows = n) for (f, n) in zip(files, counts)], mirror, rows = length(order))
end
