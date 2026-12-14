# Gaia DR3 for an area of any size, by ranges of `source_id`: Gaia's `source_id` is 2^35 times the source's level-12
# nested HEALPix pixel plus a smaller number, so a level-N pixel p is exactly the source_ids from p 2^(59 - 2N) to
# (p + 1) 2^(59 - 2N), and ranges of the table's key are fast to count and fetch, where a region is slow.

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
