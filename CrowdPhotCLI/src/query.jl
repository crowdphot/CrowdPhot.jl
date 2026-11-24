# The `query` stage (docs/src/cli/query.md): the astrometric reference's catalog for the run's area, fetched from a
# TAP service by CrowdPhot.Sky and written as a Parquet file in row groups of whole HEALPix pixels.

const QUERY_KEYS = ("area", "margin", "level", "where", "concurrency")
const GAIA_DR3_KEYS = ("file", "epoch", "g_max", "ruwe_max", "isolation")
const GENERIC_LOADER_KEYS = ("science", "band_key", "time_key", "start_time_key", "exposure_time_key", "saturate_key", "zeropoint", "bad_pixels",
                             "errors")
const CATALOG_VERSION = 1

"The function that runs one TAP query (`CrowdPhot.Sky.tap_request`); the tests put a fake service here."
const TAP_REQUEST = Ref{Any}(tap_request)

# `[query].area`: a cone or a polygon, as a shape and as recorded.
function _query_area(a)
    form = "{cone = [ra, dec, radius]} (degrees, degrees, arcmin) or {polygon = [[ra, dec], ...]} (degrees)"
    a isa AbstractDict || cli_error("[query].area must be $form, not $(repr(a))")
    check_keys(a, "query.area", ("cone", "polygon"))
    check_conflicts(a, "query.area", (("cone", "polygon"),))
    isempty(a) && cli_error("[query].area must be $form")
    num(x) = x isa Real && !(x isa Bool)
    try
        if haskey(a, "cone")
            c = a["cone"]
            (c isa AbstractVector && length(c) == 3 && all(num, c)) || cli_error("[query.area].cone must be [ra, dec, radius] (degrees, degrees, arcmin), not $(repr(c))")
            return SkyCone(c[1], c[2], c[3] / 60), Dict{String, Any}("cone" => Float64.(c))
        end
        p = a["polygon"]
        (p isa AbstractVector && all(v -> v isa AbstractVector && length(v) == 2 && all(num, v), p)) ||
            cli_error("[query.area].polygon must be [[ra, dec], ...] (degrees), not $(repr(p))")
        return SkyPolygon(Float64[v[1] for v in p], Float64[v[2] for v in p]), Dict{String, Any}("polygon" => [Float64.(v) for v in p])
    catch err
        err isa ArgumentError || rethrow()
        cli_error("[query].area: $(err.msg)")
    end
end

# The loader's settings that decide an image's footprint: the loader, and the generic FITS loader's science HDU (read
# whatever `loader` is, since with "auto" any file may be a FITS image).
function _footprint_settings(cfg::Config)
    s = images_settings(cfg)
    t = subtable(cfg, "images.generic_fits")
    check_keys(t, "images.generic_fits", GENERIC_LOADER_KEYS)
    sci = t === nothing ? nothing : get(t, "science", nothing)
    (sci === nothing || sci isa String || (sci isa Integer && !(sci isa Bool) && sci >= 1)) ||
        cli_error("[images.generic_fits].science must be an HDU's name or its number (from 1), not $(repr(sci))")
    return (; s.loader, science = sci)
end

"""
    query_settings(cfg) -> (settings, options)

The `query` stage's settings: the reference to fetch (`[astrometry.reference.gaia_dr3]`, without a `file`), and
`[query]`.  Its recorded options are `[query]`'s, defaults included, without `margin` when `area` is set (it then
has no effect).
"""
function query_settings(cfg::Config)
    ref = astrometry_reference(cfg)
    ref === nothing && cli_error("query fetches the astrometric reference's catalog, and the run has no reference: configure [astrometry.reference.gaia_dr3]")
    kind, rt = ref
    kind == "gaia_dr3" || cli_error("query fetches Gaia DR3 ([astrometry.reference.gaia_dr3]); [astrometry.reference.$kind] has nothing to fetch")
    check_keys(rt, "astrometry.reference.gaia_dr3", GAIA_DR3_KEYS)
    haskey(rt, "file") && cli_error("[astrometry.reference.gaia_dr3].file is set: that file is the catalog, and there is nothing to fetch")
    t = subtable(cfg, "query")
    check_keys(t, "query", QUERY_KEYS)
    level = setting(t, "query", "level", Int; default = 10)
    0 <= level <= 12 || cli_error("[query].level must be 0 to 12 (Gaia's source_id encodes level-12 pixels), not $level")
    margin = setting(t, "query", "margin", Float64; default = 1.0)
    0 <= margin < 5400 || cli_error("[query].margin must be 0 or more arcmin, and under 90 degrees, not $margin")
    where = setting(t, "query", "where", String)
    where !== nothing && isempty(strip(where)) && cli_error("[query].where is empty: leave it out for no condition")
    concurrency = setting(t, "query", "concurrency", Int; default = 4)
    concurrency >= 1 || cli_error("[query].concurrency must be at least 1, not $concurrency")
    options = Dict{String, Any}("level" => level)
    where === nothing || (options["where"] = where)
    shape = nothing
    if t !== nothing && haskey(t, "area")
        shape, options["area"] = _query_area(t["area"])
        haskey(t, "margin") && @warn "[query].margin has no effect: [query].area is set, and the margin is around the images' footprints"
        loader = nothing
    else
        options["margin"] = margin
        loader = _footprint_settings(cfg)
    end
    return (; kind, level, margin, where, concurrency, shape, loader), Dict{String, Any}("query" => options)
end

# Whether the run uses `query`: it has a [query] table, or a Gaia reference that is not a file of its own.
function query_used(cfg::Config)
    subtable(cfg, "query") === nothing || return true
    r = subtable(cfg, "astrometry.reference.gaia_dr3")
    return r !== nothing && !haskey(r, "file")
end

# What the area is made from, when it is the images' footprints: the images, by name (an image's identity in a run,
# docs/src/cli/images.md), as a set, and the loader's settings that decide the footprints.  Not the files' contents:
# reading every image's WCS would cost each invocation, a finished one included, a fraction of a second per image.
function query_inputs(ctx, u)
    ctx.settings.shape === nothing || return Dict{String, Any}()
    names = sort!([im.name for im in read_images(ctx.cfg)])
    l = ctx.settings.loader
    return Dict{String, Any}("images" => toml_hash(Dict{String, Any}("names" => names, "loader" => l.loader, "science" => something(l.science, ""))))
end

function image_footprint(loader, im::ImageEntry)
    isfile(im.path) || cli_error("image $(im.name): the file $(repr(im.path)) is not found")
    md = try
        CrowdPhot.load_metadata(im.path; loader = Symbol(loader.loader), generic_fits = (; loader.science))
    catch err
        err isa InterruptException && rethrow()
        cli_error("image $(im.name) ($(im.path)): its footprint can't be read: $(sprint(showerror, err))")
    end
    md.to_sky === nothing && cli_error("image $(im.name) ($(im.path)): its footprint can't be read: the file has no WCS")
    return md
end

"""
    gaia_row_groups(source_id; level = 8, max_rows = 100_000) -> Vector{NamedTuple}

Row groups of whole HEALPix pixels for a catalog sorted by Gaia `source_id`: one per level-`level` pixel with
sources, or, where a pixel holds more than `max_rows`, one per child (recursively) down to level 12.  Each is
`(; level, pixel, first, stop, rows)`: its pixel, its `source_id` range `[first, stop)`, and its rows of the catalog.
"""
function gaia_row_groups(ids::AbstractVector{<:Integer}; level::Integer = 8, max_rows::Integer = 100_000)
    issorted(ids) || throw(ArgumentError("the catalog must be sorted by source_id"))
    groups = NamedTuple{(:level, :pixel, :first, :stop, :rows), Tuple{Int, Int, Int64, Int64, UnitRange{Int}}}[]
    function add(l, p, rows)
        isempty(rows) && return
        lo, hi = gaia_source_range(l, p)
        if length(rows) <= max_rows || l == 12
            push!(groups, (; level = l, pixel = p, first = lo, stop = hi, rows))
        else
            for c in (4p):(4p + 3)
                a, b = gaia_source_range(l + 1, c)
                add(l + 1, c, (first(rows) - 1) .+ (searchsortedfirst(view(ids, rows), a):(searchsortedfirst(view(ids, rows), b) - 1)))
            end
        end
    end
    i = 1
    while i <= length(ids)
        p = gaia_pixel(ids[i], level)
        j = searchsortedfirst(ids, gaia_source_range(level, p)[2]) - 1
        add(level, p, i:j)
        i = j + 1
    end
    return groups
end

_json_groups(groups) = "[" * join(("{\"level\": $(g.level), \"pixel\": $(g.pixel), \"source_id_first\": $(g.first), \"source_id_stop\": $(g.stop), \"rows\": $(length(g.rows))}"
                                   for g in groups), ", ") * "]"

function query_run(ctx, u, dir)
    s = ctx.settings
    if s.shape === nothing
        images = read_images(ctx.cfg)
        @info "query: reading the footprints of $(length(images)) images"
        polygons = [footprint_polygon(image_footprint(s.loader, im)) for im in images]
        area = SkyArea(polygons; margin = s.margin / 60)
        area_record = Dict{String, Any}("margin" => s.margin, "footprints" => [Dict{String, Any}("image" => im.name, "ra" => p.ra, "dec" => p.dec)
                                                                                for (im, p) in zip(images, polygons)])
        area_text = "the footprints of $(length(images)) image$(length(images) == 1 ? "" : "s"), grown by $(s.margin) arcmin"
    else
        area = SkyArea(s.shape)
        area_record = ctx.options["query"]["area"]
        area_text = s.shape isa SkyCone ? "the cone of $(s.shape.radius * 60) arcmin around ($(s.shape.ra), $(s.shape.dec))" :
                    "the polygon $(join(("($r, $d)" for (r, d) in zip(s.shape.ra, s.shape.dec)), ", "))"
    end
    started = Dates.now(Dates.UTC)
    r = query_gaia_dr3(area; s.level, s.where, s.concurrency, request = TAP_REQUEST[])
    groups = gaia_row_groups(r.columns.source_id)
    meta = Dict{String, String}("catalog" => s.kind, "format_version" => string(CATALOG_VERSION), "service" => r.service.url, "table" => r.service.table,
                                "area" => area_text, "healpix_level" => string(s.level), "rows" => string(r.rows), "queried" => _iso(started),
                                "row_groups" => _json_groups(groups))
    s.where === nothing || (meta["where"] = s.where)
    write_catalog(joinpath(dir, "catalog.parquet"), r.columns; r.units, meta, row_groups = [g.rows for g in groups], statistics = ["source_id"])
    @info "query: $(r.rows) sources in $(length(groups)) row groups"
    q = Dict{String, Any}("catalog" => s.kind, "format_version" => CATALOG_VERSION, "service" => r.service.url, "table" => r.service.table,
                          "healpix_level" => s.level, "area" => area_record, "rows" => r.rows, "queried" => _iso(started), "row_groups" => length(groups),
                          "adql" => Dict{String, Any}("count" => r.adql.count, "fetch" => r.adql.fetch),
                          "ranges" => [[a, b, n] for (a, b, n) in r.ranges])
    s.where === nothing || (q["where"] = s.where)
    return Dict{String, Any}("query" => q)
end

register_stage!(Stage(name = "query", table = "query", used = query_used, settings = query_settings,
                      units = ctx -> [Unit(ctx.settings.kind, joinpath(stage_dir(ctx.run_dir, ctx.stage), ctx.settings.kind))],
                      inputs = query_inputs, run = query_run))
