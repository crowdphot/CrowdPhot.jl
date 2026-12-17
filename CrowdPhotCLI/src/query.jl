# The `query` stage (docs/src/cli/query.md): the astrometric reference's catalog for the run's area, fetched by
# CrowdPhot.Sky (Gaia DR3 from a public bucket of Amazon S3 or a TAP service, Gaia DR4 from a mirror of its bulk download)
# and written as a Parquet file in row groups of whole HEALPix pixels.

const QUERY_KEYS = ("area", "margin", "level", "where", "concurrency", "cache")
const CATALOG_VERSION = 1

"The function that runs one TAP query (`CrowdPhot.Sky.tap_request`); the tests put a fake service here."
const TAP_REQUEST = Ref{Any}(tap_request)

"The function that makes one request of Gaia DR3's S3 bucket (`CrowdPhot.Sky.s3_request`); the tests put a fake bucket here."
const S3_REQUEST = Ref{Any}(CrowdPhot.Sky.s3_request)

"The function that downloads one file of Gaia DR4's mirror (`CrowdPhot.Sky.download_file`); the tests put a fake mirror here."
const DR4_DOWNLOAD = Ref{Any}(CrowdPhot.Sky.download_file)

# `[query].area`: a cone or a polygon, as a shape and as recorded.
function _query_area(a, table = "query")
    form = "{cone = [ra, dec, radius]} (degrees, degrees, arcmin) or {polygon = [[ra, dec], ...]} (degrees)"
    a isa AbstractDict || cli_error("[$table].area must be $form, not $(repr(a))")
    check_keys(a, "$table.area", ("cone", "polygon"))
    check_conflicts(a, "$table.area", (("cone", "polygon"),))
    isempty(a) && cli_error("[$table].area must be $form")
    num(x) = x isa Real && !(x isa Bool)
    try
        if haskey(a, "cone")
            c = a["cone"]
            (c isa AbstractVector && length(c) == 3 && all(num, c)) || cli_error("[$table.area].cone must be [ra, dec, radius] (degrees, degrees, arcmin), not $(repr(c))")
            return SkyCone(c[1], c[2], c[3] / 60), Dict{String, Any}("cone" => Float64.(c))
        end
        p = a["polygon"]
        (p isa AbstractVector && all(v -> v isa AbstractVector && length(v) == 2 && all(num, v), p)) ||
            cli_error("[$table.area].polygon must be [[ra, dec], ...] (degrees), not $(repr(p))")
        return SkyPolygon(Float64[v[1] for v in p], Float64[v[2] for v in p]), Dict{String, Any}("polygon" => [Float64.(v) for v in p])
    catch err
        err isa ArgumentError || rethrow()
        cli_error("[$table].area: $(err.msg)")
    end
end

"""
    query_settings(cfg) -> (settings, options)

The `query` stage's settings: the reference to fetch (`[astrometry.reference.gaia_dr4]` or `gaia_dr3`, without a
`file`), and `[query]`.  Its recorded options are `[query]`'s, defaults included, without `margin` when `area` is set
(it then has no effect), and without `cache` (where DR4's files are kept, which does not change the catalog).
"""
function query_settings(cfg::Config)
    ref = astrometry_reference(cfg)
    ref === nothing && cli_error("query fetches the astrometric reference's catalog, and the run has no reference: configure [astrometry.reference.gaia_dr4]")
    kind, rt = ref
    haskey(GAIA_REFERENCES, kind) || cli_error("query fetches Gaia ([astrometry.reference.gaia_dr4] or gaia_dr3); [astrometry.reference.$kind] has nothing to fetch")
    check_keys(rt, "astrometry.reference.$kind", GAIA_REFERENCES[kind].keys)
    haskey(rt, "file") && cli_error("[astrometry.reference.$kind].file is set: that file is the catalog, and there is nothing to fetch")
    dr4 = kind == "gaia_dr4"
    t = subtable(cfg, "query")
    check_keys(t, "query", QUERY_KEYS)
    level = setting(t, "query", "level", Int; default = 10)
    if dr4
        6 <= level <= 12 || cli_error("[query].level must be 6 to 12 for Gaia DR4 (its files are regions as deep as level 6), not $level")
    else
        0 <= level <= 12 || cli_error("[query].level must be 0 to 12 (Gaia's source_id encodes level-12 pixels), not $level")
    end
    margin = setting(t, "query", "margin", Float64; default = 1.0)
    0 <= margin < 5400 || cli_error("[query].margin must be 0 or more arcmin, and under 90 degrees, not $margin")
    where = setting(t, "query", "where", String)
    where !== nothing && isempty(strip(where)) && cli_error("[query].where is empty: leave it out for no condition")
    dr4 && where !== nothing && cli_error("[query].where is an ADQL condition for a TAP service; Gaia DR4 is read from files, so cut it with the reference's own keys instead")
    # the source: the one asked for, or one that can do what [query] asks
    source = reference_source(kind, rt)
    source == "s3" && where !== nothing && cli_error("[query].where is an ADQL condition, which [astrometry.reference.$kind].source = \"s3\" can't apply: set source = \"tap\", or leave source out")
    source = something(source, dr4 ? "flatiron" : where === nothing ? "s3" : "tap")
    cache = setting(t, "query", "cache", String)
    source == "tap" && cache !== nothing && cli_error("[query].cache is where downloaded files are kept, and the TAP service$(where === nothing ? "" : ", which [query].where needs,") gives none: leave it out")
    cache = source == "tap" ? nothing : joinpath(cache === nothing ? joinpath(run_dir(cfg), "query", "cache") : resolve_path(cfg, cache), kind)
    concurrency = setting(t, "query", "concurrency", Int; default = (s3 = 8, tap = 4, flatiron = 2)[Symbol(source)])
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
    return (; kind, source, level, margin, where, concurrency, cache, shape, loader), Dict{String, Any}("query" => options)
end

# Whether the run uses `query`: it has a [query] table, or a Gaia reference that is not a file of its own.
function query_used(cfg::Config)
    subtable(cfg, "query") === nothing || return true
    return any(keys(GAIA_REFERENCES)) do kind
        r = subtable(cfg, "astrometry.reference.$kind")
        r !== nothing && !haskey(r, "file")
    end
end

# What the area is made from, when it is the images' footprints: each image file's content (through the run's image
# index, which rereads a file only when its size or modification time changed), and the loader's settings that decide
# the footprints.
function query_inputs(ctx, u)
    ctx.settings.shape === nothing || return Dict{String, Any}()
    l = ctx.settings.loader
    inputs = image_inputs(image_hashes(ctx.run_dir, read_images(ctx.cfg)))
    inputs["loader"] = toml_hash(Dict{String, Any}("loader" => l.loader, "science" => something(l.science, "")))
    return inputs
end

function image_footprint(loader, im::ImageEntry)
    image_available(im) || cli_error("image $(im.name): the file $(repr(im.path)) is not found")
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
    r, about, record = _query_source(Val(Symbol(s.source)), s, area)
    groups = gaia_row_groups(r.columns.source_id)
    epoch = s.kind == "gaia_dr4" ? CrowdPhot.Sky.GAIA_DR4_EPOCH : CrowdPhot.Sky.GAIA_DR3_EPOCH
    meta = merge(Dict{String, String}("catalog" => s.kind, "format_version" => string(CATALOG_VERSION), "source" => s.source, "area" => area_text,
                                      "healpix_level" => string(s.level), "rows" => string(r.rows), "queried" => _iso(started), "epoch" => string(epoch),
                                      "row_groups" => _json_groups(groups)), about)
    write_catalog(joinpath(dir, "catalog.parquet"), r.columns; r.units, meta, row_groups = [g.rows for g in groups], statistics = ["source_id"])
    @info "query: $(r.rows) sources in $(length(groups)) row groups"
    return Dict{String, Any}("query" => merge(Dict{String, Any}("catalog" => s.kind, "format_version" => CATALOG_VERSION, "source" => s.source, "healpix_level" => s.level,
                                                                "area" => area_record, "rows" => r.rows, "queried" => _iso(started), "row_groups" => length(groups)), about, record))
end

# The catalog from one source: its result, and what is recorded of where it came from, as strings for both the
# catalog's metadata and the record, and for the record only.
function _query_source(::Val{:tap}, s, area)
    s.where === nothing || @info "query: from the TAP service, which [query].where needs"
    r = query_gaia_dr3(area; s.level, s.where, s.concurrency, request = TAP_REQUEST[])
    about = Dict("service" => r.service.url, "table" => r.service.table)
    s.where === nothing || (about["where"] = s.where)
    return r, about, Dict{String, Any}("adql" => Dict{String, Any}("count" => r.adql.count, "fetch" => r.adql.fetch), "ranges" => [[a, b, n] for (a, b, n) in r.ranges])
end

function _query_source(::Val{:s3}, s, area)
    r = try
        query_gaia_dr3_s3(area; s.cache, s.level, s.concurrency, request = S3_REQUEST[])
    catch err
        err isa CrowdPhot.Sky.TAPError || rethrow()
        cli_error("Gaia DR3 could not be read from its Amazon S3 bucket: $(err.msg). The parts already downloaded are kept, so running query again goes on from there; or set [astrometry.reference.$(s.kind)].source = \"tap\" to use MAST's TAP service")
    end
    return r, Dict("service" => r.bucket.url), Dict{String, Any}("index" => r.bucket.index, "files" => [Dict{String, Any}("path" => f.path, "etag" => f.etag, "rows" => f.rows) for f in r.files])
end

function _query_source(::Val{:flatiron}, s, area)
    r = query_gaia_dr4(area; s.cache, s.level, s.concurrency, download = DR4_DOWNLOAD[])
    return r, Dict("service" => r.mirror.url), Dict{String, Any}("index" => r.mirror.index, "files" => [Dict{String, Any}("path" => f.path, "md5" => f.md5, "rows" => f.rows) for f in r.files])
end

register_stage!(Stage(name = "query", table = "query", used = query_used, settings = query_settings,
                      units = ctx -> [Unit(ctx.settings.kind, joinpath(stage_dir(ctx.run_dir, ctx.stage), ctx.settings.kind))],
                      inputs = query_inputs, run = query_run))
