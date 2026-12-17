# The run's astrometry (docs/src/cli/astrometry.md): the `[astrometry]` table, which `photometry image` and `register`
# both read.

const REFERENCE_KINDS = ("gaia_dr3", "gaia_dr4", "catalog", "mean", "image")
const GAIA_DR3_KEYS = ("file", "source", "epoch", "g_max", "ruwe_max", "isolation")
const GAIA_DR4_KEYS = (GAIA_DR3_KEYS..., "unreliable")

# The Gaia references the fits take: each kind's keys and options type, and the sources `query` can fetch it from.
const GAIA_REFERENCES = Dict("gaia_dr3" => (keys = GAIA_DR3_KEYS, type = GaiaDR3Reference, sources = ("s3", "tap")),
                             "gaia_dr4" => (keys = GAIA_DR4_KEYS, type = GaiaDR4Reference, sources = ("flatiron",)))
const ASTROMETRY_KEYS = string.(fieldnames(AstrometryOptions))

"""
    astrometry_reference(cfg) -> Union{Nothing, Tuple{String, Dict}}

The run's astrometric reference, `(kind, table)` from `[astrometry.reference.<kind>]`, or `nothing` without one
(every image's file WCS is then used as it is).  More than one reference is an error.  The table's keys are the
reference's to check.
"""
function astrometry_reference(cfg::Config)
    r = subtable(cfg, "astrometry.reference")
    r === nothing && return nothing
    bad = sort!([k for k in keys(r) if k ∉ REFERENCE_KINDS])
    isempty(bad) || cli_error("unknown reference $(join("[astrometry.reference." .* bad .* "]", ", ")); valid: $(join(REFERENCE_KINDS, ", "))")
    for k in keys(r)
        r[k] isa AbstractDict || cli_error("[astrometry.reference.$k] must be a table, not $(repr(r[k]))")
    end
    length(r) > 1 && cli_error("$(join("[astrometry.reference." .* sort!(collect(keys(r))) .* "]", " and ")) are each a reference: set one of them")
    isempty(r) && return nothing
    k = only(keys(r))
    return (k, r[k])
end

"""
    reference_source(kind, table) -> Union{Nothing, String}

Where `query` is told to fetch the Gaia reference `kind` from: its table's `source`, checked, or `nothing` when unset.
"""
function reference_source(kind, table)
    source = setting(table, "astrometry.reference.$kind", "source", String)
    source === nothing && return nothing
    haskey(table, "file") && cli_error("[astrometry.reference.$kind] has both file and source: file is the catalog itself, and source is where query fetches it from; set one of them")
    valid = GAIA_REFERENCES[kind].sources
    source in valid || cli_error("[astrometry.reference.$kind].source must be $(join(repr.(valid), " or ")), not $(repr(source))")
    return source
end

"""
    astrometry_settings(cfg, stage_table; defaults = Dict()) -> Union{Nothing, NamedTuple}

The astrometry a stage fits, or `nothing` without a reference: `reference` (`GaiaDR3Reference` or `GaiaDR4Reference`,
the reference's keys but its `file` and `source`), `catalog` (the reference's file, or `query`'s output folder, `from_query`), and `options`
(`AstrometryOptions`: the stage's `defaults`, then `[astrometry]`'s keys, then the stage's `[<stage>.astrometry]` over
single keys: `register`'s `max_order` is 5, say), with `record`,
both as the stage records them, and `query`, the command that runs `query` on this configuration (for messages).  So far the fits take a Gaia reference (DR3 or DR4) only.
"""
function astrometry_settings(cfg::Config, stage_table::AbstractString; defaults::AbstractDict = Dict{String, Any}())
    ref = astrometry_reference(cfg)
    top = subtable(cfg, "astrometry")
    check_keys(top, "astrometry", ("reference", ASTROMETRY_KEYS...))
    st = "$stage_table.astrometry"
    over = subtable(cfg, st)
    over !== nothing && haskey(over, "reference") && cli_error("[$st].reference: a run has one reference, set in [astrometry.reference]")
    check_keys(over, st, ASTROMETRY_KEYS)
    ref === nothing && return nothing
    kind, rt = ref
    haskey(GAIA_REFERENCES, kind) || cli_error("[astrometry.reference.$kind] is planned, not supported yet: the astrometric fits take [astrometry.reference.gaia_dr4] or [astrometry.reference.gaia_dr3]")
    check_keys(rt, "astrometry.reference.$kind", GAIA_REFERENCES[kind].keys)
    reference_source(kind, rt)
    reference = _read_options(GAIA_REFERENCES[kind].type, Dict{String, Any}(k => v for (k, v) in rt if k ∉ ("file", "source")), "astrometry.reference.$kind")
    # each table read alone first, so a bad key or value is reported in the table that has it
    base = Dict{String, Any}(top === nothing ? () : (k => v for (k, v) in top if k != "reference"))
    _read_options(AstrometryOptions, base, "astrometry")
    base = merge(Dict{String, Any}(defaults), base)
    over === nothing || _read_options(AstrometryOptions, over, st)
    options = _read_options(AstrometryOptions, merge(base, something(over, Dict{String, Any}())), over === nothing ? "astrometry" : st)
    try
        check_options(options)
    catch err
        err isa ArgumentError || rethrow()
        cli_error("the astrometric fit's options$(over === nothing ? "" : " of [$st]"): $(err.msg)")
    end
    from_query = !haskey(rt, "file")
    catalog = from_query ? joinpath(run_dir(cfg), "query", kind) : resolve_path(cfg, setting(rt, "astrometry.reference.$kind", "file", String))
    record = Dict{String, Any}("astrometry" => options_table(options), "astrometry.reference.$kind" => options_table(reference))
    return (; kind, reference, catalog, from_query, options, record, query = command(cfg, "query"))
end

# The reference catalog's content, an input of every fit that uses it: `query`'s output, by its record's hash, or the
# reference's own file, by its content hash.
function reference_input(a)
    if a.from_query
        finished_record(a.catalog) === nothing && cli_error("the reference catalog is not there: run `$(a.query)` first ($(a.catalog) has no finished output)")
        return Dict{String, Any}("reference $(a.kind)" => input_hash(a.catalog))
    end
    isfile(a.catalog) || cli_error("[astrometry.reference.$(a.kind)].file: the file $(repr(a.catalog)) is not found")
    return Dict{String, Any}("reference $(a.kind)" => file_hash(a.catalog))
end

# The level of the HEALPix pixels an image's reference rows are chosen by, and the fastest proper motion a reference
# star may have (arcsec per year): Barnard's star, the fastest known, moves 10.4.
const REFERENCE_LEVEL = 10
const FASTEST_PROPER_MOTION = 10.5

"""
    reference_catalog(a, image) -> NamedTuple

The rows of the reference catalog (`astrometry_settings`'s `a`) that can fall on `image` (a loader's image or its
metadata): those of the HEALPix pixels its footprint touches, grown by `coarse_rad` and by how far the fastest star
moves between the catalog's epoch and the image's.  `query` writes its catalog in row groups of whole pixels, so only
the groups an image needs are read; a reference file without each group's `source_id` range is read whole.
"""
function reference_catalog(a, image)
    years = abs(2000 + (image.epoch - 51544.5) / 365.25 - a.reference.epoch)      # MJD 51544.5 is J2000.0
    margin = (a.options.coarse_rad + FASTEST_PROPER_MOTION * years) / 3600
    pixels = keys(healpix_cover(SkyArea([footprint_polygon(image)]; margin), REFERENCE_LEVEL))
    return read_reference(a; ranges = "source_id" => gaia_source_ranges(pixels, REFERENCE_LEVEL))
end

"""
    read_reference(a; ranges = nothing) -> NamedTuple

The reference catalog's columns (`astrometry_settings`'s `a`; `ranges` as [`CrowdPhot.read_catalog`](@ref)'s).  A file
that says it is another Gaia release's, as `query`'s do, is an error: its positions would be taken at the wrong epoch.
A file made another way, without `query`'s metadata, can't be checked.
"""
function read_reference(a; ranges = nothing)
    path = a.from_query ? joinpath(a.catalog, "catalog.parquet") : a.catalog
    gaia, meta = read_catalog(path; ranges)
    release = get(meta, "catalog", a.kind)
    haskey(GAIA_REFERENCES, release) && release != a.kind &&
        cli_error("[astrometry.reference.$(a.kind)]: the catalog $(repr(path)) is $release's, whose positions are at another epoch: configure [astrometry.reference.$release]")
    return gaia
end
