# The run's images (docs/src/cli/images.md): the `[images]` table and its list, and an image's name.

"An image of the run: its name (what outputs, records and `--image` call it) and its file."
struct ImageEntry
    name::String
    path::String
end

# The loaders `[images].loader` may name, each with its options table `[images.<loader>]`.
const LOADERS = ("roman", "wfc3ir", "generic_fits")

"""
    images_settings(cfg) -> NamedTuple

The `[images]` table: `list` (the list file, required), `source` (`"files"`, the default: the list's lines are paths;
or `"mast"`: they are the file names of Roman WFI products, streamed from MAST's archive), `data_dir` (`""` without
one; files only) and `loader` (`"auto"`, the default: each file's loader by its content; or a loader's name for every
file; MAST's files are Roman's).  Each loader's own table (`[images.roman]`, `[images.wfc3ir]`,
`[images.generic_fits]`) is that loader's to read.
"""
function images_settings(cfg::Config)
    t = subtable(cfg, "images")
    t === nothing && cli_error("[images] is required: the run's images")
    check_keys(t, "images", ("list", "source", "data_dir", "loader", LOADERS...))
    list = resolve_path(cfg, setting(t, "images", "list", String; required = true))
    source = setting(t, "images", "source", String; default = "files")
    source in ("files", "mast") || cli_error("[images].source must be \"files\" (the list's lines are paths) or \"mast\" (they are the names of Roman WFI files on MAST), not $(repr(source))")
    dd = setting(t, "images", "data_dir", String; default = "")
    source == "mast" && !isempty(dd) && cli_error("[images].data_dir is for local files; with source = \"mast\" the list's lines are file names on MAST")
    loader = setting(t, "images", "loader", String; default = "auto")
    loader in ("auto", LOADERS...) || cli_error("[images].loader must be one of $(join(repr.(("auto", LOADERS...)), ", ")), not $(repr(loader))")
    source == "mast" && !(loader in ("auto", "roman")) && cli_error("[images].loader = $(repr(loader)) can't read MAST's files, which are Roman's: \"auto\" or \"roman\"")
    for k in LOADERS
        haskey(t, k) && !(t[k] isa AbstractDict) && cli_error("[images.$k] must be a table")
    end
    return (; list, source, data_dir = isempty(dd) ? "" : resolve_path(cfg, dd), loader)
end


"""
    read_images(cfg) -> Vector{ImageEntry}

The run's images from `[images].list`, one path per line (blank lines and lines starting with `#` skipped).  With
`[images].data_dir` every path is relative to it (a leading `/` included); without, a relative path is relative to
the configuration's folder.  With `[images].source = "mast"` each line is a file's name on MAST, and its path is
`mast:<name>` (CrowdPhot.Roman's streaming, roman/mast.jl).  Names must be unique, not only digits (which `--image` reads as an index), and not in the
forms of the run's bookkeeping beside each output (`reserved_name`).
"""
function read_images(cfg::Config)
    s = images_settings(cfg)
    isfile(s.list) || cli_error("[images].list: the file $(repr(s.list)) is not found")
    images = ImageEntry[]
    for line in eachline(s.list)
        p = strip(line)
        (isempty(p) || startswith(p, '#')) && continue
        path = s.source == "mast" ? mast_path(p, s.list) :
               isempty(s.data_dir) ? resolve_path(cfg, p) : normpath(joinpath(s.data_dir, lstrip(p, ['/', '\\'])))
        push!(images, ImageEntry(CrowdPhot.image_name(path), path))
    end
    isempty(images) && cli_error("[images].list $(repr(s.list)) lists no images")
    byname = Dict{String, Vector{String}}()
    for im in images
        push!(get!(byname, lowercase(im.name), String[]), im.path)     # in any case: a filesystem may ignore it
    end
    dups = sort!([n for (n, ps) in byname if length(ps) > 1])
    isempty(dups) || cli_error("image names must be unique, ignoring case (a name is the file name without folders or extension): " *
                               join(("$(repr(n)) from $(join(byname[n], ", "))" for n in dups), "; "))
    digits = [im.name for im in images if all(isdigit, im.name)]
    isempty(digits) || cli_error("image names can't be only digits, which --image reads as an index: $(join(repr.(digits), ", "))")
    reserved = [im.path for im in images if reserved_name(im.name)]
    isempty(reserved) || cli_error("image names can't end in .running or .failed, or in .tmp- or .old- and 8 letters or digits, " *
                                   "the names of the run's bookkeeping beside each output: $(join(repr.(reserved), ", "))")
    return images
end

# The path of a line of a MAST image list: `mast:` and the file's name, which is one name, without folders.
function mast_path(line::AbstractString, list::AbstractString)
    occursin(r"[/\\?&#\s]", line) && cli_error("[images].list $(repr(list)): $(repr(line)) is not a file's name; with source = \"mast\" each line is a Roman WFI file's name on MAST, such as r0105501001001001001_0001_wfi02_f213_cal.asdf")
    return CrowdPhot.Roman.MAST_PREFIX * line
end

"""
    image_available(im) -> Bool

Whether the image `im` can be read: its file exists, or it is streamed from MAST (whose files are found when read).
"""
image_available(im::ImageEntry) = CrowdPhot.Roman.is_mast(im.path) || isfile(im.path)

"""
    find_image(images, s) -> Int

The index of the image `--image s` names: a 1-based index when `s` is only digits, else a name.
"""
function find_image(images::AbstractVector{ImageEntry}, s::AbstractString)
    isempty(s) && cli_error("--image needs an index or a name")
    if all(isdigit, s)
        k = parse(Int, s)
        1 <= k <= length(images) || cli_error("--image $s: the run has images 1 to $(length(images))")
        return k
    end
    k = findfirst(im -> im.name == s, images)
    k === nothing && cli_error("--image $(repr(s)): no image of that name in the run's list")
    return k
end

# ---- the loaders' options ----

const ROMAN_LOADER_KEYS = ("dq_flags", "bad_pixels", "ramp_weights", "area", "scale_err", "crds_context", "mag_system", "total_fluxes")
const WFC3IR_LOADER_KEYS = ("dq_flags", "mag_system", "reference_set", "total_fluxes")
const GENERIC_LOADER_KEYS = ("science", "band_key", "time_key", "start_time_key", "exposure_time_key", "saturate_key", "zeropoint", "bad_pixels",
                             "errors")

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

"The function that finds and fetches CRDS reference files (`CRDSClient.get_references`); the tests put a fake one here."
const CRDS_REFERENCES = Ref{Any}(get_references)

"The function that finds the newest CRDS context, or a date's (`CRDSClient.resolve_context`); the tests put a fake one here."
const CRDS_CONTEXT = Ref{Any}(resolve_context)

# CRDSClient's mode: `:local` (never contact the server) when CROWDPHOT_OFFLINE is set, else its default (CRDS_MODE's)
crds_mode() = CrowdPhot._offline() ? :local : default_mode()

# Whether the run reads a Roman image: with `loader = "auto"`, by the files' content (a missing file is its stage's error).
function reads_roman(cfg::Config)
    s = images_settings(cfg)
    s.loader == "auto" || return s.loader == "roman"
    s.source == "mast" && return true                # MAST's files are Roman's: no request to read one's head
    return any(im -> image_available(im) && CrowdPhot.Roman.recognizes(im.path), read_images(cfg))
end

# `[images.roman]`, as the Roman loader's keywords and as recorded.  `crds_context` is by default the newest context; a
# run that reads no Roman image doesn't ask CRDS for it, and records "file", which nothing uses.
function roman_loader_settings(cfg::Config)
    t = subtable(cfg, "images.roman")
    check_keys(t, "images.roman", ROMAN_LOADER_KEYS)
    tn = "images.roman"
    dq = setting(t, tn, "dq_flags", Vector{String}; default = [String(f) for f in CrowdPhot.Roman.DEFAULT_DQ_FLAGS])
    bad = setdiff(Symbol.(dq), keys(CrowdPhot.Roman.DQ_FLAGS))
    isempty(bad) || cli_error("[images.roman].dq_flags: unknown flag$(length(bad) > 1 ? "s" : "") $(join(repr.(String.(bad)), ", ")); valid: $(join(sort!(String.(collect(keys(CrowdPhot.Roman.DQ_FLAGS)))), ", "))")
    ramp = setting(t, tn, "ramp_weights", String; default = "optimal")
    ramp in ("optimal", "uniform") || cli_error("[images.roman].ramp_weights must be \"optimal\" or \"uniform\", not $(repr(ramp))")
    area = setting(t, tn, "area", String; default = "wcs")
    area in ("wcs", "crds") || cli_error("[images.roman].area must be \"wcs\" or \"crds\", not $(repr(area))")
    # the magnitudes' system: AB, or Vega with the observatory's own offsets (CRDS abvegaoffset); Roman publishes no ST conversion
    mag_system = setting(t, tn, "mag_system", String; default = "ab")
    mag_system == "st" && cli_error("[images.roman].mag_system = \"st\": Roman publishes no conversion to ST magnitudes (they need each filter's pivot wavelength), and CrowdPhot converts only with the observatory's own; \"ab\" or \"vega\"")
    mag_system in ("ab", "vega") || cli_error("[images.roman].mag_system must be \"ab\" or \"vega\", not $(repr(mag_system))")
    requested = setting(t, tn, "crds_context", String; default = nothing)
    given = requested !== nothing
    given || (requested = reads_roman(cfg) ? "latest" : "file")
    context = requested == "file" || endswith(requested, ".pmap") ? requested : _resolve_context(requested; given)
    # total fluxes: the PSF calibrated for them (against CRDS's apcorr); false, the PSF used in its own normalization
    s = (; dq_flags = dq, bad_pixels = setting(t, tn, "bad_pixels", Bool; default = false), ramp_weights = ramp, area,
         scale_err = setting(t, tn, "scale_err", Bool; default = true), crds_context = context, mag_system,
         total_fluxes = setting(t, tn, "total_fluxes", Bool; default = true))
    # recorded as the context resolved, so that a date and the context it names are the same options
    return merge(s, (; crds_context_requested = requested)), Dict{String, Any}(string(k) => v for (k, v) in pairs(s))
end

# `[images.wfc3ir]`, as the WFC3/IR loader's keywords and as recorded.  `reference_set` is recorded as the set it
# resolves to (by default the newest), so that a CrowdPhot with a newer set makes the finished images stale.
function wfc3ir_loader_settings(cfg::Config)
    tn = "images.wfc3ir"
    t = subtable(cfg, tn)
    check_keys(t, tn, WFC3IR_LOADER_KEYS)
    W = CrowdPhot.WFC3IR
    dq = setting(t, tn, "dq_flags", Vector{String}; default = [String(f) for f in W.DEFAULT_DQ_FLAGS])
    bad = setdiff(Symbol.(dq), keys(W.DQ_FLAGS))
    isempty(bad) || cli_error("[$tn].dq_flags: unknown flag$(length(bad) > 1 ? "s" : "") $(join(repr.(String.(bad)), ", ")); valid: $(join(sort!(String.(collect(keys(W.DQ_FLAGS)))), ", "))")
    mag_system = setting(t, tn, "mag_system", String; default = "ab")
    mag_system in ("ab", "vega", "st") || cli_error("[$tn].mag_system must be \"ab\", \"vega\" or \"st\", not $(repr(mag_system))")
    requested = setting(t, tn, "reference_set", String; default = nothing)
    set = try
        first(CrowdPhot.ReferenceData.reference_set(:wfc3ir, requested))
    catch err
        err isa ArgumentError || rethrow()
        cli_error("[$tn].reference_set: $(err.msg)")
    end
    # total fluxes: the PSF calibrated for them (STScI's encircled energies); false, the PSF used in its own normalization
    s = (; dq_flags = dq, mag_system, reference_set = set, total_fluxes = setting(t, tn, "total_fluxes", Bool; default = true))
    return s, Dict{String, Any}(string(k) => v for (k, v) in pairs(s))
end

# `crds_context` as "latest" or a date (UTC): the context current then, from CRDS's context history.  Both are recorded
# as the context they resolve to, so "latest", or a date to come, makes finished images stale when CRDS moves on.
function _resolve_context(name::AbstractString; given::Bool = true)
    when = tryparse(Dates.DateTime, replace(name, '/' => '-'))
    (name == "latest" || when !== nothing) ||
        cli_error("[images.roman].crds_context must be \"file\" (each file's own), a context's file name such as \"roman_0093.pmap\", a date such as \"2026-11-30\" (UTC), or \"latest\", not $(repr(name))")
    CrowdPhot._offline() && cli_error("[images.roman].crds_context = $(repr(name))$(given ? "" : " (the default)") is resolved by CRDS's server, and CROWDPHOT_OFFLINE forbids contacting it: " *
                                      "name a context's file (\"roman_0093.pmap\") or \"file\"")
    try
        return CRDS_CONTEXT[](when === nothing ? name : string(when); observatory = "roman", mode = crds_mode())
    catch err
        err isa Union{CRDSError, CRDSOfflineError} || rethrow()
        cli_error("[images.roman].crds_context = $(repr(name)): $(sprint(showerror, err))")
    end
end

"""
    roman_references(r, meta, reftypes) -> (context, refs)

The CRDS context of a Roman image's references (`r.crds_context`, the resolved `[images.roman].crds_context`, or the
file's own, from its metadata `meta`), and the local paths of its references of `reftypes`, by type, with its
encircled energies (`apcorr`) when `r.total_fluxes`, to calibrate its PSF for total fluxes, its area map when `r.area` is `"crds"`,
and its AB-Vega offsets when `r.mag_system` is `"vega"`; files not yet in the CRDS cache are downloaded, unless
CROWDPHOT_OFFLINE is set (CRDSClient's `:local` mode), when a file not cached is an error.  A context without one of
them (an older one, from before the abvegaoffset type) is an error naming it, as is a file naming no context of its own
when `r.crds_context` is `"file"`.  With no reference to fetch, CRDS is not asked and the context is `nothing`.
"""
function roman_references(r, meta, reftypes)
    types = r.total_fluxes ? union(collect(reftypes), ["apcorr"]) : collect(reftypes)
    r.area == "crds" && union!(types, ["area"])
    r.mag_system == "vega" && union!(types, ["abvegaoffset"])
    isempty(types) && return nothing, Dict{String, String}()
    context = if r.crds_context == "file"
        c = get(get(get(meta, "ref_file", Dict()), "crds", Dict()), "context", nothing)
        c === nothing && cli_error("a Roman file's metadata names no CRDS context (meta.ref_file.crds.context): set [images.roman].crds_context")
        string(c)
    else
        r.crds_context
    end
    try
        return context, CRDS_REFERENCES[](flatten_header(meta; prefix = "ROMAN.META"); context, reftypes = types, mode = crds_mode())
    catch err
        err isa CRDSOfflineError && CrowdPhot._offline() &&
            cli_error("CRDS context $context: $(sprint(showerror, err)); CROWDPHOT_OFFLINE is set, so CRDS's files must be in its cache (CRDS_PATH) already")
        err isa CRDSLookupError || rethrow()
        cli_error("CRDS context $context: $(sprint(showerror, err)); a later context ([images.roman].crds_context) may have it")
    end
end

# What a record says of a Roman image's CRDS references (`roman_references`' context and paths): the context CrowdPhot
# took them from, the setting that chose it, and each file's name; `nothing` when it took none.
crds_record(r, context, refs) = context === nothing ? nothing :
    Dict{String, Any}("context" => context, "context_requested" => r.crds_context_requested,
                      (k => basename(refs[k]) for k in ("epsf", "area", "abvegaoffset", "apcorr") if haskey(refs, k))...)

# A plane of a generic image (`bad_pixels`, `errors.map`): an HDU's number, or a name, which is an HDU of the image's file
# when it has one of that name and otherwise a file's path, resolved against the configuration's folder (`path`).
plane_setting(cfg, t, tn, key; required = false) =
    (v = setting(t, tn, key, Union{String, Int}; required); v isa String ? (; spec = v, path = resolve_path(cfg, v)) : v)

# How `[images.generic_fits.errors]` makes the errors: each source's keys (docs/src/cli/loaders/generic_fits.md, "Errors").
const ERROR_SOURCE_KEYS = Dict("map" => ("map", "type"), "measured" => ("gain_key", "poisson"), "detector" => ("gain_key", "read_noise_key"))

# `[images.generic_fits.errors]`, as the loader's `errors` (its `map` a `plane_setting`) and as recorded; `nothing`
# without the table, which only a generic image needs.  A key the source does not use warns and is dropped.
function generic_errors_settings(cfg::Config, t)
    tn = "images.generic_fits.errors"
    (t === nothing || !haskey(t, "errors")) && return nothing, nothing
    e = t["errors"]
    e isa AbstractDict || cli_error("[$tn] must be a table")
    check_keys(e, tn, ("source", "map", "type", "gain_key", "read_noise_key", "poisson"))
    src = setting(e, tn, "source", String; required = true)
    haskey(ERROR_SOURCE_KEYS, src) || cli_error("[$tn].source must be \"map\", \"measured\" or \"detector\", not $(repr(src))")
    for k in sort!(setdiff(collect(keys(e)), ("source", ERROR_SOURCE_KEYS[src]...)))
        @warn "$(keyname(tn, k)) has no effect with source = $(repr(src))"
    end
    rec = Dict{String, Any}("source" => src)
    if src == "map"
        type = setting(e, tn, "type", String; required = true)
        type in ("rms", "variance", "inverse_variance") || cli_error("[$tn].type must be \"rms\", \"variance\" or \"inverse_variance\", not $(repr(type))")
        map = plane_setting(cfg, e, tn, "map"; required = true)
        rec["map"] = map isa Int ? map : map.spec
        rec["type"] = type
        return (; source = :map, map, type = Symbol(type)), rec
    end
    poisson = src == "detector" || setting(e, tn, "poisson", Bool; default = true)
    gain_key = setting(e, tn, "gain_key", Union{String, Vector{String}}; required = poisson)
    if !poisson && gain_key !== nothing
        @warn "[$tn].gain_key has no effect with poisson = false"
        gain_key = nothing
    end
    src == "measured" && (rec["poisson"] = poisson)
    gain_key === nothing || (rec["gain_key"] = gain_key)
    if src == "measured"
        return (; source = :measured, gain_key, poisson), rec
    end
    rec["read_noise_key"] = setting(e, tn, "read_noise_key", String; required = true)
    return (; source = :detector, gain_key, read_noise_key = rec["read_noise_key"]), rec
end

"""
    generic_loader_settings(cfg) -> (settings, record)

`[images.generic_fits]`, as the generic FITS loader's keywords (`bad_pixels` and `errors.map` as `plane_setting`s,
resolved for each image by `image_plane`) and as recorded.  The computed errors use the run-wide `[loop.background]`
(`background`, recorded with the errors), not a stage's, so every stage that loads an image makes the same errors.
"""
function generic_loader_settings(cfg::Config)
    tn = "images.generic_fits"
    t = subtable(cfg, tn)
    check_keys(t, tn, GENERIC_LOADER_KEYS)
    check_conflicts(t, tn, (("time_key", "start_time_key"), ("time_key", "exposure_time_key")))
    key(k; default = nothing) = setting(t, tn, k, String; default)
    errors, errors_rec = generic_errors_settings(cfg, t)
    s = (; _footprint_settings(cfg).science, band_key = key("band_key"; default = "FILTER"), time_key = key("time_key"),
         start_time_key = key("start_time_key"), exposure_time_key = key("exposure_time_key"), saturate_key = key("saturate_key"),
         zeropoint = setting(t, tn, "zeropoint", Float64; default = 0.0), bad_pixels = plane_setting(cfg, t, tn, "bad_pixels"))
    rec = Dict{String, Any}(string(k) => (v isa NamedTuple ? v.spec : v) for (k, v) in pairs(s) if v !== nothing)
    background = (;)
    if errors !== nothing
        if errors.source !== :map
            # the run-wide [loop.background] alone (the stage's reading of the options has checked it)
            o = _read_options(JointLoopOptions, Dict{String, Any}("background" => something(subtable(cfg, "loop.background"), Dict{String, Any}())), "loop")
            background = o.background
            errors_rec["background"] = options_table(o)["background"]
        end
        rec["errors"] = errors_rec
    end
    return merge(s, (; errors, background)), rec
end

# The keywords of the image `im`'s metadata (`GenericFITS.load_metadata`), from the settings `g`.
generic_metadata_options(g) = (; g.science, g.band_key, g.time_key, g.start_time_key, g.exposure_time_key)

"""
    image_plane(v, im, md) -> (; value, file) or nothing

A `plane_setting` (`bad_pixels`, `errors.map`) for the image `im` (`md` its metadata), as the loader takes it: an
HDU's number or name as it is, when the image's file has that HDU (`file` false), and otherwise the file's path, with
`{name}` and `{band}` replaced (`file` true).
"""
function image_plane(v, im, md)
    v === nothing && return nothing
    v isa Int && (CrowdPhot.GenericFITS.has_hdu(im.path, v) ? (return (; value = v, file = false)) :
                  cli_error("image $(im.name): HDU $v of [images.generic_fits] is not in its file $(repr(im.path))"))
    CrowdPhot.GenericFITS.has_hdu(im.path, v.spec) && return (; value = v.spec, file = false)
    occursin("{band}", v.path) && md.band === nothing && cli_error("image $(im.name): $(repr(v.spec)) contains {band}, and the image has no band")
    return (; value = replace(v.path, "{name}" => im.name, "{band}" => something(md.band, "")), file = true)
end

"The generic image at `path`, loaded with the options `g` (`generic_loader_settings`) and its own mask and errors `r` (`resolve_images!`)."
load_generic_image(g, path, r) =
    CrowdPhot.GenericFITS.load_image(path; generic_metadata_options(g)..., g.saturate_key, g.zeropoint, r.bad_pixels, r.errors, g.background)

"The Roman image at `path`, loaded with the options `r` (`roman_loader_settings`) and, with `r.area` `\"crds\"`, the area map of `refs`."
load_roman_image(r, path, refs) =
    CrowdPhot.load_image(path; loader = :roman, roman = (; dq_flags = Tuple(Symbol.(r.dq_flags)), r.bad_pixels, ramp_weights = Symbol(r.ramp_weights),
                                                         area = r.area == "crds" ? refs["area"] : :wcs, r.scale_err, mag_system = Symbol(r.mag_system),
                                                         abvegaoffset = get(refs, "abvegaoffset", nothing), apcorr = get(refs, "apcorr", nothing),
                                                         var_poisson = false))      # no stage uses it

"The WFC3/IR image at `path`, loaded with the options `w` (`wfc3ir_loader_settings`)."
load_wfc3ir_image(w, path) =
    CrowdPhot.load_image(path; loader = :wfc3ir, wfc3ir = (; dq_flags = Tuple(Symbol.(w.dq_flags)), mag_system = Symbol(w.mag_system), w.reference_set))

# ---- PSF files (docs/src/cli/psf_files.md) ----

const PSF_FORMATS = ("stpsf", "stdpsf", "roman")

"""
    psf_file_format(path) -> String

The format of the PSF file `path`, detected from its content: `"stpsf"` (an STPSF grid), `"stdpsf"` (an STDPSF file),
or `"roman"` (a Roman CRDS ePSF).  A file matching no format, or more than one, is an error naming what was found.
"""
function psf_file_format(path::AbstractString)
    found = [f for (f, test) in zip(PSF_FORMATS, (CrowdPhot.PSF.is_stpsf, CrowdPhot.PSF.is_stdpsf, CrowdPhot.Roman.is_crds_epsf)) if test(path)]
    length(found) == 1 && return only(found)
    isempty(found) && cli_error("the PSF file $(repr(path)) is in no known format (an STPSF grid, an STDPSF file, or a Roman CRDS ePSF); " *
                                "[photometry.image.psf].format names the format of a file whose detection fails")
    cli_error("the PSF file $(repr(path)) matches several formats ($(join(found, ", "))); [photometry.image.psf].format chooses one")
end

"""
    read_psf_file(path, format, p; border) -> GriddedPSFModel

The PSF file `path` in `format` (`psf_file_format`'s).  `border` is the reference-pixel border of an STPSF grid's
detector pixels (4 for Roman); a Roman CRDS ePSF takes the choices `p` (`spectral_type`, `defocus`, `ipc`,
`pixel_integration`, `extended` and `extent`, its extended PSF grafted on, and `extended_orientation`, a table by file
name), as the CRDS start does.
"""
function read_psf_file(path::AbstractString, format::AbstractString, p; border::Integer)
    format == "stpsf" && return CrowdPhot.PSF.read_stpsf(path; border)
    format == "stdpsf" && return CrowdPhot.PSF.read_stdpsf(path)
    return CrowdPhot.Roman.crds_gridded_epsf(path; p.defocus, p.spectral_type, psf_subtype = p.ipc ? "psf" : "psf_noipc",
                                             pixel_integration = Symbol(p.pixel_integration), p.extended, p.extent,
                                             extended_orientation = get(p.extended_orientation, basename(path), :auto))
end
