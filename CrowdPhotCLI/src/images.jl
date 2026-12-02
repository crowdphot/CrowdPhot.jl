# The run's images (docs/src/cli/images.md, "Images"): the `[images]` table and its list, and an image's name.

"An image of the run: its name (what outputs, records and `--image` call it) and its file."
struct ImageEntry
    name::String
    path::String
end

# The loaders `[images].loader` may name, each with its options table `[images.<loader>]`.
const LOADERS = ("roman", "generic_fits")

"""
    images_settings(cfg) -> NamedTuple

The `[images]` table: `list` (the list file, required), `data_dir` (`""` without one) and `loader` (`"auto"`, the
default: each file's loader by its content; or a loader's name for every file).  Each loader's own table
(`[images.roman]`, `[images.generic_fits]`) is that loader's to read.
"""
function images_settings(cfg::Config)
    t = subtable(cfg, "images")
    t === nothing && cli_error("[images] is required: the run's images")
    check_keys(t, "images", ("list", "data_dir", "loader", LOADERS...))
    list = resolve_path(cfg, setting(t, "images", "list", String; required = true))
    dd = setting(t, "images", "data_dir", String; default = "")
    loader = setting(t, "images", "loader", String; default = "auto")
    loader in ("auto", LOADERS...) || cli_error("[images].loader must be one of $(join(repr.(("auto", LOADERS...)), ", ")), not $(repr(loader))")
    for k in LOADERS
        haskey(t, k) && !(t[k] isa AbstractDict) && cli_error("[images.$k] must be a table")
    end
    return (; list, data_dir = isempty(dd) ? "" : resolve_path(cfg, dd), loader)
end


"""
    read_images(cfg) -> Vector{ImageEntry}

The run's images from `[images].list`, one path per line (blank lines and lines starting with `#` skipped).  With
`[images].data_dir` every path is relative to it (a leading `/` included); without, a relative path is relative to
the configuration's folder.  Names must be unique, not only digits (which `--image` reads as an index), and not in the
forms of the run's bookkeeping beside each output (`reserved_name`).
"""
function read_images(cfg::Config)
    s = images_settings(cfg)
    isfile(s.list) || cli_error("[images].list: the file $(repr(s.list)) is not found")
    images = ImageEntry[]
    for line in eachline(s.list)
        p = strip(line)
        (isempty(p) || startswith(p, '#')) && continue
        path = isempty(s.data_dir) ? resolve_path(cfg, p) : normpath(joinpath(s.data_dir, lstrip(p, ['/', '\\'])))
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

const ROMAN_LOADER_KEYS = ("dq_flags", "bad_pixels", "ramp_weights", "area", "scale_err", "crds_context")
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

# `[images.roman]`, as the Roman loader's keywords and as recorded.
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
    requested = setting(t, tn, "crds_context", String; default = "file")
    context = requested == "file" || endswith(requested, ".pmap") ? requested : _resolve_context(requested)
    s = (; dq_flags = dq, bad_pixels = setting(t, tn, "bad_pixels", Bool; default = false), ramp_weights = ramp, area,
         scale_err = setting(t, tn, "scale_err", Bool; default = true), crds_context = context)
    # recorded as the context resolved, so that a date and the context it names are the same options
    return merge(s, (; crds_context_requested = requested)), Dict{String, Any}(string(k) => v for (k, v) in pairs(s))
end

# `crds_context` as "latest" or a date (UTC): the context current then, from CRDS's context history.  Both are recorded
# as the context they resolve to, so "latest", or a date to come, makes finished images stale when CRDS moves on.
function _resolve_context(name::AbstractString)
    when = tryparse(Dates.DateTime, replace(name, '/' => '-'))
    (name == "latest" || when !== nothing) ||
        cli_error("[images.roman].crds_context must be \"file\" (each file's own), a context's file name such as \"roman_0093.pmap\", a date such as \"2026-11-30\" (UTC), or \"latest\", not $(repr(name))")
    try
        return resolve_context(when === nothing ? name : string(when); observatory = "roman")
    catch err
        err isa Union{CRDSError, CRDSOfflineError} || rethrow()
        cli_error("[images.roman].crds_context = $(repr(name)): $(sprint(showerror, err))")
    end
end

"""
    roman_references(r, meta, reftypes) -> (context, refs)

The CRDS context of a Roman image's references (`r.crds_context`, the resolved `[images.roman].crds_context`, or the
file's own, from its metadata `meta`), and the local paths of its references of `reftypes`, by type, with its area map
when `r.area` is `"crds"`; files not yet in the CRDS cache are downloaded.  With no reference to fetch, CRDS is not
asked and the context is `nothing`.
"""
function roman_references(r, meta, reftypes)
    types = r.area == "crds" ? union(reftypes, ["area"]) : collect(reftypes)
    isempty(types) && return nothing, Dict{String, String}()
    context = r.crds_context == "file" ? string(meta["ref_file"]["crds"]["context"]) : r.crds_context
    return context, CRDS_REFERENCES[](flatten_header(meta; prefix = "ROMAN.META"); context, reftypes = types)
end

"The Roman image at `path`, loaded with the options `r` (`roman_loader_settings`) and, with `r.area` `\"crds\"`, the area map of `refs`."
load_roman_image(r, path, refs) =
    CrowdPhot.load_image(path; loader = :roman, roman = (; dq_flags = Tuple(Symbol.(r.dq_flags)), r.bad_pixels, ramp_weights = Symbol(r.ramp_weights),
                                                         area = r.area == "crds" ? refs["area"] : :wcs, r.scale_err))

# ---- PSF files (docs/src/cli/images.md, "PSF files") ----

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
`pixel_integration`), as the CRDS start does.
"""
function read_psf_file(path::AbstractString, format::AbstractString, p; border::Integer)
    format == "stpsf" && return CrowdPhot.PSF.read_stpsf(path; border)
    format == "stdpsf" && return CrowdPhot.PSF.read_stdpsf(path)
    return CrowdPhot.Roman.crds_gridded_epsf(path; p.defocus, p.spectral_type, psf_subtype = p.ipc ? "psf" : "psf_noipc",
                                             pixel_integration = Symbol(p.pixel_integration))
end
