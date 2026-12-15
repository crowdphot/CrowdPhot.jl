# The `photometry image` stage (docs/src/cli/photometry_image.md): each image fitted alone, from its starting PSF,
# with PSF refinement when configured; its catalog in the file's pixels and on the sky, its fitted ePSF, and the
# history of its passes, with a reference its astrometric correction, with refinement the refinement's files, and the
# products asked for.  An image starts from its loader's default PSF (Roman's CRDS ePSF, WFC3/IR's STDPSF from the
# reference set), a PSF file, or a model.

const IMAGE_STAGE_KEYS = ("products", "columns", "backend", "precision", "psf", "loop", "fit", "detection", "psf_refine", "astrometry")
const PSF_START_KEYS = ("file", "format", "model", "broaden", "band_limit", "spectral_type", "defocus", "ipc", "pixel_integration",
                        "extended", "extent", "extended_orientation", "bootstrap", "refine")
# Keys of [photometry.image.psf] that moved, and where to
const PSF_MOVED = Dict("oversampling" => "the model's table (model = {..., oversampling}) or [photometry.image.psf.bootstrap]",
                       "size" => "the model's table (model = {..., size}) or [photometry.image.psf.bootstrap]",
                       "nodes" => "[photometry.image.psf.bootstrap]", "check_constant" => "[photometry.image.psf.bootstrap]")
# What a path in `[photometry.image.psf].file` may contain, each replaced by the image's own
const PSF_PLACEHOLDERS = ("name", "band", "detector")
const IMAGE_CATALOG_VERSION = 1
# The per-image arrays `products` may name (docs: "Products"), each one of fit_joint_multipass's products
const IMAGE_PRODUCTS = ("residual", "model", "background", "rms")
# `model`'s profiles, each CrowdPhot's analytic PSF type of that name, and their shape keys (a FWHM in native px, or each
# axis's, `theta` in degrees, Moffat's `beta`)
const MODEL_PROFILES = Dict("CircularGaussianPSF" => ("fwhm",), "GaussianPSF" => ("y_fwhm", "x_fwhm", "theta"),
                            "CircularMoffatPSF" => ("fwhm", "beta"), "MoffatPSF" => ("y_fwhm", "x_fwhm", "theta", "beta"), "AiryPSF" => ("fwhm",))
# [photometry.image.psf.bootstrap]: bootstrap_psf's keywords (`size` is its `size_fwhm`) and the builder's refinement's
# (its `refine_kw`, PSFRefineOptions' keys the bootstrap leaves to the user)
const BOOTSTRAP_KEYS = ("oversampling", "size", "nodes", "start_fwhm", "band_prior_width", "steps", "step_tol", "smooth", "reserve_frac", "seed",
                        "snr_min", "snr_max", "iso_ratio", "iso_pad", "k_mad", "locus_window", "max_masked", "model_rad", "model_rad_nsigma",
                        "cg_iterations", "cg_tol", "redetect", "check_constant")
const BOOTSTRAP_REFINE_KEYS = ("prior_width", "node_prior_width", "prior_floor", "huber_z", "model_error", "reject_z", "irls", "max_step",
                               "star_nsigma", "star_max_remove")
# PSFRefineOptions' keys that the bootstrap sets itself, and why or where instead
const BOOTSTRAP_OWNED = Dict("gauge" => "the bootstrap chooses it (:equal_split for nodes at an even oversampling, else :phase_sums)",
                             "window" => "the bootstrap refines the whole stamp, of half-width size x FWHM",
                             "passes" => "steps sets the bootstrap's refinement steps", "reserve_seed" => "seed draws the reserved stars",
                             "max_stars" => "the bootstrap uses every PSF star it selects", "star_selection" => "the bootstrap refines from its PSF stars",
                             "band_limit" => "it is [photometry.image.psf].band_limit")

# `[photometry.image.psf]`: the start (a PSF file, an analytic `model`, or the loader's default: Roman's CRDS ePSF, with
# its choices, or WFC3/IR's STDPSF), `broaden`, `band_limit`, and `[photometry.image.psf.bootstrap]` (present: build the ePSF from the stars).
# `file`, `broaden` and `extended_orientation` are not among the recorded options: each image's own file, σ and
# orientations are among its inputs, so that a change makes stale only the images it changes.  `[photometry.image.psf.refine]` is `fitting_options`'.
function psf_start_settings(cfg::Config)
    tn = "photometry.image.psf"
    t = subtable(cfg, tn)
    if t !== nothing
        for (k, where) in PSF_MOVED
            haskey(t, k) && cli_error("$(keyname(tn, k)) is now in $where")
        end
        haskey(t, "bootstrap") && !(t["bootstrap"] isa AbstractDict) &&
            cli_error("$(keyname(tn, "bootstrap")) = $(repr(t["bootstrap"])): the bootstrap is now the table [photometry.image.psf.bootstrap], whose presence turns it on")
    end
    check_keys(t, tn, PSF_START_KEYS)
    check_conflicts(t, tn, (("file", "model"),))
    integration = setting(t, tn, "pixel_integration", String; default = "exact")
    integration in ("exact", "box") || cli_error("[photometry.image.psf].pixel_integration must be \"exact\" or \"box\", not $(repr(integration))")
    file = psf_file_setting(cfg, t, tn)
    format = setting(t, tn, "format", String; default = nothing)
    format === nothing || format in PSF_FORMATS || cli_error("[photometry.image.psf].format must be one of $(join(repr.(PSF_FORMATS), ", ")), not $(repr(format))")
    if format !== nothing && file === nothing
        @warn "[photometry.image.psf].format has no effect without [photometry.image.psf].file"
        format = nothing
    end
    # extended: the CRDS ePSF's extended PSF grafted onto its nodes (the start) and onto the bootstrap's ePSF (its wings),
    # out to extent native px
    extent = setting(t, tn, "extent", Float64; default = 45.0)
    isfinite(extent) && extent > 0 || cli_error("[$tn].extent must be a positive number of native px, not $extent")
    s = (; spectral_type = setting(t, tn, "spectral_type", String; default = "G2V"), defocus = setting(t, tn, "defocus", Float64; default = 0.0),
         ipc = setting(t, tn, "ipc", Bool; default = true), pixel_integration = integration, extended = setting(t, tn, "extended", Bool; default = true),
         extent)
    rec = Dict{String, Any}(string(k) => v for (k, v) in pairs(s))
    # extended_orientation: a CRDS ePSF file's extended PSF's orientation by the file's name, for a file whose orientation
    # CrowdPhot.Roman.crds_epsf_orientation's rules cannot decide (#68: roman_wfi_epsf_0354.asdf, WFI18 F062)
    eo = Dict{String, Symbol}()
    if t !== nothing && haskey(t, "extended_orientation")
        v, k = t["extended_orientation"], keyname(tn, "extended_orientation")
        v isa AbstractDict || cli_error("$k must be a table of CRDS ePSF file names, {\"roman_wfi_epsf_0354.asdf\" = \"rotated\"}, not $(repr(v))")
        for (f, o) in v
            o in ("stored", "rotated") || cli_error("$k: $(repr(f)) must be \"stored\" or \"rotated\", not $(repr(o))")
            eo[f] = Symbol(o)
        end
    end
    format === nothing || (rec["format"] = format)
    model, model_rec = psf_model_setting(t, tn)
    model === nothing || (rec["model"] = model_rec)
    band_limit = band_limit_setting(t, tn)
    band_limit === :default || (rec["band_limit"] = band_limit === nothing ? "none" : band_limit)
    bootstrap, boot_rec = bootstrap_setting(cfg)
    bootstrap === nothing || (rec["bootstrap"] = boot_rec)
    rt = subtable(cfg, "$tn.refine")
    band_prior = rt !== nothing && setting(rt, "$tn.refine", "band_prior", Bool; default = false)
    band_prior && band_limit === nothing &&
        cli_error("[$tn.refine].band_prior = true applies the PSF's cutoff, and [$tn].band_limit = \"none\" turns it off")
    return merge(s, (; file, format, model, broaden = broaden_setting(t, tn), band_limit, bootstrap, band_prior, extended_orientation = eo)), rec
end

# `model = {profile, ...}`: the profile with its shape (CrowdPhot's analytic PSF types take a FWHM), tabulated as an
# ePSF at its `oversampling` (default 4) over `size` FWHM (default 4) each side; `nothing` without one.
function psf_model_setting(t, tn)
    (t === nothing || !haskey(t, "model")) && return nothing, nothing
    m, mt = t["model"], "$tn.model"
    m isa AbstractDict || cli_error("[$tn].model must be a table, {profile = \"CircularMoffatPSF\", fwhm = ..., beta = ...}, not $(repr(m))")
    profile = setting(m, mt, "profile", String; required = true)
    haskey(MODEL_PROFILES, profile) || cli_error("[$mt].profile must be one of $(join(repr.(sort!(collect(keys(MODEL_PROFILES)))), ", ")), not $(repr(profile))")
    shape = MODEL_PROFILES[profile]
    check_keys(m, mt, ("profile", "oversampling", "size", shape...))
    vals = Dict{Symbol, Float64}(Symbol(k) => setting(m, mt, k, Float64; required = k != "theta", default = 0.0) for k in shape)
    oversampling = setting(m, mt, "oversampling", Int; default = 4)
    size = setting(m, mt, "size", Float64; default = 4.0)
    oversampling >= 1 || cli_error("[$mt].oversampling must be at least 1, not $oversampling")
    size > 0 || cli_error("[$mt].size must be positive, not $size")
    T = getfield(CrowdPhot.PSF, Symbol(profile))
    psf = try
        CrowdPhot.PSF.tabulate_epsf(T(; y = 0.0, x = 0.0, flux = 1.0, bkg = 0.0, vals...); oversampling, size_fwhm = size)
    catch err
        err isa ArgumentError || rethrow()
        cli_error("[$mt]: $(err.msg)")
    end
    rec = Dict{String, Any}("profile" => profile, "oversampling" => oversampling, "size" => size, (String(k) => v for (k, v) in vals)...)
    return (; profile, psf, oversampling, size), rec
end

# `broaden`: σ (native px), [σy, σx], or a table by band of either, as (σy, σx) pairs; `nothing` without it.
function broaden_setting(t, tn)
    (t === nothing || !haskey(t, "broaden")) && return nothing
    k = keyname(tn, "broaden")
    ok(x) = x isa Real && !(x isa Bool) && isfinite(x) && x >= 0
    pair(v) = ok(v) ? (Float64(v), Float64(v)) : v isa AbstractVector && length(v) == 2 && all(ok, v) ? (Float64(v[1]), Float64(v[2])) :
              cli_error("$k: each σ must be a number or a pair [σy, σx] of numbers, at least 0 (native px), not $(repr(v))")
    v = t["broaden"]
    return v isa AbstractDict ? Dict{String, NTuple{2, Float64}}(b => pair(x) for (b, x) in v) : pair(v)
end

# `band_limit`: the PSF's optical cutoff (cycles per native px), a number or a table by band, `"none"` (`nothing`), or
# `:default` when not given (Roman's and WFC3/IR's from the filter, none for other images).
function band_limit_setting(t, tn)
    (t === nothing || !haskey(t, "band_limit")) && return :default
    v, k = t["band_limit"], keyname(tn, "band_limit")
    v == "none" && return nothing
    ok(x) = x isa Real && !(x isa Bool) && isfinite(x) && x > 0
    ok(v) && return Float64(v)
    (v isa AbstractDict && all(ok, values(v))) && return Dict{String, Float64}(b => Float64(x) for (b, x) in v)
    cli_error("$k must be a cutoff in cycles per native pixel (above 0), a table of them by band, or \"none\", not $(repr(v))")
end

"""
    bootstrap_setting(cfg) -> (settings, record)

`[photometry.image.psf.bootstrap]`, present to bootstrap the ePSF from the stars: `bootstrap_psf`'s keywords (`size` its
`size_fwhm`; `oversampling` and `size` required) and the builder's refinement's keys, passed as its `refine_kw`.  Only
the keys written are passed, so the rest keep `bootstrap_psf`'s defaults (its refinement's are its own, for the builder;
`check_constant`'s comparison build has others again); the record is the table as written.  `nothing` without the table.
"""
function bootstrap_setting(cfg::Config)
    tn = "photometry.image.psf.bootstrap"
    t = subtable(cfg, tn)
    t === nothing && return nothing, nothing
    for (k, why) in BOOTSTRAP_OWNED
        haskey(t, k) && cli_error("$(keyname(tn, k)): the bootstrap sets it itself: $why")
    end
    check_keys(t, tn, (BOOTSTRAP_KEYS..., BOOTSTRAP_REFINE_KEYS...))
    kw = Pair{Symbol, Any}[]
    num(k, T) = (v = setting(t, tn, k, T); v === nothing || push!(kw, Symbol(k) => v); v)
    os = setting(t, tn, "oversampling", Int; required = true)
    sz = setting(t, tn, "size", Float64; required = true)
    os >= 1 || cli_error("[$tn].oversampling must be at least 1, not $os")
    sz > 0 || cli_error("[$tn].size must be positive (the ePSF's half-width in FWHM), not $sz")
    push!(kw, :oversampling => os, :size_fwhm => sz)
    for k in ("start_fwhm", "band_prior_width", "step_tol", "reserve_frac", "snr_min", "snr_max", "iso_ratio", "iso_pad", "k_mad", "cg_tol",
              "max_masked", "model_rad_nsigma")
        num(k, Float64)
    end
    # model_rad: "auto" or a number of native px, the bootstrap's own render rule (not [fit]'s, the main fit's)
    if haskey(t, "model_rad")
        v = t["model_rad"]
        (v == "auto" || (v isa Real && !(v isa Bool) && isfinite(v) && v > 0)) ||
            cli_error("[$tn].model_rad must be \"auto\" or a positive number of native px, not $(repr(v))")
        push!(kw, :model_rad => v == "auto" ? :auto : Float64(v))
    end
    for k in ("steps", "seed", "locus_window", "cg_iterations")
        num(k, Int)
    end
    for k in ("redetect", "check_constant")
        num(k, Bool)
    end
    if haskey(t, "smooth")
        v = t["smooth"]
        (v isa Bool || v == "auto") || cli_error("[$tn].smooth must be \"auto\", true or false, not $(repr(v))")
        push!(kw, :smooth => v isa Bool ? v : :auto)
    end
    nodes = nothing
    if haskey(t, "nodes")
        v = t["nodes"]
        (v isa AbstractVector && length(v) == 2 && all(x -> x isa Integer && !(x isa Bool) && x >= 1, v)) ||
            cli_error("[$tn].nodes must be [ny, nx], two whole numbers of at least 1, not $(repr(v))")
        nodes = (Int(v[1]), Int(v[2]))
        push!(kw, :nodes => nodes)
    end
    d = Dict{Symbol, Any}(kw)
    rf = get(d, :reserve_frac, 0.0)
    0 <= rf < 1 || cli_error("[$tn].reserve_frac must be in [0, 1), not $rf")
    mm = get(d, :max_masked, 0.25)
    0 <= mm < 1 || cli_error("[$tn].max_masked must be in [0, 1), not $mm")
    ns = get(d, :model_rad_nsigma, 0.5)
    isfinite(ns) && ns > 0 || cli_error("[$tn].model_rad_nsigma must be a finite positive number, not $ns")
    get(d, :snr_max, Inf) > get(d, :snr_min, 100.0) || cli_error("[$tn].snr_max must be above snr_min")
    if get(d, :check_constant, false)
        (nodes !== nothing && prod(nodes) > 1) || cli_error("[$tn].check_constant compares a build with nodes against a constant one: it needs nodes with more than one node")
        rf > 0 || cli_error("[$tn].check_constant scores the builds on the reserved stars: it needs reserve_frac > 0")
    end
    # the builder's refinement: the keys written, checked as PSFRefineOptions reads them
    rk = [k for k in BOOTSTRAP_REFINE_KEYS if haskey(t, k)]
    ro = _read_options(PSFRefineOptions, Dict{String, Any}(k => t[k] for k in rk), tn)
    refine_kw = NamedTuple(Symbol(k) => getproperty(ro, Symbol(k)) for k in rk)
    return (; kw = NamedTuple(kw), refine_kw), Dict{String, Any}(k => v for (k, v) in t)
end

# `[photometry.image.psf].file`: a path, or a table of paths by band, each resolved against the configuration's folder,
# with only the placeholders `{name}`, `{band}` and `{detector}`.
function psf_file_setting(cfg::Config, t, tn)
    (t === nothing || !haskey(t, "file")) && return nothing
    v, k = t["file"], keyname(tn, "file")
    function check(p)
        bad = setdiff([m[1] for m in eachmatch(r"\{([^}]*)\}", p)], PSF_PLACEHOLDERS)
        isempty(bad) || cli_error("$k: $(repr(p)) has $(join(("{$b}" for b in bad), ", ")); a path may contain only {name}, {band} and {detector}")
        return resolve_path(cfg, p)
    end
    v isa AbstractString && return check(v)
    (v isa AbstractDict && !isempty(v) && all(x -> x isa AbstractString, values(v))) ||
        cli_error("$k must be a path or a table of paths by band ({F158 = \"...\"}), not $(repr(v))")
    return Dict{String, String}(b => check(p) for (b, p) in v)
end

"""
    image_stage_settings(cfg) -> (settings, options)

The `photometry image` stage's settings: the run's images and loader, the options of the loaders it may use, the
starting PSF, the fitting options with `[photometry.image.psf.refine]`, and with a reference the astrometric fit's
(`astrometry_settings`).  Its recorded options are the fitting options' tables, those of the loaders it may use
(`images.roman`, `images.wfc3ir`, `images.generic_fits`), `photometry.image.psf`, and the astrometry's, defaults included.
"""
function image_stage_settings(cfg::Config)
    t = subtable(cfg, "photometry.image")
    check_keys(t, "photometry.image", IMAGE_STAGE_KEYS)
    products = setting(t, "photometry.image", "products", Vector{String}; default = String[])
    bad = setdiff(products, IMAGE_PRODUCTS)
    isempty(bad) || cli_error("[photometry.image].products: unknown $(join(repr.(bad), ", ")); valid: $(join(repr.(IMAGE_PRODUCTS), ", "))")
    products = sort!(unique(products))
    loader = images_settings(cfg).loader
    psf, psf_rec = psf_start_settings(cfg)
    options, record = fitting_options(cfg, "photometry.image"; psf_refine = true)
    columns = image_columns(t, options)
    # the options of each loader the run may use: with "auto", all of them
    roman = wfc3ir = generic = nothing
    loader in ("auto", "roman") && ((roman, record["images.roman"]) = roman_loader_settings(cfg))
    loader in ("auto", "wfc3ir") && ((wfc3ir, record["images.wfc3ir"]) = wfc3ir_loader_settings(cfg))
    loader in ("auto", "generic_fits") && ((generic, record["images.generic_fits"]) = generic_loader_settings(cfg))
    record["photometry.image.psf"] = psf_rec
    record["photometry.image"] = Dict{String, Any}("products" => products)
    # recorded only when given, so that a run without them keeps the record it had before columns existed (no stale units)
    isempty(columns) || (record["photometry.image"]["columns"] = columns)
    astrometry = astrometry_settings(cfg, "photometry.image")
    astrometry === nothing || merge!(record, astrometry.record)
    # each image's loader, PSF file and planes (`resolve_images!`), and the metadata read for them, filled by `image_units`
    # and kept for the image's run, so that a process reads each only once
    return (; images = read_images(cfg), loader, roman, wfc3ir, generic, psf, resolved = Dict{String, Any}(), metadata = Dict{String, Any}(), options,
            astrometry, products, columns), record
end

# The statistics one image cannot have, by name: the joint fit's per-image fluxes and positions are the catalog's own,
# and the scatter between images or bands is always NaN.
const IMAGE_COLUMNS_UNAVAILABLE = Dict(
    "flux_forced" => "each image's own flux, which with one image is the catalog's flux",
    "position_steps" => "each image's own position step, which with one image is the catalog's position",
    "flux_chi2" => "the scatter of a band's images' fluxes, always NaN with one image",
    "shift_chi2" => "the scatter of the bands' positions, always NaN with one band")

"""
    image_columns(t, options) -> Vector{String}

`[photometry.image].columns`, sorted, each once: the joint fit's statistics by name (`CrowdPhot.Joint.catalog_request`,
which also checks that the options a statistic needs are on), but those one image cannot have
(`IMAGE_COLUMNS_UNAVAILABLE`), which are errors.  `epoch` is the image's epoch on every row, which the catalog's
metadata already holds: a warning says so.
"""
function image_columns(t, options)
    columns = sort!(unique(setting(t, "photometry.image", "columns", Vector{String}; default = String[])))
    try
        CrowdPhot.Joint.catalog_request(columns, options)
    catch err
        err isa ArgumentError || rethrow()
        cli_error("[photometry.image].columns: $(err.msg)")
    end
    for c in columns
        haskey(IMAGE_COLUMNS_UNAVAILABLE, c) && cli_error("[photometry.image].columns: $(repr(c)) is not available for one image: $(IMAGE_COLUMNS_UNAVAILABLE[c])")
    end
    "epoch" in columns && @warn "[photometry.image].columns: \"epoch\" writes the image's epoch on every row; the catalog's metadata holds it once (its `epoch` key)"
    return columns
end

# `{name}`, `{band}` and `{detector}` in the path `p`, the image `im`'s (`md` its metadata, `nothing` when `p` has neither
# of the last two).
function fill_psf_path(p, im, md)
    q = replace(p, "{name}" => im.name)
    md === nothing && return q
    detector = get(md, :detector, nothing)
    occursin("{detector}", q) && detector === nothing &&
        cli_error("image $(im.name): [photometry.image.psf].file contains {detector}, and the image has no detector")
    return replace(q, "{band}" => md.band, "{detector}" => something(detector, ""))
end

"""
    resolve_images!(s) -> Dict

Each image's facts the stage needs before it runs, by image name, from the stage's settings `s`: `loader`; `psf`, its
PSF file and format `(; path, format)`, or `nothing` for an image that starts from its loader's default; for a generic
image, `bad_pixels` and `errors` as its loader takes them; and `files`, the files beyond the image's own it reads
(label => path).  The metadata read for them goes in `s.metadata`.  Filled once, into `s.resolved`.

Checked here, before any image is fitted: every image's file exists; every PSF file and every generic image's mask and
error map exists, and each PSF file is in a known format (or `format` names one); every band of a `file` table is one
of the run's; a generic image has a band, a WCS, its errors' table, a starting PSF (it has no default), and with
an astrometric reference an epoch; every image has an epoch when `columns` asks for `epoch`; and a WFC3/IR image
without a PSF file or model has a PSF in its reference set.  A Roman image's metadata is read only when its PSF file's
path or `epoch` needs it; a generic or WFC3/IR image's always.
"""
function resolve_images!(s)
    out = s.resolved
    isempty(out) || return out
    p, g = s.psf, s.generic
    f = p.file
    # a Roman image's metadata is read only for its band or detector (a path or a table by band that needs them), or for
    # its epoch, when `columns` asks for `epoch`
    roman_meta = f isa AbstractDict || (f isa String && occursin(r"\{(band|detector)\}", f)) || p.broaden isa AbstractDict || p.band_limit isa AbstractDict ||
                 p.band_prior || "epoch" in s.columns || !isempty(p.extended_orientation)
    bands, absent, formats, oriented = Set{String}(), String[], Dict{String, String}(), Set{String}()
    for im in s.images
        image_available(im) || cli_error("image $(im.name): the file $(repr(im.path)) is not found")
        loader = s.loader == "auto" ? string(CrowdPhot.image_loader(im.path)) : s.loader
        generic, wfc3 = loader == "generic_fits", loader == "wfc3ir"
        md = if generic
            get!(() -> CrowdPhot.GenericFITS.load_metadata(im.path; generic_metadata_options(g)...), s.metadata, im.name)
        elseif wfc3
            get!(() -> CrowdPhot.WFC3IR.load_metadata(im.path), s.metadata, im.name)
        else
            roman_meta ? get!(() -> CrowdPhot.load_metadata(im.path; loader = :roman), s.metadata, im.name) : nothing
        end
        if generic
            what = "image $(im.name) (a FITS image read by [images.generic_fits])"
            g.band_key === nothing || md.band !== nothing || cli_error("$what: its header has no $(g.band_key) (band_key), the image's band")
            md.to_sky === nothing && cli_error("$what: its science HDU's header has no WCS, which every fit needs")
            g.errors === nothing && cli_error("$what: [images.generic_fits.errors] is required, how its per-pixel errors are made")
            s.astrometry !== nothing && isnan(md.epoch) &&
                cli_error("$what: its header gives no time for the epoch the astrometric reference is moved to (the time keys of [images.generic_fits])")
        end
        # the epoch statistic needs the image's epoch, whatever its loader
        "epoch" in s.columns && md !== nothing && isnan(md.epoch) &&
            cli_error("image $(im.name): [photometry.image].columns asks for \"epoch\", and its file gives no time for it" *
                      (generic ? " (the time keys of [images.generic_fits])" : ""))
        # spike_ratio needs an extended PSF, which only a Roman image has (its CRDS ePSF's)
        "spike_ratio" in s.columns && loader != "roman" &&
            cli_error("image $(im.name): [photometry.image].columns asks for spike_ratio, which needs an extended PSF model; only the Roman " *
                      "loader has one (its CRDS ePSF's extended PSF), and this image's loader is $loader")
        md === nothing || md.band === nothing || push!(bands, md.band)
        q = f isa AbstractDict ? get(f, md.band, nothing) : f
        generic && q === nothing && p.model === nothing &&
            cli_error("image $(im.name) is a FITS image, which has no default starting PSF: [photometry.image.psf].file or model must give one" *
                      (f isa AbstractDict ? " (its band $(md.band) is not in the file table)" : ""))
        if wfc3
            md.band === nothing && cli_error("image $(im.name) (a WFC3/IR exposure): its header has no FILTER")
            set_name, set = CrowdPhot.ReferenceData.reference_set(:wfc3ir, s.wfc3ir.reference_set)
            q === nothing && p.model === nothing && !haskey(set.entries.psf, md.band) &&
                cli_error("image $(im.name): the WFC3/IR reference set $set_name has no PSF for its band $(md.band) " *
                          "(it has $(join(sort!(collect(keys(set.entries.psf))), ", "))): [photometry.image.psf].file or model must give one")
        end
        # band_prior needs a cutoff for the image's band (checked here when its band is known)
        md !== nothing && p.band_prior && something(try band_cutoff(p.band_limit, md.band, loader) catch err; err isa ArgumentError ? nothing : rethrow() end, missing) === missing &&
            cli_error("image $(im.name): [photometry.image.psf.refine].band_prior = true, and [photometry.image.psf].band_limit gives no cutoff for its band $(md.band)")
        psf, files = nothing, Pair{String, String}[]
        if q !== nothing
            path = fill_psf_path(q, im, md)
            if isfile(path)
                psf = (; path, format = s.psf.format === nothing ? get!(() -> psf_file_format(path), formats, path) : s.psf.format)
                push!(files, "psf" => path)
            else
                push!(absent, "image $(im.name): $path (its PSF)")
            end
        end
        b = p.broaden
        σ = b === nothing ? (0.0, 0.0) : b isa AbstractDict ? get(b, md.band, (0.0, 0.0)) : b
        # extended_orientation's entries for the CRDS ePSF files the image reads: a CRDS file as its PSF file, and its CRDS
        # ePSF when the fit reads it (image_stage_run's condition: the start, the wings of the bootstrap or of an STDPSF file, or
        # spike_ratio's)
        orientations = Pair{String, Symbol}[]
        if !isempty(p.extended_orientation)
            names = psf !== nothing && psf.format == "roman" ? [basename(psf.path)] : String[]
            loader == "roman" && ((p.model === nothing && psf === nothing) || (p.bootstrap !== nothing && p.extended) || "spike_ratio" in s.columns ||
                                  (psf !== nothing && psf.format in ("stdpsf", "stpsf") && p.extended)) &&
                push!(names, basename(roman_references(s.roman, md.meta, ["epsf"])[2]["epsf"]))
            for n in unique!(names)
                haskey(p.extended_orientation, n) && (push!(orientations, n => p.extended_orientation[n]); push!(oriented, n))
            end
        end
        r = (; loader, psf, files, broaden = σ, orientations)
        if generic
            bp = image_plane(g.bad_pixels, im, md)
            em = g.errors.source === :map ? image_plane(g.errors.map, im, md) : nothing
            for (label, x) in (("bad_pixels", bp), ("errors.map", em))
                (x === nothing || !x.file) && continue
                isfile(x.value) ? push!(files, label => x.value) : push!(absent, "image $(im.name): $(x.value) ($label)")
            end
            r = merge(r, (; bad_pixels = bp === nothing ? nothing : bp.value,
                          errors = em === nothing ? g.errors : merge(g.errors, (; map = em.value))))
        end
        out[im.name] = r
    end
    for (k, v) in (("file", f), ("broaden", p.broaden), ("band_limit", p.band_limit))
        v isa AbstractDict || continue
        extra = sort!(collect(setdiff(keys(v), bands)))
        isempty(extra) || cli_error("[photometry.image.psf].$k: no image of the run is in band $(join(extra, ", ")) (the run's bands: $(join(sort!(collect(bands)), ", ")))")
    end
    extra = sort!(collect(setdiff(keys(p.extended_orientation), oriented)))
    # a warning, so a run cut to some of its images keeps its config (a misspelled name leaves its file to crds_epsf_orientation's rules)
    isempty(extra) || @warn "[photometry.image.psf].extended_orientation: no image of the run reads $(join(extra, ", ")); the entry is not used"
    isempty(absent) || cli_error("$(length(absent)) file$(length(absent) > 1 ? "s are" : " is") not found:\n  " * join(absent, "\n  "))
    return out
end

# The PSF's cutoff (cycles per native px) for an image of band `band`: the configuration's `band_limit` (a number, or a
# table by band whose missing bands go without), `nothing` for "none", and by default the loader's from its filter
# (Roman's and WFC3/IR's) or none.
band_cutoff(bl, band, loader) = bl === :default ? (loader == "roman" ? CrowdPhot.Roman.band_limit(band) : loader == "wfc3ir" ? CrowdPhot.WFC3IR.band_limit(band) : nothing) :
                                bl isa AbstractDict ? get(bl, band, nothing) : bl

# The reference catalog is checked here, before any work: every image needs it (`check` lists no units, so it does not
# ask for `query` to have run).
function image_units(ctx)
    s = ctx.settings
    s.astrometry === nothing || reference_input(s.astrometry)
    resolve_images!(s)
    return [Unit(im.name, joinpath(stage_dir(ctx.run_dir, ctx.stage), im.name), i) for (i, im) in enumerate(ctx.settings.images)]
end

# An image's output depends on its file's content (through the run's image index), the other files it reads (its PSF
# file, a generic image's mask and error map), the reference catalog's, and the stage's options; the CRDS files are
# fixed by the file (its own context) or by the context the options name.
function image_stage_inputs(ctx, u)
    inputs = image_inputs(Dict(u.name => image_hash(ctx.run_dir, ctx.settings.images[u.index])))
    r = resolve_images!(ctx.settings)[u.name]
    for (label, path) in r.files
        inputs["$label file $path"] = file_hash(path)
    end
    # the image's σ of broaden, as a value: changing broaden makes stale only the images whose σ it changes
    r.broaden == (0.0, 0.0) || (inputs["psf broaden"] = "σy $(r.broaden[1]), σx $(r.broaden[2])")
    for (n, o) in r.orientations
        inputs["psf extended_orientation $n"] = string(o)
    end
    a = ctx.settings.astrometry
    return a === nothing ? inputs : merge(inputs, reference_input(a))
end

# The number of an ePSF's nodes: one for a PSF the same everywhere.
n_nodes(psf) = psf isa CrowdPhot.PSF.GriddedPSFModel ? length(psf.psfs) : 1

# `x` (a keyword-constructed struct, as the options are) with the fields `kw` changed.
with_fields(x::T; kw...) where {T} = T(; (f => getfield(x, f) for f in fieldnames(T))..., kw...)

# The bootstrap's report as the image's record holds it: its star counts after each cut, the build, the smoothing, the
# refinement's steps, the PSF stars' χ²/dof, and the ePSF's extent; `band_limit` the cutoff it used.
function bootstrap_record(rp, band_limit)
    st = rp.stars; rf = only(rp.refine)
    out = Dict{String, Any}("stars" => Dict{String, Any}(string(k) => st[k] for k in (:catalog, :snr, :cutout, :isolated, :sharpness, :chisq,
                                                                                         :compactness, :chosen, :build, :reserve, :per_phase)),
                            "smooth" => rp.smooth.used, "refine_steps" => length(rf.steps), "refine_converged" => rf.steps_converged,
                            "chi2_fit" => rp.chi2_fit, "chi2_reserve" => rp.chi2_reserve, "half_width" => rp.R, "oversampling" => rp.oversampling,
                            "fwhm_start" => rp.fwhm)
    band_limit === nothing || (out["band_limit"] = band_limit)
    rp.extent === nothing || (out["extent"] = rp.extent)            # with wings, the grafted ePSF's half-width
    # the reserved stars' χ²/dof under the median reference, the build, and with check_constant a constant build
    h = rp.heldout
    h === nothing || (out["heldout"] = Dict{String, Any}(string(k) => v for (k, v) in pairs(h) if v !== nothing))
    return out
end

_mags(f, zeropoint) = [x > 0 ? zeropoint - 2.5 * log10(x) : NaN for x in f]

# Each source's factor calibrating the refined PSF `psf` anew at its position: the nodes' factors `after` interpolated
# there as the PSF blends its nodes, the position through `m`, the frame-to-image map, from the catalog's `u` and `v`.
source_factors(psf, after, cat, m) = [((y, x) = m(u, v); CrowdPhot.PSF.interpolate_nodes(psf, after, y, x)) for (u, v) in zip(cat.u, cat.v)]

# The warning for an image whose refined PSF lost its calibration within `radius` (arcsec): a node's factor more than
# 0.1% from 1 (the refinement's window reached past the circle); `nothing` otherwise.
calibration_warning(name, radius, after) = maximum(x -> abs(x - 1), after) <= 1e-3 ? nothing :
    "image $name: the catalog's fluxes are only approximately calibrated: PSF refinement moved light across the $(radius)\" radius of the " *
    "encircled-energy calibration (node factors $(round(minimum(after); digits = 4)) to $(round(maximum(after); digits = 4))); each source's flux " *
    "was corrected by the factor at its position. For an exact calibration, keep the refinement window inside that radius"

# The astrometric fit's statistics, as the record holds them (its per-match table and warnings are left out: the
# warnings are the record's own).
function astrometry_record(rep)
    out = Dict{String, Any}(string(k) => (v isa Symbol ? string(v) : v isa Tuple ? collect(v) : v) for (k, v) in pairs(rep)
                            if v isa Union{Number, Symbol, AbstractString, Tuple})
    haskey(rep, :cv) && (out["cv"] = Dict{String, Any}(string(k) => [getfield(r, k) for r in rep.cv] for k in keys(first(rep.cv))))
    haskey(rep, :map_error) && (out["map_error"] = Dict{String, Any}("y" => rep.map_error.y, "x" => rep.map_error.x))
    if haskey(rep, :phase)
        ph = rep.phase
        out["phase"] = Dict{String, Any}(string(k) => (k === :steps ? [Dict{String, Any}(string(a) => b for (a, b) in pairs(t)) for t in v] : v)
                                         for (k, v) in pairs(ph) if !(k === :reason && v == ""))
    end
    delete!(out, "image")
    return out
end


# The catalog's columns (docs: "catalog.parquet"): positions in the file's pixels (`origin`) and on the sky through
# `to_sky`, less the pixel-phase correction `phase` (a PhaseBias, or nothing), fluxes (`flux`, `flux_err`: the fit's, or
# corrected, each divided by its factor in `fcorr`) and magnitudes, and the fitter's statistics but those one image
# cannot have (the flux-normalized `qfit` ones multiplied by `fcorr`).
function image_catalog(cat, m, to_sky, band, origin, zeropoint; flux = getproperty(cat, Symbol(:flux_, band)), flux_err = getproperty(cat, Symbol(:flux_err_, band)),
                       fcorr = nothing, phase = nothing)
    p = image_positions(cat, m; origin)
    # the pixel-phase correction moves each source by its phase's bias, a fixed offset per source: its errors are the
    # fit's, carried through the map without it (the bias's slope along the pixel is no part of the measurement)
    if phase !== nothing
        b = [CrowdPhot.Astrometry.phase_bias(phase, y, x) for (y, x) in zip(p.y, p.x)]
        p = merge(p, (; y = p.y .- first.(b), x = p.x .- last.(b)))
    end
    shifted(y, x) = phase === nothing ? (y, x) : ((by, bx) = CrowdPhot.Astrometry.phase_bias(phase, y, x); (y - by, x - bx))
    # the sky through `to_sky` at each source's pixel, and the frame covariance carried through the whole map from the
    # fit's frame to the sky
    sky_uv(u, v) = ((y, x) = m(u, v); to_sky(y, x))
    sky_at(u, v) = ((y, x) = m(u, v); to_sky(shifted(y, x)...))
    sky = [(sky_at(u, v)..., sky_errors(sky_uv, u, v, σu, σv, c)...) for (u, v, σu, σv, c) in zip(cat.u, cat.v, cat.u_err, cat.v_err, cat.uv_cov)]
    cols = Pair{String, AbstractVector}["source_id" => collect(cat.source_id)]
    append!(cols, ["x" => p.x, "y" => p.y, "x_err" => p.x_err, "y_err" => p.y_err, "xy_cov" => p.xy_cov])
    append!(cols, ["ra", "dec", "ra_err", "dec_err", "radec_cov"] .=> [getindex.(sky, i) for i in 1:5])
    f, e = flux, flux_err
    append!(cols, ["flux_$band" => f, "flux_err_$band" => e, "mag_$band" => _mags(f, zeropoint),
                   "mag_err_$band" => CrowdPhot.abmag_err.(f, e)])
    # the frame's positions are replaced above; the scatter between images, or between bands, is always NaN with one
    skip = Set(Symbol.(("u", "v", "u_err", "v_err", "uv_cov", "ra", "dec", "ra_err", "dec_err", "radec_cov", "nimg", "shift_chi2", "source_id",
                        "flux_$band", "flux_err_$band", "flux_chi2_$band")))
    for c in propertynames(cat)
        c in skip && continue
        v = collect(getproperty(cat, c))
        # qfit and qfit_expected are per unit of the source's flux: they follow its correction (qfit_z, a ratio, does not)
        fcorr === nothing || !(c in (Symbol(:qfit_, band), Symbol(:qfit_expected_, band))) || (v = v .* fcorr)
        push!(cols, string(c) => v)
    end
    return cols
end

# Rows of NamedTuples as columns: the fields every row has as a number or a name (the history's passes, say, without
# the refinement's nested tables).
function history_columns(history)
    scalar(v) = v isa Union{Number, Symbol, AbstractString}
    names = [k for k in keys(first(history)) if all(h -> haskey(h, k) && scalar(h[k]), history)]
    return [string(k) => [(v = h[k]; v isa Symbol ? string(v) : v) for h in history] for k in names]
end

# The PSF refinement's files (docs: "The PSF refinement's files"): the last step's stars by their catalog source_id
# (psf_stars.parquet); one row per pass and PSF group of each step's statistics (refine.parquet); and each step's
# residual profiles, one row per pass, group, sample, ring, and S/N bin (refine_profiles.parquet).
function write_refine_files(dir, R)
    ps = R.psf_stars
    ps === nothing || write_catalog(joinpath(dir, "psf_stars.parquet"),
                                    Pair{String, AbstractVector}["source_id" => R.catalog.source_id[ps.row], "group" => ps.group, "reserved" => ps.reserve,
                                     "rejected" => ps.rejected, "fitted" => ps.fit, "snr" => ps.snr, "chi2" => ps.chi2, "dof" => ps.dof])
    steps = [merge((; pass = h.pass, group = g, iterations = sum(r.iters; init = 0)), r) for h in R.history
             for (g, r) in enumerate(something(get(h, :refine, nothing), ()))]
    isempty(steps) && return
    write_catalog(joinpath(dir, "refine.parquet"), history_columns(steps))
    edges = CrowdPhot.Joint.RF_SNR_EDGES          # the profiles' S/N bins
    pr = (; pass = Int[], group = Int[], sample = String[], ring = Int[], snr_min = Float64[], snr_max = Float64[], residual = Float64[])
    for r in steps, (sample, P) in (("fit", r.prof_fit), ("reserve", r.prof_reserve)), j in axes(P, 2), i in axes(P, 1)
        push!(pr.pass, r.pass); push!(pr.group, r.group); push!(pr.sample, sample); push!(pr.ring, i - 1)
        push!(pr.snr_min, edges[j]); push!(pr.snr_max, edges[j + 1]); push!(pr.residual, P[i, j])
    end
    write_catalog(joinpath(dir, "refine_profiles.parquet"), [string(k) => v for (k, v) in pairs(pr)])
end

function image_stage_run(ctx, u, dir)
    s = ctx.settings
    im = s.images[u.index]
    image_available(im) || cli_error("image $(im.name): the file $(repr(im.path)) is not found")
    rs = resolve_images!(s)[im.name]
    loader, pf, r, p = rs.loader, rs.psf, s.roman, s.psf
    roman, wfc3 = loader == "roman", loader == "wfc3ir"
    @info "photometry image $(im.name) ($(u.index) of $(length(s.images)))"
    model = p.model
    t_load = @elapsed begin
        if roman
            md = get!(() -> CrowdPhot.load_metadata(im.path; loader = :roman), s.metadata, im.name)
            model === nothing && p.file !== nothing && pf === nothing && @info "  band $(md.band) is not in [photometry.image.psf].file: starting from its CRDS ePSF"
            # the CRDS ePSF: the start, the wings of the bootstrap or of an STDPSF file, or spike_ratio's (its extended PSF)
            context, refs = roman_references(r, md.meta, (model === nothing && pf === nothing) || (p.bootstrap !== nothing && p.extended) ||
                                                         "spike_ratio" in s.columns || (pf !== nothing && pf.format in ("stdpsf", "stpsf") && p.extended) ? ["epsf"] : String[])
            img = load_roman_image(r, im.path, refs)
        elseif wfc3
            context, refs = nothing, Dict{String, String}()
            img = load_wfc3ir_image(s.wfc3ir, im.path)
            model === nothing && p.file !== nothing && pf === nothing && @info "  band $(img.band) is not in [photometry.image.psf].file: starting from its reference set's PSF"
        else
            context, refs = nothing, Dict{String, String}()
            img = load_generic_image(s.generic, im.path, rs)
        end
        offset = get(img, :detector_offset, (0, 0))       # a subarray's place on the full frame (y, x)
        # the start: the model, the PSF file, or the CRDS ePSF (a generic image has one of the first two: resolve_images!)
        if model !== nothing
            path, format, psf = "", "model", model.psf
            what = "model $(model.profile) (tabulated at oversampling $(model.oversampling) over $(model.size) FWHM)"
        elseif pf === nothing && wfc3
            # the reference set's STDPSF, from CrowdPhot's cache (downloaded unless CROWDPHOT_OFFLINE is set)
            d = CrowdPhot.WFC3IR.default_psf(img.band; s.wfc3ir.reference_set)
            path, format, psf = d.path, "stdpsf", read_psf_file(d.path, "stdpsf", p; border = 0)
            refs["psf"] = d.name
            what = "PSF $(d.name) (reference set $(s.wfc3ir.reference_set))"
        else
            path, format = pf === nothing ? (refs["epsf"], "roman") : (pf.path, pf.format)
            # an STPSF grid's detector pixels include Roman's reference border
            psf = read_psf_file(path, format, p; border = roman ? CrowdPhot.Roman.REFERENCE_BORDER : 0)
            what = pf === nothing ? "ePSF $(basename(path)) (CRDS context $context)" : "PSF $(basename(path)) ($format)"
            # a Roman image's STDPSF (an empirical core, about 12 px) or STPSF grid (a whole model, continued beyond its edge):
            # with extended, its CRDS ePSF's extended PSF grafted on as onto a CRDS file's nodes, so bright stars' wings and
            # spikes are modeled
            if roman && format in ("stdpsf", "stpsf") && p.extended
                w = CrowdPhot.Roman.crds_extended_epsf(refs["epsf"]; psf_subtype = p.ipc ? "psf" : "psf_noipc", pixel_integration = Symbol(p.pixel_integration),
                                                       extended_orientation = get(p.extended_orientation, basename(refs["epsf"]), :auto))
                w.oversampling == psf.psfs[1].oversampling || cli_error("image $(im.name): [photometry.image.psf].extended grafts the CRDS extended PSF ($(basename(refs["epsf"])), " *
                                                     "oversampling $(w.oversampling[1])) onto $(basename(path)), of oversampling $(psf.psfs[1].oversampling[1]): set extended = false")
                g = CrowdPhot.Roman.graft_extended(psf, w, p.extent; whole_model = format == "stpsf")
                g === psf || (what *= ", with the extended PSF of $(basename(refs["epsf"])) grafted on to $(p.extent) px")
                psf = g
            end
        end
        # a PSF file's nodes are on the full frame: on a subarray, the image's pixels are fewer by its offset
        psf = shift_nodes(psf, .-offset)
        σ = rs.broaden
        σ == (0.0, 0.0) || (psf = CrowdPhot.PSF.broaden(psf, σ))
    end
    detector = get(img, :detector, nothing)
    # spike_ratio's wings: the CRDS ePSF's extended PSF (resolve_images! has checked the image is Roman's)
    ext = "spike_ratio" in s.columns ?
          CrowdPhot.Roman.crds_extended_epsf(refs["epsf"]; psf_subtype = p.ipc ? "psf" : "psf_noipc", pixel_integration = Symbol(p.pixel_integration),
                                             extended_orientation = get(p.extended_orientation, basename(refs["epsf"]), :auto)) : nothing
    ji = CrowdPhot.Joint.JointImage(img.data, img.weight, psf, img.to_sky; band = img.band, img.flux_scale, img.epoch, wings = ext)
    frame = CrowdPhot.Joint.TanGrid([ji])
    dev = device!(ctx)
    o = s.options
    @info "  loaded in $(round(t_load; digits = 1)) s: $(img.band), $(size(img.data, 1)) x $(size(img.data, 2)) px; $what, $(n_nodes(psf)) " *
          "node$(n_nodes(psf) > 1 ? "s" : "")" * (σ == (0.0, 0.0) ? "" : ", broadened by σ = $(σ[1]) x $(σ[2]) px (y x)")
    # the PSF's cutoff, only where it is used (the bootstrap, or the fit's refinement with band_prior)
    bl = p.bootstrap !== nothing || p.band_prior ? band_cutoff(p.band_limit, img.band, loader) : nothing
    boot = nothing
    if p.bootstrap !== nothing
        # a Roman image's bootstrap with extended: the CRDS ePSF's extended PSF as its wings, at the bootstrap's oversampling
        wings = roman && p.extended ? CrowdPhot.Roman.crds_extended_epsf(refs["epsf"]; psf_subtype = p.ipc ? "psf" : "psf_noipc",
                                                                         pixel_integration = Symbol(p.pixel_integration),
                                                                         extended_orientation = get(p.extended_orientation, basename(refs["epsf"]), :auto)) : nothing
        wings === nothing || wings.oversampling == (p.bootstrap.kw.oversampling, p.bootstrap.kw.oversampling) ||
            cli_error("image $(im.name): [photometry.image.psf].extended grafts the CRDS extended PSF ($(basename(refs["epsf"])), oversampling " *
                      "$(wings.oversampling[1])) onto the bootstrap's ePSF, of oversampling $(p.bootstrap.kw.oversampling): set " *
                      "[photometry.image.psf.bootstrap].oversampling = $(wings.oversampling[1]), or extended = false")
        t_boot = @elapsed (B = CrowdPhot.Joint.bootstrap_psf([ji], frame; p.bootstrap.kw..., band_limit = bl, refine_kw = p.bootstrap.refine_kw,
                                                             options = o, backend = dev.backend, T = precision_type(ctx), wings, extent = p.extent))
        boot = bootstrap_record(B.report, bl)
        st = B.report.stars
        @info "  bootstrap in $(round(t_boot; digits = 1)) s: $(st.chosen) PSF stars (of $(st.catalog) sources: S/N $(st.snr), cutout $(st.cutout), " *
              "isolated $(st.isolated), on the locus $(st.chosen)), $(st.build) built from, $(st.reserve) reserved, " *
              "$(round(st.per_phase; digits = 1)) per sub-pixel phase; $(boot["refine_steps"]) refinement steps; χ²/dof of the PSF stars " *
              "$(round(boot["chi2_fit"]; sigdigits = 3)), reserved $(round(boot["chi2_reserve"]; sigdigits = 3)); its ePSF $(2B.report.R + 1) px across " *
              "at oversampling $(B.report.oversampling)$(bl === nothing ? "" : ", band limit $(round(bl; sigdigits = 3)) cycles/px")" *
              (haskey(boot, "heldout") ? "; held-out χ²/dof: " * join(("$k $(round(v; sigdigits = 3))" for (k, v) in sort!(collect(boot["heldout"]))), ", ") : "")
        psf = B.psf
        ji = CrowdPhot.Joint.JointImage(img.data, img.weight, psf, img.to_sky; band = img.band, img.flux_scale, img.epoch, wings = ext)
    end
    # the loader's calibration of the PSF the fit starts from, for total fluxes (Roman's, WFC3/IR's; none for a generic
    # image), unless its table turns it off ([images.<loader>].total_fluxes = false: the PSF's own normalization)
    calibrate = roman ? r.total_fluxes : wfc3 ? s.wfc3ir.total_fluxes : true
    cal = calibrate ? CrowdPhot.calibrate_psf(psf, img; loader = Symbol(loader)) : (; psf, calibration = nothing)
    calibrate || @info "  PSF not calibrated ([images.$loader].total_fluxes = false): fluxes in the PSF's own normalization"
    pc = cal.calibration
    if pc !== nothing
        psf = cal.psf
        ji = CrowdPhot.Joint.JointImage(img.data, img.weight, psf, img.to_sky; band = img.band, img.flux_scale, img.epoch, wings = ext)
        lo, hi = round.(extrema(pc.node_scale); digits = 4)
        @info "  PSF calibrated for total fluxes: each node scaled to $(round(pc.encircled_energy; digits = 4)) within $(round(pc.radius; digits = 4))\" on the sky, $(pc.table)'s " *
              "encircled energy there (by $lo to $hi)"
    end
    # the fit's refinement with the band prior, the image's cutoff (asked for by [photometry.image.psf.refine].band_prior)
    if p.band_prior && o.psf_refine !== nothing
        bl === nothing && cli_error("image $(im.name): [photometry.image.psf.refine].band_prior = true, and there is no band_limit for its band $(img.band)")
        o = with_fields(o; psf_refine = with_fields(o.psf_refine; band_limit = Float64(bl)))
    end
    R = CrowdPhot.Joint.fit_joint_multipass([ji], frame; backend = dev.backend, T = precision_type(ctx), options = o, show_trace = true,
                                            products = Tuple(Symbol.(s.products)), columns = Tuple(Symbol.(s.columns)))
    origin = img.pixel_origin
    # refinement keeps its window's sums, not the calibration circle's: each source's flux is divided by the factor that
    # calibrates the refined PSF anew at its position, 1 while the window stays inside the circle
    refined = o.psf_refine !== nothing
    final = refined ? only(R.psfs) : psf
    # refinement makes a constant start (an ImagePSF) a grid of one node at (0, 0): it is the same everywhere, as the start
    # (calibrated, and written, at the image's center, not at that node)
    psf isa CrowdPhot.PSF.ImagePSF && final isa CrowdPhot.PSF.GriddedPSFModel && length(final.psfs) == 1 && (final = only(final.psfs))
    after = refined && pc !== nothing ? CrowdPhot.calibrate_psf(final, img; loader = Symbol(loader)).calibration.node_scale : nothing
    fcorr = after === nothing ? ones(length(R.catalog)) : source_factors(final, after, R.catalog, only(R.maps))
    frange = isempty(fcorr) ? [1.0, 1.0] : collect(extrema(fcorr))
    msg = after === nothing ? nothing : calibration_warning(im.name, pc.radius, after)
    msg === nothing || @warn msg
    b = img.band
    flux, flux_err = getproperty(R.catalog, Symbol(:flux_, b)) ./ fcorr, getproperty(R.catalog, Symbol(:flux_err_, b)) ./ fcorr
    # the astrometric correction, from the catalog's stars in the image's pixels; the catalog's sky positions take it
    a = s.astrometry
    to_sky, sky_map, arec, phase = img.to_sky, "wcs", nothing, nothing
    phase_note = "no astrometric reference"
    if a !== nothing
        t_astrometry = @elapsed begin
            stars = merge(image_positions(R.catalog, only(R.maps); origin),
                          NamedTuple{(Symbol(:flux_, b), Symbol(:flux_err_, b), Symbol(:mag_, b))}((flux, flux_err, _mags(flux, img.zeropoint))))
            gaia = reference_catalog(a, img)
            A = fit_image_astrometry(stars, gaia, img; a.options, a.reference, pixel_origin = origin, observer_fallback = roman ? :l2 : :earth)
        end
        arec = astrometry_record(A.report)
        if A.map !== nothing
            write_astrometry(joinpath(dir, "astrometry.toml"), A.map; image = im.name, image_hash = image_hash(ctx.run_dir, im))
            to_sky, sky_map = corrected_to_sky(A.map, img.to_sky), a.kind
            rp = A.report; mpx(v) = round(1000v; digits = 1)
            @info "  astrometry in $(round(t_astrometry; digits = 1)) s: $(rp.n_matched) matches, $(rp.n_used) used, order $(rp.order) ($(rp.order_choice)), " *
                  "rms $(mpx(rp.rms_y)) x $(mpx(rp.rms_x)) mpx, the map's error $(mpx(rp.map_error.y)) x $(mpx(rp.map_error.x)) mpx (y x)"
            ph = rp.phase; phase = A.phase
            phase_note = ph.applied ? "applied, $(ph.terms) harmonic$(ph.terms == 1 ? "" : "s"), rms $(mpx(ph.rms_y)) x $(mpx(ph.rms_x)) mpx (y x)" : ph.reason
            @info "  pixel-phase correction: " * (ph.applied ? "$phase_note, p = $(round(ph.p; sigdigits = 2))" : phase_note)
        else
            phase_note = "no astrometric correction"
        end
    end
    t_write = time()
    write_catalog(joinpath(dir, "catalog.parquet"), image_catalog(R.catalog, only(R.maps), to_sky, img.band, origin, img.zeropoint; flux, flux_err, fcorr, phase);
                  units = Dict("x" => "pix", "y" => "pix", "x_err" => "pix", "y_err" => "pix", "xy_cov" => "pix2", "ra" => "deg", "dec" => "deg",
                               "ra_err" => "deg", "dec_err" => "deg", "radec_cov" => "deg2", "flux_$(img.band)" => img.flux_unit,
                               "flux_err_$(img.band)" => img.flux_unit, "mag_$(img.band)" => "mag", "mag_err_$(img.band)" => "mag"),
                  meta = Dict("band" => img.band, "flux_unit" => img.flux_unit, "mag_system" => img.mag_system, "zeropoint" => string(img.zeropoint),
                              "pixel_origin" => string(origin), "epoch" => string(img.epoch), "phase_correction" => phase_note, "sky_map" => sky_map, "image" => im.name,
                              "format_version" => string(IMAGE_CATALOG_VERSION),
                              # a Vega zeropoint's source: the observatory's own AB-Vega offset (none of CrowdPhot's)
                              (haskey(refs, "abvegaoffset") ? ("zeropoint_source" => "the AB-Vega offset of $(basename(refs["abvegaoffset"])), CRDS context $context",) : ())...,
                              (something(get(img, :zeropoint_source, nothing), "") == "" ? () : ("zeropoint_source" => img.zeropoint_source,))...,
                              (pc === nothing ? () : ("psf_calibration" => "each PSF node scaled to $(pc.encircled_energy) within $(pc.radius)\" of its center on the sky, the encircled energy there of $(pc.table)" *
                                                                         (haskey(img, :reference_set) ? " (reference set $(img.reference_set))" : "") *
                                                                         (after === nothing ? "" : "; refined in the fit, each source's flux divided by the factor calibrating the refined PSF anew at its position ($(round(frange[1]; digits = 5)) to $(round(frange[2]; digits = 5)))"),))...,
                              (calibrate ? () : ("psf_calibration" => "none ([images.$loader].total_fluxes = false): the fluxes are in the PSF's own normalization",))...,
                              (haskey(img, :pixel_area_map) ? ("pixel_area_map" => img.pixel_area_map,) : ())...,
                              (offset == (0, 0) ? () : ("detector_offset" => join(offset, " "),))...))
    write_catalog(joinpath(dir, "history.parquet"), history_columns(R.history))
    refined && write_refine_files(dir, R)
    # each product on the image's own pixels, in its file's format with its file's WCS (an L2 file's layout for Roman, a
    # FITS image's WCS keywords for a FITS image), in the catalog's flux unit per pixel: the fit's products are in the
    # image's data units, and flux_scale is data units per flux_unit (each product is linear in the data)
    unit = "$(img.flux_unit)/pixel"
    for name in s.products
        a = only(getproperty(R.products, Symbol(name))) ./ img.flux_scale
        if roman
            meta = Dict{String, Any}("image" => im.name, "product" => name, "pixel_origin" => origin, "unit" => unit)
            CrowdPhot.Roman.write_image(joinpath(dir, "$name.asdf"), a; wcs = img.meta["wcs"], meta)
        else
            meta = Dict{String, Any}("IMAGE" => im.name, "PRODUCT" => name, "PIXORIG" => origin, "BUNIT" => unit)
            CrowdPhot.GenericFITS.write_image(joinpath(dir, "$name.fits"), a; header = img.meta, meta)
        end
    end
    card(k) = string(something(get(img.meta, k, nothing), ""))
    # psf.fits in the normalization the fit started from: the calibration undone, node by node, so that any later fit
    # calibrates it as it would its own start; and on the full frame's pixels, as PSF files are
    # with the pixel-phase correction, shifted phase by phase so that a star it fits lands where the catalog puts it: by
    # the harmonics the PSF's sampling holds (below half its oversampling), which the record notes
    os = final isa CrowdPhot.PSF.ImagePSF ? final.oversampling : first(final.psfs).oversampling
    pphase = phase === nothing ? nothing : CrowdPhot.Astrometry.phase_harmonics(phase, CrowdPhot.Astrometry.psf_harmonics(os))
    phase === nothing || (arec["phase"]["psf_terms"] = pphase === nothing ? 0 : length(pphase.cy) ÷ 2)
    phased = pphase === nothing ? final : CrowdPhot.PSF.shift_phases(final, pphase)
    written = shift_nodes(pc === nothing ? phased : CrowdPhot.PSF.scale_nodes(phased, inv.(pc.node_scale)), offset)
    kw = (; border = roman ? CrowdPhot.Roman.REFERENCE_BORDER : 0, window = refined ? something(o.psf_refine.window, o.fit.fit_rad) : 0,
          instrument = roman ? "WFI" : card("INSTRUME"), detector = something(detector, roman ? "" : card("DETECTOR")), filter = img.band)
    # a PSF the same everywhere (a model's, or a bootstrap's without nodes) is a grid of one node at the image's center
    written isa CrowdPhot.PSF.ImagePSF ? write_stpsf(joinpath(dir, "psf.fits"), written; position = ((size(img.data, 1) + 1) / 2, (size(img.data, 2) + 1) / 2) .+ offset, kw...) :
                                        write_stpsf(joinpath(dir, "psf.fits"), written; kw...)
    @info "  wrote $(length(R.catalog)) sources in $(round(time() - t_write; digits = 1)) s"
    # the CRDS references, when any was used
    crds = context === nothing ? nothing : Dict{String, Any}("context" => context, "context_requested" => r.crds_context_requested,
                                                             (k => basename(refs[k]) for k in ("epsf", "area", "abvegaoffset", "apcorr") if haskey(refs, k))...)
    start = model !== nothing ? Dict{String, Any}("kind" => "model", "profile" => model.profile) :
            pf === nothing && wfc3 ? Dict{String, Any}("kind" => "reference", "entry" => refs["psf"], "reference_set" => s.wfc3ir.reference_set) :
            Dict{String, Any}("kind" => pf === nothing ? "crds" : "file", "file" => pf === nothing ? basename(path) : path)
    pf === nothing || model !== nothing || (start["format"] = format)
    σ == (0.0, 0.0) || (start["broaden"] = [σ...])
    bl === nothing || (start["band_limit"] = bl)
    format == "roman" && merge!(start, Dict{String, Any}("spectral_type" => p.spectral_type, "defocus" => p.defocus, "ipc" => p.ipc,
                                                                  "pixel_integration" => p.pixel_integration))
    return Dict{String, Any}(
        "image" => Dict{String, Any}("name" => im.name, "loader" => loader, "band" => img.band, "detector" => something(detector, ""),
                                     "epoch" => img.epoch, "pixel_origin" => origin, "size" => [size(img.data)...], "flux_unit" => img.flux_unit,
                                     "mag_system" => img.mag_system, "zeropoint" => img.zeropoint, "jy_per_unit" => something(get(img, :jy_per_unit, nothing), NaN),
                                     (haskey(img, :pixel_area_map) ? ("pixel_area_map" => img.pixel_area_map,) : ())...,
                                     (offset == (0, 0) ? () : ("detector_offset" => [offset...],))...),
        "psf_start" => start,
        (boot === nothing ? () : ("bootstrap" => boot,))...,
        (pc === nothing ? () : ("psf_calibration" => Dict{String, Any}(
            "radius" => pc.radius, "encircled_energy" => pc.encircled_energy, "table" => pc.table, "node_scale" => pc.node_scale,
            # the factor that calibrates the refined PSF anew, each node (1 where the refinement kept the calibration: it keeps
            # its window's sum, not the circle's), and the range of the sources' corrections, which it sets
            (after === nothing ? () : ("node_scale_after_refinement" => after, "flux_correction" => frange))...),))...,
        (crds === nothing ? () : ("crds" => crds,))...,
        "fit" => Dict{String, Any}("converged" => R.converged, "sources" => length(R.catalog), "passes" => length(R.history),
                                   "seconds_setup" => R.t_setup, "seconds_final" => R.t_final),
        (arec === nothing ? () : ("astrometry" => arec,))...)
end

register_stage!(Stage(name = "photometry image", table = "photometry.image", unit = :image, parallel = true, tasks = true, fits = true,
                      settings = image_stage_settings, units = image_units, inputs = image_stage_inputs, run = image_stage_run))
