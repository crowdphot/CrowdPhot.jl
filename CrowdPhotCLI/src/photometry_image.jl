# The `photometry image` stage (docs/src/cli/photometry_image.md): each image fitted alone, from its starting PSF,
# with PSF refinement when configured; its catalog in the file's pixels and on the sky, its fitted ePSF, and the
# history of its passes, with a reference its astrometric correction, with refinement the refinement's files, and the
# products asked for.  So far an image starts from its Roman CRDS ePSF or from a PSF file; the other starts and
# `columns` are not built yet.

const IMAGE_STAGE_KEYS = ("products", "columns", "backend", "precision", "psf", "loop", "fit", "detection", "psf_refine", "astrometry")
const PSF_START_KEYS = ("file", "format", "spectral_type", "defocus", "ipc", "pixel_integration")
const PSF_LATER_KEYS = ("model", "broaden", "oversampling", "size", "nodes", "bootstrap", "check_constant")
# What a path in `[photometry.image.psf].file` may contain, each replaced by the image's own
const PSF_PLACEHOLDERS = ("name", "band", "detector")
const IMAGE_CATALOG_VERSION = 1
# The per-image arrays `products` may name (docs: "Products"), each one of fit_joint_multipass's products
const IMAGE_PRODUCTS = ("residual", "model", "background", "rms")

# `[photometry.image.psf]`: a PSF file, or the Roman CRDS ePSF's choices; the other starts are errors until they are
# built.  `file` is not among the recorded options: each image's own file is one of its inputs, so that a change of
# `file` makes stale only the images whose file it changes.
function psf_start_settings(cfg::Config)
    tn = "photometry.image.psf"
    t = subtable(cfg, tn)
    check_keys(t, tn, (PSF_START_KEYS..., PSF_LATER_KEYS...))
    check_conflicts(t, tn, (("file", "model"),))
    later = t === nothing ? String[] : sort!([k for k in PSF_LATER_KEYS if haskey(t, k)])
    isempty(later) || cli_error("$(join(keyname.(tn, later), ", ")): not supported yet; this version starts an image from its Roman CRDS ePSF or from a file")
    integration = setting(t, tn, "pixel_integration", String; default = "exact")
    integration in ("exact", "box") || cli_error("[photometry.image.psf].pixel_integration must be \"exact\" or \"box\", not $(repr(integration))")
    file = psf_file_setting(cfg, t, tn)
    format = setting(t, tn, "format", String; default = nothing)
    format === nothing || format in PSF_FORMATS || cli_error("[photometry.image.psf].format must be one of $(join(repr.(PSF_FORMATS), ", ")), not $(repr(format))")
    if format !== nothing && file === nothing
        @warn "[photometry.image.psf].format has no effect without [photometry.image.psf].file"
        format = nothing
    end
    s = (; spectral_type = setting(t, tn, "spectral_type", String; default = "G2V"), defocus = setting(t, tn, "defocus", Float64; default = 0.0),
         ipc = setting(t, tn, "ipc", Bool; default = true), pixel_integration = integration)
    rec = Dict{String, Any}(string(k) => v for (k, v) in pairs(s))
    format === nothing || (rec["format"] = format)
    return merge(s, (; file, format)), rec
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
starting PSF, the fitting options with `[photometry.image.psf_refine]`, and with a reference the astrometric fit's
(`astrometry_settings`).  Its recorded options are the fitting options' tables, those of the loaders it may use
(`images.roman`, `images.generic_fits`), `photometry.image.psf`, and the astrometry's, defaults included.
"""
function image_stage_settings(cfg::Config)
    t = subtable(cfg, "photometry.image")
    check_keys(t, "photometry.image", IMAGE_STAGE_KEYS)
    t !== nothing && haskey(t, "columns") && cli_error("[photometry.image].columns: not supported yet")
    products = setting(t, "photometry.image", "products", Vector{String}; default = String[])
    bad = setdiff(products, IMAGE_PRODUCTS)
    isempty(bad) || cli_error("[photometry.image].products: unknown $(join(repr.(bad), ", ")); valid: $(join(repr.(IMAGE_PRODUCTS), ", "))")
    products = sort!(unique(products))
    loader = images_settings(cfg).loader
    psf, psf_rec = psf_start_settings(cfg)
    options, record = fitting_options(cfg, "photometry.image"; psf_refine = true)
    # the options of each loader the run may use: with "auto", both
    roman = generic = nothing
    loader == "generic_fits" || ((roman, record["images.roman"]) = roman_loader_settings(cfg))
    loader == "roman" || ((generic, record["images.generic_fits"]) = generic_loader_settings(cfg))
    record["photometry.image.psf"] = psf_rec
    record["photometry.image"] = Dict{String, Any}("products" => products)
    astrometry = astrometry_settings(cfg, "photometry.image")
    astrometry === nothing || merge!(record, astrometry.record)
    # each image's loader, PSF file and planes (`resolve_images!`), and the metadata read for them, filled by `image_units`
    # and kept for the image's run, so that a process reads each only once
    return (; images = read_images(cfg), loader, roman, generic, psf, resolved = Dict{String, Any}(), metadata = Dict{String, Any}(), options,
            astrometry, products), record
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
of the run's; and a generic image has a band, a WCS, its errors' table, a starting PSF (it has no default), and with
an astrometric reference an epoch.  A Roman image's metadata is read only when its PSF file's path needs it; a
generic image's always.
"""
function resolve_images!(s)
    out = s.resolved
    isempty(out) || return out
    f, g = s.psf.file, s.generic
    roman_meta = f isa AbstractDict || (f isa String && occursin(r"\{(band|detector)\}", f))
    bands, absent, formats = Set{String}(), String[], Dict{String, String}()
    for im in s.images
        isfile(im.path) || cli_error("image $(im.name): the file $(repr(im.path)) is not found")
        loader = s.loader == "auto" ? string(CrowdPhot.image_loader(im.path)) : s.loader
        generic = loader == "generic_fits"
        md = if generic
            get!(() -> CrowdPhot.GenericFITS.load_metadata(im.path; generic_metadata_options(g)...), s.metadata, im.name)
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
        md === nothing || md.band === nothing || push!(bands, md.band)
        q = f isa AbstractDict ? get(f, md.band, nothing) : f
        generic && q === nothing &&
            cli_error("image $(im.name) is a FITS image, which has no default starting PSF: [photometry.image.psf].file must give one" *
                      (f isa AbstractDict ? " (its band $(md.band) is not in the table)" : ""))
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
        r = (; loader, psf, files)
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
    if f isa AbstractDict
        extra = sort!(collect(setdiff(keys(f), bands)))
        isempty(extra) || cli_error("[photometry.image.psf].file: no image of the run is in band $(join(extra, ", ")) (the run's bands: $(join(sort!(collect(bands)), ", ")))")
    end
    isempty(absent) || cli_error("$(length(absent)) file$(length(absent) > 1 ? "s are" : " is") not found:\n  " * join(absent, "\n  "))
    return out
end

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
    for (label, path) in resolve_images!(ctx.settings)[u.name].files
        inputs["$label file $path"] = file_hash(path)
    end
    a = ctx.settings.astrometry
    return a === nothing ? inputs : merge(inputs, reference_input(a))
end

_mags(f, zeropoint) = [x > 0 ? zeropoint - 2.5 * log10(x) : NaN for x in f]

# The astrometric fit's statistics, as the record holds them (its per-match table and warnings are left out: the
# warnings are the record's own).
function astrometry_record(rep)
    out = Dict{String, Any}(string(k) => (v isa Symbol ? string(v) : v isa Tuple ? collect(v) : v) for (k, v) in pairs(rep)
                            if v isa Union{Number, Symbol, AbstractString, Tuple})
    haskey(rep, :cv) && (out["cv"] = Dict{String, Any}(string(k) => [getfield(r, k) for r in rep.cv] for k in keys(first(rep.cv))))
    haskey(rep, :map_error) && (out["map_error"] = Dict{String, Any}("y" => rep.map_error.y, "x" => rep.map_error.x))
    delete!(out, "image")
    return out
end


# The catalog's columns (docs: "catalog.parquet"): positions in the file's pixels (`origin`) and on the sky through
# `to_sky`, fluxes and magnitudes, and the fitter's statistics but those one image cannot have.
function image_catalog(cat, m, to_sky, band, origin, zeropoint)
    p = image_positions(cat, m; origin)
    # the sky through `to_sky` at each source's pixel, and the frame covariance carried through the whole map from the
    # fit's frame to the sky
    sky_uv(u, v) = ((y, x) = m(u, v); to_sky(y, x))
    sky = [(sky_uv(u, v)..., sky_errors(sky_uv, u, v, σu, σv, c)...) for (u, v, σu, σv, c) in zip(cat.u, cat.v, cat.u_err, cat.v_err, cat.uv_cov)]
    cols = Pair{String, AbstractVector}["source_id" => collect(cat.source_id)]
    append!(cols, ["x" => p.x, "y" => p.y, "x_err" => p.x_err, "y_err" => p.y_err, "xy_cov" => p.xy_cov])
    append!(cols, ["ra", "dec", "ra_err", "dec_err", "radec_cov"] .=> [getindex.(sky, i) for i in 1:5])
    f, e = getproperty(cat, Symbol(:flux_, band)), getproperty(cat, Symbol(:flux_err_, band))
    append!(cols, ["flux_$band" => f, "flux_err_$band" => e, "mag_$band" => _mags(f, zeropoint),
                   "mag_err_$band" => [x > 0 ? 2.5 / log(10) * s / x : NaN for (x, s) in zip(f, e)]])
    # the frame's positions are replaced above; the scatter between images, or between bands, is always NaN with one
    skip = Set(Symbol.(("u", "v", "u_err", "v_err", "uv_cov", "ra", "dec", "ra_err", "dec_err", "radec_cov", "nimg", "shift_chi2", "source_id",
                        "flux_$band", "flux_err_$band", "flux_chi2_$band")))
    for c in propertynames(cat)
        c in skip || push!(cols, string(c) => collect(getproperty(cat, c)))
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
    isfile(im.path) || cli_error("image $(im.name): the file $(repr(im.path)) is not found")
    rs = resolve_images!(s)[im.name]
    loader, pf, r, p = rs.loader, rs.psf, s.roman, s.psf
    roman = loader == "roman"
    @info "photometry image $(im.name) ($(u.index) of $(length(s.images)))"
    t_load = @elapsed begin
        if roman
            md = get!(() -> CrowdPhot.load_metadata(im.path; loader = :roman), s.metadata, im.name)
            p.file === nothing || pf !== nothing || @info "  band $(md.band) is not in [photometry.image.psf].file: starting from its CRDS ePSF"
            context, refs = roman_references(r, md.meta, pf === nothing ? ["epsf"] : String[])
            path, format = pf === nothing ? (refs["epsf"], "roman") : (pf.path, pf.format)
            img = load_roman_image(r, im.path, refs)
        else
            # a generic image always has its PSF file (`resolve_images!`)
            context, refs, path, format = nothing, Dict{String, String}(), pf.path, pf.format
            img = load_generic_image(s.generic, im.path, rs)
        end
        # an STPSF grid's detector pixels include Roman's reference border
        psf = read_psf_file(path, format, p; border = roman ? CrowdPhot.Roman.REFERENCE_BORDER : 0)
    end
    detector = get(img, :detector, nothing)
    ji = CrowdPhot.Joint.JointImage(img.data, img.weight, psf, img.to_sky; band = img.band, img.flux_scale, img.epoch)
    frame = CrowdPhot.Joint.TanGrid([ji])
    dev = device!(ctx)
    o = s.options
    @info "  loaded in $(round(t_load; digits = 1)) s: $(img.band), $(size(img.data, 1)) x $(size(img.data, 2)) px; " *
          (pf === nothing ? "ePSF $(basename(path)) (CRDS context $context)" : "PSF $(basename(path)) ($format)") * ", $(length(psf.psfs)) nodes"
    R = CrowdPhot.Joint.fit_joint_multipass([ji], frame; backend = dev.backend, T = precision_type(ctx), options = o, show_trace = true,
                                            products = Tuple(Symbol.(s.products)))
    origin = img.pixel_origin
    # the astrometric correction, from the catalog's stars in the image's pixels; the catalog's sky positions take it
    a = s.astrometry
    to_sky, sky_map, arec = img.to_sky, "wcs", nothing
    if a !== nothing
        t_astrometry = @elapsed begin
            b = img.band; f, e = getproperty(R.catalog, Symbol(:flux_, b)), getproperty(R.catalog, Symbol(:flux_err_, b))
            stars = merge(image_positions(R.catalog, only(R.maps); origin),
                          NamedTuple{(Symbol(:flux_, b), Symbol(:flux_err_, b), Symbol(:mag_, b))}((f, e, _mags(f, img.zeropoint))))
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
        end
    end
    t_write = time()
    write_catalog(joinpath(dir, "catalog.parquet"), image_catalog(R.catalog, only(R.maps), to_sky, img.band, origin, img.zeropoint);
                  units = Dict("x" => "pix", "y" => "pix", "x_err" => "pix", "y_err" => "pix", "xy_cov" => "pix2", "ra" => "deg", "dec" => "deg",
                               "ra_err" => "deg", "dec_err" => "deg", "radec_cov" => "deg2", "flux_$(img.band)" => img.flux_unit,
                               "flux_err_$(img.band)" => img.flux_unit, "mag_$(img.band)" => "mag", "mag_err_$(img.band)" => "mag"),
                  meta = Dict("band" => img.band, "flux_unit" => img.flux_unit, "mag_system" => img.mag_system, "zeropoint" => string(img.zeropoint),
                              "pixel_origin" => string(origin), "epoch" => string(img.epoch), "sky_map" => sky_map, "image" => im.name,
                              "format_version" => string(IMAGE_CATALOG_VERSION)))
    write_catalog(joinpath(dir, "history.parquet"), history_columns(R.history))
    refined = o.psf_refine !== nothing
    refined && write_refine_files(dir, R)
    # each product on the image's own pixels, in its file's format with its file's WCS (an L2 file's layout for Roman, a
    # FITS image's WCS keywords for a FITS image), in the catalog's flux unit per pixel: the fit's products are in the
    # image's data units, and flux_scale is data units per flux_unit (each product is linear in the data)
    unit = "$(img.flux_unit) per pixel"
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
    write_stpsf(joinpath(dir, "psf.fits"), refined ? only(R.psfs) : psf; border = roman ? CrowdPhot.Roman.REFERENCE_BORDER : 0,
                window = refined ? something(o.psf_refine.window, o.fit.fit_rad) : 0, instrument = roman ? "WFI" : card("INSTRUME"),
                detector = something(detector, roman ? "" : card("DETECTOR")), filter = img.band)
    @info "  wrote $(length(R.catalog)) sources in $(round(time() - t_write; digits = 1)) s"
    # the CRDS references, when any was used
    crds = context === nothing ? nothing : Dict{String, Any}("context" => context, "context_requested" => r.crds_context_requested,
                                                             (k => basename(refs[k]) for k in ("epsf", "area") if haskey(refs, k))...)
    start = Dict{String, Any}("kind" => pf === nothing ? "crds" : "file", "file" => pf === nothing ? basename(path) : path)
    pf === nothing || (start["format"] = format)
    format == "roman" && merge!(start, Dict{String, Any}("spectral_type" => p.spectral_type, "defocus" => p.defocus, "ipc" => p.ipc,
                                                                  "pixel_integration" => p.pixel_integration))
    return Dict{String, Any}(
        "image" => Dict{String, Any}("name" => im.name, "loader" => loader, "band" => img.band, "detector" => something(detector, ""),
                                     "epoch" => img.epoch, "pixel_origin" => origin, "size" => [size(img.data)...], "flux_unit" => img.flux_unit,
                                     "mag_system" => img.mag_system, "zeropoint" => img.zeropoint, "jy_per_unit" => something(get(img, :jy_per_unit, nothing), NaN)),
        "psf_start" => start,
        (crds === nothing ? () : ("crds" => crds,))...,
        "fit" => Dict{String, Any}("converged" => R.converged, "sources" => length(R.catalog), "passes" => length(R.history),
                                   "seconds_setup" => R.t_setup, "seconds_final" => R.t_final),
        (arec === nothing ? () : ("astrometry" => arec,))...)
end

register_stage!(Stage(name = "photometry image", table = "photometry.image", unit = :image, parallel = true, tasks = true, fits = true,
                      settings = image_stage_settings, units = image_units, inputs = image_stage_inputs, run = image_stage_run))
