# The `photometry image` stage (docs/src/cli/photometry_image.md): each image fitted alone, from its starting PSF,
# with PSF refinement when configured; its catalog in the file's pixels and on the sky, its fitted ePSF, and the
# history of its passes.  So far every image starts from its Roman CRDS ePSF; the other starts, the astrometric fit,
# `products` and `columns` are not built yet.

const IMAGE_STAGE_KEYS = ("products", "columns", "backend", "precision", "psf", "loop", "fit", "detection", "psf_refine", "astrometry")
const PSF_START_KEYS = ("spectral_type", "defocus", "ipc", "pixel_integration")
const PSF_LATER_KEYS = ("file", "format", "model", "broaden", "oversampling", "size", "nodes", "bootstrap", "check_constant")
const IMAGE_CATALOG_VERSION = 1

# `[photometry.image.psf]`: so far the Roman CRDS ePSF's choices; the other starts are errors until they are built.
function psf_start_settings(cfg::Config)
    tn = "photometry.image.psf"
    t = subtable(cfg, tn)
    check_keys(t, tn, (PSF_START_KEYS..., PSF_LATER_KEYS...))
    check_conflicts(t, tn, (("file", "model"),))
    later = t === nothing ? String[] : sort!([k for k in PSF_LATER_KEYS if haskey(t, k)])
    isempty(later) || cli_error("$(join(keyname.(tn, later), ", ")): not supported yet; this version starts every image from its Roman CRDS ePSF")
    integration = setting(t, tn, "pixel_integration", String; default = "exact")
    integration in ("exact", "box") || cli_error("[photometry.image.psf].pixel_integration must be \"exact\" or \"box\", not $(repr(integration))")
    s = (; spectral_type = setting(t, tn, "spectral_type", String; default = "G2V"), defocus = setting(t, tn, "defocus", Float64; default = 0.0),
         ipc = setting(t, tn, "ipc", Bool; default = true), pixel_integration = integration)
    return s, Dict{String, Any}(string(k) => v for (k, v) in pairs(s))
end

"""
    image_stage_settings(cfg) -> (settings, options)

The `photometry image` stage's settings: the run's images and loader, the Roman loader's options, the starting PSF,
and the fitting options with `[photometry.image.psf_refine]`.  Its recorded options are the fitting options' tables,
`images.roman` and `photometry.image.psf`, defaults included.
"""
function image_stage_settings(cfg::Config)
    t = subtable(cfg, "photometry.image")
    check_keys(t, "photometry.image", IMAGE_STAGE_KEYS)
    for k in ("products", "columns")
        t !== nothing && haskey(t, k) && cli_error("[photometry.image].$k: not supported yet")
    end
    loader = images_settings(cfg).loader
    roman, roman_rec = roman_loader_settings(cfg)
    psf, psf_rec = psf_start_settings(cfg)
    options, record = fitting_options(cfg, "photometry.image"; psf_refine = true)
    record["images.roman"] = roman_rec
    record["photometry.image.psf"] = psf_rec
    astrometry_reference(cfg) === nothing || @warn "the astrometric fit is not built yet: the catalog's sky positions are the files' WCSs"
    return (; images = read_images(cfg), loader, roman, psf, options), record
end

image_units(ctx) = [Unit(im.name, joinpath(stage_dir(ctx.run_dir, ctx.stage), im.name), i) for (i, im) in enumerate(ctx.settings.images)]

# An image's output depends on its file's content (through the run's image index) and the stage's options; the CRDS
# files are fixed by the file (its own context) or by the context the options name.
image_stage_inputs(ctx, u) = image_inputs(Dict(u.name => image_hash(ctx.run_dir, ctx.settings.images[u.index])))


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
    append!(cols, ["flux_$band" => f, "flux_err_$band" => e, "mag_$band" => [x > 0 ? zeropoint - 2.5 * log10(x) : NaN for x in f],
                   "mag_err_$band" => [x > 0 ? 2.5 / log(10) * s / x : NaN for (x, s) in zip(f, e)]])
    # the frame's positions are replaced above; the scatter between images, or between bands, is always NaN with one
    skip = Set(Symbol.(("u", "v", "u_err", "v_err", "uv_cov", "ra", "dec", "ra_err", "dec_err", "radec_cov", "nimg", "shift_chi2", "source_id",
                        "flux_$band", "flux_err_$band", "flux_chi2_$band")))
    for c in propertynames(cat)
        c in skip || push!(cols, string(c) => collect(getproperty(cat, c)))
    end
    return cols
end

# One row per pass: the history's numbers and names (the refinement's per-group tables are left out).
function history_columns(history)
    scalar(v) = v isa Union{Number, Symbol, AbstractString}
    names = [k for k in keys(first(history)) if all(h -> haskey(h, k) && scalar(h[k]), history)]
    return [string(k) => [(v = h[k]; v isa Symbol ? string(v) : v) for h in history] for k in names]
end

function image_stage_run(ctx, u, dir)
    s = ctx.settings
    im = s.images[u.index]
    isfile(im.path) || cli_error("image $(im.name): the file $(repr(im.path)) is not found")
    loader = s.loader == "auto" ? string(CrowdPhot.image_loader(im.path)) : s.loader
    loader == "roman" || cli_error("image $(im.name): only Roman images can be fitted so far; this is a $loader image, which needs a starting PSF from [photometry.image.psf].file or model, not supported yet")
    r, p = s.roman, s.psf
    @info "photometry image $(im.name) ($(u.index) of $(length(s.images)))"
    t_load = @elapsed begin
        context, refs = roman_references(r, CrowdPhot.load_metadata(im.path; loader = :roman).meta, ["epsf"])
        psf = CrowdPhot.Roman.crds_gridded_epsf(refs["epsf"]; p.defocus, p.spectral_type, psf_subtype = p.ipc ? "psf" : "psf_noipc",
                                                pixel_integration = Symbol(p.pixel_integration))
        img = load_roman_image(r, im.path, refs)
    end
    ji = CrowdPhot.Joint.JointImage(img.data, img.weight, psf, img.to_sky; band = img.band, img.flux_scale, img.epoch)
    frame = CrowdPhot.Joint.TanGrid([ji])
    dev = device!(ctx)
    o = s.options
    @info "  loaded in $(round(t_load; digits = 1)) s: $(img.band), $(size(img.data, 1)) x $(size(img.data, 2)) px; ePSF $(basename(refs["epsf"])) " *
          "(CRDS context $context), $(length(psf.psfs)) nodes"
    R = CrowdPhot.Joint.fit_joint_multipass([ji], frame; backend = dev.backend, T = precision_type(ctx), options = o, show_trace = true)
    origin = img.pixel_origin
    t_write = time()
    write_catalog(joinpath(dir, "catalog.parquet"), image_catalog(R.catalog, only(R.maps), img.to_sky, img.band, origin, img.zeropoint);
                  units = Dict("x" => "pix", "y" => "pix", "x_err" => "pix", "y_err" => "pix", "xy_cov" => "pix2", "ra" => "deg", "dec" => "deg",
                               "ra_err" => "deg", "dec_err" => "deg", "radec_cov" => "deg2", "flux_$(img.band)" => img.flux_unit,
                               "flux_err_$(img.band)" => img.flux_unit, "mag_$(img.band)" => "mag", "mag_err_$(img.band)" => "mag"),
                  meta = Dict("band" => img.band, "flux_unit" => img.flux_unit, "mag_system" => img.mag_system, "zeropoint" => string(img.zeropoint),
                              "pixel_origin" => string(origin), "epoch" => string(img.epoch), "sky_map" => "wcs", "image" => im.name,
                              "format_version" => string(IMAGE_CATALOG_VERSION)))
    write_catalog(joinpath(dir, "history.parquet"), history_columns(R.history))
    refined = o.psf_refine !== nothing
    write_stpsf(joinpath(dir, "psf.fits"), refined ? only(R.psfs) : psf; border = CrowdPhot.Roman.REFERENCE_BORDER,
                window = refined ? something(o.psf_refine.window, o.fit.fit_rad) : 0, instrument = "WFI", detector = something(img.detector, ""),
                filter = img.band)
    @info "  wrote $(length(R.catalog)) sources in $(round(time() - t_write; digits = 1)) s"
    crds = Dict{String, Any}("context" => context, "context_requested" => r.crds_context_requested, "epsf" => basename(refs["epsf"]))
    r.area == "crds" && (crds["area"] = basename(refs["area"]))
    return Dict{String, Any}(
        "image" => Dict{String, Any}("name" => im.name, "loader" => loader, "band" => img.band, "detector" => something(img.detector, ""),
                                     "epoch" => img.epoch, "pixel_origin" => origin, "size" => [size(img.data)...], "flux_unit" => img.flux_unit,
                                     "mag_system" => img.mag_system, "zeropoint" => img.zeropoint, "jy_per_unit" => something(img.jy_per_unit, NaN)),
        "psf_start" => Dict{String, Any}("kind" => "crds", "file" => basename(refs["epsf"]), "spectral_type" => p.spectral_type, "defocus" => p.defocus,
                                         "ipc" => p.ipc, "pixel_integration" => p.pixel_integration),
        "crds" => crds,
        "fit" => Dict{String, Any}("converged" => R.converged, "sources" => length(R.catalog), "passes" => length(R.history),
                                   "seconds_setup" => R.t_setup, "seconds_final" => R.t_final))
end

register_stage!(Stage(name = "photometry image", table = "photometry.image", unit = :image, parallel = true, fits = true,
                      settings = image_stage_settings, units = image_units, inputs = image_stage_inputs, run = image_stage_run))
