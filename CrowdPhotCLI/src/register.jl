# The `register` stage (docs/src/cli/register.md): one solve over every image's single-image catalog and the astrometric
# reference, CrowdPhot.Astrometry's `register_images`, giving each image its final astrometric map.

const REGISTER_KEYS = ("common_max_order", "crossmatch_rad", "max_solves", "max_stars_per_image", "solver", "exclude", "band_check", "epoch_check", "epoch_gap", "full_memberships", "backend", "precision", "astrometry")

"""
    register_settings(cfg) -> (settings, options)

The `register` stage's settings: the run's images and loader, the astrometry (`astrometry_settings`, with `max_order` 5
by default), and `[register]` (`RegisterOptions`, its `exclude` resolved to names, from an array or a file).  Its
recorded options are `[register]`'s, defaults included, `exclude` as its sorted names, the run-wide
`fit_proper_motions` (with them), the astrometry's, and the generic FITS loader's when it may be used (it reads a
generic image's WCS and epoch).
"""
function register_settings(cfg::Config)
    astrometry_reference(cfg) === nothing &&
        cli_error("register ties the images to the astrometric reference, and the run has none: configure [astrometry.reference.gaia_dr4] (or gaia_dr3) " *
                  "(without a reference the files' WCSs are used as they are, and register is not run)")
    t = subtable(cfg, "register")
    check_keys(t, "register", REGISTER_KEYS)
    for k in ("backend", "precision")
        t !== nothing && haskey(t, k) && @warn "[register].$k does not apply: register runs in one process on the CPU, in Float64"
    end
    a = astrometry_settings(cfg, "register"; defaults = Dict{String, Any}("max_order" => 5))
    images = read_images(cfg)
    names = Set(im.name for im in images)
    ex = setting(t, "register", "exclude", Union{String, Vector{String}})
    exclude = ex === nothing ? String[] : name_list(cfg, ex, "[register].exclude")
    exclude_file = ex isa String ? resolve_path(cfg, ex) : nothing
    bad = [n for n in exclude if n ∉ names]
    isempty(bad) || cli_error("[register].exclude names $(length(bad) == 1 ? "an image" : "images") not in [images].list: $(join(bad, ", "))")
    length(exclude) == length(names) && cli_error("[register].exclude leaves no image in the solve")
    ro = RegisterOptions(; common_max_order = setting(t, "register", "common_max_order", Int),
                         crossmatch_rad = setting(t, "register", "crossmatch_rad", Float64; default = 0.1),
                         max_solves = setting(t, "register", "max_solves", Int; default = 8), exclude,
                         band_check = setting(t, "register", "band_check", Bool; default = true),
                         epoch_check = setting(t, "register", "epoch_check", Bool; default = true),
                         epoch_gap = setting(t, "register", "epoch_gap", Float64; default = 30.0),
                         proper_motions = setting(cfg.data, "", "fit_proper_motions", Bool; default = true),
                         max_stars_per_image = setting(t, "register", "max_stars_per_image", Int),
                         solver = Symbol(setting(t, "register", "solver", String; default = "auto")))
    try
        check_options(ro)
    catch err
        err isa ArgumentError || rethrow()
        cli_error("[register]: $(err.msg)")
    end
    full_memberships = setting(t, "register", "full_memberships", Bool; default = false)
    loader = images_settings(cfg).loader
    record = Dict{String, Any}("register" => Dict{String, Any}("common_max_order" => something(ro.common_max_order, a.options.max_order),
                                                                "crossmatch_rad" => ro.crossmatch_rad, "max_solves" => ro.max_solves, "exclude" => exclude,
                                                                "band_check" => ro.band_check, "epoch_check" => ro.epoch_check, "epoch_gap" => ro.epoch_gap,
                                                                "fit_proper_motions" => ro.proper_motions, "full_memberships" => full_memberships,
                                                                "solver" => string(ro.solver)))
    ro.max_stars_per_image === nothing || (record["register"]["max_stars_per_image"] = ro.max_stars_per_image)
    merge!(record, a.record)
    generic = nothing
    loader in ("auto", "generic_fits") && ((generic, record["images.generic_fits"]) = generic_loader_settings(cfg))
    return (; images, loader, generic, astrometry = a, register = ro, full_memberships, exclude_file), record
end

# Each image's output from `photometry image`, which this stage reads: every listed image must have finished there.
function register_units(ctx)
    s = ctx.settings
    reference_input(s.astrometry)
    missing_ = [im.name for im in s.images if finished_record(image_output(ctx.run_dir, im)) === nothing]
    isempty(missing_) || cli_error("register needs every listed image finished in photometry image; $(length(missing_)) " *
                                   "$(length(missing_) == 1 ? "is" : "are") not: $(_names_list(missing_)) (run `$(command(ctx.cfg, "photometry image"))`, " *
                                   "or remove them from [images].list)")
    return [Unit("register", stage_dir(ctx.run_dir, ctx.stage))]
end

image_output(run_dir, im) = joinpath(run_dir, "photometry", "image", im.name)
_names_list(v) = length(v) <= 20 ? join(v, ", ") : join(v[1:20], ", ") * ", and $(length(v) - 20) more"

# What the solve reads: every image file (its WCS and epoch, through the run's image index), every image's output from
# `photometry image` (by its record's hash), and the reference catalog.
function register_inputs(ctx, u)
    s = ctx.settings
    inputs = image_inputs(image_hashes(ctx.run_dir, s.images))
    for im in s.images
        inputs["photometry image $(im.name)"] = input_hash(image_output(ctx.run_dir, im))
    end
    return merge(inputs, reference_input(s.astrometry))
end

const REGISTER_IMAGES_UNITS = Dict("floor" => "mpx", "rms_int_x" => "mpx", "rms_int_y" => "mpx", "rms_ref_x" => "mpx", "rms_ref_y" => "mpx",
                                   "inc_x" => "pix", "inc_y" => "pix", "inc_err_x" => "pix", "inc_err_y" => "pix", "inc_rms_x" => "mpx", "inc_rms_y" => "mpx",
                                   "err_rel_x" => "mpx", "err_rel_y" => "mpx", "err_common_x" => "mpx", "err_common_y" => "mpx", "band_x" => "mpx",
                                   "band_y" => "mpx", "epoch_x" => "mpx", "epoch_y" => "mpx", "dmag" => "mmag", "dmag_err" => "mmag", "dmag_bf" => "mmag",
                                   "dmag_rms" => "mmag", "dmag_rms_bright" => "mmag", "phase_rms_y" => "mpx", "phase_rms_x" => "mpx")
const REGISTER_MATCHES_UNITS = Dict("x" => "pix", "y" => "pix", "mag" => "mag", "dx_int" => "pix", "dy_int" => "pix", "sigma" => "pix", "sigma_total" => "pix")
const REGISTER_STARS_UNITS = merge(Dict("ra" => "deg", "dec" => "deg"), Dict(k => "mas" for k in ("ra_err", "dec_err", "ra_err_frame", "dec_err_frame")),
                                   Dict(k => "mas / yr" for k in ("pmra", "pmdec", "pmra_err", "pmdec_err", "pmra_err_frame", "pmdec_err_frame", "pmra_data",
                                                                  "pmdec_data", "pmra_data_err", "pmdec_data_err")))
const REGISTER_POPULATIONS_UNITS = Dict(k => "mas / yr" for k in ("pmra", "pmdec", "pmra_sd", "pmdec_sd"))

function register_run(ctx, u, dir)
    s = ctx.settings; a = s.astrometry; rd = ctx.run_dir
    n = length(s.images)
    @info "register: reading $n images' catalogs, maps and WCSs"
    gopts = s.generic === nothing ? (;) : generic_metadata_options(s.generic)
    cats = Vector{Any}(undef, n); metas = Vector{Any}(undef, n); maps = Vector{Any}(undef, n)
    hashes = image_hashes(rd, s.images)
    for (e, im) in enumerate(s.images)
        p = image_output(rd, im)
        # the catalog must be of the image file as it is now (its map's hash is checked below too, when it has one)
        made_from = get(get(read_output(p), "inputs", Dict()), "image $(im.name)", nothing)
        made_from == hashes[im.name] ||
            cli_error("image $(im.name): photometry image's output was made from " * (made_from === nothing ? "an image file its record does not name" : "another version of its file") *
                      "; rerun photometry image for it")
        loader = s.loader == "auto" ? CrowdPhot.image_loader(im.path) : Symbol(s.loader)
        md = CrowdPhot.load_metadata(im.path; loader, generic_fits = gopts)
        md.to_sky === nothing && cli_error("image $(im.name) ($(im.path)): the file has no WCS")
        # only the columns the astrometric cut reads, and only the rows it keeps: every image's whole catalog held at once
        # would take more memory than the solve
        b = String(md.band)
        cat, cmeta = read_catalog(joinpath(p, "catalog.parquet"); columns = ["x", "y", "x_err", "y_err", "xy_cov", "flux_$b", "flux_err_$b", "mag_$b"])
        string(md.pixel_origin) == get(cmeta, "pixel_origin", string(md.pixel_origin)) ||
            cli_error("image $(im.name): its catalog's pixel_origin is $(cmeta["pixel_origin"]), its loader's $(md.pixel_origin)")
        sel = CrowdPhot.Astrometry.select_stars(cat, b, a.options, md.pixel_origin).sel
        cat = map(v -> v[sel], cat)
        # Roman without its ephemeris: near L2, as the single-image fit takes it
        loader === :roman && md.observer === nothing &&
            (md = merge(md, (; observer = CrowdPhot.Astrometry.observer_position(md.epoch; fallback = :l2, image = im.name))))
        f = joinpath(p, "astrometry.toml"); m = nothing
        if isfile(f)
            r = read_astrometry(f)
            r.image_hash === nothing || r.image_hash == hashes[im.name] ||
                cli_error("image $(im.name): its astrometry.toml was fitted to another version of its file; rerun photometry image for it")
            m = r.map
        end
        cats[e] = cat; metas[e] = md; maps[e] = m
    end
    path = a.from_query ? joinpath(a.catalog, "catalog.parquet") : a.catalog
    gaia = first(read_catalog(path))
    @info "register: $(count(isnothing, maps)) of $n images without a map from photometry image; BLAS on $(STARTUP_BLAS_THREADS[]) threads for the solve"
    t = @elapsed R = try
        with_blas_threads(STARTUP_BLAS_THREADS[]) do
            register_images(cats, metas, gaia; maps, options = a.options, register = s.register, reference = a.reference, preselected = true)
        end
    catch err
        err isa ArgumentError || rethrow()
        cli_error("register: $(err.msg)")
    end
    rp = R.report
    mkpath(joinpath(dir, "astrometry"))
    for (e, im) in enumerate(s.images)
        write_astrometry(joinpath(dir, "astrometry", "$(im.name).toml"), R.maps[e]; image = im.name, image_hash = hashes[im.name])
    end
    meta = Dict("plane_ra0" => string(rp.plane.ra0), "plane_dec0" => string(rp.plane.dec0), "plane_scale" => string(rp.plane.scale),
                "reference_time" => string(rp.reference_time), "pixel_origin" => "per image, as its catalog's")
    write_catalog(joinpath(dir, "images.parquet"), rp.images; units = REGISTER_IMAGES_UNITS, meta)
    write_catalog(joinpath(dir, "matches.parquet"), rp.matches; units = REGISTER_MATCHES_UNITS, meta)
    write_catalog(joinpath(dir, "stars.parquet"), rp.stars; units = REGISTER_STARS_UNITS,
                  meta = merge(meta, Dict("proper_motions" => string(rp.proper_motions), "frame" => "ICRS, at reference_time from the solar system's barycenter")))
    if rp.populations !== nothing
        write_catalog(joinpath(dir, "populations.parquet"), rp.populations; units = REGISTER_POPULATIONS_UNITS, meta = merge(meta, Dict("frame_center" => "motions on the sky at the plane's center")))
        s.full_memberships && write_catalog(joinpath(dir, "memberships.parquet"), rp.memberships; meta)
    end
    names = [im.name for im in s.images]
    med(v) = (w = filter(isfinite, v); isempty(w) ? NaN : round(sort(w)[cld(length(w), 2)]; digits = 1))
    @info "register: $(rp.n_stars) stars, $(rp.n_reference_matched) matched to the reference, in $(round(t; digits = 1)) s; orders $(join(("$k: $(count(==(k), rp.orders))" for k in sort!(unique(rp.orders))), ", ")), " *
          "common $(join(("$(k) $(v)" for (k, v) in sort!(collect(rp.common_order))), ", ")); median floor $(med(rp.images.floor)) mpx, err_rel $(med(rp.images.err_rel_x)) x $(med(rp.images.err_rel_y)) mpx (x y)"
    rp.capped > 0 && @info "register: $(rp.capped) of $n images brought only some of their stars, about $(s.register.max_stars_per_image) each (max_stars_per_image)"
    rec = Dict{String, Any}(
        "exclude" => s.register.exclude, (s.exclude_file === nothing ? () : ("exclude_file" => s.exclude_file,))...,
        "orders" => Dict{String, Any}(names[e] => rp.orders[e] for e in 1:n),
        # each image's own order (chosen by its held-out detections), below the final one where the common order is higher;
        # -1 for an image clipping left with no star to fix one (it takes the common part alone)
        "own_orders" => Dict{String, Any}(names[e] => rp.own_orders[e] for e in 1:n),
        "order_choice" => Dict{String, Any}(names[e] => string(rp.order_choice[e]) for e in 1:n),
        "heldout_loss" => Dict{String, Any}(names[e] => rp.cv[e] for e in 1:n if !all(isnan, rp.cv[e])),
        # each detector's common order, and the held-out loss of each candidate on the reference stars its images detect
        "common_order" => Dict{String, Any}(k => v for (k, v) in rp.common_order),
        "common_heldout" => Dict{String, Any}(k => Dict{String, Any}("orders" => c.orders, "loss" => c.loss, "se" => c.se) for (k, c) in rp.common_cv),
        "reference_scale" => rp.reference_scale, "reference_floor_mas" => rp.reference_floor, "error_model" => string(rp.error_model),
        "plane" => Dict{String, Any}("ra0" => rp.plane.ra0, "dec0" => rp.plane.dec0, "scale" => rp.plane.scale),
        "reference_time" => rp.reference_time,
        "epochs" => [Dict{String, Any}("epoch" => p.epoch, "first" => p.first, "last" => p.last, "images" => p.images) for p in rp.epochs],
        "solves" => Dict{String, Any}("base" => rp.solves.base, "final" => rp.solves.final),
        "relinearizations" => rp.relinearizations, "linearization_error" => rp.linearization_error,
        "coarse_offsets" => Dict{String, Any}(names[e] => [c...] for (e, c) in enumerate(rp.coarse) if c !== nothing),
        "stars" => rp.n_stars, "capped_images" => rp.capped, "reference_stars" => rp.n_reference, "reference_matched" => rp.n_reference_matched, "proper_motions" => rp.proper_motions,
        # each group's number of populations (they are in populations.parquet) and the BIC of each number tried
        (rp.motions === nothing ? () : ("motions" => [Dict{String, Any}("populations" => c.populations, "bic" => c.bic, "stars_measured" => c.stars_measured)
                                                     for c in rp.motions],))...,
        "seconds_solve" => t)
    isempty(rp.check_notes) || (rec["check_notes"] = Dict{String, Any}(k => v for (k, v) in rp.check_notes))
    # the pixel-phase check, per band: what the dithers see of a bias with sub-pixel phase after photometry image's correction
    rec["phase"] = Dict{String, Any}(b => Dict{String, Any}(string(k) => (k === :steps ? [Dict{String, Any}(string(a) => c for (a, c) in pairs(t)) for t in v] : v)
                                                            for (k, v) in pairs(ph)) for (b, ph) in rp.phase)
    isempty(rp.phase) || @info "register: pixel-phase check, the bias left by band (rms over phase, y x): " *
                               join(("$b $(round(ph.rms_y; digits = 1)) x $(round(ph.rms_x; digits = 1)) mpx" * (ph.terms == 0 ? " (not significant)" : "")
                                     for (b, ph) in sort!(collect(rp.phase); by = first)), ", ")
    return Dict{String, Any}("register" => rec)
end

register_stage!(Stage(name = "register", table = "register", used = cfg -> astrometry_reference(cfg) !== nothing, settings = register_settings,
                      units = register_units, inputs = register_inputs, run = register_run))
