# The `photometry joint` stage (docs/src/cli/photometry_joint.md): the plan's tiles, each fitted jointly on the images
# it reaches (CrowdPhot.Joint's `read_job` and `fit_tile`), job by job.  Its units are tiles, grouped by their job (a cell
# of the plan): `--job j` runs a job's tiles, `--task i/n` those of the i-th block of consecutive jobs.  A tile's output is named by its
# identity hash, which covers everything its fit depends on, so it has no options or inputs of its own to go stale: the
# plan does, and the stage stops while the plan is stale.

const JOINT_CATALOG_VERSION = 1

"""
    joint_settings(cfg) -> (settings, options)

What `photometry joint` reads itself: the run's images and the options of the loaders it may use, the plan's settings
and record as `plan` would make them now (to check that the plan is current), and the starting PSF's choices; a
`cache` for the units found and the job whose images are loaded.  It records no options of its own beyond its
precision: everything its fits use is in the plan, and in each tile's identity hash.
"""
function joint_settings(cfg::Config)
    plan_s, plan_rec = plan_settings(cfg)
    s = plan_s
    roman = s.loader in ("auto", "roman") ? first(roman_loader_settings(cfg)) : nothing
    wfc3ir = s.loader in ("auto", "wfc3ir") ? first(wfc3ir_loader_settings(cfg)) : nothing
    return (; images = Dict(im.name => im for im in s.images), loader = s.loader, roman, wfc3ir, generic = s.generic, plan_record = plan_rec,
            reference = s.reference, apply = s.apply, cache = Dict{Symbol, Any}()), Dict{String, Any}()
end

# The plan's recorded inputs, against what they are now (`plan_resolve!`'s, as it would find them): what makes it stale
# besides its options.  Each file is hashed once, however many images share it.  The photometry image catalogs are not
# compared (shortcut: they set only the tiling's memory estimates, never a tile's fit, and hashing every catalog at each
# start costs much at a survey's scale; rerunning photometry image rewrites the image's psf.fits too, which is compared).
function plan_input_changes(ctx, rec, plans)
    rd = ctx.run_dir; s = ctx.settings
    old = get(rec, "inputs", Dict{String, Any}())
    cal = Dict{String, Any}()
    for p in values(plans), im in p.images
        haskey(im, :meta) && (cal[im.name] = im.meta)
    end
    hashes = Dict{String, String}()
    fh(f) = isfile(f) ? get!(() -> file_hash(f), hashes, f) : "(missing)"
    # a CRDS ePSF's choice of its PSFs, as [photometry.image.psf] gives it now
    q = first(psf_start_settings(ctx.cfg))
    choice = toml_hash(Dict{String, Any}("spectral_type" => q.spectral_type, "defocus" => q.defocus, "ipc" => q.ipc, "pixel_integration" => string(q.pixel_integration)))
    now = Dict{String, Any}()
    for k in keys(old)
        if startswith(k, "image ")
            n = k[7:end]
            now[k] = haskey(s.images, n) ? image_hash(rd, s.images[n]) : "(not in [images].list)"
        elseif startswith(k, "psf choice ")
            now[k] = choice
        elseif k == "register images"
            now[k] = fh(joinpath(rd, "register", "images.parquet"))
        else
            m = match(r"^(psf|map|bad pixels|error map) (.+)$", k)
            m === nothing && continue
            c = get(cal, m[2], nothing)
            c === nothing && continue           # an image no plan folder uses (far from every region)
            key = Dict("psf" => "psf", "map" => "map", "bad pixels" => "bad_pixels", "error map" => "error_map")[m[1]]
            now[k] = fh(joinpath(rd, c[key]))   # a path outside the run is absolute and stays so
        end
    end
    for n in keys(s.images)
        haskey(old, "image $n") || (now["image $n"] = "(new)")       # an image added to the list since the plan
    end
    changes = input_changes(Dict{String, Any}(k => v for (k, v) in old if haskey(now, k)), now)
    # where each image's map and flux scale come from, as plan would choose now: the file's WCS without a reference,
    # register's once it has run, else photometry image's (a reference added or removed, or register run, since the plan)
    registered = s.reference && finished_record(joinpath(rd, "register")) !== nothing
    source = !s.reference ? "wcs" : registered ? "register" : "photometry image"
    what(x) = x == "wcs" ? "the file's WCS" : "$x's map"
    for n in sort!([n for (n, c) in cal if get(c, "map_source", source) != source])
        push!(changes, "image $n: the plan used $(what(cal[n]["map_source"])); now it would use $(what(source))")
    end
    scales = registered && something(s.apply, true)
    scales == haskey(old, "register images") ||
        push!(changes, scales ? "register's flux scales now apply (register has run since the plan)" : "register's flux scales no longer apply")
    return changes
end

"""
    joint_units(ctx) -> Vector{Unit}

The plan's tiles, job by job (`run_jobs.toml`'s order), each a unit named by its cell and tile number, its output
`photometry/joint/tiles/<hash>/` and its `index` its job's number.  Before any: the plan must exist and be current, its
options matching what `plan` would record now and its inputs (the images, their PSF and map files, register's flux
scales) unchanged, or the stage stops naming what changed.
"""
function joint_units(ctx)
    c = ctx.settings.cache
    haskey(c, :units) && return c[:units]
    rd = ctx.run_dir
    pdir = joinpath(rd, "plan")
    rec = finished_record(pdir)
    rec === nothing && cli_error("photometry joint fits the plan's tiles, and plan has not run (`$(command(ctx.cfg, "plan"))`)")
    jfile = joinpath(pdir, "run_jobs.toml")
    jf = TOML.parsefile(jfile)
    toml_hash(Dict{String, Any}(k => v for (k, v) in jf if k != "hash")) == get(jf, "hash", nothing) ||
        cli_error("$jfile doesn't match its hash: edited or damaged; run plan again (`$(command(ctx.cfg, "plan")) --rerun-stale`)")
    plans = Dict{String, Any}(r => CrowdPhot.Joint.read_plan(joinpath(pdir, r)) for r in keys(jf["regions"]))
    for (r, h) in jf["regions"]
        plans[r].hash == h || cli_error("$(joinpath(pdir, r)) is not the plan run_jobs.toml was written with: run plan again")
    end
    changes = vcat(option_changes(get(rec, "options", Dict{String, Any}()), as_recorded(ctx.settings.plan_record)), plan_input_changes(ctx, rec, plans))
    isempty(changes) || cli_error("the plan is stale; run `$(command(ctx.cfg, "plan")) --rerun-stale`, which keeps the tiles the change doesn't " *
                                  "affect, then photometry joint again:\n  " * join(changes, "\n  "))
    tdir = joinpath(stage_dir(rd, ctx.stage), "tiles")
    units = Unit[]; where = Dict{String, Any}()
    # each region's tiles by cell, once (a job is a cell)
    bycell = Dict{String, Dict{Int, Vector{Int}}}()
    for (r, p) in plans
        d = bycell[r] = Dict{Int, Vector{Int}}()
        for (k, t) in enumerate(p.tiles)
            push!(get!(d, t.cell, Int[]), k)
        end
    end
    for j in jf["jobs"]
        p = plans[j["region"]]
        for k in get(bycell[j["region"]], j["region_job"], Int[])
            t = p.tiles[k]
            out = joinpath(tdir, t.hash)
            push!(units, Unit("$(j["cell"]) tile $k", out, Int(j["job"])))
            where[out] = (; region = String(j["region"]), region_job = Int(j["region_job"]), job = Int(j["job"]), cell = String(j["cell"]), tile = k, hash = t.hash)
        end
    end
    c[:where] = where
    c[:kinds] = unique(n == "cpu" ? "cpu" : "gpu" for n in rec["options"]["photometry.joint"]["backend"])
    c[:jobs] = length(jf["jobs"])
    c[:units] = units
    return units
end

# Image `name` of job `J` (`read_job`'s), as the fit takes it: loaded with the run's loader options (equal to the
# plan's, as the plan is current), its PSF file from the plan read and calibrated for total fluxes as photometry image
# does, its map applied before the file's WCS, and its flux scale the loader's times the plan's.  Also its catalog facts.
function joint_image(ctx, entry, cal)
    s = ctx.settings; rd = ctx.run_dir
    path = entry.path
    isfile(path) || cli_error("image $(entry.name): the file $(repr(path)) is not found")
    loader = s.loader == "auto" ? string(CrowdPhot.image_loader(path)) : s.loader
    refs = Dict{String, String}()
    img = if loader == "roman"
        md = CrowdPhot.load_metadata(path; loader = :roman)
        _, refs = roman_references(s.roman, md.meta, String[])
        load_roman_image(s.roman, path, refs)
    elseif loader == "wfc3ir"
        load_wfc3ir_image(s.wfc3ir, path)
    else
        g = s.generic
        md = CrowdPhot.GenericFITS.load_metadata(path; generic_metadata_options(g)...)
        bp = image_plane(g.bad_pixels, entry, md)
        em = g.errors !== nothing && g.errors.source === :map ? image_plane(g.errors.map, entry, md) : nothing
        load_generic_image(g, path, (; bad_pixels = bp === nothing ? nothing : bp.value, errors = em === nothing ? g.errors : merge(g.errors, (; map = em.value))))
    end
    psf_path = joinpath(rd, cal["psf"])
    format = cal["psf_format"]
    choice = format == "roman" ? (c = cal["psf_choice"]; (; spectral_type = c["spectral_type"], defocus = c["defocus"], ipc = c["ipc"], pixel_integration = c["pixel_integration"])) : nothing
    psf = read_psf_file(psf_path, format, choice; border = loader == "roman" ? CrowdPhot.Roman.REFERENCE_BORDER : 0)
    offset = get(img, :detector_offset, (0, 0))
    psf = shift_nodes(psf, .-offset)                   # a PSF file's nodes are on the full frame, a subarray's pixels fewer by its offset
    calibrate = loader == "roman" ? s.roman.total_fluxes : loader == "wfc3ir" ? s.wfc3ir.total_fluxes : true
    calibrate && (psf = CrowdPhot.calibrate_psf(psf, img; loader = Symbol(loader)).psf)
    to_sky = haskey(cal, "map") ? corrected_to_sky(read_astrometry(joinpath(rd, cal["map"])).map, img.to_sky) : img.to_sky
    ji = CrowdPhot.Joint.JointImage(img.data, img.weight, psf, to_sky; band = img.band, flux_scale = img.flux_scale * cal["flux_scale"], img.epoch)
    zs = get(img, :zeropoint_source, nothing)
    haskey(refs, "abvegaoffset") && (zs = "the AB-Vega offset of $(basename(refs["abvegaoffset"]))")
    return ji, (; band = img.band, flux_unit = img.flux_unit, mag_system = img.mag_system, zeropoint = img.zeropoint, zeropoint_source = zs)
end

# The job of the unit `w` (`joint_units`' `where`), with its images loaded: kept for the job's tiles, which run one after
# another, until a tile of another job comes.  The loaded images are kept by name with their calibration's hash (the
# plan's table of it), and a new job keeps those it uses with the same calibration: the others are dropped and collected
# before its missing ones are loaded, so the process holds one job's images at most, however many jobs it runs.
# Consecutive jobs are neighboring cells (run_jobs.toml's order, and --task's blocks), which share most of their images.
# Its tiles' memory estimates are compared with the device's.
function joint_job!(ctx, w)
    c = ctx.settings.cache
    key = (w.region, w.region_job)
    get(c, :job_key, nothing) == key && return c[:job]
    delete!(c, :job); delete!(c, :job_key)
    J = CrowdPhot.Joint.read_job(joinpath(ctx.run_dir, "plan", w.region), w.region_job)
    @info "photometry joint: job $(w.job), cell $(w.cell): $(length(J.tiles)) tile$(length(J.tiles) == 1 ? "" : "s"), $(length(J.images)) images"
    loaded = get!(() -> Dict{String, Any}(), c, :loaded)   # name => (; cal, image, facts)
    want = Dict(im.name => toml_hash(im.meta) for im in values(J.images))
    drop = [n for (n, x) in loaded if get(want, n, nothing) != x.cal]
    foreach(n -> delete!(loaded, n), drop)
    isempty(drop) || GC.gc()                                 # their memory back before this job's images are loaded
    kept = length(loaded)
    t_load = @elapsed for im in values(J.images)
        haskey(loaded, im.name) && continue
        entry = get(ctx.settings.images, im.name, nothing)
        entry === nothing && cli_error("image $(im.name) is in the plan and not in [images].list: run plan again")
        ji, f = joint_image(ctx, entry, im.meta)
        loaded[im.name] = (; cal = want[im.name], image = ji, facts = f)
    end
    images = Dict{String, CrowdPhot.Joint.JointImage}(n => x.image for (n, x) in loaded)
    facts = Dict{String, Any}(n => x.facts for (n, x) in loaded)
    @info "  $(kept) images kept from the last job, $(length(loaded) - kept) loaded in $(round(t_load; digits = 1)) s"
    dev = device!(ctx)
    kind = dev.kind === :cpu ? "cpu" : "gpu"
    q = findfirst(==(kind), c[:kinds])
    if q === nothing
        @warn "this process runs on a $kind, and the plan made no memory estimate for one ([photometry.joint].backend lists no $kind)"
    else
        big = [(k, t.mem_ests[q]) for (k, t) in J.tiles if t.mem_ests[q] > dev.total_memory]
        isempty(big) || @warn "job $(w.job): $(length(big)) tile$(length(big) == 1 ? "" : "s") may not fit in the $(dev.name)'s " *
                              "$(Base.format_bytes(dev.total_memory)) (estimates up to $(Base.format_bytes(round(Int, maximum(last, big))))); [plan].max_memory sets the tiles' budget"
    end
    c[:job] = (; J, images, facts)
    c[:job_key] = key
    return c[:job]
end

# The tile's catalog as written: fit_tile's columns, with each band's magnitudes after its fluxes, and their units.
function joint_catalog(cat, bands, facts)
    cols = Pair{String, AbstractVector}[]
    units = Dict{String, String}("u" => "pix", "v" => "pix", "u_err" => "pix", "v_err" => "pix", "uv_cov" => "pix2", "ra" => "deg", "dec" => "deg",
                                 "ra_err" => "deg", "dec_err" => "deg", "radec_cov" => "deg2", "depth" => "pix")
    for c in propertynames(cat)
        push!(cols, string(c) => collect(getproperty(cat, c)))
        m = match(r"^flux_err_(.+)$", string(c))
        m === nothing && continue
        b = Symbol(m[1]); b in bands || continue
        f = getproperty(cat, Symbol(:flux_, b)); e = getproperty(cat, c)
        zp = facts[b].zeropoint
        push!(cols, "mag_$b" => _mags(f, zp), "mag_err_$b" => CrowdPhot.abmag_err.(f, e))
        units["flux_$b"] = units["flux_err_$b"] = facts[b].flux_unit
        units["mag_$b"] = units["mag_err_$b"] = "mag"
    end
    names = Set(first.(cols))
    return cols, filter(((k, _),) -> k in names, units)
end

# The tile's products over its core, on its part of the frame's detection grid: the maps in one file, each band's coadd
# quantities in one file per band.  Taken from what the fit returned (the `coadd` shorthand of `products` is several):
# a map is a matrix, a coadd a table of matrices by band; anything else (the per-image products, which `plan` refuses for
# this stage, are vectors of matrices) is not written.
function write_joint_products(dir, R, J, t)
    K = J.options.detection.detection_oversampling
    (cr, cc) = t.core; (pr, pc) = t.padded
    f = J.frame; off = first.(t.core) .- 1
    grid = CrowdPhot.Joint.oversample(TanGrid(f.ra0, f.dec0, f.scale, length(cr), length(cc), f.cy - off[1], f.cx - off[2]), K)
    tr = ((K * (first(cr) - 1) + 1):(K * last(cr))) .- K * (first(pr) - 1)
    tc = ((K * (first(cc) - 1) + 1):(K * last(cc))) .- K * (first(pc) - 1)
    written = String[]
    prods = R.products === nothing ? (;) : R.products
    maps = [String(k) => collect(view(v, tr, tc)) for (k, v) in pairs(prods) if v isa AbstractMatrix]
    isempty(maps) || (CrowdPhot.Joint.write_fits(joinpath(dir, "maps.fits"), grid, maps); push!(written, "maps.fits"))
    coadds = [(k, v) for (k, v) in pairs(prods) if v isa NamedTuple && all(x -> x isa AbstractMatrix, values(v))]
    for b in J.bands
        hdus = [replace(String(k), "coadd_" => "") => collect(view(getproperty(v, b), tr, tc)) for (k, v) in coadds if haskey(v, b)]
        isempty(hdus) && continue
        CrowdPhot.Joint.write_fits(joinpath(dir, "coadd_$b.fits"), grid, hdus)
        push!(written, "coadd_$b.fits")
    end
    return written
end

function joint_run(ctx, u, dir)
    w = ctx.settings.cache[:where][u.output]
    job = joint_job!(ctx, w)
    J = job.J
    t = J.tiles[w.tile]
    t.hash == w.hash || cli_error("$(u.name): the plan's job file gives this tile another identity than its index; run plan again")
    @info "photometry joint $(u.name) (job $(w.job)): $(length(t.cutouts)) cutouts"
    dev = device!(ctx)
    R = try
        CrowdPhot.Joint.fit_tile(J, w.tile, job.images; backend = dev.backend, T = precision_type(ctx), show_trace = true)
    catch err
        # each GPU package has its own out-of-memory error: named for what to change
        (err isa OutOfMemoryError || occursin("OutOfMemory", string(nameof(typeof(err))))) || rethrow()
        cli_error("$(u.name) ran out of memory on the $(dev.name) ($(Base.format_bytes(dev.total_memory))): lower [plan].max_memory and run " *
                  "`$(command(ctx.cfg, "plan")) --rerun-stale`, which splits its cell into more tiles ($(sprint(showerror, err)))")
    end
    tile = Dict{String, Any}("hash" => t.hash, "plan_hash" => J.plan_hash, "region" => w.region, "cell" => w.cell, "job" => w.job, "tile" => w.tile,
                             "core" => [[first(r), last(r)] for r in t.core], "padded" => [[first(r), last(r)] for r in t.padded],
                             "images" => [Dict{String, Any}("name" => c.name, "rows" => [first(c.rows), last(c.rows)], "cols" => [first(c.cols), last(c.cols)]) for c in t.cutouts])
    q = findfirst(==(dev.kind === :cpu ? "cpu" : "gpu"), ctx.settings.cache[:kinds])
    mem = Dict{String, Any}("device" => dev.name, "device_memory" => dev.total_memory, (q === nothing ? () : ("estimate" => t.mem_ests[q],))...)
    if R === nothing
        @info "  empty: no image has a usable pixel in it"
        return Dict{String, Any}("status" => "empty", "tile" => tile, "memory" => mem)
    end
    facts = Dict{Symbol, Any}()
    for (name, f) in job.facts
        haskey(facts, Symbol(f.band)) || (facts[Symbol(f.band)] = f)
    end
    bands = [b for b in J.bands if haskey(facts, b)]
    cols, units = joint_catalog(R.catalog, bands, facts)
    fr = J.frame
    meta = Dict{String, String}("tile_hash" => t.hash, "plan_hash" => J.plan_hash, "region" => w.region, "cell" => w.cell, "bands" => join(string.(bands), " "),
                                "pixel_indices" => "1-based", "format_version" => string(JOINT_CATALOG_VERSION),
                                "frame" => join(("$f=$(getfield(fr, f))" for f in fieldnames(TanGrid)), " "))
    for b in bands
        f = facts[b]
        meta["flux_unit_$b"] = f.flux_unit; meta["mag_system_$b"] = f.mag_system; meta["zeropoint_$b"] = string(f.zeropoint)
        something(f.zeropoint_source, "") == "" || (meta["zeropoint_source_$b"] = f.zeropoint_source)
    end
    t_write = @elapsed begin
        write_catalog(joinpath(dir, "catalog.parquet"), cols; units, meta)
        if R.forced !== nothing
            F = R.forced
            fc = Pair{String, AbstractVector}[string(c) => collect(getproperty(F, c)) for c in propertynames(F)]
            push!(fc, "image_name" => [J.images[Int(i)].name for i in F.image])
            write_catalog(joinpath(dir, "forced.parquet"), fc; meta = Dict("tile_hash" => t.hash, "plan_hash" => J.plan_hash))
        end
        products = write_joint_products(dir, R, J, t)
    end
    @info "  $(length(R.catalog)) sources (its ring's included); wrote them in $(round(t_write; digits = 1)) s"
    return Dict{String, Any}("tile" => tile, "memory" => mem, "products" => products,
                             "fit" => Dict{String, Any}("converged" => R.converged, "sources" => length(R.catalog), "passes" => length(R.history),
                                                        "seconds_cutouts" => R.t_cutout, "seconds_setup" => R.t_setup, "seconds_final" => R.t_final))
end

register_stage!(Stage(name = "photometry joint", table = "photometry.joint", unit = :job, parallel = true, tasks = true, grouped = true, fits = true,
                      settings = joint_settings, units = joint_units, groups = ctx -> (joint_units(ctx); ctx.settings.cache[:jobs]), unit_dir = ctx -> joinpath(stage_dir(ctx.run_dir, ctx.stage), "tiles"),
                      run = joint_run))
