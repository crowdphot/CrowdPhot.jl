# The `photometry joint` stage (docs/src/cli/photometry_joint.md): each cell of the plan fitted jointly on the images it
# reaches, tile by tile (CrowdPhot.Joint's `read_cell` and `fit_tile`), each tile saved as working files (`write_tile`),
# and the tiles joined into the cell's outputs (`read_tile` and `merge_tiles`).  Its units are the cells, in
# run_cells.toml's order: `--cell c` runs one, `--task i/n` the i-th block of consecutive cells.  A finished cell is
# current while its tiles' identity hashes, which cover everything their fits depend on, and its output format are
# unchanged: the plan has the options and inputs that can go stale, and the stage stops while the plan is stale.

const JOINT_CATALOG_VERSION = 2       # 2: one catalog per cell (1: per tile)
const JOINT_FORMATS = ("fits", "asdf")

"""
    joint_settings(cfg) -> (settings, options)

What `photometry joint` reads itself: the run's images and the options of the loaders it may use, the plan's settings
and record as `plan` would make them now (to check that the plan is current), the starting PSF's choices, how the
cells' outputs are written (`format`, `keep_tiles`), and a `cache` for the units found and the cell whose images are
loaded.  Its options are the format, beside its precision: everything its fits use is in the plan, and in each tile's
identity hash.
"""
function joint_settings(cfg::Config)
    s, plan_rec = plan_settings(cfg)
    t = subtable(cfg, "photometry.joint")
    format = setting(t, "photometry.joint", "format", String; default = "fits")
    format in JOINT_FORMATS || cli_error("[photometry.joint].format must be \"fits\" or \"asdf\", not $(repr(format))")
    keep_tiles = setting(t, "photometry.joint", "keep_tiles", Bool; default = false)
    wfc3ir = s.loader in ("auto", "wfc3ir") ? first(wfc3ir_loader_settings(cfg)) : nothing
    return (; images = Dict(im.name => im for im in s.images), loader = s.loader, s.roman, wfc3ir, generic = s.generic, plan_record = plan_rec,
            reference = s.reference, apply = s.apply, format, keep_tiles, budgets = s.budgets, cache = Dict{Symbol, Any}()),
           Dict{String, Any}("photometry.joint" => Dict{String, Any}("format" => format))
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
    # a CRDS ePSF's choice of its PSFs, and of spike_ratio's wings, as [photometry.image.psf] gives them now
    p0 = first(psf_start_settings(ctx.cfg))
    now = Dict{String, Any}()
    for k in keys(old)
        if startswith(k, "image ")
            n = k[7:end]
            now[k] = haskey(s.images, n) ? image_hash(rd, s.images[n]) : "(not in [images].list)"
        elseif startswith(k, "psf choice ")
            c = get(cal, k[12:end], nothing)
            now[k] = c === nothing ? old[k] : toml_hash(psf_choice(p0, basename(c["psf"])))
        elseif startswith(k, "wings choice ")
            c = get(cal, k[14:end], nothing)
            # a plan made before wings_epsf was recorded: current while extended_orientation is empty, else made again
            now[k] = c === nothing ? old[k] : haskey(c, "wings_epsf") ? toml_hash(wings_choice(p0, c["wings_epsf"])) :
                     isempty(p0.extended_orientation) ? toml_hash(wings_choice(p0, "")) : "(the plan records no wings_epsf)"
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
    # an excluded image without photometry image's map has its file's WCS (plan_resolve!'s rule): its footprint still sets
    # the frame's scale, so its gaining a map later is a change.  The record lists every image, those no region plan holds too
    pr = get(rec, "plan", Dict{String, Any}())
    used = Dict{String, Any}(n => c["map_source"] for (n, c) in get(pr, "images", Dict{String, Any}()) if haskey(c, "map_source"))
    isempty(used) && (used = Dict{String, Any}(n => get(c, "map_source", source) for (n, c) in cal))
    excluded = Set{String}(get(get(get(rec, "options", Dict{String, Any}()), "plan", Dict{String, Any}()), "exclude", String[]))
    chosen(n) = source == "photometry image" && n in excluded && haskey(s.images, n) && !isfile(joinpath(image_output(rd, s.images[n]), "astrometry.toml")) ? "wcs" : source
    for n in sort!([n for (n, u) in used if u != chosen(n)])
        push!(changes, "image $n: the plan used $(what(used[n])); now it would use $(what(chosen(n)))")
    end
    scales = registered && something(s.apply, true)
    scales == haskey(old, "register images") ||
        push!(changes, scales ? "register's flux scales now apply (register has run since the plan)" : "register's flux scales no longer apply")
    return changes
end

"""
    joint_units(ctx) -> Vector{Unit}

The run's cells (`run_cells.toml`'s order), each a unit named by its cell, its output `photometry/joint/cells/<cell>/`
and its `index` its number in the run.  Before any: the plan must exist and be current, its options matching what `plan`
would record now and its inputs (the images, their PSF and map files, register's flux scales) unchanged, or the stage
stops naming what changed.
"""
function joint_units(ctx)
    c = ctx.settings.cache
    haskey(c, :units) && return c[:units]
    rd = ctx.run_dir
    pdir = joinpath(rd, "plan")
    rec = finished_record(pdir)
    rec === nothing && cli_error("photometry joint fits the plan's cells, and plan has not run (`$(command(ctx.cfg, "plan"))`)")
    cfile = joinpath(pdir, "run_cells.toml")
    # an earlier CrowdPhot's plan lists jobs, not cells; plan finds it current, so it is removed by hand
    isfile(cfile) || cli_error("$pdir was made by an earlier CrowdPhot, which listed the run's cells as jobs: remove the folder and run `$(command(ctx.cfg, "plan"))` again")
    jf = TOML.parsefile(cfile)
    toml_hash(Dict{String, Any}(k => v for (k, v) in jf if k != "hash")) == get(jf, "hash", nothing) ||
        cli_error("$cfile doesn't match its hash: edited or damaged; run plan again (`$(command(ctx.cfg, "plan")) --rerun-stale`)")
    plans = Dict{String, Any}(r => CrowdPhot.Joint.read_plan(joinpath(pdir, r)) for r in keys(jf["regions"]))
    for (r, h) in jf["regions"]
        plans[r].hash == h || cli_error("$(joinpath(pdir, r)) is not the plan run_cells.toml was written with: run plan again")
    end
    changes = vcat(option_changes(get(rec, "options", Dict{String, Any}()), as_recorded(ctx.settings.plan_record)), plan_input_changes(ctx, rec, plans))
    isempty(changes) || cli_error("the plan is stale; run `$(command(ctx.cfg, "plan")) --rerun-stale`, which keeps the tiles the change doesn't " *
                                  "affect, then photometry joint again:\n  " * join(changes, "\n  "))
    # each region's tiles by cell, once
    bycell = Dict{String, Dict{Int, Vector{Int}}}()
    for (r, p) in plans
        d = bycell[r] = Dict{Int, Vector{Int}}()
        for (k, t) in enumerate(p.tiles)
            push!(get!(d, t.cell, Int[]), k)
        end
    end
    cdir = joinpath(stage_dir(rd, ctx.stage), "cells")
    units = Unit[]; where = Dict{String, Any}()
    for e in jf["cells"]
        r = String(e["region"]); n = String(e["cell"])
        # a cell of a region no image comes near has no plan folder, and no tiles
        ks = haskey(bycell, r) ? get(bycell[r], Int(e["region_cell"]), Int[]) : Int[]
        length(ks) == e["tiles"] || cli_error("$cfile gives cell $n $(e["tiles"]) tiles, its region's plan $(length(ks)): run plan again")
        out = joinpath(cdir, n)
        push!(units, Unit(n, out, Int(e["number"])))
        where[out] = (; region = r, region_cell = Int(e["region_cell"]), number = Int(e["number"]), cell = n, tiles = ks,
                      hashes = String[plans[r].tiles[k].hash for k in ks])
    end
    c[:plans] = plans
    c[:where] = where
    c[:kinds] = unique(n == "cpu" ? "cpu" : "gpu" for n in rec["options"]["photometry.joint"]["backend"])
    c[:units] = units
    return units
end

# A cell's inputs: its tiles' identity hashes, whatever their numbers in the plan (a re-plan can renumber them).
joint_inputs(ctx, u) = Dict{String, Any}("tiles" => sort(ctx.settings.cache[:where][u.output].hashes))

# Image `name` of cell `J` (`read_cell`'s), as the fit takes it: loaded with the run's loader options (equal to the
# plan's, as the plan is current), its PSF file from the plan read and calibrated for total fluxes as photometry image
# does, its map applied before the file's WCS, and its flux scale the loader's times the plan's.  Also its catalog facts.
# `wings`: a Roman image carries its CRDS ePSF's extended PSF as `wings` (for the spike_ratio column), shared by the images
# of one file and choice of it.
function joint_image(ctx, entry, cal; wings::Bool = false)
    s = ctx.settings; rd = ctx.run_dir
    path = entry.path
    image_available(entry) || cli_error("image $(entry.name): the file $(repr(path)) is not found")
    loader = s.loader == "auto" ? string(CrowdPhot.image_loader(path)) : s.loader
    refs = Dict{String, String}()
    ext = crds = nothing
    img = if loader == "roman"
        md = CrowdPhot.load_metadata(path; loader = :roman)
        context, refs = roman_references(s.roman, md.meta, wings ? ["epsf"] : String[])
        crds = crds_record(s.roman, context, refs)
        if wings                                         # which of the file's PSFs: the plan's choice (plan_resolve!)
            c = cal["wings_choice"]
            haskey(cal, "wings_epsf") && cal["wings_epsf"] != basename(refs["epsf"]) &&
                cli_error("image $(entry.name): CRDS gives the ePSF $(basename(refs["epsf"])), and the plan recorded $(cal["wings_epsf"]); rerun plan")
            o = Symbol(get(c, "extended_orientation", "auto"))
            k = (refs["epsf"], c["ipc"], c["pixel_integration"], o)
            ext = get!(get!(() -> Dict{Any, Any}(), s.cache, :wings), k) do
                CrowdPhot.Roman.crds_extended_epsf(refs["epsf"]; psf_subtype = c["ipc"] ? "psf" : "psf_noipc", pixel_integration = Symbol(c["pixel_integration"]),
                                                   extended_orientation = o)
            end
        end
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
    choice = format == "roman" ? (c = cal["psf_choice"]; (; spectral_type = c["spectral_type"], defocus = c["defocus"], ipc = c["ipc"],
                                                          pixel_integration = c["pixel_integration"], extended = c["extended"], extent = c["extent"],
                                                          extended_orientation = Dict(basename(psf_path) => Symbol(get(c, "extended_orientation", "auto"))))) : nothing
    psf = read_psf_file(psf_path, format, choice; border = loader == "roman" ? CrowdPhot.Roman.REFERENCE_BORDER : 0)
    offset = get(img, :detector_offset, (0, 0))
    psf = shift_nodes(psf, .-offset)                   # a PSF file's nodes are on the full frame, a subarray's pixels fewer by its offset
    calibrate = loader == "roman" ? s.roman.total_fluxes : loader == "wfc3ir" ? s.wfc3ir.total_fluxes : true
    calibrate && (psf = CrowdPhot.calibrate_psf(psf, img; loader = Symbol(loader)).psf)
    to_sky = haskey(cal, "map") ? corrected_to_sky(read_astrometry(joinpath(rd, cal["map"])).map, img.to_sky) : img.to_sky
    ji = CrowdPhot.Joint.JointImage(img.data, img.weight, psf, to_sky; band = img.band, flux_scale = img.flux_scale * cal["flux_scale"], img.epoch,
                                    wings = ext)
    zs = get(img, :zeropoint_source, nothing)
    haskey(refs, "abvegaoffset") && (zs = "the AB-Vega offset of $(basename(refs["abvegaoffset"]))")
    return ji, (; band = img.band, flux_unit = img.flux_unit, mag_system = img.mag_system, zeropoint = img.zeropoint, zeropoint_source = zs, crds)
end

# The cell `w` (`joint_units`' `where`) as read_cell reads it, with its images loaded: kept for the cell's tiles, which
# run one after another.  The loaded images are kept by name with their calibration's hash (the plan's table of it), and
# a new cell keeps those it uses with the same calibration: the others are dropped and collected before its missing ones
# are loaded, so the process holds one cell's images at most, however many cells it runs.  Consecutive cells are
# neighbors (run_cells.toml's order, and --task's blocks), which share most of their images.  Its tiles' memory
# estimates are compared with the device's.
function joint_cell!(ctx, w)
    c = ctx.settings.cache
    key = (w.region, w.region_cell)
    get(c, :cell_key, nothing) == key && return c[:cell]
    delete!(c, :cell); delete!(c, :cell_key)
    J = CrowdPhot.Joint.read_cell(joinpath(ctx.run_dir, "plan", w.region), w.region_cell)
    loaded = get!(() -> Dict{String, Any}(), c, :loaded)   # name => (; cal, image, facts)
    want = Dict(im.name => toml_hash(im.meta) for im in values(J.images))
    drop = [n for (n, x) in loaded if get(want, n, nothing) != x.cal]
    foreach(n -> delete!(loaded, n), drop)
    isempty(drop) || GC.gc()                                 # their memory back before this cell's images are loaded
    kept = length(loaded)
    t_load = @elapsed for im in values(J.images)
        haskey(loaded, im.name) && continue
        entry = get(ctx.settings.images, im.name, nothing)
        entry === nothing && cli_error("image $(im.name) is in the plan and not in [images].list: run plan again")
        ji, f = joint_image(ctx, entry, im.meta; wings = :spike_ratio in J.columns)
        loaded[im.name] = (; cal = want[im.name], image = ji, facts = f)
    end
    images = Dict{String, CrowdPhot.Joint.JointImage}(n => x.image for (n, x) in loaded)
    facts = Dict{String, Any}(n => x.facts for (n, x) in loaded)
    @info "  $(length(J.images)) images: $(kept) kept from the last cell, $(length(loaded) - kept) loaded in $(round(t_load; digits = 1)) s"
    dev = device!(ctx)
    kind = dev.kind === :cpu ? "cpu" : "gpu"
    q = findfirst(==(kind), c[:kinds])
    if q === nothing
        @warn "this process runs on a $kind, and the plan made no memory estimate for one ([photometry.joint].backend lists no $kind)"
    else
        big = [(k, t.mem_ests[q]) for (k, t) in J.tiles if t.mem_ests[q] > dev.total_memory]
        isempty(big) || @warn "cell $(w.cell): $(length(big)) tile$(length(big) == 1 ? "" : "s") may not fit in the $(dev.name)'s " *
                              "$(Base.format_bytes(dev.total_memory)) (estimates up to $(Base.format_bytes(round(Int, maximum(last, big))))); [plan].max_memory sets the tiles' budget"
    end
    c[:cell] = (; J, images, facts)
    c[:cell_key] = key
    return c[:cell]
end

# [plan].max_memory's budget as a soft limit on Julia's heap, which the GC otherwise lets grow without bound (Julia 1.12's
# default limit is 2 PiB): garbage from a fit's large host arrays could take the process past a job's memory before the
# GC runs.  The budget of the kind the process runs on, where it is the host's memory: the CPU's, and a Metal GPU's,
# which shares it.  A CUDA or AMD GPU's budget is its own memory, which says nothing of the host's: no limit.  A limit
# the user set (--heap-size-hint, JULIA_HEAP_SIZE_HINT) is kept.  Returns the limit set, or nothing.
function heap_limit!(kind::Symbol, budgets; user_set::Bool = Base.JLOptions().heap_size_hint != 0 || haskey(ENV, "JULIA_HEAP_SIZE_HINT"))
    k = kind === :cpu ? "cpu" : kind === :metal ? "gpu" : nothing
    b = k === nothing ? Inf : Float64(get(budgets, k, Inf))
    (user_set || !isfinite(b)) && return nothing
    lim = set_heap_limit!(round(UInt64, b))
    lim === nothing || @info "  Julia's heap limited to $(Base.format_bytes(lim)) ([plan].max_memory's $k budget)"
    return lim
end

# The limit --heap-size-hint sets, through the runtime's exported jl_gc_set_max_memory (gc-interface.h: "Sets a soft
# limit to Julia's heap"), which both of Julia's collectors implement.  It is not a documented Julia API: if a later
# Julia drops it, a warning, and the run goes on without a limit.  Returns the limit read back, or nothing.
function set_heap_limit!(bytes::UInt64)
    try
        ccall(:jl_gc_set_max_memory, Cvoid, (UInt64,), bytes)
        return ccall(:jl_gc_get_max_memory, UInt64, ())
    catch err
        @warn "could not limit Julia's heap to [plan].max_memory (the runtime's jl_gc_set_max_memory): $(sprint(showerror, err)); running without a limit"
        return nothing
    end
end

# Tile `k` of the cell `w` fitted and saved in its working folder `wdir` (`write_tile`), with what the cell's outputs and
# record need beside the fit: its place, the pixels it read, the device, and the flux unit, magnitude system and
# zeropoint of each band it fitted.  A tile no image has a usable pixel in is saved as `empty.toml` alone.
function joint_fit_tile(ctx, w, k, wdir)
    C = joint_cell!(ctx, w)
    J = C.J
    t = J.tiles[k]
    t.hash == basename(wdir) || cli_error("cell $(w.cell): the plan's cell file gives tile $k another identity than its index; run plan again")
    @info "  tile $k: $(length(t.cutouts)) cutouts"
    dev = device!(ctx)
    R = try
        CrowdPhot.Joint.fit_tile(J, k, C.images; backend = dev.backend, T = precision_type(ctx), show_trace = true)
    catch err
        # each GPU package has its own out-of-memory error: named for what to change
        (err isa OutOfMemoryError || occursin("OutOfMemory", string(nameof(typeof(err))))) || rethrow()
        cli_error("cell $(w.cell) tile $k ran out of memory on the $(dev.name) ($(Base.format_bytes(dev.total_memory))): lower [plan].max_memory and run " *
                  "`$(command(ctx.cfg, "plan")) --rerun-stale`, which splits its cell into more tiles ($(sprint(showerror, err)))")
    end
    q = findfirst(==(dev.kind === :cpu ? "cpu" : "gpu"), ctx.settings.cache[:kinds])
    meta = Dict{String, Any}("core" => [[first(r), last(r)] for r in t.core], "padded" => [[first(r), last(r)] for r in t.padded],
                             "cutouts" => [Dict{String, Any}("name" => c.name, "rows" => [first(c.rows), last(c.rows)], "cols" => [first(c.cols), last(c.cols)]) for c in t.cutouts],
                             "device" => dev.name, "device_memory" => dev.total_memory, (q === nothing ? () : ("memory_estimate" => t.mem_ests[q],))...,
                             (lim -> lim === nothing ? () : ("heap_limit" => Int(lim),))(get(ctx.settings.cache, :heap_limit, nothing))...)
    if R === nothing
        @info "  empty: no image has a usable pixel in it"
        tmp = joinpath(dirname(wdir), "." * basename(wdir) * ".tmp-" * randstring(8))     # as write_tile names its own
        mkpath(tmp)
        open(io -> TOML.print(io, meta; sorted = true), joinpath(tmp, "empty.toml"), "w")
        mv(tmp, wdir)
        return
    end
    bands = Dict{String, Any}()
    for n in R.image_names
        f = C.facts[n]
        haskey(bands, string(f.band)) && continue
        bands[string(f.band)] = Dict{String, Any}("flux_unit" => f.flux_unit, "mag_system" => f.mag_system, "zeropoint" => Float64(f.zeropoint),
                                                  "zeropoint_source" => something(f.zeropoint_source, ""))
    end
    meta["bands"] = bands
    # each image's CRDS context and the references taken from it, for the cell's record
    meta["crds"] = Dict{String, Any}(n => C.facts[n].crds for n in R.image_names if C.facts[n].crds !== nothing)
    t_write = @elapsed CrowdPhot.Joint.write_tile(wdir, R; meta)
    @info "  $(length(R.catalog)) sources over the padded tile; saved in $(round(t_write; digits = 1)) s"
    return
end

# A tile's working folder read back: `read_tile`'s result (`nothing` for an empty tile) and the meta saved with it.
function joint_read_tile(wdir)
    isfile(joinpath(wdir, "empty.toml")) && return nothing, TOML.parsefile(joinpath(wdir, "empty.toml"))
    R = CrowdPhot.Joint.read_tile(wdir)
    return R, R.meta
end

# The cell's catalog as written: the joint catalog's columns, with each of the plan's `bands`' magnitudes after its
# fluxes (NaN for a band without data in the cell, so that every cell's catalog has the same columns), and their units.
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
        if haskey(facts, b)
            push!(cols, "mag_$b" => _mags(f, facts[b].zeropoint), "mag_err_$b" => CrowdPhot.abmag_err.(f, e))
            units["flux_$b"] = units["flux_err_$b"] = facts[b].flux_unit
        else
            push!(cols, "mag_$b" => fill(NaN, length(f)), "mag_err_$b" => fill(NaN, length(f)))
        end
        units["mag_$b"] = units["mag_err_$b"] = "mag"
    end
    names = Set(first.(cols))
    return cols, filter(((k, _),) -> k in names, units)
end

# The unit of coadd quantity `q`, a value per pixel of the detection grid (the plan's coadds are always in flux units),
# in flux unit `fu`; `nothing` for a count, or a weight in a compound flux unit.
function coadd_unit(q, fu)
    q in ("data", "background", "model", "residual", "rms", "rms_aperture") && return "$fu/pixel"
    q == "weight" && occursin(r"^[A-Za-z]+$", fu) && return "pixel2/$(fu)2"       # an inverse variance
    return nothing
end

# The cell's products over its core (`merge_tiles`' `P`, on the cell's detection grid): the maps in one file, and each
# band's coadd quantities in one file per band, for the `bands` with data (`facts` give their flux units), in `format`,
# each array's unit beside it.  A map is a matrix, a coadd a table of matrices by band.
function write_cell_products(dir, P, bands, facts, format)
    write, ext = format == "asdf" ? (CrowdPhot.Joint.write_asdf, "asdf") : (CrowdPhot.Joint.write_fits, "fits")
    written = String[]
    maps = Tuple(String(k) => v for (k, v) in pairs(P) if v isa AbstractMatrix)
    isempty(maps) || (write(joinpath(dir, "maps.$ext"), P.grid, maps); push!(written, "maps.$ext"))
    coadds = [(k, v) for (k, v) in pairs(P) if v isa NamedTuple]
    for b in bands
        hdus = Tuple(replace(String(k), "coadd_" => "") => getproperty(v, b) for (k, v) in coadds if haskey(v, b))
        isempty(hdus) && continue
        units = Dict{String, String}()
        for (q, _) in hdus
            u = coadd_unit(q, facts[b].flux_unit)
            u === nothing || (units[q] = u)
        end
        write(joinpath(dir, "coadd_$b.$ext"), P.grid, hdus; units)
        push!(written, "coadd_$b.$ext")
    end
    return written
end

function joint_run(ctx, u, dir)
    s = ctx.settings
    w = s.cache[:where][u.output]
    cell = Dict{String, Any}("number" => w.number, "region" => w.region, "region_cell" => w.region_cell)
    if isempty(w.tiles)
        @info "photometry joint $(w.cell): uncovered, no image reaches it"
        return Dict{String, Any}("status" => "uncovered", "cell" => cell)
    end
    # once per process, before any tile is read or fitted (run_unit has resolved the device); a reused tile's record keeps
    # the limit it was fitted with
    get!(() -> heap_limit!(device!(ctx).kind, s.budgets), s.cache, :heap_limit)
    plan = s.cache[:plans][w.region]
    cell["plan_hash"] = plan.hash
    @info "photometry joint $(w.cell) (cell $(w.number)): $(length(w.tiles)) tile$(length(w.tiles) == 1 ? "" : "s")"
    tdir = mkpath(joinpath(stage_dir(ctx.run_dir, ctx.stage), "tiles"))
    results = Any[]; tiles = Dict{String, Any}[]; facts = Dict{Symbol, Any}(); crds = Dict{String, Any}()
    # saves an earlier attempt left unfinished (killed while writing), beside the tiles' folders; the cell's claim keeps
    # any other process from saving its tiles now
    for n in readdir(tdir)
        any(h -> startswith(n, ".$h.tmp-"), w.hashes) && rm(joinpath(tdir, n); recursive = true, force = true)
    end
    for (k, h) in zip(w.tiles, w.hashes)
        wdir = joinpath(tdir, h)
        # a tile an earlier attempt finished (or kept by keep_tiles across a re-plan) is not fitted again; a folder of
        # another kind there (an earlier CrowdPhot's tile output) is replaced
        reused = isfile(joinpath(wdir, "tile.toml")) || isfile(joinpath(wdir, "empty.toml"))
        if !reused && ispath(wdir)
            @warn "$wdir is not a saved tile of this CrowdPhot (an earlier version's output?); it is replaced"
            rm(wdir; recursive = true)
        end
        reused ? @info("  tile $k: finished earlier, reused") : joint_fit_tile(ctx, w, k, wdir)
        R, tmeta = joint_read_tile(wdir)
        push!(results, R)
        tr = merge(Dict{String, Any}("tile" => k, "hash" => h, "reused" => reused, "status" => R === nothing ? "empty" : "fitted"),
                   Dict{String, Any}(k2 => v for (k2, v) in tmeta if k2 ∉ ("bands", "crds")))
        if R !== nothing
            merge!(tr, Dict{String, Any}("converged" => R.converged, "sources" => length(R.catalog), "passes" => R.passes,
                                         "seconds_cutouts" => R.t_cutout, "seconds_setup" => R.t_setup, "seconds_final" => R.t_final))
            merge!(crds, get(tmeta, "crds", Dict{String, Any}()))      # none in a tile saved before they were recorded
            for (b, f) in tmeta["bands"]
                get!(facts, Symbol(b), (; flux_unit = f["flux_unit"], mag_system = f["mag_system"], zeropoint = f["zeropoint"],
                                        zeropoint_source = f["zeropoint_source"]))
            end
        end
        push!(tiles, tr)
    end
    if all(isnothing, results)
        @info "  empty: no image has a usable pixel in it"
        return Dict{String, Any}("status" => "empty", "cell" => cell, "tiles" => tiles)
    end
    t_join = @elapsed begin
        m = CrowdPhot.Joint.merge_tiles(plan, w.region_cell, results)
        cat = m.catalog
        # each source in the cell whose core holds it on the sky, so in exactly one cell of the run, also where
        # projection regions meet; the merged catalog also has the sources around the cell its tiles' rings found
        r0, i0, j0 = CrowdPhot.Roman.parse_skycell(w.cell)
        own = [CrowdPhot.Roman.skycell_at(cat.ra[i], cat.dec[i]; hint = r0) == (r0, i0, j0) for i in eachindex(cat.ra)]
        kept = findall(own)
        newid = zeros(Int32, length(own)); newid[kept] .= 1:length(kept)
        bands = [b for b in plan.bands if haskey(facts, b)]
        C = (; (k => (k === :source_id ? Int32.(1:length(kept)) : getproperty(cat, k)[kept]) for k in propertynames(cat) if k !== :tile)...)
        cols, units = joint_catalog(C, plan.bands, facts)
        fr = plan.frame
        meta = Dict{String, String}("plan_hash" => plan.hash, "cell" => w.cell, "region" => w.region, "bands" => join(string.(bands), " "),
                                    "pixel_indices" => "1-based", "format_version" => string(JOINT_CATALOG_VERSION),
                                    "frame" => join(("$f=$(getfield(fr, f))" for f in fieldnames(TanGrid)), " "))
        for b in bands
            f = facts[b]
            meta["flux_unit_$b"] = f.flux_unit; meta["mag_system_$b"] = f.mag_system; meta["zeropoint_$b"] = string(f.zeropoint)
            f.zeropoint_source == "" || (meta["zeropoint_source_$b"] = f.zeropoint_source)
        end
    end
    t_write = @elapsed begin
        write_catalog(joinpath(dir, "catalog.parquet"), cols; units, meta)
        if m.forced !== nothing
            F = m.forced
            sel = [newid[x] > 0 for x in F.source_id]
            fc = Pair{String, AbstractVector}[string(c) => (c === :source_id ? newid[F.source_id[sel]] : collect(getproperty(F, c))[sel]) for c in propertynames(F)]
            push!(fc, "image_name" => [plan.images[Int(i)].name for i in F.image[sel]])
            write_catalog(joinpath(dir, "forced.parquet"), fc; meta = Dict("plan_hash" => plan.hash, "cell" => w.cell, "region" => w.region))
        end
        products = write_cell_products(dir, m.products, bands, facts, s.format)
    end
    n_dup = sum(m.n_dedup; init = 0)
    @info "  joined in $(round(t_join; digits = 1)) s: $(length(kept)) sources ($(n_dup) duplicates between tiles removed, $(length(own) - length(kept)) " *
          "outside the cell left to its neighbors); written in $(round(t_write; digits = 1)) s"
    # how each image the cell's tiles fitted was made (a cell's inputs are its tiles, not its images, so run_unit's
    # record has none of its own)
    used = sort!(unique!([n for R in results if R !== nothing && hasproperty(R, :image_names) for n in R.image_names]))
    # hashed first, which brings an index from before provenance was recorded up to date (the file's tree alone is read)
    foreach(n -> haskey(s.images, n) && image_hash(ctx.run_dir, s.images[n]), used)
    prov = Dict{String, Any}(n => p for n in used for p in (image_provenance(ctx.run_dir, n),) if !isempty(p))
    return Dict{String, Any}("cell" => cell, "tiles" => tiles, "products" => products,
                             "sources" => Dict{String, Any}("kept" => length(kept), "duplicates_removed" => n_dup, "outside_cell" => length(own) - length(kept)),
                             (isempty(prov) ? () : ("image_provenance" => prov,))...,
                             (isempty(crds) ? () : ("crds" => crds,))...)
end

# Once the cell's outputs are in place: its tiles' working files are removed, unless keep_tiles.
function joint_after(ctx, u)
    s = ctx.settings
    s.keep_tiles && return
    tdir = joinpath(stage_dir(ctx.run_dir, ctx.stage), "tiles")
    foreach(h -> rm(joinpath(tdir, h); recursive = true, force = true), s.cache[:where][u.output].hashes)
end

register_stage!(Stage(name = "photometry joint", table = "photometry.joint", unit = :cell, parallel = true, tasks = true, fits = true,
                      settings = joint_settings, units = joint_units, inputs = joint_inputs, unit_dir = ctx -> joinpath(stage_dir(ctx.run_dir, ctx.stage), "cells"),
                      run = joint_run, after = joint_after))
