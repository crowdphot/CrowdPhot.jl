# The `plan` stage (docs/src/cli/plan.md): the cells whose sources the joint fit reports (the Roman skymap's skycells),
# each split into tiles within the memory budgets, with each tile's cutouts and each image's calibration, as one plan
# folder per projection region (CrowdPhot.Joint's `plan_tiles` and `write_plan` on the region's frame).

# What photometry joint's process holds besides a tile's fit while it fits a cell, which [plan].max_memory's cpu budget
# (the host's memory) must also cover.  The cell's images are loaded whole and kept for its tiles: their data and weight,
# Float32 from every loader (8 bytes per pixel), and their PSFs.  The allowance is the rest: Julia's runtime, compiled
# code and libraries (0.8 GB), the loaders' caches, and memory freed but not yet collected or returned to the system;
# 2.1 to 3.4 GB on the M13 example's core cell (4 to 18 images, on the CPU, the heap limit not binding).  The fit's
# products and spike_ratio's tables are the plan's estimate's, per tile.
const HELD_BYTES_PER_PIXEL = 8
const PROCESS_ALLOWANCE = 4e9         # (above the measured 3.4 GB, with room to spare)

const PLAN_KEYS = ("skycells", "area", "frame_scale", "max_memory", "density", "density_factor", "overlap", "psf", "apply_flux_scales", "exclude")
# [photometry.joint]'s keys: what the plan carries (products, columns, precision, the fitting options), the backends it
# estimates memory for, and the stage's own (how its cells' outputs are written), which the plan doesn't record
const JOINT_KEYS = ("products", "columns", "backend", "precision", "loop", "fit", "detection", "format", "keep_tiles")
const PLAN_PSF = "photometry/image/{name}/psf.fits"
const BYTE_UNITS = Dict("B" => 1.0, "MB" => 1e6, "MiB" => 2.0^20, "GB" => 1e9, "GiB" => 2.0^30, "TB" => 1e12, "TiB" => 2.0^40)
# images farther than this (deg) from a projection region's tangent point are not offered to its plan
const REGION_REACH = 10.0

"A memory budget in bytes, from a number or a string with a unit (`\"22GB\"`, `\"22GiB\"`)."
function parse_bytes(v, where)
    v isa Real && !(v isa Bool) && v > 0 && return Float64(v)
    m = v isa String ? match(r"^\s*([0-9]*\.?[0-9]+)\s*([A-Za-z]+)\s*$", v) : nothing
    if m !== nothing && haskey(BYTE_UNITS, m[2])
        b = parse(Float64, m[1]) * BYTE_UNITS[m[2]]
        b > 0 && return b
    end
    cli_error("$where must be a positive number of bytes, or a string with a unit ($(join(sort!(collect(keys(BYTE_UNITS))), ", "))) such as \"16GB\", not $(repr(v))")
end

_skycell(n) = try
    CrowdPhot.Roman.parse_skycell(n)
catch err
    err isa ArgumentError || rethrow()
    cli_error("[plan].skycells: $(err.msg)")
end

"""
    plan_settings(cfg) -> (settings, options)

The `plan` stage's settings: `[plan]`, and from `[photometry.joint]` the fit the plan carries (its fitting options,
`products`, `columns` and `precision`) and the `backend` list whose kinds (`"cpu"`, `"gpu"`) each have a memory budget.
Its recorded options are all of these, defaults included.
"""
function plan_settings(cfg::Config)
    t = subtable(cfg, "plan")
    check_keys(t, "plan", PLAN_KEYS)
    check_conflicts(t, "plan", (("skycells", "area"),))
    images = read_images(cfg)
    names = Set(im.name for im in images)
    sc = setting(t, "plan", "skycells", Union{String, Vector{String}}; default = "all")
    sc isa String && sc != "all" && cli_error("[plan].skycells must be \"all\" or an array of skycell names (270m27x71y50), not $(repr(sc))")
    cells = sc isa String ? nothing : [_skycell(n) for n in sort!(unique(sc))]
    area, area_rec = t !== nothing && haskey(t, "area") ? _query_area(t["area"], "plan") : (nothing, nothing)
    # the cells are found on the area's tangent plane, which stops at 90 degrees from its center
    area === nothing || (area isa SkyCone ? area.radius : rad2deg(area.radius)) <= 45 ||
        cli_error("[plan].area reaches more than 45 degrees from its center; give a smaller area, or the cells in [plan].skycells")
    fs = setting(t, "plan", "frame_scale", Float64)
    fs === nothing || fs > 0 || cli_error("[plan].frame_scale must be positive (arcsec per frame pixel), not $fs")
    joint = subtable(cfg, "photometry.joint")
    check_keys(joint, "photometry.joint", JOINT_KEYS)
    backend = stage_setting(cfg, "photometry.joint", "backend", Union{String, Vector{String}})
    precision = stage_setting(cfg, "photometry.joint", "precision", String)
    bnames, T = check_backend(backend, precision)
    kinds = unique(n == "cpu" ? "cpu" : "gpu" for n in bnames)
    mm = t === nothing ? nothing : get(t, "max_memory", nothing)
    budgets = if mm === nothing
        Dict(k => Inf for k in kinds)
    elseif mm isa AbstractDict
        check_keys(mm, "plan.max_memory", ("gpu", "cpu"))
        for k in kinds
            haskey(mm, k) || cli_error("[plan].max_memory has no budget for \"$k\", a kind of [photometry.joint].backend's $(_setting(backend))")
        end
        for k in setdiff(keys(mm), kinds)
            @warn "[plan.max_memory].$k does not apply: no backend of [photometry.joint].backend ($(_setting(backend))) is a $k"
        end
        Dict(k => parse_bytes(mm[k], "[plan.max_memory].$k") for k in kinds)
    else
        b = parse_bytes(mm, "[plan].max_memory")
        Dict(k => b for k in kinds)
    end
    dv = t === nothing ? nothing : get(t, "density", nothing)
    density = dv === nothing || dv == "catalogs" ? :catalogs : dv isa Real && !(dv isa Bool) && dv >= 0 ? Float64(dv) :
              cli_error("[plan].density must be \"catalogs\" or a number of sources per frame px² (0 or more), not $(repr(dv))")
    factor = setting(t, "plan", "density_factor", Float64)
    if density !== :catalogs && factor !== nothing
        @warn "[plan].density_factor does not apply: [plan].density is a number"
        factor = nothing
    end
    density === :catalogs && (factor = something(factor, 1.3))
    factor === nothing || factor > 0 || cli_error("[plan].density_factor must be positive, not $factor")
    ov = t === nothing ? "auto" : get(t, "overlap", "auto")
    overlap = ov == "auto" ? :auto : ov isa Integer && !(ov isa Bool) && ov >= 0 ? Int(ov) :
              cli_error("[plan].overlap must be \"auto\" or a whole number of frame pixels (0 or more), not $(repr(ov))")
    psf = setting(t, "plan", "psf", String; default = PLAN_PSF)
    apply = setting(t, "plan", "apply_flux_scales", Bool)
    ex = setting(t, "plan", "exclude", Union{String, Vector{String}})
    exclude = ex === nothing ? String[] : name_list(cfg, ex, "[plan].exclude")
    bad = [n for n in exclude if n ∉ names]
    isempty(bad) || cli_error("[plan].exclude names $(length(bad) == 1 ? "an image" : "images") not in [images].list: $(join(bad, ", "))")
    length(exclude) == length(names) && cli_error("[plan].exclude leaves no image")
    options, record = fitting_options(cfg, "photometry.joint")
    products = sort!(unique(setting(joint, "photometry.joint", "products", Vector{String}; default = String[])))
    # each image's own arrays gather by image, not by sky position: photometry joint writes the maps and coadds only
    per_image = intersect(products, IMAGE_PRODUCTS)
    isempty(per_image) || cli_error("[photometry.joint].products: $(join(repr.(per_image), ", ")) $(length(per_image) == 1 ? "is a per-image product" : "are per-image products"), " *
                                    "which photometry joint does not write (a tile cuts each image into pieces); photometry image writes them for each image ([photometry.image].products)")
    columns = sort!(unique(setting(joint, "photometry.joint", "columns", Vector{String}; default = String[])))
    # each loader the run may use: its options set how a cell's fit loads the pixels (masks, errors, calibration), so they are
    # recorded (a change makes the plan stale) and carried in the plan, in every tile's identity
    loader = images_settings(cfg).loader
    generic = nothing
    loader in ("auto", "roman") && (record["images.roman"] = last(roman_loader_settings(cfg)))
    loader in ("auto", "wfc3ir") && (record["images.wfc3ir"] = last(wfc3ir_loader_settings(cfg)))
    loader in ("auto", "generic_fits") && ((generic, record["images.generic_fits"]) = generic_loader_settings(cfg))
    loaders = Dict{String, Any}(k => record[k] for k in keys(record) if startswith(k, "images."))
    record["plan"] = Dict{String, Any}("skycells" => sc isa String ? sc : sort!(unique(sc)), "area" => something(area_rec, "none"),
                                       "frame_scale" => something(fs, "finest"), "max_memory" => Dict{String, Any}(k => isfinite(b) ? b : "none" for (k, b) in budgets),
                                       "density" => density === :catalogs ? "catalogs" : density, "overlap" => ov, "psf" => psf,
                                       "apply_flux_scales" => something(apply, true), "exclude" => exclude)
    factor === nothing || (record["plan"]["density_factor"] = factor)
    record["photometry.joint"] = Dict{String, Any}("products" => products, "columns" => columns, "precision" => precision, "backend" => bnames)
    return (; images, loader, loaders, generic, cells, area, frame_scale = fs, budgets, kinds, T, precision, density, factor, overlap, psf, apply,
            exclude, options, products, columns, reference = astrometry_reference(cfg) !== nothing, resolved = Dict{String, Any}()), record
end

# The plan's path for image `im`'s PSF, from `[plan].psf` and the image's metadata `md`.
# A CRDS ePSF file's choice of its PSFs from [photometry.image.psf] (`psf_start_settings`'s): which slice, whether its
# extended PSF is grafted on and how far, and its orientation when extended_orientation has an entry for the file
# `name`, as the plan records it and `photometry joint` reads the file again
psf_choice(p, name) = Dict{String, Any}("spectral_type" => p.spectral_type, "defocus" => p.defocus, "ipc" => p.ipc,
                                        "pixel_integration" => string(p.pixel_integration), "extended" => p.extended, "extent" => p.extent,
                                        orientation_entry(p, name)...)
# Which of the CRDS ePSF file `name`'s extended PSFs are spike_ratio's wings, from the same settings
wings_choice(p, name) = Dict{String, Any}("ipc" => p.ipc, "pixel_integration" => string(p.pixel_integration), orientation_entry(p, name)...)
orientation_entry(p, name) = haskey(p.extended_orientation, name) ? ("extended_orientation" => string(p.extended_orientation[name]),) : ()

function plan_psf_path(ctx, im, md)
    p = replace(ctx.settings.psf, "{name}" => im.name)
    detector = get(md, :detector, nothing)
    occursin("{detector}", p) && detector === nothing && cli_error("image $(im.name): [plan].psf contains {detector}, and the image has no detector")
    p = replace(p, "{band}" => string(md.band), "{detector}" => something(detector, ""))
    return joinpath(ctx.run_dir, expanduser(p))          # an absolute path stays as it is
end

_in_run(ctx, p) = startswith(p, ctx.run_dir * "/") ? relpath(p, ctx.run_dir) : p

"""
    plan_resolve!(ctx) -> Dict

What the plan reads of each image, found once per process (`ctx.settings.resolved`): `"images"`, per image its name,
footprint through its final map (`fp`), PSF file, loader and calibration (`cal`: the image file's hash, the PSF's path and
hash, the map's source, path and hash, the flux scale), and `"inputs"`, the content hashes of everything read.
"""
function plan_resolve!(ctx)
    s = ctx.settings; out = s.resolved
    isempty(out) || return out
    rd = ctx.run_dir
    inputs = image_inputs(image_hashes(rd, s.images))
    reg = joinpath(rd, "register")
    registered = s.reference && finished_record(reg) !== nothing
    dmag = nothing
    if something(s.apply, true)
        if registered
            f = joinpath(reg, "images.parquet")
            c, _ = read_catalog(f)
            dmag = Dict(zip(c.image, c.dmag))
            inputs["register images"] = file_hash(f)
        else
            why = s.reference ? "register has not run (`$(command(ctx.cfg, "register"))`)" : "the run has no astrometric reference, so no register"
            s.apply === true && cli_error("[plan].apply_flux_scales = true takes each image's flux scale from register, and $why")
            @info "plan: every image's flux scale is 1: $why"
        end
    end
    gopts = s.generic === nothing ? (;) : generic_metadata_options(s.generic)
    # spike_ratio needs an extended PSF, which only the Roman loader has (its CRDS ePSF's): a run with no Roman image
    # can never give it (a run with some gives it for the Roman bands)
    if "spike_ratio" in s.columns && !any(im -> (s.loader == "auto" ? CrowdPhot.image_loader(im.path) : Symbol(s.loader)) === :roman, s.images)
        cli_error("[photometry.joint].columns asks for spike_ratio, which needs an extended PSF model; only the Roman loader has one (its CRDS " *
                  "ePSF's extended PSF), and the run has no Roman image")
    end
    fhash = Dict{String, String}()                       # images may share a PSF file: each hashed once
    out["images"] = map(s.images) do im
        loader = s.loader == "auto" ? CrowdPhot.image_loader(im.path) : Symbol(s.loader)
        md = CrowdPhot.load_metadata(im.path; loader, generic_fits = gopts)
        md.to_sky === nothing && cli_error("image $(im.name) ($(im.path)): the file has no WCS")
        psf = plan_psf_path(ctx, im, md)
        isfile(psf) || cli_error("image $(im.name): its PSF $(repr(psf)) is not found" * (s.psf == PLAN_PSF ? " (run `$(command(ctx.cfg, "photometry image"))`)" : ""))
        # the map the fit uses: register's, else photometry image's; none without a reference (the file's WCS)
        mfile, source = if !s.reference
            nothing, "wcs"
        elseif registered
            joinpath(reg, "astrometry", "$(im.name).toml"), "register"
        else
            f = joinpath(image_output(rd, im), "astrometry.toml")
            if isfile(f)
                f, "photometry image"
            elseif im.name in s.exclude
                nothing, "wcs"          # an excluded image is in no tile: only its footprint is used, from the file's WCS
            else
                cli_error("image $(im.name) has no astrometric map: register has not run, and photometry image fitted none for it; with an " *
                          "astrometric reference every image needs one (run `$(command(ctx.cfg, "register"))`, add it to [plan].exclude, or remove it from [images].list)")
            end
        end
        to_sky = md.to_sky
        cal = Dict{String, Any}("image_hash" => inputs["image $(im.name)"], "psf" => _in_run(ctx, psf), "psf_hash" => get!(() -> file_hash(psf), fhash, psf),
                                "psf_format" => get!(() -> psf_file_format(psf), fhash, "format " * psf), "map_source" => source)
        # a CRDS ePSF file holds several PSFs: the choice of [photometry.image.psf] is part of what the fit reads
        if cal["psf_format"] == "roman"
            cal["psf_choice"] = psf_choice(first(psf_start_settings(ctx.cfg)), basename(psf))
            inputs["psf choice $(im.name)"] = toml_hash(cal["psf_choice"])
        end
        # spike_ratio's wings, a Roman image's CRDS ePSF's extended PSF, whatever PSF file the fit reads: which of its PSFs
        if "spike_ratio" in s.columns && loader === :roman
            # the image's CRDS ePSF, whose orientation entry is the wings', recorded for the plan's staleness check
            cal["wings_epsf"] = basename(roman_references(first(roman_loader_settings(ctx.cfg)), md.meta, ["epsf"])[2]["epsf"])
            cal["wings_choice"] = wings_choice(first(psf_start_settings(ctx.cfg)), cal["wings_epsf"])
            inputs["wings choice $(im.name)"] = toml_hash(cal["wings_choice"])
        end
        if mfile !== nothing
            isfile(mfile) || cli_error("image $(im.name): register's map $(repr(mfile)) is not found; rerun register")
            r = read_astrometry(mfile)
            r.image_hash === nothing || r.image_hash == cal["image_hash"] ||
                cli_error("image $(im.name): its map $mfile was fitted to another version of its file; rerun $source")
            to_sky = corrected_to_sky(r.map, md.to_sky)
            cal["map"] = _in_run(ctx, mfile); cal["map_hash"] = file_hash(mfile)
            inputs["map $(im.name)"] = cal["map_hash"]
        end
        scale = 1.0
        if dmag !== nothing
            d = get(dmag, im.name, nothing)
            d === nothing && cli_error("image $(im.name) is not in register's images.parquet; rerun register")
            isnan(d) ? @warn("image $(im.name): register's dmag is NaN (it shares no stars within its band), so its flux scale is 1") : (scale = exp10(-0.4 * d / 1000))
        end
        cal["flux_scale"] = scale
        # a generic image's mask and error map from files of their own: part of what the fit reads
        if loader === :generic_fits && s.generic !== nothing
            for (k, v) in (("bad_pixels", s.generic.bad_pixels), ("error_map", s.generic.errors !== nothing && s.generic.errors.source === :map ? s.generic.errors.map : nothing))
                pl = image_plane(v, im, md)
                (pl === nothing || !pl.file) && continue
                isfile(pl.value) || cli_error("image $(im.name): its $(replace(k, '_' => ' ')) file $(repr(pl.value)) is not found")
                cal[k] = _in_run(ctx, pl.value); cal[k * "_hash"] = get!(() -> file_hash(pl.value), fhash, pl.value)
                inputs["$(replace(k, '_' => ' ')) $(im.name)"] = cal[k * "_hash"]
            end
        end
        inputs["psf $(im.name)"] = cal["psf_hash"]
        if s.density === :catalogs
            f = joinpath(image_output(rd, im), "catalog.parquet")
            isfile(f) || cli_error("image $(im.name): its catalog $(repr(f)) is not found, and [plan].density = \"catalogs\" reads it " *
                                   "(run `$(command(ctx.cfg, "photometry image"))`, or give [plan].density as a number)")
            inputs["catalog $(im.name)"] = file_hash(f)
        end
        (; im.name, entry = im, fp = ImageFootprint((Int(md.ny), Int(md.nx)), to_sky; band = md.band, name = im.name), psf, loader, cal)
    end
    out["inputs"] = inputs
    return out
end

plan_inputs(ctx, u) = plan_resolve!(ctx)["inputs"]

# An image's pixels every `step` in each direction (its interior) and its edge every pixel: any cell the image reaches
# holds one of them (a cell meeting the image either holds a stretch of its edge or lies inside it, and is wider than
# `step`, which plan_run keeps under a quarter of a core in the image's pixels).
# shortcut: a cell meeting the image only in a corner smaller than a pixel, between two edge samples, is missed (a source
# centered there is lost); an exact footprint-core test if it ever matters.
function image_samples(ny, nx; step = 16)
    ys, xs = unique!(vcat(1:step:ny, ny)), unique!(vcat(1:step:nx, nx))
    inner = vec([(Float64(y), Float64(x)) for y in ys, x in xs])
    edge = vcat([(0.5, x) for x in 0.5:nx + 0.5], [(ny + 0.5, x) for x in 0.5:nx + 0.5], [(y, 0.5) for y in 0.5:ny + 0.5], [(y, nx + 0.5) for y in 0.5:ny + 0.5])
    return inner, edge
end

# The cells (region index, i, j) holding each of the sky points `pts`.
function cells_of(pts)
    hint = nothing
    return map(pts) do (ra, dec)
        r, i, j = CrowdPhot.Roman.skycell_at(ra, dec; hint)
        hint = r
        (Int(r.index), i, j)
    end
end

# Points along the boundary of a sky area's shape, at most `step` arcsec apart (along great circles).
function boundary_points(shape::SkyCone, step)
    d = deg2rad(shape.radius); c = [cosd(shape.dec) * cosd(shape.ra), cosd(shape.dec) * sind(shape.ra), sind(shape.dec)]
    e1 = normalize(cross(abs(c[3]) < 0.9 ? [0.0, 0.0, 1.0] : [1.0, 0.0, 0.0], c)); e2 = cross(c, e1)
    n = max(8, ceil(Int, 2π * sin(d) * CrowdPhot.Joint.ARCSEC_PER_RAD / step))
    return map(range(0, 2π; length = n + 1)[1:n]) do θ
        x = cos(d) .* c .+ sin(d) .* (cos(θ) .* e1 .+ sin(θ) .* e2)
        (mod(atand(x[2], x[1]), 360), asind(clamp(x[3], -1, 1)))
    end
end
function boundary_points(shape::SkyPolygon, step)
    v = shape.vertices; pts = NTuple{2, Float64}[]
    for i in eachindex(v)
        a, b = v[i], v[mod1(i + 1, length(v))]
        Ω = acos(clamp(sum(a .* b), -1, 1)); n = max(1, ceil(Int, rad2deg(Ω) * 3600 / step))
        for t in (0:(n - 1)) ./ n
            x = Ω == 0 ? a : (sin((1 - t) * Ω) .* a .+ sin(t * Ω) .* b) ./ sin(Ω)
            push!(pts, (mod(atand(x[2], x[1]), 360), asind(clamp(x[3] / sqrt(sum(abs2, x)), -1, 1))))
        end
    end
    return pts
end

# The cells a sky area touches: those holding its boundary, sampled every arcsec, or points every 10" inside it (finer for
# a small area), over its whole gnomonic extent.
# shortcut: a cell the boundary crosses only within a corner's last arcsec is missed; an exact core-area test if that matters.
function area_cells(shape)
    A = SkyArea([shape])
    ra0, dec0, rad = shape isa SkyCone ? (shape.ra, shape.dec, shape.radius) :
                     (mod(atand(shape.center[2], shape.center[1]), 360), asind(shape.center[3]), rad2deg(shape.radius))
    step = min(10.0, rad * 3600 / 300)
    g = TanGrid(ra0, dec0, step, 1, 1, 0.0, 0.0)
    n = ceil(Int, tand(rad) * CrowdPhot.Joint.ARCSEC_PER_RAD / step) + 1
    inside = [p for a in -n:n, b in -n:n for p in (grid_to_world(g, a, b),) if p in A]
    return Set(cells_of(vcat(inside, boundary_points(shape, min(1.0, step)))))
end

_separation(ra1, dec1, ra2, dec2) = acosd(clamp(sind(dec1) * sind(dec2) + cosd(dec1) * cosd(dec2) * cosd(ra1 - ra2), -1, 1))

"""
The mean sources per frame px² over a padded tile of `frame` (a function of its frame ranges, also returning the
density-weighted mean density, for the source pairs), from the `photometry
image` catalogs of the images `ims`: each image's sources counted in `bin`-pixel boxes of the frame, over the area of
the box it covers (or the whole box, where it covers under a quarter, so that a sliver is not extrapolated), the densest
image in each box, summed over the boxes the tile touches, times `factor`.
"""
function catalog_density(frame, ims, rd, factor; bin = 64)
    D = Dict{NTuple{2, Int}, Float64}()
    key(u, v) = (fld(floor(Int, u) - 1, bin), fld(floor(Int, v) - 1, bin))
    for im in ims
        c, _ = read_catalog(joinpath(image_output(rd, im.entry), "catalog.parquet"))
        n = Dict{NTuple{2, Int}, Int}()
        for (ra, dec) in zip(c.ra, c.dec)
            (isfinite(ra) && isfinite(dec)) || continue
            k = key(world_to_grid(frame, ra, dec)...)
            n[k] = get(n, k, 0) + 1
        end
        ny, nx = im.fp.dims
        w = 64 * (TanGrid([im.fp]).scale / frame.scale)^2        # frame px² per sample, every 8th pixel each way
        a = Dict{NTuple{2, Int}, Float64}()
        for y in 4:8:ny, x in 4:8:nx
            k = key(world_to_grid(frame, im.fp.to_sky(y, x)...)...)
            a[k] = get(a, k, 0.0) + w
        end
        for (k, m) in n
            D[k] = max(get(D, k, 0.0), m / max(get(a, k, 0.0), bin^2 / 4))
        end
    end
    # the mean, and the density-weighted mean density (the pairs': a crowded patch's are not diluted by the rest)
    return function (rows::UnitRange{Int}, cols::UnitRange{Int})
        ks, ls = fld(first(rows) - 1, bin):fld(last(rows) - 1, bin), fld(first(cols) - 1, bin):fld(last(cols) - 1, bin)
        s1 = sum(get(D, (p, q), 0.0) for p in ks, q in ls); s2 = sum(get(D, (p, q), 0.0)^2 for p in ks, q in ls)
        return factor * s1 * bin^2 / (length(rows) * length(cols)), s1 > 0 ? factor * s2 / s1 : 0.0
    end
end

# Image `im`'s PSF, for the :auto overlap (its extent) and the fit stamp's check.
function plan_psf(ctx, im)
    f = im.cal["psf_format"]
    p = f == "roman" ? first(psf_start_settings(ctx.cfg)) : nothing
    return read_psf_file(im.psf, f, p; border = im.loader === :roman ? CrowdPhot.Roman.REFERENCE_BORDER : 0)
end

function plan_run(ctx, u, dir)
    s = ctx.settings; rd = ctx.run_dir
    R = plan_resolve!(ctx)
    ims = R["images"]
    kept = [e for e in eachindex(ims) if ims[e].name ∉ s.exclude]
    core = CrowdPhot.Roman.SKYCELL_CORE
    # the frame's scale: the finest of the images' (each at its center; excluded ones too, so an exclusion can't change
    # every tile), or the one asked for, a whole number of pixels per core
    s0 = something(s.frame_scale, minimum(TanGrid([im.fp]).scale for im in ims))
    k = max(1, round(Int, core / s0)); scale = core / k
    s.frame_scale === nothing || isapprox(scale, s0; rtol = 1e-9) ||
        @info "plan: [plan].frame_scale $(s0)\" is $(scale)\", a whole number ($k) of pixels per skycell core ($(core)\")"
    t_cells = @elapsed begin
        inner = Dict{Int, Vector{NTuple{3, Int}}}(); reached = Set{NTuple{3, Int}}()
        for e in eachindex(ims)
            fp = ims[e].fp
            pin, pedge = image_samples(fp.dims...; step = clamp(floor(Int, core / TanGrid([fp]).scale / 4), 1, 16))
            inner[e] = cells_of([fp.to_sky(p...) for p in pin])
            e in kept && union!(reached, inner[e], cells_of([fp.to_sky(p...) for p in pedge]))
        end
        target = s.cells !== nothing ? Set((Int(r.index), i, j) for (r, i, j) in s.cells) : s.area !== nothing ? area_cells(s.area) : reached
    end
    regions = CrowdPhot.Roman.projection_regions()
    region(ri) = regions[ri + 1]                            # index is 0-based
    rname(ri) = CrowdPhot.Roman.region_name(region(ri))
    byregion = Dict{Int, Vector{NTuple{2, Int}}}()
    for (ri, i, j) in target
        push!(get!(byregion, ri, NTuple{2, Int}[]), (i, j))
    end
    @info "plan: $(length(ims)) images ($(length(s.exclude)) excluded), $(length(target)) cells in $(length(byregion)) projection region" *
          "$(length(byregion) == 1 ? "" : "s"), found in $(round(t_cells; digits = 1)) s; frame $(round(scale; sigdigits = 6))\" ($k pixels per core)"
    psfs = Dict{Any, Any}()                         # by file and loader: images sharing a PSF file share one read
    psf_bytes = Dict{Any, Int}()                    # their sizes, as each image holds a copy
    budgets = [(kd == "cpu" ? KernelAbstractions.CPU() : :gpu) => s.budgets[kd] for kd in s.kinds]
    cpu_capped = isfinite(get(s.budgets, "cpu", Inf))
    # the run's bands, every region's plan's: so every cell's catalog has the same columns (a band with no image near a
    # region has them empty), in the image list's order, as plan_tiles orders them
    bands = [b for b in unique(im.fp.band for im in ims) if any(e -> e in kept && ims[e].fp.band == b, eachindex(ims))]
    rcells = Dict{String, Any}[]; rrec = Dict{String, Any}(); hashes = Dict{String, Any}()
    entry(name, c, n, ntiles, uncovered) = Dict{String, Any}("number" => length(rcells) + 1, "region" => name, "region_cell" => c, "cell" => n,
                                                             "tiles" => ntiles, "uncovered" => uncovered)
    for ri in sort!(collect(keys(byregion)); by = rname)
        r, name = region(ri), rname(ri)
        cells = sort!(byregion[ri]; by = ((i, j),) -> CrowdPhot.Roman.skycell_name(r, i, j))
        cnames = [CrowdPhot.Roman.skycell_name(r, i, j) for (i, j) in cells]
        frame = CrowdPhot.Roman.skycell_frame(r, k)
        near = [e for e in eachindex(ims) if (c = ims[e].fp.to_sky(((ims[e].fp.dims .+ 1) ./ 2)...); _separation(c..., r.ra_tangent, r.dec_tangent) < REGION_REACH)]
        if !any(in(kept), near)
            # no plan folder: run_cells.toml still lists its cells, so that each has its output
            rrec[name] = Dict{String, Any}("cells" => Dict{String, Any}(n => Dict{String, Any}("tiles" => 0, "uncovered" => true) for n in cnames))
            foreach(((c, n),) -> push!(rcells, entry(name, c, n, 0, true)), enumerate(cnames))
            continue
        end
        density = s.density === :catalogs ? catalog_density(frame, [ims[e] for e in near if e in kept], rd, s.factor) : s.density
        # the cell's reserve on a cpu budget: the allowance and its images as loaded (`is` index `near`)
        held(e) = HELD_BYTES_PER_PIXEL * prod(ims[e].fp.dims) +
                  get!(() -> Base.summarysize(get!(() -> plan_psf(ctx, ims[e]), psfs, (ims[e].psf, ims[e].loader))), psf_bytes, (ims[e].psf, ims[e].loader))
        reserve = cpu_capped ? (is -> PROCESS_ALLOWANCE + sum(i -> held(near[i]), is; init = 0)) : nothing
        pl = try
            plan_tiles([ims[e].fp for e in near], frame; psfs = s.overlap === :auto ? [get!(() -> plan_psf(ctx, ims[e]), psfs, (ims[e].psf, ims[e].loader)) for e in near] : nothing,
                       cores = [CrowdPhot.Roman.skycell_core(r, k, i, j) for (i, j) in cells], cell_names = cnames, max_memory = budgets, density, s.overlap, s.options,
                       products = Tuple(Symbol.(s.products)), columns = Tuple(Symbol.(s.columns)),
                       exclude = [ims[e].name => "[plan].exclude" for e in near if e ∉ kept], backend = first(first(budgets)), s.T, bands, reserve)
        catch err
            err isa ArgumentError || rethrow()
            cli_error("plan, region $name: $(err.msg)")
        end
        hashes[name] = write_plan(joinpath(dir, name), pl; meta = Dict{String, Any}("precision" => s.precision, "loaders" => s.loaders),
                                  image_meta = [ims[e].cal for e in near], info = Dict{String, Any}("region" => name, "skycells" => CrowdPhot.Roman.SKYCELLS_REFERENCE))
        crec = Dict{String, Any}()
        for (c, n) in enumerate(cnames)
            ts = [t for t in pl.tiles if t.cell == c]
            push!(rcells, entry(name, c, n, length(ts), c in pl.uncovered))
            crec[n] = Dict{String, Any}("tiles" => length(ts), "uncovered" => c in pl.uncovered,
                                        "mem_est" => Dict{String, Any}(kd => [t.mem_ests[q] for t in ts] for (q, kd) in enumerate(s.kinds)))
            # the cpu estimates include it: the cell's images and the allowance
            cpu_capped && !isempty(ts) && (crec[n]["cpu_reserve"] = first(ts).reserve)
        end
        rrec[name] = Dict{String, Any}("plan_hash" => hashes[name], "overlap" => pl.overlap, "images" => length(near), "cells" => crec)
        @info "  region $name: $(length(cells)) cells, $(length(pl.tiles)) tiles, $(length(pl.uncovered)) uncovered; overlap $(pl.overlap) px; " *
              "largest estimate " * join(("$kd $(Base.format_bytes(round(Int, maximum((t.mem_ests[q] for t in pl.tiles); init = 0.0))))" for (q, kd) in enumerate(s.kinds)), ", ")
    end
    jf = Dict{String, Any}("cells" => rcells, "regions" => hashes)
    jf["hash"] = toml_hash(jf)
    open(io -> TOML.print(io, jf; sorted = true), joinpath(dir, "run_cells.toml"), "w")
    tset = Set(target)
    @info "plan: $(length(rcells)) cells in $(length(hashes)) region plan$(length(hashes) == 1 ? "" : "s")"
    return Dict{String, Any}("plan" => Dict{String, Any}(
        "skycells" => CrowdPhot.Roman.SKYCELLS_REFERENCE, "frame_scale" => scale, "pixels_per_core" => k, "cells" => length(rcells), "regions" => rrec,
        "images" => Dict{String, Any}(ims[e].name => Dict{String, Any}("fraction_inside" => count(in(tset), inner[e]) / length(inner[e]),
                                                                        "map_source" => ims[e].cal["map_source"], "flux_scale" => ims[e].cal["flux_scale"])
                                      for e in eachindex(ims)),
        "excluded" => s.exclude))
end

register_stage!(Stage(name = "plan", table = "plan", settings = plan_settings, units = ctx -> [Unit("plan", stage_dir(ctx.run_dir, ctx.stage))],
                      inputs = plan_inputs, run = plan_run))
