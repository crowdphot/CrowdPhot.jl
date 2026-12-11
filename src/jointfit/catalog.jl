# The catalog's columns: the core every catalog has, then the optional statistics.  `columns` (fit_joint_multipass,
# plan_tiles, fit_joint_tiled, fit_joint_region) adds statistics by name, beyond those an option turns on by
# default; a per-band statistic gives one column per band, and a statistic with an error also gives the error.  One
# schema serves the fit, the tiles and their merge, so a column is declared once.

# The optional statistics, in catalog order.  Each entry: per band or not, element type, the value where a tile lacks
# the band, the option it needs (`nothing`: none), whether it is on by default (with its option), the computation
# group that produces it (`_joint_statistics`; a group runs once for every statistic requested from it), whether it
# has an error column, the stem its columns are named by (a per-band variant of a pooled statistic, such as
# `spread_model_b`, names its columns `spread_model_<band>`), and whether it is a separate table instead of columns.
_stat(; perband, T = Float32, empty = T(NaN), needs = nothing, default = false, group, err = false, stem = nothing, table = false) =
    (; perband, T, empty, needs, default, group, err, stem, table)
const _OPTIONAL_STATS = (
    # the fit-quality group: sums over each image's fit box
    chisq = _stat(perband = true, default = true, group = :fit),
    npix = _stat(perband = true, T = Int32, empty = Int32(0), default = true, group = :fit),
    crowding = _stat(perband = true, default = true, group = :fit),
    flux_chi2 = _stat(perband = true, default = true, group = :fit),
    qfit = _stat(perband = true, group = :fit),
    qfit_expected = _stat(perband = true, group = :fit),
    qfit_z = _stat(perband = true, group = :fit),
    # the position-consistency group: each band's position step against the shared one
    shift_chi2 = _stat(perband = false, default = true, group = :shift),
    # the information-weighted mean of the images' epochs (JointImage's `epoch`), off by default: most callers set none
    epoch = _stat(perband = false, T = Float64, group = :epoch),
    # spread_model, sharpness, the 3x3 core and the aperture moments: pooled over all images, and per band by name
    spread_model = _stat(perband = false, default = true, group = :spread, err = true),
    spread_model_b = _stat(perband = true, group = :spread, err = true, stem = :spread_model),
    sharpness = _stat(perband = false, default = true, group = :sharp, err = true),
    sharpness_b = _stat(perband = true, group = :sharp, err = true, stem = :sharpness),
    curvature_core = _stat(perband = false, group = :core),
    curvature_core_b = _stat(perband = true, group = :core, stem = :curvature_core),
    compactness_core = _stat(perband = false, group = :core),
    compactness_core_b = _stat(perband = true, group = :core, stem = :compactness_core),
    ellipticity1_core = _stat(perband = false, group = :core),
    ellipticity1_core_b = _stat(perband = true, group = :core, stem = :ellipticity1_core),
    ellipticity2_core = _stat(perband = false, group = :core),
    ellipticity2_core_b = _stat(perband = true, group = :core, stem = :ellipticity2_core),
    compactness_aperture = _stat(perband = false, group = :aperture, err = true),
    compactness_aperture_b = _stat(perband = true, group = :aperture, err = true, stem = :compactness_aperture),
    ellipticity1_aperture = _stat(perband = false, group = :aperture, err = true),
    ellipticity1_aperture_b = _stat(perband = true, group = :aperture, err = true, stem = :ellipticity1_aperture),
    ellipticity2_aperture = _stat(perband = false, group = :aperture, err = true),
    ellipticity2_aperture_b = _stat(perband = true, group = :aperture, err = true, stem = :ellipticity2_aperture),
    ellipticity_sq_resid = _stat(perband = false, group = :aperture, err = true),
    ellipticity_sq_resid_b = _stat(perband = true, group = :aperture, err = true, stem = :ellipticity_sq_resid),
    # the bright stars' wing structure beyond the PSF's table (spikes.jl), from JointImage's `wings`
    spike_ratio = _stat(perband = false, group = :spike),
    # the background covariance (bkgcov.jl)
    bkg_struct = _stat(perband = true, needs = :background_covariance, default = true, group = :bkgcov),
    bkg_flag = _stat(perband = true, T = Int8, empty = Int8(-1), needs = :background_covariance, default = true, group = :bkgcov),
    bkg_err_ratio = _stat(perband = true, needs = :background_covariance, group = :bkgcov),
    bkg_shift = _stat(perband = true, needs = :background_covariance, group = :bkgcov),
    # forced photometry: a separate table, one row per (source, image), from the fit group's sums
    flux_forced = _stat(perband = false, group = :fit, table = true),
    # each image's own position step in the forced table (dy, dx and their errors), from the shift group's sums; implies
    # flux_forced (catalog_request)
    position_steps = _stat(perband = false, group = :shift, table = true),
)

_stem(k) = (s = _OPTIONAL_STATS[k].stem; s === nothing ? k : s)

"""
    catalog_request(columns, options::JointLoopOptions) -> Tuple

The optional statistics a run returns, in catalog order: those `columns` names (Symbols or strings) and those its
options turn on by default.  An unknown name, or one whose option is off, throws.  `:position_steps` adds columns to
the forced table, so it brings `:flux_forced` with it.
"""
function catalog_request(columns, o::JointLoopOptions)
    names = Symbol[Symbol(c) for c in columns]
    :position_steps in names && push!(names, :flux_forced)
    avail = keys(_OPTIONAL_STATS)
    bad = setdiff(names, avail)
    isempty(bad) || throw(ArgumentError("unknown columns $(join(bad, ", ")); available: $(join(avail, ", "))"))
    on(opt) = opt === nothing || getfield(o, opt)
    for c in names
        opt = _OPTIONAL_STATS[c].needs
        on(opt) || throw(ArgumentError("column $c needs options.$opt = true"))
    end
    return Tuple(k for k in avail if k in names || (_OPTIONAL_STATS[k].default && on(_OPTIONAL_STATS[k].needs)))
end

"The catalog's columns for `bands` and the optional statistics `request`, in order: `(; name, T, empty)`."
function _catalog_schema(bands, request)
    pb(q, T, empty) = [(; name = Symbol(q, :_, b), T, empty) for b in bands]
    col(name, T, empty) = [(; name, T, empty)]
    cols = vcat(col(:source_id, Int32, Int32(0)), col(:u, Float64, NaN), col(:v, Float64, NaN), col(:ra, Float64, NaN), col(:dec, Float64, NaN), col(:u_err, Float64, NaN),
                col(:v_err, Float64, NaN), col(:uv_cov, Float64, NaN), col(:ra_err, Float64, NaN), col(:dec_err, Float64, NaN),
                col(:radec_cov, Float64, NaN), pb(:flux, Float64, NaN), pb(:flux_err, Float64, NaN),
                col(:significance, Float64, NaN), pb(:significance, Float64, NaN), col(:nimg, Int32, Int32(0)), col(:pass_number, Int, 0))
    for k in request
        s = _OPTIONAL_STATS[k]; s.table && continue
        m = _stem(k)
        append!(cols, s.perband ? pb(m, s.T, s.empty) : col(m, s.T, s.empty))
        s.err && append!(cols, s.perband ? pb(Symbol(m, :_err), s.T, s.empty) : col(Symbol(m, :_err), s.T, s.empty))
    end
    return cols
end

# The catalog's columns must be distinct: bands b and err_b would both give a flux_err_b column, and a band named like
# a statistic's suffix could give another.
function _check_bands(bands, request = ())
    for b in bands
        Symbol(:err_, b) in bands && throw(ArgumentError("bands $b and err_$b give the same catalog column flux_err_$b"))
    end
    names = [c.name for c in _catalog_schema(bands, request)]
    dup = unique(filter(n -> count(==(n), names) > 1, names))
    isempty(dup) || throw(ArgumentError("the bands $(join(bands, ", ")) give the catalog columns $(join(dup, ", ")) twice"))
    return nothing
end

# The :epoch statistic weighs each image's epoch, so every image needs one.
function _check_epochs(images, request)
    :epoch in request || return nothing
    none = findall(im -> isnan(im.epoch), images)
    isempty(none) || throw(ArgumentError("columns :epoch needs every image's epoch (JointImage's `epoch`); images $(join(none, ", ")) have none"))
    return nothing
end

"""
The catalog: the core columns from the fit's values, then each requested statistic's (`stats[k]`, an `N x B` matrix
for a per-band statistic, else a vector, and its error `stats[Symbol(k, :_err)]` when it has one), in schema order.
A statistic absent from `stats` gets its empty value.
"""
function _build_catalog(bands, request, core::NamedTuple, stats)
    N = length(first(core)); B = length(bands)
    perband(q, M) = NamedTuple{Tuple(Symbol(q, :_, b) for b in bands)}(Tuple(M[:, k] for k in eachindex(bands)))
    get_(k, s) = get(() -> s.perband ? fill(s.empty, N, B) : fill(s.empty, N), stats, k)
    extra = map(collect(k for k in request if !_OPTIONAL_STATS[k].table)) do k
        s = _OPTIONAL_STATS[k]; m = _stem(k)
        one(q, M) = s.perband ? perband(q, M) : NamedTuple{(q,)}((M,))
        s.err ? merge(one(m, get_(k, s)), one(Symbol(m, :_err), get_(Symbol(k, :_err), s))) : one(m, get_(k, s))
    end
    return StructArray(merge(core, extra...))
end
