# The catalog's columns: the core every catalog has, then the optional statistics.  `columns` (fit_joint_multipass,
# plan_tiles, fit_joint_tiled, fit_joint_region) adds statistics by name, beyond those an option turns on by
# default; a per-band statistic gives one column per band, and a statistic with an error also gives the error.  One
# schema serves the fit, the tiles and their merge, so a column is declared once.

# The optional statistics, in catalog order: per band or not, element type, the value where a tile lacks the band,
# the option a statistic needs, and whether that option turns it on by default.
const _OPTIONAL_STATS = (
    bkg_struct = (; perband = true, T = Float32, empty = NaN32, needs = :background_covariance, default = true),
    bkg_flag = (; perband = true, T = Int8, empty = Int8(-1), needs = :background_covariance, default = true),
    bkg_err_ratio = (; perband = true, T = Float32, empty = NaN32, needs = :background_covariance, default = false),
    bkg_shift = (; perband = true, T = Float32, empty = NaN32, needs = :background_covariance, default = false),
)

"""
The optional statistics a run returns, in catalog order: those `columns` names (Symbols or strings) and those its
options turn on by default.  An unknown name, or one whose option is off, throws.
"""
function _catalog_request(columns, o::JointLoopOptions)
    names = Symbol[Symbol(c) for c in columns]
    avail = keys(_OPTIONAL_STATS)
    bad = setdiff(names, avail)
    isempty(bad) || throw(ArgumentError("unknown columns $(join(bad, ", ")); available: $(join(avail, ", "))"))
    for c in names
        opt = _OPTIONAL_STATS[c].needs
        getfield(o, opt) || throw(ArgumentError("column $c needs options.$opt = true"))
    end
    return Tuple(k for k in avail if k in names || (_OPTIONAL_STATS[k].default && getfield(o, _OPTIONAL_STATS[k].needs)))
end

"The catalog's columns for `bands` and the optional statistics `request`, in order: `(; name, T, empty)`."
function _catalog_schema(bands, request)
    pb(q, T, empty) = [(; name = Symbol(q, :_, b), T, empty) for b in bands]
    col(name, T, empty) = [(; name, T, empty)]
    cols = vcat(col(:u, Float64, NaN), col(:v, Float64, NaN), col(:ra, Float64, NaN), col(:dec, Float64, NaN), col(:u_err, Float64, NaN),
                col(:v_err, Float64, NaN), col(:uv_cov, Float64, NaN), pb(:flux, Float64, NaN), pb(:flux_err, Float64, NaN),
                col(:significance, Float64, NaN), pb(:significance, Float64, NaN), col(:nimg, Int32, Int32(0)), col(:pass_number, Int, 0))
    for k in request
        s = _OPTIONAL_STATS[k]
        append!(cols, s.perband ? pb(k, s.T, s.empty) : col(k, s.T, s.empty))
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

"""
The catalog: the core columns from the fit's values, then each requested statistic's (`stats[k]`, an `N x B` matrix
for a per-band statistic, else a vector), in schema order.
"""
function _build_catalog(bands, request, core::NamedTuple, stats)
    perband(q, M) = NamedTuple{Tuple(Symbol(q, :_, b) for b in bands)}(Tuple(M[:, k] for k in eachindex(bands)))
    extra = map(collect(request)) do k
        _OPTIONAL_STATS[k].perband ? perband(k, stats[k]) : NamedTuple{(k,)}((stats[k],))
    end
    return StructArray(merge(core, extra...))
end
