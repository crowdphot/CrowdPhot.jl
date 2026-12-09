"""
    TanGrid(ra0, dec0, scale, ny, nx[, cy, cx])

A gnomonic (TAN) projection about the tangent point `(ra0, dec0)` (degrees) with a uniform
pixel grid of `scale` arcsec per pixel, north up and east left; `(row, col)` are 1-based and
`(cy, cx)` is the grid position of the tangent point (default: the grid center).

Joint-fit source positions live on one of these (the *fit frame*); the joint detector
samples a finer one with the same tangent point.  A Roman skycell (`roman_wfi_skycells_0002`) has the same
handedness, `+x` west (see `Roman.region_to_world`).
"""
struct TanGrid
    ra0::Float64
    dec0::Float64
    scale::Float64
    ny::Int
    nx::Int
    cy::Float64
    cx::Float64
end
TanGrid(ra0, dec0, scale, ny, nx) = TanGrid(ra0, dec0, scale, ny, nx, (ny + 1) / 2, (nx + 1) / 2)

const ARCSEC_PER_RAD = 180 * 3600 / π

"`(row, col)` of `(ra, dec)` (degrees) on grid `g`."
function world_to_grid(g::TanGrid, ra, dec)
    α = deg2rad(ra - g.ra0); δ = deg2rad(dec); δ0 = deg2rad(g.dec0)
    sδ, cδ = sincos(δ); sδ0, cδ0 = sincos(δ0); sα, cα = sincos(α)
    cosc = sδ0 * sδ + cδ0 * cδ * cα
    # TAN diverges 90 deg from the tangent point and mirrors beyond it
    cosc > 0 || throw(ArgumentError("($ra, $dec) is at least 90 deg from the TanGrid tangent point ($(g.ra0), $(g.dec0)); the projection is undefined there"))
    ξ = cδ * sα / cosc
    η = (cδ0 * sδ - sδ0 * cδ * cα) / cosc
    return (g.cy + η * ARCSEC_PER_RAD / g.scale, g.cx - ξ * ARCSEC_PER_RAD / g.scale)
end

"`(ra, dec)` (degrees) of grid position `(row, col)`."
function grid_to_world(g::TanGrid, row, col)
    η = (row - g.cy) * g.scale / ARCSEC_PER_RAD; ξ = -(col - g.cx) * g.scale / ARCSEC_PER_RAD
    ξ == 0 && η == 0 && return (g.ra0, g.dec0)
    sδ0, cδ0 = sincos(deg2rad(g.dec0))
    d = cδ0 - η * sδ0
    # Dec by atan2, not asin: asin loses precision near ±90 deg (3 mas within 1e-4" of a pole), atan2 doesn't
    return (mod(g.ra0 + rad2deg(atan(ξ, d)), 360.0), rad2deg(atan(sδ0 + η * cδ0, hypot(ξ, d))))
end

# The local Jacobian (cos δ ∂α, ∂δ)/∂(row, col) of `grid_to_world` at `(row, col)`, in degrees per pixel (an angle on
# the sky in α, Gaia's convention, not the derivative of the product α cos δ): the tangent-plane derivatives of the TAN
# deprojection (ρ² = ξ² + d², and N² + ρ² = 1 + ξ² + η²) times the grid's scale.
function _sky_jacobian(g::TanGrid, row, col)
    s = g.scale / ARCSEC_PER_RAD
    η = (row - g.cy) * s; ξ = -(col - g.cx) * s
    sδ0, cδ0 = sincos(deg2rad(g.dec0))
    d = cδ0 - η * sδ0; N = sδ0 + η * cδ0; ρ2 = ξ^2 + d^2; ρ = sqrt(ρ2); Q = 1 + ξ^2 + η^2
    cδ = ρ / sqrt(Q)                                    # cos δ at the point
    # ∂α/∂η = ξ sin δ0 / ρ², ∂α/∂ξ = d / ρ²; ∂δ/∂η = (ρ² cos δ0 + N d sin δ0) / (Q ρ), ∂δ/∂ξ = -N ξ / (Q ρ); ∂η/∂row = s, ∂ξ/∂col = -s
    return rad2deg(s) * SMatrix{2, 2}(cδ * ξ * sδ0 / ρ2, (ρ2 * cδ0 + N * d * sδ0) / (Q * ρ), -cδ * d / ρ2, N * ξ / (Q * ρ))
end

# A frame position's covariance carried to the sky: `(ra_err, dec_err, radec_cov)` in degrees (and degrees²), with
# `ra_err` cos δ times the error of α.  NaN in, NaN out.
function _sky_errors(g::TanGrid, row, col, σu, σv, cuv)
    J = _sky_jacobian(g, row, col)
    C = J * SMatrix{2, 2}(σu^2, cuv, cuv, σv^2) * J'
    return sqrt(C[1, 1]), sqrt(C[2, 2]), C[1, 2]
end

"""
    oversample(g::TanGrid, K) -> TanGrid

The grid `K` times finer than `g` with the same tangent point and sky coverage: position
`(u, v)` on `g` is `(K (u - g.cy) + cy', K (v - g.cx) + cx')` on the result.
"""
oversample(g::TanGrid, K::Integer) =
    TanGrid(g.ra0, g.dec0, g.scale / K, K * g.ny, K * g.nx, K * (g.cy - 0.5) + 0.5, K * (g.cx - 0.5) + 0.5)

"""
    fits_wcs(g::TanGrid) -> Vector{Tuple{String, Any, String}}

The FITS WCS keywords of `g`, as `(keyword, value, comment)` tuples, for a matrix on `g` written in the usual FITS
layout. In that layout, FITS axis 1 runs along `g`'s columns and axis 2 along its rows, so an image viewer shows north
up and east to the left. FITS libraries write a Julia array's first dimension as axis 1, so a matrix `A` on `g`, which
CrowdPhot stores in `(row, col)` order, is written as `permutedims(A)`. [`write_fits`](@ref) writes these keywords and
the permuted matrix together, and `permutedims(read(hdu))` reads such an image back in CrowdPhot's order. The
projection is exactly `g`'s gnomonic projection. The celestial frame is the one the images' `to_sky` returned; FITS
assumes ICRS when `RADESYS` is absent.
"""
function fits_wcs(g::TanGrid)
    s = g.scale / 3600
    return Tuple{String, Any, String}[
        ("WCSAXES", 2, "number of WCS axes"),
        ("CTYPE1", "RA---TAN", "gnomonic projection"),
        ("CTYPE2", "DEC--TAN", "gnomonic projection"),
        ("CRVAL1", g.ra0, "[deg] RA of the tangent point"),
        ("CRVAL2", g.dec0, "[deg] Dec of the tangent point"),
        ("CRPIX1", g.cx, "axis-1 (column) pixel of the tangent point"),
        ("CRPIX2", g.cy, "axis-2 (row) pixel of the tangent point"),
        ("CD1_1", -s, "[deg/px] RA-like coordinate along axis 1 (east is -col)"),
        ("CD1_2", 0.0, "[deg/px] RA-like coordinate along axis 2"),
        ("CD2_1", 0.0, "[deg/px] Dec-like coordinate along axis 1"),
        ("CD2_2", s, "[deg/px] Dec-like coordinate along axis 2 (north is +row)"),
        ("CUNIT1", "deg", "units of CRVAL1 and CD1_j"),
        ("CUNIT2", "deg", "units of CRVAL2 and CD2_j")]
end

"""
    write_fits(path, g::TanGrid, hdus; units = nothing) -> path

Write matrices on `g` to the FITS file `path`, replacing it if it exists. Each matrix is written as an image HDU
named by its key in `hdus`, in order, each with [`fits_wcs`](@ref)`(g)` in its header. The first entry in `hdus` is
written to the primary HDU. `units`, a dictionary of HDU names to unit strings (such as `"nJy/pixel"`), gives the HDUs
it names a `BUNIT`.

`hdus` is preferably a `NamedTuple`, such as `(; SCI = A, WHT = W)`. For names made at run time, it may instead be an
ordered collection of `name => A` pairs (a tuple, a vector or a generator), or a single pair. A vector literal of
pairs promotes its matrices to one element type, so an `Int` matrix in one would be written as `Float32`; a
`NamedTuple` or a tuple keeps each matrix's own type. A dictionary is an error, because its order is not the caller's.

Each `A` is stored in CrowdPhot's `(row, col)` order and is written in the usual FITS layout as `permutedims(A)`, in
its own element type (see [`fits_wcs`](@ref)), and `permutedims(read(f[name]))` reads it back. The size check cannot
catch an already transposed `A` on a square grid.
"""
function write_fits(path::AbstractString, g::TanGrid, hdus; units::Union{Nothing, AbstractDict} = nothing)
    items = _grid_arrays(path, g, hdus)
    units = _units(path, items, units)
    cards = fits_wcs(g)
    FITSIO.FITS(path, "w") do f
        for (name, A) in items
            c = haskey(units, name) ? [cards; ("BUNIT", units[name], "unit of the values")] : cards
            header = FITSIO.FITSHeader(String[x[1] for x in c], Any[x[2] for x in c], String[x[3] for x in c])
            write(f, permutedims(A); header, name)
        end
    end
    return path
end

# `units` as array names (strings, whatever the keys were given as) to unit strings, naming only arrays being written:
# a misspelled name would leave its array without a unit, silently.
function _units(path, items, units)
    u = units === nothing ? Dict{String, String}() : Dict{String, String}(String(k) => String(v) for (k, v) in units)
    extra = setdiff(keys(u), first.(items))
    isempty(extra) || throw(ArgumentError("units for $(join(repr.(sort!(collect(extra))), ", ")), which $path doesn't hold"))
    return u
end

# `name => matrix` pairs of `write_fits`' or `write_asdf`'s `hdus`, checked to be real matrices on `g`, in order.
function _grid_arrays(path, g::TanGrid, hdus)
    hdus isa AbstractDict && throw(ArgumentError("hdus is a dictionary, whose order cannot be guaranteed: pass a NamedTuple, or a tuple or vector of name => matrix pairs"))
    items = [String(k) => A for (k, A) in (hdus isa NamedTuple ? pairs(hdus) : hdus isa Pair ? (hdus,) : hdus)]
    isempty(items) && throw(ArgumentError("no arrays to write to $path"))
    for (name, A) in items
        A isa AbstractMatrix{<:Real} || throw(ArgumentError("HDU $(repr(name)): a matrix of real numbers, not a $(typeof(A))"))
        size(A) == (g.ny, g.nx) || throw(DimensionMismatch("HDU $(repr(name)): a $(size(A, 1)) x $(size(A, 2)) matrix is not on a $(g.ny) x $(g.nx) TanGrid"))
    end
    return items
end

# `g` as a GWCS pipeline, the gnomonic projection `fits_wcs` gives: 0-based pixel (x, y) = (col - 1, row - 1) through
# the CD matrix about the tangent point's pixel to the projection plane (degrees), then deprojected about (ra0, dec0).
function _gwcs(g::TanGrid)
    s = g.scale / 3600
    cd = SMatrix{2, 2}(-s, 0.0, 0.0, s)
    to_plane = GWCS.AffineTransform(cd, cd * SVector(1 - g.cx, 1 - g.cy))
    return GWCS.WCS(GWCS.Step(GWCS.Frame2D(name = "detector", unit = ("pixel", "pixel")), to_plane | GWCS.celestial_transform(GWCS.GnomonicProjection(), (g.ra0, g.dec0))),
                    GWCS.Step(GWCS.CelestialFrame{2}(name = "world")); pixel_shape = (g.nx, g.ny))
end

"""
    write_asdf(path, g::TanGrid, hdus; units = nothing) -> path

Write matrices on `g` to the ASDF file `path`, replacing it if it exists: each matrix at the top of the tree under its
key in `hdus`, and `g` as a GWCS object under `wcs`, the same projection [`fits_wcs`](@ref) gives. `hdus` and `units`
are as for [`write_fits`](@ref); the units are a table `units` beside the arrays, of array names to unit strings. An
array may not be named `wcs` or `units`. Each matrix is stored in its own element type, in the layout Python reads as `(row, col)`
(`data[row - 1, col - 1]`), and compressed with lz4, as Roman's files are; reading it in Python needs the `lz4`
package (`roman_datamodels` requires it). Compressed arrays are read whole, so a reader that takes many small
cutouts is faster with [`write_fits`](@ref)'s uncompressed files.
"""
function write_asdf(path::AbstractString, g::TanGrid, hdus; units::Union{Nothing, AbstractDict} = nothing)
    items = _grid_arrays(path, g, hdus)
    units = _units(path, items, units)
    # the tree's own keys: an array of either name would be overwritten
    clash = intersect(first.(items), ("wcs", "units"))
    isempty(clash) || throw(ArgumentError("arrays named $(join(repr.(clash), " and ")): write_asdf keeps the grid's WCS and the units under those names"))
    doc = Dict{String, Any}(name => ASDF.NDArrayWrapper(permutedims(A); compression = ASDF.C_Lz4) for (name, A) in items)
    doc["wcs"] = _gwcs(g)
    isempty(units) || (doc["units"] = Dict{String, Any}(units))
    ASDF.write_file(path, doc)
    return path
end
