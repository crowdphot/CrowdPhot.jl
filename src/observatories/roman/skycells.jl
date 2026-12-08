# The Roman skymap: the sky tessellation the archive's L3 mosaics are stored on (Roman data handbook,
# https://roman-docs.stsci.edu/data-handbook/wfi-data-levels-and-products/skymap-tessellation; romancal
# `romancal/skycell/skymap.py`).  It is the CRDS SKYCELLS reference `roman_wfi_skycells_0002.asdf` (1.3 GB): a table
# of 4058 projection regions and one of 8,045,034 skycells.  The region table is bundled
# (`data/roman_wfi_skycells_0002_projection_regions.bin`, the bytes of the file's block 0) and every skycell is
# rebuilt from it by the rules below; test/observatories/skycells_tests.jl checks every cell against the file.
# The file has `meta.vparity = -1`: pixel x increases to the west, as on the sky and in CrowdPhot's TanGrid.  Its
# predecessor, `roman_wfi_skycells_0001.asdf`, had the same regions and cells with x to the east (vparity +1), other
# names and another row order (romancal PR #2469: its xAAyBB is x(100-BB)yAA here); CRDS selects 0002 for every date.

"The CRDS SKYCELLS reference whose skymap these rules rebuild."
const SKYCELLS_REFERENCE = "roman_wfi_skycells_0002.asdf"

"Arcsec per skycell pixel, skycell side and border (px): the SKYCELLS reference's `meta.pixel_scale`, `nxy_skycell`, `skycell_border_pixels`."
const SKYCELL_SCALE = 0.055
const SKYCELL_NXY = 5000
const SKYCELL_BORDER = 100
"Skycell spacing (px): neighbors overlap by twice the border, so each one's core is `SKYCELL_STEP` px square."
const SKYCELL_STEP = SKYCELL_NXY - 2 * SKYCELL_BORDER

"""
    ProjectionRegion

One row of the Roman skymap's projection-region table: a gnomonic projection about
`(ra_tangent, dec_tangent)` (deg) onto an `nx x ny` grid of `SKYCELL_SCALE` arcsec pixels, with the tangent
point at 0-based pixel `(x_tangent, y_tangent)`, `+x` west and `+y` north (`orientat` is 0 for every region).
A point belongs to the region whose bounds hold it: RA in `[ra_min, ra_max)` (wrapping through 0) and Dec in
`[dec_min, dec_max)`, the north cap including the pole.  `index` and the skycell range
`skycell_start:skycell_end - 1` are 0-based, as in the reference file.
"""
struct ProjectionRegion
    index::Int32
    ra_tangent::Float64
    dec_tangent::Float64
    ra_min::Float64
    ra_max::Float64
    dec_min::Float64
    dec_max::Float64
    orientat::Float32
    x_tangent::Float64
    y_tangent::Float64
    nx::Int32
    ny::Int32
    skycell_start::Int32
    skycell_end::Int32
end

const _REGION_TABLE = joinpath(dirname(dirname(dirname(@__DIR__))), "data", "roman_wfi_skycells_0002_projection_regions.bin")
const _REGION_RECORD = 88   # bytes per row: the reference file's packed little-endian layout

# The table's rows, from the bytes of the reference file's block 0.
function _read_regions(bytes::AbstractVector{UInt8})
    length(bytes) % _REGION_RECORD == 0 || throw(ArgumentError("projection-region table of $(length(bytes)) bytes is not whole $(_REGION_RECORD)-byte rows"))
    field(T, o) = ltoh(reinterpret(T, bytes[(o + 1):(o + sizeof(T))])[1])
    return map(0:(length(bytes) ÷ _REGION_RECORD - 1)) do k
        o = k * _REGION_RECORD
        ProjectionRegion(field(Int32, o), field(Float64, o + 4), field(Float64, o + 12), field(Float64, o + 20), field(Float64, o + 28),
                         field(Float64, o + 36), field(Float64, o + 44), field(Float32, o + 52), field(Float64, o + 56), field(Float64, o + 64),
                         field(Int32, o + 72), field(Int32, o + 76), field(Int32, o + 80), field(Int32, o + 84))
    end
end

include_dependency(_REGION_TABLE)
const PROJECTION_REGIONS = _read_regions(read(_REGION_TABLE))

"The Roman skymap's 4058 projection regions ([`ProjectionRegion`](@ref)), in the reference file's order (`index` 0 first)."
projection_regions() = PROJECTION_REGIONS

_is_polar(r::ProjectionRegion) = r.dec_max == 90 || r.dec_min == -90

# romancal's `_ra_in_range` and `ProjectionRegion.contains_radec`.
function _in_region(r::ProjectionRegion, ra, dec)
    a = mod(ra, 360); lo = mod(r.ra_min, 360); hi = mod(r.ra_max, 360)
    inra = lo == hi || (lo < hi ? lo <= a < hi : (a >= lo) | (a < hi))
    return inra & (dec >= r.dec_min) & ((dec < r.dec_max) | (r.dec_max == 90))
end

"""
    projection_region(ra, dec) -> ProjectionRegion

The projection region whose bounds hold `(ra, dec)` (deg); every point is in exactly one.
"""
function projection_region(ra, dec)
    i = findfirst(r -> _in_region(r, ra, dec), PROJECTION_REGIONS)
    i === nothing && throw(ArgumentError("no projection region holds ($ra, $dec)"))
    return PROJECTION_REGIONS[i]
end

"""
    region_to_world(r::ProjectionRegion, x, y) -> (ra, dec)

`(ra, dec)` (deg, RA in `[0, 360)`) of 0-based pixel `(x, y)` of region `r`'s grid: romancal's skycell WCS (TAN about
the tangent point, `SKYCELL_SCALE` arcsec pixels, vparity -1), so `+x` is west and `+y` north.  This is CrowdPhot's
`TanGrid`: row `y` and column `x` of a `TanGrid` with the tangent point at `(y_tangent, x_tangent)`.
"""
region_to_world(r::ProjectionRegion, x, y) = grid_to_world(_region_grid(r), y, x)

_region_grid(r::ProjectionRegion) = TanGrid(r.ra_tangent, r.dec_tangent, SKYCELL_SCALE, r.ny, r.nx, r.y_tangent, r.x_tangent)

# Skycell name: the tangent point's rounded RA and Dec, then the cell's lattice position from the center cell, `x` along
# the region's x (west) and `y` along its y (north), both offset by 50.
function _skycell_name(r::ProjectionRegion, i, j)
    ra = mod(Int(round(r.ra_tangent)), 360); dec = Int(round(r.dec_tangent))
    return string(lpad(ra, 3, '0'), dec >= 0 ? 'p' : 'm', lpad(abs(dec), 2, '0'), 'x', lpad(50 + i, 2, '0'), 'y', lpad(50 + j, 2, '0'))
end

# Region pixel of skycell (i, j)'s pixel 0: cell (0, 0) is centered on the tangent point.
_cell_origin(r::ProjectionRegion, i, j) = (r.x_tangent - (SKYCELL_NXY - 1) / 2 + SKYCELL_STEP * i, r.y_tangent - (SKYCELL_NXY - 1) / 2 + SKYCELL_STEP * j)

# Whether skycell (i, j) exists: a corner of its core lies inside the region's bounds.
function _has_cell(r::ProjectionRegion, i, j)
    x0, y0 = _cell_origin(r, i, j)
    lo = SKYCELL_BORDER - 0.5; hi = SKYCELL_NXY - SKYCELL_BORDER - 0.5
    return any(((a, b),) -> _in_region(r, region_to_world(r, x0 + a, y0 + b)...), ((lo, lo), (hi, lo), (hi, hi), (lo, hi)))
end

"""
    skycells(r::ProjectionRegion) -> StructArray

Every skycell of region `r`, in the reference file's order and with its columns, rebuilt from the region alone:
- the cells lie on a lattice of `SKYCELL_STEP` px with cell `(i, j) = (0, 0)` centered on the tangent point (`i`
  along the region's x, west, `j` along its y, north), each `SKYCELL_NXY` px square, so neighbors overlap by
  `2 SKYCELL_BORDER`;
- a cell exists if a corner of its core (cell pixels `SKYCELL_BORDER` to `SKYCELL_NXY - SKYCELL_BORDER - 1`) lies in
  the region's bounds;
- cells are ordered by `i`, then `j` (by name).

Columns: `name` (e.g. `270m27x71y50`), `i`, `j`, `ra_center`, `dec_center` (cell pixel `(2499.5, 2499.5)`), `orientat`,
`x_tangent`, `y_tangent` (the tangent point in the cell's 0-based pixels), and the corners `ra_corn1, dec_corn1`, ...,
`ra_corn4, dec_corn4` at cell pixels `(-0.5, -0.5)`, `(4999.5, -0.5)`, `(4999.5, 4999.5)`, `(-0.5, 4999.5)` (south-east,
south-west, north-west, north-east).
`orientat` is the reference's: `ra_tangent - ra_center` (deg, `Float32`), wrapped to `(-180, 180]` except in the
polar caps.  It is the cell center's RA offset from the tangent meridian, not the angle of local north.
"""
function skycells(r::ProjectionRegion)
    n = cld(max(r.nx, r.ny), 2 * SKYCELL_STEP) + 2
    ij = [(i, j) for i in -n:n for j in -n:n if _has_cell(r, i, j)]
    any(((i, j),) -> max(abs(i), abs(j)) == n, ij) && error("region $(r.index): a skycell on the edge of the $(2n + 1)-cell search box")
    c = (SKYCELL_NXY - 1) / 2
    rows = map(ij) do (i, j)
        x0, y0 = _cell_origin(r, i, j)
        ra, dec = region_to_world(r, x0 + c, y0 + c)
        orientat = Float32(_is_polar(r) ? r.ra_tangent - ra : rem(r.ra_tangent - ra, 360, RoundNearest))
        k = map(((a, b),) -> region_to_world(r, x0 + a, y0 + b), ((-0.5, -0.5), (SKYCELL_NXY - 0.5, -0.5), (SKYCELL_NXY - 0.5, SKYCELL_NXY - 0.5), (-0.5, SKYCELL_NXY - 0.5)))
        (; name = _skycell_name(r, i, j), i, j, ra_center = ra, dec_center = dec, orientat, x_tangent = c - SKYCELL_STEP * i, y_tangent = c - SKYCELL_STEP * j,
         ra_corn1 = k[1][1], dec_corn1 = k[1][2], ra_corn2 = k[2][1], dec_corn2 = k[2][2], ra_corn3 = k[3][1], dec_corn3 = k[3][2],
         ra_corn4 = k[4][1], dec_corn4 = k[4][2])
    end
    return StructArray(rows)
end

"Arcsec on the sky of a skycell's core side: `SKYCELL_STEP` pixels of `SKYCELL_SCALE`."
const SKYCELL_CORE = SKYCELL_STEP * SKYCELL_SCALE

"""
    region_name(r::ProjectionRegion) -> String

The region's name, its tangent point's rounded RA and Dec as its skycells' names begin (`270m27`).  The names of the
4058 regions are unique.
"""
region_name(r::ProjectionRegion) = first(_skycell_name(r, 0, 0), 6)

"""
    skycell_name(r::ProjectionRegion, i, j) -> String

The name of skycell `(i, j)` of region `r` (`270m27x71y50`), as [`skycells`](@ref) names it: `x` is `50 + i` (cells west of
the tangent point) and `y` is `50 + j` (cells north).
"""
skycell_name(r::ProjectionRegion, i::Integer, j::Integer) = _skycell_name(r, i, j)

"""
    parse_skycell(name) -> (region, i, j)

The region and lattice position of the skycell named `name` (`270m27x71y50`), the inverse of [`skycell_name`](@ref).
Throws if no region has the name's prefix or the region has no such skycell.
"""
function parse_skycell(name::AbstractString)
    m = match(r"^(\d{3}[pm]\d{2})x(\d{2})y(\d{2})$", name)
    m === nothing && throw(ArgumentError("$(repr(name)) is not a skycell name (e.g. 270m27x71y50)"))
    k = findfirst(r -> region_name(r) == m[1], PROJECTION_REGIONS)
    k === nothing && throw(ArgumentError("skycell $name: no projection region is named $(m[1])"))
    r = PROJECTION_REGIONS[k]; i = parse(Int, m[2]) - 50; j = parse(Int, m[3]) - 50
    _has_cell(r, i, j) || throw(ArgumentError("region $(m[1]) has no skycell $name"))
    return r, i, j
end

"""
    skycell_at(ra, dec; hint = nothing) -> (region, i, j)

The skycell whose core holds `(ra, dec)` (deg): in the projection region whose bounds hold the point
([`projection_region`](@ref)), the cell of the region's lattice whose core holds it.  Near a region's edge at high
declination, that core can meet the region with none of its corners inside, and the skymap has no such cell; the point is
then in the core of a neighboring region's cell, which is returned (of the neighbors with one, the one whose tangent point
is nearest).  `hint`, a region, is tried first, which saves the search over all regions for nearby points.
"""
function skycell_at(ra, dec; hint::Union{Nothing, ProjectionRegion} = nothing)
    r = hint !== nothing && _in_region(hint, ra, dec) ? hint : projection_region(ra, dec)
    i, j = _cell_index(r, ra, dec)
    _has_cell(r, i, j) && return r, i, j
    best = nothing; cbest = cosd(5.0)          # neighbors' tangent points are within about 3 deg
    for q in PROJECTION_REGIONS
        c = sind(dec) * sind(q.dec_tangent) + cosd(dec) * cosd(q.dec_tangent) * cosd(ra - q.ra_tangent)
        (q === r || c <= cbest) && continue
        iq, jq = _cell_index(q, ra, dec)
        _has_cell(q, iq, jq) && ((best, cbest) = ((q, iq, jq), c))
    end
    best === nothing && throw(ArgumentError("no skycell's core holds ($ra, $dec)"))
    return best
end

# The cell of region `r`'s lattice whose core holds `(ra, dec)`: cell i's core spans x_tangent + SKYCELL_STEP i ±
# SKYCELL_STEP / 2 (region pixels), as j's along y.
function _cell_index(r::ProjectionRegion, ra, dec)
    y, x = world_to_grid(_region_grid(r), ra, dec)
    return floor(Int, (x - r.x_tangent) / SKYCELL_STEP + 0.5), floor(Int, (y - r.y_tangent) / SKYCELL_STEP + 0.5)
end

# Half the side, in cells, of a box of the region's lattice holding every one of its skycells (`skycells`' search box).
_lattice_half(r::ProjectionRegion) = cld(max(r.nx, r.ny), 2 * SKYCELL_STEP) + 2

"""
    skycell_frame(r::ProjectionRegion, k) -> TanGrid

Region `r`'s frame at `k` pixels per skycell core (`SKYCELL_CORE / k` arcsec per pixel): a north-up `TanGrid` about the
region's tangent point on which every skycell's core is a `k x k` block of whole pixels ([`skycell_core`](@ref)), so
that tiles of neighboring cells stitch exactly.  It covers a box of the region's lattice holding all its skycells, so it
depends on the region and `k` alone.
"""
function skycell_frame(r::ProjectionRegion, k::Integer)
    k > 0 || throw(ArgumentError("pixels per core must be positive, got $k"))
    n = _lattice_half(r); m = (2n + 1) * k
    # cell j's rows are (j + n) k + 1 to (j + n + 1) k, north up; cell i's columns (i + n) k + 1 to (i + n + 1) k, west right
    c = (n + 0.5) * k + 0.5
    return TanGrid(r.ra_tangent, r.dec_tangent, SKYCELL_CORE / k, m, m, c, c)
end

"""
    skycell_core(r::ProjectionRegion, k, i, j) -> (rows, cols)

Skycell `(i, j)`'s core on [`skycell_frame`](@ref)`(r, k)`.
"""
function skycell_core(r::ProjectionRegion, k::Integer, i::Integer, j::Integer)
    n = _lattice_half(r)
    (abs(i) <= n && abs(j) <= n) || throw(ArgumentError("($i, $j) is outside region $(region_name(r))'s lattice"))
    return ((j + n) * k + 1):((j + n + 1) * k), ((i + n) * k + 1):((i + n + 1) * k)
end
