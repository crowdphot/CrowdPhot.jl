module CrowdPhotFITSIOExt

using CrowdPhot.Joint: TanGrid, fits_wcs
import CrowdPhot.Sky
import FITSIO
import GWCS

"""
    FITSIO.FITSHeader(g::TanGrid)

A header holding [`fits_wcs`](@ref)`(g)`, for a matrix `A` on `g` written as `permutedims(A)`;
`write(f, A, g)` writes both.
"""
function FITSIO.FITSHeader(g::TanGrid)
    cards = fits_wcs(g)
    return FITSIO.FITSHeader(String[c[1] for c in cards], Any[c[2] for c in cards], String[c[3] for c in cards])
end

"""
    write(f::FITSIO.FITS, A::AbstractMatrix{<:Real}, g::TanGrid; name, ver)

Write `A`, a matrix on `g` in CrowdPhot's `(row, col)` layout, as an image HDU in the usual FITS
layout (axis 1 the column, north up and east left in a viewer) with `g`'s WCS:
`permutedims(A)` with header `FITSHeader(g)`.  `permutedims(read(f[name]))` reads it back.  The
size check cannot catch an already transposed `A` on a square grid.
"""
function Base.write(f::FITSIO.FITS, A::AbstractMatrix{<:Real}, g::TanGrid; kwargs...)
    size(A) == (g.ny, g.nx) || throw(DimensionMismatch("a $(size(A, 1)) x $(size(A, 2)) matrix is not on a $(g.ny) x $(g.nx) TanGrid"))
    return write(f, permutedims(A); header = FITSIO.FITSHeader(g), kwargs...)
end

_is_image(h) = h isa FITSIO.ImageHDU && ndims(h) == 2 && all(>(0), size(h))

function Sky.load_fits_footprint(path::AbstractString; science::Union{Nothing, Integer, AbstractString} = nothing)
    FITSIO.FITS(path) do f
        hdu = if science === nothing
            i = findfirst(k -> _is_image(f[k]), 1:length(f))
            i === nothing && throw(ArgumentError("$path has no HDU holding a 2-dimensional image"))
            f[i]
        elseif science isa Integer
            1 <= science <= length(f) || throw(ArgumentError("$path has HDUs 1 to $(length(f)), not $science"))
            f[science]
        else
            haskey(f, science) || throw(ArgumentError("$path has no HDU named $(repr(science))"))
            f[science]
        end
        _is_image(hdu) || throw(ArgumentError("$path: HDU $(repr(something(science, 1))) holds no 2-dimensional image"))
        nx, ny = size(hdu)                  # FITS axis 1 is the column
        to_sky = Sky.sky_map(GWCS.parse_fits_wcs(hdu), path)
        return (; ny, nx, to_sky)
    end
end

end # module
