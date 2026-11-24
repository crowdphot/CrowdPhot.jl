"""
    CrowdPhot.GenericFITS

The generic FITS loader: FITS images without instrument-specific calibration, read by the header keywords and
options the caller gives.  Like every loader module, it provides `load_metadata` (and, planned, `recognizes` and
`load_image`), which are not exported: call them qualified, `GenericFITS.load_metadata`.
"""
module GenericFITS

import FITSIO
import GWCS
using ..CrowdPhot.Sky: sky_map

"""
    load_metadata(path; science = nothing) -> (; ny, nx, to_sky)

The metadata of a FITS image, without reading its pixels: the size of its science HDU and the map of that HDU's FITS
WCS, `to_sky(y, x) -> (ra, dec)` (1-based pixels, degrees).  `science` is the HDU (a 1-based number or an `EXTNAME`);
by default, the first HDU holding a 2-dimensional image.
"""
function load_metadata(path::AbstractString; science::Union{Nothing, Integer, AbstractString} = nothing)
    FITSIO.FITS(path) do f
        return _metadata(_science_hdu(f, science, path), path)
    end
end

# The image's metadata from its open science HDU, without its pixels: the one parser the loader's functions share.
function _metadata(hdu, path)
    nx, ny = size(hdu)                  # FITS axis 1 is the column
    return (; ny, nx, to_sky = sky_map(GWCS.parse_fits_wcs(hdu), path))
end

# The science HDU of an open FITS file: `science` (a 1-based number or an `EXTNAME`), or the first 2-dimensional image.
function _science_hdu(f, science, path)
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
    return hdu
end

_is_image(h) = h isa FITSIO.ImageHDU && ndims(h) == 2 && all(>(0), size(h))

@static if VERSION >= v"1.11.0-DEV.469"
    eval(Expr(:public, :load_metadata))
end

end # module GenericFITS
