"""
    CrowdPhot.GenericFITS

The generic FITS loader: FITS images without instrument-specific calibration, read by the header keywords and
options the caller gives.  Like every loader module, it provides `recognizes` and `load_metadata` (and, planned,
`load_image`), which are not exported: call them qualified, `GenericFITS.load_metadata`.
"""
module GenericFITS

import FITSIO
import GWCS
using ..CrowdPhot.Sky: sky_map

"""
    recognizes(path) -> Bool

Whether `path` is a FITS file: one that begins with the FITS signature, `SIMPLE  =` (a tile-compressed file, such as
`.fits.fz`, among them), or a gzip-compressed FITS file, which begins with gzip's signature and whose name ends in
`.fits.gz`, `.fit.gz` or `.fts.gz`.  CFITSIO reads both kinds of compression; it decompresses a gzip file whole on
opening it, so tile compression is the faster of the two.  This loader reads any FITS image, so loaders for particular
instruments are asked first.
"""
function recognizes(path::AbstractString)
    isfile(path) || return false
    head = open(io -> read(io, 9), path)
    String(copy(head)) == "SIMPLE  =" && return true
    return length(head) >= 2 && head[1] == 0x1f && head[2] == 0x8b && occursin(r"\.(fits|fit|fts)\.gz$"i, path)
end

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
    eval(Expr(:public, :recognizes, :load_metadata))
end

end # module GenericFITS
