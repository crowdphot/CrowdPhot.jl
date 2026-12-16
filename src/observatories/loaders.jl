# Choosing an image's loader (docs/src/cli/loaders/index.md): every loader module provides
# `recognizes`, `load_metadata` and `load_image`; these call the one a file needs.

# The loaders, in the order `image_loader` asks them: particular instruments first, the generic FITS loader last.
const LOADERS = (roman = Roman, wfc3ir = WFC3IR, generic_fits = GenericFITS)

"""
    image_loader(path) -> Symbol

The loader that reads the file `path`, by its content: the first of `$(join(repr.(keys(LOADERS)), ", "))` whose
module's `recognizes(path)` is true, with the generic FITS loader asked last, since it reads any FITS image.  A file
no loader recognizes is an error naming it.
"""
function image_loader(path::AbstractString)
    Roman.is_mast(path) && return :roman            # MAST streams Roman's files only (roman/mast.jl)
    isfile(path) || throw(ArgumentError("$path: no such file"))
    for (name, m) in pairs(LOADERS)
        m.recognizes(path) && return name
    end
    throw(ArgumentError("$path: no loader recognizes it (it is neither a Roman ASDF file nor a FITS file)"))
end

"""
    load_metadata(path; loader = :auto, roman = (;), wfc3ir = (;), generic_fits = (;)) -> NamedTuple

The image's metadata, without its pixels, from its loader module's `load_metadata` (`Roman.load_metadata`, say).
`loader` is `:auto` (the file's loader by its content, [`image_loader`](@ref)) or a
loader's name; each loader's options are its own keyword argument, given to its `load_metadata` when it reads the
file (the generic FITS loader's `science`, say).
"""
load_metadata(path::AbstractString; loader::Symbol = :auto, roman = (;), wfc3ir = (;), generic_fits = (;)) =
    _call_loader(:load_metadata, path, loader, (; roman, wfc3ir, generic_fits))

"""
    load_image(path; loader = :auto, roman = (;), wfc3ir = (;), generic_fits = (;)) -> NamedTuple

The image: its metadata and its pixels, from its loader module's `load_image` (`Roman.load_image`, say),
the loader chosen and given its options as by [`load_metadata`](@ref).
"""
load_image(path::AbstractString; loader::Symbol = :auto, roman = (;), wfc3ir = (;), generic_fits = (;)) =
    _call_loader(:load_image, path, loader, (; roman, wfc3ir, generic_fits))

# Call function `f` of the loader `loader` chooses (`:auto`: by the file's content) with that loader's options.
function _call_loader(f::Symbol, path, loader, options)
    name = loader === :auto ? image_loader(path) : loader
    haskey(LOADERS, name) || throw(ArgumentError("loader must be :auto or one of $(join(repr.(keys(LOADERS)), ", ")), not $(repr(loader))"))
    Roman.is_mast(path) && name !== :roman && throw(ArgumentError("$path is streamed from MAST, which only the Roman loader reads, not $(repr(name))"))
    return getfield(LOADERS[name], f)(path; options[name]...)
end

"""
    calibrate_psf(psf, img; loader) -> (; psf, calibration)

`psf` normalized so that a flux fitted with it on the image `img` (a loader's `load_image` result) is the star's total
flux, by the calibration of the loader `loader` (a name, as [`image_loader`](@ref) gives it): its module's
`calibrate_psf(psf, img)` (`WFC3IR.calibrate_psf`, say), with `calibration` recording what it did.  A loader without
one (the generic FITS loader's fluxes are the PSF's) returns `psf` as it is, and `calibration =
nothing`.  Every fitting stage calls it on the PSF it starts from.
"""
function calibrate_psf(psf, img; loader::Symbol)
    haskey(LOADERS, loader) || throw(ArgumentError("loader must be one of $(join(repr.(keys(LOADERS)), ", ")), not $(repr(loader))"))
    m = LOADERS[loader]
    isdefined(m, :calibrate_psf) || return (; psf, calibration = nothing)
    return m.calibrate_psf(psf, img)
end
