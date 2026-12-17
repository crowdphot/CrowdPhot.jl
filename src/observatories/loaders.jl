# Choosing an image's loader (docs/src/cli/loaders/index.md): every loader module provides
# `recognizes`, `load_metadata` and `load_image`; these call the one a file needs.

# The loaders, in the order `image_loader` asks them: particular instruments first, the generic FITS loader last.
const LOADERS = (roman = Roman, wfc3ir = WFC3IR, generic_fits = GenericFITS)

"""
    image_loader(path) -> Symbol

The loader that reads the file `path`, by its content: the first of `$(join(repr.(keys(LOADERS)), ", "))` whose
module's `recognizes(path)` is true, with the generic FITS loader asked last, since it reads any FITS image.  A file
no loader recognizes is an error naming it.  A file streamed from MAST (`mast:<name>`) goes by its name instead
([`mast_loader`](@ref)).
"""
function image_loader(path::AbstractString)
    MAST.is_mast(path) && return mast_loader(path)
    isfile(path) || throw(ArgumentError("$path: no such file"))
    for (name, m) in pairs(LOADERS)
        m.recognizes(path) && return name
    end
    throw(ArgumentError("$path: no loader recognizes it (it is neither a Roman ASDF file nor a FITS file)"))
end

# Whether loader module `m` streams files from MAST: it names its mission, the files it reads, and the values that say
# how a file was made (`MAST_MISSION`, `MAST_NAME`, `PROVENANCE_KEYS`; observatories/mast.jl).
_streams(m) = isdefined(m, :MAST_MISSION)

# The loaders that stream from MAST, and the file names each reads, for messages.
_streaming() = join(("$k ($(m.MAST_NAME.pattern))" for (k, m) in pairs(LOADERS) if _streams(m)), ", ")

"""
    mast_loader(path) -> Symbol

The loader that streams the file `path` (`mast:<name>`) from MAST, by the file's name, without asking MAST: the loader
whose `MAST_NAME` the name matches.  When several do (instruments that share an archive and a naming scheme), the
first whose `recognizes` accepts the file, reading its head.  A name no streaming loader matches is an error.
"""
function mast_loader(path::AbstractString)
    name = MAST.product_name(path)
    found = [k for (k, m) in pairs(LOADERS) if _streams(m) && occursin(m.MAST_NAME, name)]
    isempty(found) && throw(ArgumentError("$path: no loader streams this file from MAST; the loaders that do, and the file names they read: $(_streaming())"))
    length(found) == 1 && return only(found)
    for k in found
        LOADERS[k].recognizes(path) && return k
    end
    throw(ArgumentError("$path: none of the loaders whose names it matches ($(join(found, ", "))) recognizes it"))
end

"""
    provenance(path; loader = :auto) -> NamedTuple

The values in the image file's metadata that together say how it was made, by its loader (`Roman.provenance`, say):
for a Roman file `sdf_software_version`, `calibration_software_version` and `crds_context`; for a WFC3/IR file
`cal_ver`, `crds_ctx` and `opus_ver`.  Empty for a loader that records none (the generic FITS loader).
"""
function provenance(path::AbstractString; loader::Symbol = :auto)
    m = LOADERS[loader === :auto ? image_loader(path) : loader]
    return isdefined(m, :provenance) ? m.provenance(path) : (;)
end

"""
    mast_identity(path; loader = :auto) -> NamedTuple

The identity of the file `path` streamed from MAST (`mast:<name>`): its `name`, `size`, `md5` (the archive's), and its
loader's [`provenance`](@ref) values.  The first identity a process reads of a file is kept, and returned again without
asking MAST: every later read of the file in the process is checked against it ([`CrowdPhot.MAST`](@ref)).
"""
function mast_identity(path::AbstractString; loader::Symbol = :auto)
    id = MAST.pinned(path)
    id === nothing || return id
    m = LOADERS[loader === :auto ? image_loader(path) : loader]
    _streams(m) || throw(ArgumentError("$path is streamed from MAST, which the $(repr(loader)) loader doesn't read; the loaders that do: $(_streaming())"))
    return m.mast_identity(path)
end

"The keys of loader `loader`'s provenance values (`PROVENANCE_KEYS`), in order; none for a loader that records none."
provenance_keys(loader::Symbol) = (m = LOADERS[loader]; isdefined(m, :PROVENANCE_KEYS) ? m.PROVENANCE_KEYS : ())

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
    MAST.is_mast(path) && !_streams(LOADERS[name]) &&
        throw(ArgumentError("$path is streamed from MAST, which the $(repr(name)) loader doesn't read; the loaders that do: $(_streaming())"))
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
