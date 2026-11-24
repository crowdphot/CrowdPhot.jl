# Choosing an image's loader (docs/src/cli/images.md, "Loaders in Julia"): every loader module provides
# `recognizes`, `load_metadata` and `load_image`; these call the one a file needs.

# The loaders, in the order `image_loader` asks them: particular instruments first, the generic FITS loader last.
const LOADERS = (roman = Roman, generic_fits = GenericFITS)

"""
    image_loader(path) -> Symbol

The loader that reads the file `path`, by its content: the first of `$(join(repr.(keys(LOADERS)), ", "))` whose
module's `recognizes(path)` is true, with the generic FITS loader asked last, since it reads any FITS image.  A file
no loader recognizes is an error naming it.
"""
function image_loader(path::AbstractString)
    isfile(path) || throw(ArgumentError("$path: no such file"))
    for (name, m) in pairs(LOADERS)
        m.recognizes(path) && return name
    end
    throw(ArgumentError("$path: no loader recognizes it (it is neither a Roman ASDF file nor a FITS file)"))
end

"""
    load_metadata(path; loader = :auto, roman = (;), generic_fits = (;)) -> NamedTuple

The image's metadata, without its pixels, from its loader's `load_metadata` (`Roman.load_metadata`,
`GenericFITS.load_metadata`).  `loader` is `:auto` (the file's loader by its content, [`image_loader`](@ref)) or a
loader's name; each loader's options are its own keyword argument, given to its `load_metadata` when it reads the
file (the generic FITS loader's `science`, say).
"""
load_metadata(path::AbstractString; loader::Symbol = :auto, roman = (;), generic_fits = (;)) =
    _call_loader(:load_metadata, path, loader, (; roman, generic_fits))

"""
    load_image(path; loader = :auto, roman = (;), generic_fits = (;)) -> NamedTuple

The image: its metadata and its pixels, from its loader's `load_image` (`Roman.load_image`), the loader chosen and
given its options as by [`load_metadata`](@ref).  The generic FITS loader's `load_image` is not written yet.
"""
load_image(path::AbstractString; loader::Symbol = :auto, roman = (;), generic_fits = (;)) =
    _call_loader(:load_image, path, loader, (; roman, generic_fits))

# Call function `f` of the loader `loader` chooses (`:auto`: by the file's content) with that loader's options.
function _call_loader(f::Symbol, path, loader, options)
    name = loader === :auto ? image_loader(path) : loader
    haskey(LOADERS, name) || throw(ArgumentError("loader must be :auto or one of $(join(repr.(keys(LOADERS)), ", ")), not $(repr(loader))"))
    m = LOADERS[name]
    isdefined(m, f) || throw(ArgumentError("$path: the $name loader has no $f yet"))    # shortcut: until GenericFITS.load_image exists
    return getfield(m, f)(path; options[name]...)
end
