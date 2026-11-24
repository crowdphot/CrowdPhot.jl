# The run's images (docs/src/cli/images.md, "Images"): the `[images]` table and its list, and an image's name.

"An image of the run: its name (what outputs, records and `--image` call it) and its file."
struct ImageEntry
    name::String
    path::String
end

# The loaders `[images].loader` may name, each with its options table `[images.<loader>]`.
const LOADERS = ("roman", "generic_fits")

"""
    images_settings(cfg) -> NamedTuple

The `[images]` table: `list` (the list file, required), `data_dir` (`""` without one) and `loader` (`"auto"`, the
default: each file's loader by its content; or a loader's name for every file).  Each loader's own table
(`[images.roman]`, `[images.generic_fits]`) is that loader's to read.
"""
function images_settings(cfg::Config)
    t = subtable(cfg, "images")
    t === nothing && cli_error("[images] is required: the run's images")
    check_keys(t, "images", ("list", "data_dir", "loader", LOADERS...))
    list = resolve_path(cfg, setting(t, "images", "list", String; required = true))
    dd = setting(t, "images", "data_dir", String; default = "")
    loader = setting(t, "images", "loader", String; default = "auto")
    loader in ("auto", LOADERS...) || cli_error("[images].loader must be one of $(join(repr.(("auto", LOADERS...)), ", ")), not $(repr(loader))")
    for k in LOADERS
        haskey(t, k) && !(t[k] isa AbstractDict) && cli_error("[images.$k] must be a table")
    end
    return (; list, data_dir = isempty(dd) ? "" : resolve_path(cfg, dd), loader)
end

"An image's name: its file name without folders, a compression suffix (`.gz`, `.fz`) or its extension: `x.fits.gz` is `x`."
image_name(path::AbstractString) = first(splitext(replace(basename(path), r"\.(gz|fz)$"i => "")))

"""
    read_images(cfg) -> Vector{ImageEntry}

The run's images from `[images].list`, one path per line (blank lines and lines starting with `#` skipped).  With
`[images].data_dir` every path is relative to it (a leading `/` included); without, a relative path is relative to
the configuration's folder.  Names must be unique, not only digits (which `--image` reads as an index), and not in the
forms of the run's bookkeeping beside each output (`reserved_name`).
"""
function read_images(cfg::Config)
    s = images_settings(cfg)
    isfile(s.list) || cli_error("[images].list: the file $(repr(s.list)) is not found")
    images = ImageEntry[]
    for line in eachline(s.list)
        p = strip(line)
        (isempty(p) || startswith(p, '#')) && continue
        path = isempty(s.data_dir) ? resolve_path(cfg, p) : normpath(joinpath(s.data_dir, lstrip(p, ['/', '\\'])))
        push!(images, ImageEntry(image_name(path), path))
    end
    isempty(images) && cli_error("[images].list $(repr(s.list)) lists no images")
    byname = Dict{String, Vector{String}}()
    for im in images
        push!(get!(byname, lowercase(im.name), String[]), im.path)     # in any case: a filesystem may ignore it
    end
    dups = sort!([n for (n, ps) in byname if length(ps) > 1])
    isempty(dups) || cli_error("image names must be unique, ignoring case (a name is the file name without folders or extension): " *
                               join(("$(repr(n)) from $(join(byname[n], ", "))" for n in dups), "; "))
    digits = [im.name for im in images if all(isdigit, im.name)]
    isempty(digits) || cli_error("image names can't be only digits, which --image reads as an index: $(join(repr.(digits), ", "))")
    reserved = [im.path for im in images if reserved_name(im.name)]
    isempty(reserved) || cli_error("image names can't end in .running or .failed, or in .tmp- or .old- and 8 letters or digits, " *
                                   "the names of the run's bookkeeping beside each output: $(join(repr.(reserved), ", "))")
    return images
end

"""
    find_image(images, s) -> Int

The index of the image `--image s` names: a 1-based index when `s` is only digits, else a name.
"""
function find_image(images::AbstractVector{ImageEntry}, s::AbstractString)
    isempty(s) && cli_error("--image needs an index or a name")
    if all(isdigit, s)
        k = parse(Int, s)
        1 <= k <= length(images) || cli_error("--image $s: the run has images 1 to $(length(images))")
        return k
    end
    k = findfirst(im -> im.name == s, images)
    k === nothing && cli_error("--image $(repr(s)): no image of that name in the run's list")
    return k
end
