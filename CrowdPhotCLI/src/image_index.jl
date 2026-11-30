# The run's image index (docs/src/cli/index.md, "Images as inputs"): each image file's content hash, kept in
# `<run_dir>/images/<image>.toml` with the size and modification time it had when hashed, so that a stage reads a file
# whole only when it is new or its size or time changed.

"The index file of image `name` in the run `run_dir`."
image_index_file(run_dir::AbstractString, name::AbstractString) = joinpath(run_dir, "images", name * ".toml")

"""
    image_hash(run_dir, im::ImageEntry) -> String

The content hash (SHA-256, in hex) of image `im`'s file, resolving through symbolic links when necessary.

The image's index file (`<run_dir>/images/<name>.toml`) records the file's path, size, modification time and hash from
when it was last hashed.  If the file's path, size, and modification time are still the same as recorded, the recorded
hash is returned without reading the file.  Otherwise the file is read and hashed, and the index file is rewritten with
the new values, through a temporary file and a rename, so that units running at once never see half of one.

The recorded path is the link's target, so a link changed to point at another file is hashed again even if the new
target has the same size and modification time.  `run_dir` and `im.path` are used as given (the stages give absolute
paths, resolved against the configuration's folder).  A missing file, or one whose size or modification time changed
while it was read, is an error naming the image.
"""
function image_hash(run_dir::AbstractString, im::ImageEntry)
    isfile(im.path) || cli_error("image $(im.name): the file $(repr(im.path)) is not found")
    path = realpath(im.path)
    st = stat(path)
    file = image_index_file(run_dir, im.name)
    rec = read_toml(file)
    rec !== nothing && get(rec, "path", nothing) == path && get(rec, "size", nothing) == st.size && get(rec, "mtime", nothing) == st.mtime &&
        get(rec, "sha256", nothing) isa String && return rec["sha256"]
    h = file_hash(path)
    st2 = stat(path)
    (st2.size, st2.mtime) == (st.size, st.mtime) ||
        cli_error("image $(im.name): the file $(repr(path)) changed while it was read; an image must not change while a stage runs")
    entry = Dict{String, Any}("path" => path, "size" => st.size, "mtime" => st.mtime, "sha256" => h)
    mkpath(dirname(file))
    tmp = file * ".tmp-" * randstring(8)
    open(io -> TOML.print(io, entry; sorted = true), tmp, "w")
    Base.Filesystem.rename(tmp, file)
    return h
end

"""
    image_hashes(run_dir, images) -> Dict{String, String}

Each image's content hash ([`image_hash`](@ref)), by name.  Two images with the same content are an error naming both:
one exposure listed twice would count its measurements twice.
"""
function image_hashes(run_dir::AbstractString, images::AbstractVector{ImageEntry})
    hashes = Dict(im.name => image_hash(run_dir, im) for im in images)
    byhash = Dict{String, Vector{String}}()
    for im in images
        push!(get!(byhash, hashes[im.name], String[]), im.name)
    end
    dups = sort!([sort!(names) for names in values(byhash) if length(names) > 1])
    isempty(dups) || cli_error("images with the same content (one file listed twice?): " * join((join(n, " and ") for n in dups), "; "))
    return hashes
end

"A unit's inputs for the images it reads: `\"image <name>\" => hash`, so that a stale unit names the image that changed."
image_inputs(hashes::AbstractDict) = Dict{String, Any}("image $n" => h for (n, h) in hashes)
