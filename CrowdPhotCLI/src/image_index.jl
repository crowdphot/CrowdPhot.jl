# The run's image index (docs/src/cli/index.md, "Images as inputs"): each image file's content hash, kept in
# `<run_dir>/images/<image>.toml` with the size and modification time it had when hashed, so that a stage reads a file
# whole only when it is new or its size or time changed.  An image streamed from MAST is hashed by its identity
# instead (`mast_image_hash`), read from the file's head once for the whole run.

"The index file of image `name` in the run `run_dir`."
image_index_file(run_dir::AbstractString, name::AbstractString) = joinpath(run_dir, "images", name * ".toml")

"""
    image_hash(run_dir, im::ImageEntry) -> String

The content hash (SHA-256, in hex) of image `im`'s file, resolving through symbolic links when necessary.

The image's index file (`<run_dir>/images/<name>.toml`) records the file's path, size, modification time and hash from
when it was last hashed, and its provenance: the values that say how it was made, by the loader that reads it
(`CrowdPhot.provenance`; none for the generic FITS loader), with that loader's name, which each unit's record copies
(`image_provenance`).  If the file's path, size, and modification time are still the same as recorded, the recorded
hash is returned without reading the file.  Otherwise the file is read and hashed, and the index file is rewritten with
the new values, through a temporary file and a rename, so that units running at once never see half of one.

The recorded path is the link's target, so a link changed to point at another file is hashed again even if the new
target has the same size and modification time.  `run_dir` and `im.path` are used as given (the stages give absolute
paths, resolved against the configuration's folder).  A missing file, or one whose size or modification time changed
while it was read, is an error naming the image.
"""
function image_hash(run_dir::AbstractString, im::ImageEntry)
    CrowdPhot.MAST.is_mast(im.path) && return mast_image_hash(run_dir, im)
    isfile(im.path) || cli_error("image $(im.name): the file $(repr(im.path)) is not found")
    path = realpath(im.path)
    st = stat(path)
    file = image_index_file(run_dir, im.name)
    rec = read_toml(file)
    same = rec !== nothing && get(rec, "path", nothing) == path && get(rec, "size", nothing) == st.size && get(rec, "mtime", nothing) == st.mtime &&
        get(rec, "sha256", nothing) isa String
    same && get(rec, "provenance", nothing) isa AbstractDict && haskey(rec, "loader") && return rec["sha256"]
    # an index from before the provenance was recorded with the loader that gave it: the hash stands, and the provenance
    # is read (a Roman file's ASDF tree, a FITS file's primary header)
    h = same ? rec["sha256"] : file_hash(path)
    loader, prov = file_provenance(path)
    st2 = stat(path)
    (st2.size, st2.mtime) == (st.size, st.mtime) ||
        cli_error("image $(im.name): the file $(repr(path)) changed while it was read; an image must not change while a stage runs")
    write_image_index(run_dir, im.name, Dict{String, Any}("path" => path, "size" => st.size, "mtime" => st.mtime, "sha256" => h, "provenance" => prov,
                                                          "loader" => loader))
    return h
end

# The loader that reads the local file `path` ("" for none), and the values that say how the file was made, by it
# (`CrowdPhot.provenance`); none for a loader that records none, or a file no loader reads (the stage that reads it says so).
function file_provenance(path::AbstractString)
    loader = try
        CrowdPhot.image_loader(path)
    catch err
        err isa ArgumentError || rethrow()
        return "", Dict{String, Any}()
    end
    return string(loader), Dict{String, Any}(string(k) => v for (k, v) in pairs(CrowdPhot.provenance(path; loader)))
end

"The values that say how image `name`'s file was made, as its index file records them, by name (none if it records none)."
function image_provenance(run_dir::AbstractString, name::AbstractString)
    rec = read_toml(image_index_file(run_dir, name))
    return rec === nothing ? Dict{String, Any}() : Dict{String, Any}(get(rec, "provenance", Dict{String, Any}()))
end

"""
    mast_image_hash(run_dir, im::ImageEntry) -> String

The hash of image `im`, streamed from MAST (`mast:<name>`): the SHA-256, in hex, of its identity
(`CrowdPhot.mast_identity`): its name, size, the archive's MD5 of it, and its loader's values that say how it was
made.  As a local image's hash, it is every unit's input for the image, so that what was made from one version of the
file is never used with another.  The image's index file (`<run_dir>/images/<name>.toml`) records it and what it is of.

The index file is the run's word on the file: once written, every process takes the identity from it, and for a file in
MAST's public bucket its S3 URL too (a presigned URL expires, so it isn't recorded), and reads S3 without asking MAST,
which many of them starting at once on many images would flood, and checks every read
of the file against that identity.
"""
function mast_image_hash(run_dir::AbstractString, im::ImageEntry)
    h = use_mast_index!(run_dir, im)
    h === nothing || return h
    id = try
        CrowdPhot.mast_identity(im.path)
    catch err
        err isa InterruptException && rethrow()
        cli_error("image $(im.name): $(im.path) can't be read from MAST: $(sprint(showerror, err))")
    end
    h = mast_hash(id)
    prov = Dict{String, Any}(string(k) => getfield(id, k) for k in CrowdPhot.provenance_keys(CrowdPhot.mast_loader(im.path)))
    entry = Dict{String, Any}("path" => im.path, "size" => id.size, "md5" => id.md5, "sha256" => h, "provenance" => prov)
    url = CrowdPhot.MAST.public_url(im.path)              # a public URL only: a presigned one expires
    url === nothing || (entry["url"] = url)
    write_image_index(run_dir, im.name, entry)
    return h
end

# The hash of an identity: its name, size and MD5, then its loader's provenance values in their order (for a Roman file
# the same string, and so the same hash, as before the values depended on the loader)
mast_hash(id) = bytes2hex(sha256(join((id.name, id.size, "md5:" * id.md5, Iterators.drop(values(id), 3)...), '\n')))

# Take the identity of `im`, streamed from MAST, and its S3 URL when the index has one, from its index file, for this process's later reads, without
# any request.  Returns its hash, or `nothing` without an index file that is of this file and whole (its hash the one
# recorded).
function use_mast_index!(run_dir::AbstractString, im::ImageEntry)
    rec = read_toml(image_index_file(run_dir, im.name))
    rec !== nothing && get(rec, "path", nothing) == im.path && haskey(rec, "md5") && haskey(rec, "size") || return nothing
    prov = get(rec, "provenance", Dict{String, Any}())
    # the loader's values in its order (TOML keeps them sorted by name), chosen by the file's name without asking MAST
    id = (; name = CrowdPhot.MAST.product_name(im.path), size = rec["size"], md5 = rec["md5"],
          (k => get(prov, string(k), "") for k in CrowdPhot.provenance_keys(CrowdPhot.mast_loader(im.path)))...)
    get(rec, "sha256", nothing) == mast_hash(id) || return nothing
    CrowdPhot.MAST.pin!(im.path, id)
    haskey(rec, "url") && CrowdPhot.MAST.keep_public_url!(im.path, rec["url"])
    return rec["sha256"]
end

"The metadata of the Roman image `im`: one streamed from MAST is read from S3 at the URL in the run's image index, when it has one, without asking MAST."
function roman_metadata(run_dir::AbstractString, im::ImageEntry)
    CrowdPhot.MAST.is_mast(im.path) && use_mast_index!(run_dir, im)
    return CrowdPhot.load_metadata(im.path; loader = :roman)
end

# Write image `name`'s index file, through a temporary file and a rename.
function write_image_index(run_dir, name, entry)
    file = image_index_file(run_dir, name)
    mkpath(dirname(file))
    tmp = file * ".tmp-" * randstring(8)
    open(io -> TOML.print(io, entry; sorted = true), tmp, "w")
    Base.Filesystem.rename(tmp, file)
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
