# The run's image index (docs/src/cli/index.md, "Images as inputs"): each image file's content hash, kept in
# `<run_dir>/images/<image>.toml` with the size and modification time it had when hashed, so that a stage reads a file
# whole only when it is new or its size or time changed.  An image streamed from MAST is hashed by its identity
# instead (`mast_image_hash`), which is read from the file's head at each stage's start.

"The index file of image `name` in the run `run_dir`."
image_index_file(run_dir::AbstractString, name::AbstractString) = joinpath(run_dir, "images", name * ".toml")

"""
    image_hash(run_dir, im::ImageEntry) -> String

The content hash (SHA-256, in hex) of image `im`'s file, resolving through symbolic links when necessary.

The image's index file (`<run_dir>/images/<name>.toml`) records the file's path, size, modification time and hash from
when it was last hashed, and, for a Roman file, its provenance: the three values that say how it was made
(`CrowdPhot.Roman.provenance`), which each unit's record copies (`image_provenance`).  If the file's path, size, and modification time are still the same as recorded, the recorded
hash is returned without reading the file.  Otherwise the file is read and hashed, and the index file is rewritten with
the new values, through a temporary file and a rename, so that units running at once never see half of one.

The recorded path is the link's target, so a link changed to point at another file is hashed again even if the new
target has the same size and modification time.  `run_dir` and `im.path` are used as given (the stages give absolute
paths, resolved against the configuration's folder).  A missing file, or one whose size or modification time changed
while it was read, is an error naming the image.
"""
function image_hash(run_dir::AbstractString, im::ImageEntry)
    CrowdPhot.Roman.is_mast(im.path) && return mast_image_hash(run_dir, im)
    isfile(im.path) || cli_error("image $(im.name): the file $(repr(im.path)) is not found")
    path = realpath(im.path)
    st = stat(path)
    file = image_index_file(run_dir, im.name)
    rec = read_toml(file)
    same = rec !== nothing && get(rec, "path", nothing) == path && get(rec, "size", nothing) == st.size && get(rec, "mtime", nothing) == st.mtime &&
        get(rec, "sha256", nothing) isa String
    same && get(rec, "provenance", nothing) isa AbstractDict && return rec["sha256"]
    # an index from before provenance was recorded: the hash stands, and the provenance is read (the file's tree alone)
    h = same ? rec["sha256"] : file_hash(path)
    prov = file_provenance(path)
    st2 = stat(path)
    (st2.size, st2.mtime) == (st.size, st.mtime) ||
        cli_error("image $(im.name): the file $(repr(path)) changed while it was read; an image must not change while a stage runs")
    entry = Dict{String, Any}("path" => path, "size" => st.size, "mtime" => st.mtime, "sha256" => h, "provenance" => prov)
    mkpath(dirname(file))
    tmp = file * ".tmp-" * randstring(8)
    open(io -> TOML.print(io, entry; sorted = true), tmp, "w")
    Base.Filesystem.rename(tmp, file)
    return h
end

# The values that say how the local file `path` was made, a Roman file's (`CrowdPhot.Roman.provenance`); none for
# another kind of file.
function file_provenance(path::AbstractString)
    CrowdPhot.Roman.recognizes(path) || return Dict{String, Any}()
    p = CrowdPhot.Roman.provenance(path)
    return Dict{String, Any}(string(k) => v for (k, v) in pairs(p))
end

"The values that say how image `name`'s file was made, as its index file records them, by name (none if it records none)."
function image_provenance(run_dir::AbstractString, name::AbstractString)
    rec = read_toml(image_index_file(run_dir, name))
    rec === nothing && return Dict{String, Any}()
    get(rec, "source", nothing) == "mast" &&
        return Dict{String, Any}(k => rec[k] for k in ("sdf_software_version", "calibration_software_version", "crds_context") if haskey(rec, k))
    return Dict{String, Any}(get(rec, "provenance", Dict{String, Any}()))
end

# The identity's values a MAST image's hash is made of, in order: the file's name and size, its content (the archive's
# MD5, or its ETag when the archive holds none), and the three values that say how the file was made.
const MAST_HASHED = (:name, :size, :content, :sdf_software_version, :calibration_software_version, :crds_context)

"""
    mast_image_hash(run_dir, im::ImageEntry) -> String

The hash of image `im`, streamed from MAST (`mast:<name>`): the SHA-256, in hex, of its identity
(`CrowdPhot.Roman.mast_identity`): its name, size, content (the archive's MD5 of the file, or its ETag when the archive
holds none), and the three values that say how it was made, `sdf_software_version`, `calibration_software_version` and
`crds_context` (`meta.ref_file.crds.context`).  As a local image's hash, it is every unit's input for the image, so
that what was made from one version of the file is never used with another.

The identity is read from the file's head, once per process (the process keeps it, and checks every later read of the
file against it), and written to the image's index file (`<run_dir>/images/<name>.toml`), with the hash.  A file whose
identity differs from the one the index recorded is a warning naming what changed (a new calibration, say): the units
made from the old file are stale.
"""
function mast_image_hash(run_dir::AbstractString, im::ImageEntry)
    id = try
        CrowdPhot.Roman.mast_identity(im.path)
    catch err
        err isa InterruptException && rethrow()
        cli_error("image $(im.name): $(im.path) can't be read from MAST: $(sprint(showerror, err))")
    end
    content = isempty(id.md5) ? "etag:" * id.etag : "md5:" * id.md5
    vals = merge(id, (; content))
    h = bytes2hex(sha256(join((string(getfield(vals, k)) for k in MAST_HASHED), '\n')))
    file = image_index_file(run_dir, im.name)
    rec = read_toml(file)
    rec !== nothing && get(rec, "sha256", nothing) == h && return h
    if rec !== nothing && get(rec, "source", nothing) == "mast"
        changed = ["$k $(repr(get(rec, string(k), "(none)"))) → $(repr(string(getfield(vals, k))))" for k in MAST_HASHED[2:end]
                   if string(get(rec, string(k), "")) != string(getfield(vals, k))]
        @warn "image $(im.name): the file on MAST is not the one this run read before ($(join(changed, ", "))); what was made from the old file is stale"
    end
    entry = Dict{String, Any}("source" => "mast", "path" => im.path, "sha256" => h, "etag" => id.etag,
                              (string(k) => getfield(vals, k) for k in MAST_HASHED)...)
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
