# Roman WFI files streamed from MAST's archive ([`CrowdPhot.MAST`](@ref), observatories/mast.jl): what reading one
# takes that is Roman's.  Its metadata comes from the file's head alone (the ASDF tree, about 70 kB of a 200 MB file),
# and its pixels from the whole file, read into memory.

"MAST's mission for Roman WFI files, whose locator finds them ([`CrowdPhot.MAST`](@ref))."
const MAST_MISSION = "roman_wfi"

"The names of the files this loader streams from MAST: Roman WFI Level 2 files, `r<visit>_<exposure>_wfi<NN>_<element>_cal.asdf`."
const MAST_NAME = r"^r\d{19}_\d{4}_wfi\d\d_[a-z0-9]+_cal\.asdf$"i

"The values that say how a Roman file was made, in the order [`provenance`](@ref) and a streamed file's identity give them."
const PROVENANCE_KEYS = (:sdf_software_version, :calibration_software_version, :crds_context)

# The ASDF tree of the file `path`, from its head alone, without its arrays' blocks.  The file's identity is kept, or
# checked against the one kept.
function _mast_tree(path)
    n = 128 * 1024
    while true
        h = MAST.head(path, MAST_MISSION, n)
        e = findfirst(b"\n...\n", h.bytes)          # the end of the tree
        if e !== nothing
            af = _asdf_from_bytes(h.bytes[1:last(e)], path; blocks = false)
            MAST.pin!(path, MAST.file_identity(path, h.size, h.md5, _provenance(af, path)))
            return af
        end
        n >= min(h.size, 2^24) && throw(ArgumentError("$path: no end of an ASDF tree in its first $(Base.format_bytes(min(n, h.size)))"))
        n *= 2
    end
end

# The identity of the file `path` (`mast:<product name>`), from its head: the one the process pinned, or read now.
function mast_identity(path::AbstractString)
    id = MAST.pinned(path)
    id === nothing || return id
    _mast_tree(path)
    return MAST.pinned(path)
end

# The whole file `path` in memory, checked against its identity.
_mast_fetch(path) = (mast_identity(path); MAST.fetch_file(path, MAST_MISSION).bytes)

# An ASDF file in memory, read as ASDF.load_file reads one from disk (its tree, then its blocks' headers), with the
# same options as `_load_asdf`.  `blocks = false`: the tree alone (from a file's head).
function _asdf_from_bytes(b::Vector{UInt8}, label::AbstractString; blocks::Bool = true)
    String(b[1:min(5, end)]) == "#ASDF" || throw(ArgumentError("$label is not an ASDF file"))
    lbh = ASDF.LazyBlockHeaders()
    io = IOBuffer(b)
    tree = Logging.with_logger(Logging.ConsoleLogger(stderr, Logging.Error)) do
        ASDF.YAML.load(io, ASDF.yaml_constructors(lbh; extensions = true); dicttype = ASDF.OrderedDict{Any, Any})
    end
    blocks && (lbh.block_headers = ASDF.find_all_blocks(io; validate_checksum = false))
    return ASDF.ASDFFile(label, tree, lbh, blocks ? io : nothing)
end

# load_metadata of a file streamed from MAST: from its head alone, as a Roman L2 file's GWCS has its arrays in the tree,
# else (an array in a block, as ASDF.jl writes one) from the whole file.
function _mast_metadata(path)
    try
        return _metadata(_roman_tree(_mast_tree(path), path), path)
    catch err
        err isa BoundsError && err.a isa Vector{ASDF.BlockHeader} || rethrow()
        return _metadata(_roman_tree(_load_asdf(path), path), path)
    end
end
