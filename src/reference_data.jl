"""
    CrowdPhot.ReferenceData

The reference files and published values CrowdPhot's loaders may use as defaults (docs: Reference Data).
[`REGISTRY`](@ref) holds the entries by name: each a [`DataFile`](@ref), one file to download, pinned by its SHA-256,
or [`DataValues`](@ref), published numbers that come with no file.  [`REFERENCE_SETS`](@ref) holds each loader's
versioned sets, a consistent choice of entries by role ([`ReferenceSet`](@ref)), which a configuration names as a
whole.  Entries and sets are only ever added, never changed or removed: a replacement is a new entry (`<name>_v2`)
or a new set (`<loader>_v2`), so that a name in a record always resolves to what was used.  [`reference_file`](@ref)
finds an entry's file in the cache, or downloads it.
"""
module ReferenceData

import Downloads
import Scratch
using SHA: sha256
using ..CrowdPhot: _offline

"""
    DataFile(; url, sha256, filename, bytes, description, credit)

A reference file: where it is downloaded from (`url`), its SHA-256 (`sha256`, 64 lowercase hexadecimal digits) and size
(`bytes`), the name it is stored under (`filename`), what it is (`description`), and whom to credit for it (`credit`).
A download whose SHA-256 differs is not this file.  The entries are made by `dev/reference_data_entries.jl` from the
downloaded bytes.
"""
struct DataFile
    url::String
    sha256::String
    filename::String
    bytes::Int
    description::String
    credit::String
    function DataFile(; url, sha256, filename, bytes, description, credit)
        occursin(r"^[0-9a-f]{64}$", sha256) || throw(ArgumentError("sha256 must be 64 lowercase hexadecimal digits, not $(repr(sha256))"))
        (!isempty(filename) && basename(filename) == filename) || throw(ArgumentError("filename must be a file's name, without folders, not $(repr(filename))"))
        bytes > 0 || throw(ArgumentError("bytes must be positive, not $bytes"))
        return new(url, sha256, filename, bytes, description, credit)
    end
end

"""
    DataValues(; columns, rows, source, description, credit)

Published numbers that come with no file to download, transcribed as published: a table of `columns`, with a row of
values per key in `rows` (a filter's name, say), from the page or document `source`.
"""
struct DataValues
    columns::Vector{String}
    rows::Dict{String, Vector{Float64}}
    source::String
    description::String
    credit::String
    function DataValues(; columns, rows, source, description, credit)
        all(r -> length(r) == length(columns), values(rows)) || throw(ArgumentError("every row must have a value per column ($(length(columns)))"))
        # copies, so that changing the vectors given does not change the entry
        return new(collect(String, columns), Dict{String, Vector{Float64}}(k => collect(Float64, v) for (k, v) in rows), source, description, credit)
    end
end

"""
    ReferenceSet(; loader, entries)

A loader's consistent choice of reference data: `entries` maps each role to the name of a [`REGISTRY`](@ref) entry, or
to a `Dict` of names by band for a role that differs by band (a PSF per filter).  A configuration chooses a set by name,
never single entries, so that data meant to be used together (a calibration and its encircled energies) stay together.
"""
struct ReferenceSet
    loader::Symbol
    entries::NamedTuple
    ReferenceSet(; loader, entries::NamedTuple) = new(Symbol(loader), entries)
end

const ANDERSON = "J. Anderson, HST1PASS PSF library (https://www.stsci.edu/~jayander/HST1PASS/)"
const STDPSF_WFC3IR = "https://www.stsci.edu/~jayander/HST1PASS/LIB/PSFs/STDPSFs/WFC3IR/"

"""
    REGISTRY

Every reference entry by name, a [`DataFile`](@ref) or [`DataValues`](@ref).
"""
const REGISTRY = Dict{String, Union{DataFile, DataValues}}(
    # J. Anderson's WFC3/IR STDPSFs (dev/reference_data_entries.jl stdpsf_wfc3ir, 2026-12-03)
    "STDPSF_WFC3IR_F098M" => DataFile(url = STDPSF_WFC3IR * "STDPSF_WFC3IR_F098M.fits", sha256 = "13e662bc060f86c9968eeecd1be7f3191408becac9cf4b127a4f38ba055f3b32",
                                      filename = "STDPSF_WFC3IR_F098M.fits", bytes = 371520, description = "J. Anderson's WFC3/IR F098M STDPSF, 3 x 3 nodes", credit = ANDERSON),
    "STDPSF_WFC3IR_F105W" => DataFile(url = STDPSF_WFC3IR * "STDPSF_WFC3IR_F105W.fits", sha256 = "ffa1d22b05161a8d6414bd892e9f53175b7aead2d97d245ef46f00e336129cbb",
                                      filename = "STDPSF_WFC3IR_F105W.fits", bytes = 371520, description = "J. Anderson's WFC3/IR F105W STDPSF, 3 x 3 nodes", credit = ANDERSON),
    "STDPSF_WFC3IR_F110W" => DataFile(url = STDPSF_WFC3IR * "STDPSF_WFC3IR_F110W.fits", sha256 = "2f573f992cefbb3fd49e3f2575db30ea8e27619c072b22b04a420fb4f7ab4f2d",
                                      filename = "STDPSF_WFC3IR_F110W.fits", bytes = 371520, description = "J. Anderson's WFC3/IR F110W STDPSF, 3 x 3 nodes", credit = ANDERSON),
    "STDPSF_WFC3IR_F125W" => DataFile(url = STDPSF_WFC3IR * "STDPSF_WFC3IR_F125W.fits", sha256 = "2a3ea9c40dbe42ea9855cc04c52428f4114d916013b9d2babef8f7f3d8457763",
                                      filename = "STDPSF_WFC3IR_F125W.fits", bytes = 371520, description = "J. Anderson's WFC3/IR F125W STDPSF, 3 x 3 nodes", credit = ANDERSON),
    "STDPSF_WFC3IR_F127M" => DataFile(url = STDPSF_WFC3IR * "STDPSF_WFC3IR_F127M.fits", sha256 = "9ac667429365cd74ef064e39bebe907f39b0068d84e81000e4ad30314687760d",
                                      filename = "STDPSF_WFC3IR_F127M.fits", bytes = 371520, description = "J. Anderson's WFC3/IR F127M STDPSF, 3 x 3 nodes", credit = ANDERSON),
    "STDPSF_WFC3IR_F139M_1x1" => DataFile(url = STDPSF_WFC3IR * "STDPSF_WFC3IR_F139M_1x1.fits", sha256 = "17d6aea0a4eaccddcdfcd7a12e719102aa17bab9cf1725b22873af765c3b3689",
                                          filename = "STDPSF_WFC3IR_F139M_1x1.fits", bytes = 46080, description = "J. Anderson's WFC3/IR F139M STDPSF, a single node", credit = ANDERSON),
    "STDPSF_WFC3IR_F140W" => DataFile(url = STDPSF_WFC3IR * "STDPSF_WFC3IR_F140W.fits", sha256 = "1140d20cc97a5de8cf646dcd07f0389bf7ba0f9c07d573d0f802f51d9998f5f8",
                                      filename = "STDPSF_WFC3IR_F140W.fits", bytes = 371520, description = "J. Anderson's WFC3/IR F140W STDPSF, 3 x 3 nodes", credit = ANDERSON),
    "STDPSF_WFC3IR_F153M" => DataFile(url = STDPSF_WFC3IR * "STDPSF_WFC3IR_F153M.fits", sha256 = "cf0b1e3292c2bb0853487b1c520769733dfeaf48a0e9a4e7d0b8a2bf3155ca96",
                                      filename = "STDPSF_WFC3IR_F153M.fits", bytes = 371520, description = "J. Anderson's WFC3/IR F153M STDPSF, 3 x 3 nodes", credit = ANDERSON),
    "STDPSF_WFC3IR_F160W" => DataFile(url = STDPSF_WFC3IR * "STDPSF_WFC3IR_F160W.fits", sha256 = "35d89436ea0900fd2725220a30808b54f53202cbc8ca38e43e1db7764c147a61",
                                      filename = "STDPSF_WFC3IR_F160W.fits", bytes = 371520, description = "J. Anderson's WFC3/IR F160W STDPSF, 3 x 3 nodes", credit = ANDERSON),
    # STScI's WFC3/IR encircled energies (dev/reference_data_entries.jl ee_wfc3ir, 2026-12-03)
    "WFC3IR_EE" => DataFile(url = "https://www.stsci.edu/files/live/sites/www/files/home/hst/instrumentation/wfc3/data-analysis/photometric-calibration/ir-encircled-energy/_documents/ir_ee_corrections.txt",
                            sha256 = "455e17a801919232c6eabbc4609802273528d225f586fbd1e28c5719db9de6ba", filename = "ir_ee_corrections.txt", bytes = 2012,
                            description = "STScI's WFC3/IR encircled energies, all filters, at radii 0.13\" to 6\"",
                            credit = "STScI, WFC3/IR encircled energy (ISR WFC3-2009-37)"),
    # STScI's WFC3/IR pixel area map (dev/reference_data_entries.jl pam_wfc3ir, 2026-12-03)
    "WFC3IR_PAM" => DataFile(url = "https://www.stsci.edu/files/live/sites/www/files/home/hst/instrumentation/wfc3/data-analysis/pixel-area-maps/_documents/ir_wfc3_map.fits",
                             sha256 = "6661d199912dbf0ceccae094ec3b647529e16cee2749337f3a440ed71d928163", filename = "ir_wfc3_map.fits", bytes = 4121280,
                             description = "STScI's WFC3/IR pixel area map, for full-frame _flt images (1014 x 1014, relative to a 0.128254\" pixel)",
                             credit = "STScI, WFC3 pixel area maps (ISR WFC3-2010-08)"),
    # STScI's WFC3/IR zeropoints, "2024 values" (transcribed 2026-12-03): infinite aperture, reference epoch MJD 55008,
    # from IMPHTTAB 8bq13281i_imp.fits (calwf3 v3.7.2, delivered 2024-12-17)
    "WFC3IR_ZEROPOINTS_2024" => DataValues(columns = ["ABMAG", "VEGAMAG", "STMAG"],
        rows = Dict("F098M" => [25.668, 25.092, 26.947], "F105W" => [26.266, 25.604, 27.690], "F110W" => [26.822, 26.046, 28.440],
                    "F125W" => [26.229, 25.308, 28.019], "F126N" => [22.858, 21.918, 24.666], "F127M" => [24.627, 23.645, 26.460],
                    "F128N" => [22.959, 21.901, 24.809], "F130N" => [22.982, 21.986, 24.861], "F132N" => [22.936, 21.918, 24.845],
                    "F139M" => [24.466, 23.366, 26.479], "F140W" => [26.454, 25.357, 28.481], "F153M" => [24.445, 23.170, 26.680],
                    "F160W" => [25.941, 24.667, 28.182], "F164N" => [22.900, 21.491, 25.282], "F167N" => [22.942, 21.556, 25.356]),
        source = "https://www.stsci.edu/hst/instrumentation/wfc3/data-analysis/photometric-calibration/ir-photometric-calibration",
        description = "STScI's WFC3/IR infinite-aperture zeropoints, \"2024 values\" (reference epoch MJD 55008); a filter's AB - Vega offset is ABMAG - VEGAMAG",
        credit = "STScI, WFC3/IR photometric calibration"))

"""
    REFERENCE_SETS

Each loader's reference sets by name, `<loader>_v<n>`, the highest `n` its default.
"""
const REFERENCE_SETS = Dict{String, ReferenceSet}(
    "wfc3ir_v1" => ReferenceSet(loader = :wfc3ir, entries = (;
        psf = Dict("F098M" => "STDPSF_WFC3IR_F098M", "F105W" => "STDPSF_WFC3IR_F105W", "F110W" => "STDPSF_WFC3IR_F110W",
                   "F125W" => "STDPSF_WFC3IR_F125W", "F127M" => "STDPSF_WFC3IR_F127M", "F139M" => "STDPSF_WFC3IR_F139M_1x1",
                   "F140W" => "STDPSF_WFC3IR_F140W", "F153M" => "STDPSF_WFC3IR_F153M", "F160W" => "STDPSF_WFC3IR_F160W"),
        encircled_energy = "WFC3IR_EE",
        pixel_area_map = "WFC3IR_PAM",
        zeropoints = "WFC3IR_ZEROPOINTS_2024")))

"""
    check_registry(registry = REGISTRY, sets = REFERENCE_SETS)

Check that every entry's name can serve as a file name (letters, digits, `_`, `-`, and `.`), since a file is stored
under its entry's name, that every set is named `<loader>_v<n>` after its loader, and that every name it uses is an
entry of `registry`; an error names each problem.
"""
function check_registry(registry = REGISTRY, sets = REFERENCE_SETS)
    problems = String[]
    for name in keys(registry)
        occursin(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$", name) || push!(problems, "entry $(repr(name)) is not a valid file name")
    end
    for (name, s) in sets
        occursin(Regex("^$(s.loader)_v[1-9][0-9]*\$"), name) || push!(problems, "set $(repr(name)) is not named $(s.loader)_v<n>")
        for (role, v) in pairs(s.entries)
            for e in (v isa AbstractDict ? values(v) : (v,))
                haskey(registry, e) || push!(problems, "set $(repr(name)), $role: no registry entry $(repr(e))")
            end
        end
    end
    isempty(problems) || throw(ArgumentError("the reference registry:\n  " * join(sort!(problems), "\n  ")))
    return nothing
end

"""
    reference_set(loader, name = nothing) -> (name, ReferenceSet)

The reference set `name` of `loader` (a `Symbol`), or with `name = nothing` its newest, `<loader>_v<n>` of the highest
`n`.  A name that is not one of the loader's sets is an error listing them.
"""
function reference_set(loader::Symbol, name::Union{Nothing, AbstractString} = nothing)
    mine = Dict(n => s for (n, s) in REFERENCE_SETS if s.loader === loader)
    isempty(mine) && throw(ArgumentError("the loader $loader has no reference sets"))
    if name === nothing
        name = argmax(n -> parse(Int, match(r"_v(\d+)$", n)[1]), collect(keys(mine)))
    end
    haskey(mine, name) || throw(ArgumentError("$(repr(name)) is not a reference set of the $loader loader; its sets: $(join(sort!(collect(keys(mine))), ", "))"))
    return name, mine[name]
end

"""
    cache_dirs() -> (; writable, readonly)

The directories of CrowdPhot's reference files (docs: Reference Data): `writable`, where downloads go, from
`CROWDPHOT_CACHE_WRITABLE` (by default a Scratch.jl space in the Julia depot), and `readonly`, the directories only
read, from `CROWDPHOT_CACHE_READONLY` (separated by `:`, or `;` on Windows; none by default).
"""
function cache_dirs()
    w = get(ENV, "CROWDPHOT_CACHE_WRITABLE", "")
    r = get(ENV, "CROWDPHOT_CACHE_READONLY", "")
    readonly = filter(!isempty, split(r, Sys.iswindows() ? ';' : ':'))
    return (; writable = isempty(w) ? Scratch.@get_scratch!("reference_data") : w, readonly = String.(readonly))
end

_sha256(path) = bytes2hex(open(sha256, path))

"""
    reference_file(name; loader, offline = CrowdPhot._offline(), registry = REGISTRY) -> String

The local path of the registry's file `name` (a [`DataFile`](@ref)), kept in the folder of `loader` under its entry's
name and its file's extension (`wfc3ir/STDPSF_WFC3IR_F160W.fits`).  The writable cache is looked in first, then each
read-only one ([`cache_dirs`](@ref)), and the first copy whose SHA-256 is the entry's is used.  Without one, the file
is downloaded into the writable cache, checked, and only then put in place; with `offline` (by default, whether the
environment variable `CROWDPHOT_OFFLINE` is set) that is an error naming the file and where it was looked for.  A download whose SHA-256 or size is not the entry's is an error, and the
download is deleted.  `registry` is the entries' (the tests give their own).
"""
function reference_file(name::AbstractString; loader::Symbol, offline::Bool = _offline(), registry = REGISTRY)
    e = get(registry, name, nothing)
    e isa DataFile || throw(ArgumentError("$(repr(name)) is not a file of the reference registry"))
    file = joinpath(string(loader), name * last(splitext(e.filename)))
    dirs = cache_dirs()
    for d in (dirs.writable, dirs.readonly...)
        p = joinpath(d, file)
        isfile(p) && _sha256(p) == e.sha256 && return p
    end
    offline && throw(ArgumentError("the reference file $name ($(e.filename)) is not in CrowdPhot's cache, and CROWDPHOT_OFFLINE forbids downloading it; " *
                                   "looked for $file in $(join([dirs.writable; dirs.readonly], ", "))"))
    dest = joinpath(dirs.writable, file)
    mkpath(dirname(dest))
    tmp = dest * ".tmp-" * string(rand(UInt32); base = 16)
    try
        @info "downloading the reference file $name from $(e.url)"
        Downloads.download(e.url, tmp)
        sha, bytes = _sha256(tmp), filesize(tmp)
        (sha == e.sha256 && bytes == e.bytes) ||
            throw(ErrorException("the download of the reference file $name from $(e.url) is not the registry's file: its SHA-256 is $sha " *
                                 "($bytes bytes), the registry's $(e.sha256) ($(e.bytes) bytes). The source may have changed it; a newer CrowdPhot may list the new file"))
        # a rename within one directory replaces the file at once, so another process sees the old copy or the new, never
        # none; Base.Filesystem.rename (not exported), since mv(...; force = true) removes the destination first on Julia 1.10
        Base.Filesystem.rename(tmp, dest)
    finally
        rm(tmp; force = true)
    end
    return dest
end

end # module ReferenceData
