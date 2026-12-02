# The STPSF grid format (docs/src/cli/images.md, "PSF files"; photometry_image.md, "psf.fits"): a FITS file whose
# primary HDU is a cube of ePSF node stamps, with OVERSAMP, NUM_PSFS and each node's DET_YX<i> in its header.

"""
    is_stpsf(path) -> Bool

Whether `path` is a FITS file whose primary header has `OVERSAMP` and `DET_YX0`, as an STPSF grid's does.
"""
function is_stpsf(path::AbstractString)
    isfile(path) || return false
    try
        FITSIO.FITS(path) do f
            h = FITSIO.read_header(f[1])
            return haskey(h, "OVERSAMP") && haskey(h, "DET_YX0")
        end
    catch
        return false
    end
end

# A DET_YX value, "(y, x)", as numbers.
function _det_yx(s, key, path)
    m = s isa AbstractString ? match(r"^\s*\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)\s*$", s) : nothing
    m === nothing && throw(ArgumentError("$path: $key is $(repr(s)), not \"(y, x)\""))
    return (parse(Float64, m[1]), parse(Float64, m[2]))
end

# Name the STPSF release with the fix once stpsf#192 is released (crowdphot/CrowdPhot.jl#62).
"""
    read_stpsf(path; border = 0) -> GriddedPSFModel

An STPSF grid file as a `GriddedPSFModel` of [`ImagePSF`](@ref) nodes, used as the file gives them: each stamp sums to
the oversampling factor squared and is centered on its central sample, as STPSF makes them.  A file of one stamp
(a cube of one, or a 2-D image) is a grid of one node.

The nodes' positions come from the `DET_YX<i>` keys, `(y, x)` in 0-based detector pixels.  STPSF documents that key
`i` is the position of stamp `i`, but since WebbPSF 1.3.0 it writes the stamps sorted by their position's y and then x
while numbering the keys in the order it computed the nodes, x slowest ([stpsf#190](https://github.com/spacetelescope/stpsf/issues/190),
with a fix proposed in [stpsf#192](https://github.com/spacetelescope/stpsf/pull/192)).  `read_stpsf` relies on the stamps' order
instead of the keys' numbers: it sorts the positions by y and then x and pairs them with the stamps in order, as STPSF's
own reader does with that fix.  This reads STPSF's grids from before and after the fix and CrowdPhot's own correctly; grids from
WebbPSF before 1.3.0, whose stamps are in the keys' order, are read wrongly and should be made again.  photutils 3.1
and later pair key `i` with stamp `i`, and so misread STPSF's grids from before the fix.

`border` is the width of a reference-pixel border the detector pixels include and the image does not (4 for
Roman, whose STPSF detector is 4096 pixels across and an L2 image 4088), so a node at detector pixel `p` is at the
image's 1-based pixel `p + 1 - border`.
"""
function read_stpsf(path::AbstractString; border::Integer = 0)
    FITSIO.FITS(path) do f
        h = FITSIO.read_header(f[1])
        haskey(h, "OVERSAMP") || throw(ArgumentError("$path: no OVERSAMP in the primary header: not an STPSF grid"))
        os = Int(h["OVERSAMP"])
        keys_yx = sort!([k for k in keys(h) if occursin(r"^DET_YX\d+$", k)]; by = k -> parse(Int, k[7:end]))
        isempty(keys_yx) && throw(ArgumentError("$path: no DET_YX<i> keys in the primary header: not an STPSF grid"))
        A = read(f[1])
        cube = ndims(A) == 2 ? reshape(A, size(A)..., 1) : A
        ndims(cube) == 3 || throw(ArgumentError("$path: the primary HDU has $(ndims(A)) dimensions, not a cube of stamps"))
        n = size(cube, 3)
        length(keys_yx) == n || throw(ArgumentError("$path: $(length(keys_yx)) DET_YX keys for $n stamps"))
        haskey(h, "NUM_PSFS") && Int(h["NUM_PSFS"]) != n && throw(ArgumentError("$path: NUM_PSFS is $(h["NUM_PSFS"]), but the cube has $n stamps"))
        pos = sort!([_det_yx(h[k], k, path) for k in keys_yx])           # by y, then x: the stamps' order
        T = float(eltype(cube))
        psfs = [ImagePSF(permutedims(T.(view(cube, :, :, i))); oversampling = os) for i in 1:n]
        return GriddedPSFModel(psfs, T[p[1] + 1 - border for p in pos], T[p[2] + 1 - border for p in pos])
    end
end

"""
    write_stpsf(path, psf::GriddedPSFModel; border = 0, window = 0, instrument = "", detector = "", filter = "")
    write_stpsf(path, psf::ImagePSF; position, kw...)

Write `psf` as an STPSF grid, so that STPSF's and photutils' readers read it as they read STPSF's own: the primary
HDU a cube of the node stamps, sorted by the nodes' y and then x, with `OVERSAMP`, `NUM_PSFS`, and each node's
`DET_YX<i>` (in the stamps' order) in 0-based detector pixels, `border` added as [`read_stpsf`](@ref) takes it away.
An `ImagePSF`, the same everywhere on the image, is written as a grid of one node at `position`, a 1-based `(y, x)`
(the image's center, say), still a cube.  The nodes must be `ImagePSF`s of one size, oversampled equally in y and x and
centered on their central sample, as STPSF's are.  `instrument`, `detector` and `filter` go in `INSTRUME`, `DETECTOR`
and `FILTER`, as STPSF writes them, and `window` in `WINDOW`: the half-width (native pixels) of the part of each stamp a
refinement fitted, or 0.  `ORIGIN = 'CrowdPhot'` and `CRPHTVER`, CrowdPhot's version, say what made the file.  The
stamps are written as they are, without renormalizing.
"""
function write_stpsf(path::AbstractString, psf::GriddedPSFModel; border::Integer = 0, window::Real = 0, instrument::AbstractString = "",
                     detector::AbstractString = "", filter::AbstractString = "")
    nodes = psf.psfs
    all(m -> m isa ImagePSF, nodes) || throw(ArgumentError("an STPSF grid holds ImagePSF nodes, not $(eltype(nodes))"))
    sz = size(nodes[1].data); os = nodes[1].oversampling
    for m in nodes
        size(m.data) == sz || throw(ArgumentError("the nodes' stamps differ in size ($(size(m.data)) and $sz)"))
        m.oversampling == os || throw(ArgumentError("the nodes' oversampling differs ($(m.oversampling) and $os)"))
        m.origin == (y = (sz[1] + 1) / 2, x = (sz[2] + 1) / 2) ||
            throw(ArgumentError("a node is centered at $(m.origin), not its central sample $(((sz[1] + 1) / 2, (sz[2] + 1) / 2)), where STPSF's readers put the star"))
    end
    os[1] == os[2] || throw(ArgumentError("STPSF has one OVERSAMP: the oversampling must be the same in y and x, not $os"))
    order = sortperm(collect(zip(psf.grid_y, psf.grid_x)))
    cube = Array{eltype(nodes[1].data)}(undef, sz[2], sz[1], length(nodes))     # FITS axis 1 is the stamp's x
    for (k, i) in enumerate(order)
        cube[:, :, k] .= permutedims(nodes[i].data)
    end
    cards = Tuple{String, Any, String}[("OVERSAMP", os[1], "Oversampling factor of the stamps"),
                                       ("NUM_PSFS", length(nodes), "The total number of fiducial PSFs")]
    for (k, i) in enumerate(order)
        y, x = psf.grid_y[i] - 1 + border, psf.grid_x[i] - 1 + border
        push!(cards, ("DET_YX$(k - 1)", "($(Float64(y)), $(Float64(x)))", "The #$(k - 1) PSF's (y,x) detector pixel position"))
    end
    append!(cards, [("INSTRUME", String(instrument), "Instrument name"), ("DETECTOR", String(detector), "Detector name"),
                    ("FILTER", String(filter), "Filter name"),
                    ("WINDOW", Float64(window), "Half-width (native px) of each stamp's refined part; 0 without refinement"),
                    ("ORIGIN", "CrowdPhot", "the software that made the file"),
                    ("CRPHTVER", string(pkgversion(parentmodule(@__MODULE__))), "CrowdPhot version")])
    header = FITSIO.FITSHeader(String[c[1] for c in cards], Any[c[2] for c in cards], String[c[3] for c in cards])
    FITSIO.FITS(path, "w") do f
        write(f, cube; header)
    end
    return path
end

write_stpsf(path::AbstractString, psf::ImagePSF{T}; position, kw...) where {T} =
    write_stpsf(path, GriddedPSFModel([psf], [T(position[1])], [T(position[2])]); kw...)
