# The STScI standard-format ePSF (STDPSF, made by J. Anderson's codes): a FITS file whose primary HDU is a cube of
# stamps at oversampling 4 on a grid of NXPSFS x NYPSFS nodes, at the pixel positions IPSFX01... (x) and JPSFY01... (y).

# The stamp counts of STDPSF files that hold several detectors in one grid, as photutils' reader tells them apart (its
# positions may still increase): ACS/WFC and WFC3/UVIS (90, 56; 2 detectors), WFPC2 (36; 4), and NIRCam SW (200; 8).
const _STDPSF_MULTI_DETECTOR = (36, 56, 90, 200)

# A FITS header's keys in upper case: STDPSF files write some in mixed case (`NXPSFs`), which FITSIO keeps as written.
_upper_header(h) = Dict{String, Any}(uppercase(k) => h[k] for k in keys(h))

"""
    is_stdpsf(path) -> Bool

Whether `path` is a FITS file whose primary header has `NXPSFS`, `NYPSFS` and `IPSFX01`, as an STDPSF file's does (in any
case: the files write some keys in mixed case).
"""
function is_stdpsf(path::AbstractString)
    isfile(path) || return false
    try
        FITSIO.FITS(path) do f
            h = _upper_header(FITSIO.read_header(f[1]))
            return haskey(h, "NXPSFS") && haskey(h, "NYPSFS") && haskey(h, "IPSFX01")
        end
    catch
        return false
    end
end

"""
    read_stdpsf(path; normalize = false) -> GriddedPSFModel

An STDPSF file (STScI's standard-format ePSF, made by J. Anderson's codes) as a `GriddedPSFModel` of
[`ImagePSF`](@ref) nodes.  The header has no oversampling: it is 4, as in every STDPSF file, and photutils' reader
assumes the same.  The nodes are the `NXPSFS x NYPSFS` grid of the x positions `IPSFX01...` and the y positions
`JPSFY01...`, 1-based pixels of the image (as photutils reads them), the stamps in order of y, then x, x fastest.

The stamps are kept in the file's normalization (`normalize = false`, the default), so a flux fitted with them is in the file's
own normalization, which differs between files: Roman's, ACS/WFC's and WFC3/IR's hold unit flux within 5.5 native
pixels of the star (a few percent more in the whole stamp, more in redder filters), ACS/HRC's about unit flux in the
whole stamp.  A loader's calibration of the PSF for total fluxes (`CrowdPhot.calibrate_psf`) sets its own.
`normalize = true` scales each stamp to sum to the oversampling factor squared, as STPSF's ePSFs do, so a flux fitted
with it is the flux within the stamp.  Each stamp is centered as
its maker defines the center, on its central sample: a star at pixel phase 0.5 puts equal flux in the two pixels
either side.

Files that hold several detectors (HST's ACS/WFC, WFC3/UVIS and WFPC2, and JWST's NIRCam short-wavelength module) are
not read: an error says so.  They are told apart as photutils' reader tells them, by their number of stamps (36, 56,
90 or 200), and by node positions that repeat or are listed in other keys.
"""
function read_stdpsf(path::AbstractString; normalize::Bool = false)
    FITSIO.FITS(path) do f
        h = _upper_header(FITSIO.read_header(f[1]))
        (haskey(h, "NXPSFS") && haskey(h, "NYPSFS")) || throw(ArgumentError("$path: no NXPSFS and NYPSFS in the primary header: not an STDPSF file"))
        nx, ny = Int(h["NXPSFS"]), Int(h["NYPSFS"])
        haskey(h, "IPSFX01") || throw(ArgumentError("$path: no IPSFX01 in the primary header: an STDPSF file whose grid is in other keys holds several detectors, which is not supported"))
        key(c, i) = c * lpad(i, 2, '0')
        xs = [Float64(h[key("IPSFX", i)]) for i in 1:nx]
        ys = [Float64(h[key("JPSFY", i)]) for i in 1:ny]
        nx * ny in _STDPSF_MULTI_DETECTOR &&
            throw(ArgumentError("$path: a grid of $nx x $ny nodes is the layout of a file holding several detectors (as photutils reads $(nx * ny) stamps), which is not supported"))
        (all(>(0), diff(xs)) && all(>(0), diff(ys))) ||
            throw(ArgumentError("$path: its node positions do not increase (x $xs, y $ys), as in a file holding several detectors, which is not supported"))
        A = read(f[1])
        cube = ndims(A) == 2 ? reshape(A, size(A)..., 1) : A
        ndims(cube) == 3 || throw(ArgumentError("$path: the primary HDU has $(ndims(A)) dimensions, not a cube of stamps"))
        size(cube, 3) == nx * ny || throw(ArgumentError("$path: $(size(cube, 3)) stamps for a grid of $nx x $ny nodes"))
        s = size(cube, 1)
        (size(cube, 2) == s && isodd(s) && (s - 1) % 4 == 0) ||
            throw(ArgumentError("$path: its stamps are $(size(cube, 1)) x $(size(cube, 2)) samples, not square and a whole number of native pixels at oversampling 4 with a central sample"))
        T = float(eltype(cube))
        psfs = [ImagePSF(permutedims(T.(view(cube, :, :, k))); oversampling = 4, normalize) for k in 1:(nx * ny)]
        # stamp k (from 1) is the node of the ((k - 1) ÷ nx + 1)th y and the ((k - 1) % nx + 1)th x
        return GriddedPSFModel(psfs, T[ys[(k - 1) ÷ nx + 1] for k in 1:(nx * ny)], T[xs[(k - 1) % nx + 1] for k in 1:(nx * ny)])
    end
end
