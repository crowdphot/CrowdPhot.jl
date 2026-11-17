# HEALPix in the nested scheme (Górski et al. 2005, ApJ 622, 759), only what covering an area with pixels needs: a
# pixel's center, the pixel holding a direction, and a bound on the pixels' size.  A pixel at `level` has
# `nside = 2^level`; nested numbers that follow one another are neighbors, and a pixel's four children at the next
# level are `4p` to `4p + 3`.  Directions are `(z, phi)`: `z = sin(dec)` and `phi = ra` in radians.

const _JRLL = (2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4)     # each base pixel's ring, in units of nside
const _JPLL = (1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7)     # and its position along the ring, in units of nside/2
const MAX_LEVEL = 29

_check_level(level::Integer) = 0 <= level <= MAX_LEVEL || throw(ArgumentError("a HEALPix level is 0 to $MAX_LEVEL, not $level"))

"The number of HEALPix pixels at `level`: `12 * 4^level`."
healpix_npix(level::Integer) = (_check_level(level); 12 << (2level))

# A face's pixel numbers are its (x, y) coordinates' bits interleaved, x's in the even bits.
function _interleave(ix::Int, iy::Int, level::Int)
    p = 0
    for b in 0:(level - 1)
        p |= ((ix >> b) & 1) << 2b | ((iy >> b) & 1) << (2b + 1)
    end
    return p
end
function _deinterleave(p::Int, level::Int)
    ix = iy = 0
    for b in 0:(level - 1)
        ix |= ((p >> 2b) & 1) << b
        iy |= ((p >> (2b + 1)) & 1) << b
    end
    return ix, iy
end

"""
    healpix_center(level, pixel) -> (z, phi)

The center of the nested HEALPix `pixel` at `level`: `z` the sine of its declination, `phi` its right ascension in
radians, in `[0, 2π)`.
"""
function healpix_center(level::Integer, pixel::Integer)
    _check_level(level)
    0 <= pixel < healpix_npix(level) || throw(ArgumentError("pixel $pixel is not a level-$level HEALPix pixel"))
    level, pixel = Int(level), Int(pixel)
    nside = 1 << level
    npface = nside * nside
    face, ipf = divrem(pixel, npface)
    ix, iy = _deinterleave(ipf, level)
    jr = _JRLL[face + 1] * nside - ix - iy - 1        # the ring, 1 to 4nside - 1
    if jr < nside                                     # north polar cap
        nr, z, kshift = jr, 1 - jr^2 / (3npface), 0
    elseif jr > 3nside                                # south polar cap
        nr = 4nside - jr
        z, kshift = nr^2 / (3npface) - 1, 0
    else                                              # equatorial belt
        nr, z, kshift = nside, (2nside - jr) * 2 / (3nside), (jr - nside) & 1
    end
    jp = (_JPLL[face + 1] * nr + ix - iy + 1 + kshift) ÷ 2
    jp > 4nside && (jp -= 4nside)
    jp < 1 && (jp += 4nside)
    return z, (jp - (kshift + 1) / 2) * (π / 2 / nr)
end

"""
    healpix_pixel(level, z, phi) -> Int

The nested HEALPix pixel at `level` that holds the direction `(z, phi)`: `z` the sine of the declination, `phi` the
right ascension in radians.
"""
function healpix_pixel(level::Integer, z::Real, phi::Real)
    _check_level(level)
    -1 <= z <= 1 || throw(ArgumentError("z = $z is not the sine of a declination"))
    level = Int(level)
    nside = 1 << level
    za = abs(z)
    tt = min(mod(phi, 2π) * (2 / π), prevfloat(4.0))     # in [0, 4): which quarter of the sky, and where in it
    if za <= 2 / 3                                    # equatorial belt
        t1, t2 = nside * (0.5 + tt), nside * z * 0.75
        jp, jm = floor(Int, t1 - t2), floor(Int, t1 + t2)     # the edge lines through the point
        ifp, ifm = jp >> level, jm >> level
        face = ifp == ifm ? (ifp | 4) : ifp < ifm ? ifp : ifm + 8
        ix, iy = jm & (nside - 1), nside - (jp & (nside - 1)) - 1
    else                                              # polar caps
        ntt = min(floor(Int, tt), 3)
        tp = tt - ntt
        tmp = nside * sqrt(3 * (1 - za))
        jp, jm = min(floor(Int, tp * tmp), nside - 1), min(floor(Int, (1 - tp) * tmp), nside - 1)
        face, ix, iy = z >= 0 ? (ntt, nside - jm - 1, nside - jp - 1) : (ntt + 8, jp, jm)
    end
    return face * nside * nside + _interleave(ix, iy, level)
end

"""
    healpix_max_radius(level) -> Float64

The largest angle (radians) between a HEALPix pixel's center and any point of the pixel, at `level`: the angle from
the center of the pixel touching the polar cap's corner to that corner, where pixels are the most distorted.
"""
function healpix_max_radius(level::Integer)
    _check_level(level)
    nside = 1 << level
    t = (1 - 1 / nside)^2
    return _angle(_zphi_vector(2 / 3, π / (4nside)), _zphi_vector(1 - t / 3, 0.0))
end

"""
    healpix_ranges(pixels) -> Vector{UnitRange{Int}}

Nested pixel numbers (any order, repeats allowed) as sorted runs of consecutive numbers.
"""
function healpix_ranges(pixels::AbstractVector{<:Integer})
    runs = UnitRange{Int}[]
    for p in sort(pixels)
        if !isempty(runs) && p == last(runs[end]) + 1
            runs[end] = first(runs[end]):p
        elseif isempty(runs) || p > last(runs[end])
            push!(runs, p:p)
        end
    end
    return runs
end
