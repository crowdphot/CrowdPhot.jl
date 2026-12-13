# One Gauss-Newton linearization of the joint problem, streamed into the normal matrix H.
#
# Per (source, image) with a fit stamp, the weighted, column-equilibrated derivatives of the
# model with respect to the *local* parameters (pixel y, x, image flux g f_b) are filled into
# `V[3, S2, stamp]` with column norms `cn[3, stamp]`, exactly as the single-image fitter's
# stamps.  The chain matrix C = d(local)/d(global) = [J 0; 0 g] (J from the PolyMap) maps them
# to the global parameters (u, v, f_band).  Then
#   g     += C' (cn .* V' r)                         per stamp
#   H_ss  += C' (cn cn' .* V_s' V_s) C               own blocks, one work item per source
#   H_ij  += C_i' (cn_i cn_j' .* V_i' V_j) C_j       pair blocks, one work item per pair slot
# so every H and g write is owned by one work item (no atomics).  Images are processed in
# batches bounded by the stamp memory budget.  Pair slots are the source pairs (i < j) whose
# fit stamps can overlap in some image, built on the device from a cell grid (`PairPattern`).

"""
Global index of every (source, image) fit stamp: `pidx[s, e]` (0: none), the inverse
`src`/`img`, and the host range `first[e] + 1 : first[e + 1]` of image `e`'s stamps.
"""
struct StampIndex{MI, VI}
    pidx::MI
    src::VI
    img::VI
    first::Vector{Int}
end

@kernel function stamp_eligible_kernel!(el, @Const(ay), @Const(ax), @Const(mR), d, R)
    t = @index(Global)
    N = size(ay, 1)
    s = (t - 1) % N + 1; e = (t - 1) ÷ N + 1
    a = ay[s, e]; b = ax[s, e]
    ok = (mR[s, e] > 0) & (a + R >= 1) & (a - R <= d.dims[1, e]) & (b + R >= 1) & (b - R <= d.dims[2, e])
    el[s, e] = ifelse(ok, Int32(1), Int32(0))
end

@kernel function stamp_scatter_kernel!(src, img, pidx, @Const(el))
    t = @index(Global)
    N = size(pidx, 1)
    if el[t] > 0
        k = pidx[t]
        src[k] = Int32((t - 1) % N + 1); img[k] = Int32((t - 1) ÷ N + 1)
    else
        pidx[t] = Int32(0)
    end
end

# Per-image stamp counts from the inclusive scan of the column-major (N, E) eligibility.
@kernel function stamp_count_kernel!(counts, @Const(pidx), N)
    e = @index(Global)
    counts[e] = pidx[N, e] - (e > 1 ? pidx[N, e - 1] : zero(eltype(pidx)))
end

# Images in which each source has a stamp.
@kernel function nimg_kernel!(nimg, @Const(pidx))
    s = @index(Global)
    c = Int32(0)
    for e in axes(pidx, 2)
        c += pidx[s, e] > 0
    end
    nimg[s] = c
end

# The stamp index in two halves around the host read of its per-image counts (`counts`, device
# Int32), so `linearize` can read them together with its other sizes.  Counts come from the scan
# rather than `sum!(...; dims)`: Metal compiles its dims reductions anew for every array shape
# (~0.2 s each), and N changes every pass.
function stamp_counts(sc::JointScene, fp::Footprint, fit_rad)
    be = sc.backend; N, E = size(fp.ay)
    N * E < typemax(Int32) || throw(ArgumentError("$N sources x $E images exceed the Int32 stamp index"))
    el = KA.allocate(be, Int32, N, E)
    launch!(stamp_eligible_kernel!, be, N * E, el, fp.ay, fp.ax, fp.mR, sc.dev, Int32(fit_rad))
    pidx = reshape(_scan(vec(el)), N, E)
    counts = KA.zeros(be, Int32, E)
    N > 0 && launch!(stamp_count_kernel!, be, E, counts, pidx, N)
    return (; el, pidx, counts)
end

function stamp_index(sc::JointScene, c, counts::AbstractVector{<:Integer})
    N, E = size(c.el)
    first = cumsum([0; counts])
    src = KA.allocate(sc.backend, Int32, first[end]); img = KA.allocate(sc.backend, Int32, first[end])
    launch!(stamp_scatter_kernel!, sc.backend, N * E, src, img, c.pidx, c.el)
    return StampIndex(c.pidx, src, img, first)
end

# ------------------------------------------------------------------------------------------
# Stamps
# ------------------------------------------------------------------------------------------

# Weighted (dmodel/dy, dmodel/dx, dmodel/dflux) of one stamp pixel (0 outside the image or masked).
@inline function stamp_pixel(d, w, e, m, a, b, R, y::T, x::T, f::T, pc) where {T}
    S = 2R + 1
    gy = a - R + Int32((m - 1) % S); gx = b - R + Int32((m - 1) ÷ S)
    ny = d.dims[1, e]; nx = d.dims[2, e]
    ((1 <= gy <= ny) & (1 <= gx <= nx)) || return zero(T), zero(T), zero(T)
    wq = w[d.dims[3, e] + gy + (gx - 1) * ny]
    wq > 0 || return zero(T), zero(T), zero(T)
    sw = sqrt(wq)
    val, dY, dX = psf_value_grad(d.psf, pc, gy, gx, y, x)
    return sw * f * dY, sw * f * dX, sw * val
end

# One work item per stamp of the batch: fill raw values while accumulating the column norms,
# then rescale in place (the single-image `_equilibrate_star!`, norms floored at eps).
@kernel function fill_kernel!(V, cn, @Const(θ), d, @Const(w), @Const(ay), @Const(ax), @Const(src), @Const(img), k0, R)
    t = @index(Global)
    T = eltype(V)
    k = k0 + t
    s = src[k]; e = img[k]
    _, y, x = source_pixel(d, e, θ[1, s], θ[2, s])
    f = d.ip[IP_SCALE, e] * θ[2 + d.band[e], s]
    pc = psf_context(d.psf, e, y, x)
    a = ay[s, e]; b = ax[s, e]
    c1 = c2 = c3 = zero(T)
    S2 = (2R + 1)^2
    for m in 1:S2
        r1, r2, r3 = stamp_pixel(d, w, e, m, a, b, R, y, x, f, pc)
        V[1, m, t] = r1; V[2, m, t] = r2; V[3, m, t] = r3
        c1 += r1 * r1; c2 += r2 * r2; c3 += r3 * r3
    end
    n1 = max(sqrt(c1), eps(T)); n2 = max(sqrt(c2), eps(T)); n3 = max(sqrt(c3), eps(T))
    cn[1, t] = n1; cn[2, t] = n2; cn[3, t] = n3
    i1 = inv(n1); i2 = inv(n2); i3 = inv(n3)
    for m in 1:S2
        V[1, m, t] *= i1; V[2, m, t] *= i2; V[3, m, t] *= i3
    end
end

"The (i, j) block V_i' V_j of equilibrated stamps over their shared pixels; `(dy, dx)` = anchor_j - anchor_i."
@inline function cross3(V, i, j, dy, dx, R)
    T = eltype(V)
    S = 2R + 1
    c1 = max(-R, dx - R); c2 = min(R, dx + R)
    r1 = max(-R, dy - R); r2 = min(R, dy + R)
    a11 = a21 = a31 = a12 = a22 = a32 = a13 = a23 = a33 = zero(T)
    for ox in c1:c2
        mi0 = (ox + R) * S + R + 1
        mj0 = (ox - dx + R) * S - dy + R + 1
        for oy in r1:r2
            mi = mi0 + oy; mj = mj0 + oy
            x1 = V[1, mi, i]; x2 = V[2, mi, i]; x3 = V[3, mi, i]
            y1 = V[1, mj, j]; y2 = V[2, mj, j]; y3 = V[3, mj, j]
            a11 = muladd(x1, y1, a11); a21 = muladd(x2, y1, a21); a31 = muladd(x3, y1, a31)
            a12 = muladd(x1, y2, a12); a22 = muladd(x2, y2, a22); a32 = muladd(x3, y2, a32)
            a13 = muladd(x1, y3, a13); a23 = muladd(x2, y3, a23); a33 = muladd(x3, y3, a33)
        end
    end
    return SMatrix{3, 3, T}(a11, a21, a31, a12, a22, a32, a13, a23, a33)
end

# d(local y, x, flux)/d(global u, v, f_band) of source s in image e.
@inline function chain(d, θ, s, e)
    T = eltype(θ)
    _, _, _, yu, yv, xu, xv = source_pixel(d, e, θ[1, s], θ[2, s])
    return SMatrix{3, 3, T}(yu, xu, zero(T), yv, xv, zero(T), zero(T), zero(T), d.ip[IP_SCALE, e])
end

@inline cnvec(cn, t) = SVector(cn[1, t], cn[2, t], cn[3, t])

# Gradient and own block of source s from every image of the batch, in image order.
@kernel function own_kernel!(g, Hd, @Const(V), @Const(cn), @Const(r), @Const(θ), d, @Const(ay), @Const(ax), @Const(pidx),
                             e0, nb, k0, R)
    s = @index(Global)
    T = eltype(V)
    S = 2R + 1
    for e in (e0 + 1):(e0 + nb)
        k = pidx[s, e]
        k > 0 || continue
        t = k - k0
        a = ay[s, e]; b = ax[s, e]; ny = d.dims[1, e]; nx = d.dims[2, e]; off = d.dims[3, e]
        z1 = z2 = z3 = zero(T)
        m = 0
        for kx in 1:S, ky in 1:S
            m += 1
            gy = a - R + ky - 1; gx = b - R + kx - 1
            ((1 <= gy <= ny) & (1 <= gx <= nx)) || continue
            rq = r[off + gy + (gx - 1) * ny]
            z1 += V[1, m, t] * rq; z2 += V[2, m, t] * rq; z3 += V[3, m, t] * rq
        end
        c = cnvec(cn, t)
        C = chain(d, θ, s, e)
        gl = C' * (c .* SVector(z1, z2, z3))
        G = C' * ((c * c') .* cross3(V, t, t, 0, 0, R)) * C
        ix = (1, 2, 2 + Int(d.band[e]))
        for q in 1:3
            g[ix[q], s] += gl[q]
            for p in 1:3
                Hd[ix[p], ix[q], s] += G[p, q]
            end
        end
    end
end

# grad_support = :model: each source's gradient and own H block from its model box beyond its fit stamp (all of the box where
# the source has no stamp in the image), over the cost's mask: pixels the cost sees but the stamps do not.  `r` is the weighted
# residual.  `_wing_sum` covers box pixels m0, m0 + step, ... of source s in image e and returns the local (y, x, flux) sums
# Σ v r and the upper triangle of Σ v vᵀ.
@inline function _wing_sum(r, mask, θ, d, w, ay, ax, mR, pidx, s, e, R, m0, step)
    T = eltype(θ)
    z1 = z2 = z3 = zero(T)
    h11 = h12 = h13 = h22 = h23 = h33 = zero(T)
    Rm = Int32(mR[s, e])
    Rm > 0 || return z1, z2, z3, h11, h12, h13, h22, h23, h33
    _, y, x = source_pixel(d, e, θ[1, s], θ[2, s])
    f = d.ip[IP_SCALE, e] * θ[2 + d.band[e], s]
    pc = psf_context(d.psf, e, y, x)
    a = ay[s, e]; b = ax[s, e]; S = 2Rm + Int32(1)
    own = pidx[s, e] > 0
    ny = d.dims[1, e]; nx = d.dims[2, e]; off = d.dims[3, e]
    m = m0
    while m <= S * S
        dy = Int32((m - 1) % S) - Rm; dx = Int32((m - 1) ÷ S) - Rm
        gy = a + dy; gx = b + dx
        if !(own & (abs(dy) <= R) & (abs(dx) <= R)) & (1 <= gy <= ny) & (1 <= gx <= nx)
            q = off + gy + (gx - 1) * ny
            if mask[q]
                rq = r[q]
                v1, v2, v3 = stamp_pixel(d, w, e, m, a, b, Rm, y, x, f, pc)
                z1 += v1 * rq; z2 += v2 * rq; z3 += v3 * rq
                h11 += v1 * v1; h12 += v1 * v2; h13 += v1 * v3; h22 += v2 * v2; h23 += v2 * v3; h33 += v3 * v3
            end
        end
        m += step
    end
    return z1, z2, z3, h11, h12, h13, h22, h23, h33
end

# Add the local sums of source s in image e to its gradient and raw own H block through the chain rule (as `own_kernel!`).
@inline function _wing_add!(g, Hd, θ, d, s, e, z1, z2, z3, h11, h12, h13, h22, h23, h33)
    C = chain(d, θ, s, e)
    gl = C' * SVector(z1, z2, z3)
    G = C' * SMatrix{3, 3}(h11, h12, h13, h12, h22, h23, h13, h23, h33) * C
    ix = (1, 2, 2 + Int(d.band[e]))
    for q in 1:3
        g[ix[q], s] += gl[q]
        for p in 1:3
            Hd[ix[p], ix[q], s] += G[p, q]
        end
    end
    return nothing
end

# CPU: one work item per source, over every image.
@kernel function wing_rows_kernel!(g, Hd, @Const(r), @Const(mask), @Const(θ), d, @Const(w), @Const(ay), @Const(ax), @Const(mR), @Const(pidx), E, R)
    s = @index(Global)
    for e in 1:E
        z1, z2, z3, h11, h12, h13, h22, h23, h33 = _wing_sum(r, mask, θ, d, w, ay, ax, mR, pidx, s, e, R, 1, 1)
        h11 + h22 + h33 > 0 && _wing_add!(g, Hd, θ, d, s, e, z1, z2, z3, h11, h12, h13, h22, h23, h33)
    end
end

# GPU: image e only, one workgroup of BOX_GROUP lanes per source striding over its box (as `box_groups_kernel!`), summed in
# local memory (the tree assumes BOX_GROUP = 64); one lane adds, and each source is one group's, so no atomics.
BOX_GROUP == 64 || error("wing_groups_kernel!'s reduction assumes BOX_GROUP = 64, got $BOX_GROUP")
@kernel function wing_groups_kernel!(g, Hd, @Const(r), @Const(mask), @Const(θ), d, @Const(w), @Const(ay), @Const(ax), @Const(mR), @Const(pidx), e, R)
    li = @index(Local); s = @index(Group)
    sh = @localmem eltype(g) (9, BOX_GROUP)
    v = _wing_sum(r, mask, θ, d, w, ay, ax, mR, pidx, s, e, R, li, BOX_GROUP)
    for k in 1:9; sh[k, li] = v[k]; end
    @synchronize
    li <= 32 && (for k in 1:9; sh[k, li] += sh[k, li + 32]; end)
    @synchronize
    li <= 16 && (for k in 1:9; sh[k, li] += sh[k, li + 16]; end)
    @synchronize
    li <= 8 && (for k in 1:9; sh[k, li] += sh[k, li + 8]; end)
    @synchronize
    li <= 4 && (for k in 1:9; sh[k, li] += sh[k, li + 4]; end)
    @synchronize
    li <= 2 && (for k in 1:9; sh[k, li] += sh[k, li + 2]; end)
    @synchronize
    if li == 1
        t = ntuple(k -> sh[k, 1] + sh[k, 2], Val(9))
        t[4] + t[7] + t[9] > 0 && _wing_add!(g, Hd, θ, d, s, e, t...)
    end
end

# Pair blocks: one work item per stored slot q = (row[q], nbr[q]), over the batch's images.
@kernel function pair_kernel!(Ho, @Const(V), @Const(cn), @Const(θ), d, @Const(ay), @Const(ax), @Const(pidx), @Const(row), @Const(nbr),
                              e0, nb, k0, R)
    q = @index(Global)
    i = row[q]; j = nbr[q]
    for e in (e0 + 1):(e0 + nb)
        ki = pidx[i, e]; kj = pidx[j, e]
        ((ki > 0) & (kj > 0)) || continue
        dy = ay[j, e] - ay[i, e]; dx = ax[j, e] - ax[i, e]
        ((abs(dy) <= 2R) & (abs(dx) <= 2R)) || continue
        ti = ki - k0; tj = kj - k0
        G = chain(d, θ, i, e)' * ((cnvec(cn, ti) * cnvec(cn, tj)') .* cross3(V, ti, tj, dy, dx, R)) * chain(d, θ, j, e)
        ix = (1, 2, 2 + Int(d.band[e]))
        for c in 1:3, r in 1:3
            Ho[ix[r], ix[c], q] += G[r, c]
        end
    end
end

# ------------------------------------------------------------------------------------------
# Pair pattern
# ------------------------------------------------------------------------------------------

"""
Source pairs `i < j` whose fit stamps can overlap in some image, as CSR (`ptr`, `nbr`) by row,
with each slot's row (`row`) and the transposed index (`cptr`, `cslot`) the gather SpMV reads.
"""
struct PairPattern{VI}
    ptr::VI
    nbr::VI
    row::VI
    cptr::VI
    cslot::VI
    np::Int
end

"""
    pair_reach(sc, R) -> Float64

Chebyshev frame distance beyond which two sources' `(2R+1)^2` stamps overlap in no image:
anchors differ by at most `2R` per axis and rounding adds up to 1 px, so `(2R+1)` pixels
times the largest frame step per pixel (`‖J⁻¹‖∞`, sampled over each PolyMap's footprint).
"""
function pair_reach(sc::JointScene, R)
    jmax = 0.0
    for m in sc.maps
        for u in range(m.bbox[1], m.bbox[2]; length = 9), v in range(m.bbox[3], m.bbox[4]; length = 9)
            _, _, J = m(u, v)
            jmax = max(jmax, opnorm(inv(J), Inf))
        end
    end
    return (2R + 1) * jmax * 1.01
end

"""
    pair_bounds(sc, R) -> (; J, thr)

The test that keeps a pair within `pair_reach` only where the two `(2R+1)^2` stamps can overlap in some image: per map,
its Jacobian `J̄ = d(y, x)/d(u, v)` at its footprint's center (columns of the device `4 x E` matrix `J`, column-major)
and `thr`, the bound on `‖J̄ Δ‖∞` for frame offsets Δ.  Stamps overlap only if `‖J Δ‖∞ <= 2R + 1` at the image's
local J, so then `‖J̄ Δ‖∞ <= ‖J̄ J⁻¹‖∞ (2R + 1)`: `thr` takes that factor's largest over the footprint, sampled as
`pair_reach` samples it.  shortcut: a sampled maximum and a local Jacobian, not a certified bound: a map whose
Jacobian swings between samples (far beyond a detector's distortion) can lose a pair whose stamps barely meet, a coupling
left out of the passes' steps and the errors; a bound from the map's polynomial coefficients if such maps ever matter.
`pair_reach`'s square alone is the rotated stamp's bounding box, twice its area at 45 degrees: the pairs beyond the
stamps hold zero H blocks.
"""
function pair_bounds(sc::JointScene{T}, R) where {T}
    E = length(sc.maps); Jb = zeros(4, E); thr = zeros(E)
    for (e, m) in enumerate(sc.maps)
        _, _, J0 = m((m.bbox[1] + m.bbox[2]) / 2, (m.bbox[3] + m.bbox[4]) / 2)
        c = 0.0
        for u in range(m.bbox[1], m.bbox[2]; length = 9), v in range(m.bbox[3], m.bbox[4]; length = 9)
            _, _, J = m(u, v)
            c = max(c, opnorm(J0 / J, Inf))
        end
        Jb[:, e] .= vec(J0); thr[e] = (2R + 1) * c * 1.01
    end
    return (; J = to_device(sc.backend, T, Jb), thr = to_device(sc.backend, T, thr))
end

# whether frame offset (du, dv) passes some map's bound (`pair_bounds`); no maps, every offset
@inline function stamps_meet(du, dv, Jb, thr)
    length(thr) == 0 && return true
    for e in eachindex(thr)
        max(abs(Jb[1, e] * du + Jb[3, e] * dv), abs(Jb[2, e] * du + Jb[4, e] * dv)) <= thr[e] && return true
    end
    return false
end

# The pattern is built on the device (adapted from the solver study's `pattern_dev.jl`): the cell
# grid of `cell_grid` (neighbors.jl) over the sources, a count and then a write of each source's
# candidates in its 3x3 cells, and the transposed index.  Atomics make the slot order run-dependent,
# so each row and each column segment is then insertion-sorted (they are a few entries long): the
# result is deterministic and identical to a serial build, with sorted rows (`hblock` relies on that).

@inline is_pair(j, i, ui, vi, θ, h, Jb, thr) = (j > i) && ((abs(θ[1, j] - ui) <= h) & (abs(θ[2, j] - vi) <= h)) && stamps_meet(θ[1, j] - ui, θ[2, j] - vi, Jb, thr)

# Count (`write = false`) or write (`true`) source i's candidates j > i in its 3x3 cells.
@kernel function pair_scan_kernel!(cnt, nbr, row, ccol, @Const(ptr), @Const(θ), @Const(cell), @Const(cstart), @Const(order), cg, h, @Const(Jb), @Const(thr), write::Bool)
    i = @index(Global)
    ui = θ[1, i]; vi = θ[2, i]
    nu = Int32(cg[4]); nv = Int32(cg[5])
    c = cell[i] - Int32(1); a = c % nu; b = c ÷ nu
    n = Int32(0); k = write ? ptr[i] : Int32(0)
    if c >= 0                                      # cell 0: a non-finite position, no pairs
        for db in Int32(-1):Int32(1), da in Int32(-1):Int32(1)
            cc = grid_cell_index(a + da, b + db, nu, nv)
            cc == 0 && continue
            for q in cstart[cc]:(cstart[cc + 1] - Int32(1))
                j = order[q]
                is_pair(j, i, ui, vi, θ, h, Jb, thr) || continue
                if write
                    nbr[k] = j; row[k] = i
                    Atomix.@atomic ccol[j + 1] += Int32(1)
                    k += Int32(1)
                else
                    n += Int32(1)
                end
            end
        end
    end
    write || (cnt[i + 1] = n)
end

@kernel function col_scatter_kernel!(cslot, cfill, @Const(nbr), @Const(cptr))
    q = @index(Global)
    j = nbr[q]
    k = Atomix.@atomic cfill[j] += Int32(1)
    cslot[cptr[j] + k - Int32(1)] = q
end

"""
    PairPattern(be, θ, h; ext = nothing, bounds = nothing) -> PairPattern

Source pairs `i < j` within Chebyshev frame distance `h` of each other (positions are rows 1-2 of
the device `P x N` matrix `θ`; non-finite positions get no pairs), and, given `bounds` (`pair_bounds`'s), whose offset
passes some map's bound.  The cell grid spans
`[0.5, ext + 0.5]` per axis when the frame size `ext = (ny, nx)` is given (positions outside
clamp into edge cells, which still finds every pair since the true distance is tested), else the
sources' bounding box (four extra host reads).  One host synchronization, to size the pair
arrays; `linearize` runs the two halves (`pair_count`, `pair_fill`) around its single read.
"""
function PairPattern(be, θ::AbstractMatrix, h::Real; ext = nothing, bounds = nothing)
    c = pair_count(be, θ, h, ext; bounds)
    N = size(θ, 2)
    np = N > 0 ? Int(Array(view(c.ptr, (N + 1):(N + 1)))[1]) - 1 : 0
    return pair_fill(be, θ, c, np)
end

# The cell grid and each row's pair count and start (`ptr`); no host read beyond the bounding box
# when `ext` is not given.
function pair_count(be, θ::AbstractMatrix, h::Real, ext; bounds = nothing)
    N = size(θ, 2); hT = eltype(θ)(h)
    g = cell_grid(be, θ, h, ext)
    Jb, thr = bounds === nothing ? (KA.zeros(be, eltype(θ), 4, 0), KA.zeros(be, eltype(θ), 0)) : (bounds.J, bounds.thr)
    cnt = KA.zeros(be, Int32, N + 1)
    launch!(pair_scan_kernel!, be, N, cnt, cnt, cnt, cnt, cnt, θ, g.cell, g.cstart, g.order, g.cg, hT, Jb, thr, false)
    return (; g.cell, g.cstart, g.order, g.cg, h = hT, Jb, thr, cnt, ptr = _scan_from_one(cnt))
end

# The pair arrays for `np` pairs (read from `c.ptr[N + 1] - 1`), written, row-sorted and transposed.
function pair_fill(be, θ::AbstractMatrix, c, np::Integer)
    N = size(θ, 2)
    # the Int32 scan wraps silently past typemax: the total again from the counts, in Int64 (c.cnt[1] is the scan's 1)
    total = sum(Int64, c.cnt) - 1
    total < typemax(Int32) || throw(ArgumentError("$total source pairs exceed the Int32 pair index; tile the frame"))
    ccol = KA.zeros(be, Int32, N + 1); cfillc = KA.zeros(be, Int32, N)
    nbr = KA.allocate(be, Int32, np); row = KA.allocate(be, Int32, np); cslot = KA.allocate(be, Int32, np)
    launch!(pair_scan_kernel!, be, N, c.cnt, nbr, row, ccol, c.ptr, θ, c.cell, c.cstart, c.order, c.cg, c.h, c.Jb, c.thr, true)
    launch!(segment_sort_kernel!, be, N, nbr, c.ptr)                         # rows: row[] is unaffected
    cptr = _scan_from_one(ccol)
    launch!(col_scatter_kernel!, be, np, cslot, cfillc, nbr, cptr)
    launch!(segment_sort_kernel!, be, N, cslot, cptr)
    return PairPattern(c.ptr, nbr, row, cptr, cslot, np)
end

# ------------------------------------------------------------------------------------------
# Linearization
# ------------------------------------------------------------------------------------------

"""
The normal equations at one θ: raw gradient `g` (`P x N`), the equilibration `D` (`P x N`,
`sqrt(diag H)` or 1 without data), the equilibrated own blocks `Hd` (`P x P x N`) and pair
blocks `Ho` (`P x P x np`), the raw diagonal `hdiag`, and the cost.  `nimg[s]` counts the
images in which source `s` has a fit stamp.
"""
struct Linearization{M, A3, MI, VI, PP}
    g::M
    D::M
    hdiag::M
    Hd::A3
    Ho::A3
    pat::PP
    cost::Float64
    fp::Footprint{MI}
    nimg::VI
end

# Every device array of `lin`, returned now: a GPU array's memory is otherwise held until the GC finalizes it,
# which host memory pressure barely drives (a no-op on the CPU).  Only after a synchronization (any host read).
free!(lin::Linearization) = foreach(KA.unsafe_free!, (lin.g, lin.D, lin.hdiag, lin.Hd, lin.Ho, lin.nimg, lin.fp.ay, lin.fp.ax, lin.fp.mR,
                                                     lin.pat.ptr, lin.pat.nbr, lin.pat.row, lin.pat.cptr, lin.pat.cslot))

@kernel function equilibrate_own_kernel!(D, hdiag, Hd)
    s = @index(Global)
    T = eltype(D)
    P = size(D, 1)
    for k in 1:P
        h = Hd[k, k, s]
        hdiag[k, s] = h
        D[k, s] = h > 0 ? sqrt(h) : one(T)
    end
    for c in 1:P, r in 1:P
        Hd[r, c, s] /= D[r, s] * D[c, s]
    end
end

# Fixed positions (`JointLoopOptions(initial_fixed_positions)`): the (u, v) of a source with `fixed[s] != 0` leave the
# equilibrated system exactly.  Its gradient entries are zero, its own block's position rows and columns the identity,
# and its raw diagonal 0 (so the error estimates leave the coordinates out, for it and as a neighbor); every pair
# block loses those rows where it is the row source and those columns where it is the column source, since CG reads
# both `Ho` and its transpose.  CG from x = 0 then keeps the position entries at exactly 0.
@kernel function fix_own_kernel!(g, Hd, hdiag, @Const(fixed))
    s = @index(Global)
    if fixed[s] != 0
        T = eltype(Hd); P = size(Hd, 1)
        for k in 1:2
            g[k, s] = zero(T); hdiag[k, s] = zero(T)
            for c in 1:P
                Hd[k, c, s] = zero(T); Hd[c, k, s] = zero(T)
            end
            Hd[k, k, s] = one(T)
        end
    end
end

@kernel function fix_pair_kernel!(Ho, @Const(row), @Const(nbr), @Const(fixed))
    q = @index(Global)
    T = eltype(Ho); P = size(Ho, 1)
    if fixed[row[q]] != 0
        for c in 1:P, k in 1:2; Ho[k, c, q] = zero(T); end
    end
    if fixed[nbr[q]] != 0
        for k in 1:2, r in 1:P; Ho[r, k, q] = zero(T); end
    end
end

"Remove the fixed sources' positions from `lin` (`fixed`: a device vector, nonzero for a fixed source; `nothing`: none)."
function fix_positions!(lin::Linearization, fixed, be)
    fixed === nothing && return lin
    N = size(lin.g, 2); np = size(lin.Ho, 3)
    N > 0 && launch!(fix_own_kernel!, be, N, lin.g, lin.Hd, lin.hdiag, fixed)
    np > 0 && launch!(fix_pair_kernel!, be, np, lin.Ho, lin.pat.row, lin.pat.nbr, fixed)
    return lin
end

@kernel function equilibrate_pair_kernel!(Ho, @Const(D), @Const(row), @Const(nbr))
    q = @index(Global)
    P = size(D, 1)
    i = row[q]; j = nbr[q]
    for c in 1:P, r in 1:P
        Ho[r, c, q] /= D[r, i] * D[c, j]
    end
end

"""
Device buffers reused across linearizations and trials: the per-pixel model, weighted residual
and cost mask, and the cost's per-workgroup partial sums (`cost_parts`).  `bkg`, when given, is a
per-pixel background the fit data is `sc.data - bkg` against (the loop keeps `sc.data` raw and
its background here, rather than a background-subtracted copy).
`stamp_budget` bytes bound the stamp array; batches split at image boundaries.
"""
struct LinearizeWork{V, VB, VP, BK}
    model::V
    resid::V
    mask::VB
    part::VP
    bkg::BK
end

LinearizeWork(sc::JointScene{T}; bkg = nothing) where {T} =
    LinearizeWork(KA.zeros(sc.backend, T, length(sc.data)), KA.zeros(sc.backend, T, length(sc.data)), KA.zeros(sc.backend, Bool, length(sc.data)),
                  cost_parts(sc.backend, T), bkg)

"""
    linearize(sc, θ, rt, work; fit_rad, stamp_budget = 100_000_000, grad_support = :fit) -> Linearization

Footprint, cost support and residual, stamps, gradient and equilibrated H at `θ`; with
`grad_support = :model` the gradient and each source's own H block also cover its model box beyond
its stamp (`JointFitOptions`).  `work.model`
holds the model at `θ` and `work.resid` the weighted residual on return.  One host
synchronization: the per-image stamp counts, the pair count and the cost partials are read
together.
"""
function linearize(sc::JointScene{T}, θ::AbstractMatrix{T}, rt::RadiusTable, work::LinearizeWork; fit_rad::Integer,
        stamp_budget::Integer = 100_000_000, grad_support::Symbol = :fit) where {T}
    grad_support in (:fit, :model) || throw(ArgumentError("grad_support must be :fit or :model, got :$grad_support"))
    be = sc.backend; P, N = size(θ); E = nimages(sc); R = Int32(fit_rad)
    fp = footprint(sc, θ, rt)
    fit_mask!(work.mask, sc, fp, R)
    render!(work.model, sc, θ, fp)
    cost_partials!(work.resid, sc, work.model, work.mask, work.part, work.bkg)
    stc = stamp_counts(sc, fp, R)
    pc = pair_count(be, θ, pair_reach(sc, R), (sc.frame.ny, sc.frame.nx); bounds = pair_bounds(sc, R))
    # the one read: [stamp counts; ptr[N + 1]; the cost partials' bits]
    pbits = reinterpret(Int32, work.part)
    stage = KA.allocate(be, Int32, E + 1 + length(pbits))
    copyto!(view(stage, 1:E), stc.counts); copyto!(view(stage, (E + 1):(E + 1)), view(pc.ptr, (N + 1):(N + 1)))
    copyto!(view(stage, (E + 2):length(stage)), pbits)
    hs = Array(stage)
    cost = sum(Float64, reinterpret(T, hs[(E + 2):end]))
    si = stamp_index(sc, stc, view(hs, 1:E))
    pat = pair_fill(be, θ, pc, Int(hs[E + 1]) - 1)
    g = KA.zeros(be, T, P, N); Hd = KA.zeros(be, T, P, P, N); Ho = KA.zeros(be, T, P, P, pat.np)
    S2 = (2R + 1)^2
    nmax = max(stamp_budget ÷ (3 * S2 * sizeof(T)), maximum(diff(si.first)))
    V = KA.allocate(be, T, 3, S2, min(nmax, si.first[end])); cn = KA.allocate(be, T, 3, size(V, 3))
    e0 = 0
    while e0 < E
        nb = 1                                     # grow the batch while its stamps fit
        while e0 + nb < E && si.first[e0 + nb + 2] - si.first[e0 + 1] <= nmax
            nb += 1
        end
        k0 = si.first[e0 + 1]; ns = si.first[e0 + nb + 1] - k0
        launch!(fill_kernel!, be, ns, V, cn, θ, sc.dev, sc.weight, fp.ay, fp.ax, si.src, si.img, k0, R)
        launch!(own_kernel!, be, N, g, Hd, V, cn, work.resid, θ, sc.dev, fp.ay, fp.ax, si.pidx, e0, nb, k0, R)
        launch!(pair_kernel!, be, pat.np, Ho, V, cn, θ, sc.dev, fp.ay, fp.ax, si.pidx, pat.row, pat.nbr, e0, nb, k0, R)
        e0 += nb
    end
    if grad_support === :model && N > 0
        if is_cpu(be)
            launch!(wing_rows_kernel!, be, N, g, Hd, work.resid, work.mask, θ, sc.dev, sc.weight, fp.ay, fp.ax, fp.mR, si.pidx, E, R)
        else
            for e in 1:E
                wing_groups_kernel!(be, BOX_GROUP)(g, Hd, work.resid, work.mask, θ, sc.dev, sc.weight, fp.ay, fp.ax, fp.mR, si.pidx, Int32(e), R;
                                                   ndrange = BOX_GROUP * N)
            end
        end
    end
    D = KA.allocate(be, T, P, N); hdiag = KA.allocate(be, T, P, N)
    launch!(equilibrate_own_kernel!, be, N, D, hdiag, Hd)
    launch!(equilibrate_pair_kernel!, be, pat.np, Ho, D, pat.row, pat.nbr)
    nimg = KA.allocate(be, Int32, N)
    launch!(nimg_kernel!, be, N, nimg, si.pidx)
    # the stamps (up to stamp_budget) and indices are scratch: a GPU array's memory is otherwise held until the GC finalizes it
    KA.synchronize(be)
    foreach(KA.unsafe_free!, (V, cn, stage, stc.el, stc.counts, si.pidx, si.src, si.img, pc.cnt, pc.cell, pc.cstart, pc.order))
    return Linearization(g, D, hdiag, Hd, Ho, pat, cost, fp, nimg)
end
