# Background covariance and PSF-model error in the finalize step (`JointLoopOptions`' `background_covariance`).  After
# the final linearization, each source gets one Gauss-Newton step of its position and fluxes,
# with its neighbors held fixed, against the final residual weighted by the pixel noise plus these terms, and its
# covariance gains what they add.  Design and validation: the background-covariance report
# (experiments/multi-image/background_covariance).  Everything here runs on the host, whatever the backend.
#
# Background covariance.  Each band's background error is one field on the frame, of covariance
# K(r) = a A(r) + b exp(-r²/2ℓ²) in band flux per frame pixel, with A the band's mean PSF autocorrelation and (a, b, ℓ)
# per frame mesh cell.  A native pixel of image e sees the field times its loading s_e Ω_e/Ω_frame (flux scale and pixel
# area).  The estimate uses the covariances between a band's images, resampled to the frame by drizzle a strip of cell
# rows at a time: their pixel noise is independent, and so is any PSF-model error the images do not share, so they
# measure the field without a mask; each pixel pair counts by the inverse variances of its two resampled residuals, so
# the noisy pixels of bright stars count little.  Cells too few image pairs cover take the covering images' own
# single-image estimates, which keep that estimator's mask.  The per-source solve represents the field at frame nodes about
# the source (Catmull-Rom taps) and solves a Galerkin projection on a Krylov subspace grown from the source's
# derivatives and their preconditioned images, adding the preconditioned residual until each band's flux error is
# certified within `background_covariance_tol` of full GLS: with A = I + C̃, P = I + LL' ⪯ A built from the templates'
# leading eigenmodes, and E = B̃ - A X_k, H_k ⪯ H ⪯ H_k + E'P⁻¹E.  Its covariance is H_k⁻¹ exactly, whatever k.
#
# Precision.  The solve's working arrays and the cross-image estimate's per-cell sums are in the scene's element type
# (Float32 was validated against Float64 and dense GLS on real problems: the report's Float32 appendix); the per-source
# results combined over bands, their inversions and the certificate's 3x3 algebra are Float64.
#
# PSF-model error.  ε_b² Σ_j (f_j P_j)² added to each pixel's variance, ε_b² regressed from the residual where the models
# are bright: a diagonal term, so it only reweights the pixels.  Alone it barely changes the errors' calibration (the
# missing background covariance dominates) and its reweighting moves fluxes more; with it, it calibrates bright cores
# and their neighbors, so the two come together.

const _BC_KCAP = 30                                  # Krylov columns per band at most; a band stopping there is flagged 1
const _BC_PRANK = 8                                 # eigenmodes per node template in the solve's preconditioner, at most
const _BC_ELLS = (1 / 3, 2 / 3, 4 / 3, 8 / 3, 16 / 3)    # the smooth term's ℓ grid, in units of 2 L_f (the single-image grid)
const _BC_LAGDIRS = ((1, 0), (0, 1), (1, 1), (1, -1))    # lags measured: along the axes and diagonals
# The difference of two images' drizzle position errors, per axis: each is the sum of two uniforms over a pixel
# (variance 1/6), so the difference has variance 1/3, here as three points of that variance.
const _BC_BLUR = ((-1.0, 1 / 6), (0.0, 2 / 3), (1.0, 1 / 6))

"Per band: the frame mesh's covariance (`il = 0`: no estimate at the cell), its noise scale, and the node templates."
struct BandCovariance
    box::Int
    a::Matrix{Float64}
    b::Matrix{Float64}
    il::Matrix{Int8}                # index of ℓ in `ells`
    σpix::Matrix{Float64}           # the background's noise per frame pixel, band units
    ells::Vector{Float64}
    A::Matrix{Float64}              # PSF-ACF term on the (2H+1)² node grid, clipped positive semidefinite
    G::Vector{Matrix{Float64}}      # smooth term at each ℓ
    UA::Matrix{Float64}             # leading eigenmodes of A, scaled by √eigenvalue: UA UA' ⪯ A (the preconditioner)
    UG::Vector{Matrix{Float64}}     # the same for each G
end

# The leading eigenmodes of a positive semidefinite template (at most _BC_PRANK, those above 1e-3 of the largest), scaled by
# √eigenvalue: U U' ⪯ M, since the modes left out are nonnegative.
function _bc_lowrank(vals, vecs)
    idx = sortperm(vals; rev = true); top = max(vals[idx[1]], 0.0)
    keep = [i for i in idx[1:min(end, _BC_PRANK)] if vals[i] > 1e-3 * top]
    return vecs[:, keep] .* sqrt.(vals[keep])'
end

_host(x) = x isa Array ? x : Array(x)
_bc_cell(box, n, u) = clamp(fld(round(Int, u) - 1, box) + 1, 1, cld(n, box))

# The radial profile r -> f(r) from points (rs, vs), linear between them and 0 beyond the last.
_profile(rs, vs) = r -> (r >= rs[end] ? 0.0 : (i = searchsortedlast(rs, r); i < 1 ? vs[1] : vs[i] + (vs[i + 1] - vs[i]) * (r - rs[i]) / (rs[i + 1] - rs[i])))

# Image e's PSF autocorrelation table (1 at lag 0) at its center, averaged in rings of 1/4 native px, radii scaled by
# `js` (frame px per native px): (rs, vs).
function _acf_rings(A, js)
    c = size(A, 1) ÷ 2 + 1; La = c - 1
    nb = floor(Int, La * sqrt(2) / 0.25) + 2
    acc = zeros(nb); n = zeros(nb); rr = zeros(nb)
    for dx in -La:La, dy in -La:La
        r = hypot(dy, dx); k = floor(Int, r / 0.25) + 1
        acc[k] += A[c + dy, c + dx]; n[k] += 1; rr[k] += r
    end
    keep = n .> 0
    vs = acc[keep] ./ n[keep]
    return rr[keep] ./ n[keep] .* js, vs ./ vs[1]
end

_bc_blurred(f, lags) = [sum(wa * wb * f(hypot(dy + qa, dx + qb)) for (qa, wa) in _BC_BLUR, (qb, wb) in _BC_BLUR) for (dy, dx) in lags]

# One image's residual resampled by drizzle onto rows row0:row0 + nr - 1 of the frame: band flux per frame pixel
# (value) and its inverse variance (0 where no usable input pixel reaches the node).
@kernel function bc_strip_kernel!(val, om, d, inp, e, row0, nr, p, ωs)
    t = @index(Global)
    T = eltype(val)
    i = (t - 1) % nr + 1; j = (t - 1) ÷ nr + 1
    W, S, V, _, _, _, _, _ = _drop_sums(d, e, T(row0 + i - 1), T(j), one(T), p, inp, Val(:input), Val((:residual,)), Val(false), nothing, nothing)
    ok = (W > 0) & (V > 0)
    # the resampled value's inverse variance (its variance is V/W²), as W (W/V): W² alone can leave Float32's range
    # ωs: the band's 1/ω_ref, so that products of two ω and their cell sums stay within Float32's range
    q = ok ? (W * ωs) * (W / V) : zero(T); x = ok ? S[1] / W : zero(T)
    # both zero where either is unusable: the pair sums multiply them without a branch
    good = isfinite(q) & isfinite(x)
    @inbounds val[i, j] = good ? x : zero(T)
    @inbounds om[i, j] = good ? q : zero(T)
end

# Image e's geometry at its center and its PSF's width and autocorrelation: frame px per native px (js), the loading
# s_e/|det J|, the lag range L_f (native px), the ACF table's preparation and its table at the center.
function _bc_geometry(st, d, e, R, ::Type{T}) where {T}
    m = st.sc.maps[e]; uc = (m.bbox[1] + m.bbox[2]) / 2; vc = (m.bbox[3] + m.bbox[4]) / 2
    ok, y, x, ya, yb, xa, xb = source_pixel(d, e, T(uc), T(vc))
    dt = abs(Float64(ya) * Float64(xb) - Float64(yb) * Float64(xa))
    oy, ox = st.offs[e]
    fwhm = PSF.effective_fwhm(unit_psf(st.psfs[e], Float64(y) + oy, Float64(x) + ox))
    Lf = CrowdPhot._sigma_b_fit_lags(fwhm)
    prep = PSF._psf_acf(st.psfs[e], max(2R, Lf), max(R, cld(Lf, 2)))
    (; js = 1 / sqrt(dt), load = Float64(d.ip[IP_SCALE, e]) / dt, Lf, prep, oy, ox, acf = PSF._psf_acf_at(prep, Float64(y) + oy, Float64(x) + ox))
end

"""
    _bc_estimate(st, θh, o, h) -> (bands, eps2, H)

The covariance model: per band a `BandCovariance` and `ε²`, and the node grid's half-size `H`.  `h` holds the host arrays (see `_bkgcov!`).
"""
function _bc_estimate(st, θh, o, h)
    sc = st.sc; d = h.d; E = nimages(sc); B = nbands(sc); T = eltype(sc); R = o.fit.fit_rad
    band = Array(d.band)
    eps2 = zeros(B)
    # E[r²w - 1] = ε² x with x = w Σ(fP)², by least squares over the pixels with x > 1, pixels beyond 6σ of the noise
    # rejected.  shortcut: the rejection censors model errors above 6σ, so ε² is low where ε² x ≫ 36; standardizing
    # it by 1 + ε² x instead ran away on real crowded-field data (ε² from 5e-4 to 0.07, worse precision), and robust
    # estimators find the same large values: the diagonal form, not the estimator, is the limit.
    sxy = zeros(E); sxx = zeros(E)                 # per image, then per band
    Threads.@threads for e in 1:E
        a = 0.0; c = 0.0
        for q in (sc.offsets[e] + 1):sc.offsets[e + 1]
            w = Float64(h.w[q]); (w > 0 && isfinite(h.r[q])) || continue
            x = w * h.m2[q]; x > 1 || continue
            z2 = Float64(h.r[q])^2 * w; z2 < 36 || continue
            a += x * (z2 - 1); c += x^2
        end
        sxy[e] = a; sxx[e] = c
    end
    for b in 1:B
        sy = sum(sxy[e] for e in 1:E if band[e] == b; init = 0.0); sx = sum(sxx[e] for e in 1:E if band[e] == b; init = 0.0)
        eps2[b] = sx > 0 ? max(sy / sx, 0.0) : 0.0
    end
    # the node grid: about the source, reaching every stamp pixel (rotated and at the coarsest image scale) and the taps
    jmax = pair_reach(sc, R) / ((2R + 1) * 1.01)
    H = ceil(Int, sqrt(2) * (R + 0.5) * jmax) + 2
    # per image: its geometry at its center, its PSF's width and autocorrelation
    geo = Vector{Any}(undef, E)
    Threads.@threads for e in 1:E
        geo[e] = _bc_geometry(st, d, e, R, T)
    end
    bx = _box_dims(o); box = max(2, round(Int, sqrt(bx[1] * bx[2])))
    ny, nx = sc.frame.ny, sc.frame.nx; ncy, ncx = cld(ny, box), cld(nx, box)
    # the estimation's inputs: the residual's arrays, with the fit's weights
    inp = (; data = sc.data, weight = sc.weight, bkg = st.bkg, rms = nothing, model = st.work.model)
    nn = 2H + 1
    tc = zeros(3)
    bands = map(1:B) do b
        es = [e for e in 1:E if band[e] == b]
        Lf = maximum(ceil(Int, geo[e].Lf * geo[e].js) for e in es)
        # the band's mean autocorrelation profile, in frame px
        prof = [_profile(_acf_rings(geo[e].acf, geo[e].js)...) for e in es]
        A = r -> sum(f(r) for f in prof) / length(prof)
        lags = [(0, 0); [(s * a, s * c) for (a, c) in _BC_LAGDIRS for s in 1:Lf]]
        ells = [2Lf * f for f in _BC_ELLS]
        Ab = _bc_blurred(A, lags); Gb = [_bc_blurred(r -> exp(-r^2 / (2ℓ^2)), lags) for ℓ in ells]
        k = max(1, ceil(Int, (max(1.5box, 2.5Lf) - box / 2) / box))
        a = zeros(ncy, ncx); bb = zeros(ncy, ncx); il = zeros(Int8, ncy, ncx)
        # a typical resampled pixel's inverse variance in band units (w load², the median over the band's images of a
        # pixel subsample): the pair weights are scaled by its inverse, a common factor that cancels in the covariance
        refs = filter(x -> isfinite(x) && x > 0, [(ws = filter(>(0), Float64.(view(h.w, (sc.offsets[e] + 1):97:sc.offsets[e + 1])));
                                                     isempty(ws) ? NaN : median(ws) * geo[e].load^2) for e in es])
        ωs = isempty(refs) ? 1.0 : 1 / median(refs)
        tc[1] += @elapsed length(es) >= 2 && _bc_cross!(a, bb, il, es, sc, inp, lags, Ab, Gb, box, k, T, ωs)
        tc[2] += @elapsed _bc_single!(a, bb, il, es, sc, h, geo, ells, box)
        tc[3] += @elapsed σpix = _bc_noise(es, sc, h, geo, box, ncy, ncx)
        # node templates: the covariance at node separations (no resampling blur: the solve's pixels are native)
        node(p) = (rem(p - 1, nn), div(p - 1, nn))
        dist(p, q) = (a1 = node(p); a2 = node(q); hypot(a1[1] - a2[1], a1[2] - a2[2]))
        An = [A(dist(p, q)) for p in 1:nn^2, q in 1:nn^2]
        ev = eigen(Symmetric(An)); An = Matrix(Symmetric(ev.vectors * Diagonal(max.(ev.values, 0.0)) * ev.vectors'))
        Gn = [[exp(-dist(p, q)^2 / (2ℓ^2)) for p in 1:nn^2, q in 1:nn^2] for ℓ in ells]
        UA = _bc_lowrank(max.(ev.values, 0.0), ev.vectors)
        UG = [(eg = eigen(Symmetric(G)); _bc_lowrank(eg.values, eg.vectors)) for G in Gn]
        BandCovariance(box, a, bb, il, σpix, ells, An, Gn, UA, UG)
    end
    return bands, eps2, H, (; t_cross = tc[1], t_single = tc[2], t_noise = tc[3])
end

# The cross-image estimate of band (images `es`): each image's residual resampled to the frame by drizzle a strip of
# cell rows at a time, with its inverse variance ω, and centered by its ω-weighted mean over the window of cells about
# the pixel's cell (a first pass gives the means).  Per cell and lag, the ω-weighted sum over ordered pairs of distinct
# images, Σ_{i≠j} ω_i ω_j' r_i r_j' (' the lagged pixel), and likewise the weights, are accumulated image by image
# against the running sums of the images before it: linear in the images, and with no total-minus-self difference to
# cancel (the weights' sum is exactly 0 where no pair exists).  Each cell is fitted to its window's pooled covariance; a
# cell where some lag has no pair gets il = 0.
function _bc_cross!(a, bb, il, es, sc, inp, lags, Ab, Gb, box, k, ::Type{TC} = Float64, ωs = 1.0) where {TC}
    be = sc.backend; T = eltype(sc); ny, nx = sc.frame.ny, sc.frame.nx; ncy, ncx = size(a)
    n = length(es); nl = length(lags); Lf = maximum(first, lags)
    # strips of `per` cell rows (about 2^19 frame nodes per image), resampled at once: few kernel launches and copies
    per = clamp(fld(2^19, box * nx), 1, ncy)
    rows = per * box + Lf
    vd = [KA.allocate(be, T, rows, nx) for _ in 1:n]; od = [KA.allocate(be, T, rows, nx) for _ in 1:n]
    vh = is_cpu(be) ? vd : [Matrix{T}(undef, rows, nx) for _ in 1:n]; oh = is_cpu(be) ? od : [Matrix{T}(undef, rows, nx) for _ in 1:n]
    function strip!(c0)
        r0 = (c0 - 1) * box + 1; nr = min(rows, ny - r0 + 1)
        for (i, e) in enumerate(es)
            launch!(bc_strip_kernel!, be, nr * nx, vd[i], od[i], sc.dev, inp, Int32(e), r0, nr, one(T), T(ωs))
            is_cpu(be) || (copyto!(vh[i], vd[i]); copyto!(oh[i], od[i]))
        end
        return nr
    end
    # pass 1: per image and cell Σ ω r and Σ ω (the strip's own cell rows), then the window means
    SR = zeros(ncy, ncx, n); NV = zeros(ncy, ncx, n)
    for c0 in 1:per:ncy
        nr = strip!(c0); nown = min(per * box, nr)
        Threads.@threads for i in 1:n
            v = vh[i]; w = oh[i]
            @inbounds for j in 1:nx, ii in 1:nown
                ci = c0 + fld(ii - 1, box); cj = fld(j - 1, box) + 1
                SR[ci, cj, i] += w[ii, j] * v[ii, j]; NV[ci, cj, i] += w[ii, j]
            end
        end
    end
    μ = zeros(T, ncy, ncx, n)
    Threads.@threads for i in 1:n
        @inbounds for cj in 1:ncx, ci in 1:ncy
            sr = sw = 0.0
            for c in max(1, cj - k):min(ncx, cj + k), r in max(1, ci - k):min(ncy, ci + k); sr += SR[r, c, i]; sw += NV[r, c, i]; end
            μ[ci, cj, i] = sw > 0 ? T(sr / sw) : zero(T)
        end
    end
    # pass 2: the centered residuals, then per lag and cell the pair sums (per column local sums in TC over the cell's
    # rows; the cells pool in Float64)
    num = zeros(nl, ncy, ncx); den = zeros(nl, ncy, ncx)
    for c0 in 1:per:ncy
        nr = strip!(c0)
        Threads.@threads for i in 1:n
            v = vh[i]; w = oh[i]
            @inbounds for j in 1:nx, ii in 1:nr
                ci = min(ncy, c0 + fld(ii - 1, box)); cj = fld(j - 1, box) + 1
                v[ii, j] = w[ii, j] > 0 ? v[ii, j] - μ[ci, cj, i] : zero(T)
            end
        end
        Threads.@threads for l in 1:nl
            dy, dx = lags[l]
            # the running sums over the images so far, per row of the cell: ω r and ω at the pixel and at its lagged pixel
            Pa = zeros(TC, box); Pb = zeros(TC, box); Ua = zeros(TC, box); Ub = zeros(TC, box)
            @inbounds for cr in c0:min(ncy, c0 + per - 1)
                i0 = (cr - c0) * box; nrow = min(box, nr - i0, nr - i0 - dy)
                nrow > 0 || continue
                for j in max(1, 1 - dx):min(nx, nx - dx)
                    cj = fld(j - 1, box) + 1; j2 = j + dx
                    fill!(Pa, zero(TC)); fill!(Pb, zero(TC)); fill!(Ua, zero(TC)); fill!(Ub, zero(TC))
                    sp = sq = zero(TC)
                    for i in 1:n
                        v = vh[i]; w = oh[i]
                        @simd for t in 1:nrow
                            ii = i0 + t
                            wa = TC(w[ii, j]); wb = TC(w[ii + dy, j2]); fa = wa * TC(v[ii, j]); fb = wb * TC(v[ii + dy, j2])
                            sp += fa * Pb[t] + Pa[t] * fb; sq += wa * Ub[t] + Ua[t] * wb
                            Pa[t] += fa; Pb[t] += fb; Ua[t] += wa; Ub[t] += wb
                        end
                    end
                    num[l, cr, cj] += sp; den[l, cr, cj] += sq
                end
            end
        end
    end
    is_cpu(be) || foreach(KA.unsafe_free!, vcat(vd, od))
    _bc_fit_cells!(a, bb, il, num, den, k, Ab, Gb)
    return nothing
end

# Each cell's fit: the covariance pooled over its window of cells, per lag, fitted by nonnegative least squares to
# a A + b G_ℓ for each ℓ of the grid, keeping the best.
function _bc_fit_cells!(a, bb, il, num, den, k, Ab, Gb)
    ncy, ncx = size(a); nl = size(num, 1)
    Threads.@threads for cj in 1:ncx
        C = zeros(nl); dn = zeros(nl); w = ones(nl)
        for ci in 1:ncy
            fill!(C, 0.0); fill!(dn, 0.0)
            for c in max(1, cj - k):min(ncx, cj + k), r in max(1, ci - k):min(ncy, ci + k), l in 1:nl
                C[l] += num[l, r, c]; dn[l] += den[l, r, c]
            end
            all(>(0), dn) || continue
            C ./= dn
            best = (Inf, 0.0, 0.0, 0)
            for (j, G) in enumerate(Gb)
                f = CrowdPhot.Background._nnls2(Ab, G, C, w)
                f[3] < best[1] && (best = (f[3], f[1], f[2], j))
            end
            a[ci, cj] = best[2]; bb[ci, cj] = best[3]; il[ci, cj] = Int8(best[4])
        end
    end
    return nothing
end

# Cells without a cross-image estimate (every cell of a band with one image): the single-image estimate of each image
# covering the cell's center, on its native grid (the noise variance taken off its zero lag), carried to the frame in
# band units per frame pixel and averaged over those images; ℓ to the nearest of the band's grid.  The single-image
# estimator keeps its mask (no pixel within 1 px of a model above half the noise): an image's PSF-model error enters
# its own autocovariance.
function _bc_single!(a, bb, il, es, sc, h, geo, ells, box)
    any(==(0), il) || return nothing
    T = eltype(sc); d = h.d; ny, nx = sc.frame.ny, sc.frame.nx; ncy, ncx = size(a)
    sa = zeros(ncy, ncx); sb = zeros(ncy, ncx); sl = zeros(ncy, ncx); cnt = zeros(Int, ncy, ncx)
    need = findall(==(0), il)
    # one image at a time: the estimator allocates two full-image Float64 arrays
    for e in es
        nye, nxe = sc.dims[e]
        hits = Tuple{CartesianIndex{2}, Float64, Float64, Float64, Float64}[]
        for c in need
            # the cell's center, or the frame's edge for a partial last cell
            u = min((c[1] - 0.5) * box + 0.5, ny); v = min((c[2] - 0.5) * box + 0.5, nx)
            ok, y, x, ya, yb, xa, xb = source_pixel(d, e, T(u), T(v))
            (ok && 1 <= y <= nye && 1 <= x <= nxe) || continue
            dt = abs(Float64(ya) * Float64(xb) - Float64(yb) * Float64(xa))
            push!(hits, (c, Float64(y), Float64(x), Float64(d.ip[IP_SCALE, e]) / dt, 1 / sqrt(dt)))
        end
        isempty(hits) && continue
        g = geo[e]; rng = (sc.offsets[e] + 1):sc.offsets[e + 1]
        boxe = max(2, round(Int, box / g.js))
        acf = (y, x) -> PSF._psf_acf_at(g.prep, y + g.oy, x + g.ox)   # at the PSF's own (detector) position: the window's plus its origin
        # the mask, from this image's model (a host copy of one image at a time)
        valid = CrowdPhot._covariance_valid(reshape(_host(view(h.model, rng)), nye, nxe), view(h.w, rng), T(0.5))
        valid .&= isfinite.(reshape(view(h.r, rng), nye, nxe))
        bc = CrowdPhot.Background._background_covariance(reshape(view(h.r, rng), nye, nxe), valid, reshape(view(h.w, rng), nye, nxe),
                                                         boxe, g.Lf, acf; half_width = max(1.5boxe, 2.5g.Lf))
        for (c, y, x, load, js) in hits
            ci = clamp(fld(round(Int, y) - 1, boxe) + 1, 1, size(bc.a, 1)); cj = clamp(fld(round(Int, x) - 1, boxe) + 1, 1, size(bc.a, 2))
            bc.fitted[ci, cj] || continue
            sa[c] += bc.a[ci, cj] / load^2; sb[c] += bc.b[ci, cj] / load^2; sl[c] += log(bc.ell[ci, cj] * js); cnt[c] += 1
        end
    end
    for c in need
        cnt[c] > 0 || continue
        a[c] = sa[c] / cnt[c]; bb[c] = sb[c] / cnt[c]
        il[c] = Int8(argmin(abs.(log.(ells) .- sl[c] / cnt[c])))
    end
    return nothing
end

# Per frame cell: the pixel noise per frame pixel in band units, the median over the images covering the cell's center of
# the median 1/√w (data units per native pixel) over the weighted pixels of the image's native cell, divided by the
# loading.  (Stars' Poisson noise raises it where they cover most of a cell.)
function _bc_noise(es, sc, h, geo, box, ncy, ncx)
    T = eltype(sc); d = h.d; ny, nx = sc.frame.ny, sc.frame.nx
    vals = [Float64[] for _ in 1:ncy, _ in 1:ncx]
    for e in es
        nye, nxe = sc.dims[e]; g = geo[e]; rng = (sc.offsets[e] + 1):sc.offsets[e + 1]
        boxe = max(2, round(Int, box / g.js)); my, mx = cld(nye, boxe), cld(nxe, boxe)
        w = reshape(view(h.w, rng), nye, nxe)
        med = fill(NaN, my, mx)
        Threads.@threads for cj in 1:mx
            buf = Float64[]
            for ci in 1:my
                empty!(buf)
                for x in ((cj - 1) * boxe + 1):min(nxe, cj * boxe), y in ((ci - 1) * boxe + 1):min(nye, ci * boxe)
                    w[y, x] > 0 && push!(buf, 1 / sqrt(Float64(w[y, x])))
                end
                isempty(buf) || (med[ci, cj] = median!(buf))
            end
        end
        for cj in 1:ncx, ci in 1:ncy
            u = min((ci - 0.5) * box + 0.5, ny); v = min((cj - 0.5) * box + 0.5, nx)
            ok, y, x, ya, yb, xa, xb = source_pixel(d, e, T(u), T(v))
            (ok && 1 <= y <= nye && 1 <= x <= nxe) || continue
            m = med[clamp(fld(round(Int, y) - 1, boxe) + 1, 1, my), clamp(fld(round(Int, x) - 1, boxe) + 1, 1, mx)]
            isfinite(m) || continue
            dt = abs(Float64(ya) * Float64(xb) - Float64(yb) * Float64(xa))
            push!(vals[ci, cj], m * dt / Float64(d.ip[IP_SCALE, e]))
        end
    end
    return [isempty(v) ? NaN : median(v) for v in vals]
end

# ------------------------------------------------------------------------------------------
# The per-source solve
# ------------------------------------------------------------------------------------------

"""
Scratch for one worker task: the source's stamps (grouped by band), the node map, and the solve's buffers, of element
type `T` (the per-source results combined over bands, `H` to `sP`, are Float64).
"""
struct BCWork{T}
    e::Vector{Int}; gy::Vector{Int}; gx::Vector{Int}; sw::Vector{Float64}; ld::Vector{Float64}; su::Vector{Float64}; sv::Vector{Float64}
    Jb::Matrix{T}; rt::Vector{T}; dg::Vector{T}; brng::Vector{UnitRange{Int}}; bnd::Vector{Int}
    slot::Vector{Int}; nodes::Vector{Int}; tq::Matrix{Int}; tw::Matrix{T}
    Kn::Matrix{T}; Bw::Matrix{T}; yw::Vector{T}; Q::Matrix{T}; W::Matrix{T}
    Zn::Matrix{T}; KZ::Matrix{T}; M::Matrix{T}; Rk::Matrix{T}; z::Vector{T}; MR::Matrix{T}
    KZ3::Matrix{T}; Eb::Matrix{T}; Hb::Matrix{T}; gb::Vector{T}; EE::Matrix{T}
    H::Matrix{Float64}; g::Vector{Float64}; H0::Matrix{Float64}; HD::Matrix{Float64}; gD::Vector{Float64}
    Vi::Matrix{Float64}; V0::Matrix{Float64}; VD::Matrix{Float64}; Ms::Matrix{Float64}; Vs::Matrix{Float64}; sP::Vector{Float64}
    kb::Vector{Int}; avail::Vector{Bool}; capped::Vector{Bool}
    Ln::Matrix{T}; Lb::Matrix{T}; C::Matrix{T}; LX::Matrix{T}    # the preconditioner's factors
end
function BCWork(nmax, P, H, ::Type{T} = Float64) where {T}
    nn2 = (2H + 1)^2; K = _BC_KCAP; z(a...) = zeros(T, a...); d(a...) = zeros(a...); B = P - 2
    BCWork{T}(zeros(Int, nmax), zeros(Int, nmax), zeros(Int, nmax), d(nmax), d(nmax), d(nmax), d(nmax), z(nmax, 3), z(nmax), z(nmax),
           UnitRange{Int}[], Int[], zeros(Int, nn2), Int[], zeros(Int, 16, nmax), z(16, nmax),
           z(nn2, nn2), z(nmax, 3), z(nmax), z(nmax, K), z(nmax, K), z(nn2, K), z(nn2, K), z(K, K), z(K, 3), z(K), z(K, 3),
           z(nn2, 3), z(nmax, 3), z(3, 3), z(3), z(3, 3), d(P, P), d(P), d(P, P), d(P, P), d(P),
           d(P, P), d(P, P), d(P, P), d(P, P), d(P, P), d(P), zeros(Int, B), zeros(Bool, B), zeros(Bool, B),
           z(nn2, 2_BC_PRANK), z(nmax, 2_BC_PRANK), z(2_BC_PRANK, 2_BC_PRANK), z(2_BC_PRANK, 6))
end

# Source s's fit stamps into `w`, image by image in `order` (grouped by band): weighted derivatives (u, v, band flux),
# weighted residual, the pixels' frame positions and loadings; the band ranges in `w.brng`.
function _bc_stamps!(w::BCWork, h, sc, θh, s, order, R)
    d = h.d; T = eltype(sc); u0, v0 = θh[1, s], θh[2, s]; n = 0
    empty!(w.brng); empty!(w.bnd); cur = 0; start = 1
    @inbounds for e in order
        h.mR[s, e] > 0 || continue
        ok, y, x, ya, yb, xa, xb = source_pixel(d, e, T(u0), T(v0)); ok || continue
        y = Float64(y); x = Float64(x); ya = Float64(ya); yb = Float64(yb); xa = Float64(xa); xb = Float64(xb)
        dt = ya * xb - yb * xa; i11 = xb / dt; i12 = -yb / dt; i21 = -xa / dt; i22 = ya / dt
        ny = Int(d.dims[1, e]); nx = Int(d.dims[2, e]); off = Int(d.dims[3, e]); ay = Int(h.ay[s, e]); ax = Int(h.ax[s, e])
        bi = Int(d.band[e]); sP = Float64(d.ip[IP_SCALE, e]); f = sP * θh[2 + bi, s]; load = sP / abs(dt)
        if bi != cur
            cur != 0 && n >= start && (push!(w.brng, start:n); push!(w.bnd, cur))
            cur = bi; start = n + 1
        end
        c = psf_context(d.psf, e, T(y), T(x))
        for gx in max(1, ax - R):min(nx, ax + R), gy in max(1, ay - R):min(ny, ay + R)
            q = off + gy + (gx - 1) * ny
            wq = Float64(h.w[q]); (wq > 0 && isfinite(h.r[q])) || continue
            P0, dY, dX = psf_value_grad(d.psf, c, gy, gx, T(y), T(x)); sw = sqrt(wq); n += 1
            w.Jb[n, 1] = sw * f * (dY * ya + dX * xa); w.Jb[n, 2] = sw * f * (dY * yb + dX * xb); w.Jb[n, 3] = sw * sP * P0
            py = gy - y; px = gx - x
            w.e[n] = e; w.gy[n] = gy; w.gx[n] = gx; w.sw[n] = sw; w.ld[n] = load; w.rt[n] = sw * Float64(h.r[q])
            w.su[n] = u0 + i11 * py + i12 * px; w.sv[n] = v0 + i21 * py + i22 * px
        end
    end
    cur != 0 && n >= start && (push!(w.brng, start:n); push!(w.bnd, cur))
    return n
end

# The Catmull-Rom taps of pixels `rng` onto the nodes about n0: weights √w × loading × tap / √d (a tap outside the node
# grid: node 1, weight 0; with no tap inside, m = 0).
function _bc_nodes!(w::BCWork, rng, n0, H)
    nn = 2H + 1; fill!(w.slot, 0); empty!(w.nodes)
    @inbounds for (p, i) in enumerate(rng)
        tu = w.su[i] - n0[1] + H + 1; tv = w.sv[i] - n0[2] + H + 1; sc = w.sw[i] * w.ld[i] / sqrt(w.dg[i])
        iu = floor(Int, tu); iv = floor(Int, tv); wu = cr_weights(tu - iu); wv = cr_weights(tv - iv); k = 0
        for bj in 1:4, ai in 1:4
            k += 1; uu = iu - 2 + ai; vv = iv - 2 + bj
            if 1 <= uu <= nn && 1 <= vv <= nn
                row = uu + (vv - 1) * nn
                w.slot[row] == 0 && (push!(w.nodes, row); w.slot[row] = length(w.nodes))
                w.tq[k, p] = w.slot[row]; w.tw[k, p] = sc * wu[ai] * wv[bj]
            else
                w.tq[k, p] = 1; w.tw[k, p] = 0      # node 1 with weight 0: the tap loops need no branch
            end
        end
    end
    return length(w.nodes)
end

# Z = T̃'X (active nodes x k) for the band's pixel block X, and Y = T̃Z: each pixel's 16 taps read once for all columns,
# without branches (outside taps have weight 0).
function _bc_tt!(Z, w::BCWork, X)
    fill!(Z, zero(eltype(Z)))
    @inbounds for p in axes(X, 1)
        q = ntuple(t -> w.tq[t, p], Val(16)); wt = ntuple(t -> w.tw[t, p], Val(16))
        for k in axes(X, 2)
            x = X[p, k]
            for t in 1:16; Z[q[t], k] += wt[t] * x; end
        end
    end
    return Z
end
function _bc_tn!(Y, w::BCWork, Z)
    @inbounds for p in axes(Y, 1)
        q = ntuple(t -> w.tq[t, p], Val(16)); wt = ntuple(t -> w.tw[t, p], Val(16))
        for k in axes(Z, 2)
            acc = zero(eltype(Y))
            for t in 1:16; acc += wt[t] * Z[q[t], k]; end
            Y[p, k] = acc
        end
    end
    return Y
end

# Small products in plain loops (many tasks issuing tiny BLAS calls contend), each load serving several multiply-adds:
# a loop that loads and stores C per multiply-add runs at a fraction of the core's speed (2-2.6x slower on Kn T̃'Q).
# C = α A B + β C, β 0 or 1: four columns of A and two of C per vectorized pass over the rows
function _bc_mul!(C, A, B, α = one(eltype(C)), β = zero(eltype(C)))
    m, nq = size(A); nc = size(B, 2)
    iszero(β) && fill!(C, zero(eltype(C)))
    q = 1
    @inbounds while q + 3 <= nq
        j = 1
        while j + 1 <= nc
            b11 = α * B[q, j]; b21 = α * B[q + 1, j]; b31 = α * B[q + 2, j]; b41 = α * B[q + 3, j]
            b12 = α * B[q, j + 1]; b22 = α * B[q + 1, j + 1]; b32 = α * B[q + 2, j + 1]; b42 = α * B[q + 3, j + 1]
            @simd for p in 1:m
                a1 = A[p, q]; a2 = A[p, q + 1]; a3 = A[p, q + 2]; a4 = A[p, q + 3]
                C[p, j] = muladd(a4, b41, muladd(a3, b31, muladd(a2, b21, muladd(a1, b11, C[p, j]))))
                C[p, j + 1] = muladd(a4, b42, muladd(a3, b32, muladd(a2, b22, muladd(a1, b12, C[p, j + 1]))))
            end
            j += 2
        end
        if j == nc
            b1 = α * B[q, j]; b2 = α * B[q + 1, j]; b3 = α * B[q + 2, j]; b4 = α * B[q + 3, j]
            @simd for p in 1:m
                C[p, j] = muladd(A[p, q + 3], b4, muladd(A[p, q + 2], b3, muladd(A[p, q + 1], b2, muladd(A[p, q], b1, C[p, j]))))
            end
        end
        q += 4
    end
    @inbounds for qq in q:nq, j in 1:nc
        b = α * B[qq, j]; @simd for p in 1:m; C[p, j] = muladd(A[p, qq], b, C[p, j]); end
    end
    return C
end
# C = A'B: a 2 x 2 block of C per vectorized pass over the rows
function _bc_tmul!(C, A, B)
    n = size(A, 1); ni = size(A, 2); nj = size(B, 2); T = eltype(C)
    @inbounds for j in 1:2:nj, i in 1:2:ni
        if i < ni && j < nj
            s11 = s21 = s12 = s22 = zero(T)
            @simd for p in 1:n
                x1 = A[p, i]; x2 = A[p, i + 1]; y1 = B[p, j]; y2 = B[p, j + 1]
                s11 = muladd(x1, y1, s11); s21 = muladd(x2, y1, s21); s12 = muladd(x1, y2, s12); s22 = muladd(x2, y2, s22)
            end
            C[i, j] = s11; C[i + 1, j] = s21; C[i, j + 1] = s12; C[i + 1, j + 1] = s22
        else
            for jj in j:min(j + 1, nj), ii in i:min(i + 1, ni)
                s = zero(T); @simd for p in 1:n; s = muladd(A[p, ii], B[p, jj], s); end; C[ii, jj] = s
            end
        end
    end
    return C
end

# Append to the first k orthonormal columns of Q the columns of W that survive two Gram-Schmidt passes with a norm above
# `tol` times the block's largest column norm before projection.  Two passes keep the basis orthonormal to a few ε even
# for nearly dependent columns (checked in Float32 on real problems), so the threshold only drops columns at rounding level.
function _bc_orth!(Q, k, W, kmax; tol = max(1e-8, 10 * eps(eltype(Q))))
    TQ = eltype(Q); nb = size(W, 1); w0 = zero(TQ)
    @inbounds for j in axes(W, 2); s = zero(TQ); @simd for p in 1:nb; s += W[p, j]^2; end; w0 = max(w0, sqrt(s)); end
    w0 > 0 || return k
    @inbounds for j in axes(W, 2)
        k >= kmax && break
        for _ in 1:2, i in 1:k
            c = zero(TQ); @simd for p in 1:nb; c += Q[p, i] * W[p, j]; end
            @simd for p in 1:nb; W[p, j] -= c * Q[p, i]; end
        end
        s = zero(TQ); @simd for p in 1:nb; s += W[p, j]^2; end; nw = sqrt(s)
        nw > tol * w0 || continue
        k += 1
        @simd for p in 1:nb; Q[p, k] = W[p, j] / nw; end
    end
    return k
end

# X ← M⁻¹ X for the upper Cholesky factor U (M = U'U) held in M[1:k, 1:k].
function _bc_chol_solve!(X, M, k)
    @inbounds for c in axes(X, 2)
        for i in 1:k
            t = X[i, c]; for j in 1:(i - 1); t -= M[j, i] * X[j, c]; end; X[i, c] = t / M[i, i]
        end
        for i in k:-1:1
            t = X[i, c]; for j in (i + 1):k; t -= M[i, j] * X[j, c]; end; X[i, c] = t / M[i, i]
        end
    end
    return X
end

# The projection on Q's first k columns (Zn, KZ holding T̃'Q and Kn T̃'Q): the band's H_k, g_k and E'P⁻¹E (P = I + LL' with
# the band's r preconditioner columns, P = I if r = 0).
function _bc_project!(w::BCWork, nb, m, k, B, y, r)
    Q = view(w.Q, 1:nb, 1:k); Zs = view(w.Zn, 1:m, 1:k); KZ = view(w.KZ, 1:m, 1:k)
    M = view(w.M, 1:k, 1:k); _bc_tmul!(M, Zs, KZ); for i in 1:k; M[i, i] += 1; end
    _chol_upper!(M, k) || return false
    Rk = _bc_tmul!(view(w.Rk, 1:k, :), Q, B); z = view(w.z, 1:k)
    @inbounds for i in 1:k; t = zero(eltype(z)); @simd for p in 1:nb; t += Q[p, i] * y[p]; end; z[i] = t; end
    MR = view(w.MR, 1:k, :); MR .= Rk; _bc_chol_solve!(MR, M, k)
    _bc_tmul!(w.Hb, Rk, MR)
    @inbounds for i in 1:3; t = zero(eltype(z)); for j in 1:k; t += MR[j, i] * z[j]; end; w.gb[i] = t; end
    # E = B̃ - A X_k, A X_k = Q MR + T̃ (Kn T̃'Q) MR
    E = view(w.Eb, 1:nb, :)
    _bc_tn!(E, w, _bc_mul!(view(w.KZ3, 1:m, :), KZ, MR))
    _bc_mul!(E, Q, MR, one(eltype(E)), one(eltype(E)))
    E .= B .- E
    _bc_tmul!(w.EE, E, E)
    # E'P⁻¹E = E'E - (L'E)' C⁻¹ (L'E), with C = I + L'L (Woodbury); the difference can cancel, so δ E'E is added back,
    # δ = 10 κ̂(C) ε (κ̂ from C's Cholesky diagonal): still an upper bound, as E'P⁻¹E ⪯ E'E
    if r > 0
        LE = _bc_tmul!(view(w.LX, 1:r, 1:3), view(w.Lb, 1:nb, 1:r), E); CL = view(w.LX, 1:r, 4:6); CL .= LE
        _bc_chol_solve!(CL, w.C, r)
        δ = min(one(eltype(LE)), 10 * _bc_kappa(w.C, r) * eps(eltype(LE)))
        @inbounds for j in 1:3, i in 1:3
            t = zero(eltype(LE)); for l in 1:r; t += LE[l, i] * CL[l, j]; end
            w.EE[i, j] = w.EE[i, j] - t + δ * w.EE[i, j]
        end
    end
    return true
end

# A lower estimate of the condition number of a matrix from its upper Cholesky factor's diagonal (in M[1:k, 1:k]).
function _bc_kappa(M, k)
    lo = hi = abs(M[1, 1])
    @inbounds for i in 2:k; d = abs(M[i, i]); lo = min(lo, d); hi = max(hi, d); end
    return lo > 0 ? (hi / lo)^2 : oftype(hi, Inf)
end

# The preconditioner P = I + LL' of the band's A = I + T̃ Kn T̃' (whitened): L = T̃ S [√a UA, √b UG], S the active nodes,
# so LL' ⪯ T̃ Kn T̃' and P ⪯ A.  Fills w.Lb (nb x r) and the upper Cholesky factor of C = I + L'L in w.C; returns r.
function _bc_precond!(w::BCWork, m, nb, a, bb, UA, UG)
    r = 0; Ln = w.Ln
    @inbounds for (U, s) in ((UA, sqrt(a)), (UG, sqrt(bb)))
        s > 0 || continue
        for j in axes(U, 2)
            r += 1
            for q in 1:m; Ln[q, r] = s * U[w.nodes[q], j]; end
        end
    end
    r == 0 && return 0
    Lb = _bc_tn!(view(w.Lb, 1:nb, 1:r), w, view(Ln, 1:m, 1:r))
    C = view(w.C, 1:r, 1:r); _bc_tmul!(C, Lb, Lb); for i in 1:r; C[i, i] += 1; end
    return _chol_upper!(C, r) ? r : 0
end

# X ← P⁻¹ X = X - L C⁻¹ L'X.
function _bc_pinv!(X, w::BCWork, nb, r)
    r == 0 && return X
    Lb = view(w.Lb, 1:nb, 1:r); Y = view(w.LX, 1:r, 1:size(X, 2))
    _bc_tmul!(Y, Lb, X); _bc_chol_solve!(Y, w.C, r)
    return _bc_mul!(X, Lb, Y, -one(eltype(X)), one(eltype(X)))
end

# The certified bound on the excess of the band's flux error over full GLS's, whatever the other bands add to the
# source's information: with H_k ⪯ H ⪯ H_k + E'E and E'E ⪯ λ H_k, any added D ⪰ 0 gives H + D ⪯ (1 + λ)(H_k + D), so
# every error is at most √(1 + λ) times too small (λ the largest eigenvalue of H_k⁻¹E'E).  The bounds at the two
# limits of the position's information alone are not enough: between them the excess can be larger.
function _bc_cert(H::AbstractMatrix{T}, EE) where {T}
    Hs = SMatrix{3, 3, Float64}(H); Es = SMatrix{3, 3, Float64}(EE); Hs = (Hs + Hs') / 2; Es = (Es + Es') / 2   # symmetric to rounding
    (all(isfinite, Hs) && all(isfinite, Es) && Hs[1, 1] > 0) || return Inf
    # H_k = L L' by hand: false (Inf) where it is not positive definite, where a library factorization would throw
    l11 = sqrt(Hs[1, 1]); l21 = Hs[2, 1] / l11; l31 = Hs[3, 1] / l11
    d2 = Hs[2, 2] - l21^2; d2 > 0 || return Inf
    l22 = sqrt(d2); l32 = (Hs[3, 2] - l31 * l21) / l22
    d3 = Hs[3, 3] - l31^2 - l32^2; d3 > 0 || return Inf
    Li = inv(SMatrix{3, 3, Float64}(l11, l21, l31, 0, l22, l32, 0, 0, sqrt(d3)))
    X = Li * Es * Li'
    λ = last(eigvals(Symmetric((X + X') / 2)))
    # never below what the arithmetic resolves: the projection's rounding is about ε of the element type
    return λ >= -1e-12 ? max(sqrt(1 + max(λ, 0.0)) - 1, 100 * eps(T)) : Inf
end

# inv(A[act, act]) into Ai[act, act] through an equilibrated, ridged hand-written Cholesky (as marginal_covariances);
# false if not positive definite.
function _bc_inv!(Ai, A, act, w::BCWork)
    m = length(act); M = w.Ms; V = w.Vs; s = w.sP
    @inbounds for (i, p) in enumerate(act)
        A[p, p] > 0 || return false
        s[i] = sqrt(A[p, p])
    end
    @inbounds for (j, q) in enumerate(act), (i, p) in enumerate(act); M[i, j] = A[p, q] / (s[i] * s[j]); end
    for i in 1:m; M[i, i] += 1e-12 * m; end
    _chol_upper!(M, m) || return false
    @inbounds for c in 1:m, r in m:-1:1
        t = r == c ? 1.0 : 0.0
        for i in (r + 1):m; t -= M[r, i] * V[i, c]; end
        V[r, c] = t / M[r, r]
    end
    @inbounds for (j, q) in enumerate(act), (i, p) in enumerate(act)
        t = 0.0; for l in max(i, j):m; t += V[i, l] * V[j, l]; end
        Ai[p, q] = t / (s[i] * s[j])
    end
    return true
end

# Whether source `s`'s corrected covariance Σ + Vi - V0 over `act` is positive definite (correlations, unridged: the
# matrix published).  In exact arithmetic H ⪯ H0, so it always is; in Float32 the Krylov projection can lose that order
# where the position's derivatives are nearly collinear, and the difference of the inverses is then wrong.
function _bc_covariance_ok(Σ, s, act, w::BCWork)
    m = length(act)
    for (i, p) in enumerate(act)
        v = Σ[p, p, s] + (w.Vi[p, p] - w.V0[p, p])
        (isfinite(v) && v > 0) || return false
        w.sP[i] = sqrt(v)
    end
    for (j, q) in enumerate(act), (i, p) in enumerate(act)
        v = Σ[p, q, s] + (w.Vi[p, q] - w.V0[p, q])
        isfinite(v) || return false
        w.Ms[i, j] = v / w.sP[i] / w.sP[j]
    end
    return _chol_upper!(w.Ms, m)
end

"""
The band's Krylov solve on its `m` active nodes (`Kn` filled, `B`, `y` its whitened derivatives and residual, `r` the
preconditioner's columns from `_bc_precond!`, 0 for none): from the derivatives and their preconditioned images, the
preconditioned residual P⁻¹E added until the certified excess of the band's flux error over full GLS's is below `tol` or
at the cap.  `w.Hb`, `w.gb` and `w.EE` hold the projection; returns the columns used and whether the certificate holds
(false at the cap, or if no new direction remains short of it), or (0, false) if a projection is not positive definite.
(E is orthogonal to the basis, so P⁻¹E adds nothing only when E'P⁻¹E = 0 and the projection is full GLS, which the
certificate has already accepted, up to rounding.)
"""
function _bc_krylov!(w::BCWork, Kn, m, nb, B, y, tol, r)
    # the first block: the derivatives scaled to unit columns (so that units do not decide the rank), and P⁻¹ of them
    W0 = view(w.W, 1:nb, 1:6)
    for c in 1:3
        s2 = zero(eltype(B)); for p in 1:nb; s2 += B[p, c]^2; end; sc = 1 / max(sqrt(s2), eps(eltype(B)))
        for p in 1:nb; W0[p, c] = B[p, c] * sc; W0[p, 3 + c] = W0[p, c]; end
    end
    _bc_pinv!(view(W0, :, 4:6), w, nb, r)
    k = _bc_orth!(w.Q, 0, W0, _BC_KCAP)
    done = 0
    while true
        if done < k
            r_ = (done + 1):k
            _bc_tt!(view(w.Zn, 1:m, r_), w, view(w.Q, 1:nb, r_)); _bc_mul!(view(w.KZ, 1:m, r_), Kn, view(w.Zn, 1:m, r_)); done = k
        end
        _bc_project!(w, nb, m, k, B, y, r) || return 0, false
        # the certificate, and never below the projection's rounding: 10 κ̂(M) ε of the element type (M's factor in w.M)
        c = max(_bc_cert(w.Hb, w.EE), 10 * _bc_kappa(w.M, k) * eps(eltype(w.M)))
        c <= tol && return k, true
        k >= _BC_KCAP && return k, false
        Wn = view(w.W, 1:nb, 1:3); Wn .= view(w.Eb, 1:nb, :)
        k2 = _bc_orth!(w.Q, k, _bc_pinv!(Wn, w, nb, r), _BC_KCAP)
        k2 == k && return k, false                        # no new direction: stuck at rounding
        k = k2
    end
end

# One source's step: per band its 3x3 blocks (the Krylov projection where the band has a covariance, the diagonal
# solve otherwise), summed into w.H, w.g (GLS), w.HD, w.gD (diagonal: the noise and the PSF-model error only) and w.H0
# (the stamps' own Gram matrix).  false if a projection is not positive definite.
function _bc_solve!(w::BCWork, bands, eps2, h, s_uv, n, tol, H)
    fill!(w.H, 0.0); fill!(w.g, 0.0); fill!(w.H0, 0.0); fill!(w.HD, 0.0); fill!(w.gD, 0.0); fill!(w.kb, 0); fill!(w.avail, false); fill!(w.capped, false)
    n0 = (round(Int, s_uv[1]), round(Int, s_uv[2]))
    for i in 1:n
        w.dg[i] = 1.0
        b = Int(h.d.band[w.e[i]])
        eps2[b] > 0 && (w.dg[i] += eps2[b] * w.sw[i]^2 * h.m2[Int(h.d.dims[3, w.e[i]]) + w.gy[i] + (w.gx[i] - 1) * Int(h.d.dims[1, w.e[i]])])
    end
    @inbounds for (rng, b) in zip(w.brng, w.bnd)
        nb = length(rng); cols = (1, 2, 2 + b)
        Jv = view(w.Jb, rng, :); B = view(w.Bw, 1:nb, :); y = view(w.yw, 1:nb)
        for p in 1:nb; sd = 1 / sqrt(w.dg[rng[p]]); for c in 1:3; B[p, c] = Jv[p, c] * sd; end; y[p] = w.rt[rng[p]] * sd; end
        H0b = _bc_tmul!(view(w.Ms, 1:3, 1:3), Jv, Jv)
        for (i, ci) in enumerate(cols), (j, cj) in enumerate(cols); w.H0[ci, cj] += H0b[i, j]; end
        HDb = _bc_tmul!(view(w.Vs, 1:3, 1:3), B, B)
        for (i, ci) in enumerate(cols)
            t = 0.0; for p in 1:nb; t += B[p, i] * y[p]; end; w.gD[ci] += t
            for (j, cj) in enumerate(cols); w.HD[ci, cj] += HDb[i, j]; end
        end
        bc = bands[b]
        a = bb = 0.0
        ci = clamp(fld(n0[1] - 1, bc.box) + 1, 1, size(bc.a, 1)); cj = clamp(fld(n0[2] - 1, bc.box) + 1, 1, size(bc.a, 2))
        il = Int(bc.il[ci, cj]); il > 0 && (a = bc.a[ci, cj]; bb = bc.b[ci, cj]; w.avail[b] = true)
        if il == 0 || a + bb <= 0
            # no covariance here: the diagonal solve
            for (i, ci) in enumerate(cols)
                t = 0.0; for p in 1:nb; t += B[p, i] * y[p]; end; w.g[ci] += t
                for (j, cj) in enumerate(cols); w.H[ci, cj] += HDb[i, j]; end
            end
            continue
        end
        m = _bc_nodes!(w, rng, n0, H)
        if m == 0
            for (i, ci) in enumerate(cols)
                t = 0.0; for p in 1:nb; t += B[p, i] * y[p]; end; w.g[ci] += t
                for (j, cj) in enumerate(cols); w.H[ci, cj] += HDb[i, j]; end
            end
            continue
        end
        Kn = view(w.Kn, 1:m, 1:m); G = bc.G[il]; An = bc.A
        for q in 1:m
            nq = w.nodes[q]
            for p in 1:q; v = a * An[w.nodes[p], nq] + bb * G[w.nodes[p], nq]; Kn[p, q] = v; Kn[q, p] = v; end
        end
        r = _bc_precond!(w, m, nb, a, bb, bc.UA, bc.UG[il])
        k, cert = _bc_krylov!(w, Kn, m, nb, B, y, tol, r)
        k == 0 && return false
        w.kb[b] = k; w.capped[b] = !cert
        for (i, ci) in enumerate(cols)
            w.g[ci] += w.gb[i]
            for (j, cj) in enumerate(cols); w.H[ci, cj] += w.Hb[i, j]; end
        end
    end
    return true
end

"""
    _bkgcov!(θh, Σ, st, lin, θd, o) -> (; stats, summary)

The finalize step's background covariance and PSF-model error: estimates the model, then per source the step and the
covariance increment, applied to `θh` (positions, capped at `max_step`, and fluxes) and `Σ` (`marginal_covariances`'s,
in place).  `θd` is the device θ `lin` was made at.  `stats` holds the catalog statistics (per band, `N x B`), `summary`
the model and its counts.
"""
function _bkgcov!(θh, Σ, st, lin, θd, o)
    sc = st.sc; be = sc.backend; T = eltype(sc); E = nimages(sc); P, N = size(θh); B = P - 2; R = o.fit.fit_rad
    t_prepare = 0.0
    t_est = @elapsed begin
        t_prepare = @elapsed begin
        # the residual raw - bkg - model (work.model holds the model at θh after the final linearization)
        launch!(post_background_kernel!, be, length(sc.data), st.det_data, st.det_iv, sc.data, st.bkg, st.work.model, st.rms, sc.weight)
        d = is_cpu(be) ? sc.dev : Adapt.adapt(Array, sc.dev)
        wh = _host(sc.weight); rh = _host(st.det_data)
        fill!(st.tmp, zero(T)); box_apply!(RenderSqOp(θd, sc.dev), st.tmp, sc, lin.fp); m2 = _host(st.tmp)
        h = (; d, w = wh, r = rh, m2, model = st.work.model, ay = _host(lin.fp.ay), ax = _host(lin.fp.ax), mR = _host(lin.fp.mR))
        end
        bands, eps2, H, tparts = _bc_estimate(st, θh, o, h)
    end
    # sources in mesh order (the cells' templates and the stamps' pixels stay in cache)
    box = bands[1].box
    order_s = sortperm(collect(1:N); by = s -> (fld(round(Int, θh[1, s]) - 1, box), fld(round(Int, θh[2, s]) - 1, box)))
    order_e = sortperm(collect(1:E); by = e -> h.d.band[e])
    flag = fill(Int8(-1), N, B); ratio = fill(NaN32, N, B); shift = fill(NaN32, N, B); strct = fill(NaN32, N, B)
    θ0 = copy(θh); mstep = o.fit.max_step; tol = o.background_covariance_tol
    nmax = E * (2R + 1)^2
    counts = Threads.Atomic{Int}(0); kcols = Threads.Atomic{Int}(0); nfail = Threads.Atomic{Int}(0)
    t_solve = @elapsed begin
        next = Threads.Atomic{Int}(1); chunk = 32
        @sync for _ in 1:Threads.nthreads()
            Threads.@spawn begin
                w = BCWork(nmax, P, H, T); act = Int[]
                while (k0 = Threads.atomic_add!(next, chunk)) <= N
                    for kk in k0:min(k0 + chunk - 1, N)
                        s = order_s[kk]
                        n = _bc_stamps!(w, h, sc, θ0, s, order_e, R); n == 0 && continue
                        ok = _bc_solve!(w, bands, eps2, h, (θ0[1, s], θ0[2, s]), n, tol, H)
                        empty!(act); push!(act, 1, 2)
                        for b in 1:B; (w.H0[2 + b, 2 + b] > 0 && isfinite(Σ[2 + b, 2 + b, s])) && push!(act, 2 + b); end
                        ok = ok && isfinite(Σ[1, 1, s]) && _bc_inv!(w.Vi, w.H, act, w) && _bc_inv!(w.V0, w.H0, act, w) && _bc_inv!(w.VD, w.HD, act, w) &&
                             _bc_covariance_ok(Σ, s, act, w)   # else neither θh nor Σ changes: flagged 3, as a failed solve
                        for b in 1:B; w.H0[2 + b, 2 + b] > 0 && (flag[s, b] = Int8(3)); end
                        if !ok
                            Threads.atomic_add!(nfail, 1)
                            continue
                        end
                        # the step: δ = H⁻¹ g, and the diagonal solve's δ_D, for the statistics
                        for p in act
                            δ = 0.0; δD = 0.0
                            for q in act; δ += w.Vi[p, q] * w.g[q]; δD += w.VD[p, q] * w.gD[q]; end
                            if p <= 2
                                θh[p, s] = θ0[p, s] + clamp(δ, -mstep, mstep)
                            else
                                b = p - 2
                                varD = Σ[p, p, s] + w.VD[p, p] - w.V0[p, p]
                                θh[p, s] = θ0[p, s] + δ
                                vnew = Σ[p, p, s] + w.Vi[p, p] - w.V0[p, p]
                                if vnew > 0
                                    ratio[s, b] = Float32(sqrt(vnew / max(varD, eps())))
                                    shift[s, b] = Float32((δ - δD) / sqrt(vnew))
                                end
                            end
                        end
                        for q in act, p in act; Σ[p, q, s] += w.Vi[p, q] - w.V0[p, q]; end
                        for p in act
                            p > 2 || continue
                            b = p - 2
                            if !w.avail[b]
                                flag[s, b] = Int8(2)
                            else
                                flag[s, b] = w.capped[b] ? Int8(1) : Int8(0)
                                Threads.atomic_add!(counts, 1); Threads.atomic_add!(kcols, w.kb[b])
                                bc = bands[b]
                                ci = clamp(fld(round(Int, θ0[1, s]) - 1, bc.box) + 1, 1, size(bc.a, 1)); cj = clamp(fld(round(Int, θ0[2, s]) - 1, bc.box) + 1, 1, size(bc.a, 2))
                                σ = bc.σpix[ci, cj]
                                strct[s, b] = isfinite(σ) && σ > 0 ? Float32(sqrt(bc.b[ci, cj]) / σ) : NaN32
                            end
                        end
                    end
                end
            end
        end
    end
    # a band with no covariance at the source keeps NaN statistics (status 2); a failed source (status 3) too
    for s in 1:N, b in 1:B
        flag[s, b] in (Int8(0), Int8(1)) || (ratio[s, b] = NaN32; shift[s, b] = NaN32; strct[s, b] = NaN32)
    end
    stats = Dict{Symbol, Any}(:bkg_struct => strct, :bkg_flag => flag, :bkg_err_ratio => ratio, :bkg_shift => shift)
    ellmat(bc) = [bc.il[i] > 0 ? bc.ells[bc.il[i]] : NaN for i in CartesianIndices(bc.il)]
    summary = (; box = bands[1].box, node_half_size = H, eps2, a = [bc.a for bc in bands], b = [bc.b for bc in bands],
               ell = [ellmat(bc) for bc in bands],
               mean_columns = counts[] > 0 ? kcols[] / counts[] : 0.0, n_capped = count(==(Int8(1)), flag), n_unavailable = count(==(Int8(2)), flag),
               n_failed = nfail[], t_estimate = t_est, t_solve, t_steps = merge((; t_prepare), tparts))
    return (; stats, summary)
end
