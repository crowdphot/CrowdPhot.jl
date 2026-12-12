# The joint catalog's quality and shape statistics and the forced-photometry table (docs: joint/output.md).  One pass
# over every (source, image) stamp at the final positions and fluxes accumulates linear (and, for χ², quadratic) sums
# per stamp; each band's statistic is formed from the sums of its images, and a pooled statistic from those of every
# image, so a source that is its PSF reads exactly the PSF-like value whatever the mix of images.  Sums are taken in
# unit-flux space with inverse-variance weights, which weights images by their S/N.  Design and validation: the
# shape-statistics experiments (experiments/multi-image/shape_statistics).  Runs on the host, on any backend.
#
# Groups, each run once if any of its statistics is requested (`_OPTIONAL_STATS[k].group`):
#   :fit       chisq, npix, crowding, flux_chi2, qfit*, and the forced fluxes (the fit box)
#   :shift     shift_chi2 (each band's flux and position step against the shared position; the fit box)
#   :epoch     epoch (the images' epochs weighted by the position information each gives the source, the band flux shared; the shift group's sums)
#   :spread    spread_model (the fit box, with the PSF convolved by a small exponential disk)
#   :sharp     sharpness (DAOPHOT's SHARP footprint about the model's peak pixel)
#   :core      the 3x3 core's quadratic fit about the model's peak pixel
#   :aperture  PSF-matched Gaussian-windowed moments (background-only weights)

# The per-stamp sums, one flat Float64 vector: (name, length) in order.
const _QS_FIELDS = (:ok => 1, :f => 1, :n => 1, :chi => 1, :at => 1, :qa => 1, :sig => 1, :cd => 1, :cc => 1, :cpp => 1,
                    :Sp => 1, :Sq => 1, :Sp0 => 1, :Sq0 => 1, :SqG => 1, :H => 6, :g => 3,
                    :shc => 1, :shr => 1, :shv => 1, :sok => 1,
                    :Lc => 1, :Lr => 1, :a0c => 1, :a0r => 1, :Kc => 6, :Kr => 6, :kok => 1,
                    :Mc => 6, :Mr => 6, :Cm => 21)
const _QS = let o = 0; NamedTuple(k => (o += n; (o - n + 1):o) for (k, n) in _QS_FIELDS); end
const _NQS = last(_QS[end])
@inline _qi(k) = first(_QS[k])

# packed upper-triangle index of (i, j) in an n x n matrix
@inline _tri(i, j, n) = (i > j && ((i, j) = (j, i)); (i - 1) * n - (i - 1) * i ÷ 2 + j)

# the 3x3 core's quadratic fit, z = a1 + a2 dy + a3 dx + a4 dy² + a5 dx² + a6 dy dx, z in column-major order
const _CORE_Q = let X = [f(dy, dx) for dx in -1:1 for dy in -1:1, f in (
        (dy, dx) -> 1.0, (dy, dx) -> dy, (dy, dx) -> dx, (dy, dx) -> dy^2, (dy, dx) -> dx^2, (dy, dx) -> dy * dx)]
    SMatrix{6, 9}(pinv(X))
end

"Per image: the PSF's effective FWHM at the image center (native px) and the sizes the statistics derive from it."
function _qs_image(d, sc, e, fr)
    ny, nx = sc.dims[e]; y = Float64((ny + 1) ÷ 2); x = Float64((nx + 1) ÷ 2); T = eltype(sc)
    c = psf_context(d.psf, e, T(y), T(x))
    st = [Float64(psf_value(d.psf, c, T(i), T(j), T(y), T(x))) for i in (y - 20):(y + 20), j in (x - 20):(x + 20)]
    fw = PSF.effective_fwhm(st)
    σw = fw / (2sqrt(2log(2)))
    # the disk kernel cut at ⌈FWHM⌉ (or fit_rad): it widens the stamp, and its convolution costs ~fit_rad⁴ at
    # half-width fit_rad; the cut left spread_model's locus unchanged on M13 (within ~4% per magnitude bin)
    return (; fwhm = fw, σw, hw = ceil(Int, 5σw), shw = CrowdPhot._sharp_half_width(fw),
            disk = CrowdPhot._exp_disk_kernel_bandlimited(fw, Float64; half = min(fr, ceil(Int, fw))))
end

# Source s's sums in image e into `out`; false if it has no stamp there.  `want`: the groups to accumulate; `P`, `Py`,
# `Px` the stamp's buffers (the source's unit-flux PSF and its derivatives, (2Ru + 1)² at least).
function _qs_stamp!(out, h, sc, θ, s, e, k, Ru, fr, want, P, Py, Px)
    fill!(out, 0.0)
    d = h.d; T = eltype(sc)
    mR = Int(h.mR[s, e]); mR > 0 || return false
    ok, yT, xT, yaT, ybT, xaT, xbT = source_pixel(d, e, T(θ[1, s]), T(θ[2, s])); ok || return false
    y = Float64(yT); x = Float64(xT); ya = Float64(yaT); yb = Float64(ybT); xa = Float64(xaT); xb = Float64(xbT)
    b = Int(d.band[e]); sP = Float64(d.ip[IP_SCALE, e]); f = sP * θ[2 + b, s]
    ny = Int(d.dims[1, e]); nx = Int(d.dims[2, e]); off = Int(d.dims[3, e]); ay = Int(h.ay[s, e]); ax = Int(h.ax[s, e])
    n = 2Ru + 1
    c = psf_context(d.psf, e, yT, xT)
    # the derivatives only where the position sums use them (shift_chi2, epoch: the fit box), the values over the whole stamp
    @inbounds for jj in 1:n, ii in 1:n
        gy = ay - Ru - 1 + ii; gx = ax - Ru - 1 + jj
        if (:shift in want || :epoch in want) && abs(ii - Ru - 1) <= fr && abs(jj - Ru - 1) <= fr
            v, dY, dX = psf_value_grad(d.psf, c, gy, gx, yT, xT)
            P[ii, jj] = v; Py[ii, jj] = dY; Px[ii, jj] = dX
        else
            P[ii, jj] = psf_value(d.psf, c, gy, gx, yT, xT)
        end
    end
    out[_qi(:ok)] = 1; out[_qi(:f)] = f
    q(gy, gx) = off + gy + (gx - 1) * ny
    inimg(gy, gx) = (1 <= gy <= ny) & (1 <= gx <= nx)
    good(gy, gx) = inimg(gy, gx) && (w = h.w[q(gy, gx)]; w > 0 && isfinite(h.r[q(gy, gx)]))
    inbox(gy, gx) = (abs(gy - ay) <= mR) & (abs(gx - ax) <= mR)
    # the clean cutout (this source's model added back where it was subtracted) and the residual against its
    # untruncated model
    clean(ii, jj, gy, gx) = Float64(h.r[q(gy, gx)]) + (inbox(gy, gx) ? f * P[ii, jj] : 0.0)
    shapes = f > 0                       # the shape statistics weight images by f: a source fitted to no flux has none
    # --- the fit box: fit quality, forced flux, spread_model, the position step ---
    K = k.disk; kh = (size(K, 1) - 1) ÷ 2
    @inbounds for jj in (Ru + 1 - fr):(Ru + 1 + fr), ii in (Ru + 1 - fr):(Ru + 1 + fr)
        gy = ay - Ru - 1 + ii; gx = ax - Ru - 1 + jj
        good(gy, gx) || continue
        w = Float64(h.w[q(gy, gx)]); r = Float64(h.r[q(gy, gx)]); Pv = P[ii, jj]; cv = clean(ii, jj, gy, gx); qv = sP * Pv
        out[_qi(:n)] += 1; out[_qi(:chi)] += w * r^2; out[_qi(:at)] += sqrt(w) * abs(r); out[_qi(:qa)] += abs(r)
        out[_qi(:sig)] += 1 / sqrt(w)
        out[_qi(:cd)] += w * qv * (r + Float64(h.model[q(gy, gx)])); out[_qi(:cc)] += w * qv * cv; out[_qi(:cpp)] += w * qv^2
        if shapes && :spread in want
            G = 0.0
            for l in -kh:kh, m in -kh:kh; G += K[m + kh + 1, l + kh + 1] * P[ii + m, jj + l]; end
            out[_qi(:Sp)] += w * f * Pv * cv; out[_qi(:Sq)] += w * f * G * cv
            out[_qi(:Sp0)] += w * f^2 * Pv^2; out[_qi(:Sq0)] += w * f^2 * Pv * G; out[_qi(:SqG)] += w * f^2 * G^2
        end
        if shapes && (:shift in want || :epoch in want)
            # the columns [band flux, u, v] of the source's model, and the residual against its untruncated model
            col = (qv, f * (Py[ii, jj] * ya + Px[ii, jj] * xa), f * (Py[ii, jj] * yb + Px[ii, jj] * xb))
            t = cv - f * Pv
            Hs = _QS[:H]; gs = _QS[:g]
            for a in 1:3
                out[gs[a]] += w * col[a] * t
                for b2 in a:3; out[Hs[_tri(a, b2, 3)]] += w * col[a] * col[b2]; end
            end
        end
    end
    out[_qi(:n)] > 0 || (out[_qi(:f)] = 0.0)     # qfit's denominator: only images with a usable pixel
    shapes || return true
    # frame axes: M maps (u, v) arcsec to the image's (y, x) pixels, A back
    M = SMatrix{2, 2}(ya, xa, yb, xb) / sc.frame.scale; A = inv(M)
    # --- sharpness and the 3x3 core, about the model's peak pixel within ±1 of the anchor ---
    if :sharp in want || :core in want
        best = -Inf; pi0 = pj0 = 0
        @inbounds for jj in Ru:(Ru + 2), ii in Ru:(Ru + 2)
            P[ii, jj] > best && (best = P[ii, jj]; pi0 = ii; pj0 = jj)
        end
        gy0 = ay - Ru - 1 + pi0; gx0 = ax - Ru - 1 + pj0
        if :sharp in want && good(gy0, gx0)
            sh = k.shw; nc = 0; sc_ = 0.0; sr = 0.0; wsum = 0.0; vinv = 0.0
            @inbounds for dx in -sh:sh, dy in -sh:sh
                (dx == 0) & (dy == 0) && continue
                ii = pi0 + dy; jj = pj0 + dx; gy = ay - Ru - 1 + ii; gx = ax - Ru - 1 + jj
                good(gy, gx) || continue
                wq = Float64(h.w[q(gy, gx)])
                nc += 1; sc_ += clean(ii, jj, gy, gx); sr += f * P[ii, jj]; wsum += wq; vinv += 1 / wq
            end
            if nc > 0
                ω = f * wsum / nc
                out[_qi(:shc)] = ω * (clean(pi0, pj0, gy0, gx0) - sc_ / nc); out[_qi(:shr)] = ω * (f * P[pi0, pj0] - sr / nc)
                out[_qi(:shv)] = ω^2 * (1 / Float64(h.w[q(gy0, gx0)]) + vinv / nc^2); out[_qi(:sok)] = 1
            end
        end
        if :core in want
            zc = MVector{9, Float64}(undef); zr = MVector{9, Float64}(undef); okc = true; wsum = 0.0; t = 0
            @inbounds for dx in -1:1, dy in -1:1
                ii = pi0 + dy; jj = pj0 + dx; gy = ay - Ru - 1 + ii; gx = ax - Ru - 1 + jj; t += 1
                okc &= good(gy, gx); okc || break
                zc[t] = clean(ii, jj, gy, gx); zr[t] = f * P[ii, jj]; wsum += Float64(h.w[q(gy, gx)])
            end
            if okc
                ω = f * wsum / 9
                for (z, L, a0, Km) in ((zc, :Lc, :a0c, :Kc), (zr, :Lr, :a0r, :Kr))
                    a = _CORE_Q * SVector(z)
                    Hp = SMatrix{2, 2}(2a[4], a[6], a[6], 2a[5])
                    out[_qi(L)] = -ω * tr(M' * Hp * M); out[_qi(a0)] = ω * a[1]
                    Kv = _QS[Km]; t2 = 0
                    for dx in -1:1, dy in -1:1
                        t2 += 1; du = A[1, 1] * dy + A[1, 2] * dx; dv = A[2, 1] * dy + A[2, 2] * dx
                        φ = (1.0, du, dv, du^2, dv^2, du * dv)
                        for j in 1:6; out[Kv[j]] += ω * φ[j] * z[t2]; end
                    end
                end
                out[_qi(:kok)] = 1
            end
        end
    end
    # --- the aperture moments: a Gaussian window matched to the PSF, background-only weights ---
    if :aperture in want
        hw = k.hw; iσ2 = 1 / k.σw^2; Mc = _QS[:Mc]; Mr = _QS[:Mr]; Cm = _QS[:Cm]
        @inbounds for jj in (Ru + 1 - hw):(Ru + 1 + hw), ii in (Ru + 1 - hw):(Ru + 1 + hw)
            gy = ay - Ru - 1 + ii; gx = ax - Ru - 1 + jj
            good(gy, gx) || continue
            rms = Float64(h.rms[q(gy, gx)]); (isfinite(rms) && rms > 0) || continue
            w = Float64(h.w[q(gy, gx)]); cv = clean(ii, jj, gy, gx); ρ = f * P[ii, jj]
            dy = gy - y; dx = gx - x; du = A[1, 1] * dy + A[1, 2] * dx; dv = A[2, 1] * dy + A[2, 2] * dx
            uw = exp(-(dy^2 + dx^2) * iσ2 / 2) * f / rms^2
            φ = (1.0, du, dv, du^2, dv^2, du * dv)
            for a in 1:6
                out[Mc[a]] += uw * φ[a] * cv; out[Mr[a]] += uw * φ[a] * ρ
                for b2 in a:6; out[Cm[_tri(a, b2, 6)]] += uw^2 * φ[a] * φ[b2] / w; end
            end
        end
    end
    return true
end

# The centered second moments (trace, e1, e2) from the six sums (1, u, v, u², v², uv), and their Jacobian.
function _qs_shape3(m)
    μu = m[2] / m[1]; μv = m[3] / m[1]
    suu = m[4] / m[1] - μu^2; svv = m[5] / m[1] - μv^2; suv = m[6] / m[1] - μu * μv
    t = suu + svv
    return SVector(t, (suu - svv) / t, 2suv / t)
end
function _qs_shape3_jac(m)
    m1 = m[1]; μu = m[2] / m1; μv = m[3] / m1
    suu = m[4] / m1 - μu^2; svv = m[5] / m1 - μv^2; suv = m[6] / m1 - μu * μv; t = suu + svv
    # derivatives of suu, svv, suv by m1..m6
    dsuu = SVector(-m[4] / m1^2 + 2m[2]^2 / m1^3, -2m[2] / m1^2, 0.0, 1 / m1, 0.0, 0.0)
    dsvv = SVector(-m[5] / m1^2 + 2m[3]^2 / m1^3, 0.0, -2m[3] / m1^2, 0.0, 1 / m1, 0.0)
    dsuv = SVector(-m[6] / m1^2 + 2m[2] * m[3] / m1^3, -m[3] / m1^2, -m[2] / m1^2, 0.0, 0.0, 1 / m1)
    dt = dsuu + dsvv; e1 = (suu - svv) / t; e2 = 2suv / t
    return vcat(dt', ((dsuu - dsvv) / t - e1 * dt / t)', (2dsuv / t - e2 * dt / t)')
end

_qs_unpack6(v) = SMatrix{6, 6}(ntuple(i -> (a = (i - 1) % 6 + 1; b = (i - 1) ÷ 6 + 1; v[_tri(a, b, 6)]), Val(36)))

# The shape statistics of the summed sums `a` (spread_model, sharpness, core, aperture): a NamedTuple of Float64.
function _qs_shapes(a)
    S(k) = a[_qi(k)]; V(k) = (o = _qi(k) - 1; SVector{6, Float64}(ntuple(i -> a[o + i], Val(6))))   # the six moment sums
    Sp, Sq, Sp0, Sq0, SqG = S(:Sp), S(:Sq), S(:Sp0), S(:Sq0), S(:SqG)
    spread = Sp > 0 ? Sq / Sp - Sq0 / Sp0 : NaN
    spread_err = Sp > 0 ? sqrt(max(0.0, Sp^2 * SqG + Sq^2 * Sp0 - 2Sq * Sp * Sq0)) / Sp^2 : NaN
    shr = S(:shr); ok_s = S(:sok) > 0 && shr != 0
    sharp = ok_s ? S(:shc) / shr : NaN; sharp_err = ok_s ? sqrt(max(S(:shv), 0.0)) / abs(shr) : NaN
    curv = compc = e1c = e2c = NaN
    if S(:kok) > 0 && S(:a0c) != 0 && S(:a0r) != 0 && S(:Lr) != 0
        curv = (S(:Lc) / S(:a0c)) / (S(:Lr) / S(:a0r))
        kc = _qs_shape3(V(:Kc)); kr = _qs_shape3(V(:Kr))
        compc = kr[1] / kc[1]; e1c = kc[2] - kr[2]; e2c = kc[3] - kr[3]
    end
    compa = compa_err = e1a = e1a_err = e2a = e2a_err = esq = esq_err = NaN
    Mc = V(:Mc); Mr = V(:Mr)
    if Mc[1] > 0 && Mr[1] > 0
        mc = _qs_shape3(Mc); mr = _qs_shape3(Mr)
        Jm = _qs_shape3_jac(Mc); Vm = Jm * _qs_unpack6(view(a, _QS[:Cm])) * Jm'
        de1 = mc[2] - mr[2]; de2 = mc[3] - mr[3]
        compa = mr[1] / mc[1]; compa_err = mr[1] / mc[1]^2 * sqrt(max(0.0, Vm[1, 1]))
        e1a = de1; e1a_err = sqrt(max(0.0, Vm[2, 2])); e2a = de2; e2a_err = sqrt(max(0.0, Vm[3, 3]))
        esq, esq_err = CrowdPhot._debiased_sq(de1, de2, Vm[2, 2], Vm[3, 3], Vm[2, 3])
    end
    return (; spread_model = spread, spread_model_err = spread_err, sharpness = sharp, sharpness_err = sharp_err,
            curvature_core = curv, compactness_core = compc, ellipticity1_core = e1c, ellipticity2_core = e2c,
            compactness_aperture = compa, compactness_aperture_err = compa_err, ellipticity1_aperture = e1a,
            ellipticity1_aperture_err = e1a_err, ellipticity2_aperture = e2a, ellipticity2_aperture_err = e2a_err,
            ellipticity_sq_resid = esq, ellipticity_sq_resid_err = esq_err)
end

"""
    _joint_statistics(h, sc, θ, request, o, origins; epochs = nothing) -> (; stats, forced, t)

The requested statistics of every source at its final position and fluxes `θ`, from host arrays `h` (`d`, `w`, `r`,
`model`, `rms`, the footprint's `ay`, `ax`, `mR`) of a scene whose `model` and residual `r` are at `θ`.  `stats`
holds an `N x B` matrix per per-band statistic and a vector per pooled one (and `<name>_err` for those with errors),
`forced` the forced-photometry table when `:flux_forced` is requested (else `nothing`), and `t` the seconds spent.
`origins` are the images' window origins, for the table's parent-pixel positions, and `epochs` their epochs, which
`:epoch` needs.
"""
function _joint_statistics(h, sc, θ, request, o, origins; epochs = nothing)
    reqs = [k for k in request if _OPTIONAL_STATS[k].group ∉ (:bkgcov, :spike)]
    isempty(reqs) && return (; stats = Dict{Symbol, Any}(), forced = nothing, t = 0.0)
    t = @elapsed begin
    want = Tuple(unique(_OPTIONAL_STATS[k].group for k in reqs))
    E = nimages(sc); B = nbands(sc); N = size(θ, 2); fr = o.fit.fit_rad; d = h.d
    band = [Int(d.band[e]) for e in 1:E]
    ks = [_qs_image(d, sc, e, fr) for e in 1:E]
    # each stamp's half-width: the fit box, spread_model's convolution, the core and SHARP about a peak within ±1, the
    # aperture window
    Rus = [max(fr + (:spread in want ? (size(ks[e].disk, 1) - 1) ÷ 2 : 0), :sharp in want ? ks[e].shw + 1 : 0, :core in want ? 2 : 0,
               :aperture in want ? ks[e].hw : 0) for e in 1:E]
    nmax = 2maximum(Rus) + 1
    forced_on = :flux_forced in reqs; steps_on = :position_steps in reqs
    epoch_on = :epoch in reqs
    epoch_on && (epochs === nothing || any(isnan, epochs)) && throw(ArgumentError("the :epoch statistic needs every image's epoch"))
    out = Dict{Symbol, Any}()
    pb() = fill(NaN32, N, B); pl() = fill(NaN32, N)
    chisq = pb(); npix = zeros(Int32, N, B); crowd = pb(); fchi = pb(); qfit = pb(); qexp = pb(); qz = pb(); shift = pl()
    epoch = fill(NaN, N)
    shapes_names = (:spread_model, :spread_model_err, :sharpness, :sharpness_err, :curvature_core, :compactness_core, :ellipticity1_core,
                    :ellipticity2_core, :compactness_aperture, :compactness_aperture_err, :ellipticity1_aperture, :ellipticity1_aperture_err,
                    :ellipticity2_aperture, :ellipticity2_aperture_err, :ellipticity_sq_resid, :ellipticity_sq_resid_err)
    pooled = Dict(nm => pl() for nm in shapes_names); perb = Dict(nm => pb() for nm in shapes_names)
    chunks = collect(Iterators.partition(1:N, 256))
    rows = Vector{Any}(undef, length(chunks))
    Threads.@threads :dynamic for ci in eachindex(chunks)
        P = zeros(nmax, nmax); Py = zeros(nmax, nmax); Px = zeros(nmax, nmax)
        st = zeros(_NQS); acc = zeros(_NQS, B); all_ = zeros(_NQS)
        cc2 = zeros(B); nimgb = zeros(Int, B)
        eH = zeros(3, B); eF = zeros(2, B)     # per band, Σ_e t_e Huv_e (packed) and Σ_e t_e HuF_e: the epoch's sums
        fr_rows = (; source_id = Int32[], image = Int32[], flux = Float32[], flux_err = Float32[], npix = Int16[], chisq = Float32[],
                   x = Float32[], y = Float32[], dy = Float32[], dx = Float32[], dy_err = Float32[], dx_err = Float32[])
        stamp_n = Int[]; stamp_chi = Float64[]; stamp_e = Int[]
        for s in chunks[ci]
            fill!(acc, 0.0); fill!(cc2, 0.0); fill!(nimgb, 0); empty!(stamp_n); empty!(stamp_chi); empty!(stamp_e)
            epoch_on && (fill!(eH, 0.0); fill!(eF, 0.0))
            for e in 1:E
                _qs_stamp!(st, h, sc, θ, s, e, ks[e], Rus[e], fr, want, P, Py, Px) || continue
                b = band[e]
                @views acc[:, b] .+= st
                if epoch_on
                    Hv = view(st, _QS[:H]); te = epochs[e]
                    eH[1, b] += te * Hv[_tri(2, 2, 3)]; eH[2, b] += te * Hv[_tri(2, 3, 3)]; eH[3, b] += te * Hv[_tri(3, 3, 3)]
                    eF[1, b] += te * Hv[_tri(1, 2, 3)]; eF[2, b] += te * Hv[_tri(1, 3, 3)]
                end
                if st[_qi(:cpp)] > 0
                    cc2[b] += st[_qi(:cc)]^2 / st[_qi(:cpp)]; nimgb[b] += 1
                    if forced_on
                        ok, yT, xT, yaT, ybT, xaT, xbT = source_pixel(d, e, eltype(sc)(θ[1, s]), eltype(sc)(θ[2, s]))
                        push!(fr_rows.source_id, s); push!(fr_rows.image, e); push!(fr_rows.flux, st[_qi(:cc)] / st[_qi(:cpp)])
                        push!(fr_rows.flux_err, 1 / sqrt(st[_qi(:cpp)])); push!(fr_rows.npix, round(Int16, st[_qi(:n)]))
                        push!(fr_rows.x, Float64(xT) + origins[e][2]); push!(fr_rows.y, Float64(yT) + origins[e][1])
                        if steps_on
                            δ, σ = _image_step(st, SMatrix{2, 2}(Float64(yaT), Float64(xaT), Float64(ybT), Float64(xbT)))
                            push!(fr_rows.dy, δ[1]); push!(fr_rows.dx, δ[2]); push!(fr_rows.dy_err, σ[1]); push!(fr_rows.dx_err, σ[2])
                        end
                        push!(stamp_n, round(Int, st[_qi(:n)])); push!(stamp_chi, st[_qi(:chi)]); push!(stamp_e, e)
                    end
                end
            end
            if epoch_on
                # The fit shares a band's flux across its images, so image e moves the position through
                # A_e = Huv_e - HuF_b HuF_e' / HFF_b (band b's pooled flux terms), and Σ_{e in b} A_e = S_b, the band's
                # position information.  The epoch weighs each image by tr(A_e): Σ_e tr(A_e) t_e / Σ_b tr(S_b).
                ew = 0.0; ewt = 0.0
                for b in 1:B
                    Hv = view(acc, _QS[:H], b); HFF = Hv[_tri(1, 1, 3)]; HFF > 0 || continue
                    F1 = Hv[_tri(1, 2, 3)]; F2 = Hv[_tri(1, 3, 3)]
                    trS = Hv[_tri(2, 2, 3)] + Hv[_tri(3, 3, 3)] - (F1^2 + F2^2) / HFF
                    trS > 0 || continue
                    ew += trS; ewt += eH[1, b] + eH[3, b] - (F1 * eF[1, b] + F2 * eF[2, b]) / HFF
                end
                ew > 0 && (epoch[s] = ewt / ew)
            end
            Nall = sum(acc[_qi(:n), b] for b in 1:B); nbands_s = count(b -> acc[_qi(:n), b] > 0, 1:B)
            # the fit group, per band: χ² over the band's pixels less the parameters charged to them (the band's flux and
            # its share of the position), crowding, the images' flux consistency
            for b in 1:B
                Nb = acc[_qi(:n), b]; Nb > 0 || continue
                pf = 1 + 2Nb / Nall; npix[s, b] = round(Int32, Nb)
                Nb > pf && (chisq[s, b] = acc[_qi(:chi), b] / (Nb - pf))
                cd = acc[_qi(:cd), b]; cc = acc[_qi(:cc), b]; cpp = acc[_qi(:cpp), b]
                (cd > 0 && cc > 0) && (crowd[s, b] = 2.5log10(cd / cc))
                nimgb[b] >= 2 && cpp > 0 && (fchi[s, b] = (cc2[b] - cc^2 / cpp) / (nimgb[b] - 1))
                if :qfit in reqs || :qfit_expected in reqs || :qfit_z in reqs
                    dd = Nb > pf ? sqrt(1 - pf / Nb) : NaN
                    qz[s, b] = (acc[_qi(:at), b] - sqrt(2 / π) * Nb * dd) / (sqrt((1 - 2 / π) * Nb) * dd)
                    f = acc[_qi(:f), b]                  # the band's images' fluxes, summed: qfit per unit flux
                    f > 0 && (qfit[s, b] = acc[_qi(:qa), b] / f; qexp[s, b] = sqrt(2 / π) * acc[_qi(:sig), b] / f)
                end
            end
            if forced_on
                for (t, e) in enumerate(stamp_e)
                    b = band[e]; Nb = acc[_qi(:n), b]; ne = stamp_n[t]
                    pe = ne / Nb + 2ne / Nall
                    push!(fr_rows.chisq, ne > pe ? stamp_chi[t] / (ne - pe) : NaN32)
                end
            end
            # the position step per band against the shared position: band flux eliminated, Σ s_b' S_b⁻¹ s_b - s' S⁻¹ s
            if :shift in want && nbands_s >= 2
                Ssum = zeros(SMatrix{2, 2, Float64}); ssum = zeros(SVector{2, Float64}); χ = 0.0; nb = 0; okp = true
                for b in 1:B
                    Hv = view(acc, _QS[:H], b); gv = view(acc, _QS[:g], b)
                    HFF = Hv[_tri(1, 1, 3)]; HFF > 0 || continue
                    HuF = SVector(Hv[_tri(1, 2, 3)], Hv[_tri(1, 3, 3)])
                    Huv = SMatrix{2, 2}(Hv[_tri(2, 2, 3)], Hv[_tri(2, 3, 3)], Hv[_tri(2, 3, 3)], Hv[_tri(3, 3, 3)])
                    Sb = Huv - HuF * HuF' / HFF; sb = SVector(gv[2], gv[3]) - HuF * gv[1] / HFF
                    det(Sb) > 0 || (okp = false; break)
                    χ += dot(sb, Sb \ sb); Ssum += Sb; ssum += sb; nb += 1
                end
                if okp && nb >= 2 && det(Ssum) > 0
                    shift[s] = (χ - dot(ssum, Ssum \ ssum)) / (2(nb - 1))
                end
            end
            # the shape statistics: per band and pooled over every image
            if any(g -> g in want, (:spread, :sharp, :core, :aperture))
                fill!(all_, 0.0)
                for b in 1:B
                    @views all_ .+= acc[:, b]
                    acc[_qi(:ok), b] > 0 || continue     # each statistic is NaN where its own sums are empty
                    r = _qs_shapes(view(acc, :, b))
                    for nm in shapes_names; perb[nm][s, b] = getfield(r, nm); end
                end
                r = _qs_shapes(all_)
                for nm in shapes_names; pooled[nm][s] = getfield(r, nm); end
            end
        end
        rows[ci] = fr_rows
    end
    out[:chisq] = chisq; out[:npix] = npix; out[:crowding] = crowd; out[:flux_chi2] = fchi
    out[:qfit] = qfit; out[:qfit_expected] = qexp; out[:qfit_z] = qz; out[:shift_chi2] = shift; out[:epoch] = epoch
    for (k, s) in pairs(_OPTIONAL_STATS)
        (s.group in (:spread, :sharp, :core, :aperture)) || continue
        m = _stem(k); src = s.perband ? perb : pooled
        out[k] = src[m]; s.err && (out[Symbol(k, :_err)] = src[Symbol(m, :_err)])
    end
    forced = nothing
    if forced_on
        types = _forced_types(steps_on)
        cat_(f) = isempty(rows) ? getfield(types, f)[] : reduce(vcat, [getfield(rr, f) for rr in rows])
        forced = StructArray(NamedTuple{keys(types)}(Tuple(cat_(f) for f in keys(types))))
    end
    end
    return (; stats = out, forced, t)
end

"The host arrays `_joint_statistics` reads: the scene's on a CPU, host copies on a GPU (`rms` only for the aperture moments)."
function _statistics_host(st, fp, request)
    sc = st.sc; be = sc.backend
    d = is_cpu(be) ? sc.dev : Adapt.adapt(Array, sc.dev)
    aperture = any(k -> _OPTIONAL_STATS[k].group === :aperture, request)
    return (; d, w = _host(sc.weight), r = _host(st.det_data), model = _host(st.work.model), rms = aperture ? _host(st.rms) : nothing,
            ay = _host(fp.ay), ax = _host(fp.ax), mR = _host(fp.mR))
end

"The forced-photometry table's columns and their types, with `steps` the position steps' (`:position_steps`)."
_forced_types(steps::Bool) = merge((; source_id = Int32, image = Int32, flux = Float32, flux_err = Float32, npix = Int16, chisq = Float32, x = Float32, y = Float32),
                                   steps ? (; dy = Float32, dx = Float32, dy_err = Float32, dx_err = Float32) : (;))

"An empty forced-photometry table, with its columns' types (`steps`: with the position steps)."
_empty_forced(steps::Bool) = (t = _forced_types(steps); StructArray(NamedTuple{keys(t)}(Tuple(T[] for T in values(t)))))

"""
One stamp's own position step, from its sums `st` (the shift group's normal equations in the band flux and the
frame's u and v against the residual): the step that image alone would take from the shared position, its flux free
(the flux eliminated, as `shift_chi2` does per band), and its standard errors, in the image's pixels through
`J = d(y, x)/d(u, v)`. NaN where the stamp has no position information: fewer than 4 good pixels, or a position block
that the flux's elimination leaves near singular (with one pixel, rounding can leave it tiny and indefinite, copilot).
"""
function _image_step(st, J)
    Hv = view(st, _QS[:H]); gv = view(st, _QS[:g]); HFF = Hv[_tri(1, 1, 3)]
    nan = (SVector(NaN, NaN), SVector(NaN, NaN))
    (st[_qi(:n)] >= 4 && HFF > 0) || return nan
    HuF = SVector(Hv[_tri(1, 2, 3)], Hv[_tri(1, 3, 3)])
    H2 = SMatrix{2, 2}(Hv[_tri(2, 2, 3)], Hv[_tri(2, 3, 3)], Hv[_tri(2, 3, 3)], Hv[_tri(3, 3, 3)])
    S = H2 - HuF * HuF' / HFF
    # positive definite, and not mostly cancelled by the elimination
    (S[1, 1] > 1e-8 * H2[1, 1] && S[2, 2] > 1e-8 * H2[2, 2] && det(S) > 1e-8 * S[1, 1] * S[2, 2]) || return nan
    C = inv(S); δ = J * (C * (SVector(gv[2], gv[3]) - HuF * gv[1] / HFF)); Ci = J * C * J'
    (Ci[1, 1] > 0 && Ci[2, 2] > 0 && all(isfinite, δ)) || return nan
    return δ, SVector(sqrt(Ci[1, 1]), sqrt(Ci[2, 2]))
end

"""
The forced-photometry rows of the sources kept: `newid[source_id]` renumbers them (0 drops a row), `images` (when
given) maps the image indices; sorted by source, then image.
"""
function _remap_forced(F, newid, images = nothing)
    G = F[[F.source_id[i] <= length(newid) && newid[F.source_id[i]] > 0 for i in eachindex(F.source_id)]]
    sid = Int32[newid[x] for x in G.source_id]
    img = images === nothing ? collect(G.image) : Int32[images[x] for x in G.image]
    G = StructArray(merge(StructArrays.components(G), (; source_id = sid, image = img)))
    return G[sortperm(collect(zip(G.source_id, G.image)))]
end
