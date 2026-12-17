# The per-image astrometric fit (docs/src/cli/astrometry.md, photometry_image.md step 4): an image's stars matched to
# a reference catalog carried to its epoch, and a polynomial correction of its pixel coordinates fitted to them, its
# order chosen by held-out stars and its error model by REML.  Everything is in the image's pixels; a star's offset is
# where the file's WCS puts its reference match minus where the image sees it, the correction to add.

const M2 = SMatrix{2, 2, Float64, 4}
const V2 = SVector{2, Float64}
const I2 = M2(1, 0, 0, 1)
const MAX_ORDER = 5
const FEW_STARS = 10        # below this many kept stars, the error model's terms are held (docs: "Few stars")
const FOLDS = 5; const BLOCKS = 8

"""
    AstrometryOptions(; kw...)

The options of the astrometric fits, the keys of the configuration's `[astrometry]` table
(docs/src/cli/astrometry.md), with its defaults; `max_order` is the per-image fit's default, 3.  `mag_min` is a
`Dict` from band (a `Symbol`) to the brightest magnitude used; a band it lacks is not cut.  `order` is `:auto` or a
fixed order from 0 to $MAX_ORDER.  `phase_terms` and `phase_p` are the per-image fit's pixel-phase correction: the most
harmonics per axis (0 turns it off) and the level of the tests that choose them ([`fit_image_astrometry`](@ref)).
"""
Base.@kwdef struct AstrometryOptions
    snr_min::Float64 = 50.0
    mag_min::Dict{Symbol, Float64} = Dict{Symbol, Float64}()
    isolation_px::Float64 = 2.0
    isolation_flux::Float64 = 0.1
    order::Union{Symbol, Int} = :auto
    max_order::Int = 3
    reference_match_rad::Float64 = 0.1
    coarse_rad::Float64 = 2.0
    clip::Float64 = 3.0
    clip_tol::Float64 = 0.01
    reference_scale::Bool = true
    reference_floor::Bool = true
    detection_floor::Bool = true
    phase_terms::Int = 3
    phase_p::Float64 = 0.001
end

"A Gaia reference's options: [`GaiaDR3Reference`](@ref) or [`GaiaDR4Reference`](@ref)."
abstract type GaiaReference end

"""
    GaiaDR3Reference(; epoch = 2016.0, g_max = 20.5, ruwe_max = 1.4, isolation = 1.0)

The Gaia DR3 reference's options, the keys of `[astrometry.reference.gaia_dr3]` but its `file`: the Julian year (TCB)
of the catalog's positions, the faintest G and the highest RUWE used, and the isolation in arcsec (no other Gaia
source closer, of any kind).
"""
Base.@kwdef struct GaiaDR3Reference <: GaiaReference
    epoch::Float64 = Sky.GAIA_DR3_EPOCH
    g_max::Float64 = 20.5
    ruwe_max::Float64 = 1.4
    isolation::Float64 = 1.0
end

"""
    GaiaDR4Reference(; epoch = 2017.5, g_max = 20.5, ruwe_max = 1.4, isolation = 1.0, unreliable = false)

The Gaia DR4 reference's options, the keys of `[astrometry.reference.gaia_dr4]` but its `file`: as
[`GaiaDR3Reference`](@ref)'s, at DR4's epoch, and whether sources DR4 flags `unreliable_astrometry` are used too
(`unreliable = true`; by default they are not, though they still count as neighbors in the isolation test).  The
catalog then needs the column `unreliable_astrometry` (`Sky.GAIA_DR4_COLUMNS`).
"""
Base.@kwdef struct GaiaDR4Reference <: GaiaReference
    epoch::Float64 = Sky.GAIA_DR4_EPOCH
    g_max::Float64 = 20.5
    ruwe_max::Float64 = 1.4
    isolation::Float64 = 1.0
    unreliable::Bool = false
end

# Whether the Gaia source `i` passes the reference's cuts on the catalog's own columns (its astrometry carried to the
# epoch, and its isolation, are tested where it is used).
reference_cut(r::GaiaReference, gaia, i) = gaia.phot_g_mean_mag[i] <= r.g_max && gaia.ruwe[i] <= r.ruwe_max
reference_cut(r::GaiaDR4Reference, gaia, i) =
    gaia.phot_g_mean_mag[i] <= r.g_max && gaia.ruwe[i] <= r.ruwe_max && (r.unreliable || !_flagged(gaia.unreliable_astrometry[i]))

# DR4's flag as a catalog may hold it: Bool, or an integer 0 / 1 (-1 or missing for null, which is not flagged).
_flagged(x) = x === missing ? false : x == true

# The catalog has what the reference's cuts read.
check_reference_columns(::GaiaReference, gaia) = nothing
check_reference_columns(r::GaiaDR4Reference, gaia) =
    r.unreliable || hasproperty(gaia, :unreliable_astrometry) ||
    throw(ArgumentError("the Gaia DR4 reference cuts on unreliable_astrometry, a column the catalog does not have (set unreliable = true to use every source)"))

Joint.read_options(::Type{T}, table::AbstractDict; strict::Bool = false, prefix::AbstractString = "") where {T <: Union{AstrometryOptions, GaiaReference}} =
    Joint._options_from(T, table, prefix; strict)
Joint.options_table(x::Union{AstrometryOptions, GaiaReference}) = Dict{String, Any}(string(f) => Joint._toml(getfield(x, f)) for f in fieldnames(typeof(x)))

function Joint.check_options(o::AstrometryOptions)
    o.order === :auto || (o.order isa Int && 0 <= o.order <= MAX_ORDER) || throw(ArgumentError("order must be \"auto\" or an order from 0 to $MAX_ORDER, not $(repr(o.order))"))
    0 <= o.max_order <= MAX_ORDER || throw(ArgumentError("max_order must be from 0 to $MAX_ORDER, not $(o.max_order)"))
    for k in (:reference_match_rad, :clip, :isolation_flux)
        getfield(o, k) > 0 || throw(ArgumentError("$k must be positive, not $(getfield(o, k))"))
    end
    for k in (:coarse_rad, :clip_tol, :isolation_px)
        getfield(o, k) >= 0 || throw(ArgumentError("$k must not be negative, not $(getfield(o, k))"))
    end
    o.phase_terms >= 0 || throw(ArgumentError("phase_terms must not be negative, not $(o.phase_terms)"))
    0 < o.phase_p < 1 || throw(ArgumentError("phase_p must be between 0 and 1, not $(o.phase_p)"))
    return nothing
end

# ------------------------------------------------------------------------------------------------ weighted least squares

# The design: column `j` is the basis of order `k` at star j's normalized position.  Lower orders are its first rows.
function design(qy, qx, k)
    X = Matrix{Float64}(undef, nterms(k), length(qy))
    for j in eachindex(qy)
        basis!(view(X, :, j), k, qy[j], qx[j])
    end
    return X
end

# Σ_j X_jᵀ M_j X_j over the stars `idx`, for per-star symmetric 2 x 2 `M`: the 2p x 2p matrix of the coefficients
# (cy then cx), from its three p x p blocks.
function gram(X, M, idx)
    p = size(X, 1); A = zeros(p, p); B = zeros(p, p); C = zeros(p, p)
    @inbounds for j in idx
        m = M[j]; a, b, c = m[1, 1], (m[1, 2] + m[2, 1]) / 2, m[2, 2]
        for s in 1:p
            xs = X[s, j]
            for r in 1:s
                t = X[r, j] * xs
                A[r, s] += a * t; B[r, s] += b * t; C[r, s] += c * t
            end
        end
    end
    G = Matrix{Float64}(undef, 2p, 2p)
    for s in 1:p, r in 1:s
        G[r, s] = G[s, r] = A[r, s]
        G[p + r, p + s] = G[p + s, p + r] = C[r, s]
        G[r, p + s] = G[s, p + r] = G[p + s, r] = G[p + r, s] = B[r, s]
    end
    return G
end

function predict(X, β, j)
    p = size(X, 1); y = x = 0.0
    @inbounds for r in 1:p
        y += X[r, j] * β[r]; x += X[r, j] * β[p + r]
    end
    return V2(y, x)
end
chi2(r, S) = dot(r, S \ r)

# Weighted least squares of the offsets `d` of the stars `idx` with weights `W`: the coefficients and the normal
# matrix's factorization (its inverse is their covariance); `nothing` when it is singular.
function wfit(X, d, W, idx)
    p = size(X, 1); b = zeros(2p)
    @inbounds for j in idx
        w = W[j] * d[j]
        for r in 1:p
            b[r] += X[r, j] * w[1]; b[p + r] += X[r, j] * w[2]
        end
    end
    length(idx) >= p || return nothing
    F = cholesky(Symmetric(gram(X, W, idx)); check = false)
    # rounding lets a rank-deficient matrix (stars on a line, say) factor: a pivot at rounding's level is singular
    (issuccess(F) && minimum(abs2, diag(F.U)) > 1e-13 * maximum(abs2, diag(F.U))) || return nothing
    return (; β = F \ b, F)
end

"""
Consistency factor for variances estimated from clipped residuals: a correct 2-D Gaussian keeps E[χ² | χ² ≤ clip²] =
2 - clip² e^(-clip²/2) / (1 - e^(-clip²/2)) of its 2 (0.950 at clip 3), so the residual term of the REML objective is
scaled up by 2 / that (1.053).
"""
trunc_kappa(clip) = (e = exp(-clip^2 / 2); 2 / (2 - clip^2 * e / (1 - e)))

"""
The error model Σⱼ = a C_g,j + C_r,j + v I (px², v the floor squared) of the stars `idx`, by restricted maximum
likelihood (REML): the coefficients' weighted least squares alternating with Fisher scoring of (a, v), which the mean
and the covariance parameters of a Gaussian do not couple.  With W = Σ⁻¹ and H = Σ Xⱼᵀ Wⱼ Xⱼ, the score of the REML
objective, Σ log det Σⱼ + log det H + κ rᵀ W r, in θ_k (∂Σⱼ/∂θ_k = Dⱼₖ: C_g,j for a, I for v) is
tr(P D_k) - κ rᵀ W D_k W r and its expected Hessian tr(P D_k P D_l), P = W - W X H⁻¹ Xᵀ W.  Each step is halved up
to 12 times until the objective does not increase, within the bounds a ≥ 1e-4, v ≥ 0; a term at its bound that
the objective would take below it is held there for the step (an active set).  `scale`, `floor` false hold
a = 1, v = 0.  Returns `(; a, v, status)`: `:fitted`; `:degenerate` when the two terms can't be told apart (their Fisher correlation above 0.999, as when Gaia's
covariances are all alike), the floor then fitted alone with a = 1, or the terms held (a = 1, v = 0) when the
Fisher matrix is singular even so; or why the terms are held instead: too few residual degrees of freedom (`:dof`),
or no convergence in `steps` (`:not_converged`).
"""
function reml(X, d, Cg, Cr, idx, a, v; scale, floor, κ, steps = 30)
    free = [k for (k, on) in ((1, scale), (2, floor)) if on]
    isempty(free) && return (; a = 1.0, v = 0.0, status = :fitted)
    2 * (length(idx) - size(X, 1)) > length(free) || return (; a = 1.0, v = 0.0, status = :dof)
    lo = (1e-4, 0.0)
    Dk(k, j) = k == 1 ? Cg[j] : I2                          # ∂Σⱼ/∂θ_k
    function state(θ)
        local W, f, r, obj
        W = similar(Cg); r = similar(d); obj = 0.0
        for j in idx
            S = θ[1] * Cg[j] + Cr[j] + θ[2] * I2
            W[j] = inv(S); obj += log(det(S))
        end
        f = wfit(X, d, W, idx); f === nothing && return nothing
        for j in idx
            r[j] = d[j] - predict(X, f.β, j); obj += κ * dot(r[j], W[j] * r[j])
        end
        return (; W, f, r, obj = obj + logdet(f.F))
    end
    θ = [a, v]; st0 = state(θ); st0 === nothing && return (; a = 1.0, v = 0.0, status = :degenerate)
    st = st0                                             # (θ is updated in place and st keeps st0's type: neither is boxed)
    for step in 1:steps
        (; W, f, r) = st; Hi = inv(f.F)
        A = [gram(X, [W[j] * Dk(k, j) * W[j] for j in eachindex(d)], idx) for k in free]
        P = [Hi * Ak for Ak in A]
        g = [sum(tr(W[j] * Dk(k, j)) - κ * dot(W[j] * r[j], Dk(k, j) * (W[j] * r[j])) for j in idx) - tr(P[ki]) for (ki, k) in enumerate(free)]
        F = [sum(tr(W[j] * Dk(k, j) * W[j] * Dk(l, j)) for j in idx) - 2tr(Hi * gram(X, [W[j] * Dk(k, j) * W[j] * Dk(l, j) * W[j] for j in eachindex(d)], idx)) +
             tr(P[ki] * P[li]) for (ki, k) in enumerate(free), (li, l) in enumerate(free)]
        # the scale and the floor are one term (correlated above 0.999) when Gaia's covariances are all alike: fit the floor alone
        length(free) == 2 && abs(F[1, 2]) >= 0.999 * sqrt(F[1, 1] * F[2, 2]) &&
            return merge(reml(X, d, Cg, Cr, idx, 1.0, v; scale = false, floor, κ, steps), (; status = :degenerate))
        all(isfinite, g) || return (; a = 1.0, v = 0.0, status = :degenerate)
        # a term at its bound that the objective would take below it stays there; the step is over the others
        on = [ki for (ki, k) in enumerate(free) if !(θ[k] <= lo[k] && g[ki] > 0)]
        isempty(on) && return (; a = θ[1], v = θ[2], status = :fitted)
        Fc = cholesky(Symmetric(F[on, on]); check = false)
        issuccess(Fc) || return (; a = 1.0, v = 0.0, status = :degenerate)
        δ = zeros(length(free)); δ[on] .= -(Fc \ g[on]); old = copy(θ); t = 1.0; new = nothing
        for _ in 1:13
            θt = copy(old)
            for (ki, k) in enumerate(free)
                θt[k] = max(old[k] + t * δ[ki], lo[k])
            end
            nt = state(θt)
            nt !== nothing && nt.obj <= st.obj + 1e-12 * abs(st.obj) && (copyto!(θ, θt); new = nt; break)
            t /= 2
        end
        new === nothing && return (; a = θ[1], v = θ[2], status = :fitted)   # no decrease along the step: at the optimum to rounding
        st = new::typeof(st0)
        all(abs(θ[k] - old[k]) <= 1e-4 * abs(old[k]) + 1e-10 for k in free) && return (; a = θ[1], v = θ[2], status = :fitted)
    end
    return (; a = 1.0, v = 0.0, status = :not_converged)
end

"""
The clipped fit of the stars `idx0`: fit, then drop for good every star whose χ² (with the error model) exceeds
`clip²`, until a round drops at most `clip_tol` of the stars still in, or until a round would leave fewer stars than coefficients (it is then not applied).  The error model is fitted on the kept stars
each round by [`reml`](@ref) (`model = (; scale, floor)`) or held (`model = (; a, v)`).  Returns `(; β, F, a, v,
status, keep, stopped)`, `stopped` when a round was not applied, or `nothing` when a fit is singular.
"""
function clipped_fit(X, d, Cg, Cr, idx0, model; clip, clip_tol, iters = 30)
    held = hasproperty(model, :a)
    a, v = held ? (Float64(model.a), Float64(model.v)) : (1.0, model.floor ? 1e-4 : 0.0)
    status = :fitted; keep = collect(idx0); κ = trunc_kappa(clip); W = similar(Cg); stopped = false
    for it in 1:iters
        if !held
            R = reml(X, d, Cg, Cr, keep, a, v; model.scale, model.floor, κ = it == 1 ? 1.0 : κ)
            a, v, status = R.a, R.v, R.status
        end
        _weights!(W, Cg, Cr, idx0, a, v); f = wfit(X, d, W, keep); f === nothing && return nothing
        new = _within_clip(X, d, Cg, Cr, keep, f.β, a, v, clip)
        length(new) < size(X, 1) && (stopped = true; break)   # never clip below the coefficients' number: keep the last set
        dropped = length(keep) - length(new); keep = new
        dropped <= clip_tol * length(keep) && break
    end
    f = wfit(X, d, _weights!(W, Cg, Cr, idx0, a, v), keep); f === nothing && return nothing
    return (; f.β, f.F, a, v, status, keep, stopped)
end

_weights!(W, Cg, Cr, idx, a, v) = (for j in idx; W[j] = inv(a * Cg[j] + Cr[j] + v * I2); end; W)
_within_clip(X, d, Cg, Cr, keep, β, a, v, clip) = [j for j in keep if chi2(d[j] - predict(X, β, j), a * Cg[j] + Cr[j] + v * I2) <= clip^2]

# The fit with the error model fitted (per the options) when at least FEW_STARS stars stay in after clipping, else
# held (scale 1, floor 0) and refitted so on the stars still in (what clipping dropped stays out), with the reason in
# `status` (`:few` for too few stars).
function fit_error_model(X, d, Cg, Cr, idx, em; clip, clip_tol)
    length(idx) >= FEW_STARS && (em.scale || em.floor) || return clipped_fit(X, d, Cg, Cr, idx, (; a = 1.0, v = 0.0); clip, clip_tol)
    w = clipped_fit(X, d, Cg, Cr, idx, em; clip, clip_tol)
    (w === nothing || length(w.keep) >= FEW_STARS) && return w
    w = clipped_fit(X, d, Cg, Cr, w.keep, (; a = 1.0, v = 0.0); clip, clip_tol)
    return w === nothing ? nothing : merge(w, (; status = :few))
end

# ---------------------------------------------------------------------------------------------------- the order

"""
Each order of 0 to `K` fitted with each fold left out in turn (the error model held at `(a, v)`) and scored on that
fold: every held-out star's χ², capped at clip².  The folds deal the image's 8 x 8 blocks out evenly (fold = (by + 2bx)
mod 5).  An order that can't be solved with some fold left out is not a candidate.  The image takes the lowest
candidate whose mean loss is within one standard error of the best one's; the standard error is of the mean paired
difference from the best, with the blocks as the units (a cluster-robust estimate: neighboring stars share errors), a
heuristic for the choice rather than a test.  Returns the per-order table and the choice (`nothing` with no candidate).
"""
function choose_order(X, d, Cg, Cr, block, K, a, v; clip, clip_tol)
    n = length(d); C = [a * Cg[j] + Cr[j] + v * I2 for j in 1:n]
    fold = [mod(b[1] + 2b[2], FOLDS) for b in block]
    L = fill(NaN, n, K + 1); R = fill(NaN, 2, n, K + 1)
    cand = falses(K + 1)
    for k in 0:K
        Xk = view(X, 1:nterms(k), :); ok = true
        for fo in 0:(FOLDS - 1)
            te = findall(==(fo), fold); isempty(te) && continue
            w = clipped_fit(Xk, d, Cg, Cr, findall(!=(fo), fold), (; a, v); clip, clip_tol)
            w === nothing && (ok = false; break)
            for j in te
                r = d[j] - predict(Xk, w.β, j)
                L[j, k + 1] = min(chi2(r, C[j]), clip^2)
                R[1, j, k + 1] = min(r[1]^2, clip^2 * C[j][1, 1]); R[2, j, k + 1] = min(r[2]^2, clip^2 * C[j][2, 2])
            end
        end
        cand[k + 1] = ok
    end
    rms = [cand[k + 1] ? sqrt.(vec(mean(view(R, :, :, k + 1); dims = 2))) : [NaN, NaN] for k in 0:K]
    p = pick_order(L, cand, block)
    table = [(; order = k, candidate = cand[k + 1], loss = p.loss[k + 1], se = p.se[k + 1], rms_y = rms[k + 1][1], rms_x = rms[k + 1][2]) for k in 0:K]
    return (; table, order = p.order)
end

"""
The lowest order (columns of `L`, orders 0 to K, rows the held-out units) among the candidates `cand` whose mean loss
is within one standard error of the best one's, the standard error of the mean paired difference from the best with
the `block`s as the units (each row's).  Returns each order's mean `loss`, its standard error `se`, and the `order`
picked (`nothing` with no candidate).
"""
function pick_order(L, cand, block)
    n = size(L, 1); K = size(L, 2) - 1
    loss = [cand[k + 1] ? mean(view(L, :, k + 1)) : NaN for k in 0:K]
    ks = [k for k in 0:K if cand[k + 1]]
    isempty(ks) && return (; loss, se = fill(NaN, K + 1), order = nothing)
    best = ks[argmin(loss[ks .+ 1])]
    ids = unique(block); bi = [findfirst(==(b), ids) for b in block]
    function se(k)
        Δ = view(L, :, k + 1) .- view(L, :, best + 1); m = mean(Δ)
        T = zeros(length(ids)); nb = zeros(length(ids))
        for j in 1:n
            T[bi[j]] += Δ[j]; nb[bi[j]] += 1
        end
        B = length(ids)
        return B < 2 ? Inf : sqrt(B / (B - 1) * sum(abs2, T .- nb .* m)) / n
    end
    ses = [cand[k + 1] ? (k == best ? 0.0 : se(k)) : NaN for k in 0:K]
    return (; loss, se = ses, order = first(k for k in ks if loss[k + 1] <= loss[best + 1] + ses[k + 1]))
end

# ---------------------------------------------------------------------------------------------------- matching

"""
    select_stars(stars, band, options::AstrometryOptions, pixel_origin; cut = true) -> (; ys, xs, ye, xe, xyc, f, fe, mag, sel)

An image's catalog `stars` (columns as [`fit_image_astrometry`](@ref) takes them) cut as both astrometric fits cut it: a position
and a covariance, S/N at least `snr_min`, no brighter than the band's `mag_min`, and no catalog neighbor within
`isolation_px` brighter than `isolation_flux` times the star.  Returns the positions (1-based), their errors, the
fluxes, their errors, the magnitudes (`nothing` without a `mag_<band>` column), and `sel`, the rows kept: every row
without `cut` (a catalog cut already, by these options).
"""
function select_stars(stars, band, o::AstrometryOptions, pixel_origin; cut::Bool = true)
    s = 1 - pixel_origin
    ys = Float64.(stars.y) .+ s; xs = Float64.(stars.x) .+ s
    f = Float64.(getproperty(stars, Symbol(:flux_, band))); fe = Float64.(getproperty(stars, Symbol(:flux_err_, band)))
    mmin = get(o.mag_min, Symbol(band), nothing); mc = Symbol(:mag_, band)
    mag = mmin === nothing && mc ∉ propertynames(stars) ? nothing : Float64.(getproperty(stars, mc))
    ye, xe, xyc = Float64.(stars.y_err), Float64.(stars.x_err), Float64.(stars.xy_cov)
    cut || return (; ys, xs, ye, xe, xyc, f, fe, mag, sel = collect(eachindex(xs)))
    busy = crowded(permutedims(hcat(ys, xs)), o.isolation_px, (i, j) -> !(f[j] < o.isolation_flux * f[i]))
    usable(i) = all(isfinite, (ys[i], xs[i], ye[i], xe[i], xyc[i])) && ye[i] > 0 && xe[i] > 0 && abs(xyc[i]) < ye[i] * xe[i]   # a position and a covariance
    sel = findall(i -> usable(i) && !busy[i] && f[i] / fe[i] >= o.snr_min && (mmin === nothing || (isfinite(mag[i]) && mag[i] >= mmin)), eachindex(xs))
    return (; ys, xs, ye, xe, xyc, f, fe, mag, sel)
end

# The offset (px) of the stars `S` from their reference matches `G` (2 x n each) before matching: the peak of every
# star - reference offset within `R`, binned at `r` / 2, refined to the median of the offsets within `r` of the peak.
# Chance pairs spread evenly over the bins, so `R` can be generous.  Ties go to the first bin in column order.
coarse_offset(S, G, R, r) = first(_coarse_offset(S, G, R, r))
# The same and the number of pairs within `R`, the stars taken in blocks so that the pairs needn't all be held at once
# (an image's stars against every aligned image's, in a deep stack).
function _coarse_offset(S, G, R, r; block = 8192)
    (R > 0 && !isempty(S) && !isempty(G)) || return zero(V2), 0
    h = r / 2; m = ceil(Int, R / h); H = zeros(Int, 2m + 1, 2m + 1); npairs = Ref(0)
    grid = Joint.cell_grid(KA.CPU(), G, R)               # the reference's grid, once for every block and both passes
    function pairs(f)                                   # f(δ) for every star - reference offset within R
        for b in Iterators.partition(axes(S, 2), block)
            nl = cross_pairs(KA.CPU(), S[:, b], G, R; grid)
            for (k, i) in enumerate(b), q in nl.ptr[k]:(nl.ptr[k + 1] - 1)
                f(V2(S[1, i] - G[1, nl.idx[q]], S[2, i] - G[2, nl.idx[q]]))
            end
        end
    end
    pairs() do δ
        npairs[] += 1
        a, c = round.(Int, δ ./ h) .+ m .+ 1
        checkbounds(Bool, H, a, c) && (H[a, c] += 1)
    end
    npairs[] == 0 && return zero(V2), 0
    pk = V2((Tuple(argmax(H)) .- m .- 1) .* h)
    near = V2[]; pairs(δ -> norm(δ - pk) <= r && push!(near, δ))
    return V2(median(first.(near)), median(last.(near))), npairs[]
end

# Mutual nearest neighbors within `r` of the points `S` and `G` (2 x n each): pairs (i, j), each point in one at most.
function mutual_matches(S, G, r)
    (isempty(S) || isempty(G)) && return Tuple{Int, Int}[]
    a = nearest_within(KA.CPU(), S, G, r); b = nearest_within(KA.CPU(), G, S, r)
    return [(i, Int(a[i])) for i in eachindex(a) if a[i] > 0 && b[a[i]] == i]
end

# Whether each point of `P` (2 x n) has a neighbor within `r` that `crowds(i, j)` (both orders are asked).
function crowded(P, r, crowds)
    c = falses(size(P, 2)); r > 0 || return c
    nl = pairs_within(KA.CPU(), P, r)
    for i in axes(P, 2), q in nl.ptr[i]:(nl.ptr[i + 1] - 1)
        j = nl.idx[q]
        crowds(i, j) && (c[i] = true); crowds(j, i) && (c[j] = true)
    end
    return c
end


"""
The per-image fit's step 4, shared with `register`'s excluded images: the error model (a scale on `Cg`, the reference
side's covariance, and one floor) once on all `n` offsets `d` (affine, or a shift with few), the order with it held
(chosen by held-out stars, fixed, or the order-0 fallback), and the clipped fit at that order.  `X` is the design at
order `K`, `block` each offset's block on the image.  Warnings go through `warn!`; `what` names the offsets in an error.
"""
function fit_offsets(X, d, Cgm, Cr, block, K, o::AstrometryOptions; warn!, name, what = "reference matches")
    n = length(d); all_ = collect(1:n)
    fixed = o.order === :auto ? nothing : o.order
    em = (; scale = o.reference_scale, floor = o.reference_floor || o.detection_floor)
    fit_kw = (; clip = o.clip, clip_tol = o.clip_tol)
    n < FEW_STARS && warn!("the map rests on $n stars (fewer than $FEW_STARS): its error model's terms are held (scale 1, floor 0)")
    k0 = n >= FEW_STARS && K >= 1 ? 1 : 0
    w0 = fit_error_model(view(X, 1:nterms(k0), :), d, Cgm, Cr, all_, em; fit_kw...)
    w0 === nothing && k0 == 1 && (w0 = fit_error_model(view(X, 1:1, :), d, Cgm, Cr, all_, em; fit_kw...))
    a0, v0 = w0 === nothing ? (1.0, 0.0) : (w0.a, w0.v)
    cv = choose_order(X, d, Cgm, Cr, block, K, a0, v0; fit_kw...)
    if fixed !== nothing
        k = fixed; how = :fixed
    elseif cv.order === nothing
        k = 0; how = :fallback
        warn!("no order could be solved with every fold left out in turn: order 0 on all $n matches, not chosen by held-out stars")
    else
        k = cv.order; how = :auto
    end
    w = fit_error_model(view(X, 1:nterms(k), :), d, Cgm, Cr, all_, em; fit_kw...)
    w === nothing && throw(ArgumentError("image $name: an order-$k map can't be solved with its $n $what"))
    used = length(w.keep)
    w.stopped && warn!("clipping stopped short: its next round would have left fewer stars than the order-$k map's $(nterms(k)) coefficients per axis, so stars beyond clip are kept")
    used < FEW_STARS && n >= FEW_STARS && warn!("the map rests on $used stars after clipping (fewer than $FEW_STARS): its error model's terms are held (scale 1, floor 0)")
    how === :fixed && used < FEW_STARS * nterms(k) && warn!("order $k rests on $used stars, fewer than $FEW_STARS per coefficient ($(nterms(k)) per axis)")
    status = !(em.scale || em.floor) ? :held : n < FEW_STARS ? :few : w.status
    status === :degenerate && warn!("the scale on the reference's covariance can't be told from the floor: the scale is held at 1, the floor fitted")
    status in (:dof, :not_converged) && warn!("the error model's terms are held (scale 1, floor 0): $(status === :dof ? "too few degrees of freedom" : "REML did not converge")")
    return (; k, how, w, cv, status)
end

# ------------------------------------------------------------------------------------------------- the observer and time

# The TT MJD of the UTC MJD `utc`, and the TCB MJD (by the IAU's definition TDB = TCB - L_B (TCB - T0) + TDB0, with TDB
# taken as TT, from which it differs by under 2 ms).
_tt_mjd(utc) = CrowdPhot._tai_mjd(utc, "utc") + 32.184 / 86400
_tcb_mjd(tt) = (tt - CrowdPhot._TDB0 / 86400 - CrowdPhot._L_B * CrowdPhot._MJD_T0) / (1 - CrowdPhot._L_B)

"""
    gaia_years(epoch, catalog_epoch) -> Float64

Julian years from the catalog's epoch, a Julian year in TCB ([`Sky.GAIA_DR4_EPOCH`](@ref) or
[`Sky.GAIA_DR3_EPOCH`](@ref), the epoch of the catalog's own release), to the UTC MJD `epoch`.
"""
gaia_years(epoch::Real, catalog_epoch::Real) = (_tcb_mjd(_tt_mjd(epoch)) - (51544.5 + (catalog_epoch - 2000) * 365.25)) / 365.25

"""
    observer_position(epoch, observer = nothing; fallback = :earth, image = "") -> SVector{3}

The observatory's barycentric position (AU, ICRS axes) at the UTC MJD `epoch`: `observer` when the image gives it (a
loader's `observer`), else Earth's center (`fallback = :earth`), or 1.01 times Earth's distance from the Sun, near L2
(`:l2`, with a warning naming `image`: an L2 observatory's file without its ephemeris).  Earth's position is SOFA's
`epv00` (within a few km), at TDB taken as TT.
"""
function observer_position(epoch::Real, observer = nothing; fallback::Symbol = :earth, image::AbstractString = "")
    observer === nothing || return SVector{3, Float64}(observer...)
    fallback in (:earth, :l2) || throw(ArgumentError("fallback must be :earth or :l2, not $(repr(fallback))"))
    e = SOFA.epv00(2400000.5, _tt_mjd(epoch))
    fallback === :earth && return SVector{3, Float64}(e.bary[1])
    @warn "image $image: no ephemeris; the observatory is taken to be 1.01 times Earth's distance from the Sun, near L2"
    return SVector{3, Float64}(e.bary[1] - e.helio[1] + 1.01 * e.helio[1])
end

# ------------------------------------------------------------------------------------------------------- the fit

"""
    fit_image_astrometry(stars, gaia, image; options = AstrometryOptions(), reference = GaiaDR4Reference(),
                         pixel_origin = 1, observer = image.observer, observer_fallback = :earth)
        -> (; map, report)

An image's astrometric correction from its catalog `stars` and the Gaia catalog `gaia` (docs/src/cli/astrometry.md
and photometry_image.md, step 4).  `image` is a loader's image (or its metadata): its `name`, `ny`, `nx`, `to_sky`,
`band` and `epoch`.  `stars` has the columns `x`, `y` (in `pixel_origin`), `x_err`, `y_err`, `xy_cov`, and
`flux_<band>`, `flux_err_<band>` and, with a `mag_min` for the band, `mag_<band>`; `gaia` has Gaia DR4's columns
([`Sky.GAIA_DR4_COLUMNS`](@ref)), or DR3's ([`Sky.GAIA_DR3_COLUMNS`](@ref)) with `reference = GaiaDR3Reference()`.  Each is a table whose columns are its properties (a `NamedTuple` of vectors, say).

1. Gaia is carried to the image's epoch from the observatory (`observer`, or with `nothing` by `observer_fallback`,
   [`observer_position`](@ref)) with its full covariance, cut to `g_max`, `ruwe_max` and `isolation`, and placed on
   the image's pixels through its file WCS.
2. The image's stars are cut to S/N ≥ `snr_min`, no brighter than `mag_min`, and no neighbor within `isolation_px`
   brighter than `isolation_flux` times the star.
3. They are matched to Gaia, mutual nearest neighbors within `reference_match_rad` about the peak of all offsets
   within `coarse_rad`.  Each match gives an offset: where the file's WCS puts the Gaia star minus where the image sees
   it.
4. The error model, a scale on Gaia's covariance and one isotropic floor (`reference_scale`, `reference_floor` or
   `detection_floor`), is fitted once on all matches by REML; with it held, the order is chosen by held-out stars;
   then the chosen order is fitted with its own error model, with clipping at `clip`.
5. The pixel-phase correction (`phase_terms` > 0): [`fit_phase_bias`](@ref) on the kept matches' residuals from the
   map, weighted by their covariances under the error model, its harmonics chosen by nested tests at `phase_p`
   ([`select_phase_bias`](@ref)), from none to `phase_terms`. When at least one is kept,
   the matches are moved by `-b(φ)` and step 4 is done again. It is not tested when the error model was not fitted
   (its terms held by the options or by few stars) or the map rests on fewer than 10 stars per coefficient.

Returns the [`AstrometricMap`](@ref), in `pixel_origin`, or `nothing` with no matches, `phase`, the
[`PhaseBias`](@ref) when it was applied (else `nothing`), which the image's positions and PSF should take, and
`report`, the statistics `record.toml` holds: the matches, stars used, the coarse offset (`(dy, dx)` px, as a correction), the
order and how it was chosen (`:auto`, `:fixed`, or `:fallback` when no order could be solved with every fold left
out), the held-out table (`cv`: each order's mean loss, its standard error, and held-out rms in y and x), the scale and
floor and how they were found (`error_model`: `:fitted`, `:held` by the options, `:few` stars, `:dof`,
`:degenerate`, or `:not_converged`), the clipped rms in y and x, whether clipping stopped short (`clip_stopped`: its
next round would have left fewer stars than coefficients, with a warning), the map's error over the image
([`map_error`](@ref)), the per-match table (`matches`, its positions and offsets corrected for the phase bias when it
was applied), the phase correction (`phase`: `applied`, the harmonics kept, `terms`, and why none, `reason`; when tested, the
coefficients `cy`, `cx` (with one harmonic when none was kept), their covariance `cov`, `chi2`, `dof`, `p`, the rms over
phase `rms_y`, `rms_x`, px, and each nested test, `steps`), and the warnings given.
"""
function fit_image_astrometry(stars, gaia, image; options::AstrometryOptions = AstrometryOptions(), reference::GaiaReference = GaiaDR4Reference(),
                              pixel_origin::Integer = 1, observer = image.observer,
                              observer_fallback::Symbol = :earth)
    o = options; Joint.check_options(o)
    name = String(image.name); ny, nx = Int(image.ny), Int(image.nx); band = String(image.band); to_sky = image.to_sky
    isfinite(image.epoch) || throw(ArgumentError("image $name: the astrometric fit needs the image's epoch, which its file does not give"))
    warnings = String[]
    warn!(msg) = msg in warnings || (push!(warnings, msg); @warn "image $name: $msg")      # once each: step 4 can run twice

    # 1. Gaia on the image's pixels (1-based, as `to_sky`), with its covariance in (y, x) px², and on the frame, a
    # tangent plane at the image's scale, where distances are angles whatever the pixels' shape
    check_reference_columns(reference, gaia)
    obs = observer_position(image.epoch, observer; fallback = observer_fallback, image = name)
    g = Sky.gaia_at_epoch(gaia, gaia_years(image.epoch, reference.epoch), obs)
    frame = TanGrid([ImageFootprint((ny, nx), to_sky; band, name)])
    pm = PolyMap(to_sky, (ny, nx), frame)
    ra0 = Float64.(gaia.ra); dec0 = Float64.(gaia.dec)
    near_frame = [isfinite(ra0[i]) && isfinite(dec0[i]) && dot(Sky.sky_vector(ra0[i], dec0[i]), Sky.sky_vector(frame.ra0, frame.dec0)) > cosd(10) for i in eachindex(ra0)]
    U0 = fill(NaN, 2, length(ra0))
    for i in findall(near_frame)
        U0[:, i] .= world_to_grid(frame, ra0[i], dec0[i])
    end
    lonely = .!crowded(U0, reference.isolation / frame.scale, (i, j) -> true)
    b = pm.bbox; gi = Int[]; G = V2[]; GU = V2[]; Cg = M2[]
    for i in eachindex(ra0)
        (near_frame[i] && lonely[i] && isfinite(g.ra[i]) && all(isfinite, g.cov[i]) && reference_cut(reference, gaia, i)) || continue
        u, v = world_to_grid(frame, g.ra[i], g.dec[i])
        b[1] <= u <= b[2] && b[3] <= v <= b[4] || continue
        y, x, J = pm(u, v)
        (0.5 <= y <= ny + 0.5 && 0.5 <= x <= nx + 0.5) || continue
        Js = inv(3.6e6 * Joint._sky_jacobian(frame, u, v))          # frame px per mas
        Jyx = J * Js                                                 # (y, x) px per mas of (α*, δ)
        push!(gi, i); push!(G, V2(y, x)); push!(GU, V2(u, v)); push!(Cg, Jyx * g.cov[i] * Jyx')
    end

    # 2. the image's stars (positions converted to 1-based)
    s = 1 - pixel_origin
    (; ys, xs, ye, xe, xyc, sel) = select_stars(stars, band, o, pixel_origin)

    # 3. the matches, on the frame (in arcsec / frame.scale), around the peak of all offsets
    S = zeros(2, length(sel))
    for (c, k) in enumerate(sel)
        S[:, c] .= world_to_grid(frame, to_sky(ys[k], xs[k])...)
    end
    Gm = isempty(GU) ? zeros(2, 0) : reduce(hcat, GU)
    R = o.coarse_rad / frame.scale; r = o.reference_match_rad / frame.scale
    s0 = coarse_offset(S, Gm, R, r)
    pairs = mutual_matches(S .- s0, Gm, r)
    _, _, Jc = pm(world_to_grid(frame, to_sky((ny + 1) / 2, (nx + 1) / 2)...)...)
    report = (; image = name, n_reference = length(G), n_stars = length(sel), n_matched = length(pairs), coarse_offset = Tuple(Jc * -s0))
    if isempty(pairs)
        warn!("no star matches the reference: no astrometric correction")
        return (; map = nothing, phase = nothing, report = merge(report, (; reason = "no matches", warnings)))
    end
    st = [sel[i] for (i, _) in pairs]
    d = [G[j] - V2(ys[k], xs[k]) for ((_, j), k) in zip(pairs, st)]
    Cr = [M2(ye[k]^2, xyc[k], xyc[k], xe[k]^2) for k in st]
    Cgm = [Cg[j] for (_, j) in pairs]
    n = length(d); all_ = collect(1:n)
    mf = map_frame(ny, nx, pixel_origin)
    qy = (ys[st] .- s .- mf.y0) ./ mf.h; qx = (xs[st] .- s .- mf.x0) ./ mf.h
    block = [(clamp(floor(Int, (ys[k] - 0.5) / ny * BLOCKS), 0, BLOCKS - 1), clamp(floor(Int, (xs[k] - 0.5) / nx * BLOCKS), 0, BLOCKS - 1)) for k in st]
    K = max(o.max_order, o.order === :auto ? 0 : o.order)
    X = design(qy, qx, K)

    # 4. the error model, the order, and the fit
    (; k, how, w, cv, status) = fit_offsets(X, d, Cgm, Cr, block, K, o; warn!, name)
    used = length(w.keep)

    # 5. the pixel-phase correction: fitted to the kept matches' residuals (each detection minus where the map puts its
    # reference star: the bias's sign) after the map, which it is orthogonal to, its harmonics chosen by nested tests;
    # when significant, the matches are moved by -b and step 4 is done again
    yd = ys[st] .- s; xd = xs[st] .- s                     # the detections, in pixel_origin (a phase is the same in any)
    phase = (; applied = false, terms = 0, reason = "")
    pb = nothing; sel = nothing
    if o.phase_terms == 0
        phase = (; applied = false, terms = 0, reason = "off (phase_terms = 0)")
    elseif !(status in (:fitted, :degenerate))            # :degenerate holds the scale and fits the floor
        phase = (; applied = false, terms = 0, reason = "the error model was not fitted ($status)")
    elseif used < FEW_STARS * 4
        phase = (; applied = false, terms = 0, reason = "$used stars, fewer than $(FEW_STARS * 4) ($FEW_STARS per coefficient)")
    else
        kk = w.keep; Xk0 = view(X, 1:nterms(k), :)
        sel = select_phase_bias(yd[kk], xd[kk], [-(d[j] - predict(Xk0, w.β, j)) for j in kk], [w.a * Cgm[j] + Cr[j] + w.v * I2 for j in kk];
                                max_terms = o.phase_terms, p = o.phase_p, min_per_coefficient = FEW_STARS)
        sel.fit === nothing && (phase = (; applied = false, terms = 0, reason = "the stars' phases can't determine a bias (too few distinct phases)"))
    end
    if sel !== nothing && sel.fit !== nothing
        f = sel.fit; applied = sel.terms > 0
        ry, rx = phase_rms(f.bias)
        phase = (; applied, terms = sel.terms,
                 reason = applied ? "" : "not significant (the first harmonic's p = $(round(first(sel.steps).p; sigdigits = 3)), phase_p = $(o.phase_p))",
                 cy = f.bias.cy, cx = f.bias.cx, cov = [f.cov[i, :] for i in axes(f.cov, 1)], chi2 = f.chi2, dof = f.dof, p = f.p,
                 rms_y = ry, rms_x = rx, steps = sel.steps)
        if applied
            pb = f.bias
            d = [d[j] + V2(phase_bias(pb, yd[j], xd[j])...) for j in 1:n]
            (; k, how, w, cv, status) = fit_offsets(X, d, Cgm, Cr, block, K, o; warn!, name)
            used = length(w.keep)
        end
    end

    p = nterms(k); Xk = view(X, 1:p, :)
    m = AstrometricMap(pixel_origin, k, mf.y0, mf.x0, mf.h, w.β[1:p], w.β[(p + 1):(2p)], inv(w.F))   # β is cy, then cx
    res = [d[j] - predict(Xk, w.β, j) for j in 1:n]
    kept = falses(n); kept[w.keep] .= true
    rms = [sqrt(mean(res[j][c]^2 for j in w.keep)) for c in 1:2]
    corr = pb === nothing ? fill((0.0, 0.0), n) : [phase_bias(pb, yd[j], xd[j]) for j in 1:n]
    matches = (; y = yd .- first.(corr), x = xd .- last.(corr), dy = first.(d), dx = last.(d), used = kept,
               chi2 = [chi2(res[j], w.a * Cgm[j] + Cr[j] + w.v * I2) for j in 1:n], source_id = gaia.source_id[gi[[j for (_, j) in pairs]]])
    report = merge(report, (; n_used = used, order = k, order_choice = how, cv = cv.table, scale = w.a, floor = sqrt(w.v), error_model = status,
                            rms_y = rms[1], rms_x = rms[2], clip_stopped = w.stopped, map_error = map_error(m, ny, nx), matches, phase, warnings))
    return (; map = m, phase = pb, report)
end
