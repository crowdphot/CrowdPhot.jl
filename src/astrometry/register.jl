# The registration of every image's catalog in one solve (docs/src/cli/register.md): an increment to each image's
# astrometric correction, a polynomial in its pixels, fitted to every star the images share and to the reference, with
# each star's position eliminated (a 2 x 2 Schur complement per star).  Ported from the 1054 prototype
# (catalog_registration.jl) with the additive sign: an increment is added to the image's pixel coordinates before its
# file WCS, as the map of `photometry image` is.  Positions are compared on one tangent plane, `frame`, in its pixels.

const LINEARIZATION_TOL = 1e-4   # px: a solve whose linear positions are farther than this from the exact ones re-linearizes
const EPOCH_GAP = 30.0           # days: consecutive exposures farther apart start a new epoch (docs: "Epochs")
const SCHUR_CHUNK = 512          # stars per Schur update
const SCHUR_MINSET = 256         # an image set with this many stars gets chunks of its own
const STAR_CHUNK = 256           # stars per part of a threaded sum: fixed, so that the sums do not depend on the threads
const GRID = 17                  # points per side of the detector grid the maps are compared on

"""
    RegisterOptions(; common_max_order = nothing, crossmatch_rad = 0.1, max_solves = 8, exclude = String[],
                    band_check = true, epoch_check = true)

`register`'s own options, the keys of the configuration's `[register]` table (docs/src/cli/register.md): the highest
order tried for the part common to all images (`nothing`: the fit's `max_order`), the radius (arcsec) within which
detections in different images are the same star, the most solves of each fit, the names of the images left out of the
solve (each fitted afterwards against the others), and the band and epoch checks.
"""
Base.@kwdef struct RegisterOptions
    common_max_order::Union{Nothing, Int} = nothing
    crossmatch_rad::Float64 = 0.1
    max_solves::Int = 8
    exclude::Vector{String} = String[]
    band_check::Bool = true
    epoch_check::Bool = true
end

function Joint.check_options(r::RegisterOptions)
    r.common_max_order === nothing || 0 <= r.common_max_order <= MAX_ORDER ||
        throw(ArgumentError("common_max_order must be from 0 to $MAX_ORDER, not $(r.common_max_order)"))
    r.crossmatch_rad > 0 || throw(ArgumentError("crossmatch_rad must be positive, not $(r.crossmatch_rad)"))
    r.max_solves >= 1 || throw(ArgumentError("max_solves must be at least 1, not $(r.max_solves)"))
    return nothing
end

# The order of each term of an order-k polynomial, in the order of `poly_terms`.
term_orders(k) = [n for n in 0:k for _ in 0:n]

# The Cholesky factor `L` of a 2 x 2 positive definite `A` (A = L Lᵀ).
function chol2(A::M2)
    l11 = sqrt(A[1, 1]); l21 = A[2, 1] / l11
    return M2(l11, l21, 0.0, sqrt(A[2, 2] - l21^2))
end

# What the solve works on.  Detections (selected stars of every image), stars (their cross-identified groups), and the
# reference; `v`, `J` and `corr` are each detection's linearization (below), which the solves update.
mutable struct Registration
    names::Vector{String}
    bands::Vector{String}
    ny::Vector{Int}
    nx::Vector{Int}
    origin::Vector{Int}
    to_sky::Vector{Any}
    epoch::Vector{Float64}
    prior::Vector{Union{Nothing, AstrometricMap}}
    excluded::Vector{Bool}
    frame::TanGrid
    K::Int
    nt::Int
    # detections
    img::Vector{Int}
    row::Vector{Int}           # the row in its image's catalog
    p::Vector{V2}              # (y, x), 1-based
    C::Vector{M2}              # its position covariance, image px²
    X::Matrix{Float64}         # the basis at order K at its position, nt x n
    P::Vector{V2}              # the image's map from `photometry image` there
    corr::Vector{V2}           # frame px: its star's motion from the image's epoch to the reference's (Gaia-matched only)
    v::Vector{V2}              # the linearization: its frame position is v + J Δ(p) for an increment Δ
    J::Vector{M2}              # ∂(frame)/∂(pixel) at the linearization point
    mag::Vector{Float64}
    snr::Vector{Float64}
    block::Vector{Int}         # its 8 x 8 block on its image
    star::Vector{Int}          # 0: in no star
    # stars
    members::Vector{Vector{Int}}
    ref::Vector{Int}           # the matched reference star, 0 without
    sfold::Vector{Int}
    sblock::Vector{Int}
    # the reference, at its time and on the frame
    g::Vector{V2}
    Cg::Vector{M2}
    source_id::Vector{Int64}
    Θlin::Matrix{Float64}      # the increments the detections are linearized at
    relinearizations::Int
end

# The frame position of the pixel (y, x) of image e, and its Jacobian by central differences.
_plane(R, e, y, x) = V2(world_to_grid(R.frame, R.to_sky[e](y, x)...)...)
function _plane_jac(R, e, y, x)
    a = (_plane(R, e, y + 0.5, x) - _plane(R, e, y - 0.5, x)); b = (_plane(R, e, y, x + 0.5) - _plane(R, e, y, x - 0.5))
    return M2(a[1], a[2], b[1], b[2])
end

# The increment of image e at detection i, from the increments Θ (2nt x images: each column cy then cx at order K).
@inline function _inc(R, Θ, i)
    e = R.img[i]; nt = R.nt; y = x = 0.0
    @inbounds for j in 1:nt
        y += R.X[j, i] * Θ[j, e]; x += R.X[j, i] * Θ[nt + j, e]
    end
    return V2(y, x)
end

# Linearize the detections of the images `which` at the increments Θ: J and v such that a detection's frame position
# is v + J Δ near Θ.
function _linearize!(R, Θ, which = 1:length(R.names))
    R.Θlin[:, which] = Θ[:, which]
    on = falses(length(R.names)); on[which] .= true
    Threads.@threads for i in eachindex(R.img)
        on[R.img[i]] || continue
        e = R.img[i]; pt = R.p[i] + R.P[i] + _inc(R, Θ, i)
        J = _plane_jac(R, e, pt...)
        R.J[i] = J; R.v[i] = _plane(R, e, pt...) - R.corr[i] - J * _inc(R, Θ, i)
    end
    return R
end

# Every detection's exact frame position under Θ, and the largest distance (image px) of its linear one from it.
function _exact(R, Θ)
    u = Vector{V2}(undef, length(R.img)); err = zeros(length(R.img))
    Threads.@threads for i in eachindex(R.img)
        e = R.img[i]; Δ = _inc(R, Θ, i)
        u[i] = _plane(R, e, (R.p[i] + R.P[i] + Δ)...) - R.corr[i]
        R.star[i] > 0 && !R.excluded[e] && (err[i] = norm(R.J[i] \ (u[i] - (R.v[i] + R.J[i] * Δ))))
    end
    return u, maximum(err; init = 0.0)
end

# ------------------------------------------------------------------------------------------------- cross-identification

# Friends of friends within `link` of the points `u`, by union-find over a grid of cells link/√2 across (any two points
# in one cell are linked; pairs across nearby cells are checked as they are met, never stored).  Returns each point's
# group as the smallest index in it.
function friends_of_friends(u::AbstractVector{V2}, link::Real)
    n = length(u); parent = collect(1:n)
    root(i) = (while parent[i] != i; parent[i] = parent[parent[i]]; i = parent[i]; end; i)
    unite(a, b) = (ra = root(a); rb = root(b); ra == rb || (ra < rb ? (parent[rb] = ra) : (parent[ra] = rb)))
    n == 0 && return parent
    c = link / sqrt(2)
    key(p) = (floor(Int, p[1] / c), floor(Int, p[2] / c))
    cells = Dict{Tuple{Int, Int}, Vector{Int}}()
    for i in 1:n
        push!(get!(() -> Int[], cells, key(u[i])), i)
    end
    for m in values(cells), i in 2:length(m)
        unite(m[1], m[i])
    end
    # pairs of cells within reach (two cells apart at most), each pair once; skipped once already joined
    for (k, m) in cells, dy in 0:2, dx in -2:2
        (dy == 0 && dx <= 0) && continue
        m2 = get(cells, (k[1] + dy, k[2] + dx), nothing); m2 === nothing && continue
        root(m[1]) == root(m2[1]) && continue
        for i in m, j in m2
            norm(u[i] - u[j]) <= link && (unite(i, j); break)
        end
    end
    return [root(i) for i in 1:n]
end

# -------------------------------------------------------------------------------------------------- normal equations

"""
The normal equations of the increments of the images `E` (each 2nt unknowns, cy then cx at order K): minimizing
Σ_s [Σ_i (v_i + J_i Δ_e(p_i) - x_s)ᵀ W_i (…) + (g_s - x_s)ᵀ W_g,s (…)] over the increments and each star's position
x_s, which is eliminated: N = Σ AᵢᵀWᵢAᵢ - Σ_s K_s K_sᵀ and b = Σ_s K_s z_s - Σ AᵢᵀWᵢvᵢ, with K_s = (Σ AᵢᵀWᵢ) L_s,
z_s = L_sᵀ (Σ Wᵢvᵢ + W_g g), L_s L_sᵀ = S_s⁻¹.  Only the `stars` with two members (active detections in `E`, or one and
their active reference) count.  Each image's own block is summed on its own thread; the stars, ordered by their set of
images, are summed in fixed chunks, each one BLAS update on its images' rows (in the caller's BLAS threads), so that the
sums do not depend on the number of threads.
"""
function normal_equations(R, E, W, Wg, active, gactive, stars)
    nt = R.nt; P = 2nt * length(E)
    loc = zeros(Int, length(R.names)); for (k, e) in enumerate(E); loc[e] = k; end
    N = zeros(P, P); b = zeros(P)
    incl = falses(length(R.img)); use = Int[]
    for s in stars
        m = count(i -> active[i] && loc[R.img[i]] > 0, R.members[s]) + (R.ref[s] > 0 && gactive[s])
        m >= 2 || continue
        push!(use, s)
        for i in R.members[s]; active[i] && loc[R.img[i]] > 0 && (incl[i] = true); end
    end
    byimg = [Int[] for _ in E]
    for i in eachindex(R.img); incl[i] && push!(byimg[loc[R.img[i]]], i); end
    Threads.@threads for k in eachindex(E)
        o = (k - 1) * 2nt
        for i in byimg[k]
            JW = R.J[i]' * W[i]; M = JW * R.J[i]; w = JW * R.v[i]
            @inbounds for c in 1:nt
                xc = R.X[c, i]
                b[o + c] -= w[1] * xc; b[o + nt + c] -= w[2] * xc
                for r in 1:c
                    t = R.X[r, i] * xc
                    N[o + r, o + c] += M[1, 1] * t; N[o + nt + r, o + nt + c] += M[2, 2] * t
                end
                for r in 1:nt
                    N[o + r, o + nt + c] += M[1, 2] * R.X[r, i] * xc
                end
            end
        end
    end
    isempty(use) && (LinearAlgebra.copytri!(N, 'U'); return N, b)
    # the stars ordered by their image sets: a set with SCHUR_MINSET stars in chunks of its own, the rest together
    sets = [sort!(unique!([loc[R.img[i]] for i in R.members[s] if incl[i]])) for s in use]
    perm = sortperm(sets); own = UnitRange{Int}[]; rest = Int[]; a = 1
    while a <= length(perm)
        z = a; while z < length(perm) && sets[perm[z + 1]] == sets[perm[a]]; z += 1; end
        z - a + 1 >= SCHUR_MINSET ? append!(own, Iterators.partition(a:z, SCHUR_CHUNK)) : append!(rest, a:z)
        a = z + 1
    end
    order = vcat(reduce(vcat, (perm[c] for c in own); init = Int[]), perm[rest])
    bounds = UnitRange{Int}[]; k0 = 0
    for c in own; push!(bounds, k0 .+ (1:length(c))); k0 += length(c); end
    append!(bounds, Iterators.partition((k0 + 1):length(order), SCHUR_CHUNK))
    cmax = maximum(length, bounds); Kb = zeros(P, 2cmax); zb = zeros(2cmax); Nc = nothing; off = zeros(Int, length(E)); mark = falses(length(E))
    for c in bounds
        fill!(mark, false)
        for q in c, k in sets[order[q]]; mark[k] = true; end
        Ec = findall(mark)                                   # the chunk's images, ascending
        for (m, k) in enumerate(Ec); off[k] = (m - 1) * 2nt; end
        Pc = 2nt * length(Ec); m2 = 2length(c)
        Kc = view(Kb, 1:Pc, 1:m2); fill!(Kc, 0.0)
        Threads.@threads for col in eachindex(c)
            local s, S, t, r, L, zc, H, o
            s = use[order[c[col]]]; S = zero(M2); t = zero(V2); r = R.ref[s]
            if r > 0 && gactive[s]
                S += Wg[s]; t += Wg[s] * R.g[r]
            end
            for i in R.members[s]
                incl[i] || continue
                S += W[i]; t += W[i] * R.v[i]
            end
            L = chol2(inv(S)); zc = L' * t
            zb[2col - 1] = zc[1]; zb[2col] = zc[2]
            for i in R.members[s]
                incl[i] || continue
                H = (R.J[i]' * W[i]) * L; o = off[loc[R.img[i]]]
                @inbounds for ax in 1:2, j in 1:nt
                    q = o + (ax - 1) * nt + j; x = R.X[j, i]
                    Kc[q, 2col - 1] += x * H[ax, 1]; Kc[q, 2col] += x * H[ax, 2]
                end
            end
        end
        zc = view(zb, 1:m2)
        if length(Ec) == length(E)
            BLAS.syrk!('U', 'N', -1.0, Kc, 1.0, N); mul!(b, Kc, zc, 1.0, 1.0)
        else
            Nc === nothing && (Nc = zeros(P, P))
            Ncv = view(Nc, 1:Pc, 1:Pc); BLAS.syrk!('U', 'N', -1.0, Kc, 0.0, Ncv); bc = Kc * zc
            # into N's upper triangle (Ec ascends; a diagonal block's stale lower half lands in N's lower triangle,
            # which copytri! overwrites)
            for (m1, k1) in enumerate(Ec)
                r1 = (k1 - 1) * 2nt .+ (1:2nt); l1 = (m1 - 1) * 2nt .+ (1:2nt)
                view(b, r1) .+= view(bc, l1)
                for m2_ in m1:length(Ec)
                    view(N, r1, (Ec[m2_] - 1) * 2nt .+ (1:2nt)) .+= view(Ncv, l1, (m2_ - 1) * 2nt .+ (1:2nt))
                end
            end
        end
    end
    LinearAlgebra.copytri!(N, 'U')
    return N, b
end

"""
The solve of a group's normal equations (`N`, `b`, at order K) for the images' increments: each image's own terms up to
its order `ks[k]`, and the part common to all the images up to the common order `kc`.  An image's increment reaches the
higher of the two orders.  For a term of order up to `kc` that an image has no own term for, its coefficient is the
common one: the mean of the images that have their own (or one shared by all, when none has).  Above `kc` each term's
coefficients sum to zero over the images that have it (the last one's is minus the others' sum), so that the part
common to the images stays what their maps made it: only the reference constrains it, and only up to `kc`.  Returns
the increments (2nt x images, zero above each image's order) and, with `cov`, their covariance (on the same layout,
`2nt * images` square); `nothing` when singular.  `work`, a matrix at least the system's size, holds the reduced system
(overwritten), so that repeated solves need not allocate it.
"""
function solve_group(N, b, nt, ks, kc; cov::Bool = false, work = nothing)
    ne = length(ks); K = findfirst(k -> nterms(k) == nt, 0:MAX_ORDER) - 1; to = term_orders(K)
    var(k, a, j) = (k - 1) * 2nt + (a - 1) * nt + j
    cols = [var(k, a, j) for k in 1:ne for a in 1:2 for j in 1:nterms(max(ks[k], kc))]
    # each eliminated coefficient (a pivot) as a combination of free ones: pivot => [(free, weight)]
    piv = Int[]; comb = Vector{Vector{Tuple{Int, Float64}}}()
    for a in 1:2, j in 1:nt
        own = [k for k in 1:ne if to[j] <= ks[k]]
        if to[j] > kc
            isempty(own) && continue
            push!(piv, var(last(own), a, j)); push!(comb, [(var(k, a, j), -1.0) for k in own[1:(end - 1)]])
        else
            tied = [k for k in 1:ne if to[j] > ks[k]]
            isempty(tied) && continue
            src = isempty(own) ? [first(tied)] : own; tied = isempty(own) ? tied[2:end] : tied
            for k in tied
                push!(piv, var(k, a, j)); push!(comb, [(var(f, a, j), 1 / length(src)) for f in src])
            end
        end
    end
    free = setdiff(cols, piv); fpos = Dict(c => q for (q, c) in enumerate(free))
    G = zeros(length(piv), length(free))
    for (r, cs) in enumerate(comb), (c, w) in cs; G[r, fpos[c]] = w; end
    # Tᵀ N T for θ = T φ (T = [I; G] by rows free, pivots), accumulated in one matrix (`work`'s corner when given): the
    # updates by BLAS in place, since the order choice solves the full system many times
    f = length(free)
    Nr = work === nothing ? Matrix{Float64}(undef, f, f) : view(work, 1:f, 1:f)
    copyto!(Nr, view(N, free, free)); br = b[free]
    if !isempty(piv)
        Nfp = N[free, piv]; NppG = N[piv, piv] * G                      # f x m and m x f: small
        mul!(Nr, Nfp, G, 1.0, 1.0); mul!(Nr, G', Nfp', 1.0, 1.0); mul!(Nr, G', NppG, 1.0, 1.0)
        br .+= G' * b[piv]
    end
    F = cholesky!(Symmetric(Nr); check = false)
    (issuccess(F) && minimum(abs2, diag(F.U)) > 1e-13 * maximum(abs2, diag(F.U))) || return nothing
    φ = F \ br
    θ = zeros(2nt * ne); θ[free] = φ; isempty(piv) || (θ[piv] = G * φ)
    Θ = reshape(θ, 2nt, ne)
    cov || return (; Θ, Σ = nothing)
    Σr = inv(F); Σ = zeros(2nt * ne, 2nt * ne)
    Σ[free, free] = Σr
    if !isempty(piv)
        GΣ = G * Σr; Σ[piv, free] = GΣ; Σ[free, piv] = GΣ'; Σ[piv, piv] = GΣ * G'
    end
    return (; Θ, Σ)
end

# -------------------------------------------------------------------------------------------------- the error model

_det_cov(R, i, f) = R.J[i] * (R.C[i] + f^2 * I2) * R.J[i]'          # frame px², with the image's floor f (image px)
_ref_cov(R, r, kg, vg) = kg * R.Cg[r] + vg * I2                      # frame px², the reference's scale and floor²

function _weights(R, floors, kg, vg)
    W = Vector{M2}(undef, length(R.img))
    Threads.@threads for i in eachindex(R.img)
        W[i] = inv(_det_cov(R, i, floors[R.img[i]]))
    end
    return W, [R.ref[s] > 0 ? inv(_ref_cov(R, R.ref[s], kg, vg)) : zero(M2) for s in eachindex(R.members)]
end

"""
Per detection, its residual against the mean of its star's other active detections (`r_int`, `V_int` that mean's
covariance; NaN without one) and against them and the reference (`r_all`, `V_all`); per star, its reference position
minus the mean of its active detections (`r_g`, `V_g`), and that star's position from all its members (`x`, `Vx`).
"""
function member_stats(R, u, W, Wg, active, gactive)
    n = length(u); ns = length(R.members); nanv = V2(NaN, NaN); nanm = M2(NaN, NaN, NaN, NaN)
    r_int = fill(nanv, n); V_int = fill(nanm, n); r_all = fill(nanv, n); V_all = fill(nanm, n)
    r_g = fill(nanv, ns); V_g = fill(nanm, ns); x = fill(nanv, ns); Vx = fill(nanm, ns)
    Threads.@threads for s in 1:ns
        local S, t, hasg, Sg, tg, Si, ti, Sa
        S = zero(M2); t = zero(V2)
        for i in R.members[s]; active[i] && (S += W[i]; t += W[i] * u[i]); end
        hasg = R.ref[s] > 0 && gactive[s]
        Sg = hasg ? Wg[s] : zero(M2); tg = hasg ? Wg[s] * R.g[R.ref[s]] : zero(V2)
        for i in R.members[s]
            Si = S - (active[i] ? W[i] : zero(M2)); ti = t - (active[i] ? W[i] * u[i] : zero(V2))
            if det(Si) > 0
                V_int[i] = inv(Si); r_int[i] = u[i] - V_int[i] * ti
            end
            Sa = Si + Sg
            if det(Sa) > 0
                V_all[i] = inv(Sa); r_all[i] = u[i] - V_all[i] * (ti + tg)
            end
        end
        if R.ref[s] > 0 && det(S) > 0
            V_g[s] = inv(S); r_g[s] = R.g[R.ref[s]] - V_g[s] * t
        end
        if det(S + Sg) > 0
            Vx[s] = inv(S + Sg); x[s] = Vx[s] * (t + tg)
        end
    end
    return (; r_int, V_int, r_all, V_all, r_g, V_g, x, Vx)
end

"""
The error model by REML with each star's position integrated out (a flat prior), at the positions `u` and the active
sets: per image the floor f_e of its detections (image px; Σᵢ = Jᵢ (Cᵢ + f_e² I) Jᵢᵀ), and on the reference's side
the scale kg and floor² vg (Σ = kg C_g + vg I, frame px²), each switched by `terms` (off holds 0, 1, 0; `held` images
keep their floor; the scale is held at 1 when it can't be told from the floor, `:degenerate`).  Per star with members j (Wⱼ = Σⱼ⁻¹, S = Σ Wⱼ, rⱼ = pⱼ - S⁻¹ Σ Wₘ pₘ), the objective is
Σⱼ (log det Σⱼ + κ rⱼᵀ Wⱼ rⱼ) + log det S, its gradient in θ_k Σ tr(Pⱼⱼ Dⱼₖ) - κ (Wⱼ rⱼ)ᵀ Dⱼₖ (Wⱼ rⱼ) and its expected Hessian
Σⱼₘ tr(Pⱼₘ Dₘₖ Pₘⱼ Dⱼₗ), Pⱼₘ = δⱼₘ Wⱼ - Wⱼ S⁻¹ Wₘ.  Fisher scoring, each step halved until the objective does not increase,
within the bounds (kg ≥ 1e-4, variances ≥ 0), stopping at a change below 1e-4 of each value.  The polynomial's
coefficients are not counted (hundreds against many thousands of residuals).  Returns (floors, kg, vg, status).
"""
function fit_error_terms(R, u, active, gactive, floors, kg, vg, held; terms, κ = 1.0, steps = 20)
    ne = length(R.names); np = ne + 2
    ig = terms.scale ? ne + 1 : 0; iv = terms.floor ? ne + 2 : 0
    lo = [zeros(ne); 1e-4; 0.0]
    θ = [floors .^ 2; kg; vg]
    free = [k for k in 1:np if (k <= ne && terms.detection_floor && !held[k]) || k == ig || k == iv]
    isempty(free) && return floors, kg, vg, :held
    kidx = [terms.detection_floor && !held[e] ? e : 0 for e in 1:ne]
    chunks = collect(Iterators.partition(eachindex(R.members), STAR_CHUNK))
    function evaluate(θ, derivs)
        parts = Vector{Tuple{Float64, Vector{Float64}, Matrix{Float64}}}(undef, length(chunks))
        Threads.@threads for c in eachindex(chunks)
            local obj, g, F, Σs, W, Rv, k1, D1, k2, D2, S, t, Si, q, Ms1, Ms2, Ns1, Ns2
            obj = 0.0; g = zeros(derivs ? np : 0); F = zeros(derivs ? np : 0, derivs ? np : 0)
            Σs = M2[]; W = M2[]; Rv = V2[]; k1 = Int[]; D1 = M2[]; k2 = Int[]; D2 = M2[]; Ms1 = M2[]; Ms2 = M2[]; Ns1 = M2[]; Ns2 = M2[]
            for s in chunks[c]
                empty!(Σs); empty!(Rv); empty!(k1); empty!(D1); empty!(k2); empty!(D2)
                for i in R.members[s]
                    active[i] || continue
                    e = R.img[i]; JJ = R.J[i] * R.J[i]'
                    push!(Σs, R.J[i] * R.C[i] * R.J[i]' + θ[e] * JJ); push!(Rv, u[i]); push!(k1, kidx[e]); push!(D1, JJ); push!(k2, 0); push!(D2, I2)
                end
                r = R.ref[s]
                if r > 0 && gactive[s]
                    push!(Σs, θ[ne + 1] * R.Cg[r] + θ[ne + 2] * I2); push!(Rv, R.g[r]); push!(k1, ig); push!(D1, R.Cg[r]); push!(k2, iv); push!(D2, I2)
                end
                nm = length(Σs); nm >= 2 || continue
                resize!(W, nm); S = zero(M2); t = zero(V2)
                derivs && (resize!(Ms1, nm); resize!(Ms2, nm); resize!(Ns1, nm); resize!(Ns2, nm))
                for j in 1:nm; W[j] = inv(Σs[j]); S += W[j]; t += W[j] * Rv[j]; end
                Si = inv(S); q = Si * t
                obj += log(det(S))
                for j in 1:nm
                    rj = Rv[j] - q; Wr = W[j] * rj
                    obj += log(det(Σs[j])) + κ * dot(rj, Wr)
                    derivs || continue
                    Pjj = W[j] - W[j] * Si * W[j]
                    k1[j] > 0 && (g[k1[j]] += tr(Pjj * D1[j]) - κ * dot(Wr, D1[j] * Wr))
                    k2[j] > 0 && (g[k2[j]] += tr(Pjj * D2[j]) - κ * dot(Wr, D2[j] * Wr))
                    # the Hessian's member pairs j ≠ m factor: tr(P_jm D_m P_mj D_j) = tr(M_m N_j) with M = S⁻¹ W D W S⁻¹ and
                    # N = W D W, so each member's M and N are formed once; a member with itself keeps its exact term
                    for (slot, k, D) in ((1, k1[j], D1[j]), (2, k2[j], D2[j]))
                        k > 0 || continue
                        Nd = W[j] * D * W[j]; (slot == 1 ? Ns1 : Ns2)[j] = Nd; (slot == 1 ? Ms1 : Ms2)[j] = Si * Nd * Si
                    end
                    for sa in 1:2, sb in 1:2
                        ka = sa == 1 ? k1[j] : k2[j]; kb = sb == 1 ? k1[j] : k2[j]
                        (ka > 0 && kb > 0) || continue
                        Da = sa == 1 ? D1[j] : D2[j]; Db = sb == 1 ? D1[j] : D2[j]
                        F[ka, kb] += tr(Pjj * Da * Pjj * Db) - tr((sa == 1 ? Ms1[j] : Ms2[j]) * (sb == 1 ? Ns1[j] : Ns2[j]))
                    end
                end
                derivs || continue
                for m in 1:nm, (k, Mk) in ((k1[m], Ms1[m]), (k2[m], Ms2[m]))
                    k > 0 || continue
                    for j in 1:nm
                        k1[j] > 0 && (F[k, k1[j]] += tr(Mk * Ns1[j]))
                        k2[j] > 0 && (F[k, k2[j]] += tr(Mk * Ns2[j]))
                    end
                end
            end
            parts[c] = (obj, g, F)
        end
        obj = 0.0; g = zeros(derivs ? np : 0); F = zeros(derivs ? np : 0, derivs ? np : 0)
        for p in parts; obj += p[1]; derivs && (g .+= p[2]; F .+= p[3]); end    # in chunk order
        return obj, g, F
    end
    cur, grad, fish = evaluate(θ, true)
    status = :fitted
    for step in 1:steps
        fr = filter(k -> fish[k, k] > 0, free)           # a term without data (an image in no star) stays
        # the reference's scale and floor are one term when its covariances are all alike: the floor alone (scale 1)
        if ig > 0 && iv > 0 && ig in fr && iv in fr && abs(fish[ig, iv]) >= 0.999 * sqrt(fish[ig, ig] * fish[iv, iv])
            θ[ig] = 1.0; filter!(!=(ig), free); filter!(!=(ig), fr); status = :degenerate
            cur, grad, fish = evaluate(θ, true)
        end
        # a term at its bound that the objective would take below it stays there; the step is over the others
        fr = [k for k in fr if !(θ[k] <= lo[k] && grad[k] > 0)]
        isempty(fr) && break
        Fc = cholesky(Symmetric(fish[fr, fr]); check = false)
        # a Fisher matrix that is not positive definite (rounding, near-degenerate terms): each term's own scale instead
        δ = issuccess(Fc) ? -(Fc \ grad[fr]) : -(grad[fr] ./ [fish[k, k] for k in fr]); old = copy(θ); ts = 1.0; accepted = false
        for halving in 0:12
            θt = copy(old); for (ki, k) in enumerate(fr); θt[k] = max(old[k] + ts * δ[ki], lo[k]); end
            ev = evaluate(θt, halving == 0)
            if ev[1] <= cur + 1e-12 * abs(cur)
                θ = θt; accepted = true
                cur, grad, fish = halving == 0 ? ev : evaluate(θ, true)
                break
            end
            ts /= 2
        end
        accepted || break                                # no decrease along the step: at the optimum to rounding
        all(abs(θ[k] - old[k]) <= 1e-4 * abs(old[k]) + 1e-10 for k in fr) && break
    end
    return sqrt.(θ[1:ne]), θ[ne + 1], θ[ne + 2], status
end

# One clipping pass: the detections and reference stars still in that stay in.  A detection is dropped when its χ²
# against the mean of its star's other members and the reference exceeds clip², a reference star when its χ² against
# the mean of its star's detections does; what is out stays out.
function clip_pass(R, u, active, gactive, floors, kg, vg, clip)
    W, Wg = _weights(R, floors, kg, vg)
    st = member_stats(R, u, W, Wg, active, gactive)
    na = Vector{Bool}(undef, length(active)); ng = Vector{Bool}(undef, length(gactive))
    Threads.@threads for i in eachindex(active)
        na[i] = active[i] && (isnan(st.r_all[i][1]) || chi2(st.r_all[i], _det_cov(R, i, floors[R.img[i]]) + st.V_all[i]) <= clip^2)
    end
    for s in eachindex(gactive)
        ng[s] = gactive[s] && (R.ref[s] == 0 || isnan(st.r_g[s][1]) || chi2(st.r_g[s], _ref_cov(R, R.ref[s], kg, vg) + st.V_g[s]) <= clip^2)
    end
    return na, ng
end

# ------------------------------------------------------------------------------------------------- groups and orders

# The groups of the images `inset`: images joined by stars with active detections in two of them.  Each group's images
# (ascending), its stars, and whether it is anchored (one of its stars has an active reference match).
function image_groups(R, inset, active, gactive)
    ne = length(R.names); parent = collect(1:ne)
    root(i) = (while parent[i] != i; parent[i] = parent[parent[i]]; i = parent[i]; end; i)
    for m in R.members
        es = unique(R.img[i] for i in m if active[i] && inset[R.img[i]])
        for e in es[2:end]
            a, b = root(es[1]), root(e); a == b || (a < b ? (parent[b] = a) : (parent[a] = b))
        end
    end
    roots = unique(root(e) for e in 1:ne if inset[e])
    groups = [[e for e in 1:ne if inset[e] && root(e) == r] for r in roots]
    gi = zeros(Int, ne); for (k, E) in enumerate(groups), e in E; gi[e] = k; end
    stars = [Int[] for _ in groups]; anchored = falses(length(groups))
    for (s, m) in enumerate(R.members)
        es = unique(R.img[i] for i in m if active[i] && inset[R.img[i]])
        isempty(es) && continue
        k = gi[es[1]]; push!(stars[k], s)
        R.ref[s] > 0 && gactive[s] && (anchored[k] = true)
    end
    return (; groups, stars, anchored)
end

# The highest order (up to K) image e's increment can be solved for from its detections `dets`: at least as many as
# the order's terms, and its design not rank-deficient (stars on a line, say); -1 with none.
function solvable_order(R, dets, K)
    for k in K:-1:0
        p = nterms(k); length(dets) >= p || continue
        Xk = view(R.X, 1:p, dets); G = Symmetric(Xk * Xk')
        F = cholesky(G; check = false)
        issuccess(F) && minimum(abs2, diag(F.U)) > 1e-13 * maximum(abs2, diag(F.U)) && return k
    end
    return -1
end

# Each image's detections that constrain its increment: active, in a star with another active member or the reference.
function constraining(R, active, gactive; skip_fold = -1)
    out = [Int[] for _ in R.names]
    for (s, m) in enumerate(R.members)
        R.sfold[s] == skip_fold && continue
        n = count(i -> active[i], m) + (R.ref[s] > 0 && gactive[s])
        n >= 2 || continue
        for i in m; active[i] && push!(out[R.img[i]], i); end
    end
    return out
end

# ------------------------------------------------------------------------------------------------------- the fit

"""
The iterated fit at the orders `ks` (per image) with the common part above `kc` held: solve every group; then, at the
solve's exact positions, the error model (`fit_error_terms`) and clipping (`clip_pass`) alternate until a pass drops at
most `clip_tol` of the detections still in, and of the reference stars (at least one).  Repeat until a solve's passes
change the active sets that little and the error terms by under 3 % (or 0.2 mpx; the scale 2 %), then solve once more
at the settled weights, up to `max_solves` solves.  After each solve, a linearization farther than LINEARIZATION_TOL
from the exact positions is redone there and the solve repeated.  `fixed` (floors, kg, vg, active, gactive) only
solves; `start` begins there instead of at 5 mpx floors with nothing clipped.
"""
function registration_fit(R, sets, ks, kc, o, ro, held; start = nothing, fixed = nothing, cov = false, warn! = msg -> nothing)
    ne = length(R.names)
    s0 = something(fixed, start, (; floors = [held[e] || !o.detection_floor ? 0.0 : 0.005 for e in 1:ne], kg = 1.0, vg = 0.0,
                                  active = sets.active0, gactive = trues(length(R.members))))
    (; floors, kg, vg, active, gactive) = s0
    terms = (; detection_floor = o.detection_floor, scale = o.reference_scale, floor = o.reference_floor)
    κ = trunc_kappa(o.clip); ng0 = count(>(0), R.ref)
    few(a, g, na, gn) = count(a .& .!na) <= o.clip_tol * count(a) && count(g .& .!gn) <= max(1, o.clip_tol * ng0)
    solves = 0; relin = 0; Θ = copy(R.Θlin); Σs = nothing; u = nothing; lerr = 0.0; prev = nothing; em = get(s0, :error_model, :held)
    while true
        solves += 1
        W, Wg = _weights(R, floors, kg, vg)
        Θ = copy(R.Θlin); Σs = Vector{Any}(undef, length(sets.groups))     # the excluded images stay where they are
        for (k, E) in enumerate(sets.groups)
            N, b = normal_equations(R, E, W, Wg, active, gactive, sets.stars[k])
            sol = solve_group(N, b, R.nt, ks[E], kc; cov)
            sol === nothing && return nothing
            Θ[:, E] = sol.Θ; Σs[k] = sol.Σ
        end
        u, lerr = _exact(R, Θ)
        if lerr > LINEARIZATION_TOL && relin < ro.max_solves
            _linearize!(R, Θ, findall(.!R.excluded)); relin += 1; R.relinearizations += 1
            solves < ro.max_solves && continue
        end
        fixed !== nothing && break
        if solves >= ro.max_solves
            warn!("the registration (orders up to $(maximum(ks; init = 0)), common $kc) did not settle in $(ro.max_solves) solves" *
                  (prev === nothing ? "" : ": its last clipping dropped $(count(prev[1] .& .!active)) detections and $(count(prev[2] .& .!gactive)) reference stars"))
            break
        end
        fl, k_, v_, em = fit_error_terms(R, u, active, gactive, floors, kg, vg, held; terms, κ = solves == 1 && start === nothing ? 1.0 : κ)
        na, gn = active, gactive
        for pass in 1:50
            na2, gn2 = clip_pass(R, u, na, gn, fl, k_, v_, o.clip)
            done = few(na, gn, na2, gn2)
            na, gn = na2, gn2
            fl, k_, v_, em = fit_error_terms(R, u, na, gn, fl, k_, v_, held; terms, κ)
            done && break
        end
        settled = few(active, gactive, na, gn) && all(abs.(fl .- floors) .<= 0.03 .* floors .+ 2e-4) && abs(k_ - kg) <= 0.02 * kg &&
                  abs(sqrt(v_) - sqrt(vg)) <= 0.03 * sqrt(vg) + 2e-4
        prev = (active, gactive)
        floors, kg, vg, active, gactive = fl, k_, v_, na, gn
        settled && (fixed = (; floors, kg, vg, active, gactive))
    end
    return (; Θ, Σ = Σs, ks, kc, floors, kg, vg, active, gactive, u, solves, relin, lin_error = lerr, error_model = em)
end

"""
The per-fold normal equations of every group at order K, with `base`'s weights and active sets: each fold's stars'
part and their sum, so that every held-out solve is the total minus one fold's part (one build for all of them).
"""
function fold_normals(R, sets, base)
    W, Wg = _weights(R, base.floors, base.kg, base.vg)
    map(eachindex(sets.groups)) do k
        parts = [normal_equations(R, sets.groups[k], W, Wg, base.active, base.gactive, filter(s -> R.sfold[s] == f, sets.stars[k])) for f in 0:(FOLDS - 1)]
        (; parts, N = sum(first, parts), b = sum(last, parts))
    end, W, Wg
end

"""
Each image's order and the common order, by held-out stars (docs: "The solve").  For each candidate order k, every
group is solved with each fold left out, each image at k or the highest it can be solved for without that fold, the
common part at order 0; every image is scored on its own held-out detections, each one's χ² against its star's other
detections capped at clip², and takes the lowest order within one standard error of its best (`pick_order`, the
image's 8 x 8 blocks the units).  Then the common order, from 0 to `common_max_order` (and to the highest order an image
took), solved the same way and scored on the held-out reference stars against their detections.
"""
function choose_orders(R, sets, base, fn, W, Wg, caps, o, kcmax; fixed_order = nothing, warn! = msg -> nothing)
    ne = length(R.names); K = R.K; nt = R.nt
    fcaps = [let c = constraining(R, base.active, base.gactive; skip_fold = f); [solvable_order(R, c[e], K) for e in 1:ne] end for f in 0:(FOLDS - 1)]
    # held-out positions under each fold's solve: only its stars' detections are scored
    # one buffer per group for the held-out systems (each the size of the group's normal matrix)
    bufs = [(similar(fn[k].N), similar(fn[k].b), similar(fn[k].N)) for k in eachindex(sets.groups)]
    function heldout(ksf, kc)
        Θf = [zeros(2nt, ne) for _ in 0:(FOLDS - 1)]
        for f in 0:(FOLDS - 1), (k, E) in enumerate(sets.groups)
            p = fn[k].parts[f + 1]; Nf, bf, work = bufs[k]
            Nf .= fn[k].N .- p[1]; bf .= fn[k].b .- p[2]
            sol = solve_group(Nf, bf, nt, ksf(f)[E], kc; work)
            sol === nothing && return nothing
            Θf[f + 1][:, E] = sol.Θ
        end
        u = Vector{V2}(undef, length(R.img))
        Threads.@threads for i in eachindex(R.img)
            s = R.star[i]; u[i] = s == 0 ? V2(NaN, NaN) : R.v[i] + R.J[i] * _inc(R, Θf[R.sfold[s] + 1], i)
        end
        return member_stats(R, u, W, Wg, base.active, base.gactive)
    end
    cdet = constraining(R, base.active, base.gactive)
    clip2 = o.clip^2
    if fixed_order === nothing
        L = [fill(NaN, length(cdet[e]), K + 1) for e in 1:ne]; cand = trues(K + 1)
        for k in 0:K
            st = heldout(f -> [min(k, fcaps[f + 1][e]) for e in 1:ne], 0)
            st === nothing && (cand[k + 1] = false; continue)
            for e in 1:ne, (q, i) in enumerate(cdet[e])
                isnan(st.r_int[i][1]) && continue
                L[e][q, k + 1] = min(chi2(st.r_int[i], _det_cov(R, i, base.floors[e]) + st.V_int[i]), clip2)
            end
        end
        picks = map(1:ne) do e
            R.excluded[e] && return (; loss = fill(NaN, K + 1), se = fill(NaN, K + 1), order = 0)
            rows = findall(q -> all(isfinite, view(L[e], q, findall(cand))), axes(L[e], 1))
            isempty(rows) && return (; loss = fill(NaN, K + 1), se = fill(NaN, K + 1), order = nothing)
            pick_order(L[e][rows, :], cand, R.block[cdet[e][rows]])
        end
        how = [R.excluded[e] ? :excluded : picks[e].order === nothing ? :fallback : :auto for e in 1:ne]
        for e in findall(==(:fallback), how)
            warn!("image $(R.names[e]): no order could be scored on its held-out detections: its own order 0, not chosen by held-out stars")
        end
        ks = [R.excluded[e] ? 0 : min(something(picks[e].order, 0), caps[e]) for e in 1:ne]
    else
        picks = [(; loss = fill(NaN, K + 1), se = fill(NaN, K + 1), order = fixed_order) for _ in 1:ne]
        ks = [R.excluded[e] ? 0 : fixed_order for e in 1:ne]; how = [R.excluded[e] ? :excluded : :fixed for e in 1:ne]
    end
    # the common order, scored on the reference
    kcs = 0:min(kcmax, maximum(ks[.!R.excluded]; init = 0))
    rs = [s for s in eachindex(R.members) if R.ref[s] > 0 && base.gactive[s]]
    Lc = fill(NaN, length(rs), length(kcs)); candc = trues(length(kcs))
    if length(kcs) > 1
        for (c, kc) in enumerate(kcs)
            st = heldout(f -> [min(ks[e], fcaps[f + 1][e]) for e in 1:ne], kc)
            st === nothing && (candc[c] = false; continue)
            for (q, s) in enumerate(rs)
                isnan(st.r_g[s][1]) && continue
                Lc[q, c] = min(chi2(st.r_g[s], _ref_cov(R, R.ref[s], base.kg, base.vg) + st.V_g[s]), clip2)
            end
        end
        rows = findall(q -> all(isfinite, view(Lc, q, findall(candc))), axes(Lc, 1))
        pc = isempty(rows) ? (; loss = fill(NaN, length(kcs)), se = fill(NaN, length(kcs)), order = 0) : pick_order(Lc[rows, :], candc, R.sblock[rs[rows]])
        kc = kcs[something(pc.order, 0) + 1]
    else
        pc = (; loss = [NaN], se = [NaN], order = 0); kc = first(kcs)
    end
    return (; ks, kc, picks, how, common = (; orders = collect(kcs), loss = pc.loss, se = pc.se))
end

# ------------------------------------------------------------------------------------------------------- the entry point

"""
    register_images(catalogs, images, gaia; maps = fill(nothing, length(images)),
                    options = AstrometryOptions(max_order = 5), register = RegisterOptions(),
                    reference = GaiaDR3Reference(), observer_fallback = :earth) -> (; maps, report)

The registration of many images' catalogs in one solve (docs/src/cli/register.md): each image's final astrometric map,
its map from the single-image fit (`maps[e]`, an [`AstrometricMap`](@ref) or `nothing`) plus an increment fitted here
with every star the images share and the reference `gaia` (Gaia DR3's columns, as [`fit_image_astrometry`](@ref) takes
them).  `images[e]` is a loader's metadata (`name`, `band`, `ny`, `nx`, `pixel_origin`, `to_sky`, `epoch`, `observer`)
and `catalogs[e]` its catalog (the columns `fit_image_astrometry` takes, and `mag_<band>`), in `pixel_origin`.

1. Each image's stars are cut by `options` (as the per-image fit cuts them), carried through its map and its file WCS
   onto a tangent plane over all the images, and linearized there, each detection with its own Jacobian.
2. Images without a map are shifted onto their aligned neighbors (or the reference) by the peak of their offsets within
   `coarse_rad`, working outward from those with a map.
3. Detections closer than `crossmatch_rad` are linked as one star (friends of friends; a group with two detections of
   one image is dropped); the reference, carried to the middle of the images' epochs as seen from the barycenter, is
   matched to each star's mean (mutual nearest within `reference_match_rad`), and each matched detection is moved by
   its star's motion from its image's epoch and observer to that.
4. Images joined by shared stars form groups; a group without a reference match is an error naming its images.
5. A base fit, each image at `max_order` or the highest it can be solved for, settles the error model (each image's
   floor, the reference's scale and floor, by REML) and the clipping; then each image's order and the common order are
   chosen by held-out stars (`choose_orders`), and the final fit made at them.  Every fit re-linearizes where the
   linear positions stray from the exact ones.
6. Each image in `register.exclude` is then fitted alone against its stars' positions from the solve and the
   reference, the others held, by the per-image fit's rules.

Returns each image's final map (its map's center and scale; its order the higher of the two; the increment's
covariance), and the `report`: the per-image table (`images`), the per-detection table (`matches`), and what the
record holds.
"""
function register_images(catalogs, images, gaia; maps = fill(nothing, length(images)), options::AstrometryOptions = AstrometryOptions(max_order = 5),
                         register::RegisterOptions = RegisterOptions(), reference::GaiaDR3Reference = GaiaDR3Reference(),
                         observer_fallback::Symbol = :earth)
    o = options; ro = register
    Joint.check_options(o); Joint.check_options(ro)
    ne = length(images)
    ne >= 1 || throw(ArgumentError("no images to register"))
    length(catalogs) == ne == length(maps) || throw(ArgumentError("$(length(catalogs)) catalogs and $(length(maps)) maps for $ne images"))
    names = [String(im.name) for im in images]
    allunique(names) || throw(ArgumentError("two images have the same name: $(join(unique(filter(n -> count(==(n), names) > 1, names)), ", "))"))
    bad = setdiff(ro.exclude, names)
    isempty(bad) || throw(ArgumentError("exclude names images not in the run: $(join(bad, ", "))"))
    excluded = [n in ro.exclude for n in names]
    all(excluded) && throw(ArgumentError("exclude leaves no image in the solve"))
    for im in images
        isfinite(im.epoch) || throw(ArgumentError("image $(im.name): the registration needs the image's epoch, which its file does not give"))
    end
    warnings = String[]; warn!(msg) = (push!(warnings, msg); @warn msg; nothing)
    fixed_order = o.order === :auto ? nothing : o.order
    K = max(o.max_order, something(fixed_order, 0)); nt = nterms(K)
    kcmax = min(something(ro.common_max_order, o.max_order), K)

    # epochs: a new one where consecutive exposures are more than EPOCH_GAP days apart
    epochs = Float64[im.epoch for im in images]; ord = sortperm(epochs)
    epoch_id = zeros(Int, ne); k = 1
    for (q, e) in enumerate(ord)
        q > 1 && epochs[e] - epochs[ord[q - 1]] > EPOCH_GAP && (k += 1)
        epoch_id[e] = k
    end
    span = maximum(epochs) - minimum(epochs); t_mid = (maximum(epochs) + minimum(epochs)) / 2
    span > EPOCH_GAP && warn!("the exposures span $(round(span; digits = 1)) days: each star has one position in the solve, " *
                              "so stars that moved, other than those matched to the reference, are clipped or absorbed by the floors")

    # 1. the detections
    frame = TanGrid([ImageFootprint((Int(im.ny), Int(im.nx)), im.to_sky; band = im.band, name = im.name) for im in images])
    mfs = [map_frame(Int(im.ny), Int(im.nx), Int(im.pixel_origin)) for im in images]
    for (e, m) in enumerate(maps)
        m === nothing && continue
        (isapprox(m.y0, mfs[e].y0) && isapprox(m.x0, mfs[e].x0) && isapprox(m.h, mfs[e].h) && m.pixel_origin == images[e].pixel_origin) ||
            throw(ArgumentError("image $(names[e]): its map's center and scale are not those of the image's size, as the per-image fit makes them"))
    end
    img = Int[]; row = Int[]; p = V2[]; C = M2[]; P = V2[]; mag = Float64[]; snr = Float64[]; block = Int[]
    for e in 1:ne
        im = images[e]; ny, nx = Int(im.ny), Int(im.nx); origin = Int(im.pixel_origin)
        st = select_stars(catalogs[e], String(im.band), o, origin)
        for r in st.sel
            y, x = st.ys[r], st.xs[r]
            push!(img, e); push!(row, r); push!(p, V2(y, x)); push!(C, M2(st.ye[r]^2, st.xyc[r], st.xyc[r], st.xe[r]^2))
            push!(P, maps[e] === nothing ? zero(V2) : V2(maps[e](y + origin - 1, x + origin - 1)...))
            push!(mag, st.mag === nothing ? NaN : st.mag[r]); push!(snr, st.f[r] / st.fe[r])
            push!(block, clamp(floor(Int, (y - 0.5) / ny * BLOCKS), 0, BLOCKS - 1) * BLOCKS + clamp(floor(Int, (x - 0.5) / nx * BLOCKS), 0, BLOCKS - 1))
        end
    end
    n = length(img)
    X = Matrix{Float64}(undef, nt, n)
    for i in 1:n
        e = img[i]; mf = mfs[e]; o_ = images[e].pixel_origin - 1
        basis!(view(X, :, i), K, (p[i][1] + o_ - mf.y0) / mf.h, (p[i][2] + o_ - mf.x0) / mf.h)
    end
    R = Registration(names, [String(im.band) for im in images], [Int(im.ny) for im in images], [Int(im.nx) for im in images],
                     [Int(im.pixel_origin) for im in images], Any[im.to_sky for im in images], epochs, Vector{Union{Nothing, AstrometricMap}}(maps),
                     excluded, frame, K, nt, img, row, p, C, X, P, fill(zero(V2), n), Vector{V2}(undef, n), Vector{M2}(undef, n), mag, snr, block,
                     zeros(Int, n), Vector{Int}[], Int[], Int[], Int[], V2[], M2[], Int64[], zeros(2nt, ne), 0)
    Θ0 = zeros(2nt, ne)
    _linearize!(R, Θ0)

    # 2. the reference at the middle of the epochs, seen from the barycenter, on the frame
    gm = Sky.gaia_at_epoch(gaia, gaia_years(t_mid, reference.epoch), zeros(3))
    ra0 = Float64.(gaia.ra); dec0 = Float64.(gaia.dec)
    near = [isfinite(ra0[i]) && isfinite(dec0[i]) && dot(Sky.sky_vector(ra0[i], dec0[i]), Sky.sky_vector(frame.ra0, frame.dec0)) > cosd(10) for i in eachindex(ra0)]
    U0 = fill(NaN, 2, length(ra0))
    for i in findall(near); U0[:, i] .= world_to_grid(frame, ra0[i], dec0[i]); end
    lonely = .!crowded(U0, reference.isolation / frame.scale, (i, j) -> true)
    gi = Int[]; G = V2[]; Cg = M2[]
    for i in eachindex(ra0)
        (near[i] && lonely[i] && isfinite(gm.ra[i]) && all(isfinite, gm.cov[i]) && gaia.phot_g_mean_mag[i] <= reference.g_max && gaia.ruwe[i] <= reference.ruwe_max) || continue
        u, v = world_to_grid(frame, gm.ra[i], gm.dec[i])
        Js = inv(3.6e6 * Joint._sky_jacobian(frame, u, v))            # frame px per mas
        push!(gi, i); push!(G, V2(u, v)); push!(Cg, Js * gm.cov[i] * Js')
    end
    R.g = G; R.Cg = Cg; R.source_id = Int64.(gaia.source_id[gi])

    # 3. images without a map: shifted onto those aligned (with a map, or shifted already), else onto the reference
    coarse = fill(V2(NaN, NaN), ne)
    rc = o.coarse_rad / frame.scale; rm = o.reference_match_rad / frame.scale
    u0 = [R.v[i] for i in 1:n]                                         # the positions at Θ0 (no corrections yet)
    pts(es) = (idx = findall(i -> img[i] in es, 1:n); isempty(idx) ? zeros(2, 0) : reduce(hcat, u0[idx]))
    aligned = Set(e for e in 1:ne if maps[e] !== nothing); todo = [e for e in 1:ne if maps[e] === nothing]
    while !isempty(todo)
        progress = false
        for e in copy(todo)
            S = pts([e]); A = pts(collect(aligned)); s0 = coarse_offset(S, A, rc, rm)
            nl = isempty(A) || isempty(S) ? 0 : length(cross_pairs(KA.CPU(), S, A, rc).idx)
            nl == 0 && continue
            Jc = _plane_jac(R, e, (R.ny[e] + 1) / 2, (R.nx[e] + 1) / 2)
            coarse[e] = Jc \ (-s0); Θ0[1, e] = coarse[e][1]; Θ0[nt + 1, e] = coarse[e][2]
            for i in 1:n; img[i] == e && (u0[i] = R.v[i] + R.J[i] * coarse[e]); end      # where it now puts its stars
            push!(aligned, e); filter!(!=(e), todo); progress = true
        end
        progress && continue
        for e in todo                                                   # no overlap with any aligned image: the reference
            S = pts([e]); s0 = isempty(G) ? zero(V2) : coarse_offset(S, reduce(hcat, G), rc, rm)
            Jc = _plane_jac(R, e, (R.ny[e] + 1) / 2, (R.nx[e] + 1) / 2)
            coarse[e] = Jc \ (-s0); Θ0[1, e] = coarse[e][1]; Θ0[nt + 1, e] = coarse[e][2]
        end
        break
    end
    any(e -> maps[e] === nothing, 1:ne) && _linearize!(R, Θ0)

    # 4. cross-identification on the frame, then the reference matched to each star's mean
    pos = [R.v[i] + R.J[i] * _inc(R, Θ0, i) for i in 1:n]
    grp = friends_of_friends(pos, ro.crossmatch_rad / frame.scale)
    byroot = Dict{Int, Vector{Int}}()
    for i in 1:n; push!(get!(() -> Int[], byroot, grp[i]), i); end
    cands = [m for m in (byroot[r] for r in sort!(collect(keys(byroot)))) if allunique(img[m])]
    means = [sum(pos[m]) / length(m) for m in cands]
    sref = zeros(Int, length(cands))
    if !isempty(G) && !isempty(cands)
        M = reduce(hcat, means); Gm = reduce(hcat, G)
        a = nearest_within(KA.CPU(), M, Gm, rm); b = nearest_within(KA.CPU(), Gm, M, rm)
        for s in eachindex(cands); j = Int(a[s]); j > 0 && b[j] == s && (sref[s] = j); end
    end
    keep = findall(s -> length(cands[s]) + (sref[s] > 0) >= 2, eachindex(cands))
    R.members = cands[keep]; R.ref = sref[keep]
    for (s, m) in enumerate(R.members), i in m; R.star[i] = s; end
    # the stars' folds and blocks on the frame, in blocks about an eighth of an image across
    bs = median([max(R.ny[e], R.nx[e]) * sqrt(abs(det(_plane_jac(R, e, (R.ny[e] + 1) / 2, (R.nx[e] + 1) / 2)))) for e in 1:ne]) / BLOCKS
    sb = [floor.(Int, (sum(pos[m]) / length(m)) ./ bs) for m in R.members]
    R.sfold = [mod(b[1] + 2b[2], FOLDS) for b in sb]
    R.sblock = [hash(Tuple(b)) % Int for b in sb]

    # each matched detection carried by its star's motion to the reference's time and observer
    for e in 1:ne
        ds = [i for i in 1:n if img[i] == e && R.star[i] > 0 && R.ref[R.star[i]] > 0]
        isempty(ds) && continue
        rows = gi[[R.ref[R.star[i]] for i in ds]]
        sub = NamedTuple{Tuple(_GAIA_ASTROMETRY)}(Tuple(getproperty(gaia, c)[rows] for c in _GAIA_ASTROMETRY))
        obs = observer_position(epochs[e], images[e].observer; fallback = observer_fallback, image = names[e])
        ge = Sky.gaia_at_epoch(sub, gaia_years(epochs[e], reference.epoch), obs)
        for (q, i) in enumerate(ds)
            R.corr[i] = V2(world_to_grid(frame, ge.ra[q], ge.dec[q])...) - G[R.ref[R.star[i]]]
            R.v[i] -= R.corr[i]
        end
    end

    # 5. the groups, each anchored
    active0 = [!excluded[img[i]] && R.star[i] > 0 for i in 1:n]
    sets = merge(image_groups(R, .!excluded, active0, trues(length(R.members))), (; active0))
    unanchored = [E for (E, a) in zip(sets.groups, sets.anchored) if !a]
    if !isempty(unanchored)
        throw(ArgumentError("$(sum(length, unanchored)) image$(sum(length, unanchored) == 1 ? "" : "s") can't be tied to the reference: " *
                            join(("{" * join(names[E], ", ") * "}" for E in unanchored), " and ") *
                            " share stars only with each other, and none of their stars matches the reference.  Leave them out of the run, or let " *
                            "more of their stars match it (a lower snr_min, a fainter g_max)"))
    end
    # the orders each image can be solved for, and the few-star images (their floors held at 0)
    cdet = constraining(R, active0, trues(length(R.members)))
    caps = [excluded[e] ? 0 : solvable_order(R, cdet[e], K) for e in 1:ne]
    for e in 1:ne
        excluded[e] && continue
        caps[e] < 0 && throw(ArgumentError("image $(names[e]): none of its stars is shared with another image or matched to the reference, so it can't be registered"))
        fixed_order === nothing || caps[e] >= fixed_order ||
            throw(ArgumentError("image $(names[e]): an order-$fixed_order increment can't be solved for from its $(length(cdet[e])) stars"))
        length(cdet[e]) < FEW_STARS && warn!("image $(names[e]): its increment rests on $(length(cdet[e])) stars (fewer than $FEW_STARS): its floor is held at 0")
        fixed_order === nothing || length(cdet[e]) >= FEW_STARS * nterms(fixed_order) ||
            warn!("image $(names[e]): order $fixed_order rests on $(length(cdet[e])) stars, fewer than $FEW_STARS per coefficient ($(nterms(fixed_order)) per axis)")
    end
    held = [excluded[e] || length(cdet[e]) < FEW_STARS for e in 1:ne]

    # 6. the base fit, the orders, the final fit
    ks0 = fixed_order === nothing ? caps : [excluded[e] ? 0 : fixed_order for e in 1:ne]
    base = registration_fit(R, sets, ks0, kcmax, o, ro, held; warn!)
    base === nothing && throw(ArgumentError("the registration is singular at the images' highest orders: too few stars or reference matches"))
    fn, W, Wg = fold_normals(R, sets, base)
    ch = choose_orders(R, sets, base, fn, W, Wg, caps, o, kcmax; fixed_order, warn!)
    fn = nothing                                                        # the fold parts are large: let them go
    fit = (ch.ks == ks0 && ch.kc == kcmax) ? registration_fit(R, sets, ch.ks, ch.kc, o, ro, held; fixed = base, cov = true) :
          registration_fit(R, sets, ch.ks, ch.kc, o, ro, held; start = base, cov = true, warn!)
    fit === nothing && throw(ArgumentError("the registration is singular at the chosen orders"))

    # 7. the excluded images, each against its stars' positions from the solve and the reference
    W, Wg = _weights(R, fit.floors, fit.kg, fit.vg)
    st = member_stats(R, fit.u, W, Wg, fit.active, fit.gactive)
    Θ = copy(fit.Θ); kfin = [excluded[e] ? 0 : max(fit.ks[e], fit.kc) for e in 1:ne]; Σex = Dict{Int, Matrix{Float64}}(); exfit = Dict{Int, Any}()
    for e in findall(excluded)
        r = fit_excluded(R, e, st, o; warn!)
        Θ[:, e] = r.Θ; kfin[e] = r.k; Σex[e] = r.Σ; exfit[e] = r
    end
    # 8. the diagnostics and the maps
    out = diagnostics(R, sets, fit, Θ, kfin, Σex, exfit, ro, o, W, Wg, epoch_id)
    final = map(1:ne) do e
        k = kfin[e]; Σe = excluded[e] ? Σex[e] : out.Σblock[e]
        combined_map(maps[e], mfs[e], R.origin[e], k, Θ[1:nterms(k), e], Θ[nt .+ (1:nterms(k)), e], Σe, nt)
    end
    report = (; images = out.images, matches = out.matches, plane = (; ra0 = frame.ra0, dec0 = frame.dec0, scale = frame.scale),
              reference_time = t_mid, reference_scale = fit.kg, error_model = fit.error_model, reference_floor = sqrt(fit.vg) * frame.scale * 1000,   # mas
              orders = kfin, own_orders = [excluded[e] ? kfin[e] : fit.ks[e] for e in 1:ne], order_choice = [excluded[e] ? exfit[e].how : ch.how[e] for e in 1:ne],
              cv = [ch.picks[e].loss for e in 1:ne], cv_se = [ch.picks[e].se for e in 1:ne], common_order = ch.kc, common_cv = ch.common,
              coarse = [isnan(c[1]) ? nothing : (c[1], c[2]) for c in coarse],
              epochs = [(; epoch = k, first = minimum(epochs[epoch_id .== k]), last = maximum(epochs[epoch_id .== k]), images = count(==(k), epoch_id)) for k in 1:maximum(epoch_id)],
              solves = (; base = base.solves, final = fit.solves), relinearizations = R.relinearizations, linearization_error = fit.lin_error,
              n_stars = length(R.members), n_reference = length(G), n_reference_matched = count(>(0), R.ref), check_notes = out.notes, warnings)
    return (; maps = final, report)
end

# Gaia's astrometric columns, as `Sky.gaia_at_epoch` reads them.
const _GAIA_ASTROMETRY = let p = (:ra, :dec, :parallax, :pmra, :pmdec)
    [p..., (Symbol(c, :_error) for c in p)..., (Symbol(p[a], :_, p[b], :_corr) for a in 1:5 for b in (a + 1):5)...]
end

"""
An excluded image fitted after the solve: each of its detections whose star has a position from the solve (its other
images' detections and the reference) gives an offset, that position minus where the image's map and file WCS put the
detection, in image px, with the star position's covariance on the reference's side; the increment is fitted to them by
the per-image fit's rules (`fit_offsets`), re-linearized while the linear positions stray from the exact ones.
"""
function fit_excluded(R, e, st, o; warn!)
    nt = R.nt; K = R.K; Θe = copy(R.Θlin); Θ0e = R.Θlin[:, e]          # its start: the coarse shift, or none
    ds = [i for i in eachindex(R.img) if R.img[i] == e && R.star[i] > 0 && isfinite(st.x[R.star[i]][1])]
    isempty(ds) && throw(ArgumentError("excluded image $(R.names[e]): none of its stars has a position from the solve or the reference, so it can't be fitted"))
    local fo, r
    for pass in 1:3
        # the whole increment from the start, at the current linearization (Gauss-Newton), so that its order is the fit's
        Θb = copy(Θe); Θb[:, e] = Θ0e
        d = [R.J[i] \ (st.x[R.star[i]] - (R.v[i] + R.J[i] * _inc(R, Θb, i))) for i in ds]
        Cgm = [(Ji = inv(R.J[i]); Ji * st.Vx[R.star[i]] * Ji') for i in ds]
        Cr = [R.C[i] for i in ds]
        Xd = R.X[:, ds]
        name = R.names[e]
        fo = fit_offsets(Xd, d, Cgm, Cr, [(R.block[i] ÷ BLOCKS, R.block[i] % BLOCKS) for i in ds], K, o;
                         warn! = msg -> warn!("excluded image $name: $msg"), name, what = "stars with a position from the solve")
        pk = nterms(fo.k)
        Θe[:, e] = Θ0e; Θe[1:pk, e] .+= fo.w.β[1:pk]; Θe[nt .+ (1:pk), e] .+= fo.w.β[(pk + 1):(2pk)]
        lerr = maximum((norm(R.J[i] \ (_plane(R, e, (R.p[i] + R.P[i] + _inc(R, Θe, i))...) - R.corr[i] - (R.v[i] + R.J[i] * _inc(R, Θe, i)))) for i in ds); init = 0.0)
        lerr <= LINEARIZATION_TOL && break
        _linearize!(R, Θe, [e]); R.relinearizations += 1
    end
    pk = nterms(fo.k); Σ = zeros(2nt, 2nt); Fi = inv(fo.w.F)
    idx = [1:pk; nt .+ (1:pk)]; Σ[idx, idx] = Fi
    return (; Θ = Θe[:, e], k = fo.k, Σ, how = fo.how, floor = sqrt(fo.w.v), scale = fo.w.a, n = length(ds), kept = ds[fo.w.keep])
end

# The final map: the image's map plus the increment, on the map's center and scale, at the higher of their orders, with
# the increment's covariance (the map taken as exact).
function combined_map(prior, mf, origin, k, cy, cx, Σ, nt)
    kk = max(k, prior === nothing ? 0 : prior.order); q = nterms(kk); pk = nterms(k)
    CY = zeros(q); CX = zeros(q); CY[1:pk] .= cy; CX[1:pk] .= cx
    if prior !== nothing
        CY[1:nterms(prior.order)] .+= prior.cy; CX[1:nterms(prior.order)] .+= prior.cx
    end
    Cv = zeros(2q, 2q); src = [1:pk; nt .+ (1:pk)]; dst = [1:pk; q .+ (1:pk)]
    Cv[dst, dst] = Σ[src, src]
    return AstrometricMap(origin, kk, mf.y0, mf.x0, mf.h, CY, CX, Cv)
end

# ---------------------------------------------------------------------------------------------------------- diagnostics

# The basis at order K on a GRID x GRID grid over image e's pixels (GRID² x nt).
function _grid_basis(R, e)
    mf = map_frame(R.ny[e], R.nx[e], R.origin[e]); o = R.origin[e]
    pts = [(y, x) for y in range(o, o + R.ny[e] - 1; length = GRID) for x in range(o, o + R.nx[e] - 1; length = GRID)]
    B = Matrix{Float64}(undef, length(pts), R.nt)
    for (g, (y, x)) in enumerate(pts); basis!(view(B, g, :), R.K, (y - mf.y0) / mf.h, (x - mf.x0) / mf.h); end
    return B
end

# The increments of the images `inset` solved alone, with `fit`'s weights, active sets and orders (no iterations): NaN
# for an image whose group (among `inset`) has no reference match or is singular, with the reason.
function subset_solve(R, inset, fit, W, Wg)
    Θ = fill(NaN, 2R.nt, length(R.names)); why = String[]
    sets = image_groups(R, inset, fit.active, fit.gactive)
    for (k, E) in enumerate(sets.groups)
        if !sets.anchored[k]
            push!(why, "$(join(R.names[E], ", ")): no reference match"); continue
        end
        N, b = normal_equations(R, E, W, Wg, fit.active, fit.gactive, sets.stars[k])
        sol = solve_group(N, b, R.nt, fit.ks[E], fit.kc)
        sol === nothing ? push!(why, "$(join(R.names[E], ", ")): singular") : (Θ[:, E] = sol.Θ)
    end
    return Θ, why
end

_rms(v) = isempty(v) ? NaN : sqrt(sum(abs2, v) / length(v))
_mad(v) = isempty(v) ? NaN : 1.4826 * median(abs.(v .- median(v)))

"""
The per-image table of `images.parquet`, the per-detection table of `matches.parquet`, the increments' covariance
blocks, and the checks' notes (docs/src/cli/register.md, "Outputs").
"""
function diagnostics(R, sets, fit, Θ, ks, Σex, exfit, ro, o, W, Wg, epoch_id)
    ne = length(R.names); nt = R.nt; n = length(R.img); mpx = 1000.0
    Σblock = Vector{Union{Nothing, Matrix{Float64}}}(nothing, ne)
    for (k, E) in enumerate(sets.groups), (q, e) in enumerate(E)
        r = (q - 1) * 2nt .+ (1:2nt); Σblock[e] = fit.Σ[k][r, r]
    end
    Bs = [_grid_basis(R, e) for e in 1:ne]
    # the increment at the detector's center (the constant term, the basis being 1 there), over the detector, and its errors
    inc = [(Θ[1, e], Θ[nt + 1, e]) for e in 1:ne]
    Σof(e) = R.excluded[e] ? Σex[e] : Σblock[e]
    inc_err = [(sqrt(Σof(e)[1, 1]), sqrt(Σof(e)[nt + 1, nt + 1])) for e in 1:ne]
    inc_rms = [(mpx * _rms(Bs[e] * Θ[1:nt, e]), mpx * _rms(Bs[e] * Θ[(nt + 1):end, e])) for e in 1:ne]
    # the statistical error of each map minus its group's mean, and of the mean: the mean of the images' coefficients up to
    # the common order (above it they sum to zero), evaluated through each image's own basis
    err_rel = fill((NaN, NaN), ne); err_common = fill((NaN, NaN), ne)
    pc = nterms(fit.kc)
    for (k, E) in enumerate(sets.groups)
        A = zeros(2pc, 2nt * length(E))                    # the mean coefficients, cy then cx, from the group's
        for (q, e) in enumerate(E), a in 1:2, j in 1:pc
            A[(a - 1) * pc + j, (q - 1) * 2nt + (a - 1) * nt + j] = 1 / length(E)
        end
        SA = fit.Σ[k] * A'; V = A * SA                      # Cov(θ, mean) and the mean's covariance
        for (q, e) in enumerate(E)
            v = map(1:2) do a
                rows = (q - 1) * 2nt + (a - 1) * nt .+ (1:nt); ca = (a - 1) * pc .+ (1:pc)
                Σaa = fit.Σ[k][rows, rows]; Saa = SA[rows, ca]; Vaa = V[ca, ca]
                rel = mean(dot(Bs[e][g, :], Σaa, Bs[e][g, :]) - 2dot(Bs[e][g, :], Saa, Bs[e][g, 1:pc]) + dot(Bs[e][g, 1:pc], Vaa, Bs[e][g, 1:pc]) for g in 1:GRID^2)
                com = mean(dot(Bs[e][g, 1:pc], Vaa, Bs[e][g, 1:pc]) for g in 1:GRID^2)
                (rel, com)
            end
            err_rel[e] = (mpx * sqrt(max(0.0, v[1][1])), mpx * sqrt(max(0.0, v[2][1])))
            err_common[e] = (mpx * sqrt(max(0.0, v[1][2])), mpx * sqrt(max(0.0, v[2][2])))
        end
    end
    for e in findall(R.excluded)       # fitted against the others held: its map's own error
        err_rel[e] = (mpx * sqrt(mean(dot(Bs[e][g, :], Σex[e][1:nt, 1:nt], Bs[e][g, :]) for g in 1:GRID^2)),
                      mpx * sqrt(mean(dot(Bs[e][g, :], Σex[e][(nt + 1):end, (nt + 1):end], Bs[e][g, :]) for g in 1:GRID^2)))
    end
    # residuals, in image px: against the star's other detections, and against the reference
    counts = [count(i -> fit.active[i], m) + (R.ref[s] > 0 && fit.gactive[s]) >= 2 for (s, m) in enumerate(R.members)]
    used = [R.star[i] > 0 && fit.active[i] && counts[R.star[i]] for i in 1:n]
    for e in findall(R.excluded), i in exfit[e].kept; used[i] = true; end
    u, _ = _exact(R, Θ)                      # the final maps' positions: the solve's, and each excluded image's own fit
    st = member_stats(R, u, W, Wg, fit.active, fit.gactive)
    dint = [isnan(st.r_int[i][1]) ? V2(NaN, NaN) : R.J[i] \ st.r_int[i] for i in 1:n]
    dref = [R.star[i] > 0 && R.ref[R.star[i]] > 0 ? R.J[i] \ (u[i] - R.g[R.ref[R.star[i]]]) : V2(NaN, NaN) for i in 1:n]
    byimg = [Int[] for _ in 1:ne]; for i in 1:n; R.star[i] > 0 && push!(byimg[R.img[i]], i); end
    rms_int = [Tuple(mpx * _rms([dint[i][a] for i in byimg[e] if used[i] && isfinite(dint[i][a])]) for a in 1:2) for e in 1:ne]
    rms_ref = [Tuple(mpx * _rms([dref[i][a] for i in byimg[e] if used[i] && fit.gactive[R.star[i]] && isfinite(dref[i][a])]) for a in 1:2) for e in 1:ne]
    n_det = [count(i -> used[i], byimg[e]) for e in 1:ne]
    n_ref = [count(i -> used[i] && R.ref[R.star[i]] > 0, byimg[e]) for e in 1:ne]
    # the band and epoch checks: each band (epoch) solved alone, minus the solve over all, rms over the detector
    notes = Dict{String, Vector{String}}()
    function check(labels)
        out = fill((NaN, NaN), ne)
        for l in unique(labels[.!R.excluded])
            Θs, why = subset_solve(R, [labels[e] == l && !R.excluded[e] for e in 1:ne], fit, W, Wg)
            isempty(why) || (notes[string(l)] = why)
            for e in 1:ne
                (labels[e] == l && !R.excluded[e] && isfinite(Θs[1, e])) || continue
                D = Θs[:, e] .- Θ[:, e]
                out[e] = (mpx * _rms(Bs[e] * D[1:nt]), mpx * _rms(Bs[e] * D[(nt + 1):end]))
            end
        end
        return out
    end
    band = ro.band_check && length(unique(R.bands[.!R.excluded])) > 1 ? check(R.bands) : fill((NaN, NaN), ne)
    epoch = ro.epoch_check && maximum(epoch_id) > 1 ? check(epoch_id) : fill((NaN, NaN), ne)
    # photometric offsets: each detection's magnitude minus its star's mean in its band (itself included, so that for a
    # star in every image the offsets are the images' own offsets from the band's mean; a leave-one-out mean would scale
    # them by N/(N - 1)), for stars with two detections or more in the band
    off = fill(NaN, n)
    for m in R.members, i in m
        isfinite(R.mag[i]) || continue
        same = [R.mag[j] for j in m if R.bands[R.img[j]] == R.bands[R.img[i]] && isfinite(R.mag[j])]
        length(same) >= 2 && (off[i] = R.mag[i] - mean(same))
    end
    raw = [let v = [off[i] for i in byimg[e] if isfinite(off[i])]; isempty(v) ? NaN : median(v) end for e in 1:ne]
    bandmean = Dict(b => (v = filter(isfinite, raw[R.bands .== b]); isempty(v) ? NaN : mean(v)) for b in unique(R.bands))
    dmag = fill(NaN, ne); dmag_err = fill(NaN, ne); dmag_bf = fill(NaN, ne); dmag_rms = fill(NaN, ne); dmag_rms_bright = fill(NaN, ne); n_bright = zeros(Int, ne)
    for e in 1:ne
        ii = [i for i in byimg[e] if isfinite(off[i])]
        isempty(ii) && continue
        v = off[ii]; dmag[e] = 1000 * (raw[e] - bandmean[R.bands[e]])
        dmag_err[e] = 1000 * 1.2533 * _mad(v) / sqrt(length(v)); dmag_rms[e] = 1000 * _mad(v)
        mm = R.mag[ii]; mid = median(mm)
        br = v[mm .<= mid]; fa = v[mm .> mid]
        dmag_bf[e] = isempty(br) || isempty(fa) ? NaN : 1000 * (median(br) - median(fa))
        bright = v[R.snr[ii] .>= 200]; n_bright[e] = length(bright); dmag_rms_bright[e] = 1000 * _mad(bright)
    end
    floor_ = [R.excluded[e] ? mpx * exfit[e].floor : mpx * fit.floors[e] for e in 1:ne]
    images = (; image = copy(R.names), band = copy(R.bands), n_det, n_ref, floor = floor_,
              rms_int_x = last.(rms_int), rms_int_y = first.(rms_int), rms_ref_x = last.(rms_ref), rms_ref_y = first.(rms_ref),
              inc_x = last.(inc), inc_y = first.(inc), inc_err_x = last.(inc_err), inc_err_y = first.(inc_err),
              inc_rms_x = last.(inc_rms), inc_rms_y = first.(inc_rms), err_rel_x = last.(err_rel), err_rel_y = first.(err_rel),
              err_common_x = last.(err_common), err_common_y = first.(err_common), band_x = last.(band), band_y = first.(band),
              excluded = copy(R.excluded), epoch = copy(epoch_id), epoch_x = last.(epoch), epoch_y = first.(epoch),
              dmag, dmag_err, dmag_bf, dmag_rms, dmag_rms_bright, n_bright)
    det = findall(i -> R.star[i] > 0, 1:n)
    matches = (; image = R.names[R.img[det]], band = R.bands[R.img[det]], star = R.star[det],
               ref_id = [R.ref[R.star[i]] > 0 ? R.source_id[R.ref[R.star[i]]] : Int64(0) for i in det],
               used = used[det], ref_used = [R.ref[R.star[i]] > 0 && fit.gactive[R.star[i]] for i in det],
               x = [R.p[i][2] + R.origin[R.img[i]] - 1 for i in det], y = [R.p[i][1] + R.origin[R.img[i]] - 1 for i in det],
               mag = R.mag[det], snr = R.snr[det], dx_int = [dint[i][2] for i in det], dy_int = [dint[i][1] for i in det],
               sigma = [sqrt((R.C[i][1, 1] + R.C[i][2, 2]) / 2) for i in det])
    return (; images, matches, Σblock, notes)
end
