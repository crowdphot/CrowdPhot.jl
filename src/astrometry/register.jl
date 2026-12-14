# The registration of every image's catalog in one solve (docs/src/cli/register.md): an increment to each image's
# astrometric correction, a polynomial in its pixels, fitted to every star the images share and to the reference, with
# each star eliminated by a Schur complement per star: its position (2 x 2), or with stars' motions its position and
# motion (4 x 4).  Ported from the 1054 prototype
# (catalog_registration.jl) with the additive sign: an increment is added to the image's pixel coordinates before its
# file WCS, as the map of `photometry image` is.  Positions are compared on one tangent plane, `frame`, in its pixels.

const LINEARIZATION_TOL = 1e-4   # px: a solve whose linear positions are farther than this from the exact ones re-linearizes
const SCHUR_CHUNK = 512          # stars per Schur update
const SCHUR_MINSET = 256         # an image set with this many stars gets chunks of its own
const STAR_CHUNK = 256           # stars per part of a threaded sum: fixed, so that the sums do not depend on the threads
const REML_PARTS = 64            # the most parts of REML's sums, each holding an images x images Fisher matrix
const GRID = 17                  # points per side of the detector grid the maps are compared on
# Each coefficient's relative pivot, the share of its information that the coefficients before it don't explain
# (`_relpivot`): an order is solvable for an image when each term keeps at least SOLVABLE_TOL beyond the lower terms
# (stars bunched in a strip or corner of the detector can't fix the higher terms), and a solve is singular below
# SINGULAR_TOL.  Unlike a ratio of pivots, it doesn't depend on the coefficients' scales, so that one lightly weighted
# image can't make a whole group look singular (NGC 300: a few F062 images on sparse detectors did)
const SOLVABLE_TOL = 1e-6
const SINGULAR_TOL = 1e-10

"""
    RegisterOptions(; common_max_order = nothing, crossmatch_rad = 0.1, max_solves = 8, exclude = String[],
                    band_check = true, epoch_check = true, epoch_gap = 30.0, proper_motions = true,
                    max_stars_per_image = nothing, solver = :auto)

`register`'s own options, the keys of the configuration's `[register]` table (docs/src/cli/register.md): the highest
order tried for the part common to all images (`nothing`: the fit's `max_order`), the radius (arcsec) within which
detections in different images are the same star, the most solves of each fit, the names of the images left out of the
solve (each fitted afterwards against the others), the band and epoch checks, the gap (days) between consecutive
exposures that starts a new epoch, whether stars' motions are fitted when the images span two or more epochs (the
run-wide `fit_proper_motions`), and the most detections each image brings to the solve (`nothing`: all of them;
[`capped_stars`](@ref CrowdPhot.Astrometry.capped_stars) chooses the stars), and how each group's equations are solved:
`:dense`, `:sparse` (only the image pairs that share stars, for a mosaic), or `:auto`, sparse for a group of 64 images
or more whose median star is in under a tenth of them.
"""
Base.@kwdef struct RegisterOptions
    common_max_order::Union{Nothing, Int} = nothing
    crossmatch_rad::Float64 = 0.1
    max_solves::Int = 8
    exclude::Vector{String} = String[]
    band_check::Bool = true
    epoch_check::Bool = true
    epoch_gap::Float64 = 30.0
    proper_motions::Bool = true
    max_stars_per_image::Union{Nothing, Int} = nothing
    solver::Symbol = :auto
end

function Joint.check_options(r::RegisterOptions)
    r.common_max_order === nothing || 0 <= r.common_max_order <= MAX_ORDER ||
        throw(ArgumentError("common_max_order must be from 0 to $MAX_ORDER, not $(r.common_max_order)"))
    r.crossmatch_rad > 0 || throw(ArgumentError("crossmatch_rad must be positive, not $(r.crossmatch_rad)"))
    r.max_solves >= 1 || throw(ArgumentError("max_solves must be at least 1, not $(r.max_solves)"))
    r.epoch_gap > 0 || throw(ArgumentError("epoch_gap must be positive (days), not $(r.epoch_gap)"))
    r.solver in (:auto, :dense, :sparse) || throw(ArgumentError("solver must be \"auto\", \"dense\" or \"sparse\", not $(repr(r.solver))"))
    r.max_stars_per_image === nothing || r.max_stars_per_image >= 1 ||
        throw(ArgumentError("max_stars_per_image must be at least 1, not $(r.max_stars_per_image)"))
    return nothing
end

# The order of each term of an order-k polynomial, in the order of `poly_terms`.
term_orders(k) = [n for n in 0:k for _ in 0:n]

# A group's populations of the motions (`motion_prior!`) and the stars' prior state, as concrete types: the solve reads
# them per star.
const Comp = NamedTuple{(:shares, :m, :Σ, :share_out, :mo, :Σo, :n, :bic),
                        Tuple{Vector{Float64}, Vector{V2}, Vector{M2}, Float64, V2, M2, Int, Vector{Float64}}}
const NView = SubArray{Float64, 2, Matrix{Float64}, Tuple{UnitRange{Int}, UnitRange{Int}}, false}   # a normal matrix in its buffer
const PriorState = NamedTuple{(:Λ, :m, :comps, :r, :first),
                              Tuple{Vector{SMatrix{4, 4, Float64, 16}}, Vector{SVector{4, Float64}}, Vector{Comp}, Vector{Vector{Float64}}, Bool}}
_comp(c, n) = Comp((c.shares, c.m, c.Σ, c.share_out, c.mo, c.Σo, n, get(c, :bic, Float64[])))

# What the solve works on.  Detections (selected stars of every image), stars (their cross-identified groups), and the
# reference; `v`, `J` and `corr` are each detection's linearization (below), which the solves update.  Each star's
# unknowns are D: its position (D = 2), or its position at the reference's time and its motion (D = 4, frame px and
# frame px per year), with the prior `Λ`, `m` on them (zero for D = 2: no prior on a position).
mutable struct Registration{D, L}
    names::Vector{String}
    bands::Vector{String}
    detectors::Vector{String}  # the detectors (`detector_key`), each with its own common part
    det::Vector{Int}           # each image's detector
    ny::Vector{Int}
    nx::Vector{Int}
    origin::Vector{Int}
    to_sky::Vector{Any}
    epoch::Vector{Float64}
    eid::Vector{Int}           # its epoch, numbered from 1 in time order
    prior::Vector{Union{Nothing, AstrometricMap}}
    excluded::Vector{Bool}
    frame::TanGrid
    K::Int
    nt::Int
    # detections
    img::Vector{Int32}
    p::Vector{V2}              # (y, x), 1-based
    C::Vector{M2}              # its position covariance, image px²
    q::Vector{V2}              # its position on its image's basis, (p - the map's center) / its scale (`_basis`)
    P::Vector{V2}              # the image's map from `photometry image` there
    corr::Vector{V2}           # frame px: its star's parallax, and without motions its motion, from the image's epoch to the reference's (Gaia-matched only)
    tau::Vector{Float64}       # years from the reference's time to its image's epoch
    v::Vector{V2}              # the linearization: its frame position is v + J Δ(p) for an increment Δ
    J::Vector{M2}              # ∂(frame)/∂(pixel) at the linearization point
    mag::Vector{Float64}
    snr::Vector{Float64}
    block::Vector{Int32}       # its 8 x 8 block on its image
    star::Vector{Int32}        # 0: in no star
    # stars
    members::Vector{Vector{Int}}
    ref::Vector{Int}           # the matched reference star, 0 without
    sfold::Vector{Int}
    sblock::Vector{Int}
    # the reference, at its time and on the frame: position, and with motions motion
    g::Vector{SVector{D, Float64}}
    Cg::Vector{SMatrix{D, D, Float64, L}}
    # each star's prior: its precision and mean (on the motion; zero without motions)
    Λ::Vector{SMatrix{D, D, Float64, L}}
    m::Vector{SVector{D, Float64}}
    source_id::Vector{Int64}
    Θlin::Matrix{Float64}      # the increments the detections are linearized at
    relinearizations::Int
    prior0::Union{Nothing, PriorState}   # the stars' first prior state (`motion_prior!`), from the reference's motions; `nothing` without motions
    pstate::Union{Nothing, PriorState}   # the current prior state (its populations and each star's probabilities `r`), `nothing` without motions
    sgroup::Vector{Int}        # each star's group
end

# A detection's row of its star's block: its position is H z for the star's unknowns z, z's position plus, with motions,
# its motion times the time from the reference's.
_H(R::Registration{2}, i) = I2
_H(R::Registration{4}, i) = (τ = R.tau[i]; SMatrix{2, 4, Float64, 8}(1, 0, 0, 1, τ, 0, 0, τ))
# Detection i's basis at order K (the first `R.nt` of MAX_ORDER's terms; the rest unused), computed where it is needed
# rather than stored (nt x 8 bytes per detection).  The powers by repeated products, not `^` (several times slower), so
# the values can differ from `basis!`'s in the last bit.
const _EXPS = Tuple(poly_terms(MAX_ORDER))
MAX_ORDER == 5 || error("_basis writes out the powers to order 5, and MAX_ORDER is $MAX_ORDER")
@inline function _basis(R, i)
    qy, qx = R.q[i]
    py = (1.0, qy, qy * qy, qy * qy * qy, (qy * qy) * (qy * qy), (qy * qy) * (qy * qy) * qy)
    px = (1.0, qx, qx * qx, qx * qx * qx, (qx * qx) * (qx * qx), (qx * qx) * (qx * qx) * qx)
    return SVector{length(_EXPS), Float64}(ntuple(t -> py[_EXPS[t][1] + 1] * px[_EXPS[t][2] + 1], Val(length(_EXPS))))
end
# The position block of a star's unknowns, where the reference's floor goes.
_posblock(::Registration{2}) = I2
_posblock(::Registration{4}) = SMatrix{4, 4, Float64, 16}(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
# The least relative pivot of the first m coefficients: U is the Cholesky factor of A, and dA the diagonal of A.
_relpivot(U, dA, m = length(dA)) = minimum((dA[i] > 0 ? abs2(U[i, i]) / dA[i] : 0.0 for i in 1:m); init = Inf)
# L with L Lᵀ = S⁻¹, for the symmetric positive definite S (upper triangular: the inverse of S's Cholesky factor U).
_chol_inv(S::SMatrix) = typeof(S)(inv(cholesky(Symmetric(S)).U))
# S's inverse, or `nothing` when S is not positive definite.
_spd_inv(S::SMatrix) = (F = cholesky(Symmetric(S); check = false); issuccess(F) ? inv(F) : nothing)

# The frame position of the pixel (y, x) under the image's pixel-to-sky function f (image e's `R.to_sky[e]`), and its
# Jacobian by central differences.
_plane(frame::TanGrid, f, y, x) = V2(world_to_grid(frame, f(y, x)...)...)
function _plane_jac(frame::TanGrid, f, y, x)
    a = (_plane(frame, f, y + 0.5, x) - _plane(frame, f, y - 0.5, x)); b = (_plane(frame, f, y, x + 0.5) - _plane(frame, f, y, x - 0.5))
    return M2(a[1], a[2], b[1], b[2])
end
_plane(R, e, y, x) = _plane(R.frame, R.to_sky[e], y, x)
_plane_jac(R, e, y, x) = _plane_jac(R.frame, R.to_sky[e], y, x)
# Each image's detections, so that per-detection work runs behind a function barrier on the image's own `to_sky`.
_by_image(R) = (d = [Int[] for _ in R.names]; for i in eachindex(R.img); push!(d[R.img[i]], i); end; d)

# The increment of image e at detection i, from the increments Θ (2nt x images: each column cy then cx at order K).
@inline function _inc(R, Θ, i)
    e = R.img[i]; nt = R.nt; y = x = 0.0; X = _basis(R, i)
    @inbounds for j in 1:nt
        y += X[j] * Θ[j, e]; x += X[j] * Θ[nt + j, e]
    end
    return V2(y, x)
end

# Linearize the detections of the images `which` at the increments Θ: J and v such that a detection's frame position
# is v + J Δ near Θ.
function _linearize!(R, Θ, which = 1:length(R.names))
    R.Θlin[:, which] = Θ[:, which]
    dets = _by_image(R)
    Threads.@threads for e in collect(which)
        _linearize_image!(R, Θ, R.to_sky[e], dets[e])
    end
    return R
end
function _linearize_image!(R, Θ, f, dets)
    for i in dets
        Δ = _inc(R, Θ, i); pt = R.p[i] + R.P[i] + Δ
        J = _plane_jac(R.frame, f, pt...)
        R.J[i] = J; R.v[i] = _plane(R.frame, f, pt...) - R.corr[i] - J * Δ
    end
end

# Every detection's exact frame position under Θ, and the largest distance (image px) of its linear one from it.
function _exact(R, Θ)
    u = Vector{V2}(undef, length(R.img)); err = zeros(length(R.img)); dets = _by_image(R)
    Threads.@threads for e in eachindex(R.names)
        _exact_image!(u, err, R, Θ, e, R.to_sky[e], dets[e])
    end
    return u, maximum(err; init = 0.0)
end

function _exact_image!(u, err, R, Θ, e, f, dets)
    for i in dets
        Δ = _inc(R, Θ, i)
        u[i] = _plane(R.frame, f, (R.p[i] + R.P[i] + Δ)...) - R.corr[i]
        R.star[i] > 0 && !R.excluded[e] && (err[i] = norm(R.J[i] \ (u[i] - (R.v[i] + R.J[i] * Δ))))
    end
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
Σ_s [Σ_i (v_i + J_i Δ_e(p_i) - H_i z_s)ᵀ W_i (…) + (g_s - z_s)ᵀ W_g,s (…) + (z_s - m_s)ᵀ Λ_s (…)] over the increments
and each star's unknowns z_s (its position, or position and motion, `_H`), which are eliminated: N = Σ AᵢᵀWᵢAᵢ -
Σ_s K_s K_sᵀ and b = Σ_s K_s y_s - Σ AᵢᵀWᵢvᵢ, with S_s = Σ HᵢᵀWᵢHᵢ + W_g + Λ_s, K_s = (Σ AᵢᵀWᵢHᵢ) L_s,
y_s = L_sᵀ (Σ HᵢᵀWᵢvᵢ + W_g g + Λ_s m_s), L_s L_sᵀ = S_s⁻¹.  Only the `stars` with two members (active detections in
`E`, or one and their active reference) count.  Each image's own block is summed on its own thread; the stars, ordered by their set of
images, are summed in fixed chunks, each one BLAS update on its images' rows (in the caller's BLAS threads), so that the
sums do not depend on the number of threads.
"""
function normal_equations(R, E, W, Wg, active, gactive, stars, grp; out = nothing, sparse::Bool = false)
    nt = R.nt; P = 2nt * length(E); nx = _nxi(R, grp); Pt = P + nx       # the images' coefficients, then the populations' means
    loc = zeros(Int, length(R.names)); for (k, e) in enumerate(E); loc[e] = k; end
    N = sparse ? BlockSum(nt, length(E), nx) : view(out === nothing || size(out, 1) < Pt ? Matrix{Float64}(undef, Pt, Pt) : out, 1:Pt, 1:Pt)
    sparse || fill!(N, 0.0); b = zeros(Pt)
    incl = falses(length(R.img)); use = Int[]
    for s in stars
        m = count(i -> active[i] && loc[R.img[i]] > 0, R.members[s]) + (R.ref[s] > 0 && gactive[s])
        m >= 2 || continue
        push!(use, s)
        for i in R.members[s]; active[i] && loc[R.img[i]] > 0 && (incl[i] = true); end
    end
    byimg = [Int[] for _ in E]
    for i in eachindex(R.img); incl[i] && push!(byimg[loc[R.img[i]]], i); end
    sparse && for k in eachindex(E); _block!(N, k, k, nt); end             # made before the threads write them
    Threads.@threads for k in eachindex(E)
        o = (k - 1) * 2nt; Nk = _block!(N, k, k, nt)                       # the image's own block (upper triangle)
        for i in byimg[k]
            JW = R.J[i]' * W[i]; M = JW * R.J[i]; w = JW * R.v[i]; X = _basis(R, i)
            @inbounds for c in 1:nt
                xc = X[c]
                b[o + c] -= w[1] * xc; b[o + nt + c] -= w[2] * xc
                for r in 1:c
                    t = X[r] * xc
                    Nk[r, c] += M[1, 1] * t; Nk[nt + r, nt + c] += M[2, 2] * t
                end
                for r in 1:nt
                    Nk[r, nt + c] += M[1, 2] * X[r] * xc
                end
            end
        end
    end
    # the means' own block: each star's prior, Σₖ rₖ Σₖ⁻¹ on its population's mean (in star order)
    Nξξ = _corner(N, P, nx)
    for s in use
        Q = _Qmat(R, s)
        for a in 1:nx, c in a:nx; Nξξ[a, c] += Q[a, c]; end
    end
    isempty(use) && return _finish(N), b
    sets = [sort!(unique!([loc[R.img[i]] for i in R.members[s] if incl[i]])) for s in use]
    order, bounds = _set_chunks(sets)
    Dn = size(eltype(R.Λ), 1)
    cmax = maximum(length, bounds); Kb = zeros(Pt, Dn * cmax); zb = zeros(Dn * cmax); off = zeros(Int, length(E)); mark = falses(length(E))
    # the scratch of a chunk that touches only some of the images: the size of the largest such chunk's system
    nimg(c) = (fill!(mark, false); for q in c, k in sets[order[q]]; mark[k] = true; end; count(mark))
    psub = maximum((n_ for n_ in (nimg(c) for c in bounds) if sparse || n_ < length(E)); init = 0)   # sparse: every chunk scattered
    Nc = psub == 0 ? nothing : zeros(2nt * psub + nx, 2nt * psub + nx)
    for c in bounds
        fill!(mark, false)
        for q in c, k in sets[order[q]]; mark[k] = true; end
        Ec = findall(mark)                                   # the chunk's images, ascending
        for (m, k) in enumerate(Ec); off[k] = (m - 1) * 2nt; end
        Pc = 2nt * length(Ec); m2 = Dn * length(c)
        Kc = view(Kb, 1:(Pc + nx), 1:m2); fill!(Kc, 0.0)     # the chunk's images' rows, then the means'
        Threads.@threads for col in eachindex(c)
            _schur_star!(Kc, zb, col, R, use[order[c[col]]], W, Wg, incl, gactive, off, loc, nt, Pc, nx)
        end
        zc = view(zb, 1:m2)
        if !sparse && length(Ec) == length(E)
            BLAS.syrk!('U', 'N', -1.0, Kc, 1.0, N); mul!(b, Kc, zc, 1.0, 1.0)
        else
            Ncv = view(Nc, 1:(Pc + nx), 1:(Pc + nx)); BLAS.syrk!('U', 'N', -1.0, Kc, 0.0, Ncv); bc = Kc * zc
            # into N's upper triangle (Ec ascends, the means last; a diagonal block's stale lower half lands in N's lower
            # triangle, which copytri! overwrites)
            ξr = P .+ (1:nx); ξl = Pc .+ (1:nx)
            for (m1, k1) in enumerate(Ec)
                r1 = (k1 - 1) * 2nt .+ (1:2nt); l1 = (m1 - 1) * 2nt .+ (1:2nt)
                view(b, r1) .+= view(bc, l1)
                for m2_ in m1:length(Ec)
                    _block!(N, k1, Ec[m2_], nt) .+= view(Ncv, l1, (m2_ - 1) * 2nt .+ (1:2nt))
                end
                nx > 0 && (_border(N, k1, nt, P, nx) .+= view(Ncv, l1, ξl))
            end
            if nx > 0
                view(b, ξr) .+= view(bc, ξl); Nξξ .+= view(Ncv, ξl, ξl)
            end
        end
    end
    return _finish(N), b
end

# A group's normal matrix as it is summed, for the sparse solve: the 2nt x 2nt blocks of the image pairs that share
# stars (k1 <= k2; a diagonal block's upper triangle), and the populations' means as a dense border (the images' rows,
# then the means' own block, its upper triangle).
struct BlockSum
    nt::Int
    ne::Int
    nx::Int
    blocks::Dict{Tuple{Int, Int}, Matrix{Float64}}
    border::Matrix{Float64}
    corner::Matrix{Float64}
end
BlockSum(nt, ne, nx) = BlockSum(nt, ne, nx, Dict{Tuple{Int, Int}, Matrix{Float64}}(), zeros(2nt * ne, nx), zeros(nx, nx))
# Images k1 <= k2's block, as something to add into: the dense matrix's view, or the sum's (made when first asked for);
# image k's rows of the means' columns; the means' own block.
_block!(N::AbstractMatrix, k1, k2, nt) = view(N, (k1 - 1) * 2nt .+ (1:2nt), (k2 - 1) * 2nt .+ (1:2nt))
_block!(N::BlockSum, k1, k2, nt) = get!(() -> zeros(2nt, 2nt), N.blocks, (k1, k2))
_border(N::AbstractMatrix, k, nt, P, nx) = view(N, (k - 1) * 2nt .+ (1:2nt), (P + 1):(P + nx))
_border(N::BlockSum, k, nt, P, nx) = view(N.border, (k - 1) * 2nt .+ (1:2nt), :)
_corner(N::AbstractMatrix, P, nx) = view(N, (P + 1):(P + nx), (P + 1):(P + nx))
_corner(N::BlockSum, P, nx) = N.corner
_finish(N::AbstractMatrix) = LinearAlgebra.copytri!(N, 'U')
# The sum as a full symmetric sparse matrix, column by column: each image's columns hold its blocks with the images it
# shares stars with (a diagonal block from its upper triangle) and its rows of the means; the means' columns are dense.
function _finish(N::BlockSum)
    w = 2N.nt; P = w * N.ne; Pt = P + N.nx
    nbr = [Int[] for _ in 1:N.ne]
    for (k1, k2) in keys(N.blocks); push!(nbr[k2], k1); k1 == k2 || push!(nbr[k1], k2); end
    foreach(sort!, nbr)
    colptr = Vector{Int}(undef, Pt + 1); colptr[1] = 1
    for k in 1:N.ne, l in 1:w; c = (k - 1) * w + l; colptr[c + 1] = colptr[c] + w * length(nbr[k]) + N.nx; end
    for a in 1:N.nx; c = P + a; colptr[c + 1] = colptr[c] + Pt; end
    rowval = Vector{Int}(undef, colptr[end] - 1); nzval = Vector{Float64}(undef, colptr[end] - 1)
    for k in 1:N.ne, l in 1:w
        c = (k - 1) * w + l; q = colptr[c]
        for k1 in nbr[k]
            B = k1 <= k ? N.blocks[(k1, k)] : N.blocks[(k, k1)]
            for r in 1:w
                rowval[q] = (k1 - 1) * w + r
                nzval[q] = k1 < k ? B[r, l] : k1 > k ? B[l, r] : (r <= l ? B[r, l] : B[l, r]); q += 1
            end
        end
        for a in 1:N.nx; rowval[q] = P + a; nzval[q] = N.border[c, a]; q += 1; end
    end
    for a in 1:N.nx
        q = colptr[P + a]
        for r in 1:P; rowval[q] = r; nzval[q] = N.border[r, a]; q += 1; end
        for a2 in 1:N.nx; rowval[q] = P + a2; nzval[q] = a2 <= a ? N.corner[a2, a] : N.corner[a, a2]; q += 1; end
    end
    return SparseArrays.SparseMatrixCSC(Pt, Pt, colptr, rowval, nzval)
end


# The stars ordered by their image sets `sets` (each the sorted places of a star's images in its group), in chunks: a
# set with SCHUR_MINSET stars in chunks of its own, the rest together in chunks of SCHUR_CHUNK.  Returns the stars'
# order (indices into `sets`) and each chunk's range of it.
function _set_chunks(sets)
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
    return order, bounds
end

# The number of the group's population means among its unknowns: 2 per population with stars' motions, else none.
_nxi(R::Registration{2}, grp) = 0
_nxi(R::Registration{4}, grp) = (ps = R.pstate; ps === nothing ? 0 : 2 * length(ps.comps[grp].shares))
# A star's prior on its motion in terms of its group's population means ξ (each population's mean motion, frame (row,
# col), one population after the other): Λ z_μ - C ξ is its gradient, C = [r₁ Σ₁⁻¹ r₂ Σ₂⁻¹] on the motion's rows (`_Cmat`,
# D x 4, the columns of populations it lacks zero), and Q = blockdiag(r₁ Σ₁⁻¹, r₂ Σ₂⁻¹) the prior's own term in ξ.
function _Cmat(R::Registration{4}, s)
    ps = R.pstate::PriorState; c = ps.comps[R.sgroup[s]]; r = ps.r[s]
    C = zeros(MMatrix{4, 8, Float64, 32})
    for j in eachindex(c.shares)
        B = r[j] * inv(c.Σ[j]); C[3:4, (2j - 1):(2j)] .= B
    end
    return SMatrix(C)
end
_Cmat(R::Registration{2}, s) = zero(SMatrix{2, 8, Float64, 16})
function _Qmat(R::Registration{4}, s)
    Q = zeros(MMatrix{8, 8, Float64, 64})
    ps = R.pstate; ps === nothing && return SMatrix(Q)
    c = ps.comps[R.sgroup[s]]; r = ps.r[s]
    for j in eachindex(c.shares)
        Q[(2j - 1):(2j), (2j - 1):(2j)] .= r[j] * inv(c.Σ[j])
    end
    return SMatrix(Q)
end
_Qmat(R::Registration{2}, s) = zero(SMatrix{8, 8, Float64, 64})
# The constant part of a star's prior information: the outlier component's (its mean fixed), wₒ Σo⁻¹ mo on the motion.
_prior_const(R::Registration{2}, s) = zero(SVector{2, Float64})
function _prior_const(R::Registration{4}, s)
    ps = R.pstate; ps === nothing && return zero(SVector{4, Float64})
    c = ps.comps[R.sgroup[s]]; w = ps.r[s]
    return _embed(w[end] * (c.Σo \ c.mo))
end

# One star's columns of the chunk's K (its D columns from (col - 1) D + 1) and its entries of y: the star's block
# S = Σ HᵢᵀWᵢHᵢ + W_g + Λ from its included detections, its active reference and its prior, eliminated against the
# images' coefficients (rows by `off`) and its group's population means (the last `nx` rows, from Pc).
function _schur_star!(Kc, zb, col, R::Registration{D}, s, W, Wg, incl, gactive, off, loc, nt, Pc, nx) where {D}
    r = R.ref[s]
    S = R.Λ[s]; t = _prior_const(R, s)                 # the populations' means are unknowns; the outlier's is fixed
    if r > 0 && gactive[s]
        S += Wg[s]; t += Wg[s] * R.g[r]
    end
    for i in R.members[s]
        incl[i] || continue
        H = _H(R, i); HW = H' * W[i]
        S += HW * H; t += HW * R.v[i]
    end
    L = _chol_inv(S); y = L' * t
    c0 = (col - 1) * D
    @inbounds for d in 1:D; zb[c0 + d] = y[d]; end
    for i in R.members[s]
        incl[i] || continue
        G = (R.J[i]' * W[i] * _H(R, i)) * L; o = off[loc[R.img[i]]]; X = _basis(R, i)        # 2 x D
        @inbounds for ax in 1:2, j in 1:nt
            q = o + (ax - 1) * nt + j; x = X[j]
            for d in 1:D; Kc[q, c0 + d] += x * G[ax, d]; end
        end
    end
    if nx > 0
        Gx = _Cmat(R, s)' * L                                                  # 8 x D: the means' rows (the first nx)
        @inbounds for a in 1:nx, d in 1:D; Kc[Pc + a, c0 + d] += Gx[a, d]; end
    end
    return nothing
end

"""
The solve of a group's normal equations (`N`, `b`, at order K) for the images' increments: each image's own terms up to
its order `ks[k]`, and the part common to the images of its detector up to that detector's common order.  `det[k]` is
image k's detector and `kc[d]` detector d's common order (without `det`, one detector, and `kc` its order; an integer
`kc` is every detector's).  An image's increment reaches the higher of the two orders.  Each detector's images are
constrained apart from the others': for a term of order up to its common order that an image has no own term for, its
coefficient is the common one, the mean of the detector's images that have their own (or one shared by all of them,
when none has).  Above it each term's coefficients sum to zero over the detector's images that have it (the last one's
is minus the others' sum), so that the part common to them stays what their maps made it: only the reference
constrains it, and only up to the common order.  Returns
the increments (2nt x images, zero above each image's order), the populations' means `ξ` (the unknowns after the
images', with stars' motions), and with `cov` the covariance of them all (the increments on the same layout, the means
last); `nothing` when singular, and then with `weak` (a `Ref`) the first coefficient that makes it so, as (the image's
place among the group's, its term's order), or `nothing` when that coefficient is not an image's own (a common one, a
population's mean).  `work`, a matrix at least the system's size, holds the reduced system (overwritten), so that
repeated solves need not allocate it.
"""
solve_group(N::SparseArrays.SparseMatrixCSC, b, nt, ks, kc; det = nothing, cov::Bool = false, work = nothing, weak = nothing) =
    solve_group_sparse(N, b, nt, ks, kc; det, cov, weak)
function solve_group(N, b, nt, ks, kc; det = nothing, cov::Bool = false, work = nothing, weak = nothing)
    ne = length(ks); K = findfirst(k -> nterms(k) == nt, 0:MAX_ORDER) - 1; to = term_orders(K)
    P = 2nt * ne; Pt = length(b); nx = Pt - P                  # with stars' motions, the populations' means last
    var(k, a, j) = (k - 1) * 2nt + (a - 1) * nt + j
    kcof, dsets = _detector_sets(ne, kc, det)
    cols = [[var(k, a, j) for k in 1:ne for a in 1:2 for j in 1:nterms(max(ks[k], kcof(k)))]; P .+ (1:nx)]
    # each eliminated coefficient (a pivot) as a combination of free ones: pivot => [(free, weight)]
    piv = Int[]; comb = Vector{Vector{Tuple{Int, Float64}}}()
    for a in 1:2, j in 1:nt, Ed in dsets
        own = [k for k in Ed if to[j] <= ks[k]]
        if to[j] > kcof(first(Ed))
            isempty(own) && continue
            push!(piv, var(last(own), a, j)); push!(comb, [(var(k, a, j), -1.0) for k in own[1:(end - 1)]])
        else
            tied = [k for k in Ed if to[j] > ks[k]]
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
    Nr = view(work === nothing || size(work, 1) < f ? Matrix{Float64}(undef, f, f) : work, 1:f, 1:f)      # a view either way: one type
    copyto!(Nr, view(N, free, free)); br = b[free]
    if !isempty(piv)
        Nfp = N[free, piv]; NppG = N[piv, piv] * G                      # f x m and m x f: small
        mul!(Nr, Nfp, G, 1.0, 1.0); mul!(Nr, G', Nfp', 1.0, 1.0); mul!(Nr, G', NppG, 1.0, 1.0)
        br .+= G' * b[piv]
    end
    dA = diag(Nr)                                                       # before the factorization overwrites it
    F = cholesky!(Symmetric(Nr); check = false)
    if !(issuccess(F) && _relpivot(F.U, dA) > SINGULAR_TOL)
        if weak !== nothing
            # the first relative pivot below SINGULAR_TOL among those factored, else the column the factorization failed at
            done = issuccess(F) ? f : F.info - 1
            i = something(findfirst(i -> !(dA[i] > 0 && abs2(F.U[i, i]) / dA[i] > SINGULAR_TOL), 1:done), F.info)
            c = free[i]; q = (c - 1) ÷ 2nt + 1; o = to[(c - 1) % nt + 1]
            weak[] = c <= P && o <= ks[q] ? (q, o) : nothing
        end
        return nothing
    end
    φ = F \ br
    θ = zeros(Pt); θ[free] = φ; isempty(piv) || (θ[piv] = G * φ)
    Θ = reshape(θ[1:P], 2nt, ne); ξ = θ[(P + 1):Pt]
    cov || return (; Θ, ξ, Σ = nothing)
    Σr = inv(F); Σ = zeros(Pt, Pt)
    Σ[free, free] = Σr
    if !isempty(piv)
        GΣ = G * Σr; Σ[piv, free] = GΣ; Σ[free, piv] = GΣ'; Σ[piv, piv] = GΣ * G'
    end
    return (; Θ, ξ, Σ)
end

# A group's images by detector for the solves: each image's common order, `kcof(k)`, and the detectors' images, each a
# list in the images' order (one list without `det`).
function _detector_sets(ne, kc, det)
    kcof = det === nothing || kc isa Integer ? (k -> Int(kc)) : (k -> kc[det[k]])
    dsets = det === nothing ? [collect(1:ne)] : [findall(==(d), det) for d in unique(det)]
    return kcof, dsets
end

# Whether a group's normal equations are summed and solved sparse (`solve_group_sparse`): `solver` :sparse or :dense, or
# with :auto when the group has SPARSE_MIN_IMAGES images or more and its median star is in under SPARSE_DEPTH of them, a
# mosaic, where most image pairs share no star (in a deep stack, where most stars are in most images, it is dense).
const SPARSE_MIN_IMAGES = 64
const SPARSE_DEPTH = 0.1
function _sparse_group(R, E, stars, solver)
    solver === :auto || return solver === :sparse
    (length(E) >= SPARSE_MIN_IMAGES && !isempty(stars)) || return false
    return median([length(R.members[s]) for s in stars]) < SPARSE_DEPTH * length(E)
end

"""
The solve of `solve_group` (the same constraints, the same solution to rounding) for a group's normal equations `N` as
a sparse matrix: images couple only through the stars they share, so in a mosaic most image pairs have no block.
`solve_group`'s elimination of the constraints would make the system dense (above the common order each term's last
image takes minus the others' sum; below it, a term's tied images take the mean of every image that has it), so here
they are a small dense border instead.  Each detector's images (`det`, as `solve_group` takes it) are constrained on
their own, so each unknown and constraint below is per term and detector.  The unknowns are each image's own
coefficients (`z`, the sparse interior, factored by CHOLMOD), one common coefficient per term up to the common order
that some image lacks (`c`, which the images without their own term take), for each term with a constraint one common
shift of the images that have their own (each one's coefficient is its own plus the shift; the last one, solve_group's
pivot, has none of its own, so that a shift only the constraint fixes stays out of the interior), and the populations'
means (`ξ`).  The constraints: each such common coefficient is the mean of the images that have their own (when any
has), and above the common order each term's coefficients sum to zero over the images that have it.  The interior is eliminated and the border solved densely.  Returns what `solve_group` does;
`nothing` when the interior (by its relative pivots, as `solve_group`'s) or the border (`_border_ok`) is singular, with
`weak` set to the image to lower as `solve_group` would find it (for the border, the first image with its own term
in the failing direction).
"""
function solve_group_sparse(N::SparseArrays.SparseMatrixCSC, b, nt, ks, kc; det = nothing, cov::Bool = false, weak = nothing)
    weak === nothing || (weak[] = nothing)
    ne = length(ks); K = findfirst(k -> nterms(k) == nt, 0:MAX_ORDER) - 1; to = term_orders(K)
    P = 2nt * ne; Pt = length(b); nx = Pt - P
    var(k, a, j) = (k - 1) * 2nt + (a - 1) * nt + j
    kcof, dsets = _detector_sets(ne, kc, det)
    # a constrained term's last own image is pinned out of the interior (solve_group's pivot for a zero sum), and its own
    # images' common shift is a border unknown: so the interior holds only what the data can see.  That shift may be
    # fixed only by the constraint: above kc by the zero sum alone, at or below by the tied images' data through the
    # mean.  The interior is then positive definite whenever the constrained problem is
    # (each detector's images on their own)
    constrained(j, Ed) = any(k -> to[j] <= ks[k], Ed) && (to[j] > kcof(first(Ed)) || any(k -> to[j] > ks[k], Ed))
    pinned = Set(var(maximum(k for k in Ed if to[j] <= ks[k]), a, j) for a in 1:2, j in 1:nt, Ed in dsets if constrained(j, Ed))
    own = [var(k, a, j) for k in 1:ne for a in 1:2 for j in 1:nt if to[j] <= ks[k] && var(k, a, j) ∉ pinned]
    no = length(own); opos = zeros(Int, Pt); opos[own] = 1:no
    # the border's unknowns (common coefficients and common shifts, then the means) as columns of θ (Qy), and the
    # constraints' rows on [z; border] (Cz on z, Cy on the border)
    QI = Int[]; QJ = Int[]; nc = 0; yown = Vector{Int}[]; yorder = Int[]             # each common unknown's own images, term order
    CzI = Int[]; CzJ = Int[]; CzV = Float64[]; CyI = Int[]; CyJ = Int[]; CyV = Float64[]; nλ = 0
    for a in 1:2, j in 1:nt, Ed in dsets
        ownk = [k for k in Ed if to[j] <= ks[k]]
        if to[j] > kcof(first(Ed))
            isempty(ownk) && continue
            # the common shift g of every own image's coefficient (the pinned one's is g alone); zero sum: Σ z + n g = 0
            nc += 1; for k in ownk; push!(QI, var(k, a, j)); push!(QJ, nc); end; push!(yown, ownk); push!(yorder, to[j])
            nλ += 1
            for k in ownk[1:(end - 1)]; push!(CzI, nλ); push!(CzJ, opos[var(k, a, j)]); push!(CzV, 1.0); end
            push!(CyI, nλ); push!(CyJ, nc); push!(CyV, length(ownk))
        else
            tied = [k for k in Ed if to[j] > ks[k]]
            isempty(tied) && continue
            nc += 1; for k in tied; push!(QI, var(k, a, j)); push!(QJ, nc); end; push!(yown, ownk); push!(yorder, to[j])
            if !isempty(ownk)
                # the own images' common shift g (the pinned one's coefficient is g alone); the tied images' coefficient c
                # is their mean: Σ z + n g - n c = 0
                ci = nc; nc += 1; for k in ownk; push!(QI, var(k, a, j)); push!(QJ, nc); end; push!(yown, ownk); push!(yorder, to[j])
                nλ += 1
                for k in ownk[1:(end - 1)]; push!(CzI, nλ); push!(CzJ, opos[var(k, a, j)]); push!(CzV, 1.0); end
                push!(CyI, nλ); push!(CyJ, nc); push!(CyV, length(ownk)); push!(CyI, nλ); push!(CyJ, ci); push!(CyV, -length(ownk))
            end
        end
    end
    for a in 1:nx; push!(QI, P + a); push!(QJ, nc + a); end
    ny = nc + nx
    Qy = SparseArrays.sparse(QI, QJ, ones(length(QI)), Pt, ny)
    Cz = SparseArrays.sparse(CzI, CzJ, CzV, nλ, no); Cy = SparseArrays.sparse(CyI, CyJ, CyV, nλ, ny)
    Hoo = N[own, own]; Hoy = Matrix(N[own, :] * Qy); Hyy = Matrix(Qy' * N * Qy)
    go = b[own]; gy = Qy' * b
    F = cholesky(Symmetric(Hoo); check = false)
    # each interior coefficient's information, and for one without any (seen only through the constraints) the median
    # of the others', so that the scale-free tests have a scale for it
    dh = diag(Hoo); dpos = filter(>(0), dh); dz = [d > 0 ? d : (isempty(dpos) ? 1.0 : median(dpos)) for d in dh]
    # the relative pivots in CHOLMOD's order (its L's diagonal against the permuted diagonal)
    rp = issuccess(F) ? (dg = diag(F); dh = diag(Hoo)[F.p]; [dh[i] > 0 ? abs2(dg[i]) / dh[i] : 0.0 for i in 1:no]) : Float64[]
    reg = false; nullmodes = Int[]
    if !issuccess(F) || any(<=(SINGULAR_TOL), rp)
        # the interior holds directions its data can't see.  When the constraints fix every one (a subset of a term's
        # images moving together, fixed by the zero sum or the mean through the others), the interior is regularized
        # for the factorization and the solves refined against the exact system; else the problem is singular, and the
        # unfixed direction's largest coefficient is the image to lower
        nm = _interior_null(Hoo, Cz, dz)
        if nm.singular
            if weak !== nothing && no > 0
                c = own[nm.worst]; weak[] = ((c - 1) ÷ 2nt + 1, to[(c - 1) % nt + 1])
            end
            return nothing
        end
        F = nm.F; reg = true; nullmodes = nm.modes
    end
    # the interior eliminated: X = Hoo⁻¹ [Hoy Czᵀ]; the border's KKT system on (y, λ)
    X = F \ hcat(Hoy, Matrix(Cz'))
    B = Matrix(hcat(Hoy, Matrix(Cz'))')                             # [Hyo; Cz]
    M = [Hyy Matrix(Cy'); Matrix(Cy) zeros(nλ, nλ)] .- B * X
    ok, culprit = _border_ok(M, Hyy, Cz, Cy, dz, ny, nλ)
    if !ok
        # a common shift or a common coefficient of the images that have their own term: that term's first own image,
        # where solve_group's elimination finds such a dependence; a common coefficient no image has, or a mean: none
        weak === nothing || (weak[] = 1 <= culprit <= nc && !isempty(yown[culprit]) ? (first(yown[culprit]), yorder[culprit]) : nothing)
        return nothing
    end
    Mf = lu(ny + nλ == 0 ? zeros(1, 1) .+ 1.0 : M)
    S = KKTSolve(F, own, Qy, X, B, Mf, ny, nλ, Pt, reg, Hoo, Hoy, Hyy, Cz, Cy)
    if !isempty(nullmodes)
        # the coefficients the constraints fixed: each must be determined, Σᵢᵢ Nᵢᵢ = 1 / (1 - R²) below 1 / SINGULAR_TOL
        # (R² the share of its information the other unknowns explain: solve_group's relative pivot, taken last)
        V = zeros(Pt, length(nullmodes)); for (m, i) in enumerate(nullmodes); V[own[i], m] = 1.0; end
        convm = Ref(true); Z = _kkt_apply(S, V; converged = convm)
        for (m, i) in enumerate(nullmodes)
            if !convm[] || !(Z[own[i], m] * dz[i] < 1 / SINGULAR_TOL)
                weak === nothing || (c = own[i]; weak[] = ((c - 1) ÷ 2nt + 1, to[(c - 1) % nt + 1]))
                return nothing
            end
        end
    end
    conv = Ref(true)
    θ = vec(_kkt_apply(S, reshape(vcat(go, gy), :, 1); rhs_in_x = true, converged = conv))
    if !conv[]                                            # a weak direction too near the constraint-fixed ones: singular
        weak === nothing || isempty(nullmodes) || (c = own[first(nullmodes)]; weak[] = ((c - 1) ÷ 2nt + 1, to[(c - 1) % nt + 1]))
        return nothing
    end
    Σ = nothing
    if cov || S.reg
        # a covariance column that doesn't converge (a weak direction at the limit): singular, as the solution would be.
        # Checked after a regularized factor even when not asked for (the rare case where refinement runs), so that a
        # solve calls a system singular whether or not it computes the covariance, and the back-off sees it
        convc = Ref(true); Σ = SparseCov(S, N, nt, ne, nx; converged = convc)
        if !convc[]
            weak === nothing || isempty(nullmodes) || (c = own[first(nullmodes)]; weak[] = ((c - 1) ÷ 2nt + 1, to[(c - 1) % nt + 1]))
            return nothing
        end
    end
    return (; Θ = reshape(θ[1:P], 2nt, ne), ξ = θ[(P + 1):Pt], Σ = cov ? Σ : nothing)
end

# Whether a sparse solve's border system M (on its unknowns y, then the constraints' multipliers λ) is nonsingular, in
# the constrained sense: it must have ny positive and nλ negative eigenvalues (the constrained problem positive
# definite), each at least SINGULAR_TOL in a scale-free form.  Scaled by sizes from before the interior was eliminated,
# so that an unknown whose information cancels in the elimination shows as a small eigenvalue: a border unknown by its
# own information (Hyy's diagonal), or a common shift without any (fixed by its zero sum alone) by its constraint's
# coefficient; a constraint by its row's size in the scaled unknowns (the interior's by their information, `dz`).
# Returns whether it is, and when not the border unknown the failing direction (the eigenvalue nearest zero) is most of.
function _border_ok(M, Hyy, Cz, Cy, dz, ny, nλ)
    ny + nλ == 0 && return true, 0
    sy = [(h = Hyy[i, i]; h > 0 ? 1 / sqrt(h) : (c = maximum(abs, view(Cy, :, i); init = 0.0); c > 0 ? 1 / c : 1.0)) for i in 1:ny]
    sλ = [(r = sum((Cz[l, k]^2 / dz[k] for k in SparseArrays.findnz(Cz[l, :])[1]); init = 0.0) + sum((Cy[l, i] * sy[i])^2 for i in 1:ny; init = 0.0);
           r > 0 ? 1 / sqrt(r) : 1.0) for l in 1:nλ]
    d = vcat(sy, sλ); Ms = d .* M .* d'
    E = LinearAlgebra.eigen(Symmetric((Ms .+ Ms') ./ 2))
    (count(>(SINGULAR_TOL), E.values) == ny && count(<(-SINGULAR_TOL), E.values) == nλ) && return true, 0
    v = E.vectors[:, argmin(abs.(E.values))]
    return false, ny == 0 ? 0 : argmax(abs.(view(v, 1:ny)))
end

# The sparse solve's elimination, kept to apply the constrained inverse again (for the covariance): CHOLMOD's factor of
# the interior, the interior's positions in θ, the border's columns of θ (Qy), X = Hoo⁻¹ [Hoy Czᵀ], B = [Hyo; Cz], and
# the border's KKT system's factorization.
struct KKTSolve{TF}
    F::TF
    own::Vector{Int}
    Qy::SparseArrays.SparseMatrixCSC{Float64, Int}
    X::Matrix{Float64}
    B::Matrix{Float64}
    Mf::LinearAlgebra.LU{Float64, Matrix{Float64}, Vector{Int}}
    ny::Int
    nλ::Int
    Pt::Int
    reg::Bool                                       # F is of the interior regularized: the solves are refined with these
    Hoo::SparseArrays.SparseMatrixCSC{Float64, Int}
    Hoy::Matrix{Float64}
    Hyy::Matrix{Float64}
    Cz::SparseArrays.SparseMatrixCSC{Float64, Int}
    Cy::SparseArrays.SparseMatrixCSC{Float64, Int}
end
# GMRES on K x = rhs from x0, right-preconditioned by P (functions applying K and P⁻¹ to a vector), with modified
# Gram-Schmidt.  Each cycle runs until its residual estimate is 1e-14 of the right-hand side's size or stops falling.
# The error is measured by the preconditioned residual, the correction one more step would make, against the solution's
# size (the raw residual hides an error along a direction the system barely responds to).  Cycles continue until it
# reaches rounding or stops falling; the solution is accepted when it is then at most `xtol`, what rounding allows at
# the singularity threshold (about 1e-16 times its condition number, 1 / SINGULAR_TOL), as the dense solve's accuracy.
# Returns x and whether it converged.
function _gmres(K, P, rhs, x0; xtol = 1e-6, maxit = 40, cycles = 6)
    x = copy(x0); scale = max(norm(rhs), floatmin()); prev = Inf
    for _ in 1:cycles
        r = rhs .- K(x); err = norm(P(r)) / max(norm(x), floatmin())
        (err <= 1e-15 || err >= 0.5 * prev) && break
        prev = err
        β = norm(r); Vs = [r ./ β]; Zs = Vector{Float64}[]; H = zeros(maxit + 1, maxit); y = Float64[]; last = Inf
        for j in 1:maxit
            zj = P(Vs[j]); push!(Zs, zj); w = K(zj)
            for i in 1:j; H[i, j] = dot(Vs[i], w); w .-= H[i, j] .* Vs[i]; end
            H[j + 1, j] = norm(w)
            e = zeros(j + 1); e[1] = β; y = H[1:(j + 1), 1:j] \ e
            res = norm(e .- H[1:(j + 1), 1:j] * y)
            (res <= 1e-14 * scale || res >= 0.999 * last || H[j + 1, j] <= floatmin()) && break
            last = res; push!(Vs, w ./ H[j + 1, j])
        end
        x = x .+ sum(Zs[i] .* y[i] for i in eachindex(y))
    end
    return x, norm(P(rhs .- K(x))) <= xtol * max(norm(x), floatmin())
end

# The KKT system with the interior as factored, on right-hand sides (ro, ry, rλ): the interior eliminated, the border
# solved; returns z and [y; λ].
function _kkt_x(S::KKTSolve, ro, ry, rλ)
    w = S.F \ ro
    yl = S.ny + S.nλ == 0 ? zeros(0, size(ro, 2)) : S.Mf \ (vcat(ry, rλ) .- S.B * w)
    return w .- S.X * yl, yl
end

# The interior's directions its data can't see, and whether the constraints fix them: on the interior scaled to unit
# diagonal, a few steps of inverse iteration through its factor regularized by 1e-10 find the modes whose curvature is
# below SINGULAR_TOL; the constraints fix them when, scaled the same way, they see each one (their projection's smallest
# singular value at least √SINGULAR_TOL).  Returns the regularized factor (of the interior plus 1e-10 times its
# diagonal), whether it is singular, and when it is the interior position of the unfixed direction's largest coefficient.
# `dz` is each coefficient's information (a reference for one without any).
function _interior_null(Hoo, Cz, dz; ε = 1e-10)
    no = size(Hoo, 1); sc = 1 ./ sqrt.(dz)
    Ds = LinearAlgebra.Diagonal(sc); Hs = Ds * Hoo * Ds
    Fe = cholesky(Symmetric(Hs + ε * LinearAlgebra.I); check = false)
    issuccess(Fe) || return (; singular = true, worst = 1, F = nothing, modes = Int[])
    # as many search directions as pivots that are small on the unit diagonal's scale (a coefficient without data has
    # pivot ε there; overcounting only adds directions), and a few more
    k = count(<=(1e-6), abs2.(diag(Fe))); V = Matrix(LinearAlgebra.qr(randn(Random.Xoshiro(1), no, min(no, k + 4))).Q)
    for _ in 1:4; V = Matrix(LinearAlgebra.qr(Fe \ V).Q); end
    E = LinearAlgebra.eigen(Symmetric(V' * (Hs * V))); nul = findall(<=(SINGULAR_TOL), E.values)
    F = cholesky(Symmetric(Hoo + ε * LinearAlgebra.Diagonal(dz)))
    isempty(nul) && return (; singular = false, worst = 0, F, modes = Int[])
    Vn = V * E.vectors[:, nul]
    modes = unique!([argmax(abs.(view(Vn, :, m))) for m in axes(Vn, 2)])     # each mode's largest coefficient
    Cs = Cz * Ds; rn = [max(norm(Cs[l, :]), floatmin()) for l in axes(Cs, 1)]
    P = size(Cs, 1) == 0 ? zeros(0, length(nul)) : (Cs * Vn) ./ rn
    sv = size(P, 1) >= length(nul) ? LinearAlgebra.svd(P) : nothing
    (sv !== nothing && minimum(sv.S) >= sqrt(SINGULAR_TOL)) && return (; singular = false, worst = 0, F, modes)
    u = sv === nothing ? Vn[:, 1] : Vn * sv.V[:, end]                  # the direction the constraints see least
    return (; singular = true, worst = argmax(abs.(u)), F, modes)
end

# The constrained inverse applied to the columns V: Q K⁻¹ Qᵀ V, with K the KKT system on x = [z; c; ξ] and Q taking x to θ
# (`rhs_in_x`: V is Qᵀ V already, rows `own` then the border's).  For the solution, V is the right-hand side; for the
# covariance, columns of the identity (Cov θ = Q K⁻¹ Qᵀ, the same as `solve_group`'s T (Tᵀ N T)⁻¹ Tᵀ).
function _kkt_apply(S::KKTSolve, V; rhs_in_x::Bool = false, converged::Union{Nothing, Base.RefValue{Bool}} = nothing)
    no = length(S.own); m = size(V, 2)
    ro = rhs_in_x ? V[1:no, :] : V[S.own, :]; ry = rhs_in_x ? V[(no + 1):end, :] : S.Qy' * V
    z, yl = _kkt_x(S, ro, ry, zeros(S.nλ, m))
    if S.reg
        # the exact system solved by GMRES preconditioned with the regularized one (the regularization moves only
        # directions the constraints fix, and a weak direction near them: the preconditioned system's eigenvalues are 1
        # but for one per such mode, so it converges in about as many steps); one that doesn't converge is reported
        nl = S.ny + S.nλ
        function Kx(x)
            zz = view(x, 1:no); y = view(x, (no + 1):(no + S.ny)); λ = view(x, (no + S.ny + 1):(no + nl))
            return vcat(S.Hoo * zz .+ S.Hoy * y .+ S.Cz' * λ, S.Hoy' * zz .+ S.Hyy * y .+ S.Cy' * λ, S.Cz * zz .+ S.Cy * y)
        end
        function Px(r)
            a, c = _kkt_x(S, reshape(r[1:no], :, 1), reshape(r[(no + 1):(no + S.ny)], :, 1), reshape(r[(no + S.ny + 1):end], :, 1))
            return vec(vcat(a, c))
        end
        for col in 1:m
            rhs = vcat(view(ro, :, col), view(ry, :, col), zeros(S.nλ))
            x, ok = _gmres(Kx, Px, rhs, vcat(view(z, :, col), view(yl, :, col)))
            ok || (converged === nothing ? error("register: a sparse solve's refinement did not converge") : (converged[] = false))
            z[:, col] = view(x, 1:no); yl[:, col] = view(x, (no + 1):(no + nl))
        end
    end
    Θ = zeros(S.Pt, m); Θ[S.own, :] = z
    S.ny > 0 && (Θ .+= S.Qy * view(yl, 1:S.ny, :))
    return Θ
end

"""
A group's covariance from the sparse solve, as much of it as the outputs read: the 2nt x 2nt blocks of the image pairs
the normal equations have a block for (every pair that shares a star among them), each image's rows of the
populations' means, and the means' own block, computed in batches of images through the kept elimination.  `_covmul`
applies the whole covariance to a few columns.
"""
struct SparseCov{TS}
    S::TS
    nt::Int
    ne::Int
    nx::Int
    blocks::Dict{Tuple{Int, Int}, Matrix{Float64}}     # (e, f), e <= f
    border::Matrix{Float64}                             # P x nx
    corner::Matrix{Float64}                             # nx x nx
end
function SparseCov(S, N, nt, ne, nx; batch = 64, converged = nothing)
    w = 2nt; P = w * ne; Pt = P + nx
    nbr = [unique!(sort!([(N.rowval[q] - 1) ÷ w + 1 for q in N.colptr[(k - 1) * w + 1]:(N.colptr[(k - 1) * w + 2] - 1) if N.rowval[q] <= P])) for k in 1:ne]
    blocks = Dict{Tuple{Int, Int}, Matrix{Float64}}(); border = zeros(P, nx); corner = zeros(nx, nx)
    for ks in Iterators.partition(1:ne, batch)
        V = zeros(Pt, w * length(ks))
        for (m, k) in enumerate(ks), l in 1:w; V[(k - 1) * w + l, (m - 1) * w + l] = 1.0; end
        Z = _kkt_apply(S, V; converged)                             # Σ's columns of these images
        for (m, k) in enumerate(ks)
            cols = (m - 1) * w .+ (1:w)
            for f in nbr[k]; f >= k && (blocks[(k, f)] = Matrix(Z[(f - 1) * w .+ (1:w), cols]')); end   # Σ_kf = (Σ_fk)ᵀ
            nx > 0 && (border[(k - 1) * w .+ (1:w), :] = Z[(P + 1):Pt, cols]')
        end
    end
    if nx > 0
        V = zeros(Pt, nx); for a in 1:nx; V[P + a, a] = 1.0; end
        corner .= _kkt_apply(S, V; converged)[(P + 1):Pt, :]
    end
    return SparseCov(S, nt, ne, nx, blocks, border, corner)
end
# What the outputs read of a group's covariance, dense or sparse: image q's block, the image pair (e, f)'s, image e's
# rows of the means, the whole applied to columns V, and its size.
_covblock(Σ::AbstractMatrix, e, f, nt) = Σ[(e - 1) * 2nt .+ (1:2nt), (f - 1) * 2nt .+ (1:2nt)]
_covblock(Σ::SparseCov, e, f, nt) = e <= f ? Σ.blocks[(e, f)] : Matrix(Σ.blocks[(f, e)]')
_covmul(Σ::AbstractMatrix, V) = Σ * V
_covmul(Σ::SparseCov, V) = _kkt_apply(Σ.S, V)
_covsize(Σ::AbstractMatrix) = size(Σ, 1)
_covsize(Σ::SparseCov) = 2Σ.nt * Σ.ne + Σ.nx

# -------------------------------------------------------------------------------------------------- the error model

_det_cov(R, i, f) = R.J[i] * (R.C[i] + f^2 * I2) * R.J[i]'          # frame px², with the image's floor f (image px)
_ref_cov(R, r, kg, vg) = kg * R.Cg[r] + vg * _posblock(R)           # frame px² (and px²/yr...), the reference's scale and floor² (on the position)

function _weights(R, floors, kg, vg)
    W = Vector{M2}(undef, length(R.img))
    Threads.@threads for i in eachindex(R.img)
        W[i] = inv(_det_cov(R, i, floors[R.img[i]]))
    end
    return W, [R.ref[s] > 0 ? inv(_ref_cov(R, R.ref[s], kg, vg)) : zero(eltype(R.Cg)) for s in eachindex(R.members)]
end

"""
Per detection, its residual against its star's other active detections (and the star's prior) (`r_int`, `V_int` the
covariance of that prediction; NaN when they don't determine it) and against them and the reference (`r_all`,
`V_all`); per star, its reference's unknowns minus those of its active detections and prior (`r_g`, `V_g`), and the
star's unknowns from all its members (`x`, `Vx`: position, and with motions motion).  Without `int` (`all`) the
per-detection residuals against the other members (and the reference) are not computed and are empty: each is 48 bytes
per detection, and each caller needs at most one kind.
"""
function member_stats(R::Registration{D}, u, W, Wg, active, gactive; int::Bool = true, all::Bool = true) where {D}
    n = length(u); ns = length(R.members); nanv = V2(NaN, NaN); nanm = M2(NaN, NaN, NaN, NaN)
    nanvD = SVector{D, Float64}(ntuple(_ -> NaN, Val(D))); nanmD = SMatrix{D, D, Float64, D * D}(ntuple(_ -> NaN, Val(D * D)))
    r_int = fill(nanv, int ? n : 0); V_int = fill(nanm, int ? n : 0); r_all = fill(nanv, all ? n : 0); V_all = fill(nanm, all ? n : 0)
    r_g = fill(nanvD, ns); V_g = fill(nanmD, ns); x = fill(nanvD, ns); Vx = fill(nanmD, ns)
    Threads.@threads for s in 1:ns
        local S, t, hasg, Sg, tg, Si, ti, V, Hi, HW
        S = R.Λ[s]; t = R.Λ[s] * R.m[s]
        for i in R.members[s]
            active[i] || continue
            HW = _H(R, i)' * W[i]; S += HW * _H(R, i); t += HW * u[i]
        end
        hasg = R.ref[s] > 0 && gactive[s]
        Sg = hasg ? Wg[s] : zero(S); tg = hasg ? Wg[s] * R.g[R.ref[s]] : zero(t)
        (int || all) && for i in R.members[s]
            Hi = _H(R, i); HW = Hi' * W[i]
            Si = active[i] ? S - HW * Hi : S; ti = active[i] ? t - HW * u[i] : t
            V = int ? _spd_inv(Si) : nothing
            if V !== nothing
                V_int[i] = Hi * V * Hi'; r_int[i] = u[i] - Hi * (V * ti)
            end
            V = all ? _spd_inv(Si + Sg) : nothing
            if V !== nothing
                V_all[i] = Hi * V * Hi'; r_all[i] = u[i] - Hi * (V * (ti + tg))
            end
        end
        if R.ref[s] > 0 && (V = _spd_inv(S)) !== nothing
            V_g[s] = V; r_g[s] = R.g[R.ref[s]] - V * t
        end
        if (V = _spd_inv(S + Sg)) !== nothing
            Vx[s] = V; x[s] = V * (t + tg)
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
    # parts of at least STAR_CHUNK stars, at most REML_PARTS of them: each holds a Fisher matrix over all the images
    ns = length(R.members); chunks = collect(Iterators.partition(1:ns, max(STAR_CHUNK, cld(ns, REML_PARTS))))
    function evaluate(θ, derivs)
        parts = Vector{Tuple{Float64, Vector{Float64}, Matrix{Float64}}}(undef, length(chunks))
        Threads.@threads for c in eachindex(chunks)
            parts[c] = _reml_chunk(R, chunks[c], u, active, gactive, θ, kidx, ig, iv, np, ne, κ, derivs)
        end
        obj = 0.0; g = zeros(derivs ? np : 0); F = zeros(derivs ? np : 0, derivs ? np : 0)
        for p in parts; obj += p[1]; derivs && (g .+= p[2]; F .+= p[3]); end    # in chunk order
        return obj, g, F
    end
    cur, grad, fish = evaluate(θ, true)
    status = :fitted
    for step in 1:steps
        fr = let fish = fish; filter(k -> fish[k, k] > 0, free) end      # a term without data (an image in no star) stays
        # the reference's scale and floor are one term when its covariances are all alike: the floor alone (scale 1)
        if ig > 0 && iv > 0 && ig in fr && iv in fr && abs(fish[ig, iv]) >= 0.999 * sqrt(fish[ig, ig] * fish[iv, iv])
            θ[ig] = 1.0; filter!(!=(ig), free); filter!(!=(ig), fr); status = :degenerate
            cur, grad, fish = evaluate(θ, true)
        end
        # a term at its bound that the objective would take below it stays there; the step is over the others
        fr = let θ = θ, grad = grad; [k for k in fr if !(θ[k] <= lo[k] && grad[k] > 0)] end
        isempty(fr) && break
        Fc = cholesky(Symmetric(fish[fr, fr]); check = false)
        # a Fisher matrix that is not positive definite (rounding, near-degenerate terms): each term's own scale instead
        δ = issuccess(Fc) ? -(Fc \ grad[fr]) : -(grad[fr] ./ diag(fish)[fr]); old = copy(θ); ts = 1.0; accepted = false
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
        let θ = θ; all(abs(θ[k] - old[k]) <= 1e-4 * abs(old[k]) + 1e-10 for k in fr) end && break
    end
    return sqrt.(θ[1:ne]), θ[ne + 1], θ[ne + 2], status
end

# One star chunk's share of the REML objective (and with `derivs` its gradient and expected Hessian) at θ (the images'
# floors², the reference's scale and floor²).  Per star the members are its active detections (2-D, H its row of the
# block, slot: its image's floor, ∂Σ = J Jᵀ) and its active reference (D-D, slots: the scale, ∂Σ = C_g, and the floor,
# ∂Σ on the position); the prior adds to S and to the objective's residuals, with no slot.  With Pⱼₘ = δⱼₘ Wⱼ -
# Wⱼ Hⱼ S⁻¹ Hₘᵀ Wₘ, the pairs j ≠ m of the Hessian factor: tr(Pⱼₘ Dₘ Pₘⱼ Dⱼ) = tr(Mₘ Ñⱼ), Ñ = Hᵀ W D W H and
# M = S⁻¹ Ñ S⁻¹, so each slot's M and Ñ are formed once; a member with itself keeps its exact term.
function _reml_chunk(R::Registration{D}, stars, u, active, gactive, θ, kidx, ig, iv, np, ne, κ, derivs) where {D}
    MD = SMatrix{D, D, Float64, D * D}
    obj = 0.0; g = zeros(derivs ? np : 0); F = zeros(derivs ? np : 0, derivs ? np : 0)
    dets = Int[]; Ws = M2[]; Σs = M2[]
    ents = Tuple{Int, MD, MD}[]                     # (slot, M, Ñ) of every member's slot
    for s in stars
        empty!(dets); empty!(Ws); empty!(Σs); empty!(ents)
        S = R.Λ[s]; t = R.Λ[s] * R.m[s]
        for i in R.members[s]
            active[i] || continue
            e = R.img[i]; JJ = R.J[i] * R.J[i]'
            Σ = R.J[i] * R.C[i] * R.J[i]' + θ[e] * JJ; Wi = inv(Σ)
            push!(dets, i); push!(Ws, Wi); push!(Σs, Σ)
            HW = _H(R, i)' * Wi; S += HW * _H(R, i); t += HW * u[i]
        end
        r = R.ref[s]; hasg = r > 0 && gactive[s]
        Σg = hasg ? θ[ne + 1] * R.Cg[r] + θ[ne + 2] * _posblock(R) : zero(MD); Wgs = hasg ? inv(Σg) : zero(MD)
        hasg && (S += Wgs; t += Wgs * R.g[r])
        length(dets) + hasg >= 2 || continue
        FS = cholesky(Symmetric(S)); Si = inv(FS); q = Si * t
        obj += 2 * sum(log, diag(FS.U))
        dq = q - R.m[s]; obj += κ * dot(dq, R.Λ[s] * dq)                 # the prior's residual (zero without motions)
        for (k, i) in enumerate(dets)
            H = _H(R, i); Wi = Ws[k]; rj = u[i] - H * q; Wr = Wi * rj
            obj += logdet(Σs[k]) + κ * dot(rj, Wr)
            (derivs && kidx[R.img[i]] > 0) || continue
            JJ = R.J[i] * R.J[i]'; P = Wi - Wi * H * Si * H' * Wi; slot = kidx[R.img[i]]
            g[slot] += tr(P * JJ) - κ * dot(Wr, JJ * Wr)
            Ñ = H' * (Wi * JJ * Wi) * H; M = Si * Ñ * Si
            F[slot, slot] += tr(P * JJ * P * JJ) - tr(M * Ñ)
            push!(ents, (slot, M, Ñ))
        end
        if hasg
            rg = R.g[r] - q; Wr = Wgs * rg
            obj += 2 * sum(log, diag(cholesky(Symmetric(Σg)).U)) + κ * dot(rg, Wr)
            if derivs
                P = Wgs - Wgs * Si * Wgs
                sl = [(k, Dm) for (k, Dm) in ((ig, R.Cg[r]), (iv, _posblock(R))) if k > 0]
                for (k, Dm) in sl
                    g[k] += tr(P * Dm) - κ * dot(Wr, Dm * Wr)
                end
                Ñs = [Wgs * Dm * Wgs for (_, Dm) in sl]; Ms = [Si * Ñ * Si for Ñ in Ñs]
                for a in eachindex(sl), b in eachindex(sl)
                    F[sl[a][1], sl[b][1]] += tr(P * sl[a][2] * P * sl[b][2]) - tr(Ms[a] * Ñs[b])
                end
                for a in eachindex(sl); push!(ents, (sl[a][1], Ms[a], Ñs[a])); end
            end
        end
        derivs || continue
        for (ka, Ma, _) in ents, (kb, _, Ñb) in ents
            F[ka, kb] += tr(Ma * Ñb)
        end
    end
    return (obj, g, F)
end

# The χ² beyond which a D-dimensional residual is clipped: the 2-D threshold clip² (which `clip` names), or for D = 4 the
# value with the same tail probability, exp(-clip²/2).
function chi2_threshold(clip, d)
    d == 2 && return clip^2
    d == 4 || throw(ArgumentError("a clipping threshold for $d dimensions is not defined"))
    # the survival function of χ²₄ is exp(-x/2) (1 + x/2): solve log1p(x/2) - x/2 = -clip²/2 (decreasing in x) by bisection
    f(x) = log1p(x / 2) - x / 2 + clip^2 / 2
    lo, hi = 0.0, clip^2 + 4.0
    while f(hi) > 0; hi *= 2; end
    for _ in 1:200
        mid = (lo + hi) / 2; f(mid) > 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

# One clipping pass: the detections and reference stars still in that stay in.  A detection is dropped when its χ²
# against the mean of its star's other members and the reference exceeds clip², a reference star when its χ² against
# the mean of its star's detections does; what is out stays out.
function clip_pass(R, u, active, gactive, floors, kg, vg, clip)
    W, Wg = _weights(R, floors, kg, vg)
    st = member_stats(R, u, W, Wg, active, gactive; int = false)
    cg = chi2_threshold(clip, size(eltype(R.Cg), 1))
    na = Vector{Bool}(undef, length(active)); ng = Vector{Bool}(undef, length(gactive))
    Threads.@threads for i in eachindex(active)
        na[i] = active[i] && (isnan(st.r_all[i][1]) || chi2(st.r_all[i], _det_cov(R, i, floors[R.img[i]]) + st.V_all[i]) <= clip^2)
    end
    for s in eachindex(gactive)
        ng[s] = gactive[s] && (R.ref[s] == 0 || isnan(st.r_g[s][1]) || chi2(st.r_g[s], _ref_cov(R, R.ref[s], kg, vg) + st.V_g[s]) <= cg)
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
# the order's terms, spread so that each term keeps SOLVABLE_TOL of its information beyond the lower terms (not on a
# line, nor bunched in a strip or a corner); -1 with none.
function solvable_order(R, dets, K)
    for k in K:-1:0
        p = nterms(k); length(dets) >= p || continue
        Xk = Matrix{Float64}(undef, p, length(dets))
        for (c, i) in enumerate(dets); X = _basis(R, i); for j in 1:p; Xk[j, c] = X[j]; end; end
        G = Xk * Xk'
        F = cholesky(Symmetric(G); check = false)
        issuccess(F) && _relpivot(F.U, diag(G)) > SOLVABLE_TOL && return k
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

# Each image's highest order, up to `ks`, that the active stars can fix (those `drop(s)` leaves out): what its
# own stars fix (`solvable_order`), and in a part of its group that clipping or the fold cut off from the rest (images
# joined only by stars among themselves), no more than that part's reference stars fix, since nothing else fixes all its
# images moving alike.  -1 when none fix it: the image then takes its group's common part alone.  The part with the most
# reference stars is the group's own, whose common part the reference fixes up to the common order; above that order
# the zero-sum constraint ties every part to it.  `gimg` is each image's group (0 for an excluded image).
function fixable_orders(R, ks, active, gactive, gimg; drop = s -> false)
    ne = length(R.names); parent = collect(1:ne)
    root(i) = (while parent[i] != i; parent[i] = parent[parent[i]]; i = parent[i]; end; i)
    dets = [Int[] for _ in 1:ne]; refd = [Int[] for _ in 1:ne]          # each image's constraining detections, those of reference stars
    for (s, m) in enumerate(R.members)
        drop(s) && continue
        hasg = R.ref[s] > 0 && gactive[s]
        count(i -> active[i], m) + hasg >= 2 || continue
        e0 = 0
        for i in m
            active[i] || continue
            e = R.img[i]; push!(dets[e], i); hasg && push!(refd[e], i)
            e0 == 0 ? (e0 = e) : ((a, b) = (root(e0), root(e)); a == b || (parent[max(a, b)] = min(a, b)))
        end
    end
    k = [gimg[e] == 0 || ks[e] < 0 ? ks[e] : solvable_order(R, dets[e], ks[e]) for e in 1:ne]
    parts = Dict{Tuple{Int, Int}, Vector{Int}}()                         # (group, root) => its images
    for e in 1:ne; gimg[e] > 0 && k[e] >= 0 && push!(get!(() -> Int[], parts, (gimg[e], root(e))), e); end
    nref(E) = sum(e -> length(refd[e]), E)
    for g in unique(first.(keys(parts)))
        ps = [E for ((gg, _), E) in parts if gg == g]; length(ps) > 1 || continue
        main = argmax(E -> (nref(E), length(E)), ps)
        for E in ps
            E === main && continue
            r = solvable_order(R, reduce(vcat, (refd[e] for e in E)), R.K)
            for e in E; k[e] = min(k[e], r); end
        end
    end
    return k
end

# ------------------------------------------------------------------------------------------------------- the fit

"""
The iterated fit at the orders `ks` (per image) with the common part above `kc` held: solve every group; then, at the
solve's exact positions, the error model (`fit_error_terms`) and clipping (`clip_pass`) alternate until a pass drops at
most `clip_tol` of the detections still in, and of the reference stars (at least one).  Repeat until a solve's passes
change the active sets that little and the error terms by under 3 % (or 0.2 mpx; the scale 2 %), then solve once more
at the settled weights, up to `max_solves` solves.  Each solve takes each image at its order in `ks` or, where clipping
has left too few stars to fix that, the highest they can (`fixable_orders`); a solve that is still singular takes the
image whose own coefficient made it so below that term's order, and solves again.  The fit returns the orders of its
last solve as `ks`.  After each solve, a linearization farther than LINEARIZATION_TOL
from the exact positions is redone there and the solve repeated.  With stars' motions, the populations of the motions
(`motion_prior!`) are fitted again after each solve, and they too must settle (`prior_change`).  `fixed` (floors, kg,
vg, active, gactive, prior) only solves; `start` begins there instead of at 5 mpx floors with nothing clipped.
"""
function registration_fit(R, sets, ks, kc, o, ro, held; start = nothing, fixed = nothing, cov = false, normals = nothing, keep_normals = false,
                          warn! = msg -> nothing)
    ne = length(R.names)
    s0 = something(fixed, start, (; floors = [held[e] || !o.detection_floor ? 0.0 : 0.005 for e in 1:ne], kg = 1.0, vg = 0.0,
                                  active = sets.active0, gactive = trues(length(R.members))))
    # an image held for too few stars takes its band's median fitted floor (or every fitted image's, none in its band),
    # refreshed after each fit of the error model: few stars can't fit a floor, and none would judge their detections by
    # their catalog errors alone, so that clipping takes the stars tying a poorly measured image to the others
    pooled = [held[e] && !R.excluded[e] && o.detection_floor for e in 1:ne]
    fitted = [e for e in 1:ne if !held[e]]
    function pool(fl)
        (any(pooled) && !isempty(fitted)) || return fl
        fl = copy(fl); all_ = median(fl[fitted])
        for e in findall(pooled)
            band = [f for f in fitted if R.bands[f] == R.bands[e]]
            fl[e] = isempty(band) ? all_ : median(fl[band])
        end
        return fl
    end
    # the state as concrete types (s0's fields may be other array types, its prior a NamedTuple of the same layout)
    floors::Vector{Float64} = pool(s0.floors); kg::Float64 = s0.kg; vg::Float64 = s0.vg
    active::Vector{Bool} = s0.active; gactive::Vector{Bool} = s0.gactive
    prior::Union{Nothing, PriorState} = get(s0, :prior, R.prior0)
    # with fewer than FEW_STARS reference stars matched, the reference's terms are held (scale 1, floor 0) and its stars
    # not clipped, as the per-image fit holds its terms with few stars: so few can't tell them, and they are the anchor
    fewref = count(>(0), R.ref) < FEW_STARS
    terms = (; detection_floor = o.detection_floor, scale = o.reference_scale && !fewref, floor = o.reference_floor && !fewref)
    κ = trunc_kappa(o.clip); ng0 = count(>(0), R.ref)
    few(a, g, na, gn) = count(a .& .!na) <= o.clip_tol * count(a) && count(g .& .!gn) <= max(1, o.clip_tol * ng0)
    solves = 0; relin = 0; Θ = copy(R.Θlin); u = nothing; lerr = 0.0; prev = nothing; em = get(s0, :error_model, :held); kq = ks
    gimg = zeros(Int, ne); for (g, E) in enumerate(sets.groups), e in E; gimg[e] = g; end
    kmax = copy(ks); weak = Ref{Union{Nothing, Tuple{Int, Int}}}(nothing)      # the orders, lowered where a solve was singular
    # `normals` (each group's normal equations at s0's weights, when given) stand in for the first solve's; the last
    # solve's are kept (with `keep_normals`) while no re-linearization has followed them, and with `cov` its systems,
    # for the covariance once the fit is done
    Ns = normals; last = Vector{Union{Nothing, Tuple{AbstractMatrix{Float64}, Vector{Float64}}}}(nothing, length(sets.groups))
    # each group's buffers, reused by every solve: its normal matrix (the given one's, once solved) and its reduced system
    nbuf = Union{Nothing, Matrix{Float64}}[Ns === nothing || sets.sparse[k] ? nothing : parent(Ns[k][1]) for k in eachindex(sets.groups)]
    wbuf = Vector{Union{Nothing, Matrix{Float64}}}(nothing, length(sets.groups))
    while true
        solves += 1
        set_prior!(R, prior)
        W, Wg = _weights(R, floors, kg, vg)
        Θ = copy(R.Θlin)                                                 # the excluded images stay where they are
        ξs = Vector{Vector{Float64}}(undef, length(sets.groups))
        kq = fixable_orders(R, kmax, active, gactive, gimg)
        for (k, E) in enumerate(sets.groups)
            N, b = Ns === nothing ? normal_equations(R, E, W, Wg, active, gactive, sets.stars[k], k; out = nbuf[k], sparse = sets.sparse[k]) : Ns[k]
            if !sets.sparse[k]                                     # the dense solve's buffers (a sparse one allocates its own)
                nbuf[k] = parent(N); (wbuf[k] === nothing || size(wbuf[k], 1) < size(N, 1)) && (wbuf[k] = similar(parent(N)))
            end
            sol = solve_group(N, b, R.nt, kq[E], kc; det = R.det[E], work = wbuf[k], weak)
            # singular (images tied to the rest by too few stars, say): the image whose own coefficient made it so is taken
            # below that term's order, for this solve and those after, until it is not
            while sol === nothing
                weak[] === nothing && return nothing
                e = E[weak[][1]]; kq[e] = kmax[e] = weak[][2] - 1
                sol = solve_group(N, b, R.nt, kq[E], kc; det = R.det[E], work = wbuf[k], weak)
            end
            Θ[:, E] = sol.Θ; ξs[k] = sol.ξ
            last[k] = keep_normals || cov ? (N, b) : nothing
        end
        Ns = nothing
        prior = with_means(R, prior, ξs)            # the populations' means as solved, every star's prior mean with them
        u, lerr = _exact(R, Θ)
        if lerr > LINEARIZATION_TOL && relin < ro.max_solves
            _linearize!(R, Θ, findall(.!R.excluded)); relin += 1; R.relinearizations += 1
            keep_normals && fill!(last, nothing)                    # they were of the old linearization
            solves < ro.max_solves && continue
        end
        fixed !== nothing && break
        if solves >= ro.max_solves
            warn!("the registration (orders up to $(maximum(ks; init = 0)), common $(maximum(kc; init = 0))) did not settle in $(ro.max_solves) solves" *
                  (prev === nothing ? "" : ": its last clipping dropped $(count(prev[1] .& .!active)) detections and $(count(prev[2] .& .!gactive)) reference stars"))
            break
        end
        # the populations of the motions at this solve's positions, then the error model and clipping with them
        np_ = motion_prior!(R, sets, u, W, Wg, active, gactive, prior)
        np_ === nothing || (np_ = with_means(R, np_, [reduce(vcat, Vector.(c.m)) for c in np_.comps]))
        fl, k_, v_, em = fit_error_terms(R, u, active, gactive, floors, kg, vg, held; terms, κ = solves == 1 && start === nothing ? 1.0 : κ)
        fl = pool(fl)
        na, gn = active, gactive
        for pass in 1:50
            na2, gn2 = clip_pass(R, u, na, gn, fl, k_, v_, o.clip)
            fewref && (gn2 = gn)                    # so few reference stars are not clipped: they are the anchor
            done = few(na, gn, na2, gn2)
            na, gn = na2, gn2
            fl, k_, v_, em = fit_error_terms(R, u, na, gn, fl, k_, v_, held; terms, κ)
            fl = pool(fl)
            done && break
        end
        settled = few(active, gactive, na, gn) && all(abs.(fl .- floors) .<= 0.03 .* floors .+ 2e-4) && abs(k_ - kg) <= 0.02 * kg &&
                  abs(sqrt(v_) - sqrt(vg)) <= 0.03 * sqrt(vg) + 2e-4 && prior_change(prior, np_) <= 0.03
        prev = (active, gactive)
        floors, kg, vg, active, gactive, prior = fl, k_, v_, na, gn, np_
        settled && (fixed = (; floors, kg, vg, active, gactive, prior))
    end
    set_prior!(R, prior)
    # the covariance of the last solve (its systems as solved, at the linearization they were built at)
    Σs = cov ? [solve_group(N, b, R.nt, kq[E], kc; det = R.det[E], cov = true).Σ for ((N, b), E) in zip(last, sets.groups)] : Vector{Any}(nothing, length(sets.groups))
    normals = keep_normals && all(!isnothing, last) ? last : nothing
    return (; Θ, Σ = Σs, ks = kq, kc, floors, kg, vg, active, gactive, u, solves, relin, lin_error = lerr, error_model = em, prior, normals)
end

# ------------------------------------------------------------------------------------------------------ stars' motions

# The motions' populations of a group (`comps[k]`): K real populations (`shares`, means `m`, covariances `Σ`, frame
# px/yr) and an outlier component (share `share_out`, mean `mo` and covariance `Σo` fixed: the measured motions' center, ten
# times their robust width), with `n` the stars that measure their motion and `bic`, the criterion of each K tried.  A
# star's probabilities `r[s]` are K + 1 numbers, the outlier's last.

# A star's prior from its group's populations and its probabilities `w`: the expectation of the mixture's log prior, a
# Gaussian of precision P = Σₖ wₖ Σₖ⁻¹ + w_o Σo⁻¹ whose mean solves P m = Σₖ wₖ Σₖ⁻¹ mₖ + w_o Σo⁻¹ mo.
function _mix_prior(c, w)
    K = length(c.shares); Σi = [inv(c.Σ[j]) for j in 1:K]; So = inv(c.Σo)
    P = sum(w[j] * Σi[j] for j in 1:K) + w[K + 1] * So; P = (P + P') / 2
    η = sum(w[j] * (Σi[j] * c.m[j]) for j in 1:K) + w[K + 1] * (So * c.mo)
    return P, η
end
_embed(P::M2) = SMatrix{4, 4, Float64, 16}(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, P[1, 1], P[2, 1], 0, 0, P[1, 2], P[2, 2])
_embed(v::V2) = SVector{4, Float64}(0, 0, v[1], v[2])

# The stars' priors (`Λ`, `m`) from a prior state: without motions none (zero), else each star's from its group's
# populations and its probabilities of belonging to them.
set_prior!(R::Registration{2}, prior) = R
function set_prior!(R::Registration{4}, prior)
    R.Λ .= prior.Λ; R.m .= prior.m; R.pstate = prior
    return R
end

# A prior state with its groups' real populations' means `ξs` (each group's, (row, col) per population, as solved), and
# every star's prior from them.  Without motions, nothing.
with_means(R::Registration{2}, prior, ξs) = prior
with_means(R::Registration{4}, prior, ξs) = (out = _with_means(R, prior, ξs); set_prior!(R, out); out)
# The same, without setting the stars' priors.
function _with_means(R::Registration{4}, prior, ξs)
    comps = Comp[isempty(ξ) ? c : merge(c, (; m = [V2(ξ[2j - 1], ξ[2j]) for j in eachindex(c.shares)])) for (c, ξ) in zip(prior.comps, ξs)]
    Λ = copy(prior.Λ); m = copy(prior.m)
    for s in eachindex(m)
        R.sgroup[s] > 0 || continue
        P, η = _mix_prior(comps[R.sgroup[s]], prior.r[s])
        det(P) > 0 || continue
        Λ[s] = _embed(P); m[s] = _embed(P \ η)
    end
    return PriorState((Λ, m, comps, prior.r, prior.first))
end

# How much the populations of the motions changed between two prior states: the largest change of a mean (in its
# population's spread) or of a spread (relative), each weighted by the population's share, the stars it acts on (a
# population of a few field stars follows the last few clipped outliers, and moves the solve little); Inf when the
# number of populations changed; 0 without motions.
prior_change(a, b) = a === nothing || b === nothing ? 0.0 :
    maximum((length(x.shares) != length(y.shares) ? Inf : maximum(y.shares[k] * max(norm(x.m[k] - y.m[k]) / sqrt(tr(x.Σ[k])), abs(tr(y.Σ[k]) / tr(x.Σ[k]) - 1)) for k in eachindex(x.shares))
             for (x, y) in zip(a.comps, b.comps)); init = 0.0)

"""
Extreme deconvolution (Bovy et al. 2011) of the motions `y` with errors `V` (2-D): the mixture of `length(init.shares)`
Gaussians (`shares`, means `m`, covariances `Σ`) and the fixed outlier component (`init.share_out`, `init.mo`, `init.Σo`:
only its share fitted) whose convolution with each motion's errors is most likely, by EM from `init` (with
`fix_means`, the means held at `init`'s).  Returns the mixture, each motion's probabilities of belonging to each
component, the outlier's last (`r`, n x K + 1), and the log-likelihood `ll`; a component no motion belongs to gets share 0.
"""
function extreme_deconvolution(y, V, init; iters = 500, tol = 1e-10, fix_means::Bool = false)
    n = length(y); K = length(init.shares)
    sh = copy(init.shares); m = copy(init.m); Σ = copy(init.Σ); so = init.share_out; r = zeros(n, K + 1)
    ll = -Inf; ll_old = -Inf
    for _ in 1:iters
        ll = 0.0; b = [Vector{V2}(undef, n) for _ in 1:K]; B = [Vector{M2}(undef, n) for _ in 1:K]
        lq = zeros(K + 1)
        for i in 1:n
            for k in 1:K
                T = Σ[k] + V[i]; Ti = inv(T); d = y[i] - m[k]
                lq[k] = (sh[k] > 0 ? log(sh[k]) : -Inf) - (logdet(T) + dot(d, Ti * d)) / 2
                b[k][i] = m[k] + Σ[k] * (Ti * d); B[k][i] = Σ[k] - Σ[k] * Ti * Σ[k]
            end
            To = init.Σo + V[i]; d = y[i] - init.mo
            lq[K + 1] = (so > 0 ? log(so) : -Inf) - (logdet(To) + dot(d, To \ d)) / 2
            mx = maximum(lq); z = sum(exp.(lq .- mx)); ll += mx + log(z) - log(2 * Base.pi)
            r[i, :] .= exp.(lq .- mx) ./ z
        end
        for k in 1:K
            rk = sum(view(r, :, k))
            rk > 0 || (sh[k] = 0.0; continue)                 # an emptied component: its share is 0 (and it is dropped)
            sh[k] = rk / n
            fix_means || (m[k] = sum(r[i, k] * b[k][i] for i in 1:n) / rk)
            Σ[k] = sum(r[i, k] * ((b[k][i] - m[k]) * (b[k][i] - m[k])' + B[k][i]) for i in 1:n) / rk
            Σ[k] = (Σ[k] + Σ[k]') / 2 + 1e-14 * I2
        end
        so = sum(view(r, :, K + 1)) / n
        abs(ll - ll_old) <= tol * abs(ll) && break
        ll_old = ll
    end
    return (; shares = sh, m, Σ, share_out = so, init.mo, init.Σo, r, ll)
end

# The center (median) and spread (robust scatter less the median error, per axis, at least `floor` px/yr) of the motions
# `y` with errors `V`.
function robust_spread(y, V; floor = 1e-4)
    c = V2(median(first.(y)), median(last.(y)))
    sp = [sqrt(max((1.4826 * median(abs.(getindex.(y, a) .- c[a])))^2 - median(v[a, a] for v in V), floor^2)) for a in 1:2]
    return c, M2(sp[1]^2, 0, 0, sp[2]^2)
end

const MAX_POPULATIONS = 4      # the most real populations of motions tried
const MIN_SHARE = 0.01         # a population with a smaller share is dropped

"""
The populations of the motions `y` (errors `V`): K = 1 to MAX_POPULATIONS real populations, each fitted by extreme
deconvolution with the fixed outlier component (isotropic, at the motions' center, as wide as their extent: the 99th
percentile of their distances from it, over √2, at least `outlier_width` times their larger robust width), and the
K with the least BIC (-2 log L + 6K log n: per population a mean, a covariance and a share) kept.  K = 1 starts at
the motions' center and spread; K + 1 from the K fit with one population split in two along its long axis (each tried),
or with one more where the outlier component holds ten motions or more, the most likely kept.  Deterministic.
"""
function fit_populations(y, V; floor = 1e-4, outlier_width = 10.0)
    n = length(y); c, Σ0 = robust_spread(y, V; floor)
    wo = max(quantile([norm(v - c) for v in y], 0.99) / sqrt(2), outlier_width * sqrt(maximum(diag(Σ0))))
    base = (; share_out = 0.05, mo = c, Σo = wo^2 * I2)      # isotropic: as wide on both axes
    one = extreme_deconvolution(y, V, merge(base, (; shares = [0.95], m = [c], Σ = [Σ0])))
    best = one; bics = [-2one.ll + 6log(n)]; prev = one
    for K in 2:MAX_POPULATIONS
        n >= 10 * 6K || break                           # ten motions per parameter at least
        x = nothing
        for j in eachindex(prev.shares)
            ev = eigen(Symmetric(Matrix(prev.Σ[j]))); d = V2(sqrt(ev.values[2]) * ev.vectors[:, 2])
            Sj = M2(prev.Σ[j] - d * d' * 0.75)
            sh = [prev.shares; prev.shares[j] / 2]; sh[j] /= 2
            init = merge(base, (; shares = sh, m = vcat(prev.m[1:j - 1], [prev.m[j] - d], prev.m[j + 1:end], [prev.m[j] + d]),
                                Σ = vcat(prev.Σ[1:j - 1], [Sj], prev.Σ[j + 1:end], [Sj]), prev.share_out))
            t = extreme_deconvolution(y, V, init)
            (x === nothing || t.ll > x.ll) && (x = t)
        end
        # and a population where the outlier component holds ten motions or more (it can hold a whole population)
        held = let r = prev.r; [i for i in 1:n if r[i, end] > 0.5] end
        if length(held) >= 10
            ch, Sh = robust_spread(y[held], V[held]; floor)
            init = merge(base, (; shares = [prev.shares .* (1 - length(held) / n); length(held) / n], m = vcat(prev.m, [ch]), Σ = vcat(prev.Σ, [Sh]), prev.share_out))
            t = extreme_deconvolution(y, V, init)
            t.ll > x.ll && (x = t)
        end
        push!(bics, -2x.ll + 6K * log(n)); prev = x
        bics[end] < minimum(bics[1:end - 1]) && (best = x)
    end
    return drop_small(merge(best, (; bic = bics)))
end

# The populations without those whose share fell below MIN_SHARE (their share to the outlier component), at least one.
function drop_small(c)
    keep = findall(>=(MIN_SHARE), c.shares); isempty(keep) && (keep = [argmax(c.shares)])
    length(keep) == length(c.shares) && return c
    return merge(c, (; shares = c.shares[keep], m = c.m[keep], Σ = c.Σ[keep], share_out = 1 - sum(c.shares[keep])))
end

"""
Each star's motion and its error from its active detections and reference alone (no prior), where they measure it:
detections in two or more epochs, or a reference match (within one epoch the times are minutes to days apart, and a
detection off by a blend becomes a wild motion its errors do not cover).  `NaN` where they do not.
"""
function data_motions(R::Registration{4}, u, W, Wg, active, gactive)
    ns = length(R.members)
    y = fill(V2(NaN, NaN), ns); V = fill(M2(NaN, NaN, NaN, NaN), ns)
    Threads.@threads for s in 1:ns
        local S, t, Vs, z, hasg
        hasg = R.ref[s] > 0 && gactive[s]
        (hasg || length(unique(R.eid[R.img[i]] for i in R.members[s] if active[i])) >= 2) || continue
        S = zero(SMatrix{4, 4, Float64, 16}); t = zero(SVector{4, Float64})
        for i in R.members[s]
            active[i] || continue
            HW = _H(R, i)' * W[i]; S += HW * _H(R, i); t += HW * u[i]
        end
        hasg && (S += Wg[s]; t += Wg[s] * R.g[R.ref[s]])
        Vs = _spd_inv(S); Vs === nothing && continue
        z = Vs * t; y[s] = V2(z[3], z[4]); V[s] = M2(Vs[3, 3], Vs[4, 3], Vs[3, 4], Vs[4, 4])
    end
    return y, V
end

# Each star's probabilities of belonging to its group's populations (`c`), the outlier's last: from its measured motion
# `y` and error `V` when it has one, else the shares.
function memberships(c, y, V)
    K = length(c.shares)
    isfinite(y[1]) || return [c.shares; c.share_out]
    lq = [[(c.shares[j] > 0 ? log(c.shares[j]) : -Inf) - (logdet(c.Σ[j] + V) + dot(y - c.m[j], (c.Σ[j] + V) \ (y - c.m[j]))) / 2 for j in 1:K];
          (c.share_out > 0 ? log(c.share_out) : -Inf) - (logdet(c.Σo + V) + dot(y - c.mo, (c.Σo + V) \ (y - c.mo))) / 2]
    w = exp.(lq .- maximum(lq)); return w ./ sum(w)
end

"""
The populations of each group's motions, and every star's prior from them (into `R.Λ`, `R.m`).  The motions of the
stars that measure theirs (`data_motions`) enter: on the first round `fit_populations` (the number of populations by
BIC, the means too); then an extreme deconvolution at that number, the means held at the solve's (it fits them with the
maps) and the outlier component's fixed, a population whose share falls below MIN_SHARE dropped.  A star's prior is
then its populations' Gaussians weighted by its probabilities of belonging to them (`memberships`, `_mix_prior`), so
that the solve stays a Gaussian per star.  Returns the new prior state (`Λ`, `m`, the groups' populations `comps`, each
star's probabilities `r`).  Without motions, `nothing`.
"""
motion_prior!(R::Registration{2}, args...) = nothing
function motion_prior!(R::Registration{4}, sets, u, W, Wg, active, gactive, prior)
    y, V = data_motions(R, u, W, Wg, active, gactive)
    Λ = copy(R.Λ); m = copy(R.m); comps = similar(prior.comps); rs = copy(prior.r)
    for (k, stars) in enumerate(sets.stars)
        info = [s for s in stars if isfinite(y[s][1])]
        init = prior.comps[k]
        c = if length(info) < 10
            init
        elseif prior.first
            fit_populations(y[info], V[info])
        else
            drop_small(merge(extreme_deconvolution(y[info], V[info], init; fix_means = true), (; init.bic)))
        end
        comps[k] = _comp(c, length(info))
        for s in stars
            w = memberships(comps[k], y[s], V[s]); P, η = _mix_prior(comps[k], w)
            Λ[s] = _embed(P); m[s] = _embed(P \ η); rs[s] = w
        end
    end
    np_ = PriorState((Λ, m, comps, rs, false))
    set_prior!(R, np_)
    return np_
end

"""
The per-fold normal equations of every group at order K, with `base`'s weights and active sets: each fold's stars'
part and their sum, so that every held-out solve is the total minus one fold's part (one build for all of them).
"""
# A basis of a group's increments (and its populations' means) in which candidate orders' solution spaces are nested,
# the same spaces as `solve_group`'s: per term, contrasts e_k - e_last between the images that have it, and, up to the
# common order, one common coefficient every image of the group takes (so that an image without the term has the mean of
# those with it).  The means' columns come first, then `blocks[c]`, the columns candidate c adds; each column a list of
# (row, weight).  Returns the sparse basis T and each candidate's prefix length.
function _nested_basis(Pt, P, blocks)
    I_ = Int[]; J_ = Int[]; V_ = Float64[]; col = 0; ends = Int[]
    for a in (P + 1):Pt; col += 1; push!(I_, a); push!(J_, col); push!(V_, 1.0); end
    for cols in blocks
        for c in cols
            col += 1
            for (r, w) in c; push!(I_, r); push!(J_, col); push!(V_, w); end
        end
        push!(ends, col)
    end
    return SparseArrays.sparse(I_, J_, V_, Pt, col), ends
end
_contrasts(var, own) = [[(var(k), 1.0), (var(last(own)), -1.0)] for k in own[1:(end - 1)]]
_var(nt, q, a, j) = (q - 1) * 2nt + (a - 1) * nt + j               # image q's coefficient of term j on axis a

# The own-order candidates' blocks (every detector's common order 0; `det[q]` image q's detector): candidate k adds the
# order-k terms' contrasts between each detector's images whose highest solvable order `caps[q]` reaches k (and with
# order 0, each detector's constant term's common coefficient).
function _own_blocks(nt, K, caps, det)
    to = term_orders(K)
    map(0:K) do k
        cols = Vector{Tuple{Int, Float64}}[]
        for a in 1:2, j in 1:nt, d in unique(det)
            to[j] == k || continue
            Ed = findall(==(d), det)
            # the constant term's common coefficient even when no image can take its own (as solve_group ties them all)
            k == 0 && push!(cols, [(_var(nt, q, a, j), 1.0) for q in Ed])
            own = [q for q in Ed if caps[q] >= k]
            isempty(own) || append!(cols, _contrasts(q -> _var(nt, q, a, j), own))
        end
        cols
    end
end

# The common-order candidates' blocks (the images' own orders `ks`, `det[q]` image q's detector): every term's
# contrasts between each detector's images that have it, then candidate kc adds the order-kc terms' common coefficients
# of each detector whose highest common order `kcap[d]` reaches kc.
function _common_blocks(nt, K, ks, kcs, det, kcap)
    to = term_orders(K)
    map(kcs) do kc
        cols = Vector{Tuple{Int, Float64}}[]
        for a in 1:2, j in 1:nt, d in unique(det)
            Ed = findall(==(d), det)
            if kc == first(kcs)
                own = [q for q in Ed if ks[q] >= to[j]]
                isempty(own) || append!(cols, _contrasts(q -> _var(nt, q, a, j), own))
            end
            to[j] <= min(kc, kcap[d]) && (kc == first(kcs) || to[j] == kc) && push!(cols, [(_var(nt, q, a, j), 1.0) for q in Ed])
        end
        cols
    end
end

"""
The solutions of a held-out system (`N`, `b`, overwritten) for every candidate at once: reduced to the nested basis `T`
(`_nested_basis`), factored once, and each candidate solved on its prefix of the factor (a prefix's Cholesky factor is
the factor's leading block).  A candidate is `nothing` when its prefix is not positive definite or is ill-conditioned,
as in `solve_group`.  `B` is a buffer of at least Pt x F.
"""
function _nested_solve!(N, b, T, ends, B)
    Pt, F = size(T)
    NT = view(B, 1:Pt, 1:F); mul!(NT, N, T)                   # N T, then (N T)ᵀ (= Tᵀ N, N symmetric) in N's place
    TN = view(N, 1:F, 1:Pt); permutedims!(TN, NT, (2, 1))
    A = view(B, 1:F, 1:F); mul!(A, TN, T)                      # Tᵀ N T, in B's corner (N T is no longer needed)
    bt = T' * b
    dA = diag(A)                                               # before the factorization overwrites it
    _, info = LAPACK.potrf!('U', A)
    return map(ends) do m
        m == 0 && return zeros(Pt)
        ((info == 0 || m < info) && _relpivot(A, dA, m) > SINGULAR_TOL) || return nothing
        U = UpperTriangular(view(A, 1:m, 1:m))
        T[:, 1:m] * (U \ (U' \ bt[1:m]))
    end
end

"""
Each image's order and the common order, by held-out stars (docs: "The solve").  For each candidate order k, every
group is solved with each fold left out, each image at k or the highest it can be solved for without that fold, the
common part at order 0; every image is scored on its own held-out detections, each one's χ² against its star's other
detections capped at clip², and takes the lowest order within one standard error of its best (`pick_order`, the
image's 8 x 8 blocks the units).  Then each detector's common order, from 0 to its cap `kcmax[d]` (and to the highest
order an image took): every detector at each candidate in turn, solved the same way and scored on the held-out reference
stars against their detections, and each detector picks from the scores of the reference stars its images detect.  The folds are taken one
at a time, each group's system less the fold's stars solved for every candidate from one factorization
(`_nested_solve!`); the held-out stars are scored with the solve's maps and its populations' means.  `normals`, each
group's normal equations over all its stars at the base fit, when the base fit kept them.
"""
function choose_orders(R, sets, base, o, kcmax; fixed_order = nothing, normals = nothing, warn! = msg -> nothing)
    ne = length(R.names); K = R.K; nt = R.nt; to = term_orders(K)
    W, Wg = _weights(R, base.floors, base.kg, base.vg)
    caps = base.ks                                      # the orders the base fit's stars, after its clipping, can fix
    gimg = zeros(Int, ne); for (g, E) in enumerate(sets.groups), e in E; gimg[e] = g; end
    # per fold, what the held-out systems can fix: the own orders' keep the fold's reference stars, the common order's don't
    fcaps(refs) = [min.(fixable_orders(R, fill(K, ne), base.active, base.gactive, gimg; drop = s -> R.sfold[s] == f && (refs || R.ref[s] == 0)), caps) for f in 0:(FOLDS - 1)]
    ocaps = fcaps(false); ccaps = fcaps(true)
    Ns = normals === nothing ? [normal_equations(R, E, W, Wg, base.active, base.gactive, sets.stars[k], k; sparse = sets.sparse[k]) for (k, E) in enumerate(sets.groups)] : normals
    prior = R.pstate
    # one pass: per fold, per group, the system less the fold's stars (with `refs`, its reference stars too) in a buffer,
    # solved for the candidates the basis `blocks(f, E)` nests; per candidate the folds' increments and means
    # (a sparse group solves each candidate's orders, `orders(f, E)`, on its own: a prefix of a fill-reducing
    # factorization is no candidate's), and whether each candidate solved in each group (`ok[c, k]`; one that didn't
    # leaves that group's increments and means zero)
    function pass(ncand, blocks, orders, refs)
        Θc = [[zeros(2nt, ne) for _ in 1:FOLDS] for _ in 1:ncand]
        ξc = [[[zeros(length(Ns[k][2]) - 2nt * length(E)) for (k, E) in enumerate(sets.groups)] for _ in 1:FOLDS] for _ in 1:ncand]
        ok = trues(ncand, length(sets.groups))
        for (k, E) in enumerate(sets.groups)
            Pt = length(Ns[k][2]); P = 2nt * length(E); sp = sets.sparse[k]
            Nbuf = sp ? nothing : Matrix{Float64}(undef, Pt, Pt); B = sp ? nothing : Matrix{Float64}(undef, Pt, Pt)
            for f in 0:(FOLDS - 1)
                stars = filter(s -> R.sfold[s] == f && (refs || R.ref[s] == 0), sets.stars[k])
                Nf, bf = normal_equations(R, E, W, Wg, base.active, base.gactive, stars, k; out = Nbuf, sparse = sp)
                sols = if sp
                    Nf = Ns[k][1] - Nf; bf = Ns[k][2] - bf
                    [(sol = solve_group(Nf, bf, nt, kso, kco; det = R.det[E]); sol === nothing ? nothing : vcat(vec(sol.Θ), sol.ξ)) for (kso, kco) in orders(f, E)]
                else
                    Nf .= Ns[k][1] .- Nf; bf .= Ns[k][2] .- bf
                    _nested_solve!(Nf, bf, _nested_basis(Pt, P, blocks(f, E))..., B)
                end
                for (c, θ) in enumerate(sols)
                    θ === nothing && (ok[c, k] = false; continue)
                    Θc[c][f + 1][:, E] = reshape(θ[1:P], 2nt, length(E)); ξc[c][f + 1][k] = θ[(P + 1):Pt]
                end
            end
        end
        return ok, Θc, ξc
    end
    # the held-out positions and statistics of candidate c: each star with its fold's maps and populations' means
    function heldout(Θf, ξf)
        u = Vector{V2}(undef, length(R.img))
        Threads.@threads for i in eachindex(R.img)
            s = R.star[i]; u[i] = s == 0 ? V2(NaN, NaN) : R.v[i] + R.J[i] * _inc(R, Θf[R.sfold[s] + 1], i)
        end
        m0 = R.m
        if prior !== nothing
            mf = [_with_means(R, prior, ξf[f + 1]).m for f in 0:(FOLDS - 1)]
            R.m = [mf[R.sfold[s] + 1][s] for s in eachindex(R.members)]
        end
        st = member_stats(R, u, W, Wg, base.active, base.gactive; all = false)
        R.m = m0
        return st
    end
    cdet = constraining(R, base.active, base.gactive)
    clip2 = o.clip^2
    if fixed_order === nothing
        own_blocks(f, E) = _own_blocks(nt, K, ocaps[f + 1][E], R.det[E])
        own_orders(f, E) = [(min.(k, ocaps[f + 1][E]), 0) for k in 0:K]       # the same solutions, as solve_group's orders
        okg, Θc, ξc = pass(K + 1, own_blocks, own_orders, false)
        ok = vec(all(okg; dims = 2))
        L = [fill(NaN, length(cdet[e]), K + 1) for e in 1:ne]; cand = copy(ok)
        for k in 0:K
            ok[k + 1] || continue
            st = heldout(Θc[k + 1], ξc[k + 1])
            for e in 1:ne, (q, i) in enumerate(cdet[e])
                # a reference star stays in every held-out solve, so its detections are not scored
                (isnan(st.r_int[i][1]) || R.ref[R.star[i]] > 0) && continue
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
            caps[e] < 0 && continue                     # nothing ties it to the reference: warned of after the final fit
            warn!("image $(R.names[e]): no order could be scored on its held-out detections: its own order 0, not chosen by held-out stars")
        end
        ks = [R.excluded[e] ? 0 : min(something(picks[e].order, 0), caps[e]) for e in 1:ne]
    else
        picks = [(; loss = fill(NaN, K + 1), se = fill(NaN, K + 1), order = fixed_order) for _ in 1:ne]
        ks = [R.excluded[e] ? 0 : fixed_order for e in 1:ne]; how = [R.excluded[e] ? :excluded : :fixed for e in 1:ne]
    end
    # the common orders, scored on the reference: every term's contrasts between each detector's images that have it
    # (each at its own order, or the highest it can be solved for without the fold), then candidate kc adds the order-kc
    # common coefficients of the detectors whose cap reaches it
    nd = length(R.detectors)
    kcs = 0:min(maximum(kcmax), maximum(ks[.!R.excluded]; init = 0)); kcap = min.(kcmax, last(kcs))
    rs = [s for s in eachindex(R.members) if R.ref[s] > 0 && base.gactive[s]]
    Lc = fill(NaN, length(rs), length(kcs)); candc = trues(length(kcs))
    if length(kcs) > 1
        common_blocks(f, E) = _common_blocks(nt, K, [min(ks[e], ccaps[f + 1][e]) for e in E], kcs, R.det[E], kcap)
        common_orders(f, E) = [([min(ks[e], ccaps[f + 1][e]) for e in E], min.(kc, kcap)) for kc in kcs]
        okc, Θc, ξc = pass(length(kcs), common_blocks, common_orders, true)
        candc .= vec(any(okc; dims = 2))
        for (c, kc) in enumerate(kcs)
            candc[c] || continue
            st = heldout(Θc[c], ξc[c])
            for (q, s) in enumerate(rs)
                isnan(st.r_g[s][1]) && continue
                Lc[q, c] = min(chi2(st.r_g[s], _ref_cov(R, R.ref[s], base.kg, base.vg) + st.V_g[s]), clip2)
            end
        end
        # each detector from the reference stars its images detect (a star on two detectors counts for both), among the
        # candidates up to its cap
        seen = [falses(nd) for _ in rs]
        for (q, s) in enumerate(rs), i in R.members[s]; base.active[i] && (seen[q][R.det[R.img[i]]] = true); end
        # (a candidate counts for a detector when it solved in every group the detector's images are in: a group that failed
        # doesn't veto the others' detectors)
        pcs = map(1:nd) do d
            gd = unique(gimg[e] for e in 1:ne if R.det[e] == d && gimg[e] > 0)
            cd = [all(view(okc, c, gd)) for c in eachindex(kcs)] .& (kcs .<= kcap[d])
            rows = findall(q -> seen[q][d] && all(isfinite, view(Lc, q, findall(cd))), axes(Lc, 1))
            isempty(rows) ? (; loss = fill(NaN, length(kcs)), se = fill(NaN, length(kcs)), order = 0) : pick_order(Lc[rows, :], cd, R.sblock[rs[rows]])
        end
        kc = [kcs[something(pcs[d].order, 0) + 1] for d in 1:nd]
    else
        pcs = fill((; loss = [NaN], se = [NaN], order = 0), nd); kc = fill(first(kcs), nd)
    end
    return (; ks, kc, picks, how, common = [(; orders = collect(kcs), loss = pcs[d].loss, se = pcs[d].se) for d in 1:nd])
end

# ------------------------------------------------------------------------------------------------------- the entry point

# Each of an image's reference-matched detections `ds` carried to the reference's place: `ge` the reference at the image's
# epoch and observer, `gb` without motions' at its epoch from the barycenter (else the stars' place `G` at the reference's
# time).
function _carry!(R::Registration{D}, ds, ge, gb, G) where {D}
    for (q, i) in enumerate(ds)
        here = V2(world_to_grid(R.frame, ge.ra[q], ge.dec[q])...)
        R.corr[i] = here - (D == 4 ? V2(world_to_grid(R.frame, gb.ra[q], gb.dec[q])...) : G[R.ref[R.star[i]]])
        R.v[i] -= R.corr[i]
    end
end

# The 8 x 8 block of the detector (ny x nx) the position (y, x), 1-based, falls in, numbered from 0.
_block(y, x, ny, nx) = clamp(floor(Int, (y - 0.5) / ny * BLOCKS), 0, BLOCKS - 1) * BLOCKS + clamp(floor(Int, (x - 0.5) / nx * BLOCKS), 0, BLOCKS - 1)

"""
    capped_stars(R, cap; seed = 0) -> keep

The stars a registration keeps with at most `cap` detections per image (about: an image's stars shared with an image
under the cap are kept).  Every star of an image with `cap` stars or fewer is kept, so a sparse image keeps all its
links; the rest are taken in a fixed pseudo-random order (`seed` chooses another) interleaved over blocks of the sky
(`R.sblock`), so that sparse areas come early, each kept while every image it falls in has fewer than `cap` kept.
Neither brightness nor the reference's match plays a part: the kept stars have the whole sample's mix (the brightest,
and the reference's stars, which are bright, carry brightness-dependent centroid offsets), and a star is kept or
dropped in every image that sees it, so the images' overlaps stay.
"""
function capped_stars(R, cap; seed::Integer = 0)
    ns = length(R.members); key = [_mix(UInt64(s) + UInt64(seed) << 32) for s in 1:ns]
    rank = zeros(Int, ns); seen = Dict{Int, Int}()
    for s in sortperm(key); rank[s] = (seen[R.sblock[s]] = get(seen, R.sblock[s], 0) + 1); end
    nstars = zeros(Int, length(R.names)); for m in R.members, i in m; nstars[R.img[i]] += 1; end
    sparse = [any(i -> nstars[R.img[i]] <= cap, R.members[s]) for s in 1:ns]
    nkept = zeros(Int, length(R.names)); keep = falses(ns)
    for s in sort(1:ns; by = s -> (sparse[s] ? 0 : 1, rank[s], key[s]))
        (sparse[s] || all(i -> nkept[R.img[i]] < cap, R.members[s])) || continue
        keep[s] = true
        for i in R.members[s]; nkept[R.img[i]] += 1; end
    end
    return keep
end
# A fixed integer mix (splitmix64's), for an order that is the same on every machine and Julia version.
_mix(x::UInt64) = (x += 0x9e3779b97f4a7c15; x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9; x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb; x ⊻ (x >> 31))

# Only the stars `keep` and their detections (a detection in no star takes part in nothing): every per-detection array
# subset, in order, and the stars renumbered.
function _compact!(R, keep)
    newstar = cumsum(keep) .* keep
    dk = [i for i in eachindex(R.img) if R.star[i] > 0 && keep[R.star[i]]]
    newi = zeros(Int, length(R.img)); newi[dk] = 1:length(dk)
    for f in (:img, :p, :C, :q, :P, :corr, :tau, :v, :J, :mag, :snr, :block, :star)
        setfield!(R, f, getfield(R, f)[dk])
    end
    R.star .= newstar[R.star]
    R.members = [newi[m] for m in R.members[keep]]; R.ref = R.ref[keep]; R.sfold = R.sfold[keep]; R.sblock = R.sblock[keep]
    return R
end

# One image's selected stars (`st`, from `select_stars`) appended to the detections' columns, with their position
# through the image's map (`m`, or none) and their block on the detector.
function _detections!(d, st, e, m, ny, nx, origin)
    for r in st.sel
        y, x = st.ys[r], st.xs[r]
        push!(d.img, e); push!(d.p, V2(y, x)); push!(d.C, M2(st.ye[r]^2, st.xyc[r], st.xyc[r], st.xe[r]^2))
        push!(d.P, m === nothing ? zero(V2) : V2(m(y + origin - 1, x + origin - 1)...))
        push!(d.mag, st.mag === nothing ? NaN : st.mag[r]); push!(d.snr, st.f[r] / st.fe[r])
        push!(d.block, _block(y, x, ny, nx))
    end
    return d
end

"""
    detector_key(image) -> String

An image's detector, as `register_images` gives each its own common part: its metadata's `instrument` and `detector`
joined by a slash (`"WFI/WFI07"`, `"WFC3/IR"`), whichever of them it has, or `"unknown"` with neither.
"""
function detector_key(im)
    parts = [String(x) for x in (get(im, :instrument, nothing), get(im, :detector, nothing)) if x !== nothing && !isempty(x)]
    return isempty(parts) ? "unknown" : join(parts, "/")
end

"""
    register_images(catalogs, images, gaia; maps = fill(nothing, length(images)),
                    options = AstrometryOptions(max_order = 5), register = RegisterOptions(),
                    reference = GaiaDR4Reference(), observer_fallback = :earth, preselected = false) -> (; maps, report)

The registration of many images' catalogs in one solve (docs/src/cli/register.md): each image's final astrometric map,
its map from the single-image fit (`maps[e]`, an [`AstrometricMap`](@ref) or `nothing`) plus an increment fitted here
with every star the images share and the reference `gaia` (Gaia DR3's or DR4's columns, as [`fit_image_astrometry`](@ref) takes
them, and `reference` its options).  `images[e]` is a loader's metadata (`name`, `band`, `ny`, `nx`, `pixel_origin`, `to_sky`, `epoch`, `observer`,
and optionally `instrument` and `detector`, which give each detector its own common part: [`detector_key`](@ref
CrowdPhot.Astrometry.detector_key)) and `catalogs[e]` its catalog (the columns `fit_image_astrometry` takes, and `mag_<band>`), in `pixel_origin`.

1. Each image's stars are cut by `options` (as the per-image fit cuts them; with `preselected`, each catalog holds only
   the rows [`select_stars`](@ref CrowdPhot.Astrometry.select_stars) keeps with these options, and they are not cut
   again), carried through its map and its file WCS onto a tangent plane over all the images, and linearized there,
   each detection with its own Jacobian.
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
covariance), and the `report`: the per-image table (`images`), the per-detection table (`matches`), the per-star table
(`stars`), with motions the populations (`populations`) and every star's probability of belonging to each
(`memberships`, `nothing` without motions), and what the record holds.
"""
function register_images(catalogs, images, gaia; maps = fill(nothing, length(images)), options::AstrometryOptions = AstrometryOptions(max_order = 5),
                         register::RegisterOptions = RegisterOptions(), reference::GaiaReference = GaiaDR4Reference(),
                         observer_fallback::Symbol = :earth, preselected::Bool = false)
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

    # epochs: a new one where consecutive exposures are more than epoch_gap days apart; with two or more, stars' motions
    epochs = Float64[im.epoch for im in images]; ord = sortperm(epochs)
    epoch_id = zeros(Int, ne); ep = 1
    for (q, e) in enumerate(ord)
        q > 1 && epochs[e] - epochs[ord[q - 1]] > ro.epoch_gap && (ep += 1)
        epoch_id[e] = ep
    end
    span = maximum(epochs) - minimum(epochs); t_mid = (maximum(epochs) + minimum(epochs)) / 2
    D = ro.proper_motions && maximum(epoch_id) >= 2 ? 4 : 2
    D == 2 && span > ro.epoch_gap && warn!("the exposures span $(round(span; digits = 1)) days, and stars' motions are not fitted: each star has one position " *
                                           "in the solve, so stars that moved, other than those matched to the reference, are clipped or absorbed by the floors")
    # the rest with D known to the compiler (the stars' blocks, R's type, follow from it)
    return _register_images(Val(D), catalogs, images, gaia, maps, o, ro, reference, observer_fallback, names, excluded, warnings, fixed_order, K, nt, kcmax,
                            epochs, epoch_id, t_mid, preselected)
end

function _register_images(::Val{D}, catalogs, images, gaia, maps, o, ro, reference, observer_fallback, names, excluded, warnings, fixed_order, K, nt,
                          kcmax, epochs, epoch_id, t_mid, preselected) where {D}
    warn!(msg) = (push!(warnings, msg); @warn msg; nothing)
    ne = length(images)
    # 1. the detections (each image's size and origin as plain vectors: the images' metadata may be of different types)
    nys = Int[Int(im.ny) for im in images]; nxs = Int[Int(im.nx) for im in images]; origins = Int[Int(im.pixel_origin) for im in images]
    frame = TanGrid([ImageFootprint((Int(im.ny), Int(im.nx)), im.to_sky; band = im.band, name = im.name) for im in images])
    mfs = map_frame.(nys, nxs, origins)
    for (e, m) in enumerate(maps)
        m === nothing && continue
        (isapprox(m.y0, mfs[e].y0) && isapprox(m.x0, mfs[e].x0) && isapprox(m.h, mfs[e].h) && m.pixel_origin == images[e].pixel_origin) ||
            throw(ArgumentError("image $(names[e]): its map's center and scale are not those of the image's size, as the per-image fit makes them"))
    end
    dets = (; img = Int32[], p = V2[], C = M2[], P = V2[], mag = Float64[], snr = Float64[], block = Int32[])
    for e in 1:ne
        st = select_stars(catalogs[e], String(images[e].band), o, origins[e]; cut = !preselected)
        _detections!(dets, st, e, maps[e], nys[e], nxs[e], origins[e])          # a function barrier: the catalog's own types
    end
    (; img, p, C, P, mag, snr, block) = dets
    n = length(img)
    q = [(mf = mfs[img[i]]; o_ = origins[img[i]] - 1; V2((p[i][1] + o_ - mf.y0) / mf.h, (p[i][2] + o_ - mf.x0) / mf.h)) for i in 1:n]
    dkeys = [detector_key(im) for im in images]; detectors = unique(dkeys)
    R = Registration{D, D * D}(names, [String(im.band) for im in images], detectors, [findfirst(==(k), detectors) for k in dkeys], nys, nxs, origins, Any[im.to_sky for im in images], epochs, epoch_id, Vector{Union{Nothing, AstrometricMap}}(maps),
                     excluded, frame, K, nt, img, p, C, q, P, fill(zero(V2), n), D == 4 ? [(epochs[img[i]] - t_mid) / 365.25 for i in 1:n] : zeros(n),
                     Vector{V2}(undef, n), Vector{M2}(undef, n), mag, snr, block, zeros(Int32, n), Vector{Int}[], Int[], Int[], Int[],
                     SVector{D, Float64}[], SMatrix{D, D, Float64, D * D}[], SMatrix{D, D, Float64, D * D}[], SVector{D, Float64}[], Int64[],
                     zeros(2nt, ne), 0, nothing, nothing, Int[])
    Θ0 = zeros(2nt, ne)
    _linearize!(R, Θ0)

    # 2. the reference at the middle of the epochs, seen from the barycenter, on the frame
    check_reference_columns(reference, gaia)
    gm = Sky.gaia_at_epoch(gaia, gaia_years(t_mid, reference.epoch), zeros(3))
    ra0 = Float64.(gaia.ra); dec0 = Float64.(gaia.dec)
    near = [isfinite(ra0[i]) && isfinite(dec0[i]) && dot(Sky.sky_vector(ra0[i], dec0[i]), Sky.sky_vector(frame.ra0, frame.dec0)) > cosd(10) for i in eachindex(ra0)]
    U0 = fill(NaN, 2, length(ra0))
    for i in findall(near); U0[:, i] .= world_to_grid(frame, ra0[i], dec0[i]); end
    lonely = .!crowded(U0, reference.isolation / frame.scale, (i, j) -> true)
    gi = Int[]; G = V2[]; gD = SVector{D, Float64}[]; CgD = SMatrix{D, D, Float64, D * D}[]
    dt0 = gaia_years(t_mid, reference.epoch)
    for i in eachindex(ra0)
        (near[i] && lonely[i] && isfinite(gm.ra[i]) && all(isfinite, gm.cov[i]) && reference_cut(reference, gaia, i)) || continue
        u, v = world_to_grid(frame, gm.ra[i], gm.dec[i])
        Js = inv(3.6e6 * Joint._sky_jacobian(frame, u, v))            # frame px per mas
        push!(gi, i); push!(G, V2(u, v))
        if D == 2
            push!(gD, SVector{2, Float64}(u, v)); push!(CgD, Js * gm.cov[i] * Js')
        else
            # Gaia's position at the reference's time (from the barycenter: no parallax) and its proper motion, with their
            # covariance carried from the catalog's epoch linearly (mas, mas/yr), on the frame (px, px/yr)
            C5 = _gaia_cov5(gaia, i)
            T = SMatrix{4, 5, Float64, 20}(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, dt0, 0, 1, 0, 0, dt0, 0, 1)
            B = SMatrix{4, 4, Float64, 16}(Js[1, 1], Js[2, 1], 0, 0, Js[1, 2], Js[2, 2], 0, 0, 0, 0, Js[1, 1], Js[2, 1], 0, 0, Js[1, 2], Js[2, 2])
            μ = Js * V2(gaia.pmra[i], gaia.pmdec[i])
            push!(gD, SVector{4, Float64}(u, v, μ[1], μ[2])); push!(CgD, B * (T * C5 * T') * B')
        end
    end
    R.g = gD; R.Cg = CgD; R.source_id = Int64.(gaia.source_id[gi])

    # 3. images without a map: shifted onto those aligned (with a map, or shifted already), else onto the reference
    coarse = fill(V2(NaN, NaN), ne)
    rc = o.coarse_rad / frame.scale; rm = o.reference_match_rad / frame.scale
    let                                                            # its per-detection arrays die with the block
        u0 = [R.v[i] for i in 1:n]                                         # the positions at Θ0 (no corrections yet)
        dimg = _by_image(R)
        cols(idx) = isempty(idx) ? zeros(2, 0) : reduce(hcat, u0[idx]); pts(e) = cols(dimg[e])
        todo = [e for e in 1:ne if maps[e] === nothing]
        # the aligned images' positions, grown as images are aligned (the coarse offset doesn't depend on their order)
        ia = [dimg[e] for e in 1:ne if maps[e] !== nothing]
        A = isempty(todo) || isempty(ia) ? zeros(2, 0) : cols(reduce(vcat, ia))
        while !isempty(todo)
            progress = false
            for e in copy(todo)
                S = pts(e); s0, npairs = _coarse_offset(S, A, rc, rm)
                npairs == 0 && continue
                Jc = _plane_jac(R, e, (R.ny[e] + 1) / 2, (R.nx[e] + 1) / 2)
                coarse[e] = Jc \ (-s0); Θ0[1, e] = coarse[e][1]; Θ0[nt + 1, e] = coarse[e][2]
                for i in dimg[e]; u0[i] = R.v[i] + R.J[i] * coarse[e]; end      # where it now puts its stars
                A = hcat(A, pts(e)); filter!(!=(e), todo); progress = true
            end
            progress && continue
            for e in todo                                                   # no overlap with any aligned image: the reference
                S = pts(e); s0 = isempty(G) ? zero(V2) : coarse_offset(S, reduce(hcat, G), rc, rm)
                Jc = _plane_jac(R, e, (R.ny[e] + 1) / 2, (R.nx[e] + 1) / 2)
                coarse[e] = Jc \ (-s0); Θ0[1, e] = coarse[e][1]; Θ0[nt + 1, e] = coarse[e][2]
            end
            break
        end
    end
    any(e -> maps[e] === nothing, 1:ne) && _linearize!(R, Θ0)

    # 4. cross-identification on the frame, then the reference matched to each star's mean
    let                                                            # its per-detection arrays die with the block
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
    end
    # the stars kept (all, or with max_stars_per_image those `capped_stars` chooses), and only their detections
    instars() = (c = zeros(Int, ne); for i in eachindex(R.img); R.star[i] > 0 && (c[R.img[i]] += 1); end; c)
    before = instars()
    _compact!(R, ro.max_stars_per_image === nothing ? trues(length(R.members)) : capped_stars(R, ro.max_stars_per_image))
    capped = count(instars() .< before)                  # the images that lost stars to the cap

    # each matched detection carried to the reference's place (its star's parallax), and without motions to its time
    byimg = _by_image(R)
    for e in 1:ne
        ds = [i for i in byimg[e] if R.star[i] > 0 && R.ref[R.star[i]] > 0]
        isempty(ds) && continue
        rows = gi[[R.ref[R.star[i]] for i in ds]]
        sub = NamedTuple{Tuple(_GAIA_ASTROMETRY)}(Tuple(getproperty(gaia, c)[rows] for c in _GAIA_ASTROMETRY))
        obs = observer_position(epochs[e], images[e].observer; fallback = observer_fallback, image = names[e])
        ge = Sky.gaia_at_epoch(sub, gaia_years(epochs[e], reference.epoch), obs)
        # with motions, only the parallax: the same time from the barycenter
        gb = D == 4 ? Sky.gaia_at_epoch(sub, gaia_years(epochs[e], reference.epoch), zeros(3)) : nothing
        _carry!(R, ds, ge, gb, G)
    end

    # 5. the groups, each anchored
    active0 = [!excluded[R.img[i]] && R.star[i] > 0 for i in eachindex(R.img)]
    sets = image_groups(R, .!excluded, active0, trues(length(R.members)))
    sets = merge(sets, (; active0, sparse = [_sparse_group(R, E, sets.stars[k], ro.solver) for (k, E) in enumerate(sets.groups)]))
    # the stars' first priors: without motions none; with them, each group's two populations from its reference stars'
    # motions (Gaia's), every star's probabilities their shares
    ns = length(R.members)
    R.Λ = fill(zero(SMatrix{D, D, Float64, D * D}), ns); R.m = fill(zero(SVector{D, Float64}), ns)
    R.sgroup = zeros(Int, ns); for (k, ss) in enumerate(sets.stars), s in ss; R.sgroup[s] = k; end
    D == 4 && (R.prior0 = first_motion_prior(R, sets); set_prior!(R, R.prior0))
    unanchored = [E for (E, a) in zip(sets.groups, sets.anchored) if !a]
    if !isempty(unanchored)
        throw(ArgumentError("$(sum(length, unanchored)) image$(sum(length, unanchored) == 1 ? "" : "s") can't be tied to the reference: " *
                            join(("{" * join(names[E], ", ") * "}" for E in unanchored), " and ") *
                            " share stars only with each other, and none of their stars matches the reference.  Leave them out of the run, or let " *
                            "more of their stars match it (a lower snr_min, a fainter g_max)"))
    end
    # the orders each image can be solved for, and the few-star images (their floors held at their band's median)
    cdet = constraining(R, active0, trues(length(R.members)))
    caps = [excluded[e] ? 0 : solvable_order(R, cdet[e], K) for e in 1:ne]
    for e in 1:ne
        excluded[e] && continue
        caps[e] < 0 && throw(ArgumentError("image $(names[e]): none of its stars is shared with another image or matched to the reference, so it can't be registered"))
        fixed_order === nothing || caps[e] >= fixed_order ||
            throw(ArgumentError("image $(names[e]): an order-$fixed_order increment can't be solved for from its $(length(cdet[e])) stars"))
        length(cdet[e]) < FEW_STARS && warn!("image $(names[e]): its increment rests on $(length(cdet[e])) stars (fewer than $FEW_STARS): its floor is held at its band's median")
        fixed_order === nothing || length(cdet[e]) >= FEW_STARS * nterms(fixed_order) ||
            warn!("image $(names[e]): order $fixed_order rests on $(length(cdet[e])) stars, fewer than $FEW_STARS per coefficient ($(nterms(fixed_order)) per axis)")
    end
    held = [excluded[e] || length(cdet[e]) < FEW_STARS for e in 1:ne]

    # each detector's common part rests on the reference stars its images detect: at most the order they can fix (as many
    # as its terms) in each group the detector is in
    nd = length(R.detectors); kcmaxd = fill(kcmax, nd)
    for d in 1:nd
        nref = [count(s -> R.ref[s] > 0 && any(i -> active0[i] && R.det[R.img[i]] == d, R.members[s]), ss) for (k, ss) in enumerate(sets.stars) if any(e -> R.det[e] == d, sets.groups[k])]
        isempty(nref) && continue                              # only excluded images
        n = minimum(nref); kcmaxd[d] = maximum(filter(k -> nterms(k) <= n, 0:kcmax); init = 0)
        who = nd == 1 ? "the images" : "detector $(R.detectors[d])'s images"
        if n < FEW_STARS
            warn!("$who' common part rests on $n reference star$(n == 1 ? "" : "s") (fewer than $FEW_STARS)$(length(nref) > 1 ? " in a group" : ""): its common order is at most $(kcmaxd[d])")
        elseif kcmaxd[d] < kcmax
            warn!("$who' common order is at most $(kcmaxd[d]): $(length(nref) > 1 ? "in a group " : "")they detect only $n reference stars, too few for a higher one")
        end
    end
    # 6. the base fit, the orders, the final fit
    ks0 = fixed_order === nothing ? caps : [excluded[e] ? 0 : fixed_order for e in 1:ne]
    base = registration_fit(R, sets, ks0, kcmaxd, o, ro, held; keep_normals = true, warn!)
    if base === nothing
        nr = count(>(0), R.ref)
        throw(ArgumentError(nr < FEW_STARS ? "the registration is singular: its frame rests on $nr reference star$(nr == 1 ? "" : "s"), too few to fix it (a lower snr_min, a fainter g_max or a smaller isolation finds more)" :
                                             "the registration is singular at the images' highest orders: too few stars or reference matches"))
    end
    ch = choose_orders(R, sets, base, o, kcmaxd; fixed_order, normals = base.normals, warn!)
    # the final fit: its first solve from the base fit's normal equations (the same weights; they hold every order)
    fit = (ch.ks == ks0 && ch.kc == kcmaxd) ? registration_fit(R, sets, ch.ks, ch.kc, o, ro, held; fixed = base, cov = true, normals = base.normals) :
          registration_fit(R, sets, ch.ks, ch.kc, o, ro, held; start = base, cov = true, normals = base.normals, warn!)
    nsolves_base = base.solves; base = nothing           # its per-detection state isn't needed any more
    fit === nothing && throw(ArgumentError("the registration is singular at the chosen orders"))
    # images whose stars clipping left unable to fix their order: each solve took them lower (`fixable_orders`)
    for e in findall(<(0), fit.ks)
        excluded[e] && continue
        warn!("image $(names[e]): after clipping, none of its stars ties it to the reference, directly or through other images, so its own stars " *
              "don't measure its increment, and it takes the group's common part alone, on top of " *
              (maps[e] === nothing ? "its file WCS: it has no map from photometry image, so it is not registered. Leave it out of the run ([images].list), or loosen the star cuts" :
                                     "its map from photometry image"))
    end
    low = fixed_order === nothing ? Int[] : [e for e in 1:ne if !excluded[e] && 0 <= fit.ks[e] < fixed_order]
    isempty(low) || warn!("order $fixed_order is fixed, but clipping left $(length(low)) image$(length(low) == 1 ? "" : "s") too few stars for it, solved at lower orders: " *
                          join(("$(names[e]) ($(fit.ks[e]))" for e in low[1:min(end, 10)]), ", ") * (length(low) > 10 ? ", ..." : ""))

    # 7. the excluded images, each against its stars' positions from the solve and the reference
    W, Wg = _weights(R, fit.floors, fit.kg, fit.vg)
    st = any(excluded) ? member_stats(R, fit.u, W, Wg, fit.active, fit.gactive; int = false, all = false) : nothing
    Θ = copy(fit.Θ); kfin = [excluded[e] ? 0 : max(fit.ks[e], fit.kc[R.det[e]]) for e in 1:ne]; Σex = Dict{Int, Matrix{Float64}}(); exfit = Dict{Int, Any}()
    for e in findall(excluded)
        r = fit_excluded(R, e, st, o; warn!)
        Θ[:, e] = r.Θ; kfin[e] = r.k; Σex[e] = r.Σ; exfit[e] = r
    end
    st = nothing; fit = merge(fit, (; u = nothing))     # their per-detection arrays aren't needed by the diagnostics
    # 8. the diagnostics and the maps
    out = diagnostics(R, sets, fit, Θ, kfin, Σex, exfit, ro, o, W, Wg, epoch_id)
    for (b, ph) in sort!(collect(out.phase); by = first)
        ph.terms > 0 && max(ph.rms_y, ph.rms_x) > PHASE_CHECK_MPX &&
            warn!("band $b: its positions are still biased with sub-pixel phase, rms $(round(ph.rms_y; digits = 1)) x $(round(ph.rms_x; digits = 1)) mpx (y x), " *
                  "p = $(round(ph.p; sigdigits = 2)) (images.parquet's phase_rms_y, phase_rms_x per image; docs: \"The pixel-phase check\")")
    end
    im = out.images
    biased = [e for e in 1:ne if im.phase_p[e] < o.phase_p && max(im.phase_rms_y[e], im.phase_rms_x[e]) > PHASE_CHECK_MPX]
    isempty(biased) || warn!("$(length(biased)) image$(length(biased) == 1 ? "'s" : "s'") positions are still biased with sub-pixel phase by more than " *
                             "$PHASE_CHECK_MPX mpx rms: " * join(("$(R.names[e]) ($(round(im.phase_rms_y[e]; digits = 1)) x $(round(im.phase_rms_x[e]; digits = 1)) mpx)"
                                                                 for e in biased[1:min(end, 10)]), ", ") * (length(biased) > 10 ? ", ..." : "") *
                             " (docs: \"The pixel-phase check\")")
    final = map(1:ne) do e
        k = kfin[e]; Σe = excluded[e] ? Σex[e] : out.Σblock[e]
        combined_map(maps[e], mfs[e], R.origin[e], k, Θ[1:nterms(k), e], Θ[nt .+ (1:nterms(k)), e], Σe, nt)
    end
    # each group's number of populations and the BIC of each number tried (the populations are out.populations)
    motions = fit.prior === nothing ? nothing : [(; populations = length(c.shares), bic = c.bic, stars_measured = c.n) for c in fit.prior.comps]
    report = (; images = out.images, matches = out.matches, stars = out.stars, populations = out.populations, memberships = out.memberships,
              proper_motions = D == 4, motions, epoch_gap = ro.epoch_gap, plane = (; ra0 = frame.ra0, dec0 = frame.dec0, scale = frame.scale),
              reference_time = t_mid, reference_scale = fit.kg, error_model = fit.error_model, reference_floor = sqrt(fit.vg) * frame.scale * 1000,   # mas
              orders = kfin, own_orders = [excluded[e] ? kfin[e] : fit.ks[e] for e in 1:ne], order_choice = [excluded[e] ? exfit[e].how : ch.how[e] for e in 1:ne],
              cv = [ch.picks[e].loss for e in 1:ne], cv_se = [ch.picks[e].se for e in 1:ne], common_order = Dict(R.detectors[d] => ch.kc[d] for d in eachindex(R.detectors)),
              common_cv = Dict(R.detectors[d] => ch.common[d] for d in eachindex(R.detectors)),
              coarse = [isnan(c[1]) ? nothing : (c[1], c[2]) for c in coarse],
              epochs = [(; epoch = k, first = minimum(epochs[epoch_id .== k]), last = maximum(epochs[epoch_id .== k]), images = count(==(k), epoch_id)) for k in 1:maximum(epoch_id)],
              solves = (; base = nsolves_base, final = fit.solves), relinearizations = R.relinearizations, linearization_error = fit.lin_error,
              n_stars = length(R.members), n_reference = length(G), capped, n_reference_matched = count(>(0), R.ref), check_notes = out.notes, phase = out.phase, warnings)
    return (; maps = final, report)
end

# The covariance of Gaia source i's five astrometric parameters (ra, dec, parallax, pmra, pmdec: mas and mas/yr; ra as
# α*, as Gaia's ra_error), from its errors and correlations.
function _gaia_cov5(gaia, i)
    p = (:ra, :dec, :parallax, :pmra, :pmdec)
    σ = [Float64(getproperty(gaia, Symbol(c, :_error))[i]) for c in p]
    C = MMatrix{5, 5, Float64, 25}(undef)
    for a in 1:5, b in 1:5
        C[a, b] = a == b ? σ[a]^2 : σ[a] * σ[b] * Float64(getproperty(gaia, Symbol(p[min(a, b)], :_, p[max(a, b)], :_corr))[i])
    end
    return SMatrix(C)
end

# The stars' first prior state: each group's populations from its reference stars' motions (Gaia's: `fit_populations`),
# or with fewer than 60 of them one population at their center and spread, at least 1 mas/yr wide; every star's
# probabilities the shares.
function first_motion_prior(R::Registration{4}, sets)
    wide = 1.0 / (1000 * R.frame.scale)                            # 1 mas/yr in frame px/yr
    comps = map(sets.stars) do stars
        rs = unique(R.ref[s] for s in stars if R.ref[s] > 0)
        y = [V2(R.g[r][3], R.g[r][4]) for r in rs]; V = [M2(R.Cg[r][3, 3], R.Cg[r][4, 3], R.Cg[r][3, 4], R.Cg[r][4, 4]) for r in rs]
        c = if length(y) >= 60
            fit_populations(y, V)
        else
            c0, Σ0 = isempty(y) ? (zero(V2), wide^2 * I2) : robust_spread(y, V; floor = wide)
            (; shares = [0.95], m = [c0], Σ = [Σ0], share_out = 0.05, mo = c0, Σo = 100 * maximum(diag(Σ0)) * I2, bic = Float64[])
        end
        _comp(c, length(y))
    end
    ns = length(R.members)
    Λ = fill(zero(SMatrix{4, 4, Float64, 16}), ns); m = fill(zero(SVector{4, Float64}), ns); r = [Float64[] for _ in 1:ns]
    for (k, stars) in enumerate(sets.stars), s in stars
        r[s] = [comps[k].shares; comps[k].share_out]; P, η = _mix_prior(comps[k], r[s]); Λ[s] = _embed(P); m[s] = _embed(P \ η)
    end
    return PriorState((Λ, m, comps, r, true))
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
    isempty(ds) && throw(ArgumentError("excluded image $(R.names[e]): none of its stars has a position from the solve or the reference, so it can't be " *
                                       "fitted or given a map; remove it from the run's images ([images].list) to leave it out of every stage"))
    local fo, r
    for pass in 1:3
        # the whole increment from the start, at the current linearization (Gauss-Newton), so that its order is the fit's
        Θb = copy(Θe); Θb[:, e] = Θ0e
        # each star where the solve puts it at this image's time
        d = [R.J[i] \ (_H(R, i) * st.x[R.star[i]] - (R.v[i] + R.J[i] * _inc(R, Θb, i))) for i in ds]
        Cgm = [(Ji = inv(R.J[i]); Ji * (_H(R, i) * st.Vx[R.star[i]] * _H(R, i)') * Ji') for i in ds]
        Cr = [R.C[i] for i in ds]
        Xd = [_basis(R, i)[j] for j in 1:nt, i in ds]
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
function subset_solve(R, inset, fit, W, Wg, solver)
    Θ = fill(NaN, 2R.nt, length(R.names)); why = String[]
    sets = image_groups(R, inset, fit.active, fit.gactive)
    for (k, E) in enumerate(sets.groups)
        if !sets.anchored[k]
            push!(why, "$(join(R.names[E], ", ")): no reference match"); continue
        end
        isempty(sets.stars[k]) && (push!(why, "$(join(R.names[E], ", ")): no stars"); continue)
        N, b = normal_equations(R, E, W, Wg, fit.active, fit.gactive, sets.stars[k], R.sgroup[first(sets.stars[k])]; sparse = _sparse_group(R, E, sets.stars[k], solver))
        sol = solve_group(N, b, R.nt, fit.ks[E], fit.kc; det = R.det[E])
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
        Σblock[e] = _covblock(fit.Σ[k], q, q, nt)
    end
    Bs = [_grid_basis(R, e) for e in 1:ne]
    # the increment at the detector's center (the constant term, the basis being 1 there), over the detector, and its errors
    inc = [(Θ[1, e], Θ[nt + 1, e]) for e in 1:ne]
    Σof(e) = R.excluded[e] ? Σex[e] : Σblock[e]
    inc_err = [(sqrt(Σof(e)[1, 1]), sqrt(Σof(e)[nt + 1, nt + 1])) for e in 1:ne]
    inc_rms = [(mpx * _rms(Bs[e] * Θ[1:nt, e]), mpx * _rms(Bs[e] * Θ[(nt + 1):end, e])) for e in 1:ne]
    # the statistical error of each map minus the mean of its detector's maps in its group, and of that mean: the mean of
    # those images' coefficients up to their common order (above it they sum to zero), evaluated through each image's own basis
    err_rel = fill((NaN, NaN), ne); err_common = fill((NaN, NaN), ne)
    for (k, E) in enumerate(sets.groups), d in unique(R.det[E])
        Ed = findall(e -> R.det[e] == d, E); pc = nterms(fit.kc[d])
        A = zeros(2pc, _covsize(fit.Σ[k]))                 # the mean coefficients, cy then cx, from the group's (not its population means)
        for q in Ed, a in 1:2, j in 1:pc
            A[(a - 1) * pc + j, (q - 1) * 2nt + (a - 1) * nt + j] = 1 / length(Ed)
        end
        SA = _covmul(fit.Σ[k], Matrix(A')); V = A * SA      # Cov(θ, mean) and the mean's covariance
        for q in Ed
            e = E[q]
            v = map(1:2) do a
                rows = (q - 1) * 2nt + (a - 1) * nt .+ (1:nt); ca = (a - 1) * pc .+ (1:pc); ra = (a - 1) * nt .+ (1:nt)
                Σaa = Σblock[e][ra, ra]; Saa = SA[rows, ca]; Vaa = V[ca, ca]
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
    st = member_stats(R, u, W, Wg, fit.active, fit.gactive; all = false)
    dint = [isnan(st.r_int[i][1]) ? V2(NaN, NaN) : R.J[i] \ st.r_int[i] for i in 1:n]
    dref = [R.star[i] > 0 && R.ref[R.star[i]] > 0 ? R.J[i] \ (u[i] - _H(R, i) * R.g[R.ref[R.star[i]]]) : V2(NaN, NaN) for i in 1:n]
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
            Θs, why = subset_solve(R, [labels[e] == l && !R.excluded[e] for e in 1:ne], fit, W, Wg, ro.solver)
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
    # photometric offsets: each detection's magnitude minus its star's mean in its band over the solve's images (itself
    # included, so that for a star in every image the offsets are the images' own offsets from the band's mean; a
    # leave-one-out mean would scale them by N/(N - 1)), for stars with two detections or more in the band, one at least
    # in the solve (a band with one image in the solve measures its excluded images against it).  Excluded images are
    # measured against those means and kept out of them, and out of the band's offset, the median over the solve's images:
    # an excluded image is often one that failed (an exposure whose guiding failed was 4 mag off), and one such in a band's
    # mean shifted every other image's offset, and so its flux scale, by 0.08 mag
    off = fill(NaN, n); kept = Float64[]
    for m in R.members, b in unique(R.bands[R.img[j]] for j in m)    # each band's mean once per star
        empty!(kept); na = 0
        for j in m
            (R.bands[R.img[j]] == b && isfinite(R.mag[j])) || continue
            na += 1; R.excluded[R.img[j]] || push!(kept, R.mag[j])
        end
        (na >= 2 && !isempty(kept)) || continue
        μ = mean(kept)
        for j in m; R.bands[R.img[j]] == b && isfinite(R.mag[j]) && (off[j] = R.mag[j] - μ); end
    end
    raw = [let v = [off[i] for i in byimg[e] if isfinite(off[i])]; isempty(v) ? NaN : median(v) end for e in 1:ne]
    bandmean = Dict(b => (v = filter(isfinite, raw[(R.bands .== b) .& .!R.excluded]); isempty(v) ? NaN : median(v)) for b in unique(R.bands))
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
    # the pixel-phase check (docs: register's "The pixel-phase check"): a bias with sub-pixel phase left in the detections'
    # offsets from their stars' other detections, independent of the reference. Each residual weighted by its detection's
    # covariance with its band's median floor, not its image's (a bias inflates its own image's floor, which would hide
    # it), and the covariance of the other detections' mean it is taken from (V_int, frame px², to image px). Per image,
    # its first harmonic (rms over phase and the test's p); per band (its images in the solve), the harmonics chosen by
    # the per-image correction's nested tests
    usable(i) = used[i] && all(isfinite, dint[i]) && all(isfinite, st.V_int[i])
    bfloor = Dict(b => median(floor_[[e for e in 1:ne if R.bands[e] == b]]) for b in unique(R.bands))
    pcov(i) = (Ji = inv(R.J[i]); R.C[i] + (bfloor[R.bands[R.img[i]]] / mpx)^2 * I2 + Ji * st.V_int[i] * Ji')
    phase_args(ii) = ([R.p[i][1] for i in ii], [R.p[i][2] for i in ii], dint[ii], [pcov(i) for i in ii])
    phase_img = fill((NaN, NaN), ne); phase_img_p = fill(NaN, ne)
    for e in 1:ne
        ii = filter(usable, byimg[e])
        length(ii) >= 4 * FEW_STARS || continue
        f = fit_phase_bias(phase_args(ii)...)
        f === nothing && continue
        phase_img[e] = mpx .* phase_rms(f.bias); phase_img_p[e] = f.p
    end
    phase = Dict{String, Any}()
    for b in sort!(unique(R.bands))
        ii = [i for e in 1:ne if R.bands[e] == b && !R.excluded[e] for i in byimg[e] if usable(i)]
        sel = select_phase_bias(phase_args(ii)...; max_terms = max(o.phase_terms, 1), p = o.phase_p, min_per_coefficient = FEW_STARS)
        sel.fit === nothing && continue
        f = sel.fit; ry, rx = phase_rms(f.bias)
        phase[b] = (; terms = sel.terms, cy = f.bias.cy, cx = f.bias.cx, rms_y = mpx * ry, rms_x = mpx * rx, chi2 = f.chi2, dof = f.dof, p = f.p,
                    steps = sel.steps, n = length(ii), floor = bfloor[b])
    end
    images = (; image = copy(R.names), band = copy(R.bands), detector = R.detectors[R.det], common_order = [fit.kc[R.det[e]] for e in 1:ne], n_det, n_ref, floor = floor_,
              rms_int_x = last.(rms_int), rms_int_y = first.(rms_int), rms_ref_x = last.(rms_ref), rms_ref_y = first.(rms_ref),
              inc_x = last.(inc), inc_y = first.(inc), inc_err_x = last.(inc_err), inc_err_y = first.(inc_err),
              inc_rms_x = last.(inc_rms), inc_rms_y = first.(inc_rms), err_rel_x = last.(err_rel), err_rel_y = first.(err_rel),
              err_common_x = last.(err_common), err_common_y = first.(err_common), band_x = last.(band), band_y = first.(band),
              excluded = copy(R.excluded), epoch = copy(epoch_id), epoch_x = last.(epoch), epoch_y = first.(epoch),
              dmag, dmag_err, dmag_bf, dmag_rms, dmag_rms_bright, n_bright, phase_rms_y = first.(phase_img), phase_rms_x = last.(phase_img), phase_p = phase_img_p)
    det = findall(i -> R.star[i] > 0, 1:n)
    matches = (; image = R.names[R.img[det]], band = R.bands[R.img[det]], star = Int.(R.star[det]),
               ref_id = [R.ref[R.star[i]] > 0 ? R.source_id[R.ref[R.star[i]]] : Int64(0) for i in det],
               used = used[det], ref_used = [R.ref[R.star[i]] > 0 && fit.gactive[R.star[i]] for i in det],
               x = [R.p[i][2] + R.origin[R.img[i]] - 1 for i in det], y = [R.p[i][1] + R.origin[R.img[i]] - 1 for i in det],
               mag = R.mag[det], snr = R.snr[det], dx_int = [dint[i][2] for i in det], dy_int = [dint[i][1] for i in det],
               sigma = [sqrt((R.C[i][1, 1] + R.C[i][2, 2]) / 2) for i in det],
               # with the image's fitted floor: the per-detection error the solve uses (the catalog's lacks it)
               sigma_total = [sqrt((R.C[i][1, 1] + R.C[i][2, 2]) / 2 + (floor_[R.img[i]] / mpx)^2) for i in det])
    tabs = star_tables(R, sets, fit, st, epoch_id, W, Wg, u)
    return (; images, matches, tabs.stars, tabs.populations, tabs.memberships, Σblock, notes, phase)
end

# A 2 x 2 block of a star's D x D matrix: the position's (a = 1) or the motion's (a = 3).
_blk(V, a) = M2(V[a, a], V[a + 1, a], V[a, a + 1], V[a + 1, a + 1])

# Mas per frame px at the frame position (row, col), for (α*, δ).
_mas_per_px(R, row, col) = 3.6e6 * Joint._sky_jacobian(R.frame, row, col)

# Each star's covariance with the maps' uncertainty added: its unknowns ẑ = S⁻¹ (Σ HᵀW (v + Aθ) + ...) move with the maps'
# coefficients θ by G = S⁻¹ M, M = Σᵢ HᵢᵀWᵢAᵢ over its active detections, so Var ẑ = S⁻¹ + G Σθ Gᵀ (S⁻¹ = `st.Vx`, Σθ the
# group's covariance).  M has rows only for the star's images (and the populations' means), so the stars are taken in
# chunks by their image sets (`_set_chunks`), each chunk against the rows of Σθ for its images: in a mosaic a few images
# out of many.  A chunk reaching half the group's images or more takes Σθ whole.
function star_covariances(R::Registration{D}, sets, fit, st, W) where {D}
    Vx = copy(st.Vx); nt = R.nt
    for (k, E) in enumerate(sets.groups)
        loc = zeros(Int, length(R.names)); for (q, e) in enumerate(E); loc[e] = q; end
        Σθ = fit.Σ[k]; Pt = _covsize(Σθ); P = 2nt * length(E); nx = Pt - P
        stars = [s for s in sets.stars[k] if isfinite(st.x[s][1])]
        isempty(stars) && continue
        Σθ isa SparseCov && (_star_covariances_sparse!(Vx, R, Σθ, stars, loc, fit, W); continue)
        ssets = [sort!(unique!([loc[R.img[i]] for i in R.members[s] if fit.active[i] && loc[R.img[i]] > 0])) for s in stars]
        order, bounds = _set_chunks(ssets)
        cmax = maximum(length, bounds); Yb = zeros(Pt, D * cmax); Zb = similar(Yb)
        mark = falses(length(E)); off = zeros(Int, length(E))
        for c in bounds
            fill!(mark, false); for q in c, j in ssets[order[q]]; mark[j] = true; end
            Ec = findall(mark); whole = 2length(Ec) >= length(E)
            for (m, j) in enumerate(Ec); off[j] = whole ? (j - 1) * 2nt : (m - 1) * 2nt; end
            rows = whole ? (1:Pt) : vcat([(j - 1) * 2nt + r for j in Ec for r in 1:2nt], P .+ (1:nx))
            nr = length(rows); xr = whole ? P : 2nt * length(Ec)          # the means' first row less one
            Σs = whole ? Σθ : Σθ[rows, rows]
            Y = view(Yb, 1:nr, 1:(D * length(c))); fill!(Y, 0.0)
            Threads.@threads for col in eachindex(c)
                s = stars[order[c[col]]]
                for i in R.members[s]
                    (fit.active[i] && loc[R.img[i]] > 0) || continue
                    G = R.J[i]' * W[i] * _H(R, i); o = off[loc[R.img[i]]]; X = _basis(R, i)    # 2 x D: Aᵢᵀ Wᵢ Hᵢ = Xᵢ ⊗ (Jᵢᵀ Wᵢ Hᵢ)
                    @inbounds for ax in 1:2, j in 1:nt, d in 1:D
                        Y[o + (ax - 1) * nt + j, (col - 1) * D + d] += X[j] * G[ax, d]
                    end
                end
                if nx > 0                                     # the star's prior on the populations' means: C's rows
                    Cs = _Cmat(R, s)
                    @inbounds for a in 1:nx, d in 1:D; Y[xr + a, (col - 1) * D + d] = Cs[d, a]; end
                end
            end
            Z = view(Zb, 1:nr, 1:(D * length(c))); mul!(Z, Σs, Y)
            for (col, q) in enumerate(c)
                s = stars[order[q]]; r = (col - 1) * D .+ (1:D)
                Q = SMatrix{D, D, Float64, D * D}(view(Y, :, r)' * view(Z, :, r))
                Vx[s] = Vx[s] + Vx[s] * Q * Vx[s]
            end
        end
    end
    return Vx
end

# star_covariances for a group whose covariance is sparse: each star's Q = Σ_{e,f} M_eᵀ Σ_ef M_f over its images (and the
# populations' means), from the blocks of the image pairs it is seen in, which share it (each pair once: Σ_fe = Σ_efᵀ).
# Per-thread buffers, so that a star allocates nothing: a mosaic has millions.
function _star_covariances_sparse!(Vx, R::Registration{D}, Σθ, stars, loc, fit, W) where {D}
    nt = R.nt; nx = Σθ.nx; w = 2nt
    mmax = maximum(s -> length(R.members[s]), stars; init = 1)
    parts = collect(Iterators.partition(stars, max(1, cld(length(stars), 4 * Threads.nthreads()))))
    Threads.@threads for part in parts
        imgs = Vector{Int}(undef, mmax); Y = zeros(w, D * mmax); T = zeros(w, D); Q = zeros(D, D); Yx = zeros(nx, D)
        for s in part
            m = 0; fill!(Y, 0.0)
            for i in R.members[s]
                (fit.active[i] && loc[R.img[i]] > 0) || continue
                q = loc[R.img[i]]; G = R.J[i]' * W[i] * _H(R, i); X = _basis(R, i)
                k = findfirst(==(q), view(imgs, 1:m)); k === nothing && (m += 1; imgs[m] = q; k = m)
                c0 = (k - 1) * D
                @inbounds for ax in 1:2, j in 1:nt, d in 1:D; Y[(ax - 1) * nt + j, c0 + d] += X[j] * G[ax, d]; end
            end
            fill!(Q, 0.0)
            for a in 1:m, b in a:m
                Ya = view(Y, :, (a - 1) * D .+ (1:D)); Yb = view(Y, :, (b - 1) * D .+ (1:D))
                qa, qb = imgs[a], imgs[b]
                # T = Σ_ab Y_b (Σ_ab = Σ_baᵀ when stored the other way), then Q += Y_aᵀ T and its transpose for a ≠ b: loops,
                # not BLAS, whose calls on blocks this small inside the threads cost more than the arithmetic
                Bk = qa <= qb ? Σθ.blocks[(qa, qb)] : Σθ.blocks[(qb, qa)]; tr_ = qa > qb
                @inbounds for d in 1:D, r in 1:w
                    acc = 0.0
                    if tr_
                        for c in 1:w; acc += Bk[c, r] * Yb[c, d]; end
                    else
                        for c in 1:w; acc += Bk[r, c] * Yb[c, d]; end
                    end
                    T[r, d] = acc
                end
                @inbounds for d2 in 1:D, d1 in 1:D
                    acc = 0.0; for r in 1:w; acc += Ya[r, d1] * T[r, d2]; end
                    Q[d1, d2] += acc; a == b || (Q[d2, d1] += acc)
                end
            end
            if nx > 0                                          # the star's prior on the populations' means
                Cs = _Cmat(R, s); for a in 1:nx, d in 1:D; Yx[a, d] = Cs[d, a]; end
                for a in 1:m
                    Ya = view(Y, :, (a - 1) * D .+ (1:D)); Bx = Ya' * view(Σθ.border, (imgs[a] - 1) * w .+ (1:w), :) * Yx
                    Q .+= Bx .+ Bx'
                end
                Q .+= Yx' * Σθ.corner * Yx
            end
            Vx[s] = Vx[s] + Vx[s] * SMatrix{D, D, Float64, D * D}(Q) * Vx[s]
        end
    end
    return Vx
end

# Each group's populations, numbered for the outputs by falling share (1 the largest; 0 is the outlier component): the
# label of each of its real populations.
_labels(c) = (o = sortperm(c.shares; rev = true); [findfirst(==(j), o) for j in eachindex(c.shares)])

# The tables of `stars.parquet`, `populations.parquet` and `memberships.parquet`.  Every star's unknowns from all its
# members at the final maps (`st`), on the sky: its errors conditional on the maps, and apart from them the part the
# maps' and populations' means' uncertainty adds (`_frame`, `star_covariances`); with motions, its motion from its own
# data alone (`data_motions`), its most likely population and that probability.  The populations on the sky at the
# frame's center, and every star's probability of belonging to each.
function star_tables(R::Registration{D}, sets, fit, st, epoch_id, W, Wg, u) where {D}
    Vall = star_covariances(R, sets, fit, st, W)
    ns = length(R.members); gidx = zeros(Int, ns)
    for (k, ss) in enumerate(sets.stars), s in ss; gidx[s] = k; end
    col() = fill(NaN, ns)
    ra, dec, ra_err, dec_err, ra_err_frame, dec_err_frame = (col() for _ in 1:6)
    pmra, pmdec, pmra_err, pmdec_err, pm_corr, pmra_err_frame, pmdec_err_frame, pm_prior = (col() for _ in 1:8)
    pmra_data, pmdec_data, pmra_data_err, pmdec_data_err, pm_data_corr, p_population = (col() for _ in 1:6)
    population = fill(-1, ns); n_det = zeros(Int, ns); n_epochs = zeros(Int, ns)
    y, V = D == 4 ? data_motions(R, u, W, Wg, fit.active, fit.gactive) : (nothing, nothing)
    labels = fit.prior === nothing ? nothing : [_labels(c) for c in fit.prior.comps]
    # J takes (row, col) to (α*, δ); the frame's part is what the maps' uncertainty adds to the conditional covariance
    sky(J, C) = (A = J * C * J'; (sqrt(max(A[1, 1], 0.0)), sqrt(max(A[2, 2], 0.0)), A[1, 2] / sqrt(A[1, 1] * A[2, 2])))
    for s in 1:ns
        act = [i for i in R.members[s] if fit.active[i]]
        n_det[s] = length(act); n_epochs[s] = length(unique(epoch_id[R.img[i]] for i in act))
        x = st.x[s]; isfinite(x[1]) || continue
        J = _mas_per_px(R, x[1], x[2]); Vc = st.Vx[s]; Vm = Vall[s] - Vc
        ra[s], dec[s] = grid_to_world(R.frame, x[1], x[2])
        ra_err[s], dec_err[s], _ = sky(J, _blk(Vc, 1)); ra_err_frame[s], dec_err_frame[s], _ = sky(J, _blk(Vm, 1))
        D == 4 || continue
        μ = J * V2(x[3], x[4]); pmra[s], pmdec[s] = μ[1], μ[2]
        pmra_err[s], pmdec_err[s], pm_corr[s] = sky(J, _blk(Vc, 3)); pmra_err_frame[s], pmdec_err_frame[s], _ = sky(J, _blk(Vm, 3))
        # the prior's share of the star's own information on its motion
        pm_prior[s] = clamp(tr(_blk(R.Λ[s], 3)) / tr(inv(_blk(Vc, 3))), 0.0, 1.0)
        if isfinite(y[s][1])
            μd = J * y[s]; pmra_data[s], pmdec_data[s] = μd[1], μd[2]
            pmra_data_err[s], pmdec_data_err[s], pm_data_corr[s] = sky(J, V[s])
        end
        if gidx[s] > 0
            w = fit.prior.r[s]; j = argmax(w)
            population[s] = j == length(w) ? 0 : labels[gidx[s]][j]; p_population[s] = w[j]
        end
    end
    ref_id = [R.ref[s] > 0 ? R.source_id[R.ref[s]] : Int64(0) for s in 1:ns]
    stars = (; star = collect(1:ns), ref_id, ra, dec, ra_err, dec_err, ra_err_frame, dec_err_frame, pmra, pmdec, pmra_err, pmdec_err, pm_corr,
             pmra_err_frame, pmdec_err_frame, pmra_data, pmdec_data, pmra_data_err, pmdec_data_err, pm_data_corr, pm_prior, population, p_population,
             n_det, n_epochs, group = gidx)
    D == 4 || return (; stars, populations = nothing, memberships = nothing)
    # the populations, on the sky at the frame's center (mas/yr), and each star's probabilities
    Jc = _mas_per_px(R, R.frame.cy, R.frame.cx)
    pg = Int[]; pp = Int[]; sh = Float64[]; pr = Float64[]; pd = Float64[]; sr = Float64[]; sd = Float64[]; cr = Float64[]; ex = Float64[]; out = Bool[]
    for (k, c) in enumerate(fit.prior.comps)
        nk = sum(s -> fit.prior.r[s][end], sets.stars[k]; init = 0.0)
        for (j, lab) in [collect(zip(eachindex(c.shares), labels[k])); (0, 0)]
            m, Σ, share = j == 0 ? (c.mo, c.Σo, c.share_out) : (c.m[j], c.Σ[j], c.shares[j])
            μ = Jc * m; C = Jc * Σ * Jc'
            push!(pg, k); push!(pp, lab); push!(sh, share); push!(pr, μ[1]); push!(pd, μ[2]); push!(sr, sqrt(C[1, 1])); push!(sd, sqrt(C[2, 2]))
            push!(cr, C[1, 2] / sqrt(C[1, 1] * C[2, 2])); push!(ex, j == 0 ? nk : sum(s -> fit.prior.r[s][j], sets.stars[k]; init = 0.0)); push!(out, j == 0)
        end
    end
    o = sortperm(collect(zip(pg, [p == 0 ? typemax(Int) : p for p in pp])))
    populations = (; group = pg[o], population = pp[o], share = sh[o], pmra = pr[o], pmdec = pd[o], pmra_sd = sr[o], pmdec_sd = sd[o], pm_corr = cr[o],
                   stars = ex[o], outlier = out[o])
    ms = Int[]; mp = Int[]; mq = Float64[]
    for s in 1:ns
        gidx[s] > 0 || continue
        w = fit.prior.r[s]; lab = labels[gidx[s]]
        for j in eachindex(lab); push!(ms, s); push!(mp, lab[j]); push!(mq, w[j]); end
        push!(ms, s); push!(mp, 0); push!(mq, w[end])
    end
    return (; stars, populations, memberships = (; star = ms, population = mp, probability = mq))
end
