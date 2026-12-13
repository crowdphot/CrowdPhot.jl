# Finalize: neighbor-marginalized errors of the joint fit and the final significance.
#
# The multi-image generalization of the single-image `_source_errors!`: for source a, its
# active parameters (u, v and every band with data) and those of its `k` most strongly coupled
# neighbors (Frobenius norm of the equilibrated coupling block over a's active columns) form a
# principal submatrix of the Gauss-Newton H with a last.  The Cholesky factor's last block
# gives a's Schur complement, whose inverse is a's covariance with those neighbors
# marginalized.  `k = 0` is the own block only.  H sums every image's information, so a band's
# flux error is the joint (all-exposure) error of that band.  The factoring is host side (the
# neighbors and blocks are gathered where H is: `marginal_covariances`), threaded over sources,
# with a hand-written Cholesky: at these sizes (L <= (k+1)P, median ~40) it is as fast as LAPACK
# per matrix, and LAPACK called from many threads stopped scaling past ~4 tasks even with one
# BLAS thread (51 ms with 17 BLAS threads, 11 ms with 1, 2 ms hand-written; 6326 sources, 18 threads).

"Host copy of a linearization's equilibrated H blocks and pattern, with a block lookup."
struct HostH{T}
    Hd::Array{T, 3}
    Ho::Array{T, 3}
    D::Matrix{T}
    hdiag::Matrix{T}
    ptr::Vector{Int32}
    nbr::Vector{Int32}
    cptr::Vector{Int32}
    cslot::Vector{Int32}
    row::Vector{Int32}
end

HostH(lin::Linearization) = HostH(Array(lin.Hd), Array(lin.Ho), Array(lin.D), Array(lin.hdiag), Array(lin.pat.ptr), Array(lin.pat.nbr),
                                  Array(lin.pat.cptr), Array(lin.pat.cslot), Array(lin.pat.row))

# The slot of H[a, b] in the pattern (`ptr`, `nbr`: rows sorted): `(q, swap)`, q = 0 for the own block (a == b), -1 where
# the pair has no slot, else its `Ho` slot, whose rows are b's parameters when `swap`.  A bisection that kernels can run.
@inline function _slot(ptr, nbr, a, b)
    a == b && return (0, false)
    i, j = minmax(a, b)
    lo = Int(ptr[i]); hi = Int(ptr[i + 1]) - 1
    while lo <= hi
        mid = (lo + hi) >>> 1
        v = nbr[mid]
        v == j && return (mid, a > b)
        v < j ? (lo = mid + 1) : (hi = mid - 1)
    end
    return (-1, false)
end

"Equilibrated block H[a, b] (rows a's parameters), or `nothing` if the pair has no slot."
function hblock(h::HostH, a, b)
    q, swap = _slot(h.ptr, h.nbr, a, b)
    q == 0 && return view(h.Hd, :, :, a)
    q < 0 && return nothing
    B = view(h.Ho, :, :, q)
    return swap ? transpose(B) : B
end

"""
    marginal_covariances(lin::Linearization; k = 8, batch_bytes = 2^28) -> Array (P x P x N)
    marginal_covariances(h::HostH; k = 8, batch_bytes = 2^28)

Covariance of every source's parameters with the `k` most strongly coupled neighbors
marginalized: `Σ[:, :, a]` is source `a`'s block (NaN in the rows and columns of parameters
without data).  The blocks are factored in at least Float64 whatever the element type of H:
in Float32, nearly singular blocks of close blends gave errors off by up to ~10⁴.

Where H is (the device, or the host for a `HostH`), each source's neighbors are chosen and the blocks
of its submatrix gathered, in H's type, in batches of at most `batch_bytes` of blocks; the host factors
each batch.  The host so holds one batch, never H (whose host copy was most of a 729k-source tile's
memory peak), and the Float64 work stays on the host, which every backend has (Metal has no Float64).
"""
marginal_covariances(lin::Linearization; k::Integer = 8, batch_bytes::Integer = 2^28) =
    _marginal_covariances(KA.get_backend(lin.Ho), lin.Hd, lin.Ho, lin.D, lin.hdiag, lin.pat; k, batch_bytes)
marginal_covariances(h::HostH; k::Integer = 8, batch_bytes::Integer = 2^28) = _marginal_covariances(KA.CPU(), h.Hd, h.Ho, h.D, h.hdiag, h; k, batch_bytes)

# Insert neighbor j with score s into column i of the descending top-k lists (nb, sc) holding cnt entries.
@inline function _topk_push!(nb, sc, i, cnt, k, j, s)
    (s > 0 && (cnt < k || (k > 0 && s > sc[k, i]))) || return cnt
    pos = cnt < k ? (cnt += 1) : k
    while pos > 1 && sc[pos - 1, i] < s
        sc[pos, i] = sc[pos - 1, i]; nb[pos, i] = nb[pos - 1, i]; pos -= 1
    end
    sc[pos, i] = s; nb[pos, i] = j
    return cnt
end

# Source a = a0 + i's k most strongly coupled neighbors over its active parameters (Frobenius norm of the coupling
# block's active rows), descending, rows' slots then columns', ties to the earlier: `nb[:, i]`, `cnt[i]` of them
# (-1 for a source without active parameters).  The couplings are first scaled by a power of two putting the source's
# largest near 1: exact, so the ranking and its ties are the unscaled ones, but squares of small couplings in small units
# neither underflow to 0 (dropping the neighbor) nor go subnormal (which Metal flushes to 0 and the CPU keeps).
@kernel function topk_kernel!(nb, sc, cnt, @Const(Ho), @Const(hdiag), @Const(ptr), @Const(nbr), @Const(cptr), @Const(cslot), @Const(row), a0, k)
    i = @index(Global)
    a = a0 + i; P = size(hdiag, 1); T = eltype(sc)
    m = 0
    for p in 1:P; hdiag[p, a] > 0 && (m += 1); end
    n = 0
    if m > 0
        mx = zero(T)
        for q in ptr[a]:(ptr[a + 1] - Int32(1)), c in 1:P, t in 1:P; hdiag[t, a] > 0 && (mx = max(mx, abs(Ho[t, c, q]))); end
        for t2 in cptr[a]:(cptr[a + 1] - Int32(1)), t in 1:P, r in 1:P; hdiag[t, a] > 0 && (mx = max(mx, abs(Ho[r, t, cslot[t2]]))); end
        scl = mx > 0 && isfinite(mx) ? ldexp(one(T), clamp(-exponent(mx), -100, 100)) : one(T)
        for q in ptr[a]:(ptr[a + 1] - Int32(1))
            s = zero(T)
            for c in 1:P, t in 1:P; hdiag[t, a] > 0 && (s += abs2(scl * Ho[t, c, q])); end
            n = _topk_push!(nb, sc, i, n, k, nbr[q], s)
        end
        for t2 in cptr[a]:(cptr[a + 1] - Int32(1))
            q = cslot[t2]
            s = zero(T)
            for t in 1:P, r in 1:P; hdiag[t, a] > 0 && (s += abs2(scl * Ho[r, t, q])); end
            n = _topk_push!(nb, sc, i, n, k, row[q], s)
        end
    end
    cnt[i] = m > 0 ? Int32(n) : Int32(-1)
end

# Block t of source a = a0 + i's submatrix, the pair (ib <= jb) of its sources (its neighbors, then a), into
# G[:, :, t, i]: H[s_ib, s_jb] whole (rows s_ib's parameters), zeros where the pair has no slot.
@kernel function gather_kernel!(G, @Const(nb), @Const(cnt), @Const(Hd), @Const(Ho), @Const(ptr), @Const(nbr), a0)
    g = @index(Global)
    nblk = size(G, 3); P = size(G, 1)
    i = (g - 1) ÷ nblk + 1; t = (g - 1) % nblk + 1
    jb = 1
    while jb * (jb + 1) ÷ 2 < t; jb += 1; end
    ib = t - jb * (jb - 1) ÷ 2
    nsrc = Int(cnt[i]) + 1
    if nsrc >= 1 && jb <= nsrc
        a = a0 + i
        sa = ib == nsrc ? a : Int(nb[ib, i]); sb = jb == nsrc ? a : Int(nb[jb, i])
        q, swap = _slot(ptr, nbr, sa, sb)
        for c in 1:P, r in 1:P
            G[r, c, t, i] = q == 0 ? Hd[r, c, sa] : q < 0 ? zero(eltype(G)) : swap ? Ho[c, r, q] : Ho[r, c, q]
        end
    end
end

function _marginal_covariances(be, Hd, Ho, D, hdiag, pat; k::Integer, batch_bytes::Integer)
    T = eltype(Ho); F = promote_type(T, Float64)
    P, N = size(D)
    Σ = fill(F(NaN), P, P, N)
    N == 0 && return Σ
    Dh, hd = Array(D), Array(hdiag)
    nblk = (k + 1) * (k + 2) ÷ 2; Lmax = (k + 1) * P
    bs = clamp(batch_bytes ÷ (P * P * nblk * sizeof(T)), 1, N)
    G = KA.allocate(be, T, P, P, nblk, bs); nb = KA.zeros(be, Int32, k, bs); sc = KA.zeros(be, T, k, bs); cnt = KA.allocate(be, Int32, bs)
    # the host's copies of a batch (the arrays themselves on the CPU)
    Gh, nbh, cnth = is_cpu(be) ? (G, nb, cnt) : (Array(G), Array(nb), Array(cnt))
    tidx(ib, jb) = jb * (jb - 1) ÷ 2 + ib
    for a0 in 0:bs:(N - 1)
        n = min(bs, N - a0)
        launch!(topk_kernel!, be, n, nb, sc, cnt, Ho, hdiag, pat.ptr, pat.nbr, pat.cptr, pat.cslot, pat.row, a0, k)
        launch!(gather_kernel!, be, n * nblk, G, nb, cnt, Hd, Ho, pat.ptr, pat.nbr, a0)
        if is_cpu(be)
            KA.synchronize(be)
        else
            copyto!(Gh, G); copyto!(nbh, nb); copyto!(cnth, cnt)
        end
        chunks = collect(Iterators.partition(1:n, max(1, cld(n, 8 * Threads.nthreads()))))
        Threads.@sync for ch in chunks
            Threads.@spawn begin
                M = Matrix{F}(undef, Lmax, Lmax); V = Matrix{F}(undef, P, P)
                srcs = zeros(Int, k + 1); act = zeros(Int, P, k + 1); na = zeros(Int, k + 1); off = zeros(Int, k + 2)
                for i in ch
                    cnth[i] < 0 && continue
                    a = a0 + i; nsrc = Int(cnth[i]) + 1
                    for ib in 1:nsrc
                        b = ib == nsrc ? a : Int(nbh[ib, i]); c = 0
                        for p in 1:P; hd[p, b] > 0 && (act[c += 1, ib] = p); end
                        srcs[ib] = b; na[ib] = c
                    end
                    m = na[nsrc]
                    off[1] = 0; for ib in 1:nsrc; off[ib + 1] = off[ib] + na[ib]; end
                    L = off[nsrc + 1]
                    for jb in 1:nsrc, ib in 1:jb
                        t = tidx(ib, jb)
                        for c in 1:na[jb], r in 1:na[ib]
                            M[off[ib] + r, off[jb] + c] = Gh[act[r, ib], act[c, jb], t, i]
                        end
                    end
                    tr_ = zero(F); for j in 1:L; tr_ += M[j, j]; end
                    for j in 1:L; M[j, j] += F(1e-12) * tr_; end
                    # a's covariance is (UᵀU)⁻¹ = VVᵀ for U the last m x m block of the factor and V = U⁻¹
                    o = L - m
                    if !_chol_upper!(M, L)
                        o = 0                              # own block, as the single-image fitter falls back
                        t = tidx(nsrc, nsrc)
                        for c in 1:m, r in 1:m; M[r, c] = Gh[act[r, nsrc], act[c, nsrc], t, i]; end
                        _chol_upper!(M, m) || continue
                    end
                    for c in 1:m, r in m:-1:1              # V = U⁻¹ by back substitution
                        v = r == c ? one(F) : zero(F)
                        for j in (r + 1):m; v -= M[o + r, o + j] * V[j, c]; end
                        V[r, c] = v / M[o + r, o + r]
                    end
                    for t in 1:m, t2 in 1:t
                        s = zero(F); for j in t:m; s += V[t, j] * V[t2, j]; end   # V is upper triangular
                        p, p2 = act[t, nsrc], act[t2, nsrc]
                        Σ[p, p2, a] = Σ[p2, p, a] = s / (F(Dh[p, a]) * F(Dh[p2, a]))   # in F: a Float32 product loses digits
                    end
                end
            end
        end
    end
    return Σ
end

"""
    marginal_errors(h::HostH; k = 8) -> Matrix (P x N)

1σ errors of every parameter, the square roots of [`marginal_covariances`](@ref)'s diagonals
(NaN for parameters without data).
"""
marginal_errors(h::HostH; k::Integer = 8) = marginal_errors(marginal_covariances(h; k))
marginal_errors(Σ::AbstractArray{<:Real, 3}) = [isnan(Σ[p, p, a]) ? Σ[p, p, a] : sqrt(max(Σ[p, p, a], zero(eltype(Σ)))) for p in axes(Σ, 1), a in axes(Σ, 3)]


# Upper Cholesky of M[1:L, 1:L] in place (M = UᵀU); false if not positive definite.
function _chol_upper!(M, L)
    @inbounds for j in 1:L
        s = M[j, j]
        @simd for i in 1:(j - 1); s -= M[i, j] * M[i, j]; end
        s > 0 || return false
        d = sqrt(s); M[j, j] = d
        for c in (j + 1):L
            t = M[j, c]
            @simd for i in 1:(j - 1); t -= M[i, j] * M[i, c]; end
            M[j, c] = t / d
        end
    end
    return true
end

"Per-band f/σ (N x B) and their Stouffer combination over bands with data."
function final_significance(θ::AbstractMatrix, σ::AbstractMatrix)
    P, N = size(θ); B = P - 2
    sb = fill(NaN, N, B); joint = fill(NaN, N)
    for s in 1:N
        acc = 0.0; nb = 0
        for b in 1:B
            e = σ[2 + b, s]
            (isfinite(e) && e > 0) || continue
            sb[s, b] = θ[2 + b, s] / e; acc += sb[s, b]; nb += 1
        end
        nb > 0 && (joint[s] = acc / sqrt(nb))
    end
    return sb, joint
end
