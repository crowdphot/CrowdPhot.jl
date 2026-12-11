# register warns of a band whose remaining phase bias is significant and above this rms over phase (mpx): about half the
# best bands' astrometric floors in the Roman and WFC3/IR examples (4 to 6 mpx)
const PHASE_CHECK_MPX = 2.0

# The pixel-phase correction (docs/src/cli/astrometry.md, "The pixel-phase correction"): a bias of an image's fitted
# positions that depends only on each star's sub-pixel phase, the effective PSF's convention for where a star sits at
# each phase, which the image's own pixels can't determine and a reference catalog can.

"""
    PhaseBias(cy, cx)

A pixel-phase bias: an image's fitted position is off by `b(φy, φx) = (b_y(φy), b_x(φx))` px, where
`b_y(φ) = Σ_k cy[2k-1] sin 2πkφ + cy[2k] cos 2πkφ` (likewise `b_x` with `cx`) and `φ = p - round(p)` is the position's
sub-pixel phase along that axis ([`pixel_phase`](@ref)), the same in any integer pixel origin. Called on phases,
`b(φy, φx)` returns `(b_y, b_x)`; [`phase_bias`](@ref) gives it at positions. The correction subtracts it.
"""
struct PhaseBias
    cy::Vector{Float64}
    cx::Vector{Float64}
    function PhaseBias(cy::AbstractVector, cx::AbstractVector)
        (length(cy) == length(cx) && iseven(length(cy)) && !isempty(cy)) ||
            throw(ArgumentError("a PhaseBias needs as many coefficients for y as for x, two per harmonic"))
        return new(Float64.(cy), Float64.(cx))
    end
end

"The sub-pixel phase of pixel coordinate `p`, in [-1/2, 1/2]: `p - round(p)`."
pixel_phase(p) = p - round(p)

_harmonic(c, φ) = sum(c[2k - 1] * sinpi(2k * φ) + c[2k] * cospi(2k * φ) for k in 1:(length(c) ÷ 2))
(b::PhaseBias)(φy, φx) = (_harmonic(b.cy, φy), _harmonic(b.cx, φx))

"""
    phase_bias(b::PhaseBias, y, x) -> (by, bx)

The bias at pixel position `(y, x)`, in px: `b` at the position's phases.
"""
phase_bias(b::PhaseBias, y, x) = b(pixel_phase(y), pixel_phase(x))

"The bias's rms over phase along each axis, `(y, x)` px."
phase_rms(b::PhaseBias) = (sqrt(sum(abs2, b.cy) / 2), sqrt(sum(abs2, b.cx) / 2))

"""
    fit_phase_bias(y, x, r, C; terms = 1) -> (; bias, cov, chi2, dof, p)

The pixel-phase bias fitted to positions `(y, x)` (px) and their residuals `r` (each an `SVector` `(ry, rx)`, the
position minus where the reference puts it, after the map) with covariances `C` (2 x 2, `(y, x)`): generalized least
squares of `b_y(φy)`, `b_x(φx)` with `terms` harmonics each. Returns the [`PhaseBias`](@ref), the coefficients'
covariance (`cy` then `cx`), `chi2 = ĉᵀ F ĉ` (`F` their information) with `dof = 4 terms`, and its p-value under no
bias, the χ² distribution's upper tail; or `nothing` when the phases can't determine the harmonics (`F`'s smallest
eigenvalue below 1e-10 of its largest: all at one phase, say).
"""
function fit_phase_bias(y, x, r, C; terms::Integer = 1)
    terms >= 1 || throw(ArgumentError("terms must be at least 1, got $terms"))
    q = 2terms; P = 2q
    F = zeros(P, P); g = zeros(P)
    zy = zeros(q); zx = zeros(q)
    for j in eachindex(y, x, r, C)
        # the design is block diagonal, (z_y, 0; 0, z_x), so its normal equations take each block of W = C⁻¹ in turn
        φy = pixel_phase(y[j]); φx = pixel_phase(x[j])
        for k in 1:terms
            zy[2k - 1], zy[2k] = sinpi(2k * φy), cospi(2k * φy); zx[2k - 1], zx[2k] = sinpi(2k * φx), cospi(2k * φx)
        end
        c11, c21, c12, c22 = C[j]; dt = c11 * c22 - c12 * c21
        w11 = c22 / dt; w12 = -c12 / dt; w21 = -c21 / dt; w22 = c11 / dt
        ry, rx = r[j]
        gy = w11 * ry + w12 * rx; gx = w21 * ry + w22 * rx
        for a in 1:q
            g[a] += zy[a] * gy; g[q + a] += zx[a] * gx
            for b in 1:q
                F[a, b] += w11 * zy[a] * zy[b]; F[a, q + b] += w12 * zy[a] * zx[b]
                F[q + a, b] += w21 * zx[a] * zy[b]; F[q + a, q + b] += w22 * zx[a] * zx[b]
            end
        end
    end
    Fs = Symmetric(F)
    λ = LinearAlgebra.eigvals(Fs)
    (all(isfinite, λ) && first(λ) > 1e-10 * last(λ)) || return nothing
    c = Fs \ g
    T = dot(c, F, c)
    p = SpecialFunctions.gamma_inc(P / 2, T / 2)[2]
    return (; bias = PhaseBias(c[1:q], c[(q + 1):P]), cov = inv(Fs), chi2 = T, dof = P, p)
end

"""
    select_phase_bias(y, x, r, C; max_terms = 3, p = 0.001, min_per_coefficient = 10) -> (; terms, fit, steps)

The harmonics of the pixel-phase bias chosen by nested tests. Each harmonic `K`, up to `max_terms` and while there are at
least `min_per_coefficient` stars per coefficient, is tested given those below it: the χ² drop it brings,
`chi2(K) - chi2(K - 1)` (`chi2(0) = 0`), is χ²-distributed with 4 degrees of freedom when it is zero. The first harmonic's
test decides whether there is a bias at all, at `p`; only when it rejects are the higher ones kept, up to the highest
significant at `p`, with any below it (a higher harmonic can matter where a lower one doesn't). So without a bias, a
correction comes at the rate `p`. `terms` is the number kept (0: no significant bias), `fit` the [`fit_phase_bias`](@ref)
result with `terms` harmonics (with 1 when none was kept, for the record; `nothing` when not even one can be
determined), and `steps` each test: `(; terms, delta_chi2, p)`, all made whatever the first gives, up to the first
harmonic the phases can't determine.
"""
function select_phase_bias(y, x, r, C; max_terms::Integer = 3, p::Real = 0.001, min_per_coefficient::Integer = 10)
    steps = NamedTuple{(:terms, :delta_chi2, :p), Tuple{Int, Float64, Float64}}[]
    fits = []
    T0 = 0.0
    for K in 1:max_terms
        length(y) >= min_per_coefficient * 4K || break
        f = fit_phase_bias(y, x, r, C; terms = K)
        f === nothing && break
        Δ = f.chi2 - T0; T0 = f.chi2
        push!(steps, (; terms = K, delta_chi2 = Δ, p = SpecialFunctions.gamma_inc(2.0, max(Δ, 0.0) / 2)[2]))
        push!(fits, f)
    end
    chosen = isempty(steps) || steps[1].p >= p ? 0 : findlast(t -> t.p < p, steps)
    return (; terms = chosen, fit = isempty(fits) ? nothing : fits[max(chosen, 1)], steps)
end

"""
    phase_harmonics(b::PhaseBias, K) -> PhaseBias or nothing

`b`'s first `K` harmonics (`nothing` for `K = 0`): what a PSF sampled at oversampling `s` can hold is its harmonics
below `s / 2` ([`psf_harmonics`](@ref)).
"""
phase_harmonics(b::PhaseBias, K::Integer) = K <= 0 ? nothing : PhaseBias(b.cy[1:min(2K, end)], b.cx[1:min(2K, end)])

"""
    psf_harmonics(oversampling) -> Int

The most harmonics of a pixel-phase bias an ePSF at `oversampling` (a number, or one per axis) holds: harmonic `k` needs
more than `2k` samples per native pixel (at oversampling 4, `sin 4πφ` is zero at every sampled phase and `sin 6πφ`
takes `-sin 2πφ`'s values), so `cld(s, 2) - 1` for the coarsest axis's `s`.
"""
psf_harmonics(oversampling) = cld(minimum(oversampling), 2) - 1
