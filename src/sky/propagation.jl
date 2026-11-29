# Carrying Gaia's astrometry from its reference epoch to an observation: proper motion and parallax, with the full
# covariance of the five parameters.

const _MAS_PER_RAD = 180 / π * 3.6e6
const _AU_LIGHT_YEARS = 499.004783836 / (86400 * 365.25)   # light time for 1 AU (s, IAU 2012), in Julian years

"""
    gaia_at_epoch(gaia, dt, observer) -> (; ra, dec, cov)

Gaia sources `gaia` (a table with Gaia DR3's astrometric columns, [`GAIA_DR3_COLUMNS`](@ref), in Gaia's units) seen
`dt` Julian years after the catalog's epoch from `observer`, the observatory's barycentric position in AU on ICRS axes.
Each direction moves by its proper motion over `dt` and by its parallax away from the observer, as SOFA's `pmpx`
without radial velocity: ``\\mathbf{p}' \\propto \\mathbf{p} + (\\Delta t + \\mathbf{p} \\cdot \\mathbf{b} / c)
\\boldsymbol{\\mu} - \\varpi \\mathbf{b}``, with ``\\mathbf{b}`` = `observer` and ``\\mathbf{p} \\cdot \\mathbf{b} / c`` the
light time from the barycenter to the observer (the catalog's epoch is the light's arrival at the barycenter).  To first
order these are the shifts
```math
\\Delta\\alpha^* = \\mu_{\\alpha^*} \\Delta t + \\varpi (X \\sin\\alpha - Y \\cos\\alpha), \\qquad
\\Delta\\delta = \\mu_\\delta \\Delta t + \\varpi (X \\cos\\alpha \\sin\\delta + Y \\sin\\alpha \\sin\\delta - Z \\cos\\delta),
```
where ``(X, Y, Z)`` is `observer`.  Radial velocity (perspective acceleration) is left out.

Returns `ra` and `dec` in degrees, and `cov`, the covariance of each source's ``(\\Delta\\alpha^*, \\Delta\\delta)`` in
mas² (``\\alpha^*`` is α times cos δ, as Gaia's `ra_error`, both along the new position's east and north), carried
from the five parameters' covariance through the Jacobian of the same propagation.  A source without a proper motion
or parallax (a two-parameter solution, `NaN` in those columns) gets
`NaN` in all three.
"""
function gaia_at_epoch(gaia, dt::Real, observer::AbstractVector{<:Real})
    length(observer) == 3 || throw(ArgumentError("observer must be a position (X, Y, Z) in AU, not $(repr(observer))"))
    p = (:ra, :dec, :parallax, :pmra, :pmdec)
    col(c) = Vector{Float64}(getproperty(gaia, c))
    val = map(col, p); err = map(c -> col(Symbol(c, :_error)), p)
    ρ = [a < b ? col(Symbol(p[a], :_, p[b], :_corr)) : Float64[] for a in 1:5, b in 1:5]   # the correlations above the diagonal
    return _gaia_at_epoch(val, err, ρ, Float64(dt), SVector{3, Float64}(observer...))
end

# The loop of `gaia_at_epoch`, on the columns as Float64 vectors.
function _gaia_at_epoch(val, err, ρ, dt, ob)
    n = length(val[1])
    ra = Vector{Float64}(undef, n); dec = similar(ra); cov = Vector{SMatrix{2, 2, Float64, 4}}(undef, n)
    for i in 1:n
        α, δ, ϖ, μa, μd = val[1][i], val[2][i], val[3][i], val[4][i], val[5][i]
        e = SVector(err[1][i], err[2][i], err[3][i], err[4][i], err[5][i])
        sa, ca = sincosd(α); sd, cd = sincosd(δ)
        u = SVector(ca * cd, sa * cd, sd); eα = SVector(-sa, ca, 0.0); eδ = SVector(-ca * sd, -sa * sd, cd)
        t = dt + _AU_LIGHT_YEARS * dot(u, ob)
        m = μa * eα + μd * eδ
        q = u + (t * m - ϖ * ob) / _MAS_PER_RAD
        ra[i] = mod(atand(q[2], q[1]), 360); dec[i] = atand(q[3], hypot(q[1], q[2]))
        # the derivatives of q in each parameter (per mas, mas/yr), projected on east and north at the new direction
        # n = q / |q| (dn = (I - n nᵀ) dq / |q|, and both directions are perpendicular to n); ∂e_δ/∂α = -sin δ e_α, ∂e_δ/∂δ = -u
        K = _MAS_PER_RAD; c2 = hypot(q[1], q[2])
        e1 = SVector(-q[2], q[1], 0.0) / c2; e2 = SVector(-q[1] * q[3], -q[2] * q[3], c2^2) / (c2 * norm(q))
        dα = (cd * eα + (_AU_LIGHT_YEARS * cd * dot(eα, ob) * m + t * (μa * SVector(-ca, -sa, 0.0) - μd * sd * eα)) / K) / (cd * K)
        dδ = (eδ + (_AU_LIGHT_YEARS * dot(eδ, ob) * m - t * μd * u) / K) / K
        D = (dα, dδ, -ob / K, t * eα / K, t * eδ / K)
        J = SMatrix{2, 5, Float64}(ntuple(k -> K * dot(isodd(k) ? e1 : e2, D[cld(k, 2)]) / norm(q), 10))
        C5 = @SMatrix [r == c ? e[r]^2 : ρ[min(r, c), max(r, c)][i] * e[r] * e[c] for r in 1:5, c in 1:5]
        cov[i] = J * C5 * J'
    end
    return (; ra, dec, cov)
end
