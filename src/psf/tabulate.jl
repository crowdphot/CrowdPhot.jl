# An analytic optical PSF tabulated as an ePSF: integrated over a detector pixel and sampled on an oversampled grid
# (docs/src/cli/photometry_image.md, "An analytic start").

# The analytic profiles that are point-spread functions, before the detector's pixels: the PRF types are already
# integrated over a pixel, and integrating them again would broaden them.
const _OPTICAL_PSF = Union{CircularGaussianPSF, GaussianPSF, CircularMoffatPSF, MoffatPSF, AiryPSF}

# Gauss-Legendre nodes and weights on [-1/2, 1/2], by the Golub-Welsch eigenvalue method.
function _gauss_legendre_unit(n::Integer)
    E = LinearAlgebra.eigen(LinearAlgebra.SymTridiagonal(zeros(n), [k / sqrt(4k^2 - 1) for k in 1:(n - 1)]))
    return E.values ./ 2, E.vectors[1, :] .^ 2
end

"""
    tabulate_epsf(psf; oversampling, size_fwhm, order = 16) -> ImagePSF

The analytic PSF `psf` (`CircularGaussianPSF`, `GaussianPSF`, `CircularMoffatPSF`, `MoffatPSF` or `AiryPSF`, its
center, flux and background ignored) as an ePSF: each sample the PSF's integral over a detector pixel centered there,
by Gauss-Legendre quadrature of `order` points along each axis.  The table's half-width is
`R = ceil(size_fwhm · FWHM)` native pixels, the larger axis's FWHM for an elliptical profile, as
[`bootstrap_psf`](@ref CrowdPhot.Joint.bootstrap_psf) sizes the ePSF it builds; it holds `2R · oversampling + 1`
samples along each axis, the star on the central one, and at least 5.  It is normalized to sum to `oversampling²`
within that extent, so the light beyond it is lost from every flux fitted with it.
"""
function tabulate_epsf(psf::AbstractPSFModel; oversampling::Integer, size_fwhm::Real, order::Integer = 16)
    psf isa _OPTICAL_PSF || throw(ArgumentError("tabulate_epsf takes an optical PSF (CircularGaussianPSF, GaussianPSF, CircularMoffatPSF, MoffatPSF or AiryPSF), not a $(nameof(typeof(psf))), which is already integrated over a pixel or tabulated"))
    oversampling >= 1 || throw(ArgumentError("oversampling must be at least 1, not $oversampling"))
    (isfinite(size_fwhm) && size_fwhm > 0) || throw(ArgumentError("size_fwhm must be finite and positive, not $size_fwhm"))
    order >= 1 || throw(ArgumentError("order must be at least 1, not $order"))
    T = eltype(psf)
    R = ceil(Int, size_fwhm * maximum(fwhm(psf)))
    R * oversampling >= 2 || throw(ArgumentError("size_fwhm = $size_fwhm gives a table $(2R * oversampling + 1) samples across (half-width $R px at oversampling $oversampling); an ePSF needs at least 5: raise size_fwhm or oversampling"))
    p = ConstructionBase.setproperties(psf, (y = zero(T), x = zero(T), flux = one(T), bkg = zero(T)))
    u, w = _gauss_legendre_unit(order)
    n = 2R * oversampling + 1; c = R * oversampling + 1
    S = Matrix{T}(undef, n, n)
    for j in 1:n, i in 1:n
        dy, dx = (i - c) / oversampling, (j - c) / oversampling
        S[i, j] = sum(w[a] * w[b] * evaluate(p, dy + u[a], dx + u[b]) for a in 1:order, b in 1:order)
    end
    return ImagePSF(S; oversampling, normalize = true)
end
