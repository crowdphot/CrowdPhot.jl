import CrowdPhot
using CrowdPhot.PSF: CircularGaussianPSF, GaussianPSF, CircularMoffatPSF, MoffatPSF, AiryPSF, CircularGaussianPRF, GaussianPRF, ImagePSF,
                     tabulate_epsf, evaluate, fwhm
using Test

# The exact ePSF of a Gaussian: its pixel-integrated form (the PRF types), sampled the same way and normalized alike.
function exact_epsf(prf, os, n)
    c = (n + 1) / 2
    E = [evaluate(prf, (i - c) / os, (j - c) / os) for i in 1:n, j in 1:n]
    return E .* (os^2 / sum(E))
end

@testset "tabulate_epsf" begin
    # a circular Gaussian, undersampled (FWHM 1.3 px): the pixel integral is exact
    e = tabulate_epsf(CircularGaussianPSF(0.0, 0.0, 1.3, 1.0, 0.0); oversampling = 4, size_fwhm = 9)
    @test size(e.data) == (97, 97) && e.oversampling == (4, 4) && e.origin == (y = 49.0, x = 49.0)   # R = ceil(9 × 1.3) = 12 px
    @test sum(e.data) ≈ 16
    ex = exact_epsf(CircularGaussianPRF(y = 0.0, x = 0.0, fwhm = 1.3, flux = 1.0, bkg = 0.0), 4, 97)
    @test maximum(abs.(e.data .- ex)) < 1e-12 * maximum(ex)
    # an elliptical Gaussian; the half-width follows the larger FWHM.  Unrotated, its pixel integral is separable and
    # GaussianPRF's is exact; rotated, GaussianPRF integrates over the pixel turned into the profile's axes (its
    # docstring), so the tabulation is checked by its convergence in the quadrature order instead
    g = GaussianPSF(0.0, 0.0, 2.0, 3.0, 0.0, 1.0, 0.0)
    e2 = tabulate_epsf(g; oversampling = 2, size_fwhm = 4)
    @test size(e2.data) == (49, 49)                                  # R = ceil(4 × 3.0) = 12 px
    ex2 = exact_epsf(GaussianPRF(y = 0.0, x = 0.0, y_fwhm = 2.0, x_fwhm = 3.0, theta = 0.0, flux = 1.0, bkg = 0.0), 2, 49)
    @test maximum(abs.(e2.data .- ex2)) < 1e-12 * maximum(ex2)
    gr = GaussianPSF(0.0, 0.0, 2.0, 3.0, 30.0, 1.0, 0.0)
    a, b = tabulate_epsf(gr; oversampling = 2, size_fwhm = 4), tabulate_epsf(gr; oversampling = 2, size_fwhm = 4, order = 48)
    @test maximum(abs.(a.data .- b.data)) < 1e-12 * maximum(b.data)
    # the center, flux and background of the profile given don't matter
    @test tabulate_epsf(CircularGaussianPSF(5.0, -3.0, 1.3, 7.0, 2.0); oversampling = 4, size_fwhm = 9).data == e.data
    # a Moffat and an Airy profile: normalized, symmetric, peaked at the center
    for p in (CircularMoffatPSF(; y = 0.0, x = 0.0, fwhm = 4.2, beta = 2.8, flux = 1.0, bkg = 0.0), AiryPSF(; y = 0.0, x = 0.0, fwhm = 2.0, flux = 1.0, bkg = 0.0))
        t = tabulate_epsf(p; oversampling = 2, size_fwhm = 4)
        @test sum(t.data) ≈ 4 && argmax(t.data) == CartesianIndex(Int.(Tuple(t.origin))) && t.data ≈ reverse(t.data)
    end
    # what isn't an optical PSF
    @test_throws "already integrated over a pixel" tabulate_epsf(CircularGaussianPRF(y = 0.0, x = 0.0, fwhm = 2.0, flux = 1.0, bkg = 0.0); oversampling = 4, size_fwhm = 4)
    @test_throws "an ePSF needs at least 5" tabulate_epsf(CircularGaussianPSF(0.0, 0.0, 1.3, 1.0, 0.0); oversampling = 1, size_fwhm = 0.1)
    # Float32 in, Float32 out, whatever form the size is given in
    @test eltype(tabulate_epsf(AiryPSF(; y = 0f0, x = 0f0, fwhm = 2f0, flux = 1f0, bkg = 0f0); oversampling = 2, size_fwhm = 3).data) == Float32
    @test_throws "size_fwhm must be finite and positive" tabulate_epsf(CircularGaussianPSF(0.0, 0.0, 2.0, 1.0, 0.0); oversampling = 4, size_fwhm = 0)
end

@testset "FWHM keyword constructors" begin
    m = CircularMoffatPSF(; y = 0.0, x = 0.0, fwhm = 4.2, beta = 2.8, flux = 1.0, bkg = 0.0)
    @test all(fwhm(m) .≈ 4.2) && m.β == 2.8 && m.α ≈ 4.2 / (2sqrt(2^(1 / 2.8) - 1))
    @test CircularMoffatPSF(; y = 1, x = 2, α = 3.0, β = 2.5, flux = 1, bkg = 0).α == 3.0          # the parameters themselves still work
    em = MoffatPSF(; y = 0.0, x = 0.0, y_fwhm = 3.0, x_fwhm = 4.0, theta = 20.0, beta = 3.0, flux = 1.0, bkg = 0.0)
    @test all(fwhm(em) .≈ (3.0, 4.0))
    @test MoffatPSF(; y = 0.0, x = 0.0, y_α = 2.0, x_fwhm = 4.0, theta = 0.0, β = 3.0, flux = 1.0, bkg = 0.0).y_α == 2.0
    a = AiryPSF(; y = 0.0, x = 0.0, fwhm = 2.0, flux = 1.0, bkg = 0.0)
    @test all(fwhm(a) .≈ 2.0) && AiryPSF(; y = 0.0, x = 0.0, radius = 2.4, flux = 1.0, bkg = 0.0).radius == 2.4
    # the width conversions keep the arguments' precision: Float32 stays Float32 with an integer beta
    @test CircularMoffatPSF(; y = 0f0, x = 0f0, fwhm = 4f0, beta = 3, flux = 1f0, bkg = 0f0) isa CircularMoffatPSF{Float32}
    @test MoffatPSF(; y = 0f0, x = 0f0, y_fwhm = 3f0, x_fwhm = 4f0, theta = 0f0, beta = 3, flux = 1f0, bkg = 0f0) isa MoffatPSF{Float32}
    @test AiryPSF(; y = 0f0, x = 0f0, fwhm = 2f0, flux = 1f0, bkg = 0f0) isa AiryPSF{Float32}
    @test_throws "give exactly one of α and fwhm" CircularMoffatPSF(; y = 0.0, x = 0.0, α = 2.0, fwhm = 4.0, β = 3.0, flux = 1.0, bkg = 0.0)
    @test_throws "give exactly one of β and beta" CircularMoffatPSF(; y = 0.0, x = 0.0, fwhm = 4.0, flux = 1.0, bkg = 0.0)
    @test_throws "give exactly one of radius and fwhm" AiryPSF(; y = 0.0, x = 0.0, flux = 1.0, bkg = 0.0)
end
