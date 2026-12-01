import CrowdPhot
using CrowdPhot: simulate_image
using CrowdPhot.PSF: _as_oversampling, background, bicubic_interpolate, centroid, CircularGaussianPRF, evaluate, evaluate_fg, extent, integral, fill_grid_holes!, TukeyLoss, ImagePSF, fit_star, fit_psf
import ConstructionBase
using StableRNGs: StableRNG
using Statistics: mean, median, std
using Test

"""
    _truth_grid(model, psf::ImagePSF)

Evaluate an analytic unit-flux model on the same oversampled grid as an
`ImagePSF`, then normalize it to the `ImagePSF` sum convention.
"""
function _truth_grid(model, psf::ImagePSF)
    # Convert each oversampled grid point into detector-pixel offsets.
    truth = similar(psf.data)
    ox, oy = psf.origin.x, psf.origin.y
    sx, sy = psf.oversampling
    for j in axes(truth, 2), i in axes(truth, 1)
        truth[i, j] = evaluate(model, (i - oy) / sy, (j - ox) / sx)
    end
    # Match ImagePSF's normalization for direct array comparisons.
    truth .*= prod(psf.oversampling) / sum(truth)
    return truth
end

@testset "ImagePSF API and bicubic interpolation" begin
    # Check core model API behavior because ImagePSF stores fixed grid data
    # alongside fit parameters, unlike the analytic models.
    data = [exp(-((i - 4)^2 + (j - 4)^2) / 5) for i in 1:7, j in 1:7]
    model = ImagePSF(data; y = 11.4, x = 10.3, flux = 120.0, bkg = 7.0, oversampling = 2, normalize = true)

    @test centroid(model) == (11.4, 10.3)
    @test integral(model) == 120.0
    @test background(model) == 7.0
    @test sum(model.data) ≈ 4.0
    @test extent(model) == ((9.9, 12.9), (8.8, 11.8))
    @test evaluate(model, -100, -100) == 7.0
    @test ImagePSF(data; origin = (y = 5, x = 4)).origin == (y = 5.0, x = 4.0)

    fill_model = ImagePSF(data; y = 0, x = 0, flux = 4, bkg = 1, fill_value = 0.25)
    @test evaluate(fill_model, -100, -100) == 2.0

    # Updating fit parameters should reuse the immutable model's PSF array
    # instead of making a copy.
    updated = ConstructionBase.setproperties(model, (x = 1, flux = 2))
    @test updated.x === 1.0
    @test updated.flux === 2.0
    @test updated.data === model.data # Identity check for array reuse

    f, g = evaluate_fg(model, 11.9, 10.8)
    @test f ≈ evaluate(model, 11.9, 10.8)

    # Compare the analytic ImagePSF gradient against finite differences.
    p0 = [model.y, model.x, model.flux, model.bkg]
    fd = similar(p0)
    h = 1.0e-5
    for k in eachindex(p0)
        pplus = copy(p0)
        pminus = copy(p0)
        pplus[k] += h
        pminus[k] -= h
        mplus = ImagePSF(model.data; y = pplus[1], x = pplus[2], flux = pplus[3], bkg = pplus[4], origin = model.origin, oversampling = model.oversampling)
        mminus = ImagePSF(model.data; y = pminus[1], x = pminus[2], flux = pminus[3], bkg = pminus[4], origin = model.origin, oversampling = model.oversampling)
        fd[k] = (evaluate(mplus, 11.9, 10.8) - evaluate(mminus, 11.9, 10.8)) / (2h)
    end
    @test collect(g) ≈ fd rtol = 1.0e-5 atol = 1.0e-5
end

@testset "bicubic_interpolate" begin
    data = [exp(-((i - 4)^2 + (j - 4)^2) / 5) for i in 1:7, j in 1:7]
    model = ImagePSF(data; x = 10.3, y = 11.4, flux = 120.0, bkg = 7.0, oversampling = 2, normalize = true)
    # Verify out-of-bounds interpolation and constructor validation paths.
    val, dy, dx = bicubic_interpolate(model.data, -1, 2; fill_value = 0.3)
    @test val == 0.3
    @test dx == 0
    @test dy == 0
    @test_throws ArgumentError bicubic_interpolate(rand(3, 4), 2, 2)
    @test_throws ArgumentError ImagePSF(rand(3, 4))
    @test_throws ArgumentError ImagePSF(data; oversampling = (2.0, 2))
    @test_throws ArgumentError ImagePSF(data; origin = (4.0, 4.0))
    @test_throws ArgumentError ImagePSF(data; origin = (y = 4.0,))
    @test_throws ArgumentError ImagePSF(data; origin = (y = 4.0, x = 4.0, z = 0.0))
    bad = copy(data)
    bad[1, 1] = NaN
    @test_throws ArgumentError ImagePSF(bad)
end

@testset "fill_grid_holes!" begin
    # Infill behavior
    x=rand(StableRNG(43), 21,21)
    inds = ([9, 4, 15, 13, 1, 1], [6, 15, 17, 1, 17, 1])
    x[inds...] .= NaN
    fill_grid_holes!(x)
    @test all(isfinite, x)
    # Regression: bordered by three good pixels, should not copy single neighbor
    @test x[1,1] != x[1,2]
    # Test that warning triggers if too much data is missing,
    # but still fills what it can without error.
    fill!(x, 1)
    inds = (1:2:21, 1:2:21)
    x[inds...] .= NaN
    @test_logs (:warn,) fill_grid_holes!(x)
    @test all(==(1), x) # Fallback infill should fill all holes in this case
end

@testset "_as_oversampling" begin
    # Confirm accepted scalar and axis-specific oversampling forms.
    @test _as_oversampling(2) == (2, 2)
    @test _as_oversampling((2, 3)) == (2, 3)
    @test _as_oversampling([3, 4]) == (3, 4)

    # Reject non-integer, non-positive, and incorrectly sized inputs.
    @test_throws ArgumentError _as_oversampling(2.0)
    @test_throws ArgumentError _as_oversampling((2.0, 2))
    @test_throws ArgumentError _as_oversampling((2, 0))
    @test_throws ArgumentError _as_oversampling((2, 3, 4))
end

@testset "ImagePSF effective_area" begin
    # A pixel-integrated Gaussian (PRF) tabulated at 4x: the discrete ratio (Σd)²/(os²Σd²)
    # must match the analytic phase-averaged PRF value and must not depend on the data's
    # normalization (CRDS stamps loaded with `normalize = false` do not sum to os²).
    prf = CircularGaussianPRF(; y = 0.0, x = 0.0, fwhm = 1.5, flux = 1.0, bkg = 0.0)
    os = 4; n = 121; c = (n + 1) ÷ 2
    data = [evaluate(prf, (i - c) / os, (j - c) / os) for i in 1:n, j in 1:n]
    m = ImagePSF(data; oversampling = os)
    ea = CrowdPhot.PSF.effective_area(m)
    @test ea ≈ CrowdPhot.PSF.effective_area(prf) rtol = 1e-4
    @test CrowdPhot.PSF.effective_area(ImagePSF(0.97 .* data; oversampling = os)) ≈ ea rtol = 1e-12
    @test CrowdPhot.PSF.effective_area(ImagePSF(data; oversampling = os, normalize = true)) ≈ ea rtol = 1e-12
    # A GriddedPSFModel of ImagePSF nodes goes through the generic lattice method and agrees
    # with its node at any subpixel position.
    for (y, x) in ((3.0, 7.0), (3.5, 7.5), (3.3, 6.8))
        g = CrowdPhot.PSF.GriddedPSFModel([m], [0.0], [0.0]; y, x)
        @test CrowdPhot.PSF.effective_area(g) ≈ ea rtol = 1e-3
    end
end

@testset "ImagePSF LM fit_star -- single star" begin
    # Fit only ImagePSF's source parameters to ensure it works with LM/IRLS.
    grid_model = CircularGaussianPRF(x = 8, y = 8, fwhm = 2.4, flux = 1, bkg = 0)
    psf_data = evaluate.(grid_model, 1:16, (1:16)')
    truth = ImagePSF(psf_data; y = 7.75, x = 8.35, flux = 300.0, bkg = 4.0, origin = (y = 8.0, x = 8.0), normalize = true)
    image = evaluate.(truth, 1:16, (1:16)')
    init = ImagePSF(psf_data; y = 8.1, x = 8.0, flux = 260.0, bkg = 3.5, origin = (y = 8.0, x = 8.0), normalize = true)

    best, result = fit_star(init, image, (1:16, 1:16); max_iter = 100)
    @test result.converged
    @test best.x ≈ truth.x atol = 1e-6
    @test best.y ≈ truth.y atol = 1e-6
    @test best.flux ≈ truth.flux rtol = 1e-6
    @test best.bkg ≈ truth.bkg atol = 1e-6
end

@testset "Empirical ImagePSF recovery" begin
    # Recover an undersampled integrated Gaussian PRF from many clean stars.
    rng = StableRNG(42)
    truth_model = CircularGaussianPRF(y = 0, x = 0, fwhm = 1.8, flux = 1, bkg = 0)
    image, sources = simulate_image(
        (128, 128),
        truth_model,
        70;
        background = 20.0,
        noise = :none,
        flux = (600.0, 900.0),
        min_separation = 10,
        border = 8,
        model_radius = 6,
        rng
    )

    psf, result = fit_psf(
        ImagePSF,
        image,
        sources.y .+ randn(rng, length(sources.y)) * 0.5,
        sources.x .+ randn(rng, length(sources.x)) * 0.5;
        psf_rad = 5.0,
        oversampling = 2,
        smooth = true,
        recenter = true,
        anchor_centroids = false,
        reweight = nothing,
    )
    truth = _truth_grid(truth_model, psf)
    @test size(psf.data) == (21, 21)
    @test sum(psf.data) ≈ 4.0
    # every sub-pixel phase bank sums to one (a star at any sub-pixel position keeps its whole flux)
    banks = [sum(psf.data[i, j] for i in axes(psf.data, 1), j in axes(psf.data, 2) if mod(i - 11, 2) == a && mod(j - 11, 2) == b) for a in 0:1, b in 0:1]
    @test all(≈(1.0), banks)
    @test count(result.used) ≥ 65
    @test mean(abs.(psf.data .- truth)) < 0.003
    @test mean(hypot.(sources.x[result.used] .- result.x[result.used], sources.y[result.used] .- result.y[result.used])) < 0.05
    # Guard against extrapolating unconstrained edge holes into a false PSF tail.
    @test maximum(abs.(psf.data .- truth)[20:21, 15:21]) < 1e-5

    # Fit the stars in the image with the measured PSF model to confirm it can reproduce the input fluxes and centroids.
    for k in eachindex(sources.x)
        model = ConstructionBase.setproperties(psf, (x = sources.x[k] + randn(rng) * 0.5, y = sources.y[k] + randn(rng) * 0.5, flux = sources.flux[k] * (1 - randn(rng) * 0.1)))
        result, _ = fit_star(model, image, (1:128, 1:128))
        @test result.flux ≈ sources.flux[k] rtol = 0.05
        @test result.x ≈ sources.x[k] atol = 0.1
        @test result.y ≈ sources.y[k] atol = 0.1
    end

    # Verify the explicit-cutout API forwards into the same empirical builder.
    inds = ntuple(
        k -> (
            floor(Int, sources.y[k] - 5):ceil(Int, sources.y[k] + 5),
            floor(Int, sources.x[k] - 5):ceil(Int, sources.x[k] + 5),
        ),
        length(sources.x)
    )
    psf_from_inds, inds_result = fit_psf(
        ImagePSF,
        image,
        inds;
        psf_rad = 5.0,
        x = sources.x,
        y = sources.y,
        oversampling = 2,
        maxiters = 1,
        smooth = true,
        recenter = true,
        anchor_centroids = false,
        reweight = nothing,
    )
    @test count(inds_result.used) == 70
    @test sum(psf_from_inds.data) ≈ 4.0
end

@testset "recentering: equal split and centroid" begin
    # a core off the origin and a blob in the wing on one side: the equal-split center follows the core, the centroid
    # the blob too. At oversampling 4, half a native pixel either side of the origin is 2 samples, so after an
    # equal-split recentering the samples there are equal on the central row and column
    n = 41; o = 21; os = (4, 4)
    g(i, j, y0, x0, s, a) = a * exp(-((i - y0)^2 + (j - x0)^2) / (2s^2))
    data = [g(i, j, o + 0.6, o - 0.4, 3.0, 1.0) + g(i, j, o + 9, o + 9, 2.0, 0.08) for i in 1:n, j in 1:n]
    pk = maximum(data)
    es = CrowdPhot.PSF.recenter_grid_to_origin!(copy(data), (y = o, x = o), os; method = :equal_split)
    @test abs(es[o, o - 2] - es[o, o + 2]) < 1e-6 * pk && abs(es[o - 2, o] - es[o + 2, o]) < 1e-6 * pk
    ce = CrowdPhot.PSF.recenter_grid_to_origin!(copy(data), (y = o, x = o), os; method = :centroid)
    @test abs(ce[o, o - 2] - ce[o, o + 2]) > 1e-3 * pk
    @test_throws "`recenter` must be :equal_split, :centroid" fit_psf(ImagePSF, zeros(32, 32), [16.0], [16.0]; psf_rad = 5.0, oversampling = 2, recenter = :peak)
end

@testset "ePSF builder: local-linear stack and polish" begin
    # the recovery test's scene, with photon noise: the local-linear stack and the polish both reduce the median's
    # error against the truth, in the grid and in the positions measured with it (by 1.5-4 times here). At oversampling
    # 2, 90 stars give a cell about 22 samples; the local-linear fit needs 8 (at oversampling 4 these 90 would not)
    rng = StableRNG(7)
    truth_model = CircularGaussianPRF(y = 0, x = 0, fwhm = 1.8, flux = 1, bkg = 0)
    image, sources = simulate_image((160, 160), truth_model, 90; background = 20.0, noise = :poisson_gaussian, flux = (2e4, 2e5), min_separation = 12, border = 8, model_radius = 6, rng)
    y0 = sources.y .+ 0.3 .* randn(rng, length(sources.y)); x0 = sources.x .+ 0.3 .* randn(rng, length(sources.x))
    build(; kw...) = fit_psf(ImagePSF, image .- 20, y0, x0; psf_rad = 5.0, oversampling = 2, local_bkg = false, recenter = :centroid, anchor_centroids = false, kw...)
    function errs(psf, res)
        u = res.used; dy = res.y[u] .- sources.y[u]; dx = res.x[u] .- sources.x[u]
        return (; grid = mean(abs.(psf.data .- _truth_grid(truth_model, psf))), pos = (std(dy) + std(dx)) / 2)
    end
    e0 = errs(build()...); e1 = errs(build(; stack = :local_linear)...); e2 = errs(build(; stack = :local_linear, polish = 9)...)
    @test e1.grid < e0.grid && e1.pos < e0.pos
    @test e2.grid < e0.grid && e2.pos < e1.pos
    @test_throws "`stack` must be :nearest or :local_linear" build(; stack = :mean)
end

@testset "Empirical ImagePSF with defective stars" begin
    # Stress the robust stack with many hot and low pixels in the training stars.
    rng = StableRNG(123)
    truth_model = CircularGaussianPRF(y = 0, x = 0, fwhm = 1.9, flux = 1, bkg = 0)
    image, sources = simulate_image(
        (96, 96),
        truth_model,
        70;
        background = 15.0,
        noise = :none,
        flux = (600.0, 900.0),
        min_separation = 7,
        border = 8,
        model_radius = 6,
        rng
    )

    # Contaminate a high fraction of stars to test defect rejection.
    for k in 1:round(Int, 0.75 * length(sources.x))
        dx = rand(rng, -3:3)
        dy = rand(rng, -3:3)
        i = clamp(round(Int, sources.y[k]) + dy, 1, size(image, 1))
        j = clamp(round(Int, sources.x[k]) + dx, 1, size(image, 2))
        image[i, j] += rand(rng) < 0.8 ? 1500.0 : -14.0
    end

    psf, result = fit_psf(
        ImagePSF,
        image,
        sources.y .+ randn(rng, length(sources.y)) * 0.25,
        sources.x .+ randn(rng, length(sources.x)) * 0.25;
        psf_rad = 5.0,
        oversampling = 2,
        smooth = true,
        recenter = true,
        anchor_centroids = false,
    )
    truth = _truth_grid(truth_model, psf)
    @test count(result.used) ≥ 60
    @test mean(abs.(psf.data .- truth)) < 1e-3
    @test median(hypot.(sources.x[result.used] .- result.x[result.used], sources.y[result.used] .- result.y[result.used])) < 0.075
end

@testset "broaden" begin
    using CrowdPhot.PSF: broaden, GriddedPSFModel
    # A Gaussian stamp (σ = 1 native px) far from its edges, oversampled 4 in x and 8 in y, so an axis mix-up shows.
    sx, sy = 4, 8
    stamp(σ) = [exp(-((i - 81)^2 / sy^2 + (j - 81)^2 / sx^2) / (2σ^2)) for i in 1:161, j in 1:161]
    p = ImagePSF(stamp(1.0); oversampling = (sx, sy), y = 3.0, x = 4.0, flux = 2.0, bkg = 0.5, fill_value = 0.1)
    # second moments (native px²) about the stamp's center, rows y and columns x
    moments(d) = (w = d ./ sum(d); (sum(w[i, j] * ((i - 81) / sy)^2 for i in axes(d, 1), j in axes(d, 2)),
                                    sum(w[i, j] * ((j - 81) / sx)^2 for i in axes(d, 1), j in axes(d, 2))))
    vy0, vx0 = moments(p.data)
    b = broaden(p, (0.3, 0.5))
    vy, vx = moments(b.data)
    @test vy - vy0 ≈ 0.3^2 atol = 1e-4
    @test vx - vx0 ≈ 0.5^2 atol = 1e-4
    @test sum(b.data) ≈ sum(p.data) rtol = 1e-10            # nothing carried past the edges here
    @test size(b.data) == size(p.data) && b.origin == p.origin && b.oversampling == p.oversampling && b.fill_value == p.fill_value
    @test (b.y, b.x, b.flux, b.bkg) == (p.y, p.x, p.flux, p.bkg)
    # a number is the same σ in both directions, and equals the pair
    @test broaden(p, 0.4).data ≈ broaden(p, (0.4, 0.4)).data
    @test broaden(p, [0.3, 0.5]).data ≈ b.data
    # zero is the identity, and a tiny σ (whose square underflows) leaves the stamp as it is
    @test broaden(p, 0) === p && broaden(p, (0.0, 0.0)) === p
    tiny = ImagePSF(rand(StableRNG(1), Float32, 9, 9) .+ 0.5f0)
    @test broaden(tiny, 1e-30).data == tiny.data
    # broadening by a Gaussian is a Gaussian of the summed variances: σ = 1 broadened by 0.6 is σ = sqrt(1.36)
    q = broaden(ImagePSF(stamp(1.0); oversampling = (sx, sy)), 0.6)
    @test q.data ./ sum(q.data) ≈ stamp(sqrt(1.36)) ./ sum(stamp(sqrt(1.36))) atol = 1e-5
    # light carried past the stamp's edge is lost: a stamp with light at its edge loses some of its sum
    e = ImagePSF(ones(12, 12); oversampling = 4)
    @test sum(broaden(e, 0.5).data) < sum(e.data)
    @test_throws "`σ` must be a finite non-negative number or a pair (σy, σx) of them" broaden(p, -0.1)
    @test_throws "`σ` must be a finite non-negative number" broaden(p, NaN)
    @test_throws "`σ` must be a finite non-negative number" broaden(p, (0.1, 0.2, 0.3))
    @test_throws "`σ` must be a finite non-negative number" broaden(p, (0.1, Inf))

    # a gridded model: each node broadened, grid and fit parameters kept
    nodes = [ImagePSF(stamp(f); oversampling = (sx, sy)) for f in (1.0, 1.2, 1.4, 1.6)]
    g = GriddedPSFModel(nodes, [1.0, 1.0, 100.0, 100.0], [1.0, 100.0, 1.0, 100.0]; y = 5.0, x = 6.0, flux = 3.0)
    gb = broaden(g, (0.3, 0.5))
    @test all(gb.psfs[k].data ≈ broaden(nodes[k], (0.3, 0.5)).data for k in 1:4)
    @test gb.grid_y == g.grid_y && gb.grid_x == g.grid_x && (gb.y, gb.x, gb.flux, gb.bkg) == (g.y, g.x, g.flux, g.bkg)
    @test broaden(g, 0) === g
end

@testset "ePSF builder: initial star flux" begin
    extract_stars = CrowdPhot.PSF.extract_stars
    img = zeros(21, 21); img[11, 11] = 100.0
    # an explicit 7 x 7 cutout: pixels outside it never enter, whatever the aperture's radius
    s1 = only(extract_stars(img, ((8:14, 8:14),); x = [11.0], y = [11.0], rad = 10.0))
    img2 = copy(img); img2[1:7, :] .= 50.0; img2[15:21, :] .= 50.0
    s2 = only(extract_stars(img2, ((8:14, 8:14),); x = [11.0], y = [11.0], rad = 10.0))
    @test s1.flux == s2.flux == 100.0
    # negative pixels are summed, not clipped at zero (which adds the noise's positive half over the aperture)
    img3 = zeros(21, 21); img3[11, 11] = 100.0; img3[10, 11] = -30.0
    @test only(extract_stars(img3, ((8:14, 8:14),); x = [11.0], y = [11.0], rad = 3.0)).flux ≈ 70.0
    # a non-positive sum falls back to the peak of the finite pixels; a NaN pixel does not make the flux NaN
    img4 = zeros(21, 21); img4[10:12, 10:12] .= -2.0; img4[9, 9] = NaN
    s4 = only(extract_stars(img4, ((8:14, 8:14),); x = [11.0], y = [11.0], rad = 3.0))
    @test isfinite(s4.flux) && s4.flux > 0
end

@testset "ePSF builder: badmask from the start" begin
    extract_stars = CrowdPhot.PSF.extract_stars
    # masked pixels are left out of the initial flux, its peak fallback and the edge sky, whatever their values
    img = fill(5.0, 21, 21); img[11, 11] += 100.0
    m = falses(21, 21); m[10, 11] = true; m[8, 8] = true
    for v in (0.0, 1e6, -1e6, NaN)
        im2 = copy(img); im2[10, 11] = v; im2[8, 8] = v
        s = only(extract_stars(im2, ((8:14, 8:14),); x = [11.0], y = [11.0], rad = 3.0, badmask = m))
        @test s.flux == 100.0 && s.bkg == 5.0
    end
    # through fit_psf: a masked pixel's value cannot change the built ePSF (both the stack and the initial fluxes see
    # the mask); a mask of the wrong size throws before extraction
    ys, xs = [16.3, 16.7, 47.2, 48.6], [15.8, 48.1, 16.4, 47.5]
    prf = CircularGaussianPRF(; y = 0.0, x = 0.0, fwhm = 2.4, flux = 1.0, bkg = 0.0)
    sim = [sum(2e4 * evaluate(prf, i - yk, j - xk) for (yk, xk) in zip(ys, xs)) for i in 1:64, j in 1:64]
    bm = falses(64, 64); bm[17, 16] = true; bm[13, 13] = true          # in a star's aperture, and in its cutout's edge
    built = map((0.0, 3e5, -3e5)) do v
        s2 = copy(sim); s2[17, 16] = v; s2[13, 13] = v
        first(fit_psf(ImagePSF, s2, ys, xs; psf_rad = 6, fit_rad = 3, badmask = bm, maxiters = 2)).data
    end
    @test built[1] == built[2] == built[3]
    @test_throws "`badmask` must have the same size as `image`" fit_psf(ImagePSF, sim, ys, xs; psf_rad = 6, badmask = falses(10, 10))
end

@testset "ePSF builder: local_bkg" begin
    extract_stars = CrowdPhot.PSF.extract_stars
    img = fill(5.0, 21, 21); img[11, 11] += 100.0
    # the default: the median of the cutout's edge pixels; local_bkg = false: 0, for a background-subtracted image
    @test only(extract_stars(img, ((8:14, 8:14),); x = [11.0], y = [11.0], rad = 3.0)).bkg == 5.0
    @test only(extract_stars(img, ((8:14, 8:14),); x = [11.0], y = [11.0], rad = 3.0, local_bkg = false)).bkg == 0.0
    @test only(extract_stars(img, [11.0], [11.0], 3; drop_edge = true, rad = 3.0, local_bkg = false)).bkg == 0.0
    # through fit_psf (both methods), with each star's background held fixed: it stays 0
    ys, xs = [16.3, 16.7, 47.2, 48.6], [15.8, 48.1, 16.4, 47.5]
    prf = CircularGaussianPRF(; y = 0.0, x = 0.0, fwhm = 2.4, flux = 1.0, bkg = 0.0)
    sim = [sum(2e4 * evaluate(prf, i - yk, j - xk) for (yk, xk) in zip(ys, xs)) for i in 1:64, j in 1:64]
    _, r1 = fit_psf(ImagePSF, sim, ys, xs; psf_rad = 6, fit_rad = 3, local_bkg = false, maxiters = 2)
    @test all(iszero, r1.bkg)
    inds = [(y0 - 6:y0 + 6, x0 - 6:x0 + 6) for (y0, x0) in ((16, 16), (17, 48), (47, 16), (49, 48))]
    _, r2 = fit_psf(ImagePSF, sim, inds; y = ys, x = xs, psf_rad = 6, fit_rad = 3, local_bkg = false, maxiters = 2)
    @test all(iszero, r2.bkg)
end
