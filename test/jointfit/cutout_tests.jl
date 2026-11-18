using CrowdPhot
using CrowdPhot.Joint
using CrowdPhot.PSF: CircularGaussianPRF, ImagePSF, GriddedPSFModel, evaluate
using StableRNGs: StableRNG
using Statistics: median
using Test

const J = CrowdPhot.Joint

"Image whose pixels map affinely onto `frame`: (u, v) = A(ang) (y, x) + t."
affine_sky(frame, ang, t) = (A = [cosd(ang) -sind(ang); sind(ang) cosd(ang)]; (y, x) -> (uv = A * [y, x] .+ t; grid_to_world(frame, uv[1], uv[2])))

"Oversampled ePSF node from a Gaussian PRF (sums to the oversampled area, as `ImagePSF` expects)."
gauss_node(fwhm; os = 4, n = 41) = (c = (n + 1) / 2;
    ImagePSF([evaluate(CircularGaussianPRF(y = c, x = c, fwhm = fwhm * os, flux = os^2, bkg = 0), i, j) for i in 1:n, j in 1:n]; oversampling = os))

# A parent image simulated from a known catalog, with a PSF whose nodes differ across it, so that a wrong node lookup shows.
function parent_image(; ny = 160, nx = 150, n = 220, seed = 1)
    frame = TanGrid(80.0, -69.0, 0.11, 230, 230)
    psf = GriddedPSFModel([gauss_node(f) for f in (2.0, 2.4, 2.7, 3.1)], Float64[1, 1, ny, ny], Float64[1, nx, 1, nx])
    img, truth = simulate_image((ny, nx), psf, n; background = 50.0, rng = StableRNG(seed))
    w = 1 ./ max.(img, 1.0)
    return (; frame, psf, data = img, weight = w, to_sky = affine_sky(frame, 20.0, [30.0, 35.0]), truth)
end

@testset "origin: a window of an image" begin
    p = parent_image()
    rows, cols = 31:130, 21:140
    r0, c0 = first(rows) - 1, first(cols) - 1
    full = JointImage(p.data, p.weight, p.psf, p.to_sky; band = :A)
    win = JointImage(p.data[rows, cols], p.weight[rows, cols], p.psf, p.to_sky; band = :A, origin = (r0, c0))
    @test win.origin == (r0, c0) && full.origin == (0, 0)
    @test_throws "`origin` must be two integers" JointImage(p.data, p.weight, p.psf, p.to_sky; band = :A, origin = (1.5, 0))

    # exact: the window's pixels are the parent's shifted by the origin
    @test J._window_sky(win)(1, 1) == p.to_sky(r0 + 1, c0 + 1)
    @test ImageFootprint(win, "w").to_sky(2, 3) == p.to_sky(r0 + 2, c0 + 3) && ImageFootprint(win, "w").dims == (length(rows), length(cols))
    # inside a scene, the map takes the frame to the window's pixels, where its data are evaluated
    u, v = world_to_grid(p.frame, p.to_sky(r0 + 10, c0 + 12)...)
    y, x, _ = JointScene([win], p.frame).maps[1](u, v)
    @test abs(y - 10) < 1e-3 && abs(x - 12) < 1e-3

    # a fit of the window against a fit of the whole image: the result's maps are in the parent's pixels, and the
    # window's interior sources (at least three background boxes from its edges) agree
    o = JointLoopOptions(max_iter = 4, background = (; bkg_box_size = 10))
    Rf = fit_joint_multipass([full], p.frame; options = o)
    Rw = fit_joint_multipass([win], p.frame; options = o)
    yw, xw, Jw = Rw.maps[1](u, v); yf, xf, Jf = Rf.maps[1](u, v)
    @test abs(yw - (r0 + 10)) < 1e-3 && abs(xw - (c0 + 12)) < 1e-3
    @test abs(yw - yf) < 1e-3 && abs(xw - xf) < 1e-3 && maximum(abs.(Jw .- Jf)) < 1e-6
    interior(c) = [begin y, x, _ = Rw.maps[1](c.u[i], c.v[i]); first(rows) + 30 <= y <= last(rows) - 30 && first(cols) + 30 <= x <= last(cols) - 30 end
                   for i in eachindex(c.u)]
    cw = Rw.catalog; cf = Rf.catalog
    k = findall(interior(cw))
    @test length(k) >= 10
    dp = Float64[]; df = Float64[]
    for i in k
        d = hypot.(cf.u .- cw.u[i], cf.v .- cw.v[i]); j = argmin(d)
        d[j] < 0.1 && (push!(dp, d[j]); push!(df, (cw.flux_A[i] - cf.flux_A[j]) / cf.flux_err_A[j]))
    end
    # measured: medians 4e-4 px and 2e-4 sigma, worst 0.04 px and 0.25 sigma (the fits differ near the window's
    # edges); without the PSF's origin the median flux is biased by 0.8 sigma
    @test length(dp) >= 0.9 * length(k)
    @test median(dp) < 0.005 && abs(median(df)) < 0.05
    @test maximum(dp) < 0.06 && maximum(abs, df) < 0.4
end

@testset "cutout" begin
    p = parent_image()
    full = JointImage(p.data, p.weight, p.psf, p.to_sky; band = :A, flux_scale = 2.0)
    c = cutout(full, 31:130, 21:140)
    @test c.origin == (30, 20) && c.data == p.data[31:130, 21:140] && c.weight == p.weight[31:130, 21:140]
    @test c.to_sky === full.to_sky && c.psf === full.psf && c.band == :A && c.flux_scale == 2.0
    # cutouts of cutouts compose, in the inner image's own pixels
    cc = cutout(c, 11:40, 6:25)
    @test cc.origin == (40, 25) && cc.data == p.data[41:70, 26:45] && J._window_sky(cc)(1, 1) == p.to_sky(41, 26)
    @test cc.data == cutout(full, 41:70, 26:45).data
    @test_throws "must be non-empty and within the image's axes" cutout(c, 0:10, 1:5)
    @test_throws "must be non-empty and within the image's axes" cutout(c, 1:10, 1:200)
    @test_throws "must be non-empty and within the image's axes" cutout(c, 5:4, 1:5)
end
