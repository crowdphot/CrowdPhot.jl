using CrowdPhot
using CrowdPhot.Joint
using CrowdPhot.Sky: SkyCone, SkyArea, SkyPolygon
using CrowdPhot.PSF: CircularGaussianPRF, ImagePSF, GriddedPSFModel, evaluate
using StableRNGs: StableRNG
using StaticArrays: SVector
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

@testset "fit_joint_region" begin
    p = parent_image()
    full = JointImage(p.data, p.weight, p.psf, p.to_sky; band = :A)
    o = JointLoopOptions(max_iter = 4, background = (; bkg_box_size = 10))
    Rf = fit_joint_multipass([full], p.frame; options = o)
    pix(R, i) = R.maps[1](R.catalog.u[i], R.catalog.v[i])
    inbox(y, x, rows, cols) = first(rows) - 0.5 <= y < last(rows) + 0.5 && first(cols) - 0.5 <= x < last(cols) + 0.5
    # the whole fit's sources in a box, by their position in the image
    fullin(rows, cols) = [i for i in eachindex(Rf.catalog.u) if inbox(pix(Rf, i)[1:2]..., rows, cols)]

    # an image box: every source reported is in it, the fit's windows contain it, and its sources match the whole fit's
    box = (; image = 1, rows = 41:110, cols = 31:120)
    R = fit_joint_region([full], box; options = o)
    @test R.images == [1] && issubset(box.rows, R.windows[1].rows) && issubset(box.cols, R.windows[1].cols)
    @test R.frame.scale ≈ 0.11 rtol = 1e-3          # the image's native scale: 0.11 arcsec on p.frame's affine map
    @test all(i -> inbox(pix(R, i)[1:2]..., box.rows, box.cols), eachindex(R.catalog.u))
    ki = fullin(box.rows, box.cols)
    @test length(R.catalog) >= 0.9 * length(ki) && length(R.catalog) <= 1.1 * length(ki)
    # matched on the sky (u, v differ between frames)
    sep(R, i, j) = 3600 * hypot((R.catalog.ra[i] - Rf.catalog.ra[j]) * cosd(Rf.catalog.dec[j]), R.catalog.dec[i] - Rf.catalog.dec[j]) / 0.11
    d = [minimum(sep(R, i, j) for j in ki) for i in eachindex(R.catalog.u)]
    @test median(d) < 0.01 && count(<(0.1), d) >= 0.9 * length(d)

    # two boxes sharing an edge report each source once: none of one is near one of the other
    a = fit_joint_region([full], (; image = 1, rows = 41:80, cols = 31:120); options = o)
    b = fit_joint_region([full], (; image = 1, rows = 81:110, cols = 31:120); options = o)
    dup = [3600 * hypot((a.catalog.ra[i] - b.catalog.ra[j]) * cosd(b.catalog.dec[j]), a.catalog.dec[i] - b.catalog.dec[j]) / 0.11
           for i in eachindex(a.catalog.u), j in eachindex(b.catalog.u)]
    @test minimum(dup) > 0.5
    @test length(a.catalog) + length(b.catalog) >= 0.9 * length(ki)

    # a frame rectangle: kept sources half-open within it, on the given frame
    rect = (; rows = 60:120, cols = 70:140)
    Rr = fit_joint_region([full], rect; frame = p.frame, options = o)
    @test Rr.frame === p.frame && !isempty(Rr.catalog)
    @test all(i -> first(rect.rows) - 0.5 <= Rr.catalog.u[i] < last(rect.rows) + 0.5 && first(rect.cols) - 0.5 <= Rr.catalog.v[i] < last(rect.cols) + 0.5, eachindex(Rr.catalog.u))
    # the maps take frame positions and give the parent's pixels, as the whole fit's
    y1, x1, _ = Rr.maps[1](90.0, 100.0); y2, x2, _ = Rf.maps[1](90.0, 100.0)
    @test abs(y1 - y2) < 1e-3 && abs(x1 - x2) < 1e-3

    # a cone around the image's center, and a window of the image given in place of it (box in parent pixels)
    ra, dec = p.to_sky(80.0, 75.0)
    cone = SkyCone(ra, dec, 4 / 3600)
    Rc = fit_joint_region([full], cone; options = o)
    @test !isempty(Rc.catalog) && all(i -> (Rc.catalog.ra[i], Rc.catalog.dec[i]) in SkyArea(cone), eachindex(Rc.catalog.u))
    win = cutout(full, 21:140, 11:140)
    Rw = fit_joint_region([win], box; options = o)
    @test all(i -> inbox(pix(Rw, i)[1:2]..., box.rows, box.cols), eachindex(Rw.catalog.u))
    @test issubset(Rw.windows[1].rows, 21:140) && length(Rw.catalog) == length(R.catalog)

    @test_throws "no image reaches the region SkyCone($(ra + 1), $dec, $(4 / 3600))" fit_joint_region([full], SkyCone(ra + 1, dec, 4 / 3600); options = o)
    @test_throws "give the frame" fit_joint_region([full], rect; options = o)
    @test_throws "give `frame` or `scale`, not both" fit_joint_region([full], rect; frame = p.frame, scale = 0.1, options = o)
    @test_throws "region.image must be an index" fit_joint_region([full], (; image = 2, rows = 1:5, cols = 1:5))
    @test_throws "within image 1's pixels" fit_joint_region([win], (; image = 1, rows = 1:30, cols = 20:40))
    @test_throws "a region is" fit_joint_region([full], (; rows = 1:5))
end

@testset "fit_joint_region: region bounds" begin
    # a cone at the pole: a circle of declination about 89 (just outside: the circumscribed polygon), all the way round
    pts = J._circle_points(CrowdPhot.Sky.sky_vector(0.0, 90.0), 1.0)
    @test all(p -> 88.99 < p[2] <= 89.0 + 1e-9, pts) && maximum(first, pts) - minimum(first, pts) > 350
    # exact on the sky, the bounds contain the circle's on a TAN frame with its tangent point anywhere: a pole-centered
    # frame turned off the samples, and a 1 degree margin about a tiny polygon around the pole
    exact(c, r) = [(x = cosd(r) * c + sind(r) * (cosd(θ) * e1 + sind(θ) * e2); (mod(atand(x[2], x[1]), 360), asind(clamp(x[3], -1, 1))))
                   for θ in range(0, 360; length = 4097)
                   for (e1, e2) in ((SVector(1.0, 0, 0), SVector(0, 1.0, 0)),)]
    for (ra0, dec0) in ((11.25, 90.0), (3.0, 60.0), (100.0, 89.5))
        f = TanGrid(ra0, dec0, 0.11, 100, 100)
        pa = SkyArea(SkyPolygon([0.0, 120.0, 240.0], [89.999, 89.999, 89.999]); margin = 1.0)
        r, c = J._cover_rect(f, J._region(JointImage[], pa, nothing).edge)
        uv = [world_to_grid(f, q...) for q in exact(SVector(0.0, 0.0, 1.0), 1.0)]
        @test all(((u, v),) -> first(r) - 0.5 <= u <= last(r) + 0.5 && first(c) - 0.5 <= v <= last(c) + 0.5, uv)
    end
    tiny = JointImage(zeros(4, 4), ones(4, 4), nothing, (y, x) -> (0.0, 0.0); band = :A)   # the region throws before any pixel is read
    @test_throws "cannot be fitted on one TAN frame" fit_joint_region([tiny], SkyCone(0.0, 0.0, 120.0))
    # a polygon's margin, 30 degrees from a given frame's tangent point (where the projection stretches it): the region's
    # rectangle holds every point within the margin of the polygon, sampled far more densely than the bounds are
    frame = TanGrid(10.0, 0.0, 0.5, 100, 100)
    poly = SkyPolygon([39.9, 40.1, 40.1, 39.9], [-0.1, -0.1, 0.1, 0.1]); area = SkyArea(poly; margin = 1 / 60)
    rows, cols = J._cover_rect(frame, J._region(JointImage[], area, nothing).edge)
    dense = [q for (x, _) in J._arc_vectors(poly; n = 200) for q in J._circle_points(x, 1 / 60; n = 256)]
    uv = [world_to_grid(frame, q...) for q in dense]
    @test all(((u, v),) -> first(rows) - 0.5 <= u <= last(rows) + 0.5 && first(cols) - 0.5 <= v <= last(cols) + 0.5, uv)
    # without the margin, the vertices alone (great circles are straight on the frame)
    rows0, cols0 = J._cover_rect(frame, J._region(JointImage[], SkyArea(poly), nothing).edge)
    @test length(rows0) < length(rows) && length(cols0) < length(cols)

    # a region the image's pixel area reaches only in its outer half pixel (beyond its pixel centers) is reached
    edge_im = JointImage(ones(40, 40), ones(40, 40), CircularGaussianPRF(y = 0, x = 0, fwhm = 2.0, flux = 1, bkg = 0), (y, x) -> grid_to_world(frame, y + 0.6, x + 30); band = :A)
    @test_throws "no image has a usable pixel" fit_joint_region([JointImage(zeros(40, 40), zeros(40, 40), edge_im.psf, edge_im.to_sky; band = :A)], (; rows = 1:1, cols = 50:50); frame,
                                                              options = JointLoopOptions(max_iter = 1, background = (; bkg_box_size = 10)))
    # and an image of pixels 10 frame px tall, 0.1 wide, whose pixel area starts at frame row 5, its lattice at 10
    tall = JointImage(zeros(8, 400), zeros(8, 400), edge_im.psf, (y, x) -> grid_to_world(frame, 10y, 0.1x + 30); band = :A)
    @test_throws "no image has a usable pixel" fit_joint_region([tall], (; rows = 6:6, cols = 32:32); frame, options = JointLoopOptions(max_iter = 1, background = (; bkg_box_size = 4)))
    # a frame rectangle that only an image's ring reaches throws rather than fitting sources none of which can be kept
    p = parent_image()
    full = JointImage(p.data, p.weight, p.psf, p.to_sky; band = :A)
    umin, umax, vmin, vmax = J._footprint(p.to_sky, size(p.data), p.frame)
    beyond = (; rows = (ceil(Int, umax) + 10):(ceil(Int, umax) + 20), cols = round(Int, (vmin + vmax) / 2) .+ (0:10))
    @test_throws "no image reaches the region" fit_joint_region([full], beyond; frame = p.frame, options = JointLoopOptions(max_iter = 2, background = (; bkg_box_size = 10)))
end
