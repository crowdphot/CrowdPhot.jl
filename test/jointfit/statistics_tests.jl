using CrowdPhot
using CrowdPhot.Joint
using CrowdPhot.PSF: CircularGaussianPRF, ImagePSF
using StableRNGs: StableRNG
using Statistics: mean, std, median, quantile
using Test

const J = CrowdPhot.Joint

function affine_sky(frame, ang, t)
    A = [cosd(ang) -sind(ang); sind(ang) cosd(ang)]
    return (y, x) -> (uv = A * [y, x] .+ t; grid_to_world(frame, uv[1], uv[2]))
end

# Two bands of two images each (rotated, one with a window origin), N stars on a grid with a little jitter so that
# some overlap; `data` the noise-free model at the truth (noise added by the caller).
function stat_scene(; N = 64, seed = 3)
    frame = TanGrid(80.0, -69.0, 0.11, 150, 150)
    rng = StableRNG(seed)
    psfs = [CircularGaussianPRF(y = 0, x = 0, fwhm = f, flux = 1, bkg = 0) for f in (2.0, 2.2, 2.6, 2.8)]
    geo = [(0.0, [8.0, 6.0], (0, 0)), (20.0, [10.0, 4.0], (3, -2)), (35.0, [6.0, 12.0], (0, 0)), (-15.0, [12.0, 10.0], (7, 5))]
    bands = (:A, :A, :B, :B); scales = (1.0, 1.1, 2.0, 1.9)
    imgs0 = [JointImage(zeros(140, 140), ones(140, 140), psfs[e], affine_sky(frame, geo[e][1], geo[e][2]); band = bands[e],
                        flux_scale = scales[e], origin = geo[e][3]) for e in 1:4]
    n = round(Int, sqrt(N)); g = range(30, 120; length = n)
    θ = zeros(4, n^2)
    for (k, (u, v)) in enumerate(Iterators.product(g, g))
        θ[1, k] = u + 0.6 * randn(rng); θ[2, k] = v + 0.6 * randn(rng); θ[3:4, k] .= exp.(randn(rng, 2) .+ 6)
    end
    sc = JointScene(imgs0, frame)
    rt = J.RadiusTable(sc, psfs, [im.weight for im in imgs0]; model_rad = 12, fit_rad = 3, model_rad_max = 12)
    fp = J.footprint(sc, θ, rt); model = zeros(length(sc.data)); J.render!(model, sc, θ, fp)
    return (; frame, imgs0, sc, rt, fp, model, θ, psfs)
end

# every statistic, with the forced table
const ALL = Tuple(k for k in keys(J._OPTIONAL_STATS) if J._OPTIONAL_STATS[k].group !== :bkgcov)

host(S, r) = (; d = S.sc.dev, w = S.sc.weight, r, model = S.model, rms = ones(length(S.model)), ay = S.fp.ay, ax = S.fp.ax, mR = S.fp.mR)

@testset "joint statistics: a source that is its PSF reads exactly its PSF-like values" begin
    S = stat_scene()
    q = J._joint_statistics(host(S, zeros(length(S.model))), S.sc, S.θ, ALL, JointLoopOptions(), [Float64.(im.origin) for im in S.imgs0]; epochs = [0.0, 1, 2, 3])
    st = q.stats
    ok(x) = filter(isfinite, x)
    @test all(isapprox(1; atol = 1e-10), ok(st[:sharpness])) && all(isapprox(1; atol = 1e-10), ok(st[:sharpness_b]))
    @test all(x -> abs(x) < 1e-10, ok(st[:spread_model])) && all(x -> abs(x) < 1e-10, ok(st[:spread_model_b]))
    for k in (:curvature_core, :compactness_core, :compactness_aperture, :curvature_core_b, :compactness_aperture_b)
        @test all(isapprox(1; atol = 1e-9), ok(st[k]))
    end
    for k in (:ellipticity1_core, :ellipticity2_core, :ellipticity1_aperture, :ellipticity2_aperture)
        @test all(x -> abs(x) < 1e-9, ok(st[k]))
    end
    @test all(==(0), ok(st[:chisq])) && all(x -> abs(x) < 1e-6, ok(st[:flux_chi2])) && all(x -> abs(x) < 1e-10, ok(st[:shift_chi2]))
    # the pooled statistics exist for (nearly) every source; crowding is zero for isolated sources and positive otherwise
    @test count(isfinite, st[:sharpness]) >= 0.9 * size(S.θ, 2) && count(isfinite, st[:shift_chi2]) >= 0.9 * size(S.θ, 2)
    @test all(>=(-1e-10), ok(st[:crowding]))
    # npix: the good pixels of each band's fit boxes
    @test all(x -> 0 <= x <= 2 * 49, st[:npix]) && count(>(0), st[:npix]) >= 0.9 * length(st[:npix])
    # forced photometry: each image's flux is the band's true flux, at the image's own pixel position of the source
    F = q.forced
    @test eltype(F.source_id) == Int32 && eltype(F.flux) == Float32 && issorted(collect(zip(F.source_id, F.image)))
    band = [1, 1, 2, 2]
    @test all(i -> isapprox(F.flux[i], S.θ[2 + band[F.image[i]], F.source_id[i]]; rtol = 1e-5), eachindex(F.flux))
    radec(i) = S.imgs0[F.image[i]].to_sky(F.y[i], F.x[i])
    sky = [grid_to_world(S.frame, S.θ[1, F.source_id[i]], S.θ[2, F.source_id[i]]) for i in eachindex(F.flux)]
    @test maximum(i -> maximum(abs.(radec(i) .- sky[i])) * 3600, eachindex(F.flux)) < 1e-4       # arcsec
    # each image's own position step: none where the model is exact
    @test count(isfinite, F.dy) >= 0.9 * length(F.dy) && all(x -> abs(x) < 1e-8, filter(isfinite, vcat(F.dy, F.dx)))
    # a stamp without position information gives NaN steps, not an error: one pixel (its 3x3 normal equations of rank
    # one, which rounding can leave slightly indefinite after the flux's elimination), or a rank-one block on several
    function stamp(cols, t; n = size(cols, 2))
        st = zeros(J._NQS); st[J._qi(:n)] = n
        for p in axes(cols, 2), a in 1:3
            st[J._QS[:g][a]] += cols[a, p] * t[p]
            for b in a:3; st[J._QS[:H][J._tri(a, b, 3)]] += cols[a, p] * cols[b, p]; end
        end
        return st
    end
    I2 = J.SMatrix{2, 2}(1.0, 0.0, 0.0, 1.0)
    @test all(isnan, first(J._image_step(stamp([1.0 0.3 0.7]', [0.2]), I2)))
    @test all(isnan, first(J._image_step(stamp(repeat([1.0, 0.3, 0.7], 1, 6), fill(0.2, 6)), I2)))
    # a well-determined stamp: the step is the position part of the normal equations' solution
    cols = [1.0 1.0 1.0 1.0 1.0; 0.5 -0.4 0.1 0.9 -0.7; -0.2 0.6 0.8 -0.5 0.3]; t = [0.1, -0.2, 0.05, 0.3, -0.1]
    full = (cols * cols') \ (cols * t)
    δ, σ = J._image_step(stamp(cols, t), I2)
    @test δ ≈ full[2:3] && all(>(0), σ)
end

@testset "joint statistics: noise reads as noise (calibrated errors and χ²)" begin
    S = stat_scene(; N = 100)
    rng = StableRNG(11); B = 2
    acc = Dict(k => Float64[] for k in (:chisq, :flux_chi2, :shift_chi2, :sharp, :spread, :forced, :dy, :dx))
    for _ in 1:12
        r = randn(rng, length(S.model))
        q = J._joint_statistics(host(S, r), S.sc, S.θ, ALL, JointLoopOptions(), [Float64.(im.origin) for im in S.imgs0]; epochs = [0.0, 1, 2, 3])
        st = q.stats
        append!(acc[:chisq], filter(isfinite, st[:chisq])); append!(acc[:flux_chi2], filter(isfinite, st[:flux_chi2]))
        append!(acc[:shift_chi2], filter(isfinite, st[:shift_chi2]))
        append!(acc[:sharp], filter(isfinite, (st[:sharpness] .- 1) ./ st[:sharpness_err]))
        append!(acc[:spread], filter(isfinite, st[:spread_model] ./ st[:spread_model_err]))
        F = q.forced; band = [1, 1, 2, 2]
        append!(acc[:forced], [(F.flux[i] - S.θ[2 + band[F.image[i]], F.source_id[i]]) / F.flux_err[i] for i in eachindex(F.flux)])
        append!(acc[:dy], filter(isfinite, F.dy ./ F.dy_err)); append!(acc[:dx], filter(isfinite, F.dx ./ F.dx_err))
    end
    # reduced χ²: means near 1 (chisq charges the fit's parameters, which these truths were not fitted for: slightly above)
    @test 0.95 < mean(acc[:chisq]) < 1.15 && 0.85 < mean(acc[:flux_chi2]) < 1.15 && 0.8 < mean(acc[:shift_chi2]) < 1.2
    # the per-image position steps and the forced fluxes over their errors: standard normal
    for k in (:sharp, :spread, :forced, :dy, :dx)
        @test abs(mean(acc[k])) < 0.1 && 0.9 < std(acc[k]) < 1.1
    end
end

@testset "forced photometry and source_id through fit_joint_multipass, tiles and regions" begin
    S = stat_scene(; N = 49)
    rng = StableRNG(2)
    imgs = map(enumerate(S.imgs0)) do (e, im)
        ny, nx = size(im.data); m = reshape(S.model[(S.sc.offsets[e] + 1):S.sc.offsets[e + 1]], ny, nx)
        JointImage(m .+ randn(rng, ny, nx) .+ 5.0, im.weight, im.psf, im.to_sky; band = im.band, flux_scale = im.flux_scale, origin = im.origin)
    end
    # a forced row's pixel position is its source's sky position in its image
    function check(cat, F, ims)
        @test eltype(cat.source_id) == Int32 && cat.source_id == 1:length(cat)
        @test all(in(1:length(cat)), F.source_id) && all(in(eachindex(ims)), F.image) && allunique(collect(zip(F.source_id, F.image)))
        d = [maximum(abs.(ims[F.image[i]].to_sky(F.y[i], F.x[i]) .- (cat.ra[F.source_id[i]], cat.dec[F.source_id[i]]))) * 3600 for i in eachindex(F.flux)]
        @test !isempty(d) && maximum(d) < 1e-3
    end
    R = fit_joint_multipass(imgs, S.frame; columns = (:flux_forced, :spread_model_b, :sharpness_b, :curvature_core, :ellipticity_sq_resid_b, :qfit_z))
    check(R.catalog, R.forced, imgs)
    c = R.catalog
    @test hasproperty(c, :spread_model_A) && hasproperty(c, :spread_model_err_B) && hasproperty(c, :sharpness_err_A) && hasproperty(c, :curvature_core)
    @test hasproperty(c, :ellipticity_sq_resid_err_B) && hasproperty(c, :qfit_z_A) && !hasproperty(c, :curvature_core_A)
    # the forced fluxes of a band's images average to about the joint flux of the band
    for (b, bn) in enumerate((:A, :B))
        rows = [i for i in eachindex(R.forced.flux) if imgs[R.forced.image[i]].band == bn]
        wsum = Dict{Int32, Tuple{Float64, Float64}}()
        for i in rows
            w = 1 / R.forced.flux_err[i]^2; s, t = get(wsum, R.forced.source_id[i], (0.0, 0.0)); wsum[R.forced.source_id[i]] = (s + w * R.forced.flux[i], t + w)
        end
        z = [(s / t - getproperty(c, Symbol(:flux_, bn))[k]) / getproperty(c, Symbol(:flux_err_, bn))[k] for (k, (s, t)) in wsum]
        @test median(abs.(z)) < 0.3
    end
    # without the request, no table
    @test fit_joint_multipass(imgs, S.frame).forced === nothing
    # the position steps only on request, which brings the forced table with it; the same through tiles
    @test !hasproperty(R.forced, :dy)
    Rs = fit_joint_multipass(imgs, S.frame; columns = (:position_steps,))
    @test hasproperty(Rs.forced, :dy) && hasproperty(Rs.forced, :dx_err) && Rs.forced.flux ≈ fit_joint_multipass(imgs, S.frame; columns = (:flux_forced,)).forced.flux
    @test count(isfinite, Rs.forced.dy) >= 0.9 * length(Rs.forced.dy)
    Ts = fit_joint_tiled(imgs, S.frame; tile_size = 100, overlap = 25, columns = (:position_steps,))
    @test hasproperty(Ts.forced, :dy) && length(Ts.forced.dy) == length(Ts.forced.flux)
    # tiles: the merged table follows the merged catalog
    T = fit_joint_tiled(imgs, S.frame; tile_size = 100, overlap = 25, columns = (:flux_forced,))
    @test length(T.plan.tiles) > 1
    check(T.catalog, T.forced, imgs)
    # a result reused under a plan whose image list changed numbers its images as before: merged by name
    plan = plan_tiles(imgs, S.frame; tile_size = 100, overlap = 25, columns = (:flux_forced,))
    rs = [fit_tile(plan, k, imgs) for k in eachindex(plan.tiles)]
    m0 = merge_tiles(plan, 1, rs)
    shifted = [merge(r, (; images = r.images .+ 10, forced = J.StructArray(merge(J.StructArrays.components(r.forced), (; image = r.forced.image .+ Int32(10)))))) for r in rs]
    @test isequal(merge_tiles(plan, 1, shifted).forced, m0.forced)     # (isequal: a stamp without position information has NaN steps)
    @test_throws "has no forced photometry, which the plan's columns request" merge_tiles(plan, 1, [merge(rs[1], (; forced = nothing))])
    # a region: the sources in it, the caller's image numbers
    G = fit_joint_region(imgs, (; rows = 40:110, cols = 40:110); frame = S.frame, columns = (:flux_forced,))
    check(G.catalog, G.forced, imgs)
end

@testset "the effective epoch: images weighted by the position information they give" begin
    S = stat_scene(; N = 36)
    rng = StableRNG(7)
    m1 = reshape(S.model[(S.sc.offsets[1] + 1):S.sc.offsets[2]], size(S.imgs0[1].data))
    # three copies of one image: the same information, so a source's epoch is the plain mean of theirs
    base = S.imgs0[1]
    imgs = [JointImage(m1 .+ randn(rng, size(m1)) .+ 5.0, base.weight, base.psf, base.to_sky; band = :A, epoch = t) for t in (10.0, 10.0, 40.0)]
    R = fit_joint_multipass(imgs, S.frame; columns = (:epoch,))
    @test hasproperty(R.catalog, :epoch) && eltype(R.catalog.epoch) == Float64
    @test count(isfinite, R.catalog.epoch) >= 0.9 * length(R.catalog) && all(x -> isapprox(x, 20; atol = 1e-8), filter(isfinite, R.catalog.epoch))
    # off by default; asked for with an image that has none, it throws before fitting
    @test !hasproperty(fit_joint_multipass(imgs, S.frame).catalog, :epoch)
    noep = [imgs[1], imgs[2], JointImage(imgs[3].data, imgs[3].weight, imgs[3].psf, imgs[3].to_sky; band = :A)]
    @test_throws "columns :epoch needs every image's epoch (JointImage's `epoch`); images 3 have none" fit_joint_multipass(noep, S.frame; columns = (:epoch,))
    @test_throws "`epoch` must be finite, or NaN when unknown" JointImage(m1, base.weight, base.psf, base.to_sky; band = :A, epoch = Inf)
    # cutouts keep the epoch, so tiles and regions do; the tiled catalog carries the column
    @test J.cutout(imgs[3], 1:20, 1:20).epoch == 40
    T = fit_joint_tiled(imgs, S.frame; tile_size = 100, overlap = 25, columns = (:epoch,))
    @test all(x -> isapprox(x, 20; atol = 1e-8), filter(isfinite, T.catalog.epoch))
    # different images: the epoch lies between the extremes, nearer the images that pin the position best
    q = J._joint_statistics(host(S, zeros(length(S.model))), S.sc, S.θ, (:epoch,), JointLoopOptions(), [Float64.(im.origin) for im in S.imgs0];
                            epochs = [0.0, 1, 2, 3])
    ep = filter(isfinite, q.stats[:epoch])
    @test !isempty(ep) && all(x -> 0 <= x <= 3, ep)
    # what the epoch means: sources moving steadily, imaged at different times in two bands, are fitted where they
    # were at the epoch reported
    rate = [0.012, -0.008]                                          # frame px per unit time, (u, v)
    ts = (0.0, 10.0, 4.0, 7.0)
    imv = map(1:4) do e
        im = S.imgs0[e]; θe = copy(S.θ); θe[1, :] .+= rate[1] * ts[e]; θe[2, :] .+= rate[2] * ts[e]
        sce = JointScene([im], S.frame); rte = J.RadiusTable(sce, [im.psf], [im.weight]; model_rad = 12, fit_rad = 3, model_rad_max = 12)
        me = zeros(length(sce.data)); J.render!(me, sce, θe, J.footprint(sce, θe, rte))
        JointImage(reshape(me, size(im.data)) .+ 1e-3 .* randn(rng, size(im.data)) .+ 5.0, im.weight, im.psf, im.to_sky; band = im.band,
                   flux_scale = im.flux_scale, origin = im.origin, epoch = ts[e])
    end
    Rv = fit_joint_multipass(imv, S.frame; columns = (:epoch,))
    cv = Rv.catalog; ok = isfinite.(cv.epoch)
    du = [minimum(k -> hypot(cv.u[i] - S.θ[1, k] - rate[1] * cv.epoch[i], cv.v[i] - S.θ[2, k] - rate[2] * cv.epoch[i]), axes(S.θ, 2)) for i in findall(ok)]
    d0 = [minimum(k -> hypot(cv.u[i] - S.θ[1, k], cv.v[i] - S.θ[2, k]), axes(S.θ, 2)) for i in findall(ok)]
    m = du .< 0.5                                                   # the true sources (not a spurious detection)
    @test count(m) >= 0.9 * size(S.θ, 2) && all(x -> 0 < x < 10, cv.epoch[ok][m])
    @test median(du[m]) < 0.002 && quantile(du[m], 0.9) < 0.005 && median(d0[m]) > 0.05    # against 0.07 px at epoch 0
    @test_throws "the :epoch statistic needs every image's epoch" J._joint_statistics(host(S, zeros(length(S.model))), S.sc, S.θ, (:epoch,), JointLoopOptions(),
                                                                                       [Float64.(im.origin) for im in S.imgs0])
end

# A bright star whose extended PSF has a smooth halo and a spike along the image's rows; the fit's PSF is its central
# 21 x 21 px, so beyond 10 px the spike is left out and is fitted as a chain of faint sources.  Two real stars: one on
# the spike, much brighter than the spike there, and one off it.  `wings = false`: the image carries no wings.
function spike_scene(; seed = 1, wings = true)
    R = 70; n = 2R + 1
    W = [exp(-hypot(i - R - 1, j - R - 1)^2 / (2 * 1.2^2)) / (2π * 1.2^2) + 1e-4 * (5 / max(hypot(i - R - 1, j - R - 1), 3))^2 +
         (abs(j - R - 1) > 3 ? 3e-4 * 10 / abs(j - R - 1) * exp(-(i - R - 1)^2 / 2) / sqrt(2π) : 0.0) for i in 1:n, j in 1:n]
    ext = ImagePSF(W); core = ImagePSF(W[(R - 9):(R + 11), (R - 9):(R + 11)])
    frame = TanGrid(80.0, -69.0, 0.11, 220, 220)
    N = 200; D = randn(StableRNG(seed), N, N)
    function place!(A, y, x, f)
        h = size(A, 1) ÷ 2
        for j in axes(A, 2), i in axes(A, 1)
            yy = y + i - h - 1; xx = x + j - h - 1
            (1 <= yy <= N && 1 <= xx <= N) && (D[yy, xx] += f * A[i, j])
        end
    end
    place!(W, 100, 100, 2e5); place!(core.data, 100, 60, 2000.0); place!(core.data, 140, 100, 300.0)
    im = JointImage(D, ones(N, N), core, (y, x) -> grid_to_world(frame, y, x); band = :A, wings = wings ? ext : nothing)
    return (; im, frame, ext, core)
end
nearest_row(c, u, v) = argmin(hypot.(c.u .- u, c.v .- v))
# the sources along the spike, away from the star's table and from the real star on it
spike_chain(c) = findall(i -> abs(c.u[i] - 100) < 1.5 && 15 < abs(c.v[i] - 100) < 69 && hypot(c.u[i] - 100, c.v[i] - 60) > 2, eachindex(c.u))

@testset "spike_ratio: the wings' structure beyond the PSF's table against a source's own significance" begin
    S = spike_scene()
    c = fit_joint_multipass([S.im], S.frame; columns = (:spike_ratio,)).catalog
    @test eltype(c.spike_ratio) == Float32
    ch = spike_chain(c)
    # the chain's sources are about as significant as the spike under them; real stars score low, the bright star 0
    @test length(ch) >= 10 && 0.8 < median(c.spike_ratio[ch]) < 2 && minimum(c.spike_ratio[ch]) > 0.5
    @test c.spike_ratio[nearest_row(c, 100, 60)] < 0.1
    @test c.spike_ratio[nearest_row(c, 140, 100)] < 0.01 && c.spike_ratio[nearest_row(c, 100, 100)] < 0.01
    # off by default; asked for, it needs wings somewhere, and on all of a band's images or none
    @test !hasproperty(fit_joint_multipass([S.im], S.frame).catalog, :spike_ratio)
    bare = spike_scene(; wings = false).im
    @test_throws "columns :spike_ratio needs `wings` (an extended PSF, JointImage's `wings`) on the images of at least one band" fit_joint_multipass([bare], S.frame; columns = (:spike_ratio,))
    @test_throws "band A has 1 of 2" fit_joint_multipass([S.im, bare], S.frame; columns = (:spike_ratio,))
    @test_throws "`wings` must be an ImagePSF" JointImage(S.im.data, S.im.weight, S.core, S.im.to_sky; band = :A, wings = S.ext.data)
    @test_throws "`wings` needs a tabulated `psf`" JointImage(S.im.data, S.im.weight, CircularGaussianPRF(y = 0, x = 0, fwhm = 2.8, flux = 1, bkg = 0),
                                                              S.im.to_sky; band = :A, wings = S.ext)
    @test J.cutout(S.im, 1:50, 1:50).wings === S.ext
    # a bright star beyond an image's edge (60 px, past the fit's 40 px maps) still lights it: two windows of the field,
    # the star in one, its spike's far part only in the other
    c2 = fit_joint_multipass([J.cutout(S.im, 1:200, 81:200), J.cutout(S.im, 1:200, 1:40)], S.frame; columns = (:spike_ratio,)).catalog
    fc = findall(i -> abs(c2.u[i] - 100) < 1.5 && 15 < c2.v[i] < 38 && hypot(c2.u[i] - 100, c2.v[i] - 60) > 2, eachindex(c2.u))
    @test !isempty(fc) && all(>(0.5), c2.spike_ratio[fc])
    # a table's offsets in native px, its axes' oversampling (x, y) apart
    @test J._native(ImagePSF(ones(21, 41); oversampling = (2, 1)), 21, 41) == (10.0, 10.0)
    # the sparse render's lists: per phase, the samples above the floor at their native offsets, largest first
    A1 = zeros(5, 5); A1[3, 3] = 1.0; A1[4, 4] = 2.0
    dys, dxs, vs = J._phase_lists(A1, ImagePSF(ones(5, 5)), 0.5)
    @test vs == [[2.0, 1.0]] && dys == [Int32[1, 0]] && dxs == [Int32[1, 0]]
    dys, dxs, vs = J._phase_lists(ones(5, 5), ImagePSF(ones(5, 5); oversampling = 2), 0.5)
    # along each axis phase 0 reads samples 1, 3, 5 and phases ±1 (half a pixel either way) both read 2, 4
    @test length(vs) == 9 && sum(length, vs) == (3 + 2 + 2)^2
    @test all(p -> all(abs.(dys[p]) .<= 1) && all(abs.(dxs[p]) .<= 1), 1:9)
    # a source's phase and anchor pick, for each pixel near it, the table's sample nearest that pixel: integer and
    # fractional origins (an even-sized table's), odd and even oversampling
    for os in (1, 2, 3, 4), oy in (31.0, 30.5, 30.8)
        φ = oy - round(oy); h = os ÷ 2
        @test all(range(10.0, 11.0; length = 97) .+ 1e-3) do y
            p, py, _ = J._spike_phase(y, 5.0, Int32(os), Int32(1), φ, 0.0)
            q = Int(p) - 1 - h
            all(dy -> round(Int, oy) - q + os * dy == round(Int, oy + os * (py + dy - y)), -3:3)
        end
    end
    # the structure is left out wherever the PSF's table reaches, a rectangle too: a feature 15 px along the rows of a
    # 21 x 41 table is the fit's, not unmodeled
    Wf = zeros(61, 61); Wf[31, 46] = 1.0; wf = ImagePSF(Wf)
    @test J._psf_box(ImagePSF(ones(21, 41))) == (-10, 10, -20, 20)
    @test J._spike_table(wf, J._psf_box(ImagePSF(ones(21, 41))))[31, 46] == 0 && J._spike_table(wf, J._psf_box(ImagePSF(ones(21, 21))))[31, 46] > 0
    # a band without wings (another instrument's) is left out of the ratio, which the band with them still gives
    imB = JointImage(bare.data, bare.weight, S.core, bare.to_sky; band = :B)
    cm = fit_joint_multipass([S.im, imB], S.frame; columns = (:spike_ratio,)).catalog
    @test 0.8 < median(cm.spike_ratio[spike_chain(cm)]) < 2 && cm.spike_ratio[nearest_row(cm, 140, 100)] < 0.01
    # tiled, with band A on rows 1-120 only: tiles of band B alone fit without the statistic, their rows NaN, as are the
    # sources beyond band A's rows (the star off the spike)
    T = @test_logs (:warn, r"overlap = 30 frame px") match_mode = :any fit_joint_tiled([J.cutout(S.im, 1:120, 1:200), imB], S.frame; tile_size = 100,
                                                                                       overlap = 30, columns = (:spike_ratio,))
    @test all(t -> t.status === :ok, T.tiles) && any(t -> !isempty(t.images) && all(==(2), t.images), T.tiles)
    ct = T.catalog
    @test isnan(ct.spike_ratio[nearest_row(ct, 140, 100)]) && all(isnan, ct.spike_ratio[ct.u .> 125])
    @test 0.8 < median(ct.spike_ratio[spike_chain(ct)]) < 2
end
