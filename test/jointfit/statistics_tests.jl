using CrowdPhot
using CrowdPhot.Joint
using CrowdPhot.PSF: CircularGaussianPRF
using StableRNGs: StableRNG
using Statistics: mean, std, median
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
    q = J._joint_statistics(host(S, zeros(length(S.model))), S.sc, S.θ, ALL, JointLoopOptions(), [Float64.(im.origin) for im in S.imgs0])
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
end

@testset "joint statistics: noise reads as noise (calibrated errors and χ²)" begin
    S = stat_scene(; N = 100)
    rng = StableRNG(11); B = 2
    acc = Dict(k => Float64[] for k in (:chisq, :flux_chi2, :shift_chi2, :sharp, :spread, :forced))
    for _ in 1:12
        r = randn(rng, length(S.model))
        q = J._joint_statistics(host(S, r), S.sc, S.θ, ALL, JointLoopOptions(), [Float64.(im.origin) for im in S.imgs0])
        st = q.stats
        append!(acc[:chisq], filter(isfinite, st[:chisq])); append!(acc[:flux_chi2], filter(isfinite, st[:flux_chi2]))
        append!(acc[:shift_chi2], filter(isfinite, st[:shift_chi2]))
        append!(acc[:sharp], filter(isfinite, (st[:sharpness] .- 1) ./ st[:sharpness_err]))
        append!(acc[:spread], filter(isfinite, st[:spread_model] ./ st[:spread_model_err]))
        F = q.forced; band = [1, 1, 2, 2]
        append!(acc[:forced], [(F.flux[i] - S.θ[2 + band[F.image[i]], F.source_id[i]]) / F.flux_err[i] for i in eachindex(F.flux)])
    end
    # reduced χ²: means near 1 (chisq charges the fit's parameters, which these truths were not fitted for: slightly above)
    @test 0.95 < mean(acc[:chisq]) < 1.15 && 0.85 < mean(acc[:flux_chi2]) < 1.15 && 0.8 < mean(acc[:shift_chi2]) < 1.2
    for k in (:sharp, :spread, :forced)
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
    # tiles: the merged table follows the merged catalog
    T = fit_joint_tiled(imgs, S.frame; tile_size = 100, overlap = 25, columns = (:flux_forced,))
    @test length(T.plan.tiles) > 1
    check(T.catalog, T.forced, imgs)
    # a result reused under a plan whose image list changed numbers its images as before: merged by name
    plan = plan_tiles(imgs, S.frame; tile_size = 100, overlap = 25, columns = (:flux_forced,))
    rs = [fit_tile(plan, k, imgs) for k in eachindex(plan.tiles)]
    m0 = merge_tiles(plan, 1, rs)
    shifted = [merge(r, (; images = r.images .+ 10, forced = J.StructArray(merge(J.StructArrays.components(r.forced), (; image = r.forced.image .+ Int32(10)))))) for r in rs]
    @test merge_tiles(plan, 1, shifted).forced == m0.forced
    @test_throws "has no forced photometry, which the plan's columns request" merge_tiles(plan, 1, [merge(rs[1], (; forced = nothing))])
    # a region: the sources in it, the caller's image numbers
    G = fit_joint_region(imgs, (; rows = 40:110, cols = 40:110); frame = S.frame, columns = (:flux_forced,))
    check(G.catalog, G.forced, imgs)
end
