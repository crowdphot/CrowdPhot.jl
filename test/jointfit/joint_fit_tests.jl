using CrowdPhot
using CrowdPhot.Joint
using CrowdPhot.PSF: CircularGaussianPRF, ImagePSF, GriddedPSFModel, evaluate, evaluate_fg
using StableRNGs: StableRNG
using LinearAlgebra: norm, diag, I
using Test
import Logging

const J = CrowdPhot.Joint

"Image whose pixels map affinely onto `frame`: (u, v) = A(ang) (y, x) + t."
function affine_sky(frame, ang, t)
    A = [cosd(ang) -sind(ang); sind(ang) cosd(ang)]
    return (y, x) -> (uv = A * [y, x] .+ t; grid_to_world(frame, uv[1], uv[2]))
end

"Oversampled ePSF node from a wide Gaussian PRF (sums to the oversampled area, as `ImagePSF` expects)."
gauss_node(fwhm; os = 4, n = 41) = (c = (n + 1) / 2;
    ImagePSF([evaluate(CircularGaussianPRF(y = c, x = c, fwhm = fwhm * os, flux = os^2, bkg = 0), i, j) for i in 1:n, j in 1:n]; oversampling = os))

function two_image_scene(; gridded = false, model_rad = :auto, os = 4)
    frame = TanGrid(80.0, -69.0, 0.11, 120, 120)
    dims = ((70, 64), (60, 72))
    psfs = gridded ?
        [GriddedPSFModel([gauss_node(f; os), gauss_node(f + 0.2; os), gauss_node(f + 0.1; os), gauss_node(f + 0.4; os)], [0.0, 0.0, 80.0, 80.0], [0.0, 80.0, 0.0, 80.0]) for f in (2.0, 2.6)] :
        [CircularGaussianPRF(y = 0, x = 0, fwhm = f, flux = 1, bkg = 0) for f in (2.0, 2.6)]
    imgs = [JointImage(zeros(dims[1]), ones(dims[1]), psfs[1], affine_sky(frame, 0.0, [25.0, 28.0]); band = :A, flux_scale = 1.0),
            JointImage(zeros(dims[2]), ones(dims[2]), psfs[2], affine_sky(frame, 30.0, [30.0, 20.0]); band = :B, flux_scale = 2.0, origin = (5, -3))]
    sc = JointScene(imgs, frame)
    rng = StableRNG(5); N = 25
    θ = vcat(rand(rng, 2, N) .* 50 .+ 35, exp.(randn(rng, 2, N) .+ 6))
    rt = J.RadiusTable(sc, psfs, [im.weight for im in imgs]; model_rad, fit_rad = 3, model_rad_max = 30)
    return (; sc, imgs, psfs, θ, rt, frame)
end

@testset "TanGrid" begin
    g = TanGrid(80.0, -69.0, 0.11, 100, 120)
    ra, dec = grid_to_world(g, 17.3, 88.9)
    @test all(world_to_grid(g, ra, dec) .≈ (17.3, 88.9))
    # The oversampled grid covers the same sky: pixel edges and the tangent point line up.
    g2 = J.oversample(g, 4)
    @test all(world_to_grid(g2, grid_to_world(g, 0.5, 0.5)...) .≈ (0.5, 0.5))
    @test all(world_to_grid(g2, grid_to_world(g, 17.3, 88.9)...) .≈ (4 * (17.3 - 0.5) + 0.5, 4 * (88.9 - 0.5) + 0.5))
    # 90 deg or more from the tangent point the projection is undefined (it diverges, then mirrors)
    @test_throws "at least 90 deg from the TanGrid tangent point" world_to_grid(g, 80.0, 21.5)     # 90.5 deg away
    @test_throws "at least 90 deg from the TanGrid tangent point" world_to_grid(g, 260.0, 10.0)   # ~121 deg, over the pole
    @test all(isfinite, world_to_grid(g, 80.0, 20.5))                 # 89.5 deg away: still defined
end

@testset "sky errors: the TanGrid Jacobian and the covariance carried to the sky" begin
    # finite differences of grid_to_world in (α cos δ, δ), degrees per pixel, at the tangent point, far from it, and near a pole
    for (dec0, row, col) in ((-69.0, 60.0, 60.0), (-69.0, 2100.0, -1500.0), (20.0, -3000.0, 4000.0), (89.0, 1500.0, 2500.0))
        g = TanGrid(80.0, dec0, 0.11, 120, 120)
        Jm = J._sky_jacobian(g, row, col); h = 1e-3
        function d(dr, dc)
            (a1, d1) = grid_to_world(g, row - dr, col - dc); (a2, d2) = grid_to_world(g, row + dr, col + dc)
            da = mod(a2 - a1 + 180, 360) - 180
            return (da * cosd(grid_to_world(g, row, col)[2]), d2 - d1) ./ (2h)
        end
        fd = hcat(collect(d(h, 0)), collect(d(0, h)))
        @test isapprox(Matrix(Jm), fd; rtol = 1e-6, atol = 1e-12)
    end
    # at the tangent point the frame is north up, east left: α cos δ falls with the column, δ rises with the row
    g = TanGrid(80.0, -69.0, 0.11, 120, 120); s = 0.11 / 3600
    @test isapprox(Matrix(J._sky_jacobian(g, g.cy, g.cx)), [0 -s; s 0]; atol = 1e-15)
    ra_err, dec_err, c = J._sky_errors(g, g.cy, g.cx, 0.2, 0.1, 0.01)
    @test ra_err ≈ 0.1s && dec_err ≈ 0.2s && c ≈ -0.01s^2
    @test all(isnan, J._sky_errors(g, 10.0, 10.0, NaN, NaN, NaN))
end

@testset "PolyMap" begin
    frame = TanGrid(80.0, -69.0, 0.11, 200, 200)
    sky = affine_sky(frame, 25.0, [40.0, 60.0])
    pm = PolyMap(sky, (100, 90), frame)
    @test pm.maxerr < 1e-6
    # Reproduces the affine inverse and its Jacobian.
    A = [cosd(25.0) -sind(25.0); sind(25.0) cosd(25.0)]
    y, x, Jm = pm(77.0, 91.0)
    @test [y, x] ≈ A \ ([77.0, 91.0] .- [40.0, 60.0]) atol = 1e-6
    @test Jm ≈ inv(A) atol = 1e-6
    # image_positions: the catalog's frame positions in the image's pixels, their covariance carried by the Jacobian
    cat = (; u = [77.0, 90.0, NaN], v = [91.0, 80.0, 85.0], u_err = [0.02, 0.01, NaN], v_err = [0.01, 0.03, NaN], uv_cov = [5e-5, -1e-4, NaN])
    p0, p1 = image_positions(cat, pm; origin = 0), image_positions(cat, pm)
    @test p1.y[1:2] ≈ p0.y[1:2] .+ 1 && p1.x[1:2] ≈ p0.x[1:2] .+ 1 && (p1.y[1], p1.x[1]) == (y, x)
    for k in 1:2
        C = inv(A) * [cat.u_err[k]^2 cat.uv_cov[k]; cat.uv_cov[k] cat.v_err[k]^2] * inv(A)'
        @test [p1.y_err[k]^2, p1.x_err[k]^2, p1.xy_cov[k]] ≈ [C[1, 1], C[2, 2], C[1, 2]] rtol = 1e-6
    end
    @test all(isnan, (p1.x[3], p1.y[3], p1.x_err[3], p1.xy_cov[3]))
    # A degree-7 distortion: degree 5 is not enough, so the fit escalates once (logged at debug level).
    seventh = (y, x) -> sky(y + 2 * ((x - 45) / 60)^7, x)
    pm7 = @test_logs (:debug, r"retrying at degree 7") min_level = Logging.Debug PolyMap(seventh, (100, 90), frame)
    @test pm7.degree == 7
    @test pm7.maxerr < 1e-4
    # A scene mixing the two degrees evaluates every image's own map on the device.
    psf = CircularGaussianPRF(y = 0, x = 0, fwhm = 2.0, flux = 1, bkg = 0)
    imgs = [JointImage(zeros(100, 90), ones(100, 90), psf, s; band = :A) for s in (sky, seventh)]
    sc = JointScene(imgs, frame)
    @test sc.dev.degree == 7
    for e in 1:2, (u, v) in ((77.0, 91.0), (60.0, 130.0))
        _, y, x = J.source_pixel(sc.dev, e, u, v)
        yh, xh, _ = sc.maps[e](u, v)
        @test y ≈ yh atol = 1e-9
        @test x ≈ xh atol = 1e-9
    end
    # A distortion no polynomial up to max_degree follows is refused, not silently approximated.
    wavy = (y, x) -> sky(y + 0.5 * sin(x / 7), x)
    @test_throws "up to max_degree" PolyMap(wavy, (100, 90), frame; degree = 9)
    # A celestial pole inside the image: the map is fit in tangent-plane coordinates, so RA's
    # wrap and its undefined value at the pole do not matter.  The image's own TAN WCS is tangent
    # 3.6" from the north pole and rotated 37 deg; frames tangent at, near and 6' from the pole.
    img = TanGrid(123.0, 89.999, 0.11, 300, 300)
    A = [cosd(37.0) -sind(37.0); sind(37.0) cosd(37.0)]
    polar = (y, x) -> (p = A * ([y, x] .- 150.5) .+ 150.5; grid_to_world(img, p[1], p[2]))
    pix = map((TanGrid(0.0, 90.0, 0.11, 600, 600), TanGrid(10.0, 89.995, 0.11, 600, 600), TanGrid(200.0, 89.9, 0.11, 600, 600))) do fr
        pm = PolyMap(polar, (300, 300), fr)
        @test pm.degree == 5 && pm.maxerr < 1e-4
        @test all(all(world_to_grid(fr, ra, 90.0) .≈ world_to_grid(fr, 0.0, 90.0)) for ra in 15.0:30.0:345.0)
        yx = pm(world_to_grid(fr, 0.0, 90.0)...)[1:2]
        @test all(1 .<= yx .<= 300)                                     # the pole is inside the image
        yx
    end
    # every frame puts the pole at the same image pixel, where the image's own WCS has it
    @test all(p -> all(p .≈ pix[1]), pix)
    @test polar(pix[1]...)[2] ≈ 90.0 atol = 1e-8
end

@testset "device PSF evaluation matches PSF.evaluate_fg" begin
    for gridded in (false, true)
        s = two_image_scene(; gridded)
        d = s.sc.dev
        for e in 1:2, (Y, X) in ((10.3, 20.7), (35.5, 31.25), (-2.2, 50.1))
            host = s.psfs[e]
            ctx = J.psf_context(d.psf, e, Y, X)
            off = s.imgs[e].origin
            m = gridded ? CrowdPhot.ConstructionBase.setproperties(host, (; y = Y + off[1], x = X + off[2], flux = 1.0, bkg = 0.0)) :
                CircularGaussianPRF(y = Y, x = X, fwhm = host.fwhm, flux = 1, bkg = 0)
            for i in round(Int, Y) .+ (-3:3), j in round(Int, X) .+ (-3:3)
                # gridded host models are evaluated in the PSF frame (pixel + offset)
                hi, hj = gridded ? (i + off[1], j + off[2]) : (i, j)
                v, gr = evaluate_fg(m, hi, hj)
                dv, dY, dX = J.psf_value_grad(d.psf, ctx, i, j, Y, X)
                @test dv ≈ v atol = 1e-14
                @test J.psf_value(d.psf, ctx, i, j, Y, X) ≈ v atol = 1e-14
                @test dY ≈ gr[1] atol = 1e-12
                @test dX ≈ gr[2] atol = 1e-12
            end
        end
    end
end

@testset "device PSF nodes are shared between identical models" begin
    g(f) = GriddedPSFModel([gauss_node(f), gauss_node(f + 0.2), gauss_node(f + 0.1), gauss_node(f + 0.4)], [0.0, 0.0, 80.0, 80.0], [0.0, 80.0, 0.0, 80.0])
    A = g(2.0); psfs = [A, deepcopy(A), g(2.6), A]; offs = [(0.0, 0.0), (5.0, -3.0), (0.0, 0.0), (-4.0, 7.0)]
    d = J.device_psf(J.KA.CPU(), Float64, psfs, offs)
    @test size(d.nodes, 3) == 8                        # A once (shared by images 1, 2, 4), the 2.6 model once
    @test d.ig[:, :, 1] == d.ig[:, :, 2] == d.ig[:, :, 4] && d.ig[:, :, 3] != d.ig[:, :, 1]
    # every image still evaluates its own host model, at its own offset
    for e in eachindex(psfs), (Y, X) in ((10.3, 20.7), (35.5, 31.25))
        ctx = J.psf_context(d, e, Y, X)
        m = CrowdPhot.ConstructionBase.setproperties(psfs[e], (; y = Y + offs[e][1], x = X + offs[e][2], flux = 1.0, bkg = 0.0))
        for i in round(Int, Y) .+ (-2:2), j in round(Int, X) .+ (-2:2)
            @test J.psf_value(d, ctx, i, j, Y, X) ≈ evaluate_fg(m, i + offs[e][1], j + offs[e][2])[1] atol = 1e-14
        end
    end
end

@testset "render" begin
    for gridded in (false, true)
        s = two_image_scene(; gridded, model_rad = 6)
        fp = J.footprint(s.sc, s.θ, s.rt)
        model = zeros(length(s.sc.data))
        J.render!(model, s.sc, s.θ, fp)
        for e in 1:2
            ref = zeros(s.sc.dims[e]); off = s.imgs[e].origin
            for k in axes(s.θ, 2)
                y, x, _ = s.sc.maps[e](s.θ[1, k], s.θ[2, k])
                a, b = round(Int, y), round(Int, x)
                f = s.imgs[e].flux_scale * s.θ[2 + e, k]
                m = gridded ? CrowdPhot.ConstructionBase.setproperties(s.psfs[e], (; y = y + off[1], x = x + off[2], flux = f, bkg = 0.0)) :
                    CircularGaussianPRF(y = y, x = x, fwhm = s.psfs[e].fwhm, flux = f, bkg = 0)
                for j in max(1, b - 6):min(s.sc.dims[e][2], b + 6), i in max(1, a - 6):min(s.sc.dims[e][1], a + 6)
                    ref[i, j] += gridded ? evaluate(m, i + off[1], j + off[2]) : evaluate(m, i, j)
                end
            end
            @test J.image_view(s.sc, model, e) ≈ ref rtol = 1e-8
        end
        # the GPU render adds each pixel's sources in the CPU's order: bitwise equal, except that the
        # CPU's constant-weight filter for gridded PSFs rounds differently
        tiles = J.render_tiles!(zeros(length(s.sc.data)), J.RenderOp(s.θ, s.sc.dev), s.sc, fp)
        @test gridded ? isapprox(tiles, model; rtol = 1e-12) : tiles == model
    end
    # a crowded field: tiles with more sources than one batch (TILE_G)
    s = two_image_scene(; gridded = true, model_rad = 8)
    rng = StableRNG(11); θ = vcat(rand(rng, 2, 3000) .* 30 .+ 45, exp.(randn(rng, 2, 3000) .+ 4))
    fp = J.footprint(s.sc, θ, s.rt)
    @test J.tile_bins(s.sc, fp).nb > 1
    model = zeros(length(s.sc.data)); J.render!(model, s.sc, θ, fp)
    tiles = J.render_tiles!(zeros(length(s.sc.data)), J.RenderOp(θ, s.sc.dev), s.sc, fp)
    @test tiles ≈ model rtol = 1e-12
    # the stamp buffer filled band by band, one tile column per band: boxes cross every band edge
    @test J.render_tiles!(zeros(length(s.sc.data)), J.RenderOp(θ, s.sc.dev), s.sc, fp; words = 1) == tiles
    # sources over and beyond the whole frame: boxes clipped at the image edges or off the images
    θe = vcat(rand(rng, 2, 400) .* 130 .- 5, exp.(randn(rng, 2, 400) .+ 4))
    fpe = J.footprint(s.sc, θe, s.rt); me = zeros(length(s.sc.data)); J.render!(me, s.sc, θe, fpe)
    te = J.render_tiles!(zeros(length(s.sc.data)), J.RenderOp(θe, s.sc.dev), s.sc, fpe)
    @test te ≈ me rtol = 1e-12
    @test J.render_tiles!(zeros(length(s.sc.data)), J.RenderOp(θe, s.sc.dev), s.sc, fpe; words = 1) == te
    # the CPU's constant-weight filter at any integer oversampling, boxes within and beyond the nodes
    # (41 nodes: 10 pixels at os = 4), against the per-pixel evaluation
    for os in 1:5, model_rad in (3, 25)
        s = two_image_scene(; gridded = true, model_rad, os)
        fp = J.footprint(s.sc, θe, s.rt); m = zeros(length(s.sc.data)); J.render!(m, s.sc, θe, fp)
        @test m ≈ J.render_tiles!(zeros(length(s.sc.data)), J.RenderOp(θe, s.sc.dev), s.sc, fp) rtol = 1e-12
        # every row chunking (thread count) gives the same bits
        @test all(n -> J.render_rows_cw!(zeros(length(s.sc.data)), J.RenderOp(θe, s.sc.dev), s.sc, fp, n) == m, (1, 7, 64))
    end
end

# Dense equilibration-undone H from a Linearization (host arrays).
function dense_H(lin)
    P, N = size(lin.g)
    Hd = Array(lin.Hd); Ho = Array(lin.Ho); D = vec(Array(lin.D)); ptr = Array(lin.pat.ptr); nbr = Array(lin.pat.nbr)
    H = zeros(P * N, P * N)
    blk(s) = (s - 1) * P + 1:s * P
    for s in 1:N; H[blk(s), blk(s)] .= Hd[:, :, s]; end
    for i in 1:N, q in ptr[i]:(ptr[i + 1] - 1)
        H[blk(i), blk(nbr[q])] .= Ho[:, :, q]; H[blk(nbr[q]), blk(i)] .= Ho[:, :, q]'
    end
    return D .* H .* D'
end

@testset "linearization matches finite differences" begin
    # model_rad = fit_rad: the Jacobian covers the whole rendered box, so J' J is the exact H.
    s = two_image_scene(; gridded = true, model_rad = 3)
    rng = StableRNG(9)
    s.sc.data .= randn(rng, length(s.sc.data)) .* 5
    work = J.LinearizeWork(s.sc)
    lin = J.linearize(s.sc, s.θ, s.rt, work; fit_rad = 3)
    sw = sqrt.(s.sc.weight) .* work.mask
    wmodel(θ) = (m = zeros(length(s.sc.data)); J.render!(m, s.sc, θ, lin.fp); sw .* m)
    r0 = wmodel(s.θ) .- sw .* s.sc.data
    @test lin.cost ≈ sum(abs2, r0)
    Jd = zeros(length(s.sc.data), length(s.θ))
    for k in eachindex(s.θ)
        h = mod1(k, 4) <= 2 ? 1e-5 : 1e-3
        tp = copy(s.θ); tp[k] += h; tm = copy(s.θ); tm[k] -= h
        Jd[:, k] .= (wmodel(tp) .- wmodel(tm)) ./ 2h
    end
    @test vec(Array(lin.g)) ≈ Jd' * r0 rtol = 1e-7
    @test dense_H(lin) ≈ Jd' * Jd rtol = 1e-7
    # a step much shorter than Gauss-Newton's (λ = 1e3): the gain ratio, actual / predicted cost change, is 1
    r = J.fit_pass(s.sc, s.θ, s.rt, J.JointFitOptions(max_trials = 1), 1e3; work)
    @test r.stats.gain_first ≈ 1 atol = 1e-3
    @test r.stats.gain_last == r.stats.gain_first
    # the flux cap is only a fallback for a rejected trial: an accepted first trial is the same with or without it
    rc = J.fit_pass(s.sc, s.θ, s.rt, J.JointFitOptions(max_trials = 1, max_flux_step = 1e-3), 1e3; work)
    @test rc.θ == r.θ && rc.stats.n_capped == 0 && r.stats.n_capped == 0
end

@testset "CG past convergence" begin
    # with H̃ = 0, CG solves λ x = -g ./ D in one iteration; the remaining fixed iterations meet p = 0 and must
    # not divide 0 by 0 (a residual that underflowed did on Metal, which flushes subnormals to zero)
    s = two_image_scene()
    lin = J.linearize(s.sc, s.θ, s.rt, J.LinearizeWork(s.sc); fit_rad = 3)
    fill!(lin.Hd, 0); fill!(lin.Ho, 0)
    P, N = size(lin.D)
    x = J.cg!(J.CGWork(s.sc.backend, Float64, P * N, N), lin, 2.0, 10, s.sc.backend)
    @test all(isfinite, x) && x ≈ -vec(lin.g ./ lin.D) ./ 2
end

@testset "flux step cap" begin
    # two sources (u, v, two band fluxes): each band's step capped at 10σ (σ = 1/√hdiag: 1, and 5 for source 2's second band),
    # positions as before (max_step), and no cap where a band has no data (hdiag = 0)
    θ = [10.0 20.0; 10.0 20.0; 100.0 1.0; 50.0 -2.0]
    x = vec([0.5 0.2; 0.0 0.0; 500.0 8.0; -80.0 -70.0])
    D = ones(4, 2); hdiag = [1.0 1.0; 1.0 1.0; 1.0 1.0; 1.0 0.04]; θc = similar(θ)
    J.launch!(J.step_kernel!, J.KA.CPU(), 2, θc, θ, x, D, 1.0, hdiag, 10.0)
    @test θc ≈ [10.5 20.2; 10.0 20.0; 110.0 9.0; 40.0 -52.0]
    J.launch!(J.step_kernel!, J.KA.CPU(), 2, θc, θ, x, D, 1.0, [1.0 1.0; 1.0 1.0; 0.0 1.0; 1.0 1.0], 10.0)
    @test θc[3, 1] ≈ 600.0
    J.launch!(J.step_kernel!, J.KA.CPU(), 2, θc, θ, x, D, 1.0, hdiag, Inf)
    @test θc ≈ θ .+ reshape(x, 4, 2)
    s = two_image_scene(); imgs, frame = s.imgs, s.frame
    @test_throws "max_flux_step must be > 0, got 0.0" fit_joint_multipass(imgs, frame; options = JointLoopOptions(fit = J.JointFitOptions(max_flux_step = 0)))
end

@testset "grad_support = :model is the cost's gradient and own curvature" begin
    # automatic model radii reach beyond fit_rad: the cost sees each source's light out to its model radius, :fit's
    # gradient and own H block only its stamp, :model's the whole box within the cost's mask
    s = two_image_scene(; gridded = true)
    rng = StableRNG(9)
    s.sc.data .= randn(rng, length(s.sc.data)) .* 5
    work = J.LinearizeWork(s.sc)
    lin = J.linearize(s.sc, s.θ, s.rt, work; fit_rad = 3, grad_support = :model)
    @test maximum(Array(lin.fp.mR)) > 3
    sw = sqrt.(s.sc.weight) .* work.mask
    wmodel(θ) = (m = zeros(length(s.sc.data)); J.render!(m, s.sc, θ, lin.fp); sw .* m)
    r0 = wmodel(s.θ) .- sw .* s.sc.data
    Jd = zeros(length(s.sc.data), length(s.θ))
    for k in eachindex(s.θ)
        h = mod1(k, 4) <= 2 ? 1e-5 : 1e-3
        tp = copy(s.θ); tp[k] += h; tm = copy(s.θ); tm[k] -= h
        Jd[:, k] .= (wmodel(tp) .- wmodel(tm)) ./ 2h
    end
    @test vec(Array(lin.g)) ≈ Jd' * r0 rtol = 1e-7
    lf = J.linearize(s.sc, s.θ, s.rt, work; fit_rad = 3)
    @test !isapprox(vec(Array(lf.g)), Jd' * r0; rtol = 1e-3)
    @test lf.cost == lin.cost
    # own blocks: Jᵀ J of the source's own columns (sources whose model box covers their stamp in every image: a stamp
    # reaching past the rendered box holds pixels the model does not); pair blocks as :fit's
    H, Hf, Hfd = dense_H(lin), dense_H(lf), Jd' * Jd
    P, N = size(lin.g); mR = Array(lin.fp.mR); blk(i) = (i - 1) * P + 1:i * P
    full = [all(r -> r == 0 || r >= 3, mR[i, :]) for i in 1:N]
    @test count(full) > N ÷ 2
    @test all(i -> isapprox(H[blk(i), blk(i)], Hfd[blk(i), blk(i)]; rtol = 1e-7), findall(full))
    @test !all(i -> isapprox(Hf[blk(i), blk(i)], Hfd[blk(i), blk(i)]; rtol = 1e-6), findall(full))   # Gaussian wings: ~1e-5
    for i in 1:N; H[blk(i), blk(i)] .= 0; Hf[blk(i), blk(i)] .= 0; end
    @test H ≈ Hf rtol = 1e-12
    r = J.fit_pass(s.sc, s.θ, s.rt, J.JointFitOptions(max_trials = 1, grad_support = :model), 1e3; work)
    @test r.stats.gain_first ≈ 1 atol = 1e-3
    @test_throws "grad_support must be :fit or :model, got :all" J.linearize(s.sc, s.θ, s.rt, work; fit_rad = 3, grad_support = :all)
end

@testset "noiseless convergence" begin
    s = two_image_scene(; model_rad = 3)     # fixed radii: the data are rendered with the fit's own boxes
    rng = StableRNG(2)
    θt = s.θ .+ vcat(0.3 .* randn(rng, 2, size(s.θ, 2)), 0.2 .* s.θ[3:4, :] .* randn(rng, 2, size(s.θ, 2)))
    rt = s.rt
    J.render!(s.sc.data, s.sc, θt, J.footprint(s.sc, θt, rt))
    o = J.JointFitOptions()
    θ = s.θ; λ = o.damping_init; work = J.LinearizeWork(s.sc); r = nothing
    for _ in 1:15
        r = J.fit_pass(s.sc, θ, rt, o, λ; work)
        θ = r.θ; λ = r.damping
    end
    @test maximum(abs, θ[1:2, :] .- θt[1:2, :]) < 1e-8
    obs = Array(r.lin.hdiag)[3:4, :] .> 0            # bands a source has data in
    @test maximum(abs.(θ[3:4, :] ./ θt[3:4, :] .- 1)[obs]) < 1e-8
end

@testset "one image reproduces the single-image fitter" begin
    rng = StableRNG(11); ny, nx = 90, 100; N = 40
    frame = TanGrid(80.0, -69.0, 0.11, ny, nx)
    psf = CircularGaussianPRF(y = 0, x = 0, fwhm = 2.4, flux = 1, bkg = 0)
    yt = rand(rng, N) .* (ny - 10) .+ 5; xt = rand(rng, N) .* (nx - 10) .+ 5; ft = exp.(randn(rng, N) .+ 6.5)
    img = simulate_image((ny, nx), psf, (; y = yt, x = xt, flux = ft); background = 0.0, noise = :none, model_radius = 15)
    img .+= 3 .* randn(rng, ny, nx); w = fill(1 / 9, ny, nx)
    y0 = yt .+ 0.3 .* randn(rng, N); x0 = xt .+ 0.3 .* randn(rng, N); f0 = ft .* (1 .+ 0.2 .* randn(rng, N))
    fitter = CrowdPhot.SimultaneousFitter{Float64}(:lsqr, 1, 10, 1e-12, 8, 1e-3, 10.0, 10.0, 1e-12, 1e12, 8)
    plan = CrowdPhot.FitPlan(psf, (; bkg = 0.0, fwhm = 2.4))
    cat = CrowdPhot.Catalog{Float64}((; y = y0, x = x0, flux = f0), psf)
    o = (; R_fit = 3, R_cap = 30, model_rad = :auto, model_rad_nsigma = 1.0, max_step = 1.0)   # the single-image fitter's internal names
    λ = 1e-3
    for pass in 1:4
        r = CrowdPhot.fit_pass(fitter, vec(img), vec(w), CrowdPhot.stamp_geometry(cat, vec(w), 3, ny, nx), cat, psf, plan, o, λ; ny, nx, pass)
        cat = r.catalog; λ = r.state
    end
    # identity sky map: frame position (u, v) is pixel (y, x)
    sc = JointScene([JointImage(img, w, psf, (y, x) -> grid_to_world(frame, y, x); band = :F)], frame)
    θ = permutedims(hcat(y0, x0, f0)); rt = J.RadiusTable(sc, [psf], [w]; fit_rad = 3, model_rad_max = 30)
    oj = J.JointFitOptions(); λj = oj.damping_init; work = J.LinearizeWork(sc)
    for _ in 1:4
        r = J.fit_pass(sc, θ, rt, oj, λj; work); θ = r.θ; λj = r.damping
    end
    # the single-image catalog is spatially sorted; match by position
    k = [argmin((cat.y .- θ[1, s]) .^ 2 .+ (cat.x .- θ[2, s]) .^ 2) for s in 1:N]
    @test sort(k) == 1:N
    # LSQR there, CG here: equal in exact arithmetic
    @test maximum(hypot.(θ[1, :] .- cat.y[k], θ[2, :] .- cat.x[k])) < 1e-6
    @test maximum(abs, θ[3, :] ./ cat.flux[k] .- 1) < 1e-6
end

@testset "cost! matches the direct sum" begin
    s = two_image_scene()
    rng = StableRNG(9); n = length(s.sc.data)
    model = randn(rng, n); mask = rand(rng, Bool, n); copyto!(s.sc.data, randn(rng, n)); s.sc.weight .= rand(rng, n)
    buf = zeros(n)
    c = J.cost!(buf, s.sc, model, mask, J.cost_parts(J.KA.CPU(), Float64))
    ref = ifelse.(mask, sqrt.(s.sc.weight) .* (model .- s.sc.data), 0.0)
    @test buf == ref
    @test c ≈ sum(abs2, ref) rtol = 1e-12
    # with a background the fit data is data - bkg
    bkg = randn(rng, n)
    c = J.cost!(buf, s.sc, model, mask, J.cost_parts(J.KA.CPU(), Float64), bkg)
    ref = ifelse.(mask, sqrt.(s.sc.weight) .* (model .- (s.sc.data .- bkg)), 0.0)
    @test buf == ref
    @test c ≈ sum(abs2, ref) rtol = 1e-12
end

@testset "marginal_covariances and marginal_errors match a dense reference" begin
    s = two_image_scene()
    lin = J.linearize(s.sc, s.θ, s.rt, J.LinearizeWork(s.sc); fit_rad = 3)
    h = J.HostH(lin)
    P, N = size(h.D)
    act(b) = [p for p in 1:P if h.hdiag[p, b] > 0]
    blk(b, c) = (B = J.hblock(h, b, c); B === nothing ? zeros(length(act(b)), length(act(c))) : B[act(b), act(c)])
    for k in (0, 2, 8)
        Σ = J.marginal_covariances(h; k); σ = J.marginal_errors(h; k)
        # from the linearization itself, and in batches of one source and of a few: the same Σ
        @test isequal(J.marginal_covariances(lin; k), Σ)
        @test isequal(J.marginal_covariances(lin; k, batch_bytes = 1), Σ) && isequal(J.marginal_covariances(h; k, batch_bytes = 7 * 25 * 45 * 8), Σ)
        for a in 1:N
            A = act(a)
            isempty(A) && continue
            # the k neighbors most strongly coupled over a's parameters, then the inverse of the dense submatrix
            cand = [[(h.nbr[q], sum(abs2, h.Ho[A, :, q])) for q in h.ptr[a]:(h.ptr[a + 1] - 1)];
                    [(h.row[h.cslot[t]], sum(abs2, h.Ho[:, A, h.cslot[t]])) for t in h.cptr[a]:(h.cptr[a + 1] - 1)]]
            nb = first.(sort(filter(c -> c[2] > 0, cand); by = c -> -c[2]))
            srcs = [nb[1:min(k, end)]; a]
            M = reduce(vcat, [reduce(hcat, [blk(b, c) for c in srcs]) for b in srcs])
            t = sum(diag(M)); for i in axes(M, 1); M[i, i] += 1e-12 * t; end
            I = (size(M, 1) - length(A) + 1):size(M, 1)
            ref = inv(M)[I, I] ./ (h.D[A, a] * h.D[A, a]')
            @test Σ[A, A, a] ≈ ref rtol = 1e-8
            @test σ[A, a] ≈ sqrt.(diag(ref)) rtol = 1e-8
            @test all(isnan, Σ[setdiff(1:P, A), :, a]) && all(isnan, Σ[:, setdiff(1:P, A), a])
        end
    end
    # a Float32 H (a GPU run's) is factored in Float64: a near-duplicate pair makes its blocks nearly
    # singular, where a Float32 factorization gave errors off by up to ~1e4
    sc32 = JointScene(s.imgs, s.frame; T = Float32)
    rt32 = J.RadiusTable(sc32, s.psfs, [im.weight for im in s.imgs]; fit_rad = 3, model_rad_max = 30)
    θ = Float32.(hcat(s.θ, s.θ[:, 1] .+ [0.03, 0.02, 0, 0]))
    h32 = J.HostH(J.linearize(sc32, θ, rt32, J.LinearizeWork(sc32); fit_rad = 3))
    h64 = J.HostH(Float64.(h32.Hd), Float64.(h32.Ho), Float64.(h32.D), Float64.(h32.hdiag), h32.ptr, h32.nbr, h32.cptr, h32.cslot, h32.row)
    σ32 = J.marginal_errors(h32; k = 8); σ64 = J.marginal_errors(h64; k = 8)
    k = isfinite.(σ64)
    @test eltype(σ32) == Float64 && isfinite.(σ32) == k
    @test σ32[k] ≈ σ64[k] rtol = 1e-10
    # a coupling whose square underflows Float32 (1e-30) still makes a neighbor, as in Float64, beside a far stronger
    # pair (0.5) elsewhere: the singular own blocks' covariances depend on the neighbor count, through the ridge (twice
    # as large without the scores' per-source scale)
    function hp(T)
        Hd = cat(ones(T, 3, 3, 2), 2 .* repeat(Matrix{T}(I, 3, 3), 1, 1, 2); dims = 3); Ho = cat(fill(T(1e-30), 3, 3), T(0.5) .* Matrix{T}(I, 3, 3); dims = 3)
        J.HostH(Hd, Ho, ones(T, 3, 4), ones(T, 3, 4), Int32[1, 2, 2, 3, 3], Int32[2, 4], Int32[1, 1, 2, 2, 3], Int32[1, 2], Int32[1, 3])
    end
    @test J.marginal_covariances(hp(Float32); k = 1) ≈ J.marginal_covariances(hp(Float64); k = 1) rtol = 1e-6
end

@testset "CPU kernels do not allocate per pixel" begin
    # A dynamic workgroup size or a type-unstable kernel allocates in the hot loop; launches
    # themselves allocate only per task.
    s = two_image_scene()
    rng = StableRNG(4); N = 1000
    θ = vcat(rand(rng, 2, N) .* 50 .+ 35, exp.(randn(rng, 2, N) .+ 6))
    fp = J.footprint(s.sc, θ, s.rt)
    model = zeros(length(s.sc.data))
    J.render!(model, s.sc, θ, fp)
    @test (@allocated J.render!(model, s.sc, θ, fp)) < 200_000
    work = J.LinearizeWork(s.sc)
    lin = J.linearize(s.sc, θ, s.rt, work; fit_rad = 3)
    # KA 0.10's PoCL CPU backend compiles a kernel's unchecked variant on its second launch with a partial workgroup
    J.linearize(s.sc, θ, s.rt, work; fit_rad = 3)
    # dominated by the H blocks it returns
    @test (@allocated J.linearize(s.sc, θ, s.rt, work; fit_rad = 3)) < 3 * (sizeof(lin.Ho) + sizeof(lin.Hd)) + 5_000_000
end

@testset "joint detection" begin
    s = two_image_scene()
    rng = StableRNG(21)
    psfs = [im.psf for im in s.imgs]; offs = [im.origin for im in s.imgs]
    det = JointDetectionOptions(detection_oversampling = 2)
    jd = J.JointDetection(s.sc, psfs, offs, det)
    # Pure noise with unit inverse variance: ν is N(0, 1) under the null.
    noise = randn(rng, length(s.sc.data))
    m = J.joint_maps(jd, s.sc, noise, s.sc.weight)
    ν = filter(isfinite, Array(m.ν))
    # neighboring nodes are correlated, so loose bounds
    @test abs(sum(ν) / length(ν)) < 0.15
    @test 0.8 < sqrt(sum(abs2, ν) / length(ν)) < 1.2
    # joint_point at grid nodes reproduces the map, and returns the per-band fluxes of a star
    θ1 = [60.0; 55.0; 3000.0; 1500.0;;]
    fp = J.footprint(s.sc, θ1, s.rt)
    data = zeros(length(s.sc.data)); J.render!(data, s.sc, θ1, fp)
    m = J.joint_maps(jd, s.sc, data .+ 0.01 .* noise, s.sc.weight)
    nodes = [(119, 109), (120, 110), (121, 111)]           # grid nodes around the star (K = 2)
    uv = reduce(hcat, [collect(J.node_frame(r, c, 2, Float64)) for (r, c) in nodes])
    jp = J.joint_point(jd, s.sc, data .+ 0.01 .* noise, s.sc.weight, uv)
    @test jp[1, :] ≈ [Array(m.ν)[r, c] for (r, c) in nodes]
    # at the star's exact position the seed fluxes are its band fluxes (noise is negligible)
    jp = J.joint_point(jd, s.sc, data, s.sc.weight, θ1[1:2, :])
    @test jp[4:5, 1] ≈ θ1[3:4, 1] rtol = 0.02
    # the seeds' detector is the same detection without the local level: a star on a negative residual (an
    # over-subtracted neighbor's wing) keeps its flux with the level, and the seed without it reads the dip
    jd0 = J._without_level(jd)
    @test Array(J.joint_point(jd0, s.sc, data, s.sc.weight, θ1[1:2, :])) ≈
          Array(J.joint_point(J.JointDetection(s.sc, psfs, offs, JointDetectionOptions(detection_oversampling = 2, level = false)), s.sc, data, s.sc.weight, θ1[1:2, :]))
    dip = data .- 0.05 * maximum(data)
    @test Array(J.joint_point(jd, s.sc, dip, s.sc.weight, θ1[1:2, :]))[4:5, 1] ≈ θ1[3:4, 1] rtol = 0.02
    @test all(Array(J.joint_point(jd0, s.sc, dip, s.sc.weight, θ1[1:2, :]))[4:5, 1] .< 0.95 .* θ1[3:4, 1])
    # blend_terms: a star's own rendered model holds its light in its pixel, so the gate's two sides
    # agree there (up to the bank's phase steps); the model side scales with the model, clamped at 0
    bt = J.blend_terms(jd, s.sc, data, s.sc.weight, θ1[1:2, :], θ1[3:4, :])
    @test bt[1, 1] ≈ bt[2, 1] rtol = 0.02
    @test J.blend_terms(jd, s.sc, 2 .* data, s.sc.weight, θ1[1:2, :], θ1[3:4, :])[1:2, 1] ≈ [bt[1, 1], 2 * bt[2, 1]]
    @test J.blend_terms(jd, s.sc, -data, s.sc.weight, θ1[1:2, :], θ1[3:4, :])[2, 1] == 0
    # both images count; with the star's pixel masked in every image both still do, weighted equally (by their band
    # weights alone): the model is rendered in masked pixels too, so a fitted star's core still gates its fragments
    @test bt[3, 1] == 2
    bt0 = J.blend_terms(jd, s.sc, data, zero(s.sc.weight), θ1[1:2, :], θ1[3:4, :])
    @test bt0[3, 1] == 2 && bt0[2, 1] > 0
    @test bt0[1, 1] ≈ bt0[2, 1] rtol = 0.02
    # where no image covers the position, nothing counts (the loop then does not gate)
    @test J.blend_terms(jd, s.sc, data, s.sc.weight, [-50.0; -50.0;;], θ1[3:4, :])[:, 1] == [0, 0, 0]
    # the peak of the map sits on the star
    pk = J.find_peaks((; ν = Array(m.ν), snm = Array(m.snm)); floor = 5.0, dedup = 3.0)
    @test length(pk.y) >= 1
    i = argmax(pk.ν)
    @test hypot((pk.y[i] - 0.5) / 2 + 0.5 - 60, (pk.x[i] - 0.5) / 2 + 0.5 - 55) < 0.2
    # the wing template peaks at 1 on the star and the gate keeps an isolated star
    tm = J.wing_template(jd, s.sc, ones(2))
    @test tm.W[tm.h + 1, tm.h + 1] ≈ 1
    @test J.wing_gate(pk, tm)[i]
    # no image covers the frame center: the star moves to the best-covered point (at the
    # center it would see no image, and the peak would be NaN; offsets off these small images are)
    imgs = [JointImage(zeros(40, 40), ones(40, 40), s.psfs[1], affine_sky(s.frame, 0.0, t); band = :A) for t in ([5.0, 5.0], [10.0, 10.0])]
    sc = JointScene(imgs, s.frame)
    tm = J.wing_template(J.JointDetection(sc, [im.psf for im in imgs], [im.origin for im in imgs], det), sc, ones(2))
    @test tm.W[tm.h + 1, tm.h + 1] ≈ 1
    # an image smaller than the coarse grid's spacing (72 frame px here), between its points: a detector's corner in a
    # large tile is still found
    big = TanGrid(80.0, -69.0, 0.11, 1200, 1200)
    small = [JointImage(zeros(40, 40), ones(40, 40), s.psfs[1], affine_sky(big, 0.0, [35.0, 35.0]); band = :A)]
    sc = JointScene(small, big)
    tm = J.wing_template(J.JointDetection(sc, [im.psf for im in small], [im.origin for im in small], det), sc, ones(1))
    @test tm.W[tm.h + 1, tm.h + 1] ≈ 1
    # rotated 45 degrees and centered at (5, 60) or (5, 70), mostly off the frame: its map's box, with the fitting margin,
    # is not all image, and its part of the frame is a sliver
    for t in ([5.0, 31.0], [5.0, 41.0])
        small = [JointImage(zeros(40, 40), ones(40, 40), s.psfs[1], affine_sky(big, 45.0, t); band = :A)]
        sc = JointScene(small, big)
        tm = J.wing_template(J.JointDetection(sc, [im.psf for im in small], [im.origin for im in small], det), sc, ones(1))
        @test tm.W[tm.h + 1, tm.h + 1] ≈ 1
    end
    # a NaN template offset predicts nothing instead of gating the fainter peak
    W = fill(NaN, 5, 5); W[3, 3] = 1.0; W[3, 5] = 0.1
    two(y2, x2) = J.wing_gate((; y = [10.0, y2], x = [10.0, x2], ν = [100.0, 15.0]), (; W, h = 2, K = 1); rcore = 0.5)
    @test two(12.0, 10.0) == [true, true]           # offset (2, 0): NaN, kept
    @test two(10.0, 12.0) == [true, false]          # offset (0, 2): 15 < 2 * 100 * 0.1, gated
    # in a masked core only the first peak in pk's order (find_peaks': the most significant) is kept, not the largest ν,
    # which a saturated star's own peak need not have; peaks in no core, or in different cores, are kept
    @test J.one_per_core(Int32[0, 0, 1, 2]) == [true, true, true, true]
    @test J.one_per_core(Int32[1, 0, 1, 2, 1, 2]) == [true, true, false, true, false, false]
end

@testset "masked cores" begin
    # three images of one band on one frame: a disc masked in all of them (a saturated core), a pixel masked in one only
    # (a defect a dither moves off), and a disc masked in two of the three (a core that saturates in two)
    frame = TanGrid(80.0, -69.0, 0.11, 60, 60)
    w = [ones(50, 50) for _ in 1:3]
    for (k, wk) in enumerate(w), i in 1:50, j in 1:50
        hypot(i - 15, j - 15) <= 3 && (wk[i, j] = 0)                     # disc A, every image
        k <= 2 && hypot(i - 35, j - 30) <= 2 && (wk[i, j] = 0)            # disc B, two of three
        k == 1 && (i, j) == (40, 10) && (wk[i, j] = 0)                    # one pixel, one image
    end
    psf = CircularGaussianPRF(y = 0, x = 0, fwhm = 2.0, flux = 1, bkg = 0)
    imgs = [JointImage(zeros(50, 50), w[k], psf, affine_sky(frame, 0.0, [5.0, 5.0]); band = :A) for k in 1:3]
    sc = JointScene(imgs, frame)
    cores = J.masked_cores(sc)
    # frame (u, v) = image (y, x) + (5, 5): disc A about (20, 20), disc B about (40, 35)
    a = J.core_of(cores, 20.0, 20.0); b = J.core_of(cores, 40.0, 35.0)
    @test a != 0 && b != 0 && a != b && length(unique(values(cores))) == 2
    @test count(==(a), values(cores)) == count(p -> hypot(p[1] - 15, p[2] - 15) <= 3, Iterators.product(1:50, 1:50))
    @test J.core_of(cores, 45.0, 15.0) == 0                                # the one-image defect is no core
    @test J.core_of(cores, 24.0, 20.0) == a && J.core_of(cores, 25.0, 20.0) == 0   # a core's edge: its neighbors, no farther
    # an image with no masked pixel has no core
    @test isempty(J.masked_cores(JointScene([JointImage(zeros(50, 50), ones(50, 50), psf, affine_sky(frame, 0.0, [5.0, 5.0]); band = :A)], frame)))
end

@testset "detection banks are shared between images with identical inputs" begin
    frame = TanGrid(80.0, -69.0, 0.11, 120, 120)
    g(f) = GriddedPSFModel([gauss_node(f), gauss_node(f + 0.2), gauss_node(f + 0.1), gauss_node(f + 0.4)], [0.0, 0.0, 80.0, 80.0], [0.0, 80.0, 0.0, 80.0])
    A = g(2.0); A2 = deepcopy(A); A2.psfs[3].data[20, 21] *= 1 + 1e-6
    @test J._same_content(A, deepcopy(A)) && !J._same_content(A, A2) && !J._same_content(A, g(2.6))
    # unit_psf drops position, flux and background; any shape parameter splits
    gp(; fwhm = 2.0, kw...) = CircularGaussianPRF(; y = 0, x = 0, fwhm, flux = 1, bkg = 0, kw...)
    @test J._same_content(J.unit_psf(gp(y = 5, x = 3, flux = 9, bkg = 1), 0, 0), J.unit_psf(gp(), 0, 0))
    @test !J._same_content(gp(), gp(fwhm = 2.0 + 1e-12))
    # (psf, dims, origin): images 1 and 2 share; 3-6 each differ from 1 in one input
    spec = [(A, (60, 64), (0, 0)), (deepcopy(A), (60, 64), (0, 0)), (A, (60, 64), (5, -3)), (A2, (60, 64), (0, 0)), (g(2.6), (60, 64), (0, 0)), (A, (64, 60), (0, 0))]
    imgs = [JointImage(zeros(d), ones(d), p, affine_sky(frame, 0.0, [30.0, 30.0]); band = :A, flux_scale = 1.0, origin = o) for (p, d, o) in spec]
    nr = 2; det = JointDetectionOptions(psf_regions = nr)
    bk = J.DeviceBanks(JointScene(imgs, frame), [im.psf for im in imgs], [im.origin for im in imgs], det)
    @test length(bk.h) == 5 * nr^2
    @test bk.reg[1, 1] == bk.reg[1, 2] && allunique(bk.reg[1, 2:6])
    # every region of every image reads exactly the bank _bank builds for it
    for (e, im) in enumerate(imgs), j in 1:nr, i in 1:nr
        (ny, nx) = size(im.data); sy, sx = cld(ny, nr), cld(nx, nr)
        b = J._bank(im.psf, det, min((i - 0.5) * sy + 0.5, ny) + im.origin[1], min((j - 0.5) * sx + 0.5, nx) + im.origin[2])
        kb = J.bank_index(bk, e, (i - 1) * sy + 1, (j - 1) * sx + 1); r = bk.off[kb] .+ (1:length(b.P))
        @test bk.h[kb] == b.h && bk.P[r] == vec(b.P) && bk.c[r] == vec(b.c) && bk.cχ[r] == vec(b.cχ)
    end
end

# The two-pass form `image_terms` replaced (every pixel of the stamp square, sums about the
# aperture means from a first pass, weights divided per pixel): the reference for the one-pass form.
function reference_image_terms(data, iv, off, ny, nx, y::T, x::T, g::T, bk, kb, level::Bool, chi::Bool, μ::T) where {T}
    z = zero(T)
    py = unsafe_trunc(Int32, round(y)); px = unsafe_trunc(Int32, round(x))
    ((1 <= py <= ny) & (1 <= px <= nx)) || return z, z, z, z, z, z, z, false
    Q = bk.Q; ky = J.phase_index(y - T(py), Q); kx = J.phase_index(x - T(px), Q)
    h = bk.h[kb]; n = 2 * Int(h) + 1
    s0 = J.bank_entry(bk, kb, Int(h) + 1, Int(h) + 1, ky, kx)
    jr = max(Int32(1), px - h):min(Int32(nx), px + h); ir = max(Int32(1), py - h):min(Int32(ny), py + h)
    pbar = ebar = z
    if level
        F = Ep = G = z
        for j in jr, i in ir
            q = off + i + (j - 1) * ny; s = s0 + (i - py) + (j - px) * n
            w = iv[q]; c = T(bk.c[s]) / T(255)
            ((w > 0) & (c > 0)) || continue
            F += c * w; Ep += c * w * bk.P[s]; G += c * w * data[q]
        end
        F > 0 || return z, z, z, z, z, z, z, false
        pbar = Ep / F; ebar = G / F
    end
    N = Dd = V = A = Bx = Cc = dd = z
    for j in jr, i in ir
        q = off + i + (j - 1) * ny; w = iv[q]
        w > 0 || continue
        s = s0 + (i - py) + (j - px) * n; ev = data[q]
        pt = bk.P[s] - pbar; et = ev - ebar; c = T(bk.c[s]) / T(255)
        if c > 0
            N += c * w * pt * et; Dd += c * w * pt * pt; V += c * c * w * pt * pt
        end
        if chi
            cx = T(bk.cχ[s]) / T(255)
            if cx > 0
                wχ = cx / (1 / w + μ * max(ev, z)^2)
                A += wχ * et * et; Bx += wχ * et * pt; Cc += wχ * pt * pt; dd += cx
            end
        end
    end
    Dd > 0 || return z, z, z, z, z, z, z, false
    return g * N, g * g * Dd, g * g * V, A, -2g * Bx, g * g * Cc, dd - ifelse(level, one(T), z), true
end

@testset "image_terms matches the two-pass reference" begin
    s = two_image_scene()
    psfs = [im.psf for im in s.imgs]; offs = [im.origin for im in s.imgs]
    rng = StableRNG(17); n = length(s.sc.data)
    # a 1e4 pedestal, noise, and masked pixels whose data are NaN
    data = 1e4 .+ 30 .* randn(rng, n); iv = rand(rng, n) .+ 0.5
    bad = rand(rng, n) .< 0.05; iv[bad] .= 0; data[bad] .= NaN
    for method in (:dolphot, :matched_filter), level in (true, false)
        jd = J.JointDetection(s.sc, psfs, offs, JointDetectionOptions(; method, level))
        bk = jd.banks; chi = J.uses_chi(jd.det); μ = jd.det.model_error^2
        for e in 1:2, _ in 1:200
            ny, nx = s.sc.dims[e]
            y = 1 + (ny - 1) * rand(rng); x = 1 + (nx - 1) * rand(rng)
            kb = J.bank_index(bk, e, round(Int32, y), round(Int32, x))
            got = J.image_terms(data, iv, s.sc.offsets[e], ny, nx, y, x, 2.0, bk, kb, level, chi, μ)
            ref = reference_image_terms(data, iv, s.sc.offsets[e], ny, nx, y, x, 2.0, bk, kb, level, chi, μ)
            @test got[8] == ref[8]
            got[8] && @test all(isapprox(a, b; rtol = 1e-9, atol = 1e-9 * maximum(abs, ref[1:7])) for (a, b) in zip(got[1:7], ref[1:7]))
        end
    end
end

# The serial algorithm `find_peaks` replaced: CrowdPhot.findlocalmaxima, then refinement and dedup.
function serial_peaks(m; floor, dedup, border = 2)
    S = m.snm; ny, nx = size(S)
    Sf = map(v -> isfinite(v) ? Float64(v) : -Inf, S)
    pk = [p for p in CrowdPhot.findlocalmaxima(Sf; edges = false)
          if isfinite(m.ν[p]) && m.ν[p] >= floor && border < p[1] <= ny - border && border < p[2] <= nx - border]
    sort!(pk; by = p -> -Sf[p])
    y = Float64[]; x = Float64[]
    for p in pk
        i, j = Tuple(p); c = Sf[i, j]
        dy = (Sf[i + 1, j] - Sf[i - 1, j]) / (2 * (2c - Sf[i + 1, j] - Sf[i - 1, j]))
        dx = (Sf[i, j + 1] - Sf[i, j - 1]) / (2 * (2c - Sf[i, j + 1] - Sf[i, j - 1]))
        yy = i + clamp(isfinite(dy) ? dy : 0.0, -0.5, 0.5); xx = j + clamp(isfinite(dx) ? dx : 0.0, -0.5, 0.5)
        any(k -> (y[k] - yy)^2 + (x[k] - xx)^2 < dedup^2, eachindex(y)) && continue
        push!(y, yy); push!(x, xx)
    end
    return y, x
end

@testset "find_peaks matches the serial algorithm" begin
    rng = StableRNG(61)
    ν = randn(rng, 120, 90) .* 2
    for _ in 1:40                                    # bright blobs, some touching
        i, j = rand(rng, 3:118), rand(rng, 3:88)
        ν[max(1, i - 1):min(120, i + 1), max(1, j - 1):min(90, j + 1)] .+= 10 .+ 20rand(rng)
    end
    ν[rand(rng, 1:length(ν), 200)] .= NaN            # uncovered nodes
    snm = ν .* 0.8 .+ 0.3 .* randn(rng, size(ν))
    m = (; ν, snm)
    pk = J.find_peaks(m; floor = 5.0, dedup = 3.0)
    y, x = serial_peaks(m; floor = 5.0, dedup = 3.0)
    @test pk.y == y
    @test pk.x == x
    @test all(>=(5), pk.ν)
    @test isempty(J.find_peaks(m; floor = 1e9).y)
end

@testset "device pair pattern" begin
    rng = StableRNG(71); N = 400; h = 2.5
    θ = vcat(rand(rng, 2, N) .* 40, ones(1, N))
    θ[1, 7] = NaN; θ[2, 9] = Inf                      # sources with non-finite positions get no pairs
    pat = J.PairPattern(J.KA.CPU(), θ, h)
    # a frame-wide grid (as linearize uses) gives the same pattern, also with sources outside it
    for ext in ((40, 40), (25, 30))
        pf = J.PairPattern(J.KA.CPU(), θ, h; ext)
        @test pf.ptr == pat.ptr && pf.nbr == pat.nbr && pf.cptr == pat.cptr && pf.cslot == pat.cslot
    end
    ptr = pat.ptr; nbr = pat.nbr
    ref = [(i, j) for i in 1:N for j in (i + 1):N
           if all(isfinite, θ[1:2, i]) && all(isfinite, θ[1:2, j]) && abs(θ[1, j] - θ[1, i]) <= h && abs(θ[2, j] - θ[2, i]) <= h]
    got = [(i, Int(nbr[q])) for i in 1:N for q in ptr[i]:(ptr[i + 1] - 1)]
    @test got == ref                                   # same pairs, rows sorted
    @test pat.np == length(ref) && all(pat.row[q] == i for (q, (i, _)) in enumerate(got))
    # transposed index: column j lists, in increasing order, the slots whose neighbor is j
    for j in 1:N
        slots = pat.cslot[pat.cptr[j]:(pat.cptr[j + 1] - 1)]
        @test issorted(slots) && all(nbr[q] == j for q in slots)
        @test length(slots) == count(p -> p[2] == j, ref)
    end
end

@testset "pair_bounds drops only pairs whose fit stamps share no pixel in any image" begin
    s = two_image_scene(); R = 3                       # the second image is rotated 30 deg to the frame
    rng = StableRNG(12); N = 600
    θ = vcat(rand(rng, 2, N) .* 70 .+ 25, exp.(randn(rng, 2, N) .+ 6))
    h = J.pair_reach(s.sc, R)
    pset(p) = Set((i, Int(p.nbr[q])) for i in 1:N for q in p.ptr[i]:(p.ptr[i + 1] - 1))
    full = pset(J.PairPattern(J.KA.CPU(), θ, h)); cut = pset(J.PairPattern(J.KA.CPU(), θ, h; bounds = J.pair_bounds(s.sc, R)))
    @test cut ⊆ full && length(cut) < length(full)
    fp = J.footprint(s.sc, θ, s.rt)
    meet(i, j) = any(e -> fp.mR[i, e] > 0 && fp.mR[j, e] > 0 && abs(fp.ay[i, e] - fp.ay[j, e]) <= 2R && abs(fp.ax[i, e] - fp.ax[j, e]) <= 2R, 1:J.nimages(s.sc))
    @test !any(p -> meet(p...), setdiff(full, cut))
end

@testset "fit_joint_multipass end to end" begin
    # sparse two-band, two-dither field: stars recovered, errors calibrated
    frame = TanGrid(80.0, -69.0, 0.11, 120, 120)
    rng = StableRNG(31)
    N = 60
    θt = vcat(rand(rng, 2, N) .* 70 .+ 25, exp.(randn(rng, 2, N) .* 0.5 .+ 7.5))
    specs = [(0.0, [22.0, 25.0], :A, 2.0), (17.0, [30.0, 18.0], :A, 2.0), (40.0, [35.0, 24.0], :B, 2.6), (63.0, [27.0, 31.0], :B, 2.6)]
    sky = 30.0
    imgs = map(specs) do (ang, t, band, fwhm)
        psf = CircularGaussianPRF(y = 0, x = 0, fwhm = fwhm, flux = 1, bkg = 0)
        JointImage(zeros(80, 80), fill(1 / sky, 80, 80), psf, affine_sky(frame, ang, t); band)
    end
    sc = JointScene(imgs, frame)
    rt = J.RadiusTable(sc, [im.psf for im in imgs], [im.weight for im in imgs]; fit_rad = 3, model_rad_max = 30)
    model = zeros(length(sc.data)); J.render!(model, sc, θt, J.footprint(sc, θt, rt))
    imgs = map(enumerate(imgs)) do (e, im)
        d = J.image_view(sc, model, e) .+ sky .+ sqrt(sky) .* randn(rng, 80, 80)
        JointImage(d, im.weight, im.psf, im.to_sky; band = im.band)
    end
    R = fit_joint_multipass(imgs, frame)
    c = R.catalog
    @test R.bands == [:A, :B]
    # truth matching within 1 px
    idx = [argmin((θt[1, :] .- c.u[i]) .^ 2 .+ (θt[2, :] .- c.v[i]) .^ 2) for i in eachindex(c.u)]
    d = hypot.(θt[1, idx] .- c.u, θt[2, idx] .- c.v)
    tp = d .< 1
    covered = [any(e -> begin y, x, _ = sc.maps[e](θt[1, s], θt[2, s]); 3 < y < 78 && 3 < x < 78 end, 1:4) for s in 1:N]
    @test count(tp) >= 0.9 * count(covered)
    @test count(.!tp .& (c.significance .>= 5)) <= 1
    k = findall(tp .& isfinite.(c.flux_err_A))
    pull = (c.flux_A[k] .- θt[3, idx[k]]) ./ c.flux_err_A[k]
    # robust width: two truth pairs 0.1-0.3 px apart are fitted as one source with their summed flux
    @test 0.7 < 1.4826 * sort(abs.(pull))[cld(length(pull), 2)] < 1.3
    @test all(>(0), c.nimg)
    # the maps the fit used, one per image: the scene's, and each source's sky position through its image's to_sky
    @test length(R.maps) == length(imgs) && all(m -> m isa PolyMap, R.maps)
    @test all(e -> R.maps[e].cy == sc.maps[e].cy && R.maps[e].cx == sc.maps[e].cx, eachindex(imgs))
    let s = argmax(c.significance), (y, x, J) = R.maps[1](c.u[s], c.v[s])
        ra, dec = imgs[1].to_sky(y, x)
        @test abs(ra - c.ra[s]) * cosd(dec) * 3600 < 1e-3 && abs(dec - c.dec[s]) * 3600 < 1e-3      # milliarcsec
        @test size(J) == (2, 2) && abs(J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1]) > 0
    end
    @test length(R.history) >= 1
    # the stop rule: from pass 3, at most min_growth x catalog surviving new sources; 0 runs max_iter
    h = R.history
    @test R.converged == (length(h) >= 3 && h[end].n_new_surviving <= 0.01 * h[end].n_catalog)
    @test all(x -> x.pass < 3 || x.n_new_surviving > 0.01 * x.n_catalog, h[1:(end - 1)])
    @test length(fit_joint_multipass(imgs, frame; options = JointLoopOptions(max_iter = 3, min_growth = 0)).history) == 3
    # discard_passes: prune_snr_min = 40 prunes real stars from pass 2 on, whose re-detections the log blocks.
    # 0 turns the log off; with 1 a pass-2 prune blocks pass 3 (the runs agree through pass 3) and then expires, so
    # more pruned stars come back as new sources in passes 4-7 than under the permanent log.
    # Blend gate off: here it gates the re-detections before the log sees them
    ndisc(K) = (h = fit_joint_multipass(imgs, frame; options = JointLoopOptions(max_iter = 7, min_growth = 0, prune_snr_min = 40, discard_passes = K, blend_threshold = nothing)).history;
                ([get(x, :n_dup_disc, 0) for x in h], [x.n_new for x in h]))
    (dn, nn), (d0, _), (d1, n1) = ndisc(nothing), ndisc(0), ndisc(1)
    @test dn[3] > 0 && all(==(0), d0)
    @test d1[3] == dn[3] && sum(n1[4:end]) > sum(nn[4:end])
    @test_throws "discard_passes must be nothing or >= 0, got -1" fit_joint_multipass(imgs, frame; options = JointLoopOptions(discard_passes = -1))
    @test_throws "grad_support must be :fit or :model, got :all" fit_joint_multipass(imgs, frame; options = JointLoopOptions(fit = J.JointFitOptions(grad_support = :all)))
    # blend gate: on by default (crowdsource's 2.0 then 0.2), `nothing` turns it off; a huge threshold gates nothing in pass 1
    # (the model is empty) and the later peaks on modeled light
    @test (JointLoopOptions().blend_threshold, JointLoopOptions().blend_threshold_initial) == (0.2, 2.0)
    @test JointLoopOptions(blend_threshold = nothing).blend_threshold_initial === nothing
    @test all(x -> get(x, :n_blend_rejected, 0) == 0, fit_joint_multipass(imgs, frame; options = JointLoopOptions(max_iter = 3, min_growth = 0, blend_threshold = nothing)).history)
    hb = fit_joint_multipass(imgs, frame; options = JointLoopOptions(max_iter = 3, min_growth = 0, blend_threshold = 1e6, blend_passes = 0)).history
    @test hb[1].n_blend_rejected == 0 && all(x -> x.n_blend_rejected > 0, hb[2:end])
    # flat per-band columns in `bands` order; a Tables.jl table with one row per source
    # (then the default joint statistics: statistics.jl, and test/jointfit/statistics_tests.jl)
    @test propertynames(c)[1:20] == (:source_id, :u, :v, :ra, :dec, :u_err, :v_err, :uv_cov, :ra_err, :dec_err, :radec_cov, :flux_A, :flux_B,
                                     :flux_err_A, :flux_err_B, :significance, :significance_A, :significance_B, :nimg, :pass_number)
    @test propertynames(c)[21:end] == (:chisq_A, :chisq_B, :npix_A, :npix_B, :crowding_A, :crowding_B, :flux_chi2_A, :flux_chi2_B, :shift_chi2,
                                       :spread_model, :spread_model_err, :sharpness, :sharpness_err)
    # the sky errors are the frame covariance carried through the frame's Jacobian, in degrees
    sk = [J._sky_errors(frame, c.u[i], c.v[i], c.u_err[i], c.v_err[i], c.uv_cov[i]) for i in eachindex(c.u)]
    @test c.ra_err == getindex.(sk, 1) && c.dec_err == getindex.(sk, 2) && c.radec_cov == getindex.(sk, 3)
    @test all(i -> isapprox(c.dec_err[i], c.u_err[i] * frame.scale / 3600; rtol = 0.01), eachindex(c.u))   # nearly north up on this small frame
    @test c[1].flux_B == c.flux_B[1]
    @test all(in(1:length(h)), c.pass_number)
    # the blend gate's no-level fluxes are the seeds: where it rejects nothing (pass 1, empty model) the run is the
    # ungated one, whose seeds come from their own joint_point call
    rg = [fit_joint_multipass(imgs, frame; options = JointLoopOptions(max_iter = 1, min_growth = 0, blend_passes = 1, blend_threshold_initial = t)) for t in (1e-6, nothing)]
    @test rg[1].history[1].n_blend_rejected == 0 && isequal(collect(rg[1].catalog), collect(rg[2].catalog))
    # memory estimate: per-pixel term plus H (own and pair blocks) and its host copy, P = 4 in Float64
    @test J._memory_estimate(sc, 10, 5) == 87 * length(sc.data) + 2 * 16 * 8 * 15
    @test all(x -> x.mem_est >= 87 * length(sc.data), h)
    # bands b and err_b would both give a flux_err_b column
    clash = [JointImage(im.data, im.weight, im.psf, im.to_sky; band = im.band === :A ? :err_B : :B) for im in imgs]
    @test_throws "bands B and err_B give the same catalog column flux_err_B" fit_joint_multipass(clash, frame)
end

@testset "Float32 scenes agree with Float64" begin
    s = two_image_scene(; gridded = true)
    rng = StableRNG(41)
    data = randn(rng, length(s.sc.data)) .* 5
    lins = map((Float64, Float32)) do T
        sc = JointScene(s.imgs, s.frame; T)
        sc.data .= T.(data)
        rt = J.RadiusTable(sc, s.psfs, [im.weight for im in s.imgs]; fit_rad = 3, model_rad_max = 30)
        J.linearize(sc, T.(s.θ), rt, J.LinearizeWork(sc); fit_rad = 3)
    end
    rel(a, b) = maximum(abs, Float64.(a) .- b) / maximum(abs, b)
    @test lins[2].cost ≈ lins[1].cost rtol = 1e-5
    @test rel(lins[2].g, lins[1].g) < 1e-4
    @test rel(lins[2].Hd, lins[1].Hd) < 1e-4
    @test rel(lins[2].Ho, lins[1].Ho) < 1e-4
end

@testset "background2d! matches Background2D" begin
    B = CrowdPhot.Background
    function bkg_image(H, W; seed = 1, nan = false)
        rng = StableRNG(seed)
        img = [100 + 0.02i + 0.01j + 5randn(rng) for i in 1:H, j in 1:W]
        for _ in 1:(H * W ÷ 600)                                  # bright outliers for the clipping
            img[rand(rng, 1:H), rand(rng, 1:W)] += 2000rand(rng)
        end
        nan && (img[rand(rng, 1:H, 30) .+ H .* (rand(rng, 1:W, 30) .- 1)] .= NaN)
        return img
    end
    cases = [(; box = 20), (; box = 20, estimator = B.MedianBackground(), rms_estimator = B.StdRMS()),
             (; box = 20, estimator = B.MMMBackground()), (; box = 20, estimator = B.MeanBackground(), rms_estimator = B.StdRMS(), sigma = (2.0, 4.0), maxiters = 3),
             (; box = 20, sigma = nothing), (; box = 20, filter_size = 1), (; box = 20, filter_size = (5, 3)), (; box = (16, 24), exclude_percentile = 50.0),
             (; box = 7), (; box = 20, nan = true, sparse_mask = true), (; box = 20, sigma = nothing, nan = true, sparse_mask = true)]
    for (k, c) in enumerate(cases), T in (Float64, Float32)
        img = T.(bkg_image(137, 119; seed = k, nan = get(c, :nan, false)))
        mask = get(c, :sparse_mask, false) ? (StableRNG(k) |> r -> rand(r, size(img)...) .< 0.01) : nothing
        kw = merge((; estimator = B.SExtractorBackground(), rms_estimator = B.MADStdRMS()), Base.structdiff(c, NamedTuple{(:box, :nan, :sparse_mask)}))
        ref = get(c, :nan, false) ? (@test_logs (:warn,) B.Background2D(img, c.box; mask, kw...)) : B.Background2D(img, c.box; mask, kw...)
        bkg, rms = similar(img), similar(img)
        J.background2d!(bkg, rms, img, c.box; mask, kw...)
        # no mesh cell is excluded here, so the maps agree to rounding (Float32: the RMS is a
        # MAD about a location the CPU forms with Float64 literals)
        @test maximum(abs, bkg .- ref.background) / maximum(abs, ref.background) < (T == Float64 ? 1e-10 : 1e-5)
        @test maximum(abs, rms .- ref.background_rms) / maximum(abs, ref.background_rms) < (T == Float64 ? 1e-10 : 1e-3)
    end
    # Excluded cells are filled order-independently (the CPU fills in loop order): close, not equal.
    img = bkg_image(137, 119; seed = 3)
    mask = falses(size(img)); mask[30:80, 40:90] .= true
    ref = B.Background2D(img, 20; mask, rms_estimator = B.MADStdRMS())
    bkg, rms = similar(img), similar(img)
    J.background2d!(bkg, rms, img, 20; mask)
    @test maximum(abs, bkg .- ref.background) / maximum(abs, ref.background) < 0.02
    # CPU launches allocate per workgroup (one mesh box), never per pixel
    big = bkg_image(400, 400); bkg, rms = similar(big), similar(big)
    J.background2d!(bkg, rms, big, 20)
    @test (@allocated J.background2d!(bkg, rms, big, 20)) / 400 < 2048 * sizeof(Float64)
    @test J.device_background_ok(20, B.SExtractorBackground(), B.MADStdRMS())
    @test !J.device_background_ok(160, B.SExtractorBackground(), B.MADStdRMS())
    @test !J.device_background_ok(20, B.BiweightLocationBackground(), B.MADStdRMS())
end

@testset "device and host backgrounds give the same joint loop" begin
    s = two_image_scene()
    rng = StableRNG(51)
    J.render!(s.sc.data, s.sc, s.θ, J.footprint(s.sc, s.θ, s.rt))
    imgs = map(enumerate(s.imgs)) do (e, im)
        JointImage(J.image_view(s.sc, s.sc.data, e) .+ 30 .+ sqrt(30) .* randn(rng, s.sc.dims[e]), fill(1 / 30, s.sc.dims[e]), im.psf, im.to_sky;
                   band = im.band, flux_scale = im.flux_scale, origin = im.origin)
    end
    a = fit_joint_multipass(imgs, s.frame; options = JointLoopOptions(device_background = true)).catalog
    b = fit_joint_multipass(imgs, s.frame; options = JointLoopOptions(device_background = false)).catalog
    @test length(a.u) == length(b.u)
    @test a.u ≈ b.u rtol = 1e-8
    @test a.flux_A ≈ b.flux_A rtol = 1e-6
    @test a.flux_B ≈ b.flux_B rtol = 1e-6
    # an unsupported estimator is announced once (`@info` on the CPU)
    o = JointLoopOptions(max_iter = 1, background = (; bkg_estimator = CrowdPhot.Background.BiweightLocationBackground()))
    @test_logs (:info, r"falls back to the host Background2D: bkg_estimator") fit_joint_multipass(imgs, s.frame; options = o)
    @test_logs fit_joint_multipass(imgs, s.frame; options = JointLoopOptions(max_iter = 1, device_background = false))
    # show_trace logs the run (through the logger, not stdout): the setup, the table's header and a row per pass, how it ended
    @test_logs (:info, r"^  setup .* s: \d+ images?, bands") (:info, r"^  pass +peaks +new") (:info, r"^ +1 +\d+") (:info, r"after 1 pass|max_iter = 1") (:info, r"final fit and statistics") match_mode = :any fit_joint_multipass(imgs, s.frame; options = JointLoopOptions(max_iter = 1, device_background = false), show_trace = true)
    # single-image keywords the joint loop does not support, and typos, throw when the options are made
    for kw in ((; bkg_coarse_passes = 1), (; bkg_rms_box_size = 40), (; bkg_box = 30))
        @test_throws "unsupported background keyword(s) $(only(keys(kw)))" JointLoopOptions(background = kw)
    end
    # of Background2D's keywords, the mesh's settings only: a mask would replace the loop's own for every image
    for k in (:mask, :coverage_mask, :estimator, :mesh, :bkg_kws)
        @test_throws "unsupported background keyword(s) $k" JointLoopOptions(background = NamedTuple{(k,)}((nothing,)))
    end
    @test JointLoopOptions(background = (; sigma = 2.5, filter_size = 5)).background.sigma == 2.5
    # the options hold every key, the defaults filled in and the sizes as pairs: a default written is a default left out
    @test JointLoopOptions().background === J._BACKGROUND_DEFAULTS
    @test JointLoopOptions(background = (; bkg_box_size = 20, filter_size = (3, 3), sigma = 3.0)).background === JointLoopOptions().background
    @test JointLoopOptions(background = (; bkg_box_size = 30)).background.bkg_box_size == (30, 30)
end

@testset "JointScene masks non-finite data and weights" begin
    s = two_image_scene()
    rng = StableRNG(53)
    J.render!(s.sc.data, s.sc, s.θ, J.footprint(s.sc, s.θ, s.rt))
    with(im; data = im.data, weight = im.weight) = JointImage(data, weight, im.psf, im.to_sky; band = im.band, flux_scale = im.flux_scale, origin = im.origin)
    set(a, k, v) = (b = copy(a); b[k] = v; b)
    imgs = [with(im; data = J.image_view(s.sc, s.sc.data, e) .+ 30 .+ sqrt(30) .* randn(rng, s.sc.dims[e]), weight = fill(1 / 30, s.sc.dims[e]))
            for (e, im) in enumerate(s.imgs)]
    # on each image's brightest pixel (inside a fit stamp): a NaN datum at a positive weight, and an Inf weight
    # (1 / ERR² with ERR = 0); each once made the scene's cost non-finite, so no step was accepted
    k = [argmax(im.data) for im in imgs]
    bad = [with(imgs[1]; data = set(imgs[1].data, k[1], NaN)), with(imgs[2]; weight = set(imgs[2].weight, k[2], Inf))]
    masked = [with(im; weight = set(im.weight, k[e], 0.0)) for (e, im) in enumerate(imgs)]
    sc = JointScene(bad, s.frame)
    @test all(isfinite, sc.data) && all(w -> isfinite(w) && w >= 0, sc.weight) && count(iszero, sc.weight) == 2
    # the same fit as zero weights there, with the device background and the host fallback (which reads the scene's arrays)
    for device_background in (true, false)
        o = JointLoopOptions(; device_background)
        a = fit_joint_multipass(bad, s.frame; options = o); b = fit_joint_multipass(masked, s.frame; options = o)
        @test all(h -> h.n_accepted > 0, a.history)
        @test a.catalog.u == b.catalog.u && a.catalog.flux_A == b.catalog.flux_A && a.catalog.flux_B == b.catalog.flux_B
    end
    # the residual product is NaN exactly where the fit had no data: a zero weight, or the guard's
    R = fit_joint_multipass(bad, s.frame; options = JointLoopOptions(max_iter = 1), products = (:residual,))
    @test all(e -> isequal(isnan.(R.products.residual[e]), J.image_view(sc, sc.weight, e) .== 0), 1:2)
end

@testset "an empty field stops after one pass" begin
    s = two_image_scene()
    rng = StableRNG(54)
    # sky noise only: nothing to fit, so the model stays blank and every later pass would repeat the first
    blank = [JointImage(30 .+ sqrt(30) .* randn(rng, s.sc.dims[e]), fill(1 / 30, s.sc.dims[e]), im.psf, im.to_sky; band = im.band,
                        flux_scale = im.flux_scale, origin = im.origin) for (e, im) in enumerate(s.imgs)]
    R = fit_joint_multipass(blank, s.frame; options = JointLoopOptions(max_iter = 5), products = (:residual,))
    @test isempty(R.catalog) && R.converged && length(R.history) == 1 && R.history[1].n_new == 0
    @test all(r -> all(isfinite, r), R.products.residual)
    # its trace has the one pass's row, with no sources
    @test_logs (:info, r"^  pass +peaks") (:info, r"^ +1 +\d+ +0 +0 +0 +- +") (:info, r"converged after 1 pass;") match_mode = :any fit_joint_multipass(blank, s.frame; options = JointLoopOptions(max_iter = 5), show_trace = true)
end

@testset "fit_joint_multipass products" begin
    s = two_image_scene()
    rng = StableRNG(52)
    J.render!(s.sc.data, s.sc, s.θ, J.footprint(s.sc, s.θ, s.rt))
    imgs = map(enumerate(s.imgs)) do (e, im)
        JointImage(J.image_view(s.sc, s.sc.data, e) .+ 30 .+ sqrt(30) .* randn(rng, s.sc.dims[e]), fill(1 / 30, s.sc.dims[e]), im.psf, im.to_sky;
                   band = im.band, flux_scale = im.flux_scale, origin = im.origin)
    end
    names = (:background, :rms, :model, :residual, :nu, :snm, :chi2, :nu_residual, :snm_residual, :chi2_residual, :nimg)
    # in Float64, so the products can be checked against recomputation exactly
    R = fit_joint_multipass(imgs, s.frame; products = reverse(names), product_eltype = Float64)
    p = R.products
    @test eltype(p.nu) == Float64 && eltype(p.model[1]) == Float64 && eltype(p.nimg) == Int32
    @test eltype(R.catalog.nimg) == Int32
    @test keys(p) == (names..., :grid)
    @test p.grid == J.oversample(s.frame, JointDetectionOptions().detection_oversampling)
    @test all(e -> size(p.model[e]) == size(imgs[e].data), eachindex(imgs))
    # the model is the background and the sources, so data = model + residual
    @test all(e -> p.residual[e] ≈ imgs[e].data .- p.model[e], eachindex(imgs))
    # its sources are the returned catalog's
    sc = JointScene(imgs, s.frame); c = R.catalog; f = JointFitOptions()
    psfs = [im.psf for im in imgs]
    rt = J.RadiusTable(sc, psfs, [im.weight for im in imgs]; model_rad = f.model_rad, nsigma = f.model_rad_nsigma, f.fit_rad, f.model_rad_max)
    θ = permutedims(hcat(c.u, c.v, c.flux_A, c.flux_B))
    m = zeros(length(sc.data)); J.render!(m, sc, θ, J.footprint(sc, θ, rt))
    flat(x) = reduce(vcat, vec.(x))
    @test flat(p.model) .- flat(p.background) ≈ m rtol = 1e-12
    # the maps are joint_maps of data - background and of the residual, with the loop's 1 / rms² weights
    jd = J.JointDetection(sc, psfs, [im.origin for im in imgs], JointDetectionOptions())
    iv = ifelse.(flat([im.weight for im in imgs]) .> 0, 1 ./ flat(p.rms) .^ 2, 0.0)
    md = J.joint_maps(jd, sc, flat([im.data for im in imgs]) .- flat(p.background), iv)
    mr = J.joint_maps(jd, sc, flat(p.residual), iv)
    @test isequal(p.nu, md.ν) && isequal(p.snm, md.snm) && isequal(p.chi2, md.χ2)
    @test isequal(p.nu_residual, mr.ν) && isequal(p.snm_residual, mr.snm) && isequal(p.chi2_residual, mr.χ2)
    @test p.nimg == md.nimg
    @test maximum(filter(isfinite, p.nu_residual)) < maximum(filter(isfinite, p.nu)) / 2
    # nothing requested: only the grid; :nimg alone; unknown names and χ² without one throw
    o1 = JointLoopOptions(max_iter = 1)
    @test fit_joint_multipass(imgs, s.frame; options = o1).products == (; grid = p.grid)
    @test fit_joint_multipass(imgs, s.frame; options = o1, products = (:nimg,)).products.nimg == md.nimg
    @test_throws "unknown products coadd_flux" fit_joint_multipass(imgs, s.frame; products = (:coadd_flux, :nu))
    mf = JointLoopOptions(detection = JointDetectionOptions(method = :matched_filter))
    @test_throws "products :chi2 and :chi2_residual need" fit_joint_multipass(imgs, s.frame; options = mf, products = (:chi2_residual,))
    # :coadd requests every coadd product but :coadd_rms_aperture, which can be named: the coadd of
    # the images with the final background, RMS and model, as `coadd` gives it (which fits its own
    # PolyMaps on the grid rather than using the scene's, so agreement is to their fit tolerance)
    Rc = fit_joint_multipass(imgs, s.frame; options = o1, products = (:coadd, :background, :rms, :model, :coadd_rms_aperture),
                             coadd_options = (; pixfrac = 0.8))
    pc = Rc.products
    @test keys(pc) == (:background, :rms, :model, :coadd_data, :coadd_background, :coadd_model, :coadd_residual, :coadd_rms,
                       :coadd_rms_aperture, :coadd_weight, :coadd_nimg, :grid)
    @test !haskey(fit_joint_multipass(imgs, s.frame; options = o1, products = (:coadd,)).products, :coadd_rms_aperture)
    @test keys(pc.coadd_data) == (:A, :B) && size(pc.coadd_data.A) == (pc.grid.ny, pc.grid.nx)
    # by default the pixel products are Float32 whatever T; the counts Int32
    @test eltype(pc.coadd_data.A) == Float32 && eltype(pc.model[1]) == Float32 && eltype(pc.coadd_nimg.A) == Int32
    # (coadd's `model` is the sources alone: the product's model less its background)
    C = coadd(imgs, pc.grid; quantities = (:data, :residual, :rms_aperture, :nimg), background = pc.background, rms = pc.rms,
              model = pc.model .- pc.background, pixfrac = 0.8)
    for (a, b) in ((C.data.B, pc.coadd_data.B), (C.residual.A, pc.coadd_residual.A), (C.rms_aperture.A, pc.coadd_rms_aperture.A))
        k = isfinite.(a) .& isfinite.(b)
        @test count(xor.(isfinite.(a), isfinite.(b))) <= 2 && maximum(abs.(a[k] .- b[k])) < 1e-4 * maximum(abs, b[k])
    end
    @test_throws "unsupported coadd_options quantities" fit_joint_multipass(imgs, s.frame; products = (:coadd,), coadd_options = (; quantities = (:data,)))
end
