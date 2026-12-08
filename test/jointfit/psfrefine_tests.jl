using CrowdPhot
using CrowdPhot.Joint
using CrowdPhot.PSF: CircularGaussianPRF, ImagePSF, GriddedPSFModel, evaluate
using StableRNGs: StableRNG
using LinearAlgebra: dot, I, eigvals, Symmetric
using Test

const J = CrowdPhot.Joint

affine_sky(frame, ang, t) = (A = [cosd(ang) -sind(ang); sind(ang) cosd(ang)]; (y, x) -> (uv = A * [y, x] .+ t; grid_to_world(frame, uv[1], uv[2])))
gauss_node(fwhm; os = 4, n = 61) = (c = (n + 1) / 2;
    ImagePSF([evaluate(CircularGaussianPRF(y = c, x = c, fwhm = fwhm * os, flux = os^2, bkg = 0), i, j) for i in 1:n, j in 1:n]; oversampling = os))
gridded(f; os = 4) = GriddedPSFModel([gauss_node(x; os) for x in (f, f + 0.2, f + 0.1, f + 0.3)], [0.0, 0.0, 90.0, 90.0], [0.0, 90.0, 0.0, 90.0])
# 3 x 3 nodes (the bootstrap's spatial builds) over parent pixels 0-100, the FWHM varying with both coordinates
gridded9(f; os = 4) = GriddedPSFModel([gauss_node(f + 0.1i + 0.05j; os) for i in 0:2 for j in 0:2], [50.0i for i in 0:2 for j in 0:2], [50.0j for i in 0:2 for j in 0:2])

"Two dithers of one band (one PSF group) and `N` stars, noiseless data rendered with `truth` PSFs (default the reference); `extra` sources are in the data only."
function refine_field(; ref = gridded(2.2), truth = ref, N = 40, seed = 3, T = Float64, sky = 0.0, noise = 0.0, extra = zeros(3, 0), origin = (0, 0))
    frame = TanGrid(80.0, -69.0, 0.11, 110, 110)
    rng = StableRNG(seed)
    θ = vcat(rand(rng, 2, N) .* 70 .+ 20, exp.(randn(rng, 1, N) .* 0.5 .+ 9))
    specs = ((0.0, [18.0, 20.0]), (23.0, [24.0, 14.0]))
    mk(psf) = [JointImage(zeros(90, 90), ones(90, 90), psf, affine_sky(frame, a, t); band = :A, origin) for (a, t) in specs]
    sct = JointScene(mk(truth), frame)
    rt = J.RadiusTable(sct, [truth, truth], [ones(90, 90), ones(90, 90)]; model_rad = 3, fit_rad = 3, model_rad_max = 30)
    θt = hcat(θ, extra)
    model = zeros(length(sct.data)); J.render!(model, sct, θt, J.footprint(sct, θt, rt))
    imgs = map(enumerate(mk(ref))) do (e, im)
        d = J.image_view(sct, model, e) .+ sky .+ noise .* randn(rng, 90, 90)
        JointImage(d, fill(noise > 0 ? 1 / noise^2 : 1.0, 90, 90), ref, im.to_sky; band = :A, origin)
    end
    return (; frame, imgs, θ)
end

"The pieces `_refine_problem` reads, at catalog θ (every star selected), and the problem of the one group."
function refine_state(f; T = Float64, o = PSFRefineOptions(window = 3), reserve = nothing)
    sc = JointScene(f.imgs, f.frame; T)
    psfs = [im.psf for im in f.imgs]
    rt = J.RadiusTable(sc, psfs, [im.weight for im in f.imgs]; model_rad = 3, fit_rad = 3, model_rad_max = 30)
    st = (; sc, images = f.imgs, rt, bkg = J.KA.zeros(sc.backend, T, length(sc.data)), work = (; model = similar(sc.data)))
    θd = T.(f.θ); fp = J.footprint(sc, θd, rt); J.render!(st.work.model, sc, θd, fp)
    groups = J._refine_setup(sc, psfs, o, 3)
    snr = fill(1e3, 1, size(f.θ, 2))
    p = J._refine_problem(st, groups[1], θd, snr, Array(fp.ay), Array(fp.ax), Array(fp.mR), o; reserve)
    buf = J._rf_buffers(p, sc.backend, T)
    return (; sc, st, g = groups[1], p, buf, o)
end

@testset "scan!" begin
    # tile (256·64 on the CPU) and recursion boundaries
    for n in (1, 255, 256, 16383, 16384, 16385, 300_000, 16384^2 ÷ 64 + 5)
        x = rand(StableRNG(n), Int32(0):Int32(3), n)
        @test J.scan!(copy(x)) == cumsum(x)
    end
end

@testset "PSF refinement operator, oversampling $os, $(length(ref.psfs)) nodes, gauge $gauge" for (os, ref, gauge, origin) in
        [[(os, gridded(2.2; os), :moment, (0, 0)) for os in (2, 3, 4, 5)]; [(4, gridded9(2.2), :phase_sums, (7, 4))];
         [(os, gridded9(2.2; os), :equal_split, (7, 4)) for os in (2, 4)]]
    f = refine_field(; ref, origin)
    s = refine_state(f; o = PSFRefineOptions(; window = 3, gauge))
    g, p, buf, sc = s.g, s.p, s.buf, s.sc
    np = g.N * g.nw^2; be = sc.backend
    rng = StableRNG(7)
    # J x is the change of the render when the window samples change by x (the model is linear in them)
    x = 1e-3 .* randn(rng, np)
    Jx = J._rf_J!(zeros(p.nr), x, nothing, p, g, buf, be)
    pert = deepcopy(g.hpsf)
    for (n, nd) in enumerate(pert.psfs), c in 1:g.nw, r in 1:g.nw
        nd.data[g.r0 + r - 1, g.c0 + c - 1] += x[(n - 1) * g.nw^2 + (c - 1) * g.nw + r]
    end
    sc2 = JointScene([JointImage(im.data, im.weight, pert, im.to_sky; band = im.band, im.origin) for im in f.imgs], f.frame)
    m2 = zeros(length(sc.data)); J.render!(m2, sc2, f.θ, J.footprint(sc2, f.θ, s.st.rt))
    rows = Array(p.d.rowpix)
    @test Jx ≈ m2[rows] .- s.st.work.model[rows] rtol = 1e-9
    # the adjoint: <J x + Js y, w> = <x, Jᵀ w> + <y, Jsᵀ w>
    y = randn(rng, 3, p.ns); w = randn(rng, p.nr)
    fwd = J._rf_J!(zeros(p.nr), x, y, p, g, buf, be)
    gx = zeros(np); gy = zeros(3, p.ns); J._rf_Jt!(gx, gy, w, p, g, buf, be)
    @test dot(fwd, w) ≈ dot(x, gx) + dot(y, gy) rtol = 1e-12
    # Js y is the central difference of the render when the stars move by y, with the footprint held
    # (the bilinear node weights' derivatives included: the nodes here differ by 0.3 px FWHM)
    fp = J.footprint(sc, f.θ, s.st.rt); h = 1e-4
    δ = zeros(size(f.θ)); δ[:, p.stars] .= y
    mp = zeros(length(sc.data)); mm = zeros(length(sc.data))
    J.render!(mp, sc, f.θ .+ h .* δ, fp); J.render!(mm, sc, f.θ .- h .* δ, fp)
    @test J._rf_J!(zeros(p.nr), nothing, y, p, g, buf, be) ≈ (mp[rows] .- mm[rows]) ./ 2h rtol = 1e-7
    # the gauge projection leaves no sum on any phase sub-lattice; with :moment, no first moment; with :equal_split, no
    # difference between the samples half a native pixel either side of the origin, on its row and on its column
    o0 = round(Int, (size(g.hpsf.psfs[1].data, 1) + 1) / 2)
    at(v, n, i, j) = v[(n - 1) * g.nw^2 + (j - g.c0) * g.nw + (i - g.r0) + 1]           # table position (i, j)
    function gauge_ok(v; tol = 1e-9)
        h = os ÷ 2
        all(Iterators.product(1:g.N, 0:(os - 1), 0:(os - 1))) do (n, a, b)
            idx = [(r, c) for r in 1:g.nw, c in 1:g.nw if mod(g.r0 + r - 1 - o0, os) == a && mod(g.c0 + c - 1 - o0, os) == b]
            vals = [v[(n - 1) * g.nw^2 + (c - 1) * g.nw + r] for (r, c) in idx]
            abs(sum(vals)) < tol && (gauge in (:phase_sums, :equal_split) || abs(sum(vals .* [g.c0 + c - 1 - o0 for (r, c) in idx])) < tol &&
                abs(sum(vals .* [g.r0 + r - 1 - o0 for (r, c) in idx])) < tol)
        end && (gauge !== :equal_split || all(n -> abs(at(v, n, o0, o0 - h) - at(v, n, o0, o0 + h)) < tol &&
                                                  abs(at(v, n, o0 - h, o0) - at(v, n, o0 + h, o0)) < tol, 1:g.N))
    end
    v = randn(rng, np)
    J.launch!(J.rf_proj_kernel!, be, g.N * g.sy * g.sx, v, g.gq, g.ra, g.ca, g.nw, g.sy, g.sx)
    @test gauge_ok(v)
    # the gauge in the preconditioner's metric, M r = B r - B Cᵀ (C B Cᵀ)⁻¹ C B r for node blocks B:
    # M r satisfies the gauge without a projection, and M is symmetric (PCG needs both)
    N = g.N; nws = g.nw^2; nsub = g.sy * g.sx; K = 3N
    Bi = zeros(N, N, nws)
    for s in 1:nws; Q = randn(rng, N, N); Bi[:, :, s] .= Q * Q' + N * I; end
    Gi = J._rf_gauge_G!(zeros(K, K, nsub), Bi, g, be)
    cv = zeros(K, nsub); yv = zeros(K, nsub)
    function Mg(r)
        z = zeros(np); J.launch!(J.rf_block_kernel!, be, nws, z, r, Bi, N, nws, false)
        J.launch!(J.rf_gauge_c_kernel!, be, N * nsub, cv, z, g.gq, g.ra, g.ca, g.nw, g.sy, g.sx)
        J.launch!(J.rf_gauge_y_kernel!, be, K * nsub, yv, Gi, cv, K)
        J.launch!(J.rf_gauge_corr_kernel!, be, nws, z, Bi, g.gq, yv, g.rph, g.cph, g.nw, g.sy, N)
        return z
    end
    a1 = randn(rng, np); a2 = randn(rng, np); m1 = Mg(a1); m2 = Mg(a2)
    @test gauge_ok(m1; tol = 1e-9 * maximum(abs, m1))
    @test dot(a2, m1) ≈ dot(a1, m2) rtol = 1e-10
    # Float32 builds the same problem
    s32 = refine_state(f; T = Float32)
    Jx32 = J._rf_J!(zeros(Float32, p.nr), Float32.(x), nothing, s32.p, s32.g, s32.buf, be)
    @test maximum(abs, Jx32 .- Jx) / maximum(abs, Jx) < 1e-4
end

@testset "derivative gauge, oversampling $os" for os in (2, 3)
    f = refine_field(; ref = gridded(2.2; os))
    s = refine_state(f; o = PSFRefineOptions(window = 3, gauge = :derivative)); g = s.g
    nd1, nd2 = size(g.hpsf.psfs[1].data); o0 = round(Int, (nd1 + 1) / 2)
    P0 = sum(nd -> nd.data, g.hpsf.psfs) / g.N
    at(r, c) = P0[clamp(g.r0 + r - 1, 1, nd1), clamp(g.c0 + c - 1, 1, nd2)]
    # the projection leaves no sum and no component along the mean reference's shift modes on any phase sub-lattice
    v = randn(StableRNG(3), g.N * g.nw^2)
    J.launch!(J.rf_proj_kernel!, s.sc.backend, g.N * g.sy * g.sx, v, g.gq, g.ra, g.ca, g.nw, g.sy, g.sx)
    @test all(Iterators.product(1:g.N, 0:(os - 1), 0:(os - 1))) do (n, a, b)
        idx = [(r, c) for r in 1:g.nw, c in 1:g.nw if mod(g.r0 + r - 1 - o0, os) == a && mod(g.c0 + c - 1 - o0, os) == b]
        val(r, c) = v[(n - 1) * g.nw^2 + (c - 1) * g.nw + r]
        abs(sum(val(r, c) for (r, c) in idx)) < 1e-9 &&
            abs(sum(val(r, c) * (at(r, c + 1) - at(r, c - 1)) for (r, c) in idx)) < 1e-9 &&
            abs(sum(val(r, c) * (at(r + 1, c) - at(r - 1, c)) for (r, c) in idx)) < 1e-9
    end
    @test !(Array(g.gq) ≈ Array(refine_state(f).g.gq))
    @test_throws "gauge must be :moment, :derivative, :phase_sums or :equal_split" J._check_refine_options(PSFRefineOptions(gauge = :centroid))
end

@testset "PSF star selection" begin
    snr = [10.0 25 60 400 1000]                        # one band, five stars
    @test J._refine_select(snr, 1, PSFRefineOptions()) == [5, 4, 3, 2]
    @test J._refine_select(snr, 1, PSFRefineOptions(snr_min = 50, snr_max = 500)) == [4, 3]
    @test_throws "snr_max must be greater than snr_min" J._check_refine_options(PSFRefineOptions(snr_min = 50, snr_max = 50))
end

@testset "PSF refinement step" begin
    o = PSFRefineOptions(window = 3)
    # null test: reference = truth and the exact catalog, so the step changes nothing
    s = refine_state(refine_field(); o)
    sol = J._refine_solve(s.p, s.g, o, s.sc.backend, Float64)
    peak = maximum(maximum, (nd.data for nd in s.g.hpsf.psfs))
    @test maximum(abs, sol.x) < 1e-8 * peak
    @test maximum(abs, sol.d) < 1e-6
    # a gross outlier (a corrupted pixel at 10⁴ times the peak) is rejected, not fitted
    f = refine_field()
    r = s.p.d.rowpix[findmax(Array(s.p.m))[2]]            # the brightest modeled pixel
    e = findlast(<(r), s.sc.offsets); i = r - s.sc.offsets[e]
    f.imgs[e].data[i] = -1e4 * maximum(f.imgs[e].data)
    s2 = refine_state(f; o)
    sol2 = J._refine_solve(s2.p, s2.g, o, s2.sc.backend, Float64)
    @test maximum(abs, sol2.x) < 1e-6 * peak
    # the correction toward a broader truth reduces the window mismatch
    ref = gridded(2.2); truth = gridded(2.3)
    s3 = refine_state(refine_field(; ref, truth); o)
    sol3 = J._refine_solve(s3.p, s3.g, o, s3.sc.backend, Float64)
    g = s3.g
    D(gp, n) = [Float64(gp.psfs[n].data[g.r0 + r - 1, g.c0 + c - 1]) for r in 1:g.nw, c in 1:g.nw]
    for n in 1:g.N
        x = reshape(sol3.x[(n - 1) * g.nw^2 + 1:n * g.nw^2], g.nw, g.nw)
        @test sum(abs2, D(ref, n) .+ x .- D(truth, n)) < 0.3 * sum(abs2, D(ref, n) .- D(truth, n))
    end
    # the CG stops on the device at cg_tol: the sweeps after the stop change nothing
    @test sol3.iters == [10, 10]
    ol = PSFRefineOptions(window = 3, cg_tol = 0.5); ol30 = PSFRefineOptions(window = 3, cg_tol = 0.5, cg_iterations = 30)
    sl = J._refine_solve(s3.p, s3.g, ol, s3.sc.backend, Float64); sl30 = J._refine_solve(s3.p, s3.g, ol30, s3.sc.backend, Float64)
    @test all(in(1:9), sl.iters) && sl30.iters == sl.iters
    @test sl30.x == sl.x && sl30.d == sl.d
    # :phase_sums on 9 nodes (the moment penalty in the solve and its low-rank term in the preconditioner): CG
    # converges, the correction moves each node toward a broader truth, and every node's phase sums are kept
    op = PSFRefineOptions(window = 3, gauge = :phase_sums, cg_iterations = 300, cg_tol = 1e-8)
    ref9 = gridded9(2.2); truth9 = gridded9(2.3)
    s9 = refine_state(refine_field(; ref = ref9, truth = truth9, origin = (7, 4)); o = op)
    sol9 = J._refine_solve(s9.p, s9.g, op, s9.sc.backend, Float64); g9 = s9.g
    @test sol9.cg_converged && all(<(300), sol9.iters)
    o0 = round(Int, (size(g9.hpsf.psfs[1].data, 1) + 1) / 2)
    D9(gp, n) = [Float64(gp.psfs[n].data[g9.r0 + r - 1, g9.c0 + c - 1]) for r in 1:g9.nw, c in 1:g9.nw]
    for n in 1:g9.N
        x = reshape(sol9.x[(n - 1) * g9.nw^2 + 1:n * g9.nw^2], g9.nw, g9.nw)
        @test sum(abs2, D9(ref9, n) .+ x .- D9(truth9, n)) < 0.5 * sum(abs2, D9(ref9, n) .- D9(truth9, n))
        @test all(abs(sum(x[r, c] for r in 1:g9.nw, c in 1:g9.nw if mod(g9.r0 + r - 1 - o0, 4) == a && mod(g9.c0 + c - 1 - o0, 4) == b)) < 1e-10
                  for a in 0:3, b in 0:3)
    end
    # :equal_split on the same nodes: CG converges, the correction still moves each node toward the truth, and every
    # node keeps the reference's differences half a native pixel (2 samples) either side of the origin
    # (at this tolerance it takes ~350 iterations to :phase_sums's ~290: the bootstrap's default of 1000 covers both)
    oe = PSFRefineOptions(window = 3, gauge = :equal_split, cg_iterations = 1000, cg_tol = 1e-8)
    se = refine_state(refine_field(; ref = ref9, truth = truth9, origin = (7, 4)); o = oe)
    sole = J._refine_solve(se.p, se.g, oe, se.sc.backend, Float64)
    @test sole.cg_converged && all(<(1000), sole.iters)
    for n in 1:g9.N
        x = reshape(sole.x[(n - 1) * g9.nw^2 + 1:n * g9.nw^2], g9.nw, g9.nw)
        @test sum(abs2, D9(ref9, n) .+ x .- D9(truth9, n)) < 0.5 * sum(abs2, D9(ref9, n) .- D9(truth9, n))
        r, c = o0 - g9.r0 + 1, o0 - g9.c0 + 1
        @test abs(x[r, c - 2] - x[r, c + 2]) < 1e-10 && abs(x[r - 2, c] - x[r + 2, c]) < 1e-10
    end
    # it needs an even oversampling
    @test_throws "gauge = :equal_split needs an even oversampling" refine_state(refine_field(; ref = gridded(2.2; os = 3)); o = PSFRefineOptions(window = 3, gauge = :equal_split))
end

@testset "star blocks in Float32" begin
    # one star's 3x3 block Σ w s sᵀ and its preconditioner inverse, from stamp pixels with derivatives S
    function block(S, w)
        nf = size(S, 2); H = zeros(Float32, 9, 1); Hi = zeros(Float32, 9, 1)
        J.launch!(J.rf_star_block_kernel!, J.KA.CPU(), 1, H, Hi, Float32.(S), Float32.(w), Int32[1, 2], Int32[1], Int32[0], Int32[1], Int32[isqrt(nf)])
        return reshape(Float64.(H), 3, 3), reshape(Float64.(Hi), 3, 3)
    end
    posdef(M) = all(>(0), eigvals(Symmetric((M + M') / 2)))
    # one usable pixel (rank 1, from a run whose Float32 inverse of H + 1e-9 I was NaN), and an extreme flux
    for (S, w) in (([-531.43567; 622.52844; 0.021237567;;], [21.181997]), (randn(StableRNG(2), 3, 9) .* [1e9, 1e9, 1e-3], fill(50.0, 9)))
        H, Hi = block(S, w)
        @test all(isfinite, Hi) && posdef(Hi)
    end
    # a well-determined star: about the inverse; a star with every pixel rejected: 1/ε
    S = randn(StableRNG(3), 3, 25) .* [10.0, 10.0, 1e-3]; H, Hi = block(S, fill(50.0, 25))
    @test Hi ≈ inv(H) rtol = 0.05
    @test block(S, zeros(25))[2] ≈ 1e9 * I rtol = 1e-5
end

@testset "reserved stars and the star-level test" begin
    # reserved stars never constrain the PSF: with every star reserved the correction stays zero
    f = refine_field(; ref = gridded(2.2), truth = gridded(2.3))
    o = PSFRefineOptions(window = 3)
    s = refine_state(f; o, reserve = trues(size(f.θ, 2)))
    sol = J._refine_solve(s.p, s.g, o, s.sc.backend, Float64)
    @test all(iszero, sol.x)
    @test maximum(abs, sol.d) > 0                         # their own positions and fluxes still move
    # an unmodeled companion beside the brightest star: the test rejects that star, and only it
    θ0 = refine_field(; noise = sqrt(20.0), sky = 20.0).θ; b = argmax(θ0[3, :])
    fc = refine_field(; noise = sqrt(20.0), sky = 20.0, extra = [θ0[1, b] + 1.3; θ0[2, b] - 0.8; 0.4 * θ0[3, b];;])
    # model_error 0.02: at the default (0.002) the companion's pixels are rejected one by one (|z| > reject_z) before
    # the star-level test, which this exercises, sees them
    ot = PSFRefineOptions(window = 3, star_nsigma = 5.5, model_error = 0.02)
    sc_ = refine_state(fc; o = ot)
    solc = J._refine_solve(sc_.p, sc_.g, ot, sc_.sc.backend, Float64)
    @test solc.rejected == (sc_.p.stars .== b)
    # on the clean field none is rejected
    sn = refine_state(refine_field(; noise = sqrt(20.0), sky = 20.0); o = ot)
    @test !any(J._refine_solve(sn.p, sn.g, ot, sn.sc.backend, Float64).rejected)
    # a star whose stamp is mostly masked (zero weight) is rejected from the start, and only it
    f = refine_field(); s0 = refine_state(f; o); d = s0.p.d
    ent(b) = findall(i -> s0.p.stars[d.eloc[i]] == b, eachindex(d.eloc))
    b = argmax(b -> all(k -> 6 <= d.eay[k] <= 85 && 6 <= d.eax[k] <= 85, ent(b)) ? f.θ[3, b] : -Inf, s0.p.stars)    # the brightest interior star
    for k in ent(b)
        f.imgs[d.eimg[k]].weight[d.eay[k] .+ (-2:2), d.eax[k] .+ (-2:2)] .= 0      # 25 of the 7 x 7 stamp
    end
    sm = refine_state(f; o)
    @test sm.p.masked == (sm.p.stars .== b)
    @test J._refine_solve(sm.p, sm.g, o, sm.sc.backend, Float64).rejected == sm.p.masked
    om = PSFRefineOptions(window = 3, max_masked = 0.6)
    @test !any(refine_state(f; o = om).p.masked)
    # options: the window defaults to fit_rad; a wider one warns
    psfs = [im.psf for im in f.imgs]
    @test only(J._refine_setup(s.sc, psfs, PSFRefineOptions(), 2)).window == 2
    @test only(@test_logs J._refine_setup(s.sc, psfs, PSFRefineOptions(window = 2), 3)).window == 2
    @test only(@test_logs (:warn, r"window \(4 px\) exceeds fit_rad \(3 px\)") J._refine_setup(s.sc, psfs, PSFRefineOptions(window = 4), 3)).window == 4
    @test_throws "max_masked must be in [0, 1]" J._refine_setup(s.sc, [im.psf for im in f.imgs], PSFRefineOptions(max_masked = 1.5), 3)
    @test_throws "psf_refine needs irls >= 1" J._refine_setup(s.sc, [im.psf for im in f.imgs], PSFRefineOptions(irls = 0), 3)
    @test_throws "reserve_frac must be in [0, 1)" J._refine_setup(s.sc, [im.psf for im in f.imgs], PSFRefineOptions(reserve_frac = 1.0), 3)
end

@testset "psf_refine phases and plain ImagePSFs" begin
    # an even-sized stamp's default origin is a half-integer: neighboring samples must still fall in
    # consecutive phases (rounding each offset once paired them, emptying phases at os = 4)
    for os in (3, 4)
        g = refine_state(refine_field(; ref = gauss_node(2.2; os, n = 60), N = 10)).g
        @test all(r -> g.rph[r + 1] == mod(g.rph[r], os) + 1, 1:(g.nw - 1)) && all(c -> g.cph[c + 1] == mod(g.cph[c], os) + 1, 1:(g.nw - 1))
    end
    # plain ImagePSFs (a concretely typed Vector{ImagePSF} in the run) take their refined GriddedPSFModels
    f = refine_field(; ref = gauss_node(2.2), N = 40, sky = 20.0, noise = sqrt(20.0))
    R = fit_joint_multipass(f.imgs, f.frame; options = JointLoopOptions(max_iter = 2, psf_refine = PSFRefineOptions(window = 3)))
    @test all(p -> p isa GriddedPSFModel, R.psfs) && !isempty(R.catalog)
end

@testset "fit_joint_multipass with psf_refine" begin
    ref = gridded(2.2); truth = gridded(2.3)
    f = refine_field(; ref, truth, N = 60, sky = 20.0, noise = sqrt(20.0))
    o = JointLoopOptions(psf_refine = PSFRefineOptions(window = 3))
    R = fit_joint_multipass(f.imgs, f.frame; options = o)
    R0 = fit_joint_multipass(f.imgs, f.frame)
    @test all(h -> h.t_refine > 0 && only(h.refine).nsel > 0, R.history)
    # the refinement's memory is in the pass's estimate
    @test all(h -> only(h.refine).mem_est > 0 && h.mem_est >= 87 * sum(im -> length(im.data), f.imgs) + only(h.refine).mem_est, R.history)
    @test R0.psfs == [im.psf for im in f.imgs]
    @test R0.psf_stars === nothing
    # psf_stars: one row per star of the last step, pointing at catalog rows near the star
    ps = R.psf_stars
    @test !isempty(ps) && all(in(axes(R.catalog, 1)), ps.row) && all(>=(20), ps.snr) && ps.fit == .!(ps.reserve .| ps.rejected)
    # reserved stars, drawn at detection: reruns give the same rows and catalog, bit for bit
    orr = JointLoopOptions(psf_refine = PSFRefineOptions(window = 3, reserve_frac = 0.3, star_nsigma = 5.5))
    Ra = fit_joint_multipass(f.imgs, f.frame; options = orr); Rb = fit_joint_multipass(f.imgs, f.frame; options = orr)
    @test 0 < count(Ra.psf_stars.reserve) < length(Ra.psf_stars)
    @test Ra.psf_stars == Rb.psf_stars && isequal(Ra.catalog, Rb.catalog)     # isequal: undefined statistics are NaN
    @test all(h -> only(h.refine).n_reserve > 0 && isfinite(only(h.refine).chi2_reserve), Ra.history)
    @test R.psfs[1] === R.psfs[2]                          # one refined model per group
    # the node the stars constrain (the others lie beyond the star field) moves toward the truth,
    # and the fluxes are less biased
    w = 17:45                                              # the refined window (window = 3 px at oversampling 4 about origin 31)
    mis(gp) = sum(abs2, Float64.(gp.psfs[1].data[w, w]) .- Float64.(truth.psfs[1].data[w, w]))
    @test mis(R.psfs[1]) < 0.3 * mis(ref)
    bias(R) = (c = R.catalog; k = [argmin(hypot.(f.θ[1, :] .- c.u[i], f.θ[2, :] .- c.v[i])) for i in eachindex(c.u)];
               ok = hypot.(f.θ[1, k] .- c.u, f.θ[2, k] .- c.v) .< 0.5; sort(c.flux_A[ok] ./ f.θ[3, k[ok]] .- 1)[cld(count(ok), 2)])
    @test abs(bias(R)) < 0.3 * abs(bias(R0))
    # unsupported: a Gaussian PRF has nothing tabulated; tiles would refine per tile
    g = CircularGaussianPRF(y = 0, x = 0, fwhm = 2.0, flux = 1, bkg = 0)
    gi = [JointImage(im.data, im.weight, g, im.to_sky; band = :A) for im in f.imgs]
    @test_throws "psf_refine needs ImagePSF or GriddedPSFModel PSFs" fit_joint_multipass(gi, f.frame; options = o)
    @test_throws "psf_refine is not supported by tiled fits" fit_joint_tiled(f.imgs, f.frame; options = o)
end
