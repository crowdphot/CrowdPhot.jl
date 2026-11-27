using CrowdPhot
using CrowdPhot.Joint
using CrowdPhot.PSF: CircularGaussianPRF, ImagePSF, GriddedPSFModel, evaluate, core_fwhm, effective_fwhm
using StableRNGs: StableRNG
using LinearAlgebra: dot, Diagonal, eigvals, Symmetric, nullspace, norm, I
using Statistics: median
using Test

const J = CrowdPhot.Joint

affine_sky(frame, ang, t) = (A = [cosd(ang) -sind(ang); sind(ang) cosd(ang)]; (y, x) -> (uv = A * [y, x] .+ t; grid_to_world(frame, uv[1], uv[2])))
gauss_node(fwhm; os = 4, n = 61) = (c = (n + 1) / 2;
    ImagePSF([evaluate(CircularGaussianPRF(y = c, x = c, fwhm = fwhm * os, flux = os^2, bkg = 0), i, j) for i in 1:n, j in 1:n]; oversampling = os))
gridded(f; os = 4, n = 61) = GriddedPSFModel([gauss_node(x; os, n) for x in (f, f + 0.2, f + 0.1, f + 0.3)], [0.0, 0.0, 90.0, 90.0], [0.0, 90.0, 0.0, 90.0])

"Images of the stars `θ` (rows u, v, then one flux per band), rendered with `truth` and carrying `ref`; `bands` per image."
function field(; ref, truth = ref, N = 40, seed = 3, noise = 0.0, bands = (:A, :A), refs = nothing, truths = nothing)
    frame = TanGrid(80.0, -69.0, 0.11, 110, 110)
    rng = StableRNG(seed); B = length(unique(bands))
    θ = vcat(rand(rng, 2, N) .* 70 .+ 20, exp.(randn(rng, B, N) .* 0.5 .+ 9))
    specs = [(0.0, [18.0, 20.0]), (23.0, [24.0, 14.0]), (41.0, [21.0, 23.0]), (67.0, [26.0, 18.0])][1:length(bands)]
    refs = something(refs, fill(ref, length(bands))); truths = something(truths, fill(truth, length(bands)))
    mk(ps) = [JointImage(zeros(90, 90), ones(90, 90), ps[e], affine_sky(frame, a, t); band = bands[e]) for (e, (a, t)) in enumerate(specs)]
    sct = JointScene(mk(truths), frame)
    rt = J.RadiusTable(sct, truths, [ones(90, 90) for _ in bands]; model_rad = 3, fit_rad = 3, model_rad_max = 30)
    model = zeros(length(sct.data)); J.render!(model, sct, θ, J.footprint(sct, θ, rt))
    imgs = map(enumerate(mk(refs))) do (e, im)
        d = J.image_view(sct, model, e) .+ noise .* randn(rng, 90, 90)
        JointImage(d, fill(noise > 0 ? 1 / noise^2 : 1.0, 90, 90), refs[e], im.to_sky; band = bands[e])
    end
    return (; frame, imgs, θ)
end

"`o` with the fields `kw` changed."
with(o::PSFRefineOptions; kw...) = PSFRefineOptions(; (f => getfield(o, f) for f in fieldnames(PSFRefineOptions))..., kw...)

"The refinement's state for `_refine!`, built as `fit_joint_multipass` builds it (no background, no sky)."
function run_state(imgs, frame, lo; T = Float64)
    sc = JointScene(imgs, frame; T); psfs = [im.psf for im in imgs]; offs = [Float64.(im.origin) for im in imgs]; f = lo.fit
    rt = J.RadiusTable(sc, psfs, [im.weight for im in imgs]; model_rad = f.model_rad, nsigma = f.model_rad_nsigma, f.fit_rad, f.model_rad_max)
    jd = J.JointDetection(sc, psfs, offs, lo.detector; weights = lo.band_weights)
    det_data = similar(sc.data); det_iv = similar(sc.data)
    ivs = [median(filter(w -> isfinite(w) && w > 0, vec(im.weight))) for im in imgs]
    tmpl = lo.gate > 0 ? J.wing_template(jd, sc, ivs; data = det_data, iv = det_iv) : nothing
    bkg = J.KA.zeros(sc.backend, T, length(sc.data))
    st = (; sc, images = imgs, rt, jd, tmpl, work = J.LinearizeWork(sc; bkg), bkg, det_data, det_iv, psfs, offs, ivs)
    return st, J._refine_setup(sc, psfs, lo.psf_refine, f.fit_rad)
end

"`_refine_problem`'s inputs for the first group at the catalog `θ`, as `_refine_sweep` builds them."
function problem(st, groups, θ, o; gi = 1)
    sc = st.sc; fp = J.footprint(sc, θ, st.rt); J.render!(st.work.model, sc, θ, fp)
    snr = fill(1e3, J.nbands(sc), size(θ, 2))
    p = J._refine_problem(st, groups[gi], θ, snr, Array(fp.ay), Array(fp.ax), Array(fp.mR), o)
    return p, J._rf_buffers(p, sc.backend, Float64)
end

# each node's window of a group's PSF model
window(g, m = g.hpsf) = [Float64(m.psfs[n].data[g.r0 + r - 1, g.c0 + c - 1]) for r in 1:g.nw, c in 1:g.nw, n in 1:g.N]

"The gauge's constraint rows on `x` (sum and first moments of every phase sub-lattice of every node), from `gq`."
function gauge_rows(g)
    nws = g.nw^2; gq = Array(g.gq); rph = Array(g.rph); cph = Array(g.cph)
    rows = Vector{Float64}[]
    for n in 1:g.N, a in 1:g.sy, b in 1:g.sx, k in 1:3
        v = zeros(g.N * nws)
        for c in 1:g.nw, r in 1:g.nw
            (rph[r] == a && cph[c] == b) || continue
            s = (c - 1) * g.nw + r; v[(n - 1) * nws + s] = gq[k, s]
        end
        any(!iszero, v) && push!(rows, v)
    end
    return permutedims(reduce(hcat, rows))
end

@testset "core_fwhm" begin
    # B5b: a point-sampled Gaussian table (values at the sample centers) of FWHM 2.5 native px at oversampling 4,
    # within the sample-area quantization; the matrix form equals the ImagePSF's; wings leave it, not effective_fwhm
    g = [exp(-4log(2) * ((y - 31)^2 + (x - 31)^2) / 10^2) for y in 1:61, x in 1:61]
    @test core_fwhm(g; oversampling = 4) ≈ 2.5 rtol = 0.03
    @test core_fwhm(ImagePSF(g; oversampling = 4)) == core_fwhm(g; oversampling = 4)
    wings = g .+ 0.03 .* [exp(-((y - 31)^2 + (x - 31)^2) / (2 * 15^2)) for y in 1:61, x in 1:61]
    @test core_fwhm(wings; oversampling = 4) == core_fwhm(g; oversampling = 4)
    @test effective_fwhm(wings) > 1.2 * effective_fwhm(g)
    # a native-pixel-integrated PRF of FWHM 1.3 px, tabulated finely, measures its integrated core (~1.49 px); the
    # fixtures' gauss_node integrates over one sample, nearly a point-sampled Gaussian, and measures the FWHM itself
    fine = [evaluate(CircularGaussianPRF(y = 0, x = 0, fwhm = 1.3, flux = 1, bkg = 0), y, x) for y in -4:0.05:4, x in -4:0.05:4]
    @test core_fwhm(fine; oversampling = 20) ≈ 1.49 rtol = 0.02
    @test core_fwhm(gauss_node(1.3; os = 4)) ≈ 1.3 rtol = 0.03
    @test_throws "core_fwhm needs a positive peak" core_fwhm(-g)
end

@testset "the wing prior's operator" begin
    # B2: the device kernel equals the host sums, which equal Dᵀ diag(w) D assembled densely; S is symmetric PSD
    f = field(; ref = gridded(2.2; os = 2))
    o = PSFRefineOptions(window = 3, wing_prior_width = 1.2, wing_ramp = (0.3, 0.8))
    lo = JointLoopOptions(psf_refine = o)
    st, groups = run_state(f.imgs, f.frame, lo); g = groups[1]
    wy = reshape(Array(g.prior.wy), g.nw, g.nw, g.N); wx = reshape(Array(g.prior.wx), g.nw, g.nw, g.N)
    np = g.N * g.nw^2; rng = StableRNG(1)
    @test count(>(0), wy) > 0 && all(>=(0), wy)
    v = randn(rng, np)
    out = zeros(np); J.launch!(J.rf_prior_kernel!, st.sc.backend, np, out, v, vec(wy), vec(wx), g.nw, false)
    @test out ≈ J._wing_apply(v, wy, wx) rtol = 1e-12
    D = zeros(0, np); w = Float64[]; idx(r, c, n) = (n - 1) * g.nw^2 + (c - 1) * g.nw + r
    for n in 1:g.N, c in 1:g.nw, r in 1:g.nw
        if 1 < r < g.nw; d = zeros(1, np); d[idx(r - 1, c, n)] = 1; d[idx(r, c, n)] = -2; d[idx(r + 1, c, n)] = 1; D = [D; d]; push!(w, wy[r, c, n]); end
        if 1 < c < g.nw; d = zeros(1, np); d[idx(r, c - 1, n)] = 1; d[idx(r, c, n)] = -2; d[idx(r, c + 1, n)] = 1; D = [D; d]; push!(w, wx[r, c, n]); end
    end
    S = D' * Diagonal(w) * D
    @test J._wing_apply(v, wy, wx) ≈ S * v rtol = 1e-12
    @test S ≈ S' && minimum(eigvals(Symmetric(S))) > -1e-10 * maximum(abs, S)
    @test J._wing_diag(wy, wx) ≈ [S[i, i] for i in 1:np] rtol = 1e-12
    @test Array(g.prior.sref) ≈ S * vec(g.ref) rtol = 1e-12
    # the weights, computed independently: ramp(radius) / (wing_prior_width · (|ref| + τ))² at every interior sample, the ramp
    # 0 inside wing_ramp[1] and 1 beyond wing_ramp[2] times the mean reference's core_fwhm, τ = prior_floor · peak
    nds = f.imgs[1].psf.psfs
    fw = core_fwhm(sum(nd -> nd.data, nds) / length(nds); oversampling = 2)
    @test g.prior.fwhm == fw
    τ = o.prior_floor * maximum(maximum(nd.data) for nd in nds); oy, ox = nds[1].origin.y, nds[1].origin.x
    r1, r2 = o.wing_ramp .* fw
    expect = [clamp((hypot((g.r0 + r - 1 - oy) / 2, (g.c0 + c - 1 - ox) / 2) - r1) / (r2 - r1), 0, 1) /
              (o.wing_prior_width * (abs(nds[n].data[g.r0 + r - 1, g.c0 + c - 1]) + τ))^2 for r in 1:g.nw, c in 1:g.nw, n in 1:g.N]
    inner(k) = [k == 1 ? (1 < r < g.nw) : (1 < c < g.nw) for r in 1:g.nw, c in 1:g.nw, n in 1:g.N]
    @test wy ≈ expect .* inner(1) rtol = 1e-12
    @test wx ≈ expect .* inner(2) rtol = 1e-12
    @test any(>(0), expect) && any(==(0), expect[inner(1)])                  # the ramp starts inside the window
end

@testset "a refinement step with the wing prior is the constrained MAP" begin
    # B2: one step (CG run to its floating-point floor, Huber weights all 1) equals the dense solution of the projected normal
    # equations: J, W, the node prior Pk, S, and the gauge assembled independently; from xcur = 0 and from a nonzero xcur
    f = field(; ref = gridded(2.2; os = 2), truth = gridded(2.3; os = 2), N = 12, noise = 5.0)
    o = PSFRefineOptions(window = 2, wing_prior_width = 0.6, wing_ramp = (0.3, 0.8), huber_z = 1e9, reject_z = 1e10, cg_iterations = 3000, cg_tol = 1e-14)
    lo = JointLoopOptions(psf_refine = o)
    st, groups = run_state(f.imgs, f.frame, lo); g = groups[1]
    p, buf = problem(st, groups, f.θ, o)
    be = st.sc.backend; np = g.N * g.nw^2; ny = 3 * p.ns; nz = np + ny
    Jd = zeros(p.nr, nz)
    for k in 1:nz
        e = zeros(nz); e[k] = 1
        Jd[:, k] = J._rf_J!(zeros(p.nr), e[1:np], reshape(e[(np + 1):end], 3, p.ns), p, g, buf, be)
    end
    W = Array(p.W)
    Pkd = zeros(np, np); nws = g.nw^2
    for s in 1:nws, n in 1:g.N, m in 1:g.N; Pkd[(n - 1) * nws + s, (m - 1) * nws + s] = g.Pk[n, m, s]; end
    wy = reshape(Array(g.prior.wy), g.nw, g.nw, g.N); wx = reshape(Array(g.prior.wx), g.nw, g.nw, g.N)
    S = reduce(hcat, [J._wing_apply((e = zeros(np); e[k] = 1; e), wy, wx) for k in 1:np])
    A = Jd' * (W .* Jd); A[1:np, 1:np] .+= Pkd .+ S; A[(np + 1):end, (np + 1):end] .+= 1e-9 * I(ny)
    Z = cat(nullspace(gauge_rows(g)), Matrix(1.0I, ny, ny); dims = (1, 2))
    ZAZ = Symmetric(Z' * A * Z)
    @test minimum(eigvals(ZAZ)) > 0                              # SPD on the gauge's null space
    for xc in (zeros(np), Z[1:np, 1:size(Z, 2) - ny] * (1e-4 .* randn(StableRNG(4), size(Z, 2) - ny)))
        g.xcur .= xc
        t = Jd[:, 1:np] * xc .+ Array(p.r)
        b = Jd' * (W .* t); b[1:np] .-= S * vec(g.ref)
        z = Z * (ZAZ \ (Z' * b))
        sol = J._refine_solve(p, g, o, be, Float64)
        @test maximum(abs, sol.x .- z[1:np]) < 1e-7 * maximum(abs, z[1:np])
        # cg_converged at a reachable tolerance, though the second IRLS round (the same weights here) starts at the
        # solution, where its own relative test is beyond the arithmetic; and not with no iterations
        @test J._refine_solve(p, g, with(o; cg_tol = 1e-8), be, Float64).cg_converged
        @test !J._refine_solve(p, g, with(o; cg_iterations = 0), be, Float64).cg_converged
        x = sol.x
        @test sol.objective.prior ≈ dot(vec(g.ref) .+ x, S * (vec(g.ref) .+ x)) / 2 rtol = 1e-8
        @test sol.objective.pk ≈ dot(x, Pkd * x) / 2 rtol = 1e-8
    end
    g.xcur .= 0
    # off: no prior assembled, and the same problem's solve equals the dense one without S
    o0 = PSFRefineOptions(window = 2, huber_z = 1e9, reject_z = 1e10, cg_iterations = 3000, cg_tol = 1e-14)
    st0, groups0 = run_state(f.imgs, f.frame, JointLoopOptions(psf_refine = o0)); g0 = groups0[1]
    @test g0.prior === nothing
    p0, _ = problem(st0, groups0, f.θ, o0)
    A0 = A .- cat(S, zeros(ny, ny); dims = (1, 2)); b0 = Jd' * (W .* Array(p0.r))
    z0 = Z * (Symmetric(Z' * A0 * Z) \ (Z' * b0))
    sol0 = J._refine_solve(p0, g0, o0, be, Float64)
    @test maximum(abs, sol0.x .- z0[1:np]) < 1e-7 * maximum(abs, z0[1:np]) && sol0.objective.prior == 0
end

@testset "recovery with the priors off" begin
    # B3: one node (a node-to-node change is identified only through the stars' bilinear node weights), noiseless
    # stars, a reference that is the truth plus a perturbation inside 1.5 px made gauge-compatible (no phase
    # sub-lattice's sum or moments change), and nearly flat node priors: one converged step recovers the truth inside
    # the window to the second-order cross terms of the joint step (~2% of the 1%-of-peak perturbation). Samples beyond
    # the window, which only the interpolation stencil reaches, are not constrained and not tested
    truth = gauss_node(2.2; os = 2)
    o = PSFRefineOptions(window = 2, prior_width = 1e4, node_prior_width = 1e4, prior_floor = 1.0, cg_iterations = 3000, cg_tol = 1e-14)
    lo = JointLoopOptions(psf_refine = o)
    f0 = field(; ref = truth, N = 60)
    _, groups = run_state(f0.imgs, f0.frame, lo); g = groups[1]
    Zx = nullspace(gauge_rows(g)); rad = g.srad
    δ0 = zeros(length(rad)); δ0[rad .<= 1.5] .= randn(StableRNG(5), count(rad .<= 1.5))
    δ = Zx * (Zx' * δ0); δ .*= 0.01 * maximum(g.ref) / maximum(abs, δ)
    ref = ImagePSF(copy(truth.data); oversampling = 2)
    for c in 1:g.nw, r in 1:g.nw; ref.data[g.r0 + r - 1, g.c0 + c - 1] += δ[(c - 1) * g.nw + r]; end
    f = field(; ref, truth, N = 60)
    st, groups = run_state(f.imgs, f.frame, lo); g = groups[1]
    p, _ = problem(st, groups, f.θ, o)
    sol = J._refine_solve(p, g, o, st.sc.backend, Float64)
    tw = vec([truth.data[g.r0 + r - 1, g.c0 + c - 1] for r in 1:g.nw, c in 1:g.nw])
    m = rad .<= g.window
    @test norm((vec(g.ref) .+ sol.x .- tw)[m]) < 0.05 * norm(δ[m])
end

@testset "the wing prior removes a grid in the wings and leaves the core" begin
    # B4: a reference whose wings (beyond the ramp's end) carry a pattern alternating between phases, made
    # gauge-compatible, and noisy stars that barely constrain the wings: without the prior the refinement keeps most of
    # it (86%), at width 1 almost none (0.5%), while the core (inside the ramp's start) moves by well under its own noise
    # error (0.3% of the peak against 2.3%); CG run to convergence
    truth = gridded(2.2; os = 4)
    ramp = (0.8, 1.4)
    mk(w) = PSFRefineOptions(window = 5, wing_prior_width = w, wing_ramp = ramp, cg_iterations = 300)
    f0 = field(; ref = truth, N = 60)
    _, groups = @test_logs run_state(f0.imgs, f0.frame, JointLoopOptions(psf_refine = mk(1.0))); g = groups[1]
    fw = g.prior.fwhm; rad = reshape(g.srad, g.nw, g.nw)
    pat = zeros(g.nw, g.nw, g.N)
    for n in 1:g.N, c in 1:g.nw, r in 1:g.nw
        rad[r, c] > ramp[2] * fw && (pat[r, c, n] = (-1)^(r + c) * (1 + r % 3) * 2e-4 * maximum(g.ref))
    end
    Zx = nullspace(gauge_rows(g)); pv = Zx * (Zx' * vec(pat))                  # the pattern's gauge-allowed part
    ref = deepcopy(truth)
    for n in 1:g.N, c in 1:g.nw, r in 1:g.nw
        ref.psfs[n].data[g.r0 + r - 1, g.c0 + c - 1] += pv[(n - 1) * g.nw^2 + (c - 1) * g.nw + r]
    end
    f = field(; ref, truth, N = 80, noise = 20.0)
    res = map((Inf, 1.0)) do w
        st, groups = run_state(f.imgs, f.frame, JointLoopOptions(psf_refine = mk(w))); g = groups[1]
        p, _ = problem(st, groups, f.θ, mk(w))
        sol = J._refine_solve(p, g, mk(w), st.sc.backend, Float64)
        P = vec(g.ref) .+ sol.x
        (; amp = dot(P .- vec(window(g, truth)), pv) / dot(pv, pv), P)
    end
    @test res[1].amp > 0.7 && abs(res[2].amp) < 0.05
    core = [rad[mod1(k, g.nw^2)] < ramp[1] * fw for k in 1:length(pv)]
    @test maximum(abs, res[2].P[core] .- res[1].P[core]) < 0.2 * maximum(abs, res[1].P[core] .- vec(window(g, truth))[core])
end

@testset "the table's interpolation margin" begin
    # B4b: at window 1 and oversampling 4 the window's half-width is 6 samples; a table whose window plus the cubic
    # stencil's 2 samples just fits (origin 9 of 17) is accepted, and J x matches the rendered change of a perturbation
    # of the window's edge samples at the stars' sub-pixel phases (a pixel up to 1.5 px from a star reads samples up to
    # 8 from the origin: past the window, to the table's edge); one sample tighter throws. The render boxes equal the
    # window (model_rad = 1), as in the operator tests: J covers each star's pixels within the window only
    node(n) = (c = (n + 1) / 2; ImagePSF([evaluate(CircularGaussianPRF(y = c, x = c, fwhm = 2.2 * 4, flux = 16, bkg = 0), i, j) for i in 1:n, j in 1:n]; oversampling = 4))
    ok = GriddedPSFModel([node(17) for _ in 1:4], [0.0, 0.0, 90.0, 90.0], [0.0, 90.0, 0.0, 90.0])
    tight = GriddedPSFModel([node(15) for _ in 1:4], [0.0, 0.0, 90.0, 90.0], [0.0, 90.0, 0.0, 90.0])
    o = PSFRefineOptions(window = 1)
    lo = JointLoopOptions(fit = JointFitOptions(fit_rad = 1, model_rad = 1.0), psf_refine = o)
    f = field(; ref = ok, N = 30)
    st, groups = run_state(f.imgs, f.frame, lo); g = groups[1]
    @test g.r0 == 3 && g.r0 + g.nw + 1 == size(ok.psfs[1].data, 1)
    fp = J.footprint(st.sc, f.θ, st.rt); J.render!(st.work.model, st.sc, f.θ, fp)
    p = J._refine_problem(st, g, f.θ, fill(1e3, 1, size(f.θ, 2)), Array(fp.ay), Array(fp.ax), Array(fp.mR), o)
    buf = J._rf_buffers(p, st.sc.backend, Float64)
    np = g.N * g.nw^2; x = zeros(np)
    for n in 1:g.N, c in 1:g.nw, r in 1:g.nw
        (r in (1, g.nw) || c in (1, g.nw)) && (x[(n - 1) * g.nw^2 + (c - 1) * g.nw + r] = 1e-3 * (1 + (r + 2c) % 5))
    end
    Jx = J._rf_J!(zeros(p.nr), x, nothing, p, g, buf, st.sc.backend)
    pert = deepcopy(ok)
    for n in 1:g.N, c in 1:g.nw, r in 1:g.nw; pert.psfs[n].data[g.r0 + r - 1, g.c0 + c - 1] += x[(n - 1) * g.nw^2 + (c - 1) * g.nw + r]; end
    sc2 = JointScene([JointImage(im.data, im.weight, pert, im.to_sky; band = im.band) for im in f.imgs], f.frame)
    m2 = zeros(length(st.sc.data)); J.render!(m2, sc2, f.θ, J.footprint(sc2, f.θ, st.rt))
    rows = Array(p.d.rowpix)
    @test Jx ≈ m2[rows] .- st.work.model[rows] rtol = 1e-9
    ft = field(; ref = tight, N = 5)
    @test_throws "and its 2-sample interpolation margin exceed the PSF's 15x15 node data" run_state(ft.imgs, ft.frame, lo)
end

@testset "steps inside a refinement" begin
    # B5: steps = k equals k one-step refinements on the same state (each sweep refreshes the radius table, footprint
    # and render, so only the detection banks and template, rebuilt at the end, differ), with automatic and numeric model
    # radii, on two groups of different bands (one combined star update per sweep)
    f = field(; ref = gridded(2.2), truth = gridded(2.3), noise = 2.0, N = 40, bands = (:A, :A, :B, :B),
              refs = [gridded(2.2), gridded(2.2), gridded(2.6), gridded(2.6)], truths = [gridded(2.3), gridded(2.3), gridded(2.7), gridded(2.7)])
    hd = fill(1e6, 4, size(f.θ, 2))
    for mr in (:auto, 3.0)
        lo(k) = JointLoopOptions(fit = JointFitOptions(model_rad = mr), psf_refine = PSFRefineOptions(window = 3, steps = k))
        stA, gA = run_state(f.imgs, f.frame, lo(1)); θA = copy(f.θ)
        for _ in 1:3; stA, θA, _, _ = J._refine!(stA, gA, θA, hd, lo(1)); end
        stB, gB = run_state(f.imgs, f.frame, lo(3)); θB = copy(f.θ)
        stB, θB, statsB, rowsB = J._refine!(stB, gB, θB, hd, lo(3))
        @test length(gB) == 2 && all(i -> window(gA[i]) == window(gB[i]), 1:2) && θA == θB
        @test Array(stA.rt.sb) == Array(stB.rt.sb) && Array(stA.rt.thresh) == Array(stB.rt.thresh)
        fa = J.footprint(stA.sc, θA, stA.rt); fb = J.footprint(stB.sc, θB, stB.rt)
        @test Array(fa.mR) == Array(fb.mR)
        @test all(s -> length(s.steps) == 3 && !s.steps_converged, statsB)
        @test length(rowsB.col) == sum(s -> s.nsel, statsB)                  # the last sweep's rows only
    end
    # step_tol: an exact start (reference = truth, exact catalog, noiseless, the data's 3 px render boxes) stops after
    # one step; a perturbed start takes more, with CG converging in each; all steps used without meeting it warns; a
    # stalled CG (no iterations) and a group without selected stars never stop the steps
    hd1 = fill(1e6, 3, 40)
    function refine_once(f, o)
        lo = JointLoopOptions(fit = JointFitOptions(model_rad = 3.0), psf_refine = o)
        st, g = run_state(f.imgs, f.frame, lo)
        return J._refine!(st, g, copy(f.θ), hd1, lo)[3][1]
    end
    fe = field(; ref = gridded(2.2))
    s1 = refine_once(fe, PSFRefineOptions(window = 3, steps = 5, step_tol = 1e-5))
    @test length(s1.steps) == 1 && s1.steps_converged
    fp_ = field(; ref = gridded(2.2), truth = gridded(2.3))
    s2 = refine_once(fp_, PSFRefineOptions(window = 3, steps = 8, step_tol = 1e-5, cg_iterations = 200))
    @test length(s2.steps) > 1 && s2.steps[end].dx_max <= 1e-5 && s2.steps_converged && s2.steps[1].dx_max > s2.steps[end].dx_max
    s3 = @test_logs (:warn, r"took all 2 step\(s\) without one within step_tol") refine_once(fp_, PSFRefineOptions(window = 3, steps = 2, step_tol = 1e-12))
    @test length(s3.steps) == 2 && !s3.steps_converged
    # (no iterations: zero change at a nonzero gradient; an exact start, whose gradient is zero, is rightly converged)
    s4 = @test_logs (:warn, r"took all 3 step") refine_once(fp_, PSFRefineOptions(window = 3, steps = 3, step_tol = 1.0, cg_iterations = 0))
    @test all(r -> r.dx_max == 0 && !r.cg_converged, s4.steps) && length(s4.steps) == 3
    s5 = @test_logs (:warn, r"took all 2 step") refine_once(fe, PSFRefineOptions(window = 3, steps = 2, step_tol = 1.0, snr_min = 1e9, snr_max = Inf))
    @test isempty(s5.steps) && s5.nsel == 0
    # an overflowing prior (Float32, strength 1e15) gives non-finite residuals, never convergence (copilot's case)
    let o = PSFRefineOptions(window = 3, wing_prior_width = 3e-8, wing_ramp = (0.3, 0.8), cg_iterations = 0, steps = 3, step_tol = 1e-5)
        lo = JointLoopOptions(fit = JointFitOptions(model_rad = 3.0), psf_refine = o)
        st, g = run_state(fp_.imgs, fp_.frame, lo; T = Float32)
        s6 = (@test_logs (:warn, r"took all 3 step") match_mode = :any J._refine!(st, g, copy(fp_.θ), hd1, lo))[3][1]
        @test length(s6.steps) == 3 && !s6.steps_converged && !any(r -> r.cg_converged, s6.steps)
    end
    # through the loop: the builder call's shape (one pass, steps inside) with fixed positions, which stay nuisance
    # parameters through the steps and come back exactly
    ini = (; u = f.θ[1, :] .+ 0.123456789, v = f.θ[2, :], flux_A = f.θ[3, :], flux_B = f.θ[4, :])
    o = JointLoopOptions(detect = false, max_iter = 1, initial_fixed_positions = true, fit = JointFitOptions(model_rad = 5.0),
                         psf_refine = PSFRefineOptions(window = 5, wing_prior_width = 1.0, steps = 3))
    R = fit_joint_multipass(f.imgs, f.frame; options = o, initial_catalog = ini)
    @test R.catalog.u == ini.u[R.catalog.initial_row]
    @test all(r -> length(r.steps) >= 1, R.history[1].refine)
end

@testset "the step record" begin
    # B6: dx_max and dx_rms are the change actually written, in Float64 and with Float32 node tables (whose write
    # rounds); n_short counts the entries whose render box stops short of the window; the support's data term is the
    # true diagonal of Jᵀ W J for an isolated star and for a pair 1.4 px apart (two stars share a sample in a pixel only
    # within the cubic stencil's 4 samples, 1 px at oversampling 4), and differs from it for a pair 0.36 px apart
    for E in (Float64, Float32)
        ref = GriddedPSFModel([ImagePSF(E.(nd.data); oversampling = 4) for nd in gridded(2.2).psfs], [0.0, 0.0, 90.0, 90.0], [0.0, 90.0, 0.0, 90.0])
        f = field(; ref, truth = gridded(2.3), N = 30)
        o = PSFRefineOptions(window = 3)
        st, groups = run_state(f.imgs, f.frame, JointLoopOptions(psf_refine = o)); g = groups[1]
        before = window(g)
        _, _, stats, _ = J._refine!(st, groups, copy(f.θ), fill(1e6, 3, 30), JointLoopOptions(psf_refine = o))
        dx = window(g) .- before
        r = only(stats[1].steps)
        @test r.dx_max == maximum(abs, dx) / maximum(g.ref) && isapprox(r.dx_rms, sqrt(sum(abs2, dx) / sum(abs2, g.ref)); rtol = 1e-12)
        @test r.n_short == 0.0 && length(r.support.data) == maximum(floor.(Int, g.srad)) + 1
    end
    f = field(; ref = gridded(2.2), N = 30)
    lo3 = JointLoopOptions(fit = JointFitOptions(model_rad = 3.0), psf_refine = PSFRefineOptions(window = 5))
    st, groups = run_state(f.imgs, f.frame, lo3)
    r = only(J._refine!(st, groups, copy(f.θ), fill(1e6, 3, 30), lo3)[3][1].steps)
    @test r.n_short == 1.0                                                     # every box is 3 px, the window 5
    for (θ, iso) in (([45.0; 45.0; 1e4;;], true), ([45.0 46.2; 45.0 45.7; 1e4 8e3], true), ([45.0 45.3; 45.0 45.2; 1e4 8e3], false))
        fi = field(; ref = gridded(2.2), N = 5)
        st, groups = run_state(fi.imgs, fi.frame, JointLoopOptions(psf_refine = PSFRefineOptions(window = 3))); g = groups[1]
        p, buf = problem(st, groups, θ, PSFRefineOptions(window = 3))
        np = g.N * g.nw^2; W = Array(p.W); be = st.sc.backend
        true_diag = [sum(abs2, J._rf_J!(zeros(p.nr), (e = zeros(np); e[k] = 1; e), nothing, p, g, buf, be) .* sqrt.(W)) for k in 1:np]
        # (Huber weights all 1: the data hold other stars, so the robust weights would down-weight these pixels)
        sol = J._refine_solve(p, g, PSFRefineOptions(window = 3, huber_z = 1e9, reject_z = 1e10), be, Float64)
        m = true_diag .> 1e-8 * maximum(true_diag)
        iso ? (@test sol.dJ[m] ≈ true_diag[m] rtol = 1e-8) : (@test any(sol.dJ[m] .> 1.001 .* true_diag[m]) || any(sol.dJ[m] .< 0.999 .* true_diag[m]))
    end
end

@testset "a corrupted reference keeps its phase sums" begin
    # B7: the gauge keeps each phase sub-lattice's sum: a reference whose sub-lattice sums are off by a known amount
    # keeps that offset after the refinement (with and without the wing prior)
    truth = gridded(2.2; os = 2)
    f0 = field(; ref = truth)
    _, groups = run_state(f0.imgs, f0.frame, JointLoopOptions(psf_refine = PSFRefineOptions(window = 3))); g = groups[1]
    rph = Array(g.rph); cph = Array(g.cph)
    ref = deepcopy(truth)
    for n in 1:g.N, c in 1:g.nw, r in 1:g.nw
        rph[r] == 1 && cph[c] == 1 && (ref.psfs[n].data[g.r0 + r - 1, g.c0 + c - 1] *= 1.02)
    end
    f = field(; ref, truth, noise = 2.0)
    for w in (Inf, 1 / sqrt(10))
        o = PSFRefineOptions(window = 3, wing_prior_width = w, wing_ramp = (0.3, 0.8))
        st, groups = run_state(f.imgs, f.frame, JointLoopOptions(psf_refine = o)); g = groups[1]
        before = window(g)
        J._refine!(st, groups, copy(f.θ), fill(1e6, 3, size(f.θ, 2)), JointLoopOptions(psf_refine = o))
        after = window(g)
        sums(Wn) = [sum(Wn[r, c, n] for c in 1:g.nw, r in 1:g.nw if rph[r] == a && cph[c] == b) for n in 1:g.N, a in 1:2, b in 1:2]
        @test sums(after) ≈ sums(before) rtol = 1e-10
    end
end

@testset "builder options: window, warning, validation" begin
    # B8
    f = field(; ref = gridded(2.2), N = 20)
    lo(o) = JointLoopOptions(psf_refine = o)
    @test_logs (:warn, r"psf_refine window \(5 px\) exceeds fit_rad") run_state(f.imgs, f.frame, lo(PSFRefineOptions(window = 5)))
    @test_logs run_state(f.imgs, f.frame, lo(PSFRefineOptions(window = 5, wing_prior_width = 1.0)))
    chk(o) = J._check_refine_options(o)
    # Inf of any float type is off (the field is Float64); 0, a negative width, -Inf and NaN are not widths
    @test chk(PSFRefineOptions(wing_prior_width = Inf32)) isa PSFRefineOptions && isinf(PSFRefineOptions(wing_prior_width = Inf32).wing_prior_width)
    for bad in (0.0, -1.0, -Inf, NaN)
        @test_throws "wing_prior_width must be > 0 (Inf turns the prior off)" chk(PSFRefineOptions(wing_prior_width = bad))
    end
    @test_throws "wing_prior_width needs a finite prior_floor > 0, got 0.0" chk(PSFRefineOptions(wing_prior_width = 1, prior_floor = 0))
    @test_throws "wing_prior_width needs a finite prior_floor > 0, got Inf" chk(PSFRefineOptions(wing_prior_width = 1, prior_floor = Inf))
    @test chk(PSFRefineOptions(prior_floor = 0)) isa PSFRefineOptions     # the floor checks run only with the prior on
    @test_throws "steps must be >= 1, got 0" chk(PSFRefineOptions(steps = 0))
    @test_throws "step_tol must be finite and > 0, got 0.0" chk(PSFRefineOptions(step_tol = 0))
    @test_throws "wing_ramp must satisfy 0 <= start < end" chk(PSFRefineOptions(wing_ramp = (4.0, 2.0)))
    neg = GriddedPSFModel([ImagePSF(-nd.data; oversampling = 4) for nd in gridded(2.2).psfs], [0.0, 0.0, 90.0, 90.0], [0.0, 90.0, 0.0, 90.0])
    fn = field(; ref = neg, N = 5)
    @test_throws "wing_prior_width needs a reference PSF with a positive peak" run_state(fn.imgs, fn.frame, lo(PSFRefineOptions(window = 3, wing_prior_width = 1.0)))
end
