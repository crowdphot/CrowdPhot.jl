using CrowdPhot
using CrowdPhot.Joint
using CrowdPhot.PSF: CircularGaussianPRF
using StableRNGs: StableRNG
using LinearAlgebra: eigmin, eigen, eigvals, Symmetric, I
using Statistics: quantile
using Test

const J = CrowdPhot.Joint

function affine_sky(frame, ang, t)
    A = [cosd(ang) -sind(ang); sind(ang) cosd(ang)]
    return (y, x) -> (uv = A * [y, x] .+ t; grid_to_world(frame, uv[1], uv[2]))
end

# Two bands of two dithered, rotated images over a structured sky shared on the frame (amplitude `amp`, band flux
# per frame pixel), with stars.
function nebula_field(; seed = 31, amp = 3.0, N = 80, n = 100)
    frame = TanGrid(80.0, -69.0, 0.11, 140, 140)
    rng = StableRNG(seed)
    θt = vcat(rand(rng, 2, N) .* 90 .+ 25, exp.(randn(rng, 2, N) .* 0.5 .+ 7.5))
    specs = [(0.0, [22.0, 25.0], :A, 2.0), (17.0, [30.0, 18.0], :A, 2.2), (40.0, [35.0, 24.0], :B, 2.6), (63.0, [27.0, 31.0], :B, 2.4)]
    sky = 30.0
    neb(u, v) = amp * (sin(u / 9) * cos(v / 13) + 0.5 * sin((u + v) / 6))
    imgs = map(specs) do (ang, t, band, fwhm)
        JointImage(zeros(n, n), fill(1 / sky, n, n), CircularGaussianPRF(y = 0, x = 0, fwhm = fwhm, flux = 1, bkg = 0), affine_sky(frame, ang, t); band)
    end
    sc = JointScene(imgs, frame)
    rt = J.RadiusTable(sc, [im.psf for im in imgs], [im.weight for im in imgs]; fit_rad = 3, model_rad_max = 30)
    model = zeros(length(sc.data)); J.render!(model, sc, θt, J.footprint(sc, θt, rt))
    imgs = map(enumerate(imgs)) do (e, im)
        bg = [(r = world_to_grid(frame, im.to_sky(y, x)...); neb(r[1], r[2])) for y in 1:n, x in 1:n]
        JointImage(J.image_view(sc, model, e) .+ sky .+ bg .+ sqrt(sky) .* randn(rng, n, n), im.weight, im.psf, im.to_sky; band = im.band)
    end
    return (; imgs, frame, θt)
end

# Robust width of the flux pulls of the catalog's sources matched to the truth within 1 frame px, band column k.
function pull_width(c, θt, band, k)
    idx = [argmin((θt[1, :] .- c.u[i]) .^ 2 .+ (θt[2, :] .- c.v[i]) .^ 2) for i in eachindex(c.u)]
    ok = findall(hypot.(θt[1, idx] .- c.u, θt[2, idx] .- c.v) .< 1)
    z = (getproperty(c, Symbol(:flux_, band))[ok] .- θt[2 + k, idx[ok]]) ./ getproperty(c, Symbol(:flux_err_, band))[ok]
    z = filter(isfinite, z)
    return (quantile(z, 0.84) - quantile(z, 0.16)) / 2
end

# the joint statistics every catalog has by default (statistics.jl)
const QDEF = (:chisq, :npix, :crowding, :flux_chi2, :shift_chi2, :spread_model, :sharpness)

@testset "options and columns" begin
    on = JointLoopOptions(background_covariance = true)
    @test J.catalog_request((), JointLoopOptions()) == QDEF
    @test J.catalog_request((), on) == (QDEF..., :bkg_struct, :bkg_flag)
    @test J.catalog_request(("bkg_shift", :bkg_err_ratio), on) == (QDEF..., :bkg_struct, :bkg_flag, :bkg_err_ratio, :bkg_shift)
    @test_throws r"unknown columns bkg_foo; available: chisq, .*, bkg_struct, bkg_flag, bkg_err_ratio, bkg_shift, flux_forced" J.catalog_request((:bkg_foo,), on)
    @test_throws "column bkg_shift needs options.background_covariance = true" J.catalog_request((:bkg_shift,), JointLoopOptions())
    @test_throws "background_covariance_tol must be in (0, 1), got 0.0" J.check_options(JointLoopOptions(background_covariance_tol = 0))
    @test_throws "background_covariance needs fit.grad_support = :fit" J.check_options(
        JointLoopOptions(background_covariance = true, fit = JointFitOptions(grad_support = :model)))
    # the schema: core columns first, then the statistics, per band in band order, typed
    sch = J._catalog_schema([:A, :B], (:bkg_struct, :bkg_flag))
    @test [x.name for x in sch[(end - 3):end]] == [:bkg_struct_A, :bkg_struct_B, :bkg_flag_A, :bkg_flag_B]
    @test sch[end].T === Int8 && sch[end].empty === Int8(-1)
end

@testset "the solve's small products match plain ones, at every remainder of their unrolling" begin
    rng = StableRNG(11)
    for T in (Float32, Float64), m in (1, 5, 8), nq in (1, 3, 4, 7, 9), nc in (1, 2, 3, 6, 7)
        A = randn(rng, T, m, nq); B = randn(rng, T, nq, nc); C0 = randn(rng, T, m, nc); X = randn(rng, T, m, nc); tol = 50eps(T) * nq
        @test J._bc_mul!(copy(C0), A, B) ≈ A * B rtol = tol
        @test J._bc_mul!(copy(C0), A, B, -one(T), one(T)) ≈ C0 - A * B rtol = tol
        @test J._bc_tmul!(zeros(T, nq, nc), A, X) ≈ A' * X rtol = tol
    end
    # views into larger buffers, as the solve passes them
    K = randn(rng, Float32, 20, 20); Z = randn(rng, Float32, 20, 6)
    @test J._bc_mul!(view(zeros(Float32, 20, 9), 1:13, 2:4), view(K, 1:13, 1:13), view(Z, 1:13, 1:3)) ≈ K[1:13, 1:13] * Z[1:13, 1:3] rtol = 1e-5
end

@testset "Krylov solve: full GLS when exhausted, certified otherwise" begin
    rng = StableRNG(7)
    H = 4; P = 5; nb = 60
    w = J.BCWork(nb, P, H)
    for p in 1:nb
        w.su[p] = 0.6 * (rand(rng) - 0.5); w.sv[p] = 0.6 * (rand(rng) - 0.5); w.sw[p] = 1.0; w.ld[p] = 1.0 + rand(rng); w.dg[p] = 1.0
    end
    m = J._bc_nodes!(w, 1:nb, (0, 0), H)
    X = randn(rng, m, m); Kn = 5 .* X * X' ./ m
    B = randn(rng, nb, 3); y = randn(rng, nb)
    T = zeros(nb, m)
    for p in 1:nb, t in 1:16; q = w.tq[t, p]; q > 0 && (T[p, q] += w.tw[t, p]); end
    A = I + T * Kn * T'
    Hf = B' * (A \ B); gf = B' * (A \ y)
    @test m < J._BC_KCAP
    # a tolerance below the certificate's floor: the basis grows until no new direction remains, the projection full GLS
    k, cert = J._bc_krylov!(w, copy(Kn), m, nb, B, y, 1e-15, 0)
    @test k > 3 && isapprox(w.Hb, Hf; rtol = 1e-8) && isapprox(w.gb, gf; rtol = 1e-8)
    k, cert = J._bc_krylov!(w, copy(Kn), m, nb, B, y, 0.01, 0)
    @test cert
    Hk = copy(w.Hb); EE = copy(w.EE)
    # H_k ⪯ H ⪯ H_k + E'E, and the certificate bounds the true excess of the flux error
    @test eigmin(Symmetric(Hf - Hk)) > -1e-9 * maximum(abs, Hf) && eigmin(Symmetric(Hk + EE - Hf)) > -1e-9 * maximum(abs, Hf)
    # the certificate bounds the flux error's excess whatever the other bands add about the position
    cert = J._bc_cert(Hk, EE)
    @test cert <= 0.01
    for s in (0.0, 1e-3, 1e-1, 1.0, 10.0, 1e3), _ in 1:20
        Z = randn(rng, 2, 2); D = zeros(3, 3); D[1:2, 1:2] = s * Z * Z' * maximum(abs, Hf)
        @test sqrt(inv(Hk + D)[3, 3] / inv(Hf + D)[3, 3]) - 1 <= cert + 1e-10
    end
    @test J._bc_cert([1.0 2 0; 2 1 0; 0 0 1], zeros(3, 3)) == Inf     # not positive definite
    # preconditioned by Kn's leading eigenmodes (P ⪯ A): full GLS at a tight tolerance, and H ⪯ H_k + E'P⁻¹E at 1%
    ev = eigen(Symmetric(Kn)); top = sortperm(ev.values; rev = true)[1:8]
    U = zeros((2H + 1)^2, 8); for q in 1:m; U[w.nodes[q], :] .= ev.vectors[q, top] .* sqrt.(ev.values[top]); end
    r = J._bc_precond!(w, m, nb, 1.0, 0.0, U, zeros((2H + 1)^2, 0))
    @test r == 8
    k, cert = J._bc_krylov!(w, copy(Kn), m, nb, B, y, 1e-15, r)
    @test isapprox(w.Hb, Hf; rtol = 1e-8) && isapprox(w.gb, gf; rtol = 1e-8)
    k, cert = J._bc_krylov!(w, copy(Kn), m, nb, B, y, 0.01, r)
    @test cert && eigmin(Symmetric(Hf - w.Hb)) > -1e-9 * maximum(abs, Hf) && eigmin(Symmetric(w.Hb + w.EE - Hf)) > -1e-9 * maximum(abs, Hf)
    @test J._bc_cert(w.Hb, w.EE) <= 0.01
    # in Float32 (the GPU question): the same columns, the bounds, and the projection within Float32 rounding of Float64's
    k64, c64 = J._bc_krylov!(w, copy(Kn), m, nb, B, y, 0.01, r); H64 = copy(w.Hb)
    w32 = J.BCWork(nb, P, H, Float32); w32.tq .= w.tq; w32.tw .= w.tw; append!(empty!(w32.nodes), w.nodes)
    r32 = J._bc_precond!(w32, m, nb, 1.0, 0.0, U, zeros((2H + 1)^2, 0))
    k32, c32 = J._bc_krylov!(w32, Float32.(Kn), m, nb, Float32.(B), Float32.(y), 0.01, r32)
    @test (k32, c32) == (k64, c64) && isapprox(Float64.(w32.Hb), H64; rtol = 1e-4)
    @test eigmin(Symmetric(Hf - Float64.(w32.Hb))) > -1e-4 * maximum(abs, Hf)
    @test J._bc_cert(w32.Hb, w32.EE) >= 100eps(Float32)
end

@testset "Float32 solve: no false certificate when the projection is ill-conditioned" begin
    # ten aligned exposures (the same pixel positions), a smooth covariance 1e4 times the pixel variance: the projected
    # matrix is ill-conditioned, and a Float32 certificate must either fail or still bound the true excess
    rng = StableRNG(11); H = 6; P = 5; nimg = 10; npx = 49; nb = nimg * npx
    pos = [(0.6 * (i - 4) + 0.05 * randn(rng), 0.6 * (j - 4) + 0.05 * randn(rng)) for i in 1:7 for j in 1:7]
    for T in (Float64, Float32)
        w = J.BCWork(nb, P, H, T)
        for e in 1:nimg, (k, (u, v)) in enumerate(pos)
            p = (e - 1) * npx + k; w.su[p] = u; w.sv[p] = v; w.sw[p] = 1.0; w.ld[p] = 1.0; w.dg[p] = 1.0
        end
        m = J._bc_nodes!(w, 1:nb, (0, 0), H)
        nodes = [(rem(q - 1, 2H + 1), div(q - 1, 2H + 1)) for q in w.nodes]
        Kn = [1e4 * exp(-((a[1] - c[1])^2 + (a[2] - c[2])^2) / (2 * 3.0^2)) for a in nodes, c in nodes]
        x = repeat([exp(-(u^2 + v^2) / 2) for (u, v) in pos], nimg)
        B = hcat(randn(rng, nb), randn(rng, nb), x); y = randn(rng, nb)
        Tt = zeros(nb, m); for p in 1:nb, t in 1:16; Tt[p, w.tq[t, p]] += w.tw[t, p]; end
        A = Symmetric(I + Tt * Kn * Tt'); Hf = Symmetric(B' * (A \ B))
        k, cert = J._bc_krylov!(w, T.(Kn), m, nb, T.(B), T.(y), 0.003, 0)
        Hk = Symmetric(Float64.(w.Hb))
        excess = sqrt(maximum(eigvals(Matrix(Hf), Matrix(Hk)))) - 1
        @test !cert || excess <= 0.003 + 1e-6
    end
end

@testset "Float32 solve: copilot's ill-conditioned case is not certified falsely" begin
    # ten identical stamps (y, x in -3:3), A(r) = exp(-r²/4), G(r) = exp(-r²/(2·16²)), (a, b) = (1, 1e4), derivative rows
    # [5000yP, 5000xP, P], both templates' preconditioners, tolerance 0.003
    H = 4; P = 5; nn = 2H + 1; grid = [(rem(q - 1, nn), div(q - 1, nn)) for q in 1:nn^2]
    dist(p, q) = hypot(grid[p][1] - grid[q][1], grid[p][2] - grid[q][2])
    Af = [exp(-dist(p, q)^2 / 4) for p in 1:nn^2, q in 1:nn^2]; Gf = [exp(-dist(p, q)^2 / (2 * 16.0^2)) for p in 1:nn^2, q in 1:nn^2]
    ea = eigen(Symmetric(Af)); eg = eigen(Symmetric(Gf))
    UA = J._bc_lowrank(max.(ea.values, 0.0), ea.vectors); UG = J._bc_lowrank(eg.values, eg.vectors)
    px = [(y, x) for y in -3:3 for x in -3:3]; nb = 10 * length(px)
    rng = StableRNG(5)
    for T in (Float64, Float32)
        w = J.BCWork(nb, P, H, T)
        for e in 1:10, (k, (yy, xx)) in enumerate(px)
            p = (e - 1) * length(px) + k; w.su[p] = yy; w.sv[p] = xx; w.sw[p] = 1.0; w.ld[p] = 1.0; w.dg[p] = 1.0
        end
        m = J._bc_nodes!(w, 1:nb, (0, 0), H)
        Kn = [Af[w.nodes[p], w.nodes[q]] + 1e4 * Gf[w.nodes[p], w.nodes[q]] for p in 1:m, q in 1:m]
        Pv = [exp(-(yy^2 + xx^2) / 2) for (yy, xx) in px]
        B = repeat(hcat(5000 .* first.(px) .* Pv, 5000 .* last.(px) .* Pv, Pv), 10); y = randn(rng, nb)
        Tt = zeros(nb, m); for p in 1:nb, t in 1:16; Tt[p, w.tq[t, p]] += w.tw[t, p]; end
        Hf = Symmetric(B' * (Symmetric(I + Tt * Kn * Tt') \ B))
        r = J._bc_precond!(w, m, nb, 1.0, 1e4, UA, UG)
        k, cert = J._bc_krylov!(w, T.(Kn), m, nb, T.(B), T.(y), 0.003, r)
        excess = sqrt(maximum(eigvals(Matrix(Hf), Matrix(Symmetric(Float64.(w.Hb)))))) - 1
        @test !cert || excess <= 0.003 + 1e-6
    end
end

@testset "a correction whose covariance is not positive definite is rejected" begin
    # a real run's source (u, v, one band's flux) whose stamps held two usable pixels: the ridged inverses of its
    # singular blocks gave Σ + Vi - V0 an eigenvalue of -5e16, and _sky_errors a negative variance
    Σb = [1110.8058747017506 48.40127592948339 3.917796450819195e7; 48.40127592948339 2.1100197677220747 1.7070345146462326e6; 3.917796450819195e7 1.7070345146462326e6 1.3818065530113242e12]
    Vi = [12121.449733791918 528.1610009201853 4.275224338249803e8; 528.1610009201853 23.01689850942513 1.862793837482364e7; 4.275224338249803e8 1.862793837482364e7 1.5078696685162965e13]
    V0 = [4.228513910808507e7 1.8424397599181402e6 1.4913950123140242e12; 1.8424397599181402e6 80278.42366939537 6.4982769913179504e10; 1.4913950123140242e12 6.4982769913179504e10 5.26014370508605e16]
    w = J.BCWork(4, 3, 1, Float64); act = [1, 2, 3]
    Σ = reshape(Σb, 3, 3, 1)
    w.Vi .= Vi; w.V0 .= V0
    @test eigmin(Symmetric(Σb + Vi - V0)) < 0 && !J._bc_covariance_ok(Σ, 1, act, w)
    # a healthy correction (Vi ⪰ V0) passes; positive variances with a correlation above 1 do not
    w.V0 .= Σb ./ 4; w.Vi .= Σb ./ 2
    @test J._bc_covariance_ok(Σ, 1, act, w)
    w.V0 .= 0; w.Vi .= [0 2 0; 2 0 0; 0 0 0]
    @test !J._bc_covariance_ok(reshape(Matrix(1.0I, 3, 3), 3, 3, 1), 1, act, w)
end

@testset "Float32 stage in Jy-like units" begin
    # data 1e-10 times smaller, weights 1e20 larger: the pair weights would overflow Float32 without their band scaling
    F = nebula_field(; N = 40)
    s = 1e-10
    imgs = [JointImage(im.data .* s, im.weight ./ s^2, im.psf, im.to_sky; band = im.band) for im in F.imgs]
    Rj = fit_joint_multipass(imgs, F.frame; options = JointLoopOptions(background_covariance = true), T = Float32)
    bc = Rj.background_covariance
    @test all(L -> count(isfinite, L) > length(L) / 2, bc.ell) && bc.n_failed == 0
end

@testset "background covariance end to end" begin
    F = nebula_field()
    R0 = fit_joint_multipass(F.imgs, F.frame)
    @test R0.background_covariance === nothing
    @test propertynames(R0.catalog)[1:20] == (:source_id, :u, :v, :ra, :dec, :u_err, :v_err, :uv_cov, :ra_err, :dec_err, :radec_cov, :flux_A, :flux_B, :flux_err_A, :flux_err_B,
                                              :significance, :significance_A, :significance_B, :nimg, :pass_number)
    @test R0.catalog.source_id == 1:length(R0.catalog)
    o = JointLoopOptions(background_covariance = true)
    R1 = fit_joint_multipass(F.imgs, F.frame; options = o, columns = (:bkg_shift, :bkg_err_ratio))
    c0 = R0.catalog; c1 = R1.catalog
    @test propertynames(c1)[1:length(propertynames(c0))] == propertynames(c0)
    @test propertynames(c1)[(length(propertynames(c0)) + 1):end] ==
          (:bkg_struct_A, :bkg_struct_B, :bkg_flag_A, :bkg_flag_B, :bkg_err_ratio_A, :bkg_err_ratio_B, :bkg_shift_A, :bkg_shift_B)
    @test eltype(c1.bkg_flag_A) === Int8 && eltype(c1.bkg_struct_A) === Float32
    @test all(in(Int8.(-1:3)), c1.bkg_flag_A) && count(==(Int8(0)), c1.bkg_flag_A) > length(c1) / 2
    # statistics only where the band was corrected; the error only grows with a covariance (ratio >= 1)
    ok = c1.bkg_flag_A .== 0
    @test all(isfinite, c1.bkg_struct_A[ok]) && all(isnan, c1.bkg_struct_A[.!ok .& (c1.bkg_flag_A .!= 1)])
    @test all(>=(1 - 1e-6), c1.bkg_err_ratio_A[ok])
    # the structured sky makes the fit's errors too small; the correction calibrates them
    @test pull_width(c1, F.θt, :A, 1) < min(1.4, pull_width(c0, F.θt, :A, 1))
    @test pull_width(c1, F.θt, :B, 2) < pull_width(c0, F.θt, :B, 2)
    bc = R1.background_covariance
    @test bc.n_failed == 0 && length(bc.eps2) == 2 && all(>=(0), bc.eps2) && size(bc.a[1]) == size(bc.b[1])
    @test_throws "column bkg_shift needs options.background_covariance = true" fit_joint_multipass(F.imgs, F.frame; columns = (:bkg_shift,))
    # a Float32 scene solves in Float32: the same correction, within Float32 rounding of the fit
    R3 = fit_joint_multipass(F.imgs, F.frame; options = o, T = Float32)
    @test R3.background_covariance.n_failed == 0
    @test abs(pull_width(R3.catalog, F.θt, :A, 1) - pull_width(c1, F.θt, :A, 1)) < 0.05
end

@testset "columns through plans and tiles" begin
    F = nebula_field(; N = 30)
    o = JointLoopOptions(background_covariance = true, max_iter = 2, min_growth = 0)
    plan = plan_tiles(F.imgs, F.frame; options = o, columns = (:bkg_shift,))
    @test plan.columns == (QDEF..., :bkg_struct, :bkg_flag, :bkg_shift)
    mktempdir() do dir
        write_plan(joinpath(dir, "plan"), plan)
        @test read_plan(joinpath(dir, "plan")).columns == plan.columns
        @test read_cell(joinpath(dir, "plan"), 1).columns == plan.columns
    end
    R = fit_tile(plan, 1, F.imgs)
    @test hasproperty(R.catalog, :bkg_shift_B) && hasproperty(R.catalog, :depth) && eltype(R.catalog.bkg_flag_A) === Int8
    # an empty merge keeps the schema's types
    m = J._merge_catalogs([], [:A, :B], 1, 1.0, plan.columns)
    @test eltype(m[1].bkg_flag_A) === Int8 && eltype(m[1].bkg_struct_B) === Float32
    @test merge_tiles(plan, 1, [R]).catalog.bkg_flag_A == R.catalog.bkg_flag_A[R.catalog.depth .>= 0]
end
