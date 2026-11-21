using CrowdPhot
using CrowdPhot.Joint
using CrowdPhot.PSF: CircularGaussianPRF
using StableRNGs: StableRNG
using LinearAlgebra: eigmin, eigen, Symmetric, I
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

@testset "options and columns" begin
    on = JointLoopOptions(background_covariance = true)
    @test J._catalog_request((), JointLoopOptions()) == ()
    @test J._catalog_request((), on) == (:bkg_struct, :bkg_flag)
    @test J._catalog_request(("bkg_shift", :bkg_err_ratio), on) == (:bkg_struct, :bkg_flag, :bkg_err_ratio, :bkg_shift)
    @test_throws "unknown columns bkg_foo; available: bkg_struct, bkg_flag, bkg_err_ratio, bkg_shift" J._catalog_request((:bkg_foo,), on)
    @test_throws "column bkg_shift needs options.background_covariance = true" J._catalog_request((:bkg_shift,), JointLoopOptions())
    @test_throws "background_covariance_tol must be in (0, 1), got 0.0" J.check_options(JointLoopOptions(background_covariance_tol = 0))
    @test_throws "background_covariance and psf_model_error need fit.grad_support = :fit" J.check_options(
        JointLoopOptions(psf_model_error = true, fit = JointFitOptions(grad_support = :model)))
    # the schema: core columns first, then the statistics, per band in band order, typed
    sch = J._catalog_schema([:A, :B], (:bkg_struct, :bkg_flag))
    @test [x.name for x in sch[(end - 3):end]] == [:bkg_struct_A, :bkg_struct_B, :bkg_flag_A, :bkg_flag_B]
    @test sch[end].T === Int8 && sch[end].empty === Int8(-1)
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
    k, cert = J._bc_krylov!(w, copy(Kn), m, nb, B, y, 1e-14, 0)
    @test cert && k > 3 && isapprox(w.Hb, Hf; rtol = 1e-8) && isapprox(w.gb, gf; rtol = 1e-8)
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
    k, cert = J._bc_krylov!(w, copy(Kn), m, nb, B, y, 1e-14, r)
    @test cert && isapprox(w.Hb, Hf; rtol = 1e-8) && isapprox(w.gb, gf; rtol = 1e-8)
    k, cert = J._bc_krylov!(w, copy(Kn), m, nb, B, y, 0.01, r)
    @test cert && eigmin(Symmetric(Hf - w.Hb)) > -1e-9 * maximum(abs, Hf) && eigmin(Symmetric(w.Hb + w.EE - Hf)) > -1e-9 * maximum(abs, Hf)
    @test J._bc_cert(w.Hb, w.EE) <= 0.01
end

@testset "background covariance end to end" begin
    F = nebula_field()
    R0 = fit_joint_multipass(F.imgs, F.frame)
    @test R0.background_covariance === nothing
    @test propertynames(R0.catalog) == (:u, :v, :ra, :dec, :u_err, :v_err, :uv_cov, :flux_A, :flux_B, :flux_err_A, :flux_err_B, :significance,
                                        :significance_A, :significance_B, :nimg, :pass_number)
    o = JointLoopOptions(background_covariance = true, psf_model_error = true)
    R1 = fit_joint_multipass(F.imgs, F.frame; options = o, columns = (:bkg_shift, :bkg_err_ratio))
    c0 = R0.catalog; c1 = R1.catalog
    @test propertynames(c1)[1:16] == propertynames(c0)
    @test propertynames(c1)[17:end] == (:bkg_struct_A, :bkg_struct_B, :bkg_flag_A, :bkg_flag_B, :bkg_err_ratio_A, :bkg_err_ratio_B, :bkg_shift_A, :bkg_shift_B)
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
    # the PSF-model error alone: a diagonal reweighting, no background columns
    R2 = fit_joint_multipass(F.imgs, F.frame; options = JointLoopOptions(psf_model_error = true))
    @test propertynames(R2.catalog) == propertynames(c0) && R2.background_covariance.a === nothing
    @test_throws "column bkg_shift needs options.background_covariance = true" fit_joint_multipass(F.imgs, F.frame; columns = (:bkg_shift,))
end

@testset "columns through plans and tiles" begin
    F = nebula_field(; N = 30)
    o = JointLoopOptions(background_covariance = true, max_iter = 2, min_growth = 0)
    plan = plan_tiles(F.imgs, F.frame; options = o, columns = (:bkg_shift,))
    @test plan.columns == (:bkg_struct, :bkg_flag, :bkg_shift)
    mktempdir() do dir
        write_plan(joinpath(dir, "plan"), plan)
        @test read_plan(joinpath(dir, "plan")).columns == plan.columns
        @test read_job(joinpath(dir, "plan"), 1).columns == plan.columns
    end
    R = fit_tile(plan, 1, F.imgs)
    @test hasproperty(R.catalog, :bkg_shift_B) && hasproperty(R.catalog, :depth) && eltype(R.catalog.bkg_flag_A) === Int8
    # an empty merge keeps the schema's types
    m = J._merge_catalogs([], [:A, :B], 1, 1.0, plan.columns)
    @test eltype(m[1].bkg_flag_A) === Int8 && eltype(m[1].bkg_struct_B) === Float32
    @test merge_tiles(plan, 1, [R]).catalog.bkg_flag_A == R.catalog.bkg_flag_A[R.catalog.depth .>= 0]
end
