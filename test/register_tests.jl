using CrowdPhot
using CrowdPhot.Astrometry
using CrowdPhot.Astrometry: map_frame, friends_of_friends, V2
using CrowdPhot.Joint: TanGrid, grid_to_world, world_to_grid
using LinearAlgebra: BLAS, I, norm
using StableRNGs: StableRNG
using Test

const ASTROMETRIC = (:ra, :dec, :parallax, :pmra, :pmdec)

function gaia_table(ra, dec; σ)
    n = length(ra)
    t = (; source_id = collect(Int64, 1:n), ra, dec, parallax = zeros(n), pmra = zeros(n), pmdec = zeros(n), phot_g_mean_mag = fill(18.0, n), ruwe = ones(n))
    for c in ASTROMETRIC
        # the motions' errors negligible: the positions are perturbed by σ alone, so the stated errors are the true ones
        t = merge(t, (; Symbol(c, :_error) => c in (:ra, :dec) ? σ : fill(1e-4, n)))
    end
    for a in 1:5, b in (a + 1):5
        t = merge(t, (; Symbol(ASTROMETRIC[a], :_, ASTROMETRIC[b], :_corr) => zeros(n)))
    end
    return t
end

# A mosaic of `ne` dithered images, each rotated a little, whose file WCSs are off by their own true correction δ_e (the
# sky position at pixel p is the WCS at p + δ_e(p)); `maps` are those corrections with an error of their own (a shift and
# a scale, as a single-image fit leaves), and `nomap` images have none and are 3 px off besides.  Gaia lists the
# brightest stars.
function mosaic(; gaia_sigma = (rng, n) -> 0.2 .+ 1.8 .* rand(rng, n), ne = 6, n = 2500, ny = 400, nx = 400, σpx = 0.01, seed = 2, nomap = Int[], ngaia = 300, band = (e -> "F158"), epoch = (e -> 60000.0 + e),
                order = 2, offsets = [(20 * cos(2π * e / ne), 20 * sin(2π * e / ne)) for e in 1:ne])
    rng = StableRNG(seed)
    F0 = TanGrid(150.0, 20.0, 0.11, 2ny, 2nx)
    sky = [grid_to_world(F0, F0.cy + (ny + 300) * (rand(rng) - 0.5), F0.cx + (nx + 300) * (rand(rng) - 0.5)) for _ in 1:n]
    mag = 18 .+ 6 .* rand(rng, n)
    mf = map_frame(ny, nx, 1)
    images = []; catalogs = []; maps = []; truth = []
    for e in 1:ne
        ra, dec = grid_to_world(F0, F0.cy + offsets[e][1], F0.cx + offsets[e][2])
        F = TanGrid(ra, dec, 0.11, ny, nx); rot = 3.0 * (e - (ne + 1) / 2); c, s = cosd(rot), sind(rot); cy0, cx0 = (ny + 1) / 2, (nx + 1) / 2
        to_sky = (y, x) -> grid_to_world(F, F.cy + c * (y - cy0) - s * (x - cx0), F.cx + s * (y - cy0) + c * (x - cx0))
        function to_pix(r, d)
            row, col = world_to_grid(F, r, d); dy, dx = row - F.cy, col - F.cx
            return (cy0 + c * dy + s * dx, cx0 - s * dy + c * dx)
        end
        a = 0.02 * randn(rng, 6); off = e in nomap ? 3.0 : 0.0
        δ(y, x) = (qy = (y - mf.y0) / mf.h; qx = (x - mf.x0) / mf.h;
                   (off + 0.2 + a[1] + 0.05qy + a[2] * qx + 0.04qx^2 + a[3] * qx * qy, -0.1 + a[4] + 0.03qx + a[5] * qy - 0.03qy^2 + a[6] * qy^2))
        ys = Float64[]; xs = Float64[]; ms = Float64[]
        for k in 1:n
            w = to_pix(sky[k]...); p = w
            for _ in 1:8; p = w .- δ(p...); end
            (3 <= p[1] <= ny - 2 && 3 <= p[2] <= nx - 2) || continue
            push!(ys, p[1] + σpx * randn(rng)); push!(xs, p[2] + σpx * randn(rng)); push!(ms, mag[k])
        end
        m = length(ys); b = band(e)
        push!(catalogs, (; y = ys, x = xs, y_err = fill(σpx, m), x_err = fill(σpx, m), xy_cov = zeros(m),
                         Symbol(:flux_, b) => 10 .^ (-0.4 .* (ms .- 30)), Symbol(:flux_err_, b) => 10 .^ (-0.4 .* (ms .- 30)) ./ 1000,
                         Symbol(:mag_, b) => ms))
        push!(images, (; name = "img$e", band = b, ny, nx, pixel_origin = 1, to_sky, epoch = epoch(e), observer = [1.0, 0.0, 0.0]))
        # the map from the single-image fit: the truth but a shift and a scale (0.03 px, 1e-4), the same kind of error everywhere
        ε = (0.03 * randn(rng), 0.03 * randn(rng), 0.02 * randn(rng), 0.02 * randn(rng))
        cy = zeros(6); cx = zeros(6)
        cy[1] = 0.2 + a[1] + ε[1]; cy[2] = 0.05 + ε[3]; cy[3] = a[2]; cy[4] = 0.0; cy[5] = a[3]; cy[6] = 0.0
        cx[1] = -0.1 + a[4] + ε[2]; cx[2] = a[5]; cx[3] = 0.03 + ε[4]; cx[4] = 0.0; cx[5] = 0.0; cx[6] = 0.0
        # poly_terms(2) order: (0,0), (1,0), (0,1), (2,0), (1,1), (0,2): qy^i qx^j
        cy[6] = 0.04; cx[4] = -0.03 + a[6]
        push!(maps, e in nomap ? nothing : AstrometricMap(; cy, cx, mf.y0, mf.x0, mf.h, covariance = zeros(12, 12)))
        push!(truth, δ)
    end
    G = sortperm(mag)[1:ngaia]; σg = gaia_sigma(rng, ngaia)
    dec = last.(sky[G]) .+ σg .* randn(rng, ngaia) ./ 3.6e6               # Gaia's positions with its stated errors
    gaia = gaia_table(first.(sky[G]) .+ σg .* randn(rng, ngaia) ./ 3.6e6 ./ cosd.(dec), dec; σ = σg)
    return (; images, catalogs, maps, truth, gaia)
end

# the largest distance (px) of each image's final map from its true correction, over its catalog's stars
maxerr(r, m) = maximum(maximum(hypot((r.maps[e](y, x) .- m.truth[e](y, x))...) for (y, x) in zip(m.catalogs[e].y, m.catalogs[e].x)) for e in eachindex(m.images))

@testset "Friends of friends on a grid" begin
    rng = StableRNG(3)
    u = [V2(100 * rand(rng), 100 * rand(rng)) for _ in 1:2000]
    g = friends_of_friends(u, 1.2)
    # against the pairs themselves: linked points share a group, and a group is connected by links
    for i in eachindex(u), j in (i + 1):length(u)
        norm(u[i] - u[j]) <= 1.2 && @test g[i] == g[j]
    end
    @test all(g[i] <= i for i in eachindex(u))
    @test friends_of_friends(V2[], 1.0) == Int[]
end

@testset "The common part and the gauge" begin
    # two images at order 1 (3 terms per axis): image 2's own order is 0
    nt = 3; N = Matrix(1.0I, 4nt, 4nt); b = collect(1.0:(4nt))
    sol = CrowdPhot.Astrometry.solve_group(N, b, nt, [1, 0], 1)
    # its linear terms are the common ones, image 1's (the only image with its own)
    @test sol.Θ[2:3, 2] ≈ sol.Θ[2:3, 1] && sol.Θ[5:6, 2] ≈ sol.Θ[5:6, 1] && all(!iszero, sol.Θ[2:3, 1])
    # common order 0: no common linear part, so image 1's own linear terms average to zero alone, and image 2 has none
    sol = CrowdPhot.Astrometry.solve_group(N, b, nt, [1, 0], 0)
    @test all(iszero, sol.Θ[[2, 3, 5, 6], :])
    # neither image has its own linear terms, and the common order is 1: one set they share
    sol = CrowdPhot.Astrometry.solve_group(N, b, nt, [0, 0], 1; cov = true)
    @test sol.Θ[2:3, 1] ≈ sol.Θ[2:3, 2] && all(!iszero, sol.Θ[2:3, 1]) && sol.Σ[2, 2] ≈ sol.Σ[nt * 2 + 2, nt * 2 + 2]
end

@testset "Register: maps recovered, sign, coarse alignment" begin
    m = mosaic(; nomap = [4])
    r = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = AstrometryOptions(max_order = 3, snr_min = 20.0))
    # the maps are the truth within their stated errors (err_rel and err_common together, about 2.5 mpx here)
    @test maxerr(r, m) < 0.015
    t = r.report.images
    ratio = [sqrt(sum(abs2, [r.maps[e](y, x)[a] - m.truth[e](y, x)[a] for (y, x) in zip(m.catalogs[e].y, m.catalogs[e].x)]) / length(m.catalogs[e].y)) /
             (a == 1 ? hypot(t.err_rel_y[e], t.err_common_y[e]) : hypot(t.err_rel_x[e], t.err_common_x[e])) * 1000 for e in 1:6 for a in 1:2]
    @test 0.3 < sum(ratio) / length(ratio) < 2
    @test r.report.coarse[4] !== nothing && all(isapprox.(r.report.coarse[4], m.truth[4](200.5, 200.5); atol = 0.1))   # 3 px and its own correction
    @test r.report.linearization_error <= 1e-4
    @test r.report.error_model === :fitted && all(<(2), r.report.images.floor)     # mpx: the errors are as stated
    @test 0.7 < r.report.reference_scale < 1.3
    @test all(2 .<= r.report.orders .<= 3)
    @test all(t.n_det .> 500) && all(t.n_ref .> 50)
    # mpx: a detection against its star's five others (10 mpx each), and against Gaia (0.2 to 2 mas, about 2 to 18 mpx)
    @test all(x -> 9 < x < 13, t.rms_int_x) && all(x -> 9 < x < 20, t.rms_ref_y)
    @test all(isnan, t.band_x) && all(isnan, t.epoch_x)                       # one band, one epoch
    @test all(t.excluded .== false)
    # the map files' covariance is the increment's, the map's center and scale the image's
    @test all(r.maps[e].covariance !== nothing && r.maps[e].h == 200.0 for e in 1:6)
end

@testset "Register: exclude, checks, and the thread count" begin
    m = mosaic(; band = e -> isodd(e) ? "F158" : "F213", epoch = e -> e <= 3 ? 60000.0 : 60100.0)
    r = (@test_logs (:warn, r"span 100.0 days") match_mode = :any register_images(m.catalogs, m.images, m.gaia; maps = m.maps,
                     options = AstrometryOptions(max_order = 2, snr_min = 20.0), register = RegisterOptions(exclude = ["img2"])))
    @test maxerr(r, m) < 0.01
    t = r.report.images
    @test t.excluded == [false, true, false, false, false, false] && isnan(t.band_x[2]) && isfinite(t.band_x[1])
    # the excluded image's statistics are of its own final map
    @test t.n_det[2] > 500 && t.n_ref[2] > 50 && 9 < t.rms_int_x[2] < 13
    @test all(isfinite, t.epoch_x[[1, 3, 4, 5, 6]]) && t.epoch == [1, 1, 1, 2, 2, 2]
    @test all(abs.(t.dmag[isfinite.(t.dmag)]) .< 1)        # mmag: the magnitudes are the same in every image
    # the same maps to the last bit whatever BLAS's threads
    nb = BLAS.get_num_threads()
    try
        BLAS.set_num_threads(1)
        r1 = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = AstrometryOptions(max_order = 2, snr_min = 20.0))
        BLAS.set_num_threads(max(2, nb))
        r2 = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = AstrometryOptions(max_order = 2, snr_min = 20.0))
        @test all(r1.maps[e].cy == r2.maps[e].cy && r1.maps[e].cx == r2.maps[e].cx for e in 1:6)
    finally
        BLAS.set_num_threads(nb)
    end
end

@testset "Register: a chain of images without maps, and photometric offsets" begin
    # three images in a row, only the first with a map, the third overlapping only the second: each aligned in turn
    m = mosaic(; ne = 3, offsets = [(0.0, -220.0), (0.0, 0.0), (0.0, 220.0)], nomap = [2, 3])
    r = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = AstrometryOptions(max_order = 2, snr_min = 20.0))
    @test all(isapprox.(r.report.coarse[3], m.truth[3](200.5, 200.5); atol = 0.1))
    @test maxerr(r, m) < 0.03                     # the third image's far side rests on its own stars alone
    # one image 0.1 mag fainter than the others: its offset from the band's mean is 0.1 (1 - 1/6) mag
    m = mosaic()
    c3 = m.catalogs[3]; m.catalogs[3] = merge(c3, (; mag_F158 = c3.mag_F158 .+ 0.1))
    r = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = AstrometryOptions(max_order = 2, snr_min = 20.0))
    @test isapprox(r.report.images.dmag[3], 100 * 5 / 6; atol = 3) && all(d -> isapprox(d, -100 / 6; atol = 3), r.report.images.dmag[[1, 2, 4, 5, 6]])
end

@testset "Register: the error model" begin
    # Gaia's errors all alike: its scale and floor are one term, and the floor is fitted alone; the detections' floors still fit
    m = mosaic(; gaia_sigma = (rng, n) -> fill(0.5, n), σpx = 0.01)
    r = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = AstrometryOptions(max_order = 2, snr_min = 20.0))
    @test r.report.error_model === :degenerate && r.report.reference_scale == 1.0 && all(<(2), r.report.images.floor)
    @test maxerr(r, m) < 0.01
    # detections noisier than stated (20 mpx, stated 10): a floor of about 17 mpx
    m = mosaic(; σpx = 0.02)
    m = merge(m, (; catalogs = [merge(c, (; y_err = c.y_err ./ 2, x_err = c.x_err ./ 2)) for c in m.catalogs]))
    r = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = AstrometryOptions(max_order = 2, snr_min = 20.0))
    @test all(f -> 14 < f < 20, r.report.images.floor)
end

@testset "Register: errors" begin
    m = mosaic(; ne = 3)
    @test_throws "exclude names images not in the run: nope" register_images(m.catalogs, m.images, m.gaia; maps = m.maps, register = RegisterOptions(exclude = ["nope"]))
    @test_throws "exclude leaves no image in the solve" register_images(m.catalogs, m.images, m.gaia; maps = m.maps, register = RegisterOptions(exclude = ["img1", "img2", "img3"]))
    # an image far from the others, sharing no stars, with no reference star: named
    far = merge(m.images[3], (; name = "far", to_sky = (y, x) -> m.images[3].to_sky(y + 5000, x)))
    @test_throws r"can't be tied to the reference: \{far\}" register_images(m.catalogs, [m.images[1], m.images[2], far], m.gaia; maps = [m.maps[1], m.maps[2], nothing],
                                                                            options = AstrometryOptions(snr_min = 20.0))
end
