using CrowdPhot
using CrowdPhot.Astrometry
using CrowdPhot.Astrometry: map_frame, friends_of_friends, V2
using CrowdPhot.Joint: TanGrid, grid_to_world, world_to_grid
using LinearAlgebra: BLAS, Diagonal, I, Symmetric, cholesky, diag, issuccess, norm
using SparseArrays: sparse
using Statistics: median
using StableRNGs: StableRNG
using Test

const ASTROMETRIC = (:ra, :dec, :parallax, :pmra, :pmdec)

function gaia_table(ra, dec; σ, pmra = zero(ra), pmdec = zero(ra))
    n = length(ra)
    t = (; source_id = collect(Int64, 1:n), ra, dec, parallax = zeros(n), pmra, pmdec, phot_g_mean_mag = fill(18.0, n), ruwe = ones(n), unreliable_astrometry = falses(n))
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
function mosaic(; gaia_sigma = (rng, n) -> 0.2 .+ 1.8 .* rand(rng, n), motion = (rng, n) -> (zeros(n), zeros(n)), ne = 6, n = 2500, ny = 400, nx = 400, σpx = 0.01, seed = 2, nomap = Int[], ngaia = 300, band = (e -> "F158"), epoch = (e -> 60000.0 + e),
                order = 2, offsets = [(20 * cos(2π * e / ne), 20 * sin(2π * e / ne)) for e in 1:ne], detector = e -> nothing, miss = e -> (zeros(6), zeros(6)), map_error = 1.0)
    rng = StableRNG(seed)
    F0 = TanGrid(150.0, 20.0, 0.11, 2ny, 2nx)
    sky = [grid_to_world(F0, F0.cy + (ny + 300) * (rand(rng) - 0.5), F0.cx + (nx + 300) * (rand(rng) - 0.5)) for _ in 1:n]
    mag = 18 .+ 6 .* rand(rng, n)
    pmra, pmdec = motion(rng, n)                                              # mas/yr; the positions above are at 2017.5 (Gaia DR4's epoch)
    skyat(k, t) = (dt = (t - 57936.375) / 365.25; (sky[k][1] + pmra[k] * dt / 3.6e6 / cosd(sky[k][2]), sky[k][2] + pmdec[k] * dt / 3.6e6))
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
            w = to_pix(skyat(k, epoch(e))...); p = w
            for _ in 1:8; p = w .- δ(p...); end
            (3 <= p[1] <= ny - 2 && 3 <= p[2] <= nx - 2) || continue
            push!(ys, p[1] + σpx * randn(rng)); push!(xs, p[2] + σpx * randn(rng)); push!(ms, mag[k])
        end
        m = length(ys); b = band(e)
        push!(catalogs, (; y = ys, x = xs, y_err = fill(σpx, m), x_err = fill(σpx, m), xy_cov = zeros(m),
                         Symbol(:flux_, b) => 10 .^ (-0.4 .* (ms .- 30)), Symbol(:flux_err_, b) => 10 .^ (-0.4 .* (ms .- 30)) ./ 1000,
                         Symbol(:mag_, b) => ms))
        push!(images, (; name = "img$e", band = b, ny, nx, pixel_origin = 1, to_sky, epoch = epoch(e), observer = [1.0, 0.0, 0.0], detector = detector(e)))
        # the map from the single-image fit: the truth but a shift and a scale (0.03 px, 1e-4), the same kind of error everywhere
        ε = map_error .* (0.03 * randn(rng), 0.03 * randn(rng), 0.02 * randn(rng), 0.02 * randn(rng))
        cy = zeros(6); cx = zeros(6)
        cy[1] = 0.2 + a[1] + ε[1]; cy[2] = 0.05 + ε[3]; cy[3] = a[2]; cy[4] = 0.0; cy[5] = a[3]; cy[6] = 0.0
        cx[1] = -0.1 + a[4] + ε[2]; cx[2] = a[5]; cx[3] = 0.03 + ε[4]; cx[4] = 0.0; cx[5] = 0.0; cx[6] = 0.0
        # poly_terms(2) order: (0,0), (1,0), (0,1), (2,0), (1,1), (0,2): qy^i qx^j
        cy[6] = 0.04; cx[4] = -0.03 + a[6]
        cy .-= miss(e)[1]; cx .-= miss(e)[2]                # a part of the truth the map lacks (`miss`, a detector's, say)
        push!(maps, e in nomap ? nothing : AstrometricMap(; cy, cx, mf.y0, mf.x0, mf.h, covariance = zeros(12, 12)))
        push!(truth, δ)
    end
    G = sortperm(mag)[1:ngaia]; σg = gaia_sigma(rng, ngaia)
    dec = last.(sky[G]) .+ σg .* randn(rng, ngaia) ./ 3.6e6               # Gaia's positions with its stated errors
    gaia = gaia_table(first.(sky[G]) .+ σg .* randn(rng, ngaia) ./ 3.6e6 ./ cosd.(dec), dec; σ = σg, pmra = pmra[G], pmdec = pmdec[G])
    return (; images, catalogs, maps, truth, gaia, pmra, pmdec, skyat)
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
    r = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = AstrometryOptions(max_order = 2, snr_min = 20.0), register = RegisterOptions(exclude = ["img2"]))
    @test r.report.proper_motions && length(r.report.stars.star) == r.report.n_stars
    @test_logs (:warn, r"span 100.0 days, and stars' motions are not fitted") match_mode = :any register_images(m.catalogs, m.images, m.gaia; maps = m.maps,
        options = AstrometryOptions(max_order = 2, snr_min = 20.0), register = RegisterOptions(exclude = ["img2"], proper_motions = false))
    @test maxerr(r, m) < 0.01
    t = r.report.images
    @test t.excluded == [false, true, false, false, false, false] && isnan(t.band_x[2]) && isfinite(t.band_x[1])
    # the excluded image's statistics are of its own final map
    @test t.n_det[2] > 500 && t.n_ref[2] > 50 && 9 < t.rms_int_x[2] < 13
    # an excluded image whose few stars match nothing in the solve can't be given a map: the error says to drop it
    lost = map(v -> v isa AbstractVector ? v[1:2] : v, m.catalogs[2]); lost = merge(lost, (; y = lost.y .+ 37.3, x = lost.x .+ 41.7))
    @test_throws "remove it from the run's images ([images].list)" register_images([m.catalogs[1], lost, m.catalogs[3:end]...], m.images, m.gaia;
        maps = m.maps, options = AstrometryOptions(max_order = 2, snr_min = 20.0), register = RegisterOptions(exclude = ["img2"]))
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
    # one image 0.1 mag fainter than the others: the band's offset is the median image's, so the image's is 0.1 mag and
    # the others' 0
    m = mosaic()
    c3 = m.catalogs[3]; m.catalogs[3] = merge(c3, (; mag_F158 = c3.mag_F158 .+ 0.1))
    r = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = AstrometryOptions(max_order = 2, snr_min = 20.0))
    @test isapprox(r.report.images.dmag[3], 100; atol = 3) && all(d -> isapprox(d, 0; atol = 3), r.report.images.dmag[[1, 2, 4, 5, 6]])
    # an excluded image 3 mag off (as an exposure whose guiding failed can be) is measured, and moves no other image's offset
    m = mosaic()
    c3 = m.catalogs[3]; m.catalogs[3] = merge(c3, (; mag_F158 = c3.mag_F158 .+ 3.0))
    r = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = AstrometryOptions(max_order = 2, snr_min = 20.0),
                        register = RegisterOptions(exclude = ["img3"]))
    @test isapprox(r.report.images.dmag[3], 3000; atol = 3) && all(d -> isapprox(d, 0; atol = 3), r.report.images.dmag[[1, 2, 4, 5, 6]])
    # a band with one image in the solve: it is the band's zero, and its excluded image is measured against it
    m = mosaic(; ne = 2, offsets = [(0.0, 0.0), (0.0, 20.0)])
    c2 = m.catalogs[2]; m.catalogs[2] = merge(c2, (; mag_F158 = c2.mag_F158 .+ 3.0))
    r = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = AstrometryOptions(max_order = 2, snr_min = 20.0),
                        register = RegisterOptions(exclude = ["img2"]))
    @test isapprox(r.report.images.dmag[1], 0; atol = 1e-9) && isapprox(r.report.images.dmag[2], 3000; atol = 3)
end

@testset "Register: the pixel-phase check" begin
    o = AstrometryOptions(max_order = 2, snr_min = 20.0)
    # no bias: none found, and each image's first harmonic is at the noise
    m = mosaic()
    r = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = o)
    ph = r.report.phase["F158"]
    @test ph.terms == 0 && ph.n > 1000 && length(ph.steps) == 3 && all(<(3), r.report.images.phase_rms_x) && all(<(3), r.report.images.phase_rms_y)
    # image 3's positions biased by 0.04 px with their phase: the check finds it in that image, and in the band, with a warning
    m = mosaic()
    b = CrowdPhot.Astrometry.PhaseBias([0.04, 0.0], [0.0, 0.04])
    c3 = m.catalogs[3]; bb = [CrowdPhot.Astrometry.phase_bias(b, y, x) for (y, x) in zip(c3.y, c3.x)]
    m.catalogs[3] = merge(c3, (; y = c3.y .+ first.(bb), x = c3.x .+ last.(bb)))
    r = @test_logs (:warn, r"band F158: its positions are still biased") (:warn, r"1 image's positions are still biased .* img3 ") match_mode = :any register_images(
        m.catalogs, m.images, m.gaia; maps = m.maps, options = o)
    im = r.report.images
    @test im.phase_rms_y[3] > 15 && im.phase_rms_x[3] > 15 && all(<(6), im.phase_rms_y[[1, 2, 4, 5, 6]]) && all(<(6), im.phase_rms_x[[1, 2, 4, 5, 6]])
    @test im.phase_p[3] < 1e-10 && r.report.phase["F158"].terms >= 1 && r.report.phase["F158"].p < 1e-10 && r.report.phase["F158"].rms_y > 2
end

@testset "Register: stars' motions" begin
    # a cluster moving (-3, -4) mas/yr with 0.3 mas/yr spread, a fifth of the stars field stars spread over 6 mas/yr, two
    # epochs two years apart (the cluster moves about 70 mpx between them)
    motion = (rng, n) -> (f = rand(rng, n) .< 0.2; (ifelse.(f, 6 .* randn(rng, n), -3 .+ 0.3 .* randn(rng, n)), ifelse.(f, 6 .* randn(rng, n), -4 .+ 0.3 .* randn(rng, n))))
    m = mosaic(; motion, epoch = e -> e <= 3 ? 60000.0 : 60730.5, seed = 4)
    o = AstrometryOptions(max_order = 2, snr_min = 20.0)
    r = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = o)
    rs = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = o, register = RegisterOptions(proper_motions = false))
    @test r.report.proper_motions && !rs.report.proper_motions
    # with motions the maps are the truth; kept fixed, the stars pull the second epoch's maps by the cluster's motion
    @test maxerr(r, m) < 0.015 && maxerr(rs, m) > 2 * maxerr(r, m)
    # the populations: the cluster's (population 1, the largest share) near (-3, -4) mas/yr and narrow, the field's broad,
    # and the outlier component (0); the number chosen by BIC
    p = r.report.populations; k1 = findfirst(==(1), p.population)
    @test count(.!p.outlier) == only(r.report.motions).populations >= 2 && count(p.outlier) == 1
    @test isapprox(p.pmra[k1], -3; atol = 0.2) && isapprox(p.pmdec[k1], -4; atol = 0.2) && 0.6 < p.share[k1] < 0.95 && p.pmra_sd[k1] < 0.6
    @test isapprox(sum(p.share), 1; atol = 1e-8)
    # the motions of the stars Gaia does not list, seen in both epochs, against their truth (each matched by its position
    # at the reference's time): their errors describe the differences, and the cluster's members are told from field stars
    st = r.report.stars; tm = r.report.reference_time
    truth = [m.skyat(j, tm) for j in eachindex(m.pmra)]
    q = [s for s in eachindex(st.star) if st.n_epochs[s] == 2 && st.ref_id[s] == 0]
    asec(ra, dec) = permutedims(hcat(dec, ra .* cosd(20))) .* 3600       # arcsec on the sky near the field (dec 20)
    js = Int.(CrowdPhot.Joint.nearest_within(CrowdPhot.Astrometry.KA.CPU(), asec(st.ra[q], st.dec[q]), asec(first.(truth), last.(truth)), 0.02))
    @test all(>(0), js)
    z = vcat((st.pmra[q] .- m.pmra[js]) ./ st.pmra_err[q], (st.pmdec[q] .- m.pmdec[js]) ./ st.pmdec_err[q])
    @test length(q) > 500 && 0.8 < 1.4826 * median(abs.(z .- median(z))) < 1.25 && abs(median(z)) < 0.4
    memb = [abs(m.pmra[j] + 3) < 1.5 && abs(m.pmdec[j] + 4) < 1.5 for j in js]
    @test count(st.population[q][memb] .== 1) > 0.95 * count(memb) && count(st.population[q][.!memb] .== 1) < 0.1 * count(.!memb)
    # their motions from their own data alone (no prior): unbiased, with errors that describe them
    zd = vcat((st.pmra_data[q] .- m.pmra[js]) ./ st.pmra_data_err[q], (st.pmdec_data[q] .- m.pmdec[js]) ./ st.pmdec_data_err[q])
    @test 0.8 < 1.4826 * median(abs.(zd .- median(zd))) < 1.25 && abs(median(zd)) < 0.2
    # the frame's part of the errors apart from the measurement's; each star's probabilities sum to 1
    @test all(>=(0), filter(isfinite, st.pmra_err_frame)) && count(isfinite, st.pmra_err_frame) > 500
    mb = r.report.memberships
    @test all(isapprox(sum(mb.probability[mb.star .== s]), 1; atol = 1e-8) for s in unique(mb.star)[1:50])
end

@testset "Register: motions the images can't measure" begin
    # two epochs just over the gap apart (31 days), noisy detections: the motions come from the prior (Gaia's), and the
    # maps are no worse than with every star fixed
    m = mosaic(; σpx = 0.03, epoch = e -> e <= 3 ? 60000.0 : 60031.0, seed = 6)
    o = AstrometryOptions(max_order = 2, snr_min = 20.0)
    r = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = o)
    rs = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = o, register = RegisterOptions(proper_motions = false))
    @test r.report.proper_motions
    @test maxerr(r, m) <= 1.1 * maxerr(rs, m) + 0.002
    st = r.report.stars
    @test median(filter(isfinite, st.pm_prior)) > 0.5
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
    # with the floor, each detection's error is the true one (20 mpx)
    mt = r.report.matches
    @test isapprox(median(mt.sigma_total[mt.used]), 0.02; rtol = 0.1) && all(mt.sigma_total .>= mt.sigma)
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

@testset "Register: catalogs cut before the solve" begin
    # the CLI keeps only the rows select_stars keeps (preselected): the solve is the same as on the whole catalogs
    m = mosaic(; ne = 4); o = AstrometryOptions(max_order = 5)
    cut = [map(v -> v[CrowdPhot.Astrometry.select_stars(c, "F158", o, 1).sel], c) for c in m.catalogs]
    r1 = register_images(m.catalogs, m.images, m.gaia; maps = m.maps); r2 = register_images(cut, m.images, m.gaia; maps = m.maps, preselected = true)
    @test all(r1.maps[e].cy == r2.maps[e].cy && r1.maps[e].cx == r2.maps[e].cx for e in 1:4)
    @test r1.report.matches.x == r2.report.matches.x && isequal(r1.report.images.floor, r2.report.images.floor)
    @test sum(length(c.y) for c in cut) < sum(length(c.y) for c in m.catalogs)
end

@testset "Register: a cap on each image's stars" begin
    m = mosaic(; ne = 4, n = 6000)
    r0 = register_images(m.catalogs, m.images, m.gaia; maps = m.maps)
    r = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, register = RegisterOptions(max_stars_per_image = 800))
    @test r.report.capped == 4 && r.report.n_stars < r0.report.n_stars
    # at most the cap per image (each has far more stars than the cap, so no sparse image's links exceed it)
    @test all(r.report.images.n_det .<= 800)
    # brightness plays no part: the kept detections of stars not in the reference have the same mix of magnitudes, to
    # sampling noise (~0.1 mag; the brightest 800 per image would be ~2 mag brighter)
    nonref(t) = t.mag[t.ref_id .== 0]
    @test abs(median(nonref(r.report.matches)) - median(nonref(r0.report.matches))) < 0.3
    # a star is kept or dropped in every image that sees it, so nearly as many detections per star as without the cap
    # (once an image is full, stars it shares with images that still have room are dropped)
    perstar(t) = length(t.star) / length(unique(t.star))
    @test isapprox(perstar(r.report.matches), perstar(r0.report.matches); rtol = 0.1)
    @test maxerr(r, m) < 0.02
    @test_throws "max_stars_per_image must be at least 1" register_images(m.catalogs, m.images, m.gaia; maps = m.maps, register = RegisterOptions(max_stars_per_image = 0))
end

@testset "Register: an image whose few stars lie in a strip of its detector" begin
    # NGC 300 (program 1089): a few F062 images on sparse detectors, their stars bunched in part of the detector, passed
    # the old per-image rank test at high orders; against images with thousands of stars the base fit then looked
    # singular, and register failed.  Image 7 keeps 30 stars, with 5x the others' errors, in a strip 15% of its height
    A = CrowdPhot.Astrometry
    m = mosaic(; ne = 7, n = 20000)
    c = m.catalogs[7]; keep = findall(y -> 10 <= y <= 70, c.y)[1:30]
    cats = copy(m.catalogs); cats[7] = merge(map(v -> v[keep], c), (; y_err = fill(0.05, 30), x_err = fill(0.05, 30)))
    r = register_images(cats, m.images, m.gaia; maps = m.maps)
    @test r.report.own_orders[7] <= 3
    @test maxerr(r, merge(m, (; catalogs = cats))) < 0.05
    # the relative pivots don't depend on the coefficients' scales: two well-conditioned blocks a factor 1e12 apart in
    # weight are solvable, a dependent column is not
    rng = StableRNG(3); B1 = randn(rng, 4, 8); B2 = randn(rng, 4, 8)
    N = zeros(8, 8); N[1:4, 1:4] = 1e8 * B1 * B1'; N[5:8, 5:8] = 1e-4 * B2 * B2'
    @test A._relpivot(cholesky(Symmetric(N)).U, diag(N)) > A.SINGULAR_TOL
    X = randn(rng, 3, 8); X = [X; X[1:1, :] + X[2:2, :]]; S = X * X' + 1e-14I
    F = cholesky(Symmetric(S); check = false)
    @test !issuccess(F) || A._relpivot(F.U, diag(S)) < A.SINGULAR_TOL
    # a singular group reports the first image coefficient that makes it so, even when the factorization fails later, at
    # a population's mean without information: image 1's order-1 term, nearly its constant
    M = randn(rng, 13, 40); N = M * M'
    N[2, :] .= 0.5 .* N[1, :]; N[:, 2] .= 0.5 .* N[:, 1]; N[2, 2] = 0.25 * N[1, 1] * (1 + 1e-13); N[13, :] .= 0; N[:, 13] .= 0
    w = Ref{Union{Nothing, Tuple{Int, Int}}}(nothing)
    @test A.solve_group(N, randn(rng, 13), 3, [1, 1], 1; weak = w) === nothing && w[] == (1, 1)
end

@testset "Register: an image whose stars are all clipped" begin
    # NGC 300 again: clipping took every shared star from images that had a few, and the next solve was singular.  Image
    # 7's 6 stars are each 0.5 px off: all are clipped, and it takes the group's common part alone, with a warning
    m = mosaic(; ne = 7); c = m.catalogs[7]; rng = StableRNG(9)
    c7 = map(v -> v[round.(Int, range(1, length(c.y); length = 6))], c)
    cats = copy(m.catalogs); cats[7] = merge(c7, (; y = c7.y .+ 0.5 .* randn(rng, 6), x = c7.x .+ 0.5 .* randn(rng, 6)))
    r = register_images(cats, m.images, m.gaia; maps = m.maps)
    @test r.report.own_orders == [1, 1, 1, 1, 1, 1, -1] && r.report.orders[7] == r.report.images.common_order[7]
    @test any(w -> occursin("image img7: after clipping, none of its stars ties it to the reference", w), r.report.warnings)
    # resting on fewer than 10 stars, its floor is its band's median fitted floor, not 0
    @test r.report.images.floor[7] ≈ median(r.report.images.floor[1:6])
    @test maximum(maximum(hypot((r.maps[e](y, x) .- m.truth[e](y, x))...) for (y, x) in zip(m.catalogs[e].y, m.catalogs[e].x)) for e in 1:6) < 0.02
    # a pair of images joined to the rest by two stars, which clipping takes (both 0.5 px off in the pair), and by six
    # stars only the pair sees: tied too weakly at first (the back-off), then cut off with no reference star of its own
    rng = StableRNG(11); c = m.catalogs[7]; br = findall(>(23.0), c.mag_F158)[1:2]
    yb = c.y[br] .+ 0.5 .* randn(rng, 2); xb = c.x[br] .+ 0.5 .* randn(rng, 2)
    yp = 50 .+ 300 .* rand(rng, 6); xp = 50 .+ 300 .* rand(rng, 6); f = fill(10^(-0.4 * (22 - 30)), 6)
    pair() = (; y = [yb; yp] .+ 0.01 .* randn(rng, 8), x = [xb; xp] .+ 0.01 .* randn(rng, 8), y_err = fill(0.01, 8), x_err = fill(0.01, 8), xy_cov = zeros(8),
              flux_F158 = [c.flux_F158[br]; f], flux_err_F158 = [c.flux_err_F158[br]; f ./ 1000], mag_F158 = [c.mag_F158[br]; fill(22.0, 6)])
    r = register_images([m.catalogs[1:6]; pair(); pair()], [m.images; merge(m.images[7], (; name = "img8"))], m.gaia; maps = [m.maps; m.maps[7]])
    @test r.report.own_orders[7:8] == [-1, -1] && count(w -> occursin("none of its stars ties it to the reference", w), r.report.warnings) == 2
    rsp = register_images([m.catalogs[1:6]; pair(); pair()], [m.images; merge(m.images[7], (; name = "img8"))], m.gaia; maps = [m.maps; m.maps[7]],
                          register = RegisterOptions(solver = :sparse))
    @test rsp.report.own_orders[7:8] == [-1, -1]
    @test maximum(maximum(hypot((r.maps[e](y, x) .- m.truth[e](y, x))...) for (y, x) in zip(m.catalogs[e].y, m.catalogs[e].x)) for e in 1:6) < 0.02
end

@testset "Register: the sparse solve" begin
    # solve_group_sparse (each image's own coefficients sparse, the common coefficients, ties, zero sums and populations'
    # means a dense border) has solve_group's solutions and covariance, on random systems at every kind of constraint
    A = CrowdPhot.Astrometry; rng = StableRNG(5); K = 2; nt = A.nterms(K); ne = 4
    for nx in (0, 4)
        Pt = 2nt * ne + nx; M = randn(rng, Pt, 3Pt); N = M * M' / Pt + I; b = randn(rng, Pt); Ns = sparse(N)
        for ks in ([2, 1, 2, 0], [2, 2, 2, 2], [0, 0, 0, 0], [1, -1, 2, 0], [-1, -1, -1, -1]), kc in 0:K
            d = A.solve_group(N, b, nt, ks, kc; cov = true); sp = A.solve_group(Ns, b, nt, ks, kc; cov = true)
            @test isapprox(sp.Θ, d.Θ; atol = 1e-10) && isapprox(sp.ξ, d.ξ; atol = 1e-10)
            @test all(isapprox(A._covblock(sp.Σ, e, f, nt), A._covblock(d.Σ, e, f, nt); atol = 1e-10) for e in 1:ne, f in 1:ne)
            V = randn(rng, Pt, 3); @test isapprox(A._covmul(sp.Σ, V), d.Σ * V; atol = 1e-9)
        end
    end
    # two affine images joined by many shared stars, with one reference star at the center, common order 0: the shift of
    # their linear terms is fixed by the zero sum alone, which the sparse interior must not hold (it would be singular)
    G = zeros(0, 12)
    for qy in range(-1, 1; length = 19), qx in range(-1, 1; length = 19), ax in 1:2
        r = zeros(12); x = [1.0, qy, qx]; o = (ax - 1) * 3; r[o .+ (1:3)] = x; r[6 .+ o .+ (1:3)] = -x; G = [G; r' ./ sqrt(2)]
    end
    for k in 1:2, ax in 1:2; r = zeros(12); r[(k - 1) * 6 + (ax - 1) * 3 + 1] = 1.0; G = [G; r']; end
    N2 = G' * G; b2 = G' * randn(rng, size(G, 1))
    d = A.solve_group(N2, b2, 3, [1, 1], 0); sp = A.solve_group(sparse(N2), b2, 3, [1, 1], 0)
    @test d !== nothing && sp !== nothing && isapprox(sp.Θ, d.Θ; atol = 1e-10)
    # a border that alone is singular clears `weak`, so that the back-off can't retry the last image it lowered
    w = Ref{Union{Nothing, Tuple{Int, Int}}}((1, 0)); Nd = Matrix(Diagonal([1.0, 1, 1, 1, 0, 0]))
    @test A.solve_group(sparse(Nd), ones(6), 1, [0, 0], 0; weak = w) === nothing && w[] === nothing
    # a singular system whose null direction reaches the populations' means: rejected like the dense solve does
    Gs = randn(StableRNG(2), 14, 13); Nsing = Gs * Gs'
    @test A.solve_group(Nsing, randn(14), 3, [1, 1], 1) === nothing && A.solve_group(sparse(Nsing), randn(14), 3, [1, 1], 1) === nothing
    # the border's test doesn't depend on the system's scale
    @test all(A.solve_group(sparse(t * Matrix(1.0I, 4, 4)), t .* [1.0, 2, 3, 4], 1, [0, -1], 0) !== nothing for t in (1e-12, 1.0, 1e12))
    # a pair, the second image turned 90°, joined by shared stars, one reference star at the center: the dense solve
    # lowers the first image's linear terms; the sparse one, whose border holds that dependence, names the same image
    G = zeros(0, 12)
    for qy in range(-1, 1; length = 19), qx in range(-1, 1; length = 19)
        for (a1, a2, s2) in ((1, 2, -1.0), (2, 1, 1.0))
            r = zeros(12); r[(a1 - 1) * 3 .+ (1:3)] = [1.0, qy, qx]; r[6 .+ (a2 - 1) * 3 .+ (1:3)] = -s2 .* [1.0, -qx, qy]; G = [G; r' ./ sqrt(2)]
        end
    end
    for k in 1:2, ax in 1:2; r = zeros(12); r[(k - 1) * 6 + (ax - 1) * 3 + 1] = 1.0; G = [G; r']; end
    Nr = G' * G; br = G' * randn(rng, size(G, 1))
    function backoff(N)
        ks = [1, 1]; w = Ref{Union{Nothing, Tuple{Int, Int}}}(nothing)
        for _ in 1:4
            sol = A.solve_group(N, br, 3, ks, 0; weak = w)
            (sol !== nothing || w[] === nothing) && return ks, sol
            ks[w[][1]] = w[][2] - 1
        end
    end
    (kd, sd), (ksp, ssp) = backoff(Nr), backoff(sparse(Nr))
    @test kd == ksp == [0, 1] && isapprox(ssp.Θ, sd.Θ; atol = 1e-10)
    # images 1 and 2 share a grid of stars, 2 and 3 one star, and 3 has the reference stars; at orders [1, 1, 0], common
    # order 1, only image 3's tied linear terms (the mean of 1 and 2's) fix the pair's common linear terms
    v3(k, a, j) = (k - 1) * 6 + (a - 1) * 3 + j; G = zeros(0, 18); pts = [(y, x) for y in (-0.8, 0.0, 0.8) for x in (-0.8, 0.0, 0.8)]
    pr(k1, k2, q) = for a in 1:2; r = zeros(18); r[[v3(k1, a, j) for j in 1:3]] = [1.0, q...]; r[[v3(k2, a, j) for j in 1:3]] = -[1.0, q...]; G = [G; r' ./ sqrt(2)]; end
    foreach(q -> pr(1, 2, q), pts); pr(2, 3, (0.0, 0.0))
    for q in pts, a in 1:2; r = zeros(18); r[[v3(3, a, j) for j in 1:3]] = [1.0, q...]; G = [G; r']; end
    N3 = G' * G; b3 = G' * randn(rng, size(G, 1))
    for (ks3, kc3) in (([1, 1, 0], 1), ([1, 1, 1], 0))     # the latter: the pair floats against image 3, its pin, through the zero sum
        d3 = A.solve_group(N3, b3, 3, ks3, kc3; cov = true); s3 = A.solve_group(sparse(N3), b3, 3, ks3, kc3; cov = true)
        @test d3 !== nothing && s3 !== nothing && isapprox(s3.Θ, d3.Θ; atol = 1e-10)
        @test all(isapprox(blk, A._covblock(d3.Σ, k..., 3); atol = 1e-10) for (k, blk) in s3.Σ.blocks)
    end
    @test A.solve_group(N3, b3, 3, [1, 1, 1], 1) === nothing && A.solve_group(sparse(N3), b3, 3, [1, 1, 1], 1) === nothing
    # a weak but determined direction (curvature 2e-10) beside one only the constraints fix: the refinement converges
    # to the dense solution (plain iterative refinement stalled at 0.4%)
    Nw = Matrix(1.0I, 18, 18); Nw[2, 8] = Nw[8, 2] = -1.0; Nw[1, 7] = Nw[7, 1] = 1 - 2e-10; bw = zeros(18); bw[1] = 2e-10; bw[7] = -2e-10
    for big in (0.0, 100.0)     # with a large, well-determined coefficient beside it, which mustn't hide its error
        bw[13] = big
        dw = A.solve_group(Nw, bw, 3, [1, 1, 1], 0; cov = true); sw = A.solve_group(sparse(Nw), bw, 3, [1, 1, 1], 0; cov = true)
        @test dw !== nothing && sw !== nothing && isapprox(sw.Θ, dw.Θ; rtol = 1e-6) && all(isapprox(blk, A._covblock(dw.Σ, k..., 3); rtol = 1e-6) for (k, blk) in sw.Σ.blocks)
        @test sw !== nothing && abs(sw.Θ[1, 1] - dw.Θ[1, 1]) < 1e-6
    end
    # random weak geometries (images joined by one to twenty stars, references on a few): the sparse solve never calls
    # singular what the dense one solves, and when both solve they agree.  (The dense one may reject a system near the
    # threshold that the sparse one solves: their tests measure singularity on different bases.)
    rngf = StableRNG(11); sparse_only = 0; disagree = 0
    for _ in 1:400
        nef = rand(rngf, 3:6); Kf = rand(rngf, 1:2); ntf = A.nterms(Kf); Pf = 2ntf * nef; Gf = zeros(0, Pf)
        vf(k, a, j) = (k - 1) * 2ntf + (a - 1) * ntf + j; bas(q) = [q[1]^i * q[2]^(n - i) for n in 0:Kf for i in n:-1:0]
        for _ in 1:rand(rngf, 3:12)
            k1, k2 = rand(rngf, 1:nef), rand(rngf, 1:nef); k1 == k2 && continue
            for _ in 1:rand(rngf, [1, 1, 2, 5, 20]), a in 1:2
                q = 2 .* rand(rngf, 2) .- 1; r = zeros(Pf); r[[vf(k1, a, j) for j in 1:ntf]] = bas(q); r[[vf(k2, a, j) for j in 1:ntf]] = -bas(q); Gf = [Gf; r' ./ sqrt(2)]
            end
        end
        for k in rand(rngf, 1:nef, rand(rngf, 1:3)), _ in 1:rand(rngf, [1, 3, 10]), a in 1:2
            q = 2 .* rand(rngf, 2) .- 1; r = zeros(Pf); r[[vf(k, a, j) for j in 1:ntf]] = bas(q); Gf = [Gf; r']
        end
        Nf = Gf' * Gf; bf = Gf' * randn(rngf, size(Gf, 1)); ksf = rand(rngf, -1:Kf, nef); kcf = rand(rngf, 0:Kf)
        df = A.solve_group(Nf, bf, ntf, ksf, kcf); sf = A.solve_group(sparse(Nf), bf, ntf, ksf, kcf)
        sparse_only += df !== nothing && sf === nothing
        disagree += df !== nothing && sf !== nothing && !isapprox(sf.Θ, df.Θ; atol = 1e-6 * max(1, maximum(abs, df.Θ)))
    end
    @test sparse_only == 0 && disagree == 0
    # the automatic choice: sparse for 64 images or more whose median star is in under a tenth of them
    shallow = (; members = [[1, 2], [2, 3], [3, 4]]); deep = (; members = [collect(1:20) for _ in 1:3])
    @test A._sparse_group(shallow, 1:64, 1:3, :auto) && !A._sparse_group(shallow, 1:63, 1:3, :auto) && !A._sparse_group(deep, 1:64, 1:3, :auto)
    @test A._sparse_group(deep, 1:5, 1:3, :sparse) && !A._sparse_group(shallow, 1:64, 1:3, :dense)
    @test_throws "solver must be" register_images(Any[], Any[(; name = "a", epoch = 1.0)], (;); register = RegisterOptions(solver = :fast))
    # end to end: the sparse solve's maps, orders and errors are the dense solve's, with an excluded image
    m = mosaic(; ne = 6); ro(s) = RegisterOptions(solver = s, exclude = ["img6"])
    rd = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, register = ro(:dense))
    rs = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, register = ro(:sparse))
    @test rd.report.orders == rs.report.orders && rd.report.common_order == rs.report.common_order
    @test maximum(maximum(abs, rd.maps[e](y, x) .- rs.maps[e](y, x)) for e in 1:6, y in (1, 200, 400), x in (1, 200, 400)) < 1e-8
    @test isapprox(rd.report.images.err_rel_x, rs.report.images.err_rel_x; rtol = 1e-6) && isapprox(rd.report.stars.ra_err_frame, rs.report.stars.ra_err_frame; rtol = 1e-6, nans = true)
end

@testset "Register: a common part per detector" begin
    # two detectors whose maps each lack their own quadratic (common to the detector's images): two images with few
    # stars, one per detector, take their own order 0 and the rest from their detector's common part.  One common part
    # for all would give them the mean of both detectors' quadratics
    det2 = e -> isodd(e) ? "SCA01" : "SCA02"
    miss2 = e -> isodd(e) ? ([0, 0, 0, 0.03, 0, 0], [0, 0, 0, 0, 0, -0.02]) : ([0, 0, 0, 0, -0.03, 0], [0, 0, 0, 0.02, 0, 0])
    function thin(m)
        cats = [e in (1, 2) ? NamedTuple{keys(c)}(Tuple(v[1:25] for v in values(c))) : c for (e, c) in enumerate(m.catalogs)]
        merge(m, (; catalogs = cats))
    end
    imerr(r, m, e) = maximum(hypot((r.maps[e](y, x) .- m.truth[e](y, x))...) for y in range(1, 400; length = 9), x in range(1, 400; length = 9))
    m = thin(mosaic(; detector = det2, miss = miss2, map_error = 0.0)); mu = thin(mosaic(; miss = miss2, map_error = 0.0))
    o = AstrometryOptions(max_order = 2)
    r = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = o)
    ru = register_images(mu.catalogs, mu.images, mu.gaia; maps = mu.maps, options = o)
    @test r.report.common_order == Dict("SCA01" => 2, "SCA02" => 2) && r.report.own_orders[1:2] == [0, 0]
    @test r.report.images.detector == det2.(1:6) && r.report.images.common_order == fill(2, 6) && ru.report.common_order == Dict("unknown" => 2)
    @test all(imerr(r, m, e) < 0.02 for e in 1:6) && all(imerr(ru, mu, e) > 2 * imerr(r, m, e) for e in 1:2)
    # the sparse solve's maps are the dense one's, the detectors' constraints apart in both
    rs = register_images(m.catalogs, m.images, m.gaia; maps = m.maps, options = o, register = RegisterOptions(solver = :sparse))
    @test rs.report.common_order == r.report.common_order &&
          maximum(maximum(abs, rs.maps[e](y, x) .- r.maps[e](y, x)) for e in 1:6, y in (1, 200, 400), x in (1, 200, 400)) < 1e-8
    # a third detector, one image with few stars: its common order capped at what its reference star fixes, with a warning
    m3 = thin(mosaic(; detector = e -> e == 6 ? "SCA03" : det2(e), miss = miss2, map_error = 0.0))
    m3 = merge(m3, (; catalogs = [e == 6 ? NamedTuple{keys(c)}(Tuple(v[1:25] for v in values(c))) : c for (e, c) in enumerate(m3.catalogs)]))
    r3 = @test_logs (:warn, r"detector SCA03's images' common part rests on 1 reference star \(fewer than 10\): its common order is at most 0") match_mode = :any register_images(m3.catalogs, m3.images, m3.gaia; maps = m3.maps, options = o)
    @test r3.report.common_order == Dict("SCA01" => 2, "SCA02" => 2, "SCA03" => 0)
    # an excluded image doesn't count toward its detector's reference stars: detector B rests on img5's alone
    mb = mosaic(; detector = e -> e in (5, 6) ? "B" : "A", map_error = 0.0)
    mb = merge(mb, (; catalogs = [e == 5 ? NamedTuple{keys(c)}(Tuple(v[1:12] for v in values(c))) : c for (e, c) in enumerate(mb.catalogs)]))
    rb = @test_logs (:warn, r"detector B's images' common part rests on 1 reference star") match_mode = :any register_images(mb.catalogs, mb.images, mb.gaia; maps = mb.maps, options = o,
                                                                                                                          register = RegisterOptions(exclude = ["img6"]))
    @test rb.report.common_order["B"] == 0
    # a group whose held-out solves fail at a candidate (one image, three reference stars) doesn't veto that candidate for
    # another group's detector
    rich = mosaic(; ne = 3, detector = _ -> "rich", map_error = 0.0, miss = _ -> ([0, 0, 0, 0.03, 0, 0], [0, 0, 0, 0, 0, -0.02]))
    poor = mosaic(; ne = 1, detector = _ -> "poor", seed = 7, map_error = 0.0)
    pgrid = TanGrid(poor.images[1].to_sky(200.5, 200.5)..., 0.11, 400, 400)
    inside = findall(i -> hypot((world_to_grid(pgrid, poor.gaia.ra[i], poor.gaia.dec[i]) .- (pgrid.cy, pgrid.cx))...) < 150, eachindex(poor.gaia.ra))
    pg = map(v -> v[inside[1:3]], poor.gaia)
    pts = poor.images[1].to_sky; pim = merge(poor.images[1], (; name = "poor1", to_sky = (y, x) -> (r_d = pts(y, x); (r_d[1] + 0.05, r_d[2]))))
    pg = merge(pg, (; ra = pg.ra .+ 0.05, source_id = pg.source_id .+ 10000))     # moved to a field of its own
    alone = register_images(rich.catalogs, rich.images, rich.gaia; maps = rich.maps, options = o)
    both = register_images([rich.catalogs; poor.catalogs], [rich.images; [pim]], map(vcat, rich.gaia, pg); maps = [rich.maps; poor.maps], options = o)
    @test alone.report.common_order["rich"] == both.report.common_order["rich"] == 2 && both.report.common_order["poor"] == 0
    @test both.report.images.n_ref[end] == 3 && length(unique(both.report.stars.group)) == 2
    # the keys: instrument and detector, whichever the metadata has
    @test CrowdPhot.Astrometry.detector_key((; instrument = "WFC3", detector = "IR")) == "WFC3/IR" &&
          CrowdPhot.Astrometry.detector_key((; detector = "WFI07")) == "WFI07" && CrowdPhot.Astrometry.detector_key((; name = "a")) == "unknown"
end

@testset "Register: nested held-out solves" begin
    # every candidate's solution from one factorization in the nested basis equals solve_group's: own orders (the common
    # order 0) with images of different highest orders, then common orders at mixed own orders, with populations' means
    A = CrowdPhot.Astrometry; rng = StableRNG(5); K = 2; nt = A.nterms(K); ne = 4; nx = 4; P = 2nt * ne; Pt = P + nx
    M = randn(rng, Pt, 3Pt); N = M * M' / Pt + I; b = randn(rng, Pt); B = zeros(Pt, Pt)
    caps = [2, 1, 2, 0]
    # one detector, then two (images 1 and 3 on one, 2 and 4 on the other, whose common order is capped at 1)
    for (det, kcap) in ((ones(Int, ne), [K]), ([1, 2, 1, 2], [K, 1]))
        T, ends = A._nested_basis(Pt, P, A._own_blocks(nt, K, caps, det))
        sols = A._nested_solve!(copy(N), copy(b), T, ends, B)
        for k in 0:K
            ref = A.solve_group(N, b, nt, min.(k, caps), 0; det); θ = sols[k + 1]
            @test isapprox(reshape(θ[1:P], 2nt, ne), ref.Θ; rtol = 1e-8, atol = 1e-10) && isapprox(θ[(P + 1):end], ref.ξ; rtol = 1e-8)
        end
        # no image solvable without the fold (every star in it): the constant term shared by each detector's images
        T, ends = A._nested_basis(Pt, P, A._own_blocks(nt, K, fill(-1, ne), det))
        θ = A._nested_solve!(copy(N), copy(b), T, ends, B)[1]; ref = A.solve_group(N, b, nt, fill(-1, ne), 0; det)
        @test isapprox(reshape(θ[1:P], 2nt, ne), ref.Θ; rtol = 1e-8, atol = 1e-10) && isapprox(θ[(P + 1):end], ref.ξ; rtol = 1e-8)
        T, ends = A._nested_basis(Pt, P, A._common_blocks(nt, K, caps, 0:K, det, kcap))
        sols = A._nested_solve!(copy(N), copy(b), T, ends, B)
        for kc in 0:K
            ref = A.solve_group(N, b, nt, caps, min.(kc, kcap); det); θ = sols[kc + 1]
            @test isapprox(reshape(θ[1:P], 2nt, ne), ref.Θ; rtol = 1e-8, atol = 1e-10) && isapprox(θ[(P + 1):end], ref.ξ; rtol = 1e-8)
        end
    end
end

@testset "Register: the motions' tools" begin
    A = CrowdPhot.Astrometry
    # the 4-D clipping threshold: the tail probability of clip² in 2-D, at any clip
    for clip in (0.1, 3.0, 10.0, 40.0)
        x = A.chi2_threshold(clip, 4)
        @test x > 0 && isapprox(log1p(x / 2) - x / 2, -clip^2 / 2; rtol = 1e-10)
    end
    @test A.chi2_threshold(3.0, 2) == 9.0
    # a component no motion belongs to: share 0, and dropped
    y = [A.V2(0.1 * k % 1, 0.07 * k % 1) for k in 1:200]; V = fill(A.M2(0.01, 0, 0, 0.01), 200)
    x = A.extreme_deconvolution(y, V, (; shares = [0.5, 0.5], m = [A.V2(0, 0), A.V2(1e6, 1e6)], Σ = [A.I2, A.I2], share_out = 1e-6, mo = A.V2(0, 0), Σo = 100 * A.I2))
    @test x.shares[2] == 0 && length(A.drop_small(x).shares) == 1
    # the number of populations by BIC: three separated populations and a few outliers
    rng = StableRNG(9)
    y = [[A.V2(randn(rng), randn(rng)) for _ in 1:600]; [A.V2(8 + randn(rng), 0.5randn(rng)) for _ in 1:300]; [A.V2(-6 + 0.5randn(rng), 7 + randn(rng)) for _ in 1:200];
         [A.V2(60randn(rng), 60randn(rng)) for _ in 1:20]]
    V = fill(A.M2(0.04, 0, 0, 0.04), length(y))
    c = A.fit_populations(y, V)
    # (the outliers, drawn from a Gaussian 60 wide, may be a broad fourth population of their own)
    narrow = findall(S -> sum(diag(S)) < 10, c.Σ)
    @test length(narrow) == 3 && argmin(c.bic) == length(c.shares) && sum(c.shares[narrow]) > 0.95
    @test sort(round.([c.m[j][1] for j in narrow]; digits = 0)) == [-6.0, 0.0, 8.0] && sort(round.([c.m[j][2] for j in narrow]; digits = 0)) == [0.0, 0.0, 7.0]
    # few motions (one population at most): the outlier component holds the field's, and the cluster's spread is its own
    rng = StableRNG(3)
    y = [rand(rng) < 0.8 ? A.V2(-3 + 0.3randn(rng), -4 + 0.3randn(rng)) : A.V2(5randn(rng), 5randn(rng)) for _ in 1:40]
    c = A.fit_populations(y, fill(A.M2(0.01, 0, 0, 0.01), 40))
    @test length(c.shares) == 1 && isapprox(c.m[1], A.V2(-3, -4); atol = 0.2) && 0.15 < sqrt(c.Σ[1][1, 1]) < 0.5 && c.share_out > 0.1
end

@testset "Register: few reference stars, stars moving" begin
    # one or three Gaia stars: the common order capped at what they fix (with a warning), their error terms held and none
    # clipped, held-out solves anchored by them (the images' orders), the populations fitted from the measured motions
    motion = (rng, n) -> (f = rand(rng, n) .< 0.2; (ifelse.(f, 6 .* randn(rng, n), -3 .+ 0.3 .* randn(rng, n)), ifelse.(f, 6 .* randn(rng, n), -4 .+ 0.3 .* randn(rng, n))))
    for ngaia in (1, 3)
        m = mosaic(; motion, epoch = e -> e <= 3 ? 60000.0 : 60730.5, seed = 4, ngaia)
        r = (@test_logs (:warn, r"common order is at most 0") match_mode = :any register_images(m.catalogs, m.images, m.gaia; maps = m.maps,
                         options = AstrometryOptions(max_order = 2, snr_min = 20.0)))
        st = r.report.stars; two = findall(i -> st.n_epochs[i] == 2 && st.ref_id[i] == 0, eachindex(st.star))
        @test maxerr(r, m) < 0.06 && all(<(5), r.report.images.floor) && all(>=(1), r.report.own_orders) && all(==(0), values(r.report.common_order))
        p = r.report.populations; k1 = findfirst(==(1), p.population)
        @test isapprox(p.pmra[k1], -3; atol = 0.3) && isapprox(p.pmdec[k1], -4; atol = 0.4) && median(st.pmra_err[two]) > 0.1
    end
end
