using CrowdPhot
using CrowdPhot.Astrometry
using CrowdPhot.Astrometry: poly_terms, map_error, observer_position, gaia_years, map_frame
using CrowdPhot.Joint: TanGrid, grid_to_world, read_options, options_table, check_options
using CrowdPhot.Sky: gaia_at_epoch
using LinearAlgebra: norm
using StableRNGs: StableRNG
using SpecialFunctions: erf
using Test

const SOFA = CrowdPhot.Astrometry.SOFA
const ASTROMETRIC = (:ra, :dec, :parallax, :pmra, :pmdec)

# A Gaia DR4 table with uniform errors and no correlations, none flagged unreliable_astrometry.
function gaia_table(ra, dec; parallax = zero(ra), pmra = zero(ra), pmdec = zero(ra), σ = 0.2, ρ = 0.0)
    n = length(ra)
    t = (; source_id = collect(1:n), ra, dec, parallax, pmra, pmdec, phot_g_mean_mag = fill(18.0, n), ruwe = ones(n), unreliable_astrometry = falses(n))
    for c in ASTROMETRIC
        t = merge(t, (; Symbol(c, :_error) => c in (:ra, :dec) ? σ .+ zero(ra) : fill(0.1, n)))
    end
    for a in 1:5, b in (a + 1):5
        t = merge(t, (; Symbol(ASTROMETRIC[a], :_, ASTROMETRIC[b], :_corr) => fill(ρ, n)))
    end
    return t
end

# An image whose file WCS (rotated, non-square) is off by the correction `δtrue(qy, qx) -> (dy, dx)`: the sky position of a star at
# pixel (x, y) is the WCS at (x + δx, y + δy).  Gaia (at the image's epoch, no motion) lists those sky positions.
function synthetic(; ny = 300, nx = 500, nstar = 400, seed = 1, σpx = 0.01, σpx_claimed = σpx, σmas = 0.2, uniform = false, rotation = 25.0, aspect = 1.0, line = false, idx = 1:nstar,
                   δtrue = (qy, qx) -> (-0.2 + 0.04qx + 0.08qy - 0.05qx^2, 0.3 + 0.1qx - 0.05qy + 0.06qx * qy), band = "F158", pixel_origin = 1,
                   phase = nothing)
    rng = StableRNG(seed)
    F = TanGrid(150.0, 20.0, 0.11, ny, nx)
    c, s = cosd(rotation), sind(rotation); cy0, cx0 = (ny + 1) / 2, (nx + 1) / 2
    to_sky(y, x) = grid_to_world(F, F.cy + c * (y - cy0) / aspect - s * (x - cx0), F.cx + s * (y - cy0) / aspect + c * (x - cx0))   # pixels 1/aspect as tall
    mf = map_frame(ny, nx, 1)
    x = 5 .+ (nx - 10) .* rand(rng, nstar); y = line ? fill(ny / 2, nstar) : 5 .+ (ny - 10) .* rand(rng, nstar)
    sky = [to_sky((y[i], x[i]) .+ δtrue((y[i] - mf.y0) / mf.h, (x[i] - mf.x0) / mf.h)...) for i in 1:nstar]
    σg = uniform ? fill(σmas, nstar) : σmas .* (1 .+ 9 .* rand(rng, nstar))   # Gaia's errors, alike or varied by star
    dec = last.(sky) .+ σg .* randn(rng, nstar) ./ 3.6e6
    ra = first.(sky) .+ σg .* randn(rng, nstar) ./ 3.6e6 ./ cosd.(dec)
    gaia = gaia_table(ra[idx], dec[idx]; σ = σg[idx])                     # Gaia lists the same stars
    o = pixel_origin - 1
    xs = x .+ σpx .* randn(rng, nstar); ys = y .+ σpx .* randn(rng, nstar)
    if phase !== nothing                                                   # the detections' pixel-phase bias
        b = [phase_bias(phase, y[i], x[i]) for i in 1:nstar]
        ys .+= first.(b); xs .+= last.(b)
    end
    stars = (; x = xs[idx] .+ o, y = ys[idx] .+ o, x_err = fill(σpx_claimed, length(idx)), y_err = fill(σpx_claimed, length(idx)), xy_cov = zeros(length(idx)),
             Symbol(:flux_, band) => fill(1e4, length(idx)), Symbol(:flux_err_, band) => fill(100.0, length(idx)))
    image = (; name = "synthetic", ny, nx, to_sky, band, epoch = 57388.5, observer = [1.0, 0.0, 0.0])
    truth(yp, xp) = δtrue((yp - o - mf.y0) / mf.h, (xp - o - mf.x0) / mf.h)   # at a pixel in `pixel_origin`
    return (; stars, gaia, image, truth, to_sky)
end

@testset "Epochs and the observer, against astropy" begin
    # astropy 7: Time(mjd, scale = "utc").tcb.jyear - 2016, .tt.mjd, get_body_barycentric("earth", t.tdb) (AU)
    ref = [(57388.5, 2.7653129563987022e-6, 57388.50078916667, [-0.17164699642228717, 0.8890699462001542, 0.38524563662886224]),
           (60000.25, 7.150584701207208, 60000.25080074074, [-0.9134876442731586, 0.3682844275221887, 0.15988465028863616]),
           (61315.168055, 10.750634188829963, 61315.16885574074, [0.9884636886346991, 0.1328535279401444, 0.05768277970468111])]
    for (mjd, years, tt, earth) in ref
        @test abs(gaia_years(mjd, 2016.0) - years) * 365.25 * 86400 < 2e-3        # s: TDB taken as TT
        @test gaia_years(mjd) ≈ gaia_years(mjd, 2016.0) - 1.5                     # by default from DR4's epoch, 2017.5
        @test CrowdPhot.Astrometry._tt_mjd(mjd) ≈ tt atol = 1e-9
        @test norm(observer_position(mjd) - earth) * 1.496e8 < 0.5        # km
    end
    @test observer_position(60000.0, [1.0, 2.0, 3.0]) == [1.0, 2.0, 3.0]
    l2 = @test_logs (:warn, r"no ephemeris") observer_position(60000.0; fallback = :l2, image = "a")
    e = SOFA.epv00(2400000.5, CrowdPhot.Astrometry._tt_mjd(60000.0))
    @test l2 ≈ e.bary[1] + 0.01 * e.helio[1]
    @test_throws "fallback must be :earth or :l2" observer_position(60000.0; fallback = :moon)
end

@testset "Gaia propagation, against SOFA's pmpx" begin
    ra = [10.0, 250.4, 359.99, 80.0, 180.0, 45.0]; dec = [-30.0, 36.5, 0.0, 80.0, -85.0, 10.0]
    t = gaia_table(ra, dec; parallax = [100.0, 2.0, 0.5, 50.0, 10.0, 800.0], pmra = [500.0, -3.0, 1.0, -2000.0, 30.0, 4000.0],
                   pmdec = [-300.0, -6.0, 0.0, 1000.0, -20.0, -3000.0], ρ = 0.3)
    obs = [0.9, -0.4, -0.17]; dt = 12.3; mas = π / 180 / 3.6e6
    g = gaia_at_epoch(t, dt, obs)
    for i in eachindex(ra)
        δ = deg2rad(dec[i])
        p = SOFA.pmpx(deg2rad(ra[i]), δ, t.pmra[i] * mas / cos(δ), t.pmdec[i] * mas, t.parallax[i] / 1000, 0.0, dt, obs)
        r, d = mod(rad2deg(atan(p[2], p[1])), 360), rad2deg(asin(p[3]))
        @test abs(mod(g.ra[i] - r + 180, 360) - 180) * cosd(d) * 3.6e6 < 1e-3   # mas
        @test abs(g.dec[i] - d) * 3.6e6 < 1e-3
    end
    # the covariance is the five parameters' carried through the propagation's Jacobian: check against differences,
    # with stars near a pole and moving fast, where the directions east and north turn as the star moves
    e = [0.2, 0.2, 0.1, 0.1, 0.1]; C5 = [a == b ? e[a]^2 : 0.3 * e[a] * e[b] for a in 1:5, b in 1:5]
    for (r0, d0, pmr, pmd) in ((250.4, 36.5, -3.0, -6.0), (40.0, 88.0, 2000.0, 0.0), (40.0, 89.999, 4000.0, -3000.0), (300.0, -89.0, -150.0, 400.0))
        t1 = gaia_table([r0], [d0]; parallax = [5.0], pmra = [pmr], pmdec = [pmd], ρ = 0.3)
        base = gaia_at_epoch(t1, dt, obs); h = 1.0                       # mas, mas/yr: central differences, exact to (h / ρ)²
        Jn = zeros(2, 5)
        for k in 1:5
            shifted(sg) = gaia_at_epoch(merge(t1, (; ASTROMETRIC[k] => getproperty(t1, ASTROMETRIC[k]) .+ sg * (k == 1 ? h / 3.6e6 / cosd(d0) : k == 2 ? h / 3.6e6 : h))), dt, obs)
            gp, gm = shifted(1), shifted(-1)
            Jn[:, k] .= ((mod(gp.ra[1] - gm.ra[1] + 180, 360) - 180) * cosd(base.dec[1]) * 3.6e6 / 2h, (gp.dec[1] - gm.dec[1]) * 3.6e6 / 2h)
        end
        @test Matrix(base.cov[1]) ≈ Jn * C5 * Jn' rtol = 1e-5
    end
    # a two-parameter solution has no propagated position
    t2 = merge(t, (; parallax = [NaN; t.parallax[2:end]]))
    @test isnan(gaia_at_epoch(t2, dt, obs).ra[1]) && isfinite(gaia_at_epoch(t2, dt, obs).ra[2])
end

@testset "Gaia DR4 reference: options and the unreliable_astrometry cut" begin
    r = GaiaDR4Reference()
    @test r.epoch == 2017.5 && !r.unreliable && GaiaDR4Reference <: GaiaReference && GaiaDR3Reference <: GaiaReference
    @test read_options(GaiaDR4Reference, options_table(GaiaDR4Reference(g_max = 19.0, unreliable = true))) == GaiaDR4Reference(g_max = 19.0, unreliable = true)
    s = synthetic()
    flagged = isodd.(s.gaia.source_id)
    gaia4 = merge(s.gaia, (; unreliable_astrometry = flagged))
    gaia3 = Base.structdiff(s.gaia, NamedTuple{(:unreliable_astrometry,)})       # DR3's columns
    R3 = fit_image_astrometry(s.stars, gaia3, s.image; reference = GaiaDR3Reference())
    @test fit_image_astrometry(s.stars, s.gaia, s.image).report.n_matched == R3.report.n_matched   # DR4 by default
    R4 = fit_image_astrometry(s.stars, gaia4, s.image)
    # the flagged half is not used, the rest is, and the correction is the same to the noise
    @test !any(flagged[j] for j in R4.report.matches.source_id) && R4.report.n_matched < R3.report.n_matched
    @test R4.report.n_matched >= 0.4 * R3.report.n_matched
    @test maximum(hypot((R4.map(y, x) .- s.truth(y, x))...) for (y, x) in zip(s.stars.y, s.stars.x)) < 0.03
    # with unreliable = true every source is used again, and the column is then not needed
    Ru = fit_image_astrometry(s.stars, gaia4, s.image; reference = GaiaDR4Reference(unreliable = true))
    @test Ru.report.n_matched == R3.report.n_matched
    @test fit_image_astrometry(s.stars, gaia3, s.image; reference = GaiaDR4Reference(unreliable = true)).report.n_matched == R3.report.n_matched
    @test_throws "unreliable_astrometry, a column the catalog does not have" fit_image_astrometry(s.stars, gaia3, s.image)
    # a flag written as an integer (0 / 1, -1 for null), as other tools write it
    gi = merge(s.gaia, (; unreliable_astrometry = Int8.(flagged)))
    @test fit_image_astrometry(s.stars, gi, s.image; reference = GaiaDR4Reference()).report.n_matched == R4.report.n_matched
end

@testset "The correction's sign, on a rotated non-square WCS" begin
    for pixel_origin in (1, 0)
        s = synthetic(; pixel_origin)
        R = fit_image_astrometry(s.stars, s.gaia, s.image; pixel_origin)
        m = R.map
        @test m.pixel_origin == pixel_origin
        @test (m.y0, m.x0, m.h) == (pixel_origin + 149.5, pixel_origin + 249.5, 250.0)
        @test R.report.order_choice === :auto && m.order >= 2
        # the fitted offsets are the true correction, added to the pixel coordinates
        @test maximum(hypot((m(y, x) .- s.truth(y, x))...) for (y, x) in zip(s.stars.y, s.stars.x)) < 0.02
        @test all(c -> c < 0.01, R.report.map_error)
        # the corrected WCS puts the matched stars on Gaia (to the noise: 0.01 px is 1.1 mas, Gaia's 0.2 to 2 mas)
        sky = corrected_to_sky(m, s.to_sky)
        mt = R.report.matches; o = 1 - pixel_origin
        d = [begin r, dd = sky(mt.y[k] + o, mt.x[k] + o); j = mt.source_id[k]
                 hypot((r - s.gaia.ra[j]) * cosd(dd), dd - s.gaia.dec[j]) * 3.6e6 end for k in eachindex(mt.x) if mt.used[k]]
        @test sqrt(sum(abs2, d) / length(d)) < 3.0
    end
    # pixels five times as tall as wide: the match radii are angles, so the matches are the same stars
    s = synthetic(; aspect = 5.0, ny = 1500, δtrue = (qy, qx) -> (-0.2 + 0.08qy, 0.3 + 0.1qx))
    R = fit_image_astrometry(s.stars, s.gaia, s.image)
    mt = R.report.matches
    @test R.report.n_matched > 150 && all(mt.source_id[k] == findfirst(==(mt.x[k]), s.stars.x) for k in eachindex(mt.x))
    @test maximum(hypot((R.map(y, x) .- s.truth(y, x))...) for (y, x) in zip(s.stars.y, s.stars.x)) < 0.03
    # a correction that is a pure shift is fitted as one
    s = synthetic(; δtrue = (qy, qx) -> (-0.25, 0.4))
    R = fit_image_astrometry(s.stars, s.gaia, s.image)
    @test R.map.order <= 1 && all(isapprox.(R.map(150.0, 250.0), (-0.25, 0.4); atol = 0.005))
    @test all(isapprox.(R.report.coarse_offset, (-0.25, 0.4); atol = 0.05))
end

@testset "The error model" begin
    # Gaia's errors all alike: its scale can't be told from the floor, which is fitted alone
    s = synthetic(; uniform = true)
    R = @test_logs (:warn, r"can't be told from the floor") match_mode = :any fit_image_astrometry(s.stars, s.gaia, s.image)
    @test R.report.error_model === :degenerate && R.report.scale == 1.0
    # Gaia's errors varied: the scale is fitted, near 1 (the errors are what was simulated), and no floor
    s = synthetic()
    R = fit_image_astrometry(s.stars, s.gaia, s.image)
    @test R.report.error_model === :fitted && 0.7 < R.report.scale < 1.4 && R.report.floor < 0.005
    # the stars' errors overstated: the floor at its bound, and the scale what fitting the scale alone gives (the step
    # keeps a term at its bound out)
    s = synthetic(; σpx_claimed = 0.013)
    R = fit_image_astrometry(s.stars, s.gaia, s.image)
    R1 = fit_image_astrometry(s.stars, s.gaia, s.image; options = AstrometryOptions(reference_floor = false, detection_floor = false))
    @test R.report.floor == 0
    @test R.report.scale ≈ R1.report.scale rtol = 1e-3
    # both terms off: held
    R = fit_image_astrometry(s.stars, s.gaia, s.image; options = AstrometryOptions(reference_scale = false, reference_floor = false, detection_floor = false))
    @test R.report.error_model === :held && (R.report.scale, R.report.floor) == (1.0, 0.0)
end

@testset "Few stars, no matches, and the order-0 fallback" begin
    s = synthetic(; idx = 1:8)
    R = @test_logs (:warn, r"rests on 8 stars") match_mode = :any fit_image_astrometry(s.stars, s.gaia, s.image)
    @test R.map !== nothing && R.report.error_model === :few && (R.report.scale, R.report.floor) == (1.0, 0.0)
    # no matches: the reference is off the image
    s = synthetic()
    far = merge(s.gaia, (; dec = s.gaia.dec .+ 1))
    R = @test_logs (:warn, r"no star matches") fit_image_astrometry(s.stars, far, s.image)
    @test R.map === nothing && R.report.reason == "no matches"
    # every star in one block: no order can be solved with its fold left out, so order 0 on all, with a warning
    s = synthetic()
    inblock = findall(i -> s.stars.x[i] < 60 && s.stars.y[i] < 35, eachindex(s.stars.x))
    s1 = synthetic(; idx = inblock)
    R = @test_logs (:warn, r"not chosen by held-out stars") match_mode = :any fit_image_astrometry(s1.stars, s1.gaia, s1.image)
    @test R.report.order_choice === :fallback && R.map.order == 0 && !any(r -> r.candidate, R.report.cv)
    # a fixed order the stars can't solve is an error naming the image
    s = synthetic(; idx = 1:4)
    @test_throws "image synthetic: an order-3 map can't be solved" fit_image_astrometry(s.stars, s.gaia, s.image; options = AstrometryOptions(order = 3))
    # a fixed order with few stars per coefficient warns
    s = synthetic(; idx = 1:60)
    @test_logs (:warn, r"fewer than 10 per coefficient") match_mode = :any fit_image_astrometry(s.stars, s.gaia, s.image; options = AstrometryOptions(order = 2))
    # five stars can't fix an order-2 map's six coefficients, nor stars on a line an order-1 map's
    s = synthetic(; idx = 1:5)
    @test_throws "an order-2 map can't be solved" fit_image_astrometry(s.stars, s.gaia, s.image; options = AstrometryOptions(order = 2))
    sl = synthetic(; nstar = 30, line = true, σpx = 1e-4, δtrue = (qy, qx) -> (-0.2, 0.3))
    @test fit_image_astrometry(sl.stars, sl.gaia, sl.image; options = AstrometryOptions(order = 0)).report.n_matched >= 5
    @test_throws "an order-1 map can't be solved" fit_image_astrometry(sl.stars, sl.gaia, sl.image; options = AstrometryOptions(order = 1))
    # a star without a usable covariance is left out
    s = synthetic()
    n0 = fit_image_astrometry(s.stars, s.gaia, s.image).report.n_stars
    xe = copy(s.stars.x_err); xe[1:4] .= (NaN, 0.0, -1.0, Inf)
    R = fit_image_astrometry(merge(s.stars, (; x_err = xe)), s.gaia, s.image)
    @test n0 - 4 <= R.report.n_stars <= n0 && !any(in(s.stars.x[1:4]), R.report.matches.x)
    # errors far too small, with the error model held: clipping would drop every star, so it stops short, with a warning
    s = synthetic(; idx = 1:60, σpx = 0.3, σpx_claimed = 0.001)
    held = AstrometryOptions(order = 2, reference_scale = false, reference_floor = false, detection_floor = false)
    R = @test_logs (:warn, r"clipping stopped short") match_mode = :any fit_image_astrometry(s.stars, s.gaia, s.image; options = held)
    @test R.report.clip_stopped
    # no epoch
    @test_throws "needs the image's epoch" fit_image_astrometry(s.stars, s.gaia, merge(s.image, (; epoch = NaN)))
end

@testset "astrometry.toml" begin
    s = synthetic()
    m = fit_image_astrometry(s.stars, s.gaia, s.image; pixel_origin = 0).map
    mktempdir() do dir
        path = write_astrometry(joinpath(dir, "astrometry.toml"), m; image = "synthetic", image_hash = "8a99c8b9")
        text = read(path, String)
        @test startswith(text, "format_version = 1\nimage = \"synthetic\"\npixel_origin = 0\nimage_hash = \"8a99c8b9\"\norder = ")
        f = read_astrometry(path)
        @test f.image == "synthetic" && f.image_hash == "8a99c8b9"
        @test all(getfield(f.map, k) == getfield(m, k) for k in fieldnames(AstrometricMap))
        @test read(write_astrometry(joinpath(dir, "b.toml"), f.map; f.image, f.image_hash), String) == text
        @test read_astrometry(write_astrometry(joinpath(dir, "c.toml"), m; image = "synthetic")).image_hash === nothing
        write(path, replace(text, "format_version = 1" => "format_version = 2"))
        @test_throws "format_version 2, not 1" read_astrometry(path)
        k = m.order == 1 ? 2 : 1
        write(path, replace(text, r"order = \d+" => "order = $k"))
        @test_throws "the terms of an order-$k map" read_astrometry(path)
        # the file holds the covariance, so a map without one isn't written
        @test_throws "this map has none" write_astrometry(joinpath(dir, "d.toml"), AstrometricMap(; cy = m.cy, cx = m.cx, m.y0, m.x0, m.h); image = "x")
    end
    # a map made by hand: the order from the coefficients' number, and no covariance unless given
    h = AstrometricMap(; cy = [-0.2, 0.02, 0.0], cx = [0.1, 0.0, 0.01], y0 = 20.0, x0 = 10.0, h = 15.0)
    @test h.order == 1 && h.pixel_origin == 1 && h.covariance === nothing
    @test all(h(20.0, 25.0) .≈ (-0.2, 0.11))      # (dy, dx) at (y, x): qy = 0, qx = 1
    @test_throws "the map has no covariance" offset_covariance(h, 1.0, 1.0)
    @test_throws "4 coefficients are no polynomial's" AstrometricMap(; cy = zeros(4), cx = zeros(4), y0 = 0, x0 = 0, h = 1)
    @test_throws "the scale h must be positive" AstrometricMap(; cy = [0.0], cx = [0.0], y0 = 0, x0 = 0, h = 0)
    @test_throws "the coefficients must be finite" AstrometricMap(; cy = [0.0], cx = [NaN], y0 = 0, x0 = 0, h = 1)
    @test_throws "the covariance of an order-0 map is 2 x 2" AstrometricMap(; cy = [0.0], cx = [0.0], y0 = 0, x0 = 0, h = 1, covariance = zeros(3, 3))
    @test poly_terms(2) == [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
end

@testset "Options" begin
    o = read_options(AstrometryOptions, Dict{String, Any}("order" => "auto", "max_order" => 2, "mag_min" => Dict{String, Any}("F158" => 16.5)))
    @test o.order === :auto && o.max_order == 2 && o.mag_min == Dict(:F158 => 16.5)
    o2 = read_options(AstrometryOptions, options_table(o))
    @test all(getfield(o2, f) == getfield(o, f) for f in fieldnames(AstrometryOptions))
    @test read_options(AstrometryOptions, Dict{String, Any}("order" => 3)).order === 3
    @test_throws "unknown option snr" read_options(AstrometryOptions, Dict{String, Any}("snr" => 10))
    @test_throws "order must be \"auto\" or an order from 0 to 5" check_options(AstrometryOptions(order = 7))
    @test_throws "order must be" check_options(AstrometryOptions(order = :shift))
    @test read_options(GaiaDR3Reference, Dict{String, Any}("g_max" => 19.0)).g_max == 19.0
    # mag_min cuts the band's bright stars, and only that band's
    s = synthetic()
    mags = 16 .+ 4 .* rand(StableRNG(3), length(s.stars.x))
    st = merge(s.stars, (; mag_F158 = mags))
    n0 = fit_image_astrometry(s.stars, s.gaia, s.image).report.n_stars
    n1 = fit_image_astrometry(st, s.gaia, s.image; options = AstrometryOptions(mag_min = Dict(:F158 => 18.0))).report.n_stars
    @test 0 < n1 < n0 && n1 <= count(>=(18.0), mags)
    @test fit_image_astrometry(st, s.gaia, s.image; options = AstrometryOptions(mag_min = Dict(:F087 => 18.0))).report.n_stars == n0
end

@testset "The pixel-phase correction" begin
    using CrowdPhot.Astrometry: fit_phase_bias, select_phase_bias, pixel_phase, phase_rms
    using StaticArrays: SVector, SMatrix
    @test pixel_phase(10.3) ≈ 0.3 && pixel_phase(9.7) ≈ -0.3 && pixel_phase(0.0) == 0.0
    @test_throws "two per harmonic" PhaseBias([0.01], [0.01])
    b = PhaseBias([0.017, -0.006], [0.015, 0.001])
    @test all(phase_bias(b, 100.25, 7.0) .≈ (0.017, 0.001)) && all(phase_bias(b, 3.25, 9.0) .≈ b(0.25, 0.0))
    @test all(phase_rms(b) .≈ (sqrt((0.017^2 + 0.006^2) / 2), sqrt((0.015^2 + 0.001^2) / 2)))
    # the image fit finds it, applies it, and keeps the map: the matches' positions are corrected
    for pixel_origin in (1, 0)
        s = synthetic(; ny = 2000, nx = 3000, nstar = 3000, phase = b, pixel_origin)
        R = fit_image_astrometry(s.stars, s.gaia, s.image; pixel_origin)
        ph = R.report.phase
        @test ph.applied && ph.terms >= 1 && R.phase isa PhaseBias && ph.p < 1e-10
        e = sqrt.([ph.cov[i][i] for i in 1:4])
        @test all(abs.([ph.cy[1:2]; ph.cx[1:2]] .- [b.cy; b.cx]) .< 4 .* e) && maximum(e) < 0.003
        @test maximum(hypot((R.map(y, x) .- s.truth(y, x))...) for (y, x) in zip(s.stars.y, s.stars.x)) < 0.02
        # each match's position is its star's (Gaia's index here), less the bias at it
        mt = R.report.matches
        @test all(k -> (i = mt.source_id[k]; (by, bx) = phase_bias(R.phase, s.stars.y[i], s.stars.x[i]);
                        mt.y[k] ≈ s.stars.y[i] - by && mt.x[k] ≈ s.stars.x[i] - bx), eachindex(mt.x))
    end
    # without a bias, none is applied; the record says why
    s = synthetic(; ny = 2000, nx = 3000, nstar = 3000)
    R = fit_image_astrometry(s.stars, s.gaia, s.image)
    @test R.phase === nothing && !R.report.phase.applied && R.report.phase.terms == 0 && occursin("not significant", R.report.phase.reason)
    @test length(R.report.phase.steps) == 3 && haskey(R.report.phase, :cy)
    # off, too few stars, the error model held
    s = synthetic(; ny = 2000, nx = 3000, nstar = 3000, phase = b)
    @test fit_image_astrometry(s.stars, s.gaia, s.image; options = AstrometryOptions(phase_terms = 0)).report.phase.reason == "off (phase_terms = 0)"
    held = AstrometryOptions(reference_scale = false, reference_floor = false, detection_floor = false)
    @test occursin("not fitted (held)", fit_image_astrometry(s.stars, s.gaia, s.image; options = held).report.phase.reason)
    s = synthetic(; idx = 1:30, phase = b)
    @test occursin("fewer than 40", fit_image_astrometry(s.stars, s.gaia, s.image).report.phase.reason)
    # every detection at an integer position: the phases can't determine a bias, which is no error
    s = synthetic(; ny = 2000, nx = 3000, nstar = 3000)
    R = fit_image_astrometry(merge(s.stars, (; y = round.(s.stars.y), x = round.(s.stars.x))), s.gaia, s.image)
    @test R.map !== nothing && R.phase === nothing && occursin("can't determine a bias", R.report.phase.reason)
    @test fit_phase_bias(fill(3.0, 100), fill(7.0, 100), fill(SVector(0.01, 0.0), 100), fill(SMatrix{2, 2}(1e-4, 0, 0, 1e-4), 100)) === nothing
    @test_throws "phase_p must be between 0 and 1" check_options(AstrometryOptions(phase_p = 0.0))
    @test_throws "phase_terms must not be negative" check_options(AstrometryOptions(phase_terms = -1))
    # nested tests: a strong third harmonic is kept though the second is not significant; no bias, no harmonic
    rng = StableRNG(5)
    function residuals(bias, n; σ = 0.05)
        y = 1 .+ 4000 .* rand(rng, n); x = 1 .+ 4000 .* rand(rng, n)
        r = [SVector(bias === nothing ? (0.0, 0.0) : phase_bias(bias, y[j], x[j])) .+ σ .* SVector(randn(rng), randn(rng)) for j in 1:n]
        return y, x, r, [SMatrix{2, 2}(σ^2, 0, 0, σ^2) for _ in 1:n]
    end
    b3 = PhaseBias([0.017, -0.006, 0, 0, 0.01, 0], [0.015, 0.001, 0, 0, -0.01, 0])
    sel = select_phase_bias(residuals(b3, 8000)...)
    @test sel.terms == 3 && sel.steps[2].p > 1e-3 && all(abs.(sel.fit.bias.cy .- b3.cy) .< 0.003)
    @test select_phase_bias(residuals(nothing, 8000)...).terms == 0
    # the first harmonic's test gates the rest: a third harmonic alone is not a correction
    b3only = PhaseBias([0, 0, 0, 0, 0.01, 0], [0, 0, 0, 0, -0.01, 0])
    sel = select_phase_bias(residuals(b3only, 8000)...)
    @test sel.terms == 0 && sel.steps[3].p < 1e-10
    # what a PSF's sampling holds: harmonics below half its oversampling
    using CrowdPhot.Astrometry: phase_harmonics, psf_harmonics
    @test [psf_harmonics(s) for s in (2, 3, 4, 5, 6, 8)] == [0, 1, 1, 2, 2, 3] && psf_harmonics((4, 6)) == 1
    @test phase_harmonics(b3, 1).cy == b3.cy[1:2] && phase_harmonics(b3, 0) === nothing && phase_harmonics(b, 3).cy == b.cy
    @test length(select_phase_bias(residuals(b, 50)...; max_terms = 3).steps) == 1      # 50 stars: one harmonic's 40 at most
    f = fit_phase_bias(residuals(b, 8000)...)
    @test f.dof == 4 && all(abs.([f.bias.cy; f.bias.cx] .- [b.cy; b.cx]) .< 4 .* sqrt.([f.cov[i, i] for i in 1:4]))
end

@testset "shift_phases" begin
    using CrowdPhot.PSF: ImagePSF, GriddedPSFModel, evaluate, evaluate_fg, shift_phases
    import ConstructionBase
    # an undersampled ePSF: a Gaussian of 0.6 px sigma integrated over the pixel, sampled at oversampling 4
    os = 4; h = 40; c = h + 1
    g1(t) = (erf((t + 0.5) / (sqrt(2) * 0.6)) - erf((t - 0.5) / (sqrt(2) * 0.6))) / 2
    P = ImagePSF([g1((i - c) / os) * g1((j - c) / os) for i in 1:(2h + 1), j in 1:(2h + 1)]; oversampling = os)
    @test shift_phases(P, (φy, φx) -> (0.0, 0.0)).data ≈ P.data
    b = PhaseBias([0.017, -0.006], [0.015, 0.001])
    Pp = shift_phases(P, b)
    function gn(M, img)
        y, x, f = 4.0, 4.0, 1.0
        for _ in 1:20
            m = ConstructionBase.setproperties(M, (; y, x, flux = f, bkg = 0.0))
            A = zeros(3, 3); r = zeros(3)
            for j in axes(img, 2), i in axes(img, 1)
                v, gr = evaluate_fg(m, i, j); J = collect(gr[1:3]); A .+= J * J'; r .+= J .* (img[i, j] - v)
            end
            d = A \ r; y += d[1]; x += d[2]; f += d[3]
        end
        return y, x
    end
    # a star rendered with P lands b(φ) less far with Pp: exactly at the PSF's sampled phases, within a fifth of b between
    for (φy, φx, tol) in ((0.25, -0.25, 1e-3), (0.0, 0.25, 1e-3), (0.125, -0.375, 0.2 * 0.018))
        m = ConstructionBase.setproperties(P, (; y = 4 + φy, x = 4 + φx, flux = 1.0, bkg = 0.0))
        img = [evaluate(m, i, j) for i in 1:7, j in 1:7]
        y, x = gn(Pp, img); by, bx = b(φy, φx)
        @test abs(y - (4 + φy - by)) < tol && abs(x - (4 + φx - bx)) < tol
    end
    G = GriddedPSFModel([P, P, P, P], [1.0, 1.0, 100.0, 100.0], [1.0, 100.0, 1.0, 100.0])
    @test all(n.data ≈ Pp.data for n in shift_phases(G, b).psfs)
end
