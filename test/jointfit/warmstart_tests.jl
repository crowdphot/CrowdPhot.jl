using CrowdPhot
using CrowdPhot.Joint
using CrowdPhot.PSF: CircularGaussianPRF, ImagePSF, GriddedPSFModel, evaluate
using StableRNGs: StableRNG
using Test
using Statistics: median, std
using LinearAlgebra: Diagonal

const J = CrowdPhot.Joint

affine_sky(frame, ang, t) = (A = [cosd(ang) -sind(ang); sind(ang) cosd(ang)]; (y, x) -> (uv = A * [y, x] .+ t; grid_to_world(frame, uv[1], uv[2])))
gauss_node(fwhm; os = 4, n = 61) = (c = (n + 1) / 2;
    ImagePSF([evaluate(CircularGaussianPRF(y = c, x = c, fwhm = fwhm * os, flux = os^2, bkg = 0), i, j) for i in 1:n, j in 1:n]; oversampling = os))
gridded(f; os = 4) = GriddedPSFModel([gauss_node(x; os) for x in (f, f + 0.2, f + 0.1, f + 0.3)], [0.0, 0.0, 90.0, 90.0], [0.0, 90.0, 0.0, 90.0])
gaussian(f) = CircularGaussianPRF(y = 0, x = 0, fwhm = f, flux = 1, bkg = 0)

const SPECS = [(0.0, [22.0, 25.0], :A, 2.0), (17.0, [30.0, 18.0], :A, 2.0), (40.0, [35.0, 24.0], :B, 2.6), (63.0, [27.0, 31.0], :B, 2.6)]

"""
Four images in two bands of stars on a jittered 8 px grid (no pairs closer than ~5 px, which a fit could only share
light between), plus `extra` sources (`4 x n`); `noise = false` for noiseless data; `mask(u, v)` zeroes the weight
of every image pixel whose frame position it accepts.
"""
function field(; seed = 31, psf = gaussian, noise = true, extra = zeros(4, 0), mask = (u, v) -> false, fluxmu = 7.5)
    frame = TanGrid(80.0, -69.0, 0.11, 120, 120); rng = StableRNG(seed)
    g = [(u, v) for u in 30.0:8:94, v in 30.0:8:94]
    θt = reduce(hcat, [[u + 2 * (rand(rng) - 0.5), v + 2 * (rand(rng) - 0.5), exp(randn(rng) * 0.5 + fluxmu), exp(randn(rng) * 0.5 + fluxmu)] for (u, v) in vec(g)])
    θt = hcat(θt, extra)
    sky = 30.0
    imgs = map(SPECS) do (a, t, band, fw)
        sk = affine_sky(frame, a, t)
        w = [mask(world_to_grid(frame, sk(y, x)...)...) ? 0.0 : 1 / sky for y in 1:80, x in 1:80]
        JointImage(zeros(80, 80), w, psf(fw), sk; band)
    end
    sc = JointScene(imgs, frame)
    rt = J.RadiusTable(sc, [im.psf for im in imgs], [im.weight for im in imgs]; fit_rad = 3, model_rad_max = 30)
    model = zeros(length(sc.data)); J.render!(model, sc, θt, J.footprint(sc, θt, rt))
    imgs = [JointImage(J.image_view(sc, model, e) .+ sky .+ (noise ? sqrt(sky) .* randn(rng, 80, 80) : 0.0), im.weight, im.psf, im.to_sky; band = im.band)
            for (e, im) in enumerate(imgs)]
    return (; frame, imgs, θt, sc)
end

table(θ) = (; u = θ[1, :], v = θ[2, :], flux_A = θ[3, :], flux_B = θ[4, :])
# every input row exactly once in the catalog or initial_dropped
accounted(R, n) = sort(vcat(filter(>(0), R.catalog.initial_row), R.initial_dropped.initial_row)) == 1:n

@testset "initial_catalog: parsing and validation" begin
    F = field()
    c0 = fit_joint_multipass(F.imgs, F.frame; options = JointLoopOptions(max_iter = 2)).catalog
    # a run's own catalog maps to the same θ, including zero and negative band fluxes
    c = merge(NamedTuple{(:u, :v, :flux_A, :flux_B)}(Tuple(copy(getproperty(c0, k)) for k in (:u, :v, :flux_A, :flux_B))))
    c.flux_A[1] = -12.5; c.flux_B[2] = 0.0
    ini = J._initial_catalog(c, J.JointScene(F.imgs, F.frame))
    @test ini.θ == permutedims(hcat(c.u, c.v, c.flux_A, c.flux_B)) && all(ini.known) && ini.psf_star === nothing && ini.psf_reserve === nothing
    ini = J._initial_catalog(c0, J.JointScene(F.imgs, F.frame))                         # a StructArray, with all its other columns ignored
    @test ini.θ[1, :] == c0.u && ini.θ[4, :] == c0.flux_B
    # unknown fluxes: a missing column, NaN, or missing
    p = (; u = [50.0, 60.0], v = [50.0, 60.0], flux_A = Union{Missing, Float64}[missing, 3.0])
    k = J._initial_catalog(p, J.JointScene(F.imgs, F.frame)).known
    @test k == [false true; false false]
    sc = J.JointScene(F.imgs, F.frame)
    bad(; kw...) = merge((; u = [50.0, 60.0], v = [50.0, 60.0]), (; kw...))
    @test_throws "initial_catalog needs a column v" J._initial_catalog((; u = [1.0]), sc)
    @test_throws "initial_catalog column u row 2 is not finite in Float64: NaN" J._initial_catalog(bad(u = [50.0, NaN]), sc)
    @test_throws "initial_catalog column flux_A row 1 is not finite in Float64: Inf" J._initial_catalog(bad(flux_A = [Inf, 1.0]), sc)
    @test_throws "initial_catalog column flux_B row 2 is not finite in Float32: 1.0e40" J._initial_catalog(bad(flux_B = [1.0, 1e40]), J.JointScene(F.imgs, F.frame; T = Float32))
    @test_throws "initial_catalog column psf_star must hold Bools, got 1" J._initial_catalog(bad(psf_star = [1, 0]), sc)
    @test_throws "initial_catalog column u row 1 is not a number" J._initial_catalog(bad(u = ["a", 1.0]), sc)
    @test_throws "initial_catalog's columns must have equal lengths" J._initial_catalog(bad(flux_A = [1.0]), sc)
    @test_throws "detect = false needs an initial_catalog" fit_joint_multipass(F.imgs, F.frame; options = JointLoopOptions(detect = false))
end

@testset "warm start: refit, identity, and the cold run's schema" begin
    F = field()
    R0 = fit_joint_multipass(F.imgs, F.frame)
    c0 = R0.catalog
    # cold runs are unchanged in schema (bit-identical results were checked against the pre-change code)
    @test R0.initial_dropped === nothing && !(:initial_row in propertynames(c0))
    # W2: the cold catalog refitted without detection or pruning, one pass: every source back with its row, moved
    # little against its errors (pass 1's background now models the sources, so the fit changes slightly)
    o = JointLoopOptions(detect = false, initial_prune = false, max_iter = 1)
    R = fit_joint_multipass(F.imgs, F.frame; options = o, initial_catalog = c0)
    c = R.catalog; k = c.initial_row
    @test sort(k) == 1:length(c0) && isempty(R.initial_dropped) && all(==(0), c.pass_number)
    @test maximum(abs.(c.u .- c0.u[k]) ./ c0.u_err[k]) < 0.1 && maximum(abs.(c.v .- c0.v[k]) ./ c0.v_err[k]) < 0.1
    @test maximum(abs.(c.flux_A .- c0.flux_A[k]) ./ c0.flux_err_A[k]) < 0.1
    @test propertynames(c)[19:21] == (:nimg, :pass_number, :initial_row)
    # W7: without detection the growth rule does not apply
    Rd = fit_joint_multipass(F.imgs, F.frame; options = JointLoopOptions(detect = false, max_iter = 4), initial_catalog = c0)
    @test length(Rd.history) == 4 && all(h -> h.n_new == 0 && h.n_peaks == 0, Rd.history)
    @test all(h -> h.n_initial == length(c0) && h.n_initial_surviving <= length(c0), Rd.history) && !haskey(R0.history[1], :n_initial)
    # W3: with a high prune threshold, given sources are pruned, every input row accounted for once, with its reason
    Rp = fit_joint_multipass(F.imgs, F.frame; options = JointLoopOptions(detect = false, max_iter = 2, prune_snr_min = median(c0.significance)), initial_catalog = c0)
    d = Rp.initial_dropped
    @test accounted(Rp, length(c0)) && !isempty(d) && all(==(:pruned_snr), d.reason) && all(in((1, 2)), d.pass)
    @test all(Rp.catalog.significance .>= 0)
    # ... and none with initial_prune = false
    Rk = fit_joint_multipass(F.imgs, F.frame; options = JointLoopOptions(detect = false, max_iter = 2, prune_snr_min = median(c0.significance), initial_prune = false), initial_catalog = c0)
    @test sort(Rk.catalog.initial_row) == 1:length(c0)
    # close pairs: a duplicate of every fifth given source 0.3 px away, inside prune_separation
    cd = (; u = vcat(c0.u, c0.u[1:5:end] .+ 0.3), v = vcat(c0.v, c0.v[1:5:end]), flux_A = vcat(c0.flux_A, c0.flux_A[1:5:end]), flux_B = vcat(c0.flux_B, c0.flux_B[1:5:end]))
    n = length(cd.u)
    Rc = fit_joint_multipass(F.imgs, F.frame; options = JointLoopOptions(detect = false, max_iter = 1), initial_catalog = cd)
    @test accounted(Rc, n) && count(==(:pruned_close), Rc.initial_dropped.reason) >= length(1:5:length(c0)) - 1
    Rc2 = fit_joint_multipass(F.imgs, F.frame; options = JointLoopOptions(detect = false, max_iter = 1, initial_prune = false), initial_catalog = cd)
    @test sort(Rc2.catalog.initial_row) == 1:n                                       # two given sources both stay
end

@testset "_prune_keep protects given sources" begin
    # a given (protected) and a detected source 0.3 px apart, both significance orders; a faint protected one
    θ = [10.0 10.3 30.0; 10.0 10.0 30.0; 100.0 100.0 1.0]
    for js in ([20.0, 10.0, 1.0], [10.0, 20.0, 1.0])
        keep, n_snr, n_close = J._prune_keep(θ, js, 3.0, 0.5, [true, false, true])
        @test keep == [true, false, true] && (n_snr, n_close) == (0, 1)
        keep, n_snr, n_close = J._prune_keep(θ, js, 3.0, 0.5)
        @test keep == [js[1] > js[2], js[2] > js[1], false] && (n_snr, n_close) == (1, 1)
    end
    @test J._prune_keep(θ, [20.0, NaN, 5.0], 3.0, 0.5, [true, true, true])[1] == [true, false, true]   # no information: never kept
    @test J._prune_keep([NaN 30.0; 1.0 30.0; 50.0 50.0], [20.0, 20.0], 3.0, 0.5, [true, true])[1] == [false, true]
end

@testset "warm start with detection: injections and the discard log" begin
    F = field()
    c0 = fit_joint_multipass(F.imgs, F.frame).catalog
    # W4: inject 6 stars between the grid's stars; the warm run finds them as new sources, the real ones keep their rows
    inj = [34.0 50.0 66.0 82.0 42.0 74.0; 34.0 42.0 58.0 74.0 82.0 66.0; fill(4000.0, 2, 6)]
    Fi = field(; extra = inj)
    R = fit_joint_multipass(Fi.imgs, Fi.frame; initial_catalog = c0)
    c = R.catalog
    new = findall(==(0), c.initial_row)
    found = [any(i -> hypot(c.u[i] - inj[1, s], c.v[i] - inj[2, s]) < 0.5, new) for s in 1:6]
    covered(u, v) = any(e -> (y = Fi.sc.maps[e](u, v); 5 < y[1] < 76 && 5 < y[2] < 76), 1:4)
    @test all(found[s] for s in 1:6 if covered(inj[1, s], inj[2, s]))
    @test accounted(R, length(c0)) && allunique(filter(>(0), c.initial_row))
    # the given sources are not re-detected: no new source within min_separation of a given one
    @test all(i -> all(j -> hypot(c.u[i] - c.u[j], c.v[i] - c.v[j]) >= 1.0, findall(>(0), c.initial_row)), new)
    # the discard log: given sources pruned in pass 1 (modeled in its background) are logged, so their re-detection in
    # pass 2 is blocked; a cold run does not log pass 1's prunes
    o = JointLoopOptions(max_iter = 2, min_growth = 0, prune_snr_min = median(c0.significance), blend_threshold = nothing)
    Rw = fit_joint_multipass(F.imgs, F.frame; options = o, initial_catalog = c0)
    Rc = fit_joint_multipass(F.imgs, F.frame; options = o)
    @test Rw.history[1].n_pruned_snr > 0 && Rw.history[2].n_dup_disc > 0 && Rc.history[2].n_dup_disc == 0
    @test count(==(1), Rw.initial_dropped.pass) == Rw.history[1].n_pruned_snr
    Rw0 = fit_joint_multipass(F.imgs, F.frame; options = JointLoopOptions(max_iter = 2, min_growth = 0, prune_snr_min = median(c0.significance), blend_threshold = nothing, discard_passes = 0),
                              initial_catalog = c0)
    @test Rw0.history[2].n_dup_disc == 0
end

@testset "warm start: known positions, support, and seeding" begin
    # W5: injections at their true positions and fluxes with detection off and no pruning: every one is measured,
    # including faint ones whose fit ends non-positive
    blank = [34.0 50.0 66.0 82.0 42.0 74.0 58.0 42.0; 34.0 42.0 58.0 74.0 82.0 66.0 50.0 74.0]
    inj = vcat(blank, fill(0.0, 2, 8))
    F = field(; extra = inj)
    ini = table(F.θt)
    R = fit_joint_multipass(F.imgs, F.frame; options = JointLoopOptions(detect = false, initial_prune = false, max_iter = 2), initial_catalog = ini)
    c = R.catalog; n = size(F.θt, 2)
    @test accounted(R, n) && all(==(:unconstrained), R.initial_dropped.reason)
    faint = findall(>(n - 8), c.initial_row)
    @test length(faint) == 8 - length(R.initial_dropped) && any(<=(0), c.significance[faint])
    @test all(isfinite, c.flux_err_A[faint]) || all(isfinite, c.flux_err_B[faint])
    # W8 support: sources far outside every image are dropped before the fit; a center just off an image's edge whose
    # stamp reaches inside is kept; a catalog much wider than the images gives the in-footprint sources only
    far = (; u = [-500.0, 300.0, 60.0], v = [-500.0, 60.0, 300.0])
    wide = (; u = vcat(ini.u, far.u), v = vcat(ini.v, far.v))
    Rw = fit_joint_multipass(F.imgs, F.frame; options = JointLoopOptions(detect = false, initial_prune = false, max_iter = 1), initial_catalog = wide)
    @test accounted(Rw, n + 3) && all(i -> (i in Rw.initial_dropped.initial_row), n+1:n+3)
    @test all(Rw.initial_dropped.reason[Rw.initial_dropped.initial_row .> n] .=== :no_support) && all(==(0), Rw.initial_dropped.pass[Rw.initial_dropped.initial_row .> n])
    sc = F.sc
    rt = J.RadiusTable(sc, [im.psf for im in F.imgs], [im.weight for im in F.imgs]; fit_rad = 3, model_rad_max = 30)
    # a frame position outside every image whose 7 px stamp reaches rows 1-2 of one image
    inside(q) = 0.5 <= q[1] <= 80.5 && 0.5 <= q[2] <= 80.5
    pt = nothing
    for u in -20.0:0.25:140, v in -20.0:0.25:140
        q = [sc.maps[e](u, v)[1:2] for e in 1:4]
        if !any(inside, q) && any(e -> -1.6 < q[e][1] < -1.2 && 10 < q[e][2] < 70, 1:4)
            pt = (u, v); break
        end
    end
    @test pt !== nothing
    @test J._supported(sc, [pt[1] -500.0; pt[2] -500.0; 0.0 0.0; 0.0 0.0], rt, 3) == [true, false]
    # a fully masked stamp has no support
    Fm = field(; mask = (u, v) -> hypot(u - 62, v - 62) < 8)
    @test J._supported(Fm.sc, [62.0 30.0; 62.0 30.0; 0.0 0.0; 0.0 0.0], rt, 3) == [false, true]
end

@testset "seeding unknown fluxes" begin
    # W11-W12 on noiseless data: from positions only, or with band B unknown (a NaN column), the run reaches what it
    # reaches from the true fluxes; isolated and in pairs 2 px apart (both unknown)
    pairs = let F0 = field(; noise = false); p = F0.θt[:, 1:2:16]; vcat(p[1:1, :] .+ 1.8, p[2:2, :] .+ 0.9, p[3:4, :]) end
    F = field(; noise = false, extra = pairs)
    n = size(F.θt, 2)
    o = JointLoopOptions(detect = false, initial_prune = false, max_iter = 3)
    run(ini) = (R = fit_joint_multipass(F.imgs, F.frame; options = o, initial_catalog = ini); c = R.catalog; c[sortperm(c.initial_row)])
    t = run(table(F.θt))
    pos = (; u = F.θt[1, :], v = F.θt[2, :])
    for ini in (pos, merge(pos, (; flux_A = F.θt[3, :], flux_B = fill(NaN, n))), merge(pos, (; flux_A = Vector{Union{Missing, Float64}}(F.θt[3, :]))))
        c = run(ini)
        @test c.initial_row == t.initial_row
        # where a band has information (a source no image of the band covers keeps its start: the given flux, or 0 seeded)
        rel(a, b, e) = maximum(i -> isfinite(e[i]) ? abs(a[i] / b[i] - 1) : 0.0, eachindex(a))
        @test rel(c.flux_A, t.flux_A, t.flux_err_A) < 1e-3 && rel(c.flux_B, t.flux_B, t.flux_err_B) < 1e-3
        @test all(i -> isfinite(t.flux_err_B[i]) || c.flux_B[i] == 0, eachindex(c.flux_B))
        @test maximum(hypot.(c.u .- t.u, c.v .- t.v)) < 1e-3
    end
end

@testset "reserve flags from initial_catalog" begin
    F = field(; psf = gridded)
    c0 = fit_joint_multipass(F.imgs, F.frame; options = JointLoopOptions(max_iter = 2)).catalog
    o = JointLoopOptions(detect = false, max_iter = 1, psf_refine = PSFRefineOptions(window = 3, reserve_frac = 0.3))
    # W9: drawn reproducibly for the given sources; an explicit column is honored exactly
    Ra = fit_joint_multipass(F.imgs, F.frame; options = o, initial_catalog = c0)
    Rb = fit_joint_multipass(F.imgs, F.frame; options = o, initial_catalog = c0)
    @test Ra.psf_stars == Rb.psf_stars && 0 < count(Ra.psf_stars.reserve) < length(Ra.psf_stars)
    flags = isodd.(1:length(c0))
    Rr = fit_joint_multipass(F.imgs, F.frame; options = o, initial_catalog = merge(NamedTuple{(:u, :v, :flux_A, :flux_B)}(Tuple(getproperty(c0, k) for k in (:u, :v, :flux_A, :flux_B))), (; psf_reserve = flags)))
    ps = Rr.psf_stars
    @test !isempty(ps) && ps.reserve == flags[Rr.catalog.initial_row[ps.row]]
end

@testset "support at the end of the fit" begin
    # W10: the frame left of u = 45 is masked in every image, so the grid's stars there have no support and are dropped
    # before the fit; a given source with a sliver of support at the mask's edge and an overestimated flux is pulled
    # into the mask by large steps. Every given source kept is supported at its final position (the terminal step
    # checks it there, since the fit's linearization predates its last step), and the others are accounted for
    F = field(; mask = (u, v) -> u < 45)
    ini = table(F.θt); n = size(F.θt, 2)
    ini = (; u = vcat(ini.u, 41.6), v = vcat(ini.v, 61.0), flux_A = vcat(ini.flux_A, 1e4), flux_B = vcat(ini.flux_B, 1e4))
    o = JointLoopOptions(detect = false, initial_prune = false, max_iter = 2, fit = JointFitOptions(max_step = 10.0))
    R = fit_joint_multipass(F.imgs, F.frame; options = o, initial_catalog = ini)
    c = R.catalog; d = R.initial_dropped
    @test accounted(R, n + 1) && all(i -> d.reason[findfirst(==(i), d.initial_row)] === :no_support, findall(<(40), F.θt[1, :]))
    @test all(in((:no_support, :unconstrained)), d.reason) && all(==(0), d.pass[d.reason .=== :no_support])
    rt = J.RadiusTable(F.sc, [im.psf for im in F.imgs], [im.weight for im in F.imgs]; fit_rad = 3, model_rad_max = 30)
    @test all(J._supported(F.sc, permutedims(hcat(c.u, c.v, c.flux_A, c.flux_B)), rt, 3))
    @test all(isfinite, c.u) && all(isfinite, c.flux_A) && all(i -> isfinite(c.flux_err_A[i]) || isfinite(c.flux_err_B[i]), eachindex(c.u)) && all(>(0), c.nimg)
    # a PSF table smaller than the fit stamp (9 samples at oversampling 4 reach 1 px, fit_rad is 3) is a wrong input:
    # rejected before any fit, so a usable pixel always holds some of a source's light (copilot's case, where a source
    # had pixels but no information). The tiled and region fits reject it in their plan, before any tile runs
    frame = TanGrid(80.0, -69.0, 0.11, 32, 32)
    im = JointImage(zeros(32, 32), ones(32, 32), gauss_node(0.5; os = 4, n = 9), affine_sky(frame, 0.0, [0.0, 0.0]); band = :A)
    msg = "image 1's PSF table reaches 1.0 px from its center (in its shortest direction), less than fit_rad = 3 px; set fit_rad <= 1"
    @test_throws msg fit_joint_multipass([im], frame; initial_catalog = (; u = [10.4], v = [10.1], flux_A = [300.0]))
    @test_throws msg fit_joint_tiled([im], frame)
    @test_throws msg plan_tiles([im], frame)
    # the shortest direction counts (a 9 x 41 table reaches 1 px in y, 5 px in x), and every node of a gridded model
    rect = ImagePSF([evaluate(CircularGaussianPRF(y = 5, x = 21, fwhm = 2.0, flux = 16, bkg = 0), i, j) for i in 1:9, j in 1:41]; oversampling = 4)
    @test J._psf_reach(rect) == 1.0 && J._psf_reach(gauss_node(2.0)) == 7.5
    @test J._psf_reach(GriddedPSFModel([gauss_node(2.0), gauss_node(0.5; n = 9), gauss_node(2.0), gauss_node(2.0)], [0.0, 0.0, 9.0, 9.0], [0.0, 9.0, 0.0, 9.0])) == 1.0
    @test_throws "image 1's PSF table reaches 1.0 px" fit_joint_multipass([JointImage(zeros(32, 32), ones(32, 32), rect, im.to_sky; band = :A)], frame)
    # an excluded image's PSF is not checked
    good = JointImage(zeros(32, 32), ones(32, 32), gauss_node(2.0), affine_sky(frame, 0.0, [0.0, 0.0]); band = :A)
    @test_throws "image 2's PSF" plan_tiles([good, im], frame)
    @test plan_tiles([good, im], frame; exclude = ["2" => "PSF too small"]).excluded == [(; name = "2", reason = "PSF too small")]
    @test !isempty(fit_joint_multipass([JointImage(im.data, im.weight, im.psf, im.to_sky; band = :A)], frame; options = JointLoopOptions(max_iter = 1, fit = JointFitOptions(fit_rad = 1))).history)
end

"The undamped H of `lin` in physical units (own and pair blocks, D H̃ D)."
function dense_H(lin)
    P, N = size(lin.g)
    Hd = Array(lin.Hd); Ho = Array(lin.Ho); D = vec(Array(lin.D)); ptr = Array(lin.pat.ptr); nbr = Array(lin.pat.nbr)
    H = zeros(P * N, P * N); blk(s) = (s - 1) * P + 1:s * P
    for s in 1:N; H[blk(s), blk(s)] .= Hd[:, :, s]; end
    for i in 1:N, q in ptr[i]:(ptr[i + 1] - 1); H[blk(i), blk(nbr[q])] .= Ho[:, :, q]; H[blk(nbr[q]), blk(i)] .= Ho[:, :, q]'; end
    return D .* H .* D'
end

@testset "a source its pixels cannot determine is dropped" begin
    # as a real run's star whose center lay beyond a detector's edge: its stamps masked in every image but two pixels of
    # one, too few for its position and flux. It has flux information, so the significance alone kept it (u_err ~4e4 px)
    F = field(); n = size(F.θt, 2); u0, v0 = 66.0, 70.0
    imgs = map(enumerate(F.imgs)) do (e, im)
        q = F.sc.maps[e](u0, v0); y, x = round(Int, q[1]), round(Int, q[2]); w = copy(im.weight)
        for j in max(1, x - 4):min(80, x + 4), i in max(1, y - 4):min(80, y + 4); w[i, j] = 0; end
        e == 1 && (w[y, x] = w[y, x + 1] = 1 / 30)
        JointImage(im.data, w, im.psf, im.to_sky; band = im.band)
    end
    ini = table(F.θt); ini = (; u = vcat(ini.u, u0), v = vcat(ini.v, v0), flux_A = vcat(ini.flux_A, 2000.0), flux_B = vcat(ini.flux_B, 2000.0))
    R = fit_joint_multipass(imgs, F.frame; options = JointLoopOptions(detect = false, initial_prune = false, max_iter = 1), initial_catalog = ini)
    @test accounted(R, n + 1) && R.initial_dropped.reason[R.initial_dropped.initial_row .== n + 1] == [:unconstrained]
    # the own-block test (equilibrated blocks of u, v, flux_A, flux_B): two pixels for u, v, flux_A (singular); a
    # nonsingular block; positions with no rank of their own (singular unless held fixed); flux_B without information
    eq(G) = (d = sqrt.([G[i, i] for i in 1:4]); G ./ (d * d'))
    Jt = [1.0 0.5 2.0 0; 0.3 1.0 1.0 0]; Hd = zeros(4, 4, 4); hd = ones(4, 4)
    Hd[:, :, 1] = eq(Jt' * Jt + [zeros(3, 4); 0 0 0 1])
    Hd[:, :, 2] = [1 0.2 0 0; 0.2 1 0 0; 0 0 1 0.1; 0 0 0.1 1]
    Hd[:, :, 3] = [1 1 0 0; 1 1 0 0; 0 0 1 0; 0 0 0 1]
    Hd[:, :, 4] = [1 0.2 0 0; 0.2 1 0 0; 0 0 1 0; 0 0 0 0]; hd[4, 4] = 0
    M = zeros(4, 4); V = zeros(4, 4)
    @test [J._own_block_ok(M, V, Hd, hd, s, true, Float32) for s in 1:4] == [false, true, false, true]
    @test J._own_block_ok(M, V, Hd, hd, 3, false, Float32)
    # a real run's source (u, v, a flux; two usable pixels) as Hd stores it, equilibrated in Float32: its unridged
    # Cholesky succeeds (λmin/λmax 8e-11), the conditional information does not pass
    H0 = [4252.211735484263 -7787.2342396224485 -0.11094167098757107; -7787.2342396224485 15088.13548092984 0.2021498663246288; -0.11094167098757107 0.2021498663246288 2.8957687291044237e-6]
    d0 = sqrt.([H0[i, i] for i in 1:3]); H1 = reshape(Float32.(H0 ./ (d0 * d0')), 3, 3, 1)
    @test !J._own_block_ok(zeros(3, 3), zeros(3, 3), H1, ones(Float32, 3, 1), 1, true, Float32)
end

@testset "fixed positions in the solver and the errors" begin
    # W13: every other source fixed, in a field with overlapping stamps; one damped step (CG run to convergence) equals
    # the dense system's with the fixed coordinates removed, and their steps are exactly 0
    F = field(; noise = false)
    sc = F.sc; data = zeros(length(sc.data))
    for e in 1:4; J.image_view(sc, data, e) .= F.imgs[e].data .- 30.0; end
    sc.data .= data
    rt = J.RadiusTable(sc, [im.psf for im in F.imgs], [im.weight for im in F.imgs]; fit_rad = 3, model_rad_max = 30)
    rng = StableRNG(2)
    θ = F.θt .+ vcat(0.3 .* randn(rng, 2, size(F.θt, 2)), 0.1 .* F.θt[3:4, :] .* randn(rng, 2, size(F.θt, 2)))
    N = size(θ, 2); P = 4; fixed = isodd.(1:N)
    lin0 = J.linearize(sc, θ, rt, J.LinearizeWork(sc); fit_rad = 3)
    lin = J.fix_positions!(J.linearize(sc, θ, rt, J.LinearizeWork(sc); fit_rad = 3), UInt8.(fixed), sc.backend)
    @test size(lin.Ho, 3) > 0                                                          # the field has pairs
    λ = 0.1
    x = J.cg!(J.CGWork(sc.backend, Float64, P * N, N), lin, λ, 400, sc.backend) ./ vec(lin.D)
    free = [!(fixed[s] && k <= 2) for k in 1:P, s in 1:N] |> vec
    H = dense_H(lin0); D = vec(Array(lin0.D)); g = vec(Array(lin0.g))
    δ = -((H + λ * Diagonal(D .^ 2))[free, free] \ g[free])
    @test all(==(0), x[.!free]) && maximum(abs, x[free] .- δ) < 1e-8 * maximum(abs, δ)
    # the errors are the constrained ones: marginal_covariances leaves the fixed coordinates out as targets and as neighbors
    Σ = J.marginal_covariances(J.HostH(lin); k = 8)
    act = free .& (vec(Array(lin0.hdiag)) .> 0)                                       # coordinates with information
    C = inv(H[act, act]); idx = cumsum(act)
    for s in 1:N, k in 1:P
        act[(s - 1) * P + k] || continue
        @test Σ[k, k, s] ≈ C[idx[(s - 1) * P + k], idx[(s - 1) * P + k]] rtol = 1e-3
    end
    @test all(s -> all(isnan, Σ[1:2, :, s]), findall(fixed))
    # a fit pass leaves the fixed positions exactly where they were (before any restoring), and moves the others
    r = J.fit_pass(sc, θ, rt, J.JointFitOptions(linearizations = 3), 1e-3; fixed = UInt8.(fixed))
    @test r.θ[1:2, fixed] == θ[1:2, fixed] && all(s -> r.θ[1:2, s] != θ[1:2, s], findall(!, fixed))
    # through the run, in Float64 and Float32, with and without the background covariance: positions equal the input
    # exactly, and their errors (frame and sky) are 0, not NaN; detected sources are still fitted
    Fn = field()
    ini = merge(table(Fn.θt), (; u = Fn.θt[1, :] .+ 0.123456789, v = Fn.θt[2, :] .- 0.0987654321))
    for T in (Float64, Float32), bc in (false, true)
        o = JointLoopOptions(detect = false, initial_prune = false, max_iter = 2, initial_fixed_positions = true, background_covariance = bc)
        c = fit_joint_multipass(Fn.imgs, Fn.frame; options = o, initial_catalog = ini, T).catalog; k = c.initial_row
        @test c.u == ini.u[k] && c.v == ini.v[k]
        @test all(==(0), c.u_err) && all(==(0), c.v_err) && all(==(0), c.uv_cov) && all(==(0), c.ra_err) && all(==(0), c.radec_cov)
        @test all(i -> isfinite(c.flux_err_A[i]) || isfinite(c.flux_err_B[i]), eachindex(c.u))
    end
    sub = (; u = ini.u[1:2:end], v = ini.v[1:2:end], flux_A = ini.flux_A[1:2:end], flux_B = ini.flux_B[1:2:end])
    R = fit_joint_multipass(Fn.imgs, Fn.frame; options = JointLoopOptions(max_iter = 3, initial_fixed_positions = true), initial_catalog = sub)
    c = R.catalog; nw = c.initial_row .== 0
    @test any(nw) && all(c.u_err[nw] .> 0) && all(c.u[.!nw] .== sub.u[c.initial_row[.!nw]])
end

@testset "faint catalog sources at fixed positions" begin
    # W15: sources with no flux at catalog positions, their fluxes unknown (seeded), over noise draws: at fixed
    # positions the fluxes scatter as their
    # errors say about zero; free positions search the noise and inflate the fluxes' scatter (in flux, not in their
    # errors, which a free position also inflates)
    blank = [34.0 50.0 66.0 82.0 42.0 74.0 58.0 42.0; 34.0 42.0 58.0 74.0 82.0 66.0 50.0 74.0]
    pulls = Dict(true => Float64[], false => Float64[]); spread = Dict(true => Float64[], false => Float64[])
    for seed in 1:15
        F = field(; seed, extra = vcat(blank, zeros(2, 8)))
        n = size(F.θt, 2)
        ini = (; u = F.θt[1, :], v = F.θt[2, :], flux_A = vcat(F.θt[3, 1:n - 8], fill(NaN, 8)), flux_B = vcat(F.θt[4, 1:n - 8], fill(NaN, 8)))
        for fx in (true, false)
            o = JointLoopOptions(detect = false, initial_prune = false, max_iter = 1, initial_fixed_positions = fx)
            c = fit_joint_multipass(F.imgs, F.frame; options = o, initial_catalog = ini).catalog
            for i in findall(>(n - 8), c.initial_row), (f, e) in ((c.flux_A[i], c.flux_err_A[i]), (c.flux_B[i], c.flux_err_B[i]))
                isfinite(e) || continue
                push!(pulls[fx], f / e); push!(spread[fx], abs(f))
            end
        end
    end
    p = pulls[true]; m = length(p)
    @test m > 100 && abs(sum(p) / m) < 2 / sqrt(m) * std(p) + 1e-12 && 0.8 < std(p) < 1.2
    @test median(spread[false]) > 1.3 * median(spread[true])
end

@testset "fixed positions with the refinement and the background covariance" begin
    # W16: the refinement moves fixed stars as nuisance parameters; their positions come back exactly, the PSF is
    # refined, and the final fluxes are a fixed-position fit with the refined PSF
    F = field(; psf = f -> gridded(f + 0.15))          # the images' PSFs are 0.15 px too wide
    Ft = field(; psf = gridded)
    imgs = [JointImage(Ft.imgs[e].data, im.weight, im.psf, im.to_sky; band = im.band) for (e, im) in enumerate(F.imgs)]
    ini = table(Ft.θt)
    o = JointLoopOptions(detect = false, initial_prune = false, max_iter = 2, initial_fixed_positions = true, psf_refine = PSFRefineOptions(window = 3))
    R = fit_joint_multipass(imgs, F.frame; options = o, initial_catalog = ini)
    c = R.catalog; k = c.initial_row
    @test c.u == ini.u[k] && c.v == ini.v[k] && all(==(0), c.u_err)
    @test R.psfs[1].psfs[1].data != imgs[1].psf.psfs[1].data
    ir = [JointImage(im.data, im.weight, R.psfs[e], im.to_sky; band = im.band) for (e, im) in enumerate(imgs)]
    ini2 = (; u = c.u, v = c.v, flux_A = c.flux_A, flux_B = c.flux_B)
    c2 = fit_joint_multipass(ir, F.frame; options = JointLoopOptions(detect = false, initial_prune = false, max_iter = 1, initial_fixed_positions = true), initial_catalog = ini2).catalog
    # (the refit estimates its first background afresh, while the run's terminal background follows fluxes fitted
    # before the last refinement, so they agree to a small fraction of the errors: median 0.033σ at model_error 0.002,
    # 0.014σ at 0.02; with the unrefined PSF, 6.8σ)
    dz = [abs(c2.flux_A[i] - c.flux_A[j]) / c.flux_err_A[j] for (i, j) in enumerate(c2.initial_row) if isfinite(c.flux_err_A[j])]
    @test length(c2) == length(c) && maximum(dz) < 0.15 && median(dz) < 0.05
    # the background covariance with fixed positions: positions exact, position errors 0 (tested above), and on
    # isolated stars the flux barely differs from the conditional fit (flux and position are uncorrelated there)
    Fn = field()
    ini = table(Fn.θt)
    ob(bc) = JointLoopOptions(detect = false, initial_prune = false, max_iter = 2, initial_fixed_positions = true, background_covariance = bc)
    Rb = fit_joint_multipass(Fn.imgs, Fn.frame; options = ob(true), initial_catalog = ini); cb = Rb.catalog
    c0 = fit_joint_multipass(Fn.imgs, Fn.frame; options = ob(false), initial_catalog = ini).catalog
    @test cb.u == ini.u[cb.initial_row] && cb.initial_row == c0.initial_row
    # the correction ran for every source (it fails where the positions' information is missing) and changed the errors
    @test Rb.background_covariance.n_failed == 0 && cb.flux_err_A != c0.flux_err_A
    @test median(filter(isfinite, abs.(cb.flux_A .- c0.flux_A) ./ c0.flux_err_A)) < 0.3
end

@testset "PSF stars flagged in initial_catalog" begin
    # W6: a starting PSF 0.15 px too wide; the refinement takes its stars from the psf_star flags (every third source),
    # and the chain psf_stars.row -> catalog.initial_row -> the input's flag holds after drops before the flagged rows
    # (three sources outside every image at the top of the table) and pruning
    F = field(; psf = f -> gridded(f + 0.15)); Ft = field(; psf = gridded)
    imgs = [JointImage(Ft.imgs[e].data, im.weight, im.psf, im.to_sky; band = im.band) for (e, im) in enumerate(F.imgs)]
    t = table(Ft.θt); n = length(t.u)
    ini = (; u = vcat([-500.0, -400.0, -300.0], t.u), v = vcat(fill(-500.0, 3), t.v), flux_A = vcat(ones(3), t.flux_A), flux_B = vcat(ones(3), t.flux_B),
           psf_star = vcat(trues(3), [i % 3 == 0 for i in 1:n]))
    o(sel; kw...) = JointLoopOptions(; detect = false, max_iter = 2, psf_refine = PSFRefineOptions(window = 3, star_selection = sel), kw...)
    R = fit_joint_multipass(imgs, F.frame; options = o(:flagged; prune_snr_min = 70), initial_catalog = ini)
    c = R.catalog; ps = R.psf_stars
    @test all(==(:no_support), R.initial_dropped.reason[1:3]) && any(==(:pruned_snr), R.initial_dropped.reason)
    @test !isempty(ps) && all(ini.psf_star[c.initial_row[ps.row]])
    # every flagged source in the catalog that is bright enough constrains the PSF, and the PSF moves
    bright = findall(i -> ini.psf_star[c.initial_row[i]] && c.significance[i] > 40, eachindex(c.u))
    @test issubset(bright, ps.row)
    @test R.psfs[1].psfs[1].data != imgs[1].psf.psfs[1].data
    # :snr ignores the flags
    Rs = fit_joint_multipass(imgs, F.frame; options = o(:snr), initial_catalog = ini)
    @test !all(ini.psf_star[Rs.catalog.initial_row[Rs.psf_stars.row]])
    @test_throws "star_selection = :flagged needs a psf_star column in initial_catalog" fit_joint_multipass(imgs, F.frame; options = o(:flagged), initial_catalog = t)
    @test_throws "star_selection = :flagged needs an initial_catalog with a psf_star column" fit_joint_multipass(imgs, F.frame; options = o(:flagged; detect = true))
    @test_throws "psf_refine star_selection must be :snr or :flagged, got :all" fit_joint_multipass(imgs, F.frame; options = o(:all), initial_catalog = ini)
end

@testset "tiled and region fits reject a warm start" begin
    F = field()
    ini = table(F.θt)
    @test_throws "initial_catalog is not supported by fit_joint_tiled" fit_joint_tiled(F.imgs, F.frame; initial_catalog = ini)
    @test_throws "initial_catalog is not supported by fit_joint_region" fit_joint_region(F.imgs, nothing; initial_catalog = ini)
    @test_throws "detect = false is not supported by tiled fits" fit_joint_tiled(F.imgs, F.frame; options = JointLoopOptions(detect = false))
    @test_throws "detect = false is not supported by tiled fits" plan_tiles(F.imgs, F.frame; options = JointLoopOptions(detect = false))
end
