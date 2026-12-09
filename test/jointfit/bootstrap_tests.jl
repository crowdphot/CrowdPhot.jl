using CrowdPhot
using CrowdPhot.Joint
using CrowdPhot.PSF: CircularGaussianPRF, ImagePSF, GriddedPSFModel, evaluate, core_fwhm
using StableRNGs: StableRNG
using StructArrays: StructArray
using LinearAlgebra: dot
using Test

include("bootstrap_fixtures.jl")

# The truth and an ePSF compared on native-pixel offsets within the stamp, both normalized there: Σ|P - truth| / Σ truth.
function shape_error(p, truth, R)
    off = -R:0.25:R
    A = [evaluate(p, dy, dx) for dy in off, dx in off]; B = [evaluate(truth, dy, dx) for dy in off, dx in off]
    A ./= sum(A); B ./= sum(B)
    return sum(abs, A .- B) / sum(B)
end

"A synthetic catalog (one band `A`) of the given columns, for the star choice alone."
catalog(; u, v, flux, snr = fill(500.0, length(u)), sharpness = ones(length(u)), chisq = ones(length(u)), npix = fill(Int32(49), length(u)),
        compactness = ones(length(u))) =
    StructArray((; u, v, flux_A = flux, flux_err_A = flux ./ snr, npix_A = npix, chisq_A = chisq, sharpness, compactness_core = compactness))

@testset "star choice: the cuts" begin
    # S1, on maps from a run over an image window with a nonzero origin (the maps give parent pixels)
    F = boot_field(; origin = (5, -3))
    R1 = fit_joint_multipass(F.imgs, F.frame; options = JointLoopOptions(max_iter = 1))
    maps = R1.maps; im = F.imgs[1]
    # frame positions of array pixels (y, x) of image 1, through its sky map
    uv(y, x) = world_to_grid(F.frame, im.to_sky(y + im.origin[1], x + im.origin[2])...)
    R, Rp = 8, 9
    pts = [uv(30.0 + 14 * i, 30.0 + 14 * j) for i in 0:5 for j in 0:5]
    u = first.(pts); v = last.(pts); n = length(u)
    c = catalog(; u, v, flux = fill(1e5, n))
    sel = J.psf_star_candidates(c, F.imgs, maps, :A; R, Rp)
    @test sel.chosen == 1:n && sel.counts.chosen == n
    # positions are the image's array pixels: the first entry sits where the catalog put it in the array
    (e, y, x) = only(sel.entries[1]); @test e == 1 && isapprox(y, 30.0; atol = 1e-6) && isapprox(x, 30.0; atol = 1e-6)
    # S/N, edge (the padded cutout's exact floor/ceil bounds) and validity
    snr = fill(500.0, n); snr[2] = 50.0
    @test !(2 in J.psf_star_candidates(catalog(; u, v, flux = fill(1e5, n), snr), F.imgs, maps, :A; R, Rp).chosen)
    # snr_max leaves out the brighter stars (saturated ones, say), counted after the S/N cut
    snr[3] = 2000.0
    s2 = J.psf_star_candidates(catalog(; u, v, flux = fill(1e5, n), snr), F.imgs, maps, :A; R, Rp, snr_max = 1000)
    @test !(2 in s2.chosen) && !(3 in s2.chosen) && 4 in s2.chosen && s2.counts.snr == n - 2
    for (y0, keep) in ((Float64(Rp + 1), true), (Rp + 0.5, false))       # floor(y - Rp) must be >= 1
        p = uv(y0, 60.0); cc = catalog(; u = [p[1]], v = [p[2]], flux = [1e5])
        @test (1 in J.psf_star_candidates(cc, F.imgs, maps, :A; R, Rp).chosen) == keep
    end
    for bad in (NaN, Inf, 0.0)                                          # invalid data, an infinite weight, a zero weight
        imgs = [JointImage(copy(im.data), copy(im.weight), im.psf, im.to_sky; band = :A, origin = im.origin)]
        bad === NaN ? (imgs[1].data[30 + R, 30] = NaN) : (imgs[1].weight[30 + R, 30] = bad)
        @test !(1 in J.psf_star_candidates(c, imgs, maps, :A; R, Rp, max_masked = 0).chosen)
        @test 1 in J.psf_star_candidates(c, imgs, maps, :A; R, Rp).chosen        # the default, 0.25, keeps it
        # max_masked: one bad pixel of the box's (2R + 1)² = 289 is within 1%, not within 0.1%
        @test 1 in J.psf_star_candidates(c, imgs, maps, :A; R, Rp, max_masked = 0.01).chosen
        @test !(1 in J.psf_star_candidates(c, imgs, maps, :A; R, Rp, max_masked = 0.001).chosen)
    end
    @test_throws "max_masked must be in [0, 1)" J.psf_star_candidates(c, F.imgs, maps, :A; R, Rp, max_masked = 1)
    # isolation: a neighbor within R + 1.5 px brighter than 1/30 of the star removes it; a fainter one does not
    for (fn, removed) in ((1e5 / 10, true), (1e5 / 100, false))
        q = uv(30.0 + R, 30.0); cc = catalog(; u = vcat(u, q[1]), v = vcat(v, q[2]), flux = vcat(fill(1e5, n), fn))
        @test (1 in J.psf_star_candidates(cc, F.imgs, maps, :A; R, Rp).chosen) == !removed
    end
    # the locus cuts, each on its side only: sharpness and compactness reject low values, the reduced χ² high ones
    rng = StableRNG(3); mk(v0) = v0 .* (1 .+ 0.01 .* randn(rng, n))
    for (col, side) in ((:sharpness, :low), (:compactness, :low), (:chisq, :high))
        for dir in (-1, 1)
            vals = mk(ones(n)); vals[7] = 1 + 0.5dir
            kw = col === :sharpness ? (; sharpness = vals) : col === :compactness ? (; compactness = vals) : (; chisq = vals)
            s = J.psf_star_candidates(catalog(; u, v, flux = 1e5 .* exp.(range(-1, 1, n)), kw...), F.imgs, maps, :A; R, Rp)
            @test (7 in s.chosen) == ((side === :low) == (dir > 0))
        end
    end
    # finite-only windows: NaN neighbors fail their cut and do not move the others' medians (the same stars kept);
    # npix = 0 fails the chisq cut; a constant locus keeps its values and rejects a departure on the cut's side
    sh = mk(ones(n)); sh[7] = 0.5
    base = J.psf_star_candidates(catalog(; u, v, flux = 1e5 .* exp.(range(-1, 1, n)), sharpness = sh), F.imgs, maps, :A; R, Rp).chosen
    shn = copy(sh); shn[[2, 18, n]] .= NaN
    withnan = J.psf_star_candidates(catalog(; u, v, flux = 1e5 .* exp.(range(-1, 1, n)), sharpness = shn), F.imgs, maps, :A; R, Rp).chosen
    @test withnan == setdiff(base, [2, 18, n]) && !(7 in withnan)
    np = fill(Int32(49), n); np[5] = 0
    @test !(5 in J.psf_star_candidates(catalog(; u, v, flux = fill(1e5, n), npix = np), F.imgs, maps, :A; R, Rp).chosen)
    # the reduced χ² is not divided by the pixel count again: fewer pixels at the same chisq is no outlier (copilot's case)
    np[5] = 25
    @test 5 in J.psf_star_candidates(catalog(; u, v, flux = fill(1e5, n), npix = np), F.imgs, maps, :A; R, Rp).chosen
    const_sh = ones(n); const_sh[9] = 0.5; const_sh[10] = 1.5
    s = J.psf_star_candidates(catalog(; u, v, flux = fill(1e5, n), sharpness = const_sh), F.imgs, maps, :A; R, Rp)
    @test !(9 in s.chosen) && (10 in s.chosen) && length(s.chosen) == n - 1
    # fewer than 5 finite values in a window cannot judge: all four pass, counted
    s4 = J.psf_star_candidates(catalog(; u = u[1:4], v = v[1:4], flux = fill(1e5, 4), sharpness = [1.0, 1.0, 1.0, 0.1]), F.imgs, maps, :A; R, Rp)
    @test s4.chosen == 1:4 && s4.counts.unjudged.sharpness == 4
end

@testset "the mosaic and the held-out mask" begin
    # S2 (mask): a masked position's pixels within mask_rad are zero and masked whatever their values, in every tile
    F = boot_field()
    im = F.imgs[1]; sub = [Float64.(im.data) .- 20.0]
    entries = [(1, 30.2, 30.7), (1, 44.6, 31.1)]
    M0, b0, _, _ = J._psf_mosaic(F.imgs, sub, entries, 9; masked = [[(36.0, 31.0)]], mask_rad = 3)
    s2 = copy(sub[1]); s2[34:38, 29:33] .= 1e9
    M1, b1, ym, xm = J._psf_mosaic(F.imgs, [s2], entries, 9; masked = [[(36.0, 31.0)]], mask_rad = 3)
    @test M0 == M1 && b0 == b1 && any(b0)
    # each star at its place in its tile (side 2·9 + 3 = 21; two tiles side by side), the data copied there
    @test ym[1] ≈ 30.2 - floor(30.2 - 9) + 1 && xm[1] ≈ 30.7 - floor(30.7 - 9) + 1
    @test ym[2] ≈ 44.6 - floor(44.6 - 9) + 1 && xm[2] ≈ 21 + 31.1 - floor(31.1 - 9) + 1
    @test M0[round(Int, ym[1]), round(Int, xm[1])] == sub[1][30, 31]
    # the held-out score fits the circle the builds mask (radius r about the star), not the square about its rounded
    # center, whose corners can lie in a training star's cutout (copilot's case): a pixel there does not change it
    P = F.truth; img = [(; weight = ones(60, 60))]
    star = [1e4 * evaluate(P, i - 30.3, j - 30.6) for i in 1:60, j in 1:60]
    sc(d) = J._heldout_score(P, img, [d], [(1, 30.3, 30.6)]; r = 3)
    corner = copy(star); corner[33, 34] += 1e3          # (2.7, 3.4) px from the star: in the square, outside the circle
    inside = copy(star); inside[31, 31] += 1e3
    @test isfinite(sc(star)) && sc(corner) == sc(star) && sc(inside) != sc(star)
end

@testset "bootstrap_psf end to end" begin
    # S5: one image and two dithers, a winged PSF the median reference gets wrong, a narrow Gaussian start: the builder's
    # correction is in the result, which is closer to the truth than the reference; the report is consistent; reruns
    # are bit-identical. One 260 px image (about 18 cutouts per phase at oversampling 4; at 9 per phase the steps do not
    # settle) and two 160 px dithers (8 per phase; at 120 px, 5 per phase, one star more or less moved the unsmoothed
    # median enough that some seeds' builds did not recover)
    for (nimg, npix) in ((1, 260), (2, 160))
        os = 4
        F = boot_field(; nimg, npix)
        kw = (; size_fwhm = 4.0, oversampling = os, start_fwhm = 2.0, step_tol = 1e-3)
        r = bootstrap_psf(F.imgs, F.frame; kw...)
        rep = r.report
        @test r.psf isa ImagePSF && rep.R == 8 && rep.Rp == 8 + cld(4, os) && size(r.psf.data) == size(rep.reference.data)
        @test r.psf.data != rep.reference.data                                             # the builder's correction
        e_ref = shape_error(rep.reference, F.truth, rep.R); e_built = shape_error(r.psf, F.truth, rep.R)
        @test e_built < 0.5 * e_ref && e_built < 0.03
        @test rep.stars.refined == rep.stars.build && rep.stars.cutouts >= rep.stars.build && rep.stars.reserve == 0
        # the second detection pass (redetect, the default): the first pass's counts kept, the PSF stars' rows in its catalog
        @test rep.first_stars.chosen >= 2 && all(k -> 1 <= k <= length(rep.catalog.u), rep.psf_stars.row)
        @test rep.refine[1].steps_converged && last(rep.refine[1].steps).cg_converged           # stopped by step_tol
        @test isfinite(rep.chi2_fit) && 0.5 < rep.chi2_fit < 5
        @test bootstrap_psf(F.imgs, F.frame; kw...).psf.data == r.psf.data
    end
    # held-out stars (reserve_frac): drawn by the seed, flagged in the refinement (reserved, not fitting), and the direct
    # held-out score of the result no worse than the reference's
    F = boot_field(; nimg = 2)
    kw = (; size_fwhm = 4.0, oversampling = 4, start_fwhm = 2.0, step_tol = 1e-3, reserve_frac = 0.2)
    ra = bootstrap_psf(F.imgs, F.frame; kw...); rb = bootstrap_psf(F.imgs, F.frame; kw..., seed = 2)
    ps = ra.report.psf_stars
    @test ra.report.stars.reserve == round(Int, 0.2 * ra.report.stars.chosen) && any(ps.reserve) && !any(ps.fit .& ps.reserve) && any(ps.fit)
    @test Set(ps.row[ps.reserve]) != Set(rb.report.psf_stars.row[rb.report.psf_stars.reserve])
    @test ra.report.heldout.built <= ra.report.heldout.reference
end

@testset "bootstrap_psf with the band prior" begin
    # The band prior (band_limit, cycles per native px) reaches the builder: its objective term is on in every step, the
    # power above the band within the refinement window (the prior's reach) falls far below the unconstrained build's
    # (1/25 here; both below the median reference's), and the shape is still recovered
    F = boot_field(; npix = 260)
    kw = (; size_fwhm = 4.0, oversampling = 4, start_fwhm = 2.0, step_tol = 1e-3)
    r0 = bootstrap_psf(F.imgs, F.frame; kw...); rb = bootstrap_psf(F.imgs, F.frame; kw..., band_limit = 1.0)
    @test all(st -> st.objective.prior > 0, rb.report.refine[1].steps) && all(st -> st.objective.prior == 0, r0.report.refine[1].steps)
    function outband(p, kc)                 # the window's fraction of power above kc (unitary DFT, oversampling 4)
        c = (size(p.data, 1) + 1) ÷ 2; h = 4 * rb.report.R; V = p.data[c - h:c + h, c - h:c + h]
        n = size(V, 1); F1 = [cispi(-2 * (a - 1) * (b - 1) / n) for a in 1:n, b in 1:n]; Y = F1 * V * F1
        fr(a) = (a - 1 <= n ÷ 2 ? a - 1 : a - 1 - n) / n * 4
        return sqrt(sum(abs2, Y[[hypot(fr(a), fr(b)) > kc for a in 1:n, b in 1:n]]) / sum(abs2, Y))
    end
    @test outband(rb.psf, 1.0) < 0.1 * outband(r0.psf, 1.0) && outband(r0.psf, 1.0) < outband(rb.report.reference, 1.0)
    @test shape_error(rb.psf, F.truth, rb.report.R) < 0.03
    @test_throws "band_limit must be finite and > 0 or nothing" bootstrap_psf(F.imgs, F.frame; kw..., band_limit = 0)
end

@testset "bootstrap_psf recovers the wings" begin
    # Data rendered only to the stamp (R = 8), so the truth is the right answer within it. The median reference's wings
    # are far too low (its sky holds their light: -14.5% at 5 px, less than without the second detection pass, whose
    # background comes from a model rendered to R); each step refits the background with the last PSF, which recovers
    # them (with the background held, the refinement kept the missing light in it, even from the true PSF)
    F = boot_field(; npix = 260, rad = 8)          # 18 cutouts per phase: at 9 the steps' noise stays near step_tol
    # 15 steps, whatever step_tol: the faint outer wings are still converging when the steps first fall below it
    r = bootstrap_psf(F.imgs, F.frame; size_fwhm = 4.0, oversampling = 4, start_fwhm = 2.0, step_tol = nothing)
    ring(p, lo) = (off = -8:0.25:8; sum(evaluate(p, dy, dx) for dy in off, dx in off if lo <= hypot(dy, dx) < lo + 1))
    rel(p, lo) = ring(p, lo) / ring(F.truth, lo) - 1
    @test all(lo -> abs(rel(r.psf, lo)) < 0.02, 0:5) && abs(rel(r.psf, 6)) < 0.05
    @test rel(r.report.reference, 5) < -0.10
    @test length(r.report.refine[1].steps) == 15
end

@testset "bootstrap_psf with wings" begin
    # Data rendered to 12 px, an ePSF to R = 8; the wings, the truth itself (to 12 px), grafted beyond R: the result
    # reaches extent, its core is still the truth's shape, and beyond R it is the truth's wings matched to the core
    F = boot_field(; npix = 260)
    kw = (; size_fwhm = 4.0, oversampling = 4, start_fwhm = 2.0, step_tol = 1e-3)
    r = bootstrap_psf(F.imgs, F.frame; kw..., wings = F.truth, extent = 11)
    @test r.report.extent == 11 && r.report.R == 8 && size(r.psf.data) == (2 * (4 * 11 + 2) + 1, 2 * (4 * 11 + 2) + 1)
    @test shape_error(r.psf, F.truth, r.report.R) < 0.03
    # along the axes beyond R + 0.5 px, the wings alone (rings there also cross the square core's corners, its least
    # constrained samples): the truth's, on the core's flux scale (both normalized within R)
    off = -8:0.25:8; k(p) = sum(evaluate(p, dy, dx) for dy in off, dx in off)
    rel(dy, dx) = (evaluate(r.psf, dy, dx) / k(r.psf)) / (evaluate(F.truth, dy, dx) / k(F.truth)) - 1
    @test all(d -> maximum(abs, (rel(0, d), rel(0, -d), rel(d, 0), rel(-d, 0))) < 0.03, 9:0.5:11)
    # the built ePSF's wings rescaled, not grafted again: beyond the refined table (R = 8 and 2 samples) scaled by the change
    # in the light within R, the refined samples kept
    m = CrowdPhot.PSF.graft_psf(J._fitted_table(r.report.reference, 8), F.truth; radius = 8, extent = 11)
    b = ImagePSF(m.data .* [max(abs(i - 47), abs(j - 47)) <= 34 ? 1.1 : 1.0 for i in 1:93, j in 1:93]; origin = m.origin, oversampling = 4)
    q = J._rescale_wings(b, m, 8)
    @test q.data[47, 47 + 34] == b.data[47, 47 + 34] && q.data[47, 47 + 40] ≈ 1.1 * b.data[47, 47 + 40]
    # the reference keeps the core alone (cropped to R); without wings the result stops at R
    @test size(r.report.reference.data) == (2 * 4 * 8 + 5, 2 * 4 * 8 + 5)
    @test bootstrap_psf(F.imgs, F.frame; kw...).report.extent === nothing
    @test_throws "extent must reach past the ePSF's half-width R + 2 / oversampling = 8.5 px" bootstrap_psf(F.imgs, F.frame; kw..., wings = F.truth, extent = 8.2)
    w2 = ImagePSF(F.truth.data; oversampling = 2)
    @test_throws "the wings' oversampling (2, 2) differs from the core's (4, 4)" bootstrap_psf(F.imgs, F.frame; kw..., wings = w2, extent = 11)
end

@testset "bootstrap_psf: overrides, smoothing, small sets" begin
    F = boot_field()
    kw = (; size_fwhm = 4.0, oversampling = 4, start_fwhm = 2.0, step_tol = 1e-3)
    # S3: base options that would cap the boxes below R or skip and narrow the refinement are overridden: the render
    # boxes are the bootstrap's own (here fixed at R, every PSF star's stamp whole), not options.fit's
    base = JointLoopOptions(fit = JointFitOptions(model_rad = 2.0, model_rad_max = 4), psf_refine = PSFRefineOptions(passes = 2:2, snr_max = 30.0, max_stars = 1))
    rR = bootstrap_psf(F.imgs, F.frame; kw..., options = base, model_rad = 1e3)
    @test rR.report.stars.refined == rR.report.stars.build && all(s -> s.n_short == 0, rR.report.refine[1].steps)
    # the default, :auto: faint PSF stars' stamps may stop short of R, and every PSF star is still refined
    r = bootstrap_psf(F.imgs, F.frame; kw..., options = base)
    @test r.report.stars.refined == r.report.stars.build
    # refine_kw setting steps > 1 within a pass: every pass's records are kept (copilot's case)
    @test length(bootstrap_psf(F.imgs, F.frame; kw..., steps = 1, step_tol = nothing, refine_kw = (; steps = 2)).report.refine[1].steps) == 2
    # the result and its reference hold what was fitted: R and the cubic stencil's 2 samples beyond it (the median
    # builds' tables, Rp, reach a whole pixel beyond R), and a refinement of window R fits the whole table
    ref = r.report.reference
    @test size(ref.data, 1) == size(r.psf.data, 1) == 2 * r.report.R * 4 + 5 && 2 * r.report.Rp * 4 + 1 == 2 * r.report.R * 4 + 9
    imgs = [JointImage(im.data, im.weight, ref, im.to_sky; band = :A) for im in F.imgs]
    @test only(J._refine_setup(J.JointScene(imgs, F.frame), [ref], PSFRefineOptions(window = r.report.R), 3)).nw == size(ref.data, 1)
    # S4: the smoothing choice follows the half-split scores; fixed choices are honored; too few stars fall back
    s = r.report.smooth
    @test s.chosen && s.used == (s.scores.smoothed <= s.scores.unsmoothed)
    @test bootstrap_psf(F.imgs, F.frame; kw..., smooth = true).report.smooth == (; used = true, chosen = false, scores = nothing)
    # S2 (sizes): with three chosen stars and reserve_frac > 0, one is held out and two build; with two, none is held
    # out; with one, it throws naming the cut that removed the most
    # the S/N of the stars that pass the other cuts at these sizes (isolation does not depend on snr_min)
    # (the first detection pass's catalog: these sizes are set by its S/N, so the runs below have no second pass, whose
    # S/N, measured with the median ePSF, differs)
    R0 = fit_joint_multipass(F.imgs, F.frame; options = JointLoopOptions(max_iter = 1), columns = (:compactness_core,))
    c = R0.catalog; elig = J.psf_star_candidates(c, F.imgs, R0.maps, :A; R = 4, Rp = 8, snr_min = 0).chosen
    snr = sort((c.flux_A ./ c.flux_err_A)[elig]; rev = true)
    for (nkeep, nres) in ((3, 1), (2, 0))
        rs = bootstrap_psf(F.imgs, F.frame; kw..., oversampling = 1, size_fwhm = 2.0, smooth = false, reserve_frac = 0.2, snr_min = (snr[nkeep] + snr[nkeep + 1]) / 2,
                           redetect = false)
        @test rs.report.stars.chosen == nkeep && rs.report.stars.reserve == nres && rs.report.stars.build == nkeep - nres
    end
    @test_throws "found 1 PSF star(s), and needs 2; the snr cut removed the most" bootstrap_psf(F.imgs, F.frame; kw..., snr_min = (snr[1] + snr[2]) / 2)
end

@testset "bootstrap_psf with spatial nodes" begin
    # the grid spans the images' parent pixels; (1, n) is not a GriddedPSFModel grid
    ims = [JointImage(zeros(50, 60), ones(50, 60), winged_psf(), (y, x) -> (y, x); band = :A, origin = (10, 20)),
           JointImage(zeros(50, 60), ones(50, 60), winged_psf(), (y, x) -> (y, x); band = :A, origin = (30, 0))]
    @test J._node_grid(ims, (2, 2)) == ([11.0, 11.0, 80.0, 80.0], [1.0, 80.0, 1.0, 80.0])
    @test J._node_grid(ims, (1, 1)) == ([45.5], [40.5])
    @test_throws "nodes must be (1, 1) or at least 2 in each direction" J._node_grid(ims, (1, 3))
    # the held-out scorer's cutout model is the gridded model at the star's parent position, its node weights included
    g = GriddedPSFModel([winged_psf(; fwhm = f) for f in (1.9, 2.0, 2.1, 2.2)], [0.0, 0.0, 100.0, 100.0], [0.0, 100.0, 0.0, 100.0])
    m = J._stamp_model(g, ims[1], 21, 31, 25.3, 36.8, 50.0)
    full = CrowdPhot.ConstructionBase.setproperties(g, (y = 25.3 + 10, x = 36.8 + 20, flux = 50.0, bkg = 0.0))
    @test all(evaluate(m, a, b) ≈ evaluate(full, a + 20 + 10, b + 30 + 20) for a in 1:9, b in 1:9)
    # a truth whose FWHM varies across the field by 10%
    truth = GriddedPSFModel([winged_psf(; fwhm = f) for f in (1.95, 2.0, 2.1, 2.15)], [1.0, 1.0, 260.0, 260.0], [1.0, 260.0, 1.0, 260.0])
    F = boot_field(; npix = 260, truth)
    kw = (; size_fwhm = 4.0, oversampling = 4, start_fwhm = 2.0, step_tol = 1e-3, reserve_frac = 0.2)
    r0 = bootstrap_psf(F.imgs, F.frame; kw...)
    r1 = bootstrap_psf(F.imgs, F.frame; kw..., nodes = (1, 1))
    r2 = bootstrap_psf(F.imgs, F.frame; kw..., nodes = (2, 2), check_constant = true)
    @test r0.psf isa ImagePSF && r0.report.nodes === nothing
    # one node is the constant build
    @test r1.psf isa GriddedPSFModel && length(r1.psf.psfs) == 1 && r1.psf.psfs[1].data ≈ r0.psf.data
    # the 2 x 2 build follows the truth: its held-out χ² well below the constant build's, and its node widths rising
    # with the truth's
    @test r2.psf isa GriddedPSFModel && length(r2.psf.psfs) == 4
    @test r2.report.heldout.built < 0.5 * r0.report.heldout.built
    w = r2.report.core_fwhm
    @test w[4] > w[1] + 0.1 && w[3] > w[2]
    # each cutout's bilinear weights sum to one
    @test sum(r2.report.nodes.weighted_count) ≈ r2.report.stars.cutouts
    # check_constant scores a constant build on the same reserved stars (worse here: the truth varies); it is off for
    # a constant result and needs reserved stars
    h = r2.report.heldout
    @test isfinite(h.constant) && h.built < h.constant && r2.report.times.build_constant > 0
    # with the constant path's priors: the same score as the constant build's own (same median, catalog and reserve)
    @test h.constant ≈ r0.report.heldout.built
    @test r0.report.heldout.constant === nothing && r0.report.times.build_constant == 0
    @test_throws "check_constant compares the builds on the reserved stars" bootstrap_psf(F.imgs, F.frame; kw..., reserve_frac = 0.0, nodes = (2, 2), check_constant = true)
    # nodes at an odd oversampling cannot hold the nodes' cores (:equal_split needs an even one): a warning
    @test_logs (:warn, r"nodes at an odd oversampling \(3\) uses the :phase_sums gauge") match_mode = :any bootstrap_psf(F.imgs, F.frame; kw..., oversampling = 3, nodes = (2, 2))
end

@testset "bootstrap_psf: the images' maps" begin
    F = boot_field(; nimg = 3)
    kw = (; size_fwhm = 4.0, oversampling = 4, start_fwhm = 2.0, step_tol = 1e-3)
    o = bootstrap_psf(F.imgs, F.frame; kw...).report.image_offsets
    @test length(o) == 3 && all(x -> x.n >= 6, o) && all(x -> hypot(x.dy.rms, x.dx.rms) < 0.005, o)
    # image 2's map moved by (0.05, -0.04) of its px while its data keep the true positions. The steps are in each
    # image's own px, and the fixture's images are rotated (boot_field's angles), so they are compared in the frame:
    # image 2's view minus image 1's is the whole error, whatever share of it the shared position takes
    moved = [e == 2 ? JointImage(im.data, im.weight, im.psf, (y, x) -> im.to_sky(y + 0.05, x - 0.04); band = im.band) : im for (e, im) in enumerate(F.imgs)]
    rm = @test_logs (:warn, r"the images' maps disagree") match_mode = :any bootstrap_psf(moved, F.frame; kw...)
    rot(a) = [cosd(a) -sind(a); sind(a) cosd(a)]; ang = (0.0, 31.0)
    diff(os) = rot(ang[2]) * [os[2].dy.center, os[2].dx.center] - rot(ang[1]) * [os[1].dy.center, os[1].dx.center]
    injected = rot(ang[2]) * [0.05, -0.04]
    # with the true PSF frozen the steps measure the error (within the linearization); the build absorbs part of it into
    # the ePSF, so its report understates it, in the right direction (it reports about half here, 0.47-0.57 over the
    # fixture's seeds: the share depends on the median start)
    c = rm.report.catalog; rows = unique(rm.report.psf_stars.row)
    imgs_t = [JointImage(im.data, im.weight, F.truth, im.to_sky; band = im.band) for im in moved]
    o1 = JointLoopOptions(detect = false, max_iter = 1, initial_prune = false, fit = JointFitOptions(fit_rad = 3, model_rad = 8.0, model_rad_max = 8))
    Rt = fit_joint_multipass(imgs_t, F.frame; options = o1, initial_catalog = (; c.u, c.v, c.flux_A), columns = (:position_steps,))
    k = Dict(r => i for (i, r) in enumerate(Rt.catalog.initial_row))
    ot = J._image_offsets(Rt.forced, Set(Rt.catalog.source_id[k[r]] for r in rows if haskey(k, r)), imgs_t)
    @test isapprox(diff(ot), injected; atol = 0.008)
    db = diff(rm.report.image_offsets)
    @test 0.4 < hypot(db...) / hypot(injected...) < 1.05 && dot(db, injected) / (hypot(db...) * hypot(injected...)) > 0.95
    # one image has no shared positions to disagree with
    @test bootstrap_psf(F.imgs[1:1], F.frame; kw...).report.image_offsets === nothing
    # stars on one line cannot determine a gradient across it: the offset alone, not an error; an infinite error is
    # left out
    n = 8; line = StructArray((; source_id = Int32.(1:n), image = fill(Int32(1), n), y = fill(50.0f0, n), x = Float32.(10:10:80),
                              dy = fill(0.02f0, n), dx = fill(-0.01f0, n), dy_err = [fill(0.005f0, n - 1); Inf32], dx_err = fill(0.005f0, n)))
    ol = only(J._image_offsets(line, Set(Int32.(1:n)), [(; origin = (0, 0), data = zeros(100, 100))]))
    close(a, b) = isapprox(a, b; rtol = 1e-6)          # (the table's Float32 values)
    @test ol.n == n - 1 && close(ol.dy.center, 0.02) && close(ol.dx.center, -0.01) && close(ol.dy.rms, 0.02) && close(ol.dy.noise, 0.005 / sqrt(n - 1))
end

@testset "bootstrap_psf: validation" begin
    # S6
    F = boot_field()
    @test_throws UndefKeywordError bootstrap_psf(F.imgs, F.frame; oversampling = 4)
    @test_throws UndefKeywordError bootstrap_psf(F.imgs, F.frame; size_fwhm = 4.0)
    @test_throws "stamp half-width of 2 px, below fit_rad = 3 px" bootstrap_psf(F.imgs, F.frame; size_fwhm = 1.0, oversampling = 4, start_fwhm = 2.0)
    @test_throws "size_fwhm must be finite and > 0" bootstrap_psf(F.imgs, F.frame; size_fwhm = -1.0, oversampling = 4)
    @test_throws "reserve_frac must be in [0, 1)" bootstrap_psf(F.imgs, F.frame; size_fwhm = 4.0, oversampling = 4, reserve_frac = 1.0)
    @test_throws "smooth must be :auto, true or false" bootstrap_psf(F.imgs, F.frame; size_fwhm = 4.0, oversampling = 4, smooth = :yes)
    @test_throws "model_rad must be :auto or a finite positive number" bootstrap_psf(F.imgs, F.frame; size_fwhm = 4.0, oversampling = 4, model_rad = :fixed)
    @test_throws "model_rad must be :auto or a finite positive number" bootstrap_psf(F.imgs, F.frame; size_fwhm = 4.0, oversampling = 4, model_rad = 0)
    @test_throws "model_rad_nsigma must be finite and > 0" bootstrap_psf(F.imgs, F.frame; size_fwhm = 4.0, oversampling = 4, model_rad_nsigma = 0)
    mixed = [F.imgs[1], JointImage(F.imgs[1].data, F.imgs[1].weight, F.imgs[1].psf, F.imgs[1].to_sky; band = :B)]
    @test_throws "builds one ePSF from images of one band" bootstrap_psf(mixed, F.frame; size_fwhm = 4.0, oversampling = 4)
    # a gridded start with several nodes is built into one constant ePSF, with a warning
    g = GriddedPSFModel([winged_psf() for _ in 1:4], [0.0, 0.0, 120.0, 120.0], [0.0, 120.0, 0.0, 120.0])
    Fg = boot_field(; start = g)
    @test_logs (:warn, r"the start's 4 nodes \(its spatial variation\) are not kept") match_mode = :any bootstrap_psf(Fg.imgs, Fg.frame; size_fwhm = 4.0, oversampling = 4, step_tol = 1e-3)
end
