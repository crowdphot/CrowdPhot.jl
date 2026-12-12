import CrowdPhot
using CrowdPhot.Roman: crds_gridded_epsf, crds_extended_epsf, crds_epsf_orientation, is_crds_epsf, load_image, load_metadata, load_l2, load_area, DQ_FLAGS, dq_mask_value,
    parse_dq_mask, bad_pixel_mask, jansky_per_flux_unit, uniform_delta
using CrowdPhot.PSF: GriddedPSFModel, ImagePSF, pixel_response_kernel
using ASDF
using Dates: Dates, DateTime
import GWCS
using OrderedCollections: OrderedDict
using StableRNGs: StableRNG
using Test

# No synthetic fixture here touches the real (170 MB) Roman CRDS reference
# file; everything is built as tiny in-memory ASDF trees written to a
# temporary directory.

# Build a minimal synthetic Roman CRDS ePSF-like ASDF tree.
#
# `data` must already be in the materialized Julia axis order
# `(x, y, grid_index, spectral_type, defocus)` (i.e. what
# `crds_gridded_epsf` expects to read back after round-tripping
# through ASDF) -- this helper reverses `size(data)` to produce the
# ASDF/Python-order `shape` field `NDArray` expects, exactly mirroring how
# the real files are laid out.
function _write_synthetic_epsf(dir, data::Array{Float32, 5}; pixel_x, pixel_y,
                               spectral_type = ["A0V", "G2V"], defocus = [0], oversample = 2, name = "synthetic_epsf.asdf",
                               extended::Union{Nothing, Matrix{Float32}} = nothing, extended_key = "extended_psf", description = nothing)
    lbh = ASDF.LazyBlockHeaders()
    nd = ASDF.NDArray(lbh, nothing, data, reverse(collect(size(data))), "float32", nothing)
    # tagged as CRDS tags its ePSF files
    tree = OrderedDict("roman" => ASDF.TaggedMapping("asdf://stsci.edu/datamodels/roman/tags/reference_files/epsf-1.0.0", OrderedDict(
        "meta" => OrderedDict(
            "pixel_x" => pixel_x, "pixel_y" => pixel_y,
            "oversample" => oversample, "spectral_type" => spectral_type,
            "defocus" => defocus,
        ),
        "psf" => nd,
    )))
    description === nothing || (tree["roman"]["meta"]["description"] = description)
    # the single extended stamp, in Julia (x, y) order like `data`
    extended === nothing || (tree["roman"][extended_key] = ASDF.NDArray(lbh, nothing, extended, reverse(collect(size(extended))), "float32", nothing))
    path = joinpath(dir, name)
    ASDF.save(path, tree)
    return path
end

@testset "crds_gridded_epsf" begin
    @testset "transpose correctness, grid pass-through, defocus/spectral_type selection" begin
        # 2x2 grid, 2 spectral types, 1 defocus value. Each node's stamp has
        # a single asymmetric "marker" pixel at a distinct, non-central
        # (x, y) location -- a symmetric test stamp could pass even with a
        # transposed axis order, so this specifically catches that bug.
        nx, ny, ngrid, nspec, ndef = 7, 5, 4, 2, 1
        data = fill(0.001f0, nx, ny, ngrid, nspec, ndef) # near-zero background
        marker_xy = [(2, 4), (6, 1), (1, 1), (5, 3)] # distinct (x, y) per node
        for (i, (mx, my)) in enumerate(marker_xy)
            data[mx, my, i, 1, 1] = 100f0 # spectral_type = "A0V"
            data[mx, my, i, 2, 1] = 200f0 # spectral_type = "G2V"
        end
        pixel_x = [0.0, 10.0, 0.0, 10.0]
        pixel_y = [0.0, 0.0, 20.0, 20.0]

        mktempdir() do dir
            path = _write_synthetic_epsf(dir, data; pixel_x, pixel_y)

            model = crds_gridded_epsf(path; extended = false, defocus = 0, spectral_type = "G2V")
            @test model isa GriddedPSFModel
            # node positions: the file's 0-based full-detector pixels, as L2 1-based pixels (less 3)
            @test model.ygrid == [-3.0, 17.0]
            @test model.xgrid == [-3.0, 7.0]
            @test length(model.psfs) == 4

            for (i, (mx, my)) in enumerate(marker_xy)
                stamp = model.psfs[i].data # already transposed to (y, x) convention
                @test size(stamp) == (ny, nx)
                # Marker values (100/200) are far above oversample^2/2 = 2
                # (oversample defaults to 2 in `_write_synthetic_epsf`), so
                # this fixture is classified "new format" and used
                # unchanged (no pixel-response convolution) -- the argmax
                # location is exact, and lands at (my, mx), not (mx, my).
                @test Tuple(argmax(stamp)) == (my, mx)
            end

            # Selecting the other spectral_type picks a different (scaled) marker value.
            model_a0v = crds_gridded_epsf(path; extended = false, defocus = 0, spectral_type = "A0V")
            @test maximum(model_a0v.psfs[1].data) < maximum(model.psfs[1].data)
        end
    end

    @testset "error handling" begin
        nx, ny, ngrid, nspec, ndef = 5, 5, 1, 1, 1
        data = fill(0.001f0, nx, ny, ngrid, nspec, ndef)
        data[3, 3, 1, 1, 1] = 1.0f0

        mktempdir() do dir
            path = _write_synthetic_epsf(dir, data; pixel_x = [0.0], pixel_y = [0.0],
                spectral_type = ["G2V"], defocus = [0])

            @test_throws "psf_subtype must be" crds_gridded_epsf(path; psf_subtype = "extended_psf")
            @test_throws "defocus=99 not found" crds_gridded_epsf(path; defocus = 99)
            @test_throws "spectral_type=\"Z9Z\" not found" crds_gridded_epsf(path; spectral_type = "Z9Z")

            # Missing top-level "roman" key.
            bad_tree = OrderedDict("not_roman" => OrderedDict())
            bad_path = joinpath(dir, "bad.asdf")
            ASDF.save(bad_path, bad_tree)
            @test_throws "does not contain a top-level \"roman\" key" crds_gridded_epsf(bad_path)

            # detected by the `roman` node's tag: not an untagged tree, a file of no `roman` node, or a missing file
            @test is_crds_epsf(path)
            untagged = joinpath(dir, "untagged.asdf")
            ASDF.save(untagged, OrderedDict("roman" => OrderedDict("meta" => OrderedDict("oversample" => 2))))
            @test !is_crds_epsf(untagged) && !is_crds_epsf(bad_path) && !is_crds_epsf(joinpath(dir, "missing.asdf"))
        end
    end

    @testset "normalize/origin/oversample plumbing" begin
        nx, ny, ngrid, nspec, ndef = 5, 5, 1, 1, 1
        data = fill(0.001f0, nx, ny, ngrid, nspec, ndef)
        data[3, 3, 1, 1, 1] = 1.0f0

        mktempdir() do dir
            path = _write_synthetic_epsf(dir, data; pixel_x = [7.0], pixel_y = [3.0],
                spectral_type = ["G2V"], defocus = [0], oversample = 3)

            model = crds_gridded_epsf(path; extended = false)
            node = model.psfs[1]
            @test node.oversampling == (3, 3) # read from meta.oversample, not a keyword
            @test node.origin == (y = 3.0, x = 3.0) # default origin: geometric center of a 5x5 stamp
            @test model.ygrid == [0.0]
            @test model.xgrid == [4.0]

            model_origin = crds_gridded_epsf(path; extended = false, origin = (y = 1.0, x = 1.0))
            @test model_origin.psfs[1].origin == (y = 1.0, x = 1.0)

            # `normalize = false` (default) preserves the (post pixel-response-
            # convolution) native flux scale; `normalize = true` forces
            # sum(data) == oversampling^2.
            model_norm = crds_gridded_epsf(path; extended = false, normalize = true)
            @test sum(model_norm.psfs[1].data) ≈ 9.0 # oversample^2 = 3^2
            @test !(sum(model.psfs[1].data) ≈ 9.0)
        end
    end

    @testset "node positions: full-detector 0-based pixels to L2 1-based" begin
        # CRDS files place a 3x3 grid on the first, central and last science pixels of the 4096-pixel detector,
        # 0-based (roman_wfi_epsf_0186.asdf's meta.description): those are the L2 image's pixels 1, 2044.5 and 4088.
        p = [4.0, 2047.5, 4091.0]
        data = fill(0.001f0, 5, 5, 9, 1, 1)
        mktempdir() do dir
            path = _write_synthetic_epsf(dir, data; pixel_x = repeat(p, 3), pixel_y = repeat(p; inner = 3),
                spectral_type = ["G2V"], defocus = [0])
            model = crds_gridded_epsf(path; extended = false)
            @test model.xgrid == [1.0, 2044.5, 4088.0]
            @test model.ygrid == [1.0, 2044.5, 4088.0]
        end
    end

    @testset "pixel-response convolution: old vs. new format" begin
        # "Old format": raw per-node stamps sum to ~1 (median across nodes
        # < oversample^2 / 2). Must be convolved with the pixel-response
        # kernel and scaled by oversample^2 before use.
        oversample = 4
        # The stamp must be wide enough for the full kernel support to fit
        # around the central sample, or the `:zero` border drops flux and the
        # flux-conservation check below fails for reasons that have nothing to
        # do with the loader. The :exact kernel has half-width 4 * oversample.
        nx, ny = 41, 41
        cen = (nx + 1) ÷ 2
        old_stamp = zeros(Float32, nx, ny)
        old_stamp[cen, cen] = 1.0f0 # sums to ~1

        # "New format": stamps already pixel-integrated, summing to
        # ~oversample^2. Must be used unchanged (no convolution, no extra
        # scaling).
        new_stamp = zeros(Float32, nx, ny)
        new_stamp[cen, cen] = Float32(oversample^2) # sums to oversample^2

        data_old = reshape(old_stamp, nx, ny, 1, 1, 1)
        data_new = reshape(new_stamp, nx, ny, 1, 1, 1)

        mktempdir() do dir
            path_old = _write_synthetic_epsf(dir, data_old; pixel_x = [0.0], pixel_y = [0.0],
                spectral_type = ["G2V"], defocus = [0], oversample, name = "old_format.asdf")
            model_old = crds_gridded_epsf(path_old; extended = false)
            kernel = Float32.(pixel_response_kernel(oversample))
            expected_old = Float32(oversample^2) .* CrowdPhot.correlate(
                permutedims(old_stamp), kernel, :zero,
            )
            @test model_old.psfs[1].data ≈ expected_old
            @test sum(model_old.psfs[1].data) ≈ oversample^2 # convolution preserves total flux, then scaled

            # `pixel_integration` selects the quadrature; :box reproduces
            # romancal's Box2DKernel convolution.
            model_box = crds_gridded_epsf(path_old; extended = false, pixel_integration = :box)
            expected_box = Float32(oversample^2) .* CrowdPhot.correlate(
                permutedims(old_stamp), Float32.(pixel_response_kernel(oversample; type = :box)), :zero,
            )
            @test model_box.psfs[1].data ≈ expected_box
            @test !(model_box.psfs[1].data ≈ model_old.psfs[1].data)

            path_new = _write_synthetic_epsf(dir, data_new; pixel_x = [0.0], pixel_y = [0.0],
                spectral_type = ["G2V"], defocus = [0], oversample, name = "new_format.asdf")
            model_new = crds_gridded_epsf(path_new; extended = false, defocus = 0)
            @test model_new.psfs[1].data == permutedims(new_stamp) # used unchanged, no extra scaling
        end
    end

    @testset "the extended PSF grafted on (extended = true, the default)" begin
        # a profile with a halo; the nodes (to 14 px) hold it to 12 px and taper beyond, as the empirical files do; the
        # extended stamp (to 40 px) is the same profile three times as bright; oversampling 2, (x, y) order as stored
        os = 2
        prof(dy, dx) = (r = hypot(dy, dx); exp(-r^2 / 2) + 1e-3 / (1 + r^2))
        taper(r) = r <= 12.5 ? 1.0 : clamp((20.5 - r) / 8, 0, 1)            # the nodes' taper, beyond the join
        stamp(h, f) = Float32[f((i - h - 1) / os, (j - h - 1) / os) for j in 1:(2h + 1), i in 1:(2h + 1)]   # [x, y]
        levels = (4.0, 4.4, 3.6, 4.2)
        nodes = stack([stamp(28, (dy, dx) -> a * prof(dy, dx) * taper(hypot(dy, dx))) for a in levels])   # 2 x 2 new-format nodes
        data = reshape(nodes, size(nodes, 1), size(nodes, 2), 4, 1, 1)
        px, py = [4.0, 4091.0, 4.0, 4091.0], [4.0, 4.0, 4091.0, 4091.0]
        ext = stamp(80, (dy, dx) -> 12 * prof(dy, dx))
        mktempdir() do dir
            path = _write_synthetic_epsf(dir, data; pixel_x = px, pixel_y = py, spectral_type = ["G2V"],
                                         oversample = os, extended = ext)
            m = crds_gridded_epsf(path; extent = 30, extended_orientation = :stored)   # a symmetric profile: no orientation to find
            for (k, a) in enumerate(levels)
                p = m.psfs[k]; c = Int(p.origin.y)
                @test size(p.data) == (2 * (os * 30 + 2) + 1, 2 * (os * 30 + 2) + 1)
                # within 7.5 px the node as stored; beyond 12.5 px the extended stamp on its flux scale (light within
                # 12 px): the profile at the node's level
                @test p.data[c, c + 2 * 7] == stamp(28, (dy, dx) -> a * prof(dy, dx))[29, 29 + 2 * 7]
                @test p.data[c + 2 * 25, c] ≈ a * prof(25, 0) rtol = 1e-5
            end
            @test m.xgrid == [1.0, 4088.0] && m.ygrid == [1.0, 4088.0]
            # the extended PSF alone, in (y, x) order and centered on its center sample
            w = crds_extended_epsf(path; extended_orientation = :stored)
            @test size(w.data) == (161, 161) && w.origin == (y = 81.0, x = 81.0) && w.oversampling == (os, os)
            @test w.data[81 + 2 * 25, 81] ≈ 12 * prof(25, 0) rtol = 1e-6
            @test_throws "psf_subtype must be" crds_extended_epsf(path; psf_subtype = "x")
            # extended = false: the nodes as stored
            @test size(crds_gridded_epsf(path; extended = false).psfs[1].data) == (57, 57)
            @test_throws "has no \"extended_psf\"; pass extended = false" crds_gridded_epsf(_write_synthetic_epsf(dir, data;
                pixel_x = px, pixel_y = py, spectral_type = ["G2V"], oversample = os, name = "none.asdf"))
            # an old-format file (stamps summing to ~1, the optical PSF): its nodes reach 14 px and are kept whole up
            # to their reach; beyond it, the extended stamp, convolved with the pixel response as they are, continues them
            old = _write_synthetic_epsf(dir, data ./ sum(nodes[:, :, 1]); pixel_x = px, pixel_y = py,
                                        spectral_type = ["G2V"], oversample = os, name = "old.asdf", extended = ext ./ sum(ext))
            @test size(crds_gridded_epsf(old; extent = 10, extended_orientation = :stored).psfs[1].data) == (57, 57)        # within the nodes' reach: unchanged
            mo = crds_gridded_epsf(old; extent = 30, extended_orientation = :stored)
            @test size(mo.psfs[1].data) == (2 * (os * 30 + 2) + 1, 2 * (os * 30 + 2) + 1)
            mo0 = crds_gridded_epsf(old; extended = false); c0 = Int(mo0.psfs[1].origin.y); c = Int(mo.psfs[1].origin.y)
            @test mo.psfs[1].data[c - 2 * 13:c + 2 * 13, c - 2 * 13:c + 2 * 13] == mo0.psfs[1].data[c0 - 2 * 13:c0 + 2 * 13, c0 - 2 * 13:c0 + 2 * 13]
        end
    end

    @testset "orientation: STPSF before 2.3.1 rotated by 180 degrees (crds_epsf_orientation)" begin
        # an asymmetric profile (a lopsided core, as a field-dependent aberration gives) whose orientation can be told
        os = 2
        prof(dy, dx) = (r = hypot(dy, dx); exp(-r^2 / 2) * (1 + 0.9 * dx / (1 + r)) + 1e-3 / (1 + r^2))
        stamp(h, f) = Float32[f((i - h - 1) / os, (j - h - 1) / os) for j in 1:(2h + 1), i in 1:(2h + 1)]   # [x, y]
        rot(f) = (dy, dx) -> f(-dy, -dx)
        px, py = [4.0, 4091.0, 4.0, 4091.0], [4.0, 4.0, 4091.0, 4091.0]
        node = stamp(28, (dy, dx) -> 4 * prof(dy, dx))
        data = reshape(stack(fill(node, 4)), size(node)..., 4, 1, 1)
        emp = "Roman WFI empirical, effective PSF (ePSF) library computed using in-flight data."
        mktempdir() do dir
            w(name, ext; kw...) = _write_synthetic_epsf(dir, data; pixel_x = px, pixel_y = py, spectral_type = ["G2V"], oversample = os,
                                                        name, extended = stamp(80, ext), kw...)
            # empirical nodes, an extended PSF stored rotated (as the current files'): found by comparison, and rotated back
            p1 = w("emp_rot.asdf", rot((dy, dx) -> 12 * prof(dy, dx)); description = emp)
            o = crds_epsf_orientation(p1)
            @test o.nodes === :stored && o.extended === :rotated && occursin("comparison", o.reason)
            e = crds_extended_epsf(p1); c = Int(e.origin.y)
            @test e.data[c, c + 2] ≈ 12 * prof(0, 1) && e.data[c, c - 2] ≈ 12 * prof(0, -1)       # +x brighter, as the nodes
            m = crds_gridded_epsf(p1; extent = 30); q = m.psfs[1]; cq = Int(q.origin.y)
            @test isapprox(q.data[cq, cq + 2 * 20], 4 * prof(0, 20); rtol = 1e-4) && isapprox(q.data[cq, cq - 2 * 20], 4 * prof(0, -20); rtol = 1e-4)
            # stored the right way (as corrected references would be): kept
            p2 = w("emp_ok.asdf", (dy, dx) -> 12 * prof(dy, dx); description = emp)
            @test crds_epsf_orientation(p2).extended === :stored
            # an old STPSF file of version 2.0.0: nodes and extended PSF both rotated, by its version, and consistent
            old = "Simulated point spread functions (PSFs) made using stpsf version 2.0.0. Convolved with IPC to make them more like empirical PSFs."
            p3 = w("old.asdf", (dy, dx) -> 12 * prof(dy, dx); description = old)
            o3 = crds_epsf_orientation(p3)
            @test o3.nodes === :rotated && o3.extended === :rotated && occursin("STPSF 2.0.0", o3.reason)
            g3 = crds_gridded_epsf(p3; extended = false); c3 = Int(g3.psfs[1].origin.y)
            @test g3.psfs[1].data[c3, c3 - 2] ≈ 4 * prof(0, 1)                                     # the node turned half way
            # a version at or after the fix: as stored
            p4 = w("new_stpsf.asdf", (dy, dx) -> 12 * prof(dy, dx); description = "PSFs made using stpsf version 2.3.1.")
            @test crds_epsf_orientation(p4) |> o -> (o.nodes, o.extended) == (:stored, :stored)
            # a stated version the comparison contradicts: warned
            p5 = w("contra.asdf", rot((dy, dx) -> 12 * prof(dy, dx)); description = "PSFs made using stpsf version 2.3.1.")
            @test_logs (:warn, r"comparison with the nodes says rotated") crds_epsf_orientation(p5)
            # overrides, and a profile with no orientation to find (symmetric): an error naming the override
            @test crds_epsf_orientation(p1; extended_orientation = :stored).extended === :stored
            @test crds_epsf_orientation(p1; node_orientation = :rotated).nodes === :rotated
            psym = w("sym.asdf", (dy, dx) -> 12 * exp(-hypot(dy, dx)^2 / 2); description = emp)
            @test_throws "pass extended_orientation = :stored or :rotated" crds_epsf_orientation(psym)
            @test_throws "extended_orientation must be :auto, :stored or :rotated" crds_epsf_orientation(p1; extended_orientation = :flip)
            # a version stated for the extended PSF alone (copilot's case): empirical nodes kept, the extended PSF by its version
            p6 = w("ext_version.asdf", rot((dy, dx) -> 12 * prof(dy, dx));
                   description = "Roman WFI empirical ePSF library computed from data. The extended PSF was made using stpsf version 2.0.0.")
            o6 = @test_logs crds_epsf_orientation(p6)
            @test o6.nodes === :stored && o6.extended === :rotated && occursin("extended PSF made with STPSF 2.0.0", o6.reason)
            # one slice decides for the file: a symmetric second spectral type read, the asymmetric default one decides
            sym = stamp(28, (dy, dx) -> 4 * exp(-hypot(dy, dx)^2 / 2))
            data2 = reshape(stack([fill(sym, 4); fill(node, 4)]), size(node)..., 4, 2, 1)       # (x, y, node, [A0V, G2V], defocus)
            p7 = _write_synthetic_epsf(dir, data2; pixel_x = px, pixel_y = py, spectral_type = ["A0V", "G2V"], oversample = os,
                                       name = "two_slices.asdf", extended = stamp(80, rot((dy, dx) -> 12 * prof(dy, dx))), description = emp)
            m7 = crds_gridded_epsf(p7; spectral_type = "A0V", extent = 30)                     # no error: G2V decides, rotated
            @test all(a.data == b.data for (a, b) in zip(m7.psfs, crds_gridded_epsf(p7; spectral_type = "A0V", extent = 30, extended_orientation = :rotated).psfs))
            # the in-focus slice decides, wherever it is listed: here defocus 1 first (symmetric, undecidable), then 0
            data3 = reshape(stack([fill(sym, 4); fill(node, 4)]), size(node)..., 4, 1, 2)       # (x, y, node, G2V, [1, 0])
            p8 = _write_synthetic_epsf(dir, data3; pixel_x = px, pixel_y = py, spectral_type = ["G2V"], defocus = [1, 0], oversample = os,
                                       name = "defocus_first.asdf", extended = stamp(80, rot((dy, dx) -> 12 * prof(dy, dx))), description = emp)
            @test crds_epsf_orientation(p8).extended === :rotated
            @test crds_gridded_epsf(p8; defocus = 1, extended = false).psfs[1].data == permutedims(sym)     # the slice read, as stored
            # a given origin moves with a rotated node
            g = crds_gridded_epsf(p3; extended = false, origin = (y = 20.0, x = 25.0))
            @test g.psfs[1].origin == (y = 57 + 1 - 20.0, x = 57 + 1 - 25.0)
        end
    end

    @testset "pixel_response_kernel type=:box matches astropy Box2DKernel" begin
        # Hardcoded from astropy.convolution.Box2DKernel(width=n).array.
        # n=3 (odd) is a naive uniform 3x3 box; n=4 (even) is a tapered 5x5
        # kernel, not a naive 4x4 box.
        k3 = pixel_response_kernel(3; type = :box)
        @test k3 ≈ fill(1 / 9, 3, 3)

        k4 = pixel_response_kernel(4; type = :box)
        @test size(k4) == (5, 5)
        marginal4 = [0.125, 0.25, 0.25, 0.25, 0.125]
        @test k4 ≈ marginal4 * marginal4'
        @test sum(k4) ≈ 1.0
    end

    @testset "pixel_response_kernel type=:exact implements sinc(n f)" begin
        for n in (2, 3, 4, 8)
            k = pixel_response_kernel(n) # :exact is the default
            @test size(k) == (8n + 1, 8n + 1)
            @test sum(k) ≈ 1.0
            @test k ≈ k' # separable and symmetric
            @test k ≈ reverse(k; dims = 1)

            # The 1D marginal's DTFT must be the transfer function of a box of
            # width n, sinc(n f). The Hann window costs accuracy only in the
            # last few percent of the band, so test the interior tightly and
            # the band edge loosely.
            w = k[:, (8n + 1) ÷ 2 + 1]
            w = w ./ sum(w)
            j = -(4n):(4n)
            dtft(f) = sum(w .* cospi.(2 * f .* j))
            @test dtft(0) ≈ 1 atol = 1e-12 # unit gain at DC: preserves total flux
            for f in range(-0.45, 0.45; length = 101)
                @test dtft(f) ≈ sinc(n * f) atol = 0.015
            end
            for f in range(-0.5, 0.5; length = 11)
                @test dtft(f) ≈ sinc(n * f) atol = 0.08
            end
        end
    end

    @testset "pixel_response_kernel edge cases" begin
        # n == 1: nothing to integrate over, identity for either type.
        @test pixel_response_kernel(1) == fill(1.0, 1, 1)
        @test pixel_response_kernel(1; type = :box) == fill(1.0, 1, 1)

        @test_throws "type must be :exact or :box" pixel_response_kernel(4; type = :sinc)
        @test_throws "must be positive" pixel_response_kernel(0)

        # :box is broader than :exact by an extra box of one oversampled
        # sample. Correlating a delta function with either kernel returns the
        # kernel itself, so comparing their peaks compares the quadratures.
        n = 4
        kb = pixel_response_kernel(n; type = :box)
        ke = pixel_response_kernel(n; type = :exact)
        @test maximum(kb) < maximum(ke)
    end
end

@testset "data quality flags" begin
    # Bit positions, checked against `roman_datamodels`' `pixel` enum.  A
    # shifted bit here silently masks the wrong pixels, so the values are
    # pinned rather than recomputed from the table they came from.
    @test DQ_FLAGS[:DO_NOT_USE] == UInt32(1)
    @test DQ_FLAGS[:SATURATED] == UInt32(2) << 0
    @test DQ_FLAGS[:NO_LIN_CORR] == UInt32(1) << 20
    @test DQ_FLAGS[:REFERENCE_PIXEL] == UInt32(1) << 31
    # Every value is a single distinct bit; a duplicate or a non-power-of-two
    # would make two names alias or a mask span flags it did not request.
    @test all(count_ones(v) == 1 for v in values(DQ_FLAGS))
    @test length(unique(values(DQ_FLAGS))) == length(DQ_FLAGS)

    @test dq_mask_value() == DQ_FLAGS[:DO_NOT_USE]
    @test dq_mask_value(()) == UInt32(0)
    @test dq_mask_value((:DO_NOT_USE, :NO_LIN_CORR)) == UInt32(0x00100001)
    @test dq_mask_value((:DO_NOT_USE, :DO_NOT_USE)) == DQ_FLAGS[:DO_NOT_USE]  # OR is idempotent
    # A typo must name the alternatives, not throw a bare KeyError.
    @test_throws "unknown Roman DQ flag" dq_mask_value((:DONOTUSE,))
    @test_throws "valid flags are" dq_mask_value((:DO_NOT_USE, :NOPE))

    # `true` means bad, matching the `bkg_mask` convention.
    dq = UInt32[0 1; 2 (1 | 1 << 20)]
    @test parse_dq_mask(dq) == Bool[0 1; 0 1]
    @test parse_dq_mask(dq; flags = (:SATURATED,)) == Bool[0 0; 1 0]
    @test parse_dq_mask(dq; flags = (:DO_NOT_USE, :SATURATED)) == Bool[0 1; 1 1]
    @test parse_dq_mask(dq; flags = (:HOT,)) == Bool[0 0; 0 0]   # flag absent everywhere
    @test parse_dq_mask(dq) isa BitMatrix
end

@testset "bad_pixel_mask" begin
    # A noisy flat sky with a bright star, whose error rises with its own flux, and one planted pixel
    # of each kind.  Nothing else may be flagged: no noise pixel is 10σ low, and no star pixel's
    # error is 10 times its neighbors'.
    ny, nx = 40, 50
    sky, σ = 2.0, 0.1
    star = [1000 * exp(-((i - 20)^2 + (j - 25)^2) / (2 * 1.2^2)) for i in 1:ny, j in 1:nx]
    data = sky .+ star .+ σ .* randn(StableRNG(1), ny, nx)
    err = sqrt.(σ^2 .+ 0.01 .* star)
    dq = zeros(UInt32, ny, nx)
    data[5, 5] = -3.0; err[5, 5] = 0.05                     # cold: a falling ramp, read noise only
    data[15, 5] = 0.5; err[15, 5] = 0.6                     # warm: 15σ_sky low but 2.5 of its own err, 6x its neighbors'
    err[10, 40] = 5.0                                       # hot, data at the sky
    data[30, 10] = 60.0; err[30, 10] = 3.0                  # hot spike with high data (no data guard)
    err[30, 40] = 5.0; dq[30, 40] = DQ_FLAGS[:SATURATED]    # noisier ramp: exempt from the hot rule
    err[35, 5] = 0.0; dq[35, 5] = DQ_FLAGS[:SATURATED]      # saturated from the first read: invalid error
    data[2, 45] = NaN                                       # invalid data
    data[38, 48] = -1.0e4; err[38, 48] = 0.0; dq[38, 48] = DQ_FLAGS[:DO_NOT_USE]   # already flagged
    r = bad_pixel_mask(data, err, dq)
    @test r.mask isa BitMatrix
    @test Set(findall(r.mask)) == Set(CartesianIndex.([(5, 5), (10, 40), (30, 10), (35, 5), (2, 45)]))
    @test (r.n_err, r.n_cold, r.n_hot) == (2, 1, 2)
    # without the DQ array nothing is exempt or already flagged
    r0 = bad_pixel_mask(data, err)
    @test r0.mask[30, 40] && r0.mask[38, 48]
    # the thresholds are keywords
    @test bad_pixel_mask(data, err, dq; k_cold = 100).n_cold == 0      # -3 is 50σ below the sky
    @test bad_pixel_mask(data, err, dq; k_hot = 100).n_hot == 0        # 50 times its neighbors
    @test_throws "err has size" bad_pixel_mask(data, err[1:10, :])
end

@testset "load_image and load_area" begin
    # Round-trip through a synthetic L2 tree.  The load path is one
    # `permutedims` per array, so the thing worth testing is that the
    # transpose happens and that `dq` comes back as a mask, not raw bits.
    ny, nx = 3, 4
    data = Float32[10i + j for i in 1:nx, j in 1:ny]          # written x-fast
    err = Float32[0.1(10i + j) for i in 1:nx, j in 1:ny]
    var_poisson = Float32[0.01(10i + j) for i in 1:nx, j in 1:ny]
    dq_raw = zeros(UInt32, nx, ny)
    dq_raw[2, 1] = DQ_FLAGS[:DO_NOT_USE]
    dq_raw[3, 2] = DQ_FLAGS[:NO_LIN_CORR]
    dq_raw[4, 3] = DQ_FLAGS[:HOT]        # in the default flag set

    nd(a, T) = ASDF.NDArray(ASDF.LazyBlockHeaders(), nothing, a,
                            reverse(collect(size(a))), T, nothing)
    mktempdir() do dir
        # a small TAN GWCS and a band, which load_image requires, in every synthetic file's metadata
        h = Dict{String, Any}("NAXIS" => 2, "NAXIS1" => nx, "NAXIS2" => ny, "CTYPE1" => "RA---TAN", "CTYPE2" => "DEC--TAN", "CRPIX1" => 2.5,
                              "CRPIX2" => 2.0, "CRVAL1" => 268.5, "CRVAL2" => -28.6, "CD1_1" => -3e-5, "CD1_2" => 0.0, "CD2_1" => 0.0, "CD2_2" => 3e-5)
        GWCS.write_asdf(joinpath(dir, "wcs.asdf"), GWCS.parse_fits_wcs(h))
        wcs = ASDF.load(joinpath(dir, "wcs.asdf"); extensions = true)["wcs"]
        bm = OrderedDict("exposure" => OrderedDict("effective_exposure_time" => 100.0), "instrument" => OrderedDict("optical_element" => "F146"), "wcs" => wcs)
        tree = OrderedDict("roman" => OrderedDict(
            "meta" => bm,
            "data" => nd(data, "float32"), "err" => nd(err, "float32"),
            "var_poisson" => nd(var_poisson, "float32"), "dq" => nd(dq_raw, "uint32"),
        ))
        path = joinpath(dir, "l2.asdf")
        ASDF.save(path, tree)

        l2 = load_image(path; area = nothing)
        l2d = load_l2(path; area = nothing)               # the deprecated name forwards
        @test keys(l2d) == keys(l2) && l2d.data == l2.data && l2d.weight == l2.weight && l2d.band == l2.band
        md = load_metadata(path)                          # the same parser, without the pixels
        @test (md.ny, md.nx) == size(l2.data) && md.band == l2.band && md.detector == l2.detector && md.start_time == l2.start_time
        @test md.to_sky(2.0, 2.5) == l2.to_sky(2.0, 2.5) && l2.band == "F146"
        @test md.pixel_origin == l2.pixel_origin == 0                # a GWCS's
        # write_image: an array in the L2 layout, with the file's GWCS, that the loader's metadata reads back
        out = CrowdPhot.Roman.write_image(joinpath(dir, "residual.asdf"), [1.0 2.0 NaN 4.0; 5.0 6.0 7.0 8.0; 9.0 10.0 11.0 12.0];
                                          wcs = md.meta["wcs"], meta = Dict("product" => "residual", "pixel_origin" => 0))
        back = load_metadata(out)
        @test (back.ny, back.nx) == (3, 4) && back.to_sky(2.0, 2.5) == md.to_sky(2.0, 2.5) && back.meta["crowdphot"]["product"] == "residual"
        @test back.meta["crowdphot"]["version"] == string(pkgversion(CrowdPhot))         # what made the file
        a = permutedims(ASDF.load(out; extensions = true)["roman"]["data"][])
        @test eltype(a) == Float32 && isequal(a, Float32[1 2 NaN 4; 5 6 7 8; 9 10 11 12])
        # a file without a band or a GWCS: load_metadata reads it, and load_image, which every fit needs them for, does not
        for (key, what) in (("instrument", "has no band (meta.instrument.optical_element)"), ("wcs", "has no GWCS (meta.wcs)"))
            q = joinpath(dir, "l2_no_$key.asdf")
            ASDF.save(q, OrderedDict("roman" => merge(tree["roman"], OrderedDict("meta" => OrderedDict(k => v for (k, v) in bm if k != key)))))
            @test_throws what load_image(q; area = nothing)
            @test load_metadata(q).name == "l2_no_$key"
        end
        @test load_metadata(joinpath(dir, "l2_no_wcs.asdf")).to_sky === nothing && load_metadata(joinpath(dir, "l2_no_instrument.asdf")).band === nothing
        @test all(k -> k in keys(l2), keys(md)) && (l2.ny, l2.nx) == size(l2.data)   # load_image holds the whole metadata
        # the data, transposed to (y, x), with 0 at the unusable pixels (here the three flagged ones)
        masked(A) = (B = copy(A); B[l2.dq] .= 0; B)
        @test size(l2.data) == (ny, nx)
        @test l2.data == masked(permutedims(data))
        @test l2.err == permutedims(err)
        @test l2.var_poisson == permutedims(var_poisson)
        @test l2.data isa Matrix{Float32}
        @test l2.dq isa BitMatrix
        @test size(l2.dq) == (ny, nx)
        # Default flags catch DO_NOT_USE, NO_LIN_CORR and HOT.
        @test l2.dq[1, 2] && l2.dq[2, 3] && l2.dq[3, 4]
        @test count(l2.dq) == 3
        @test l2.meta["exposure"]["effective_exposure_time"] == 100.0
        # The flag set is a keyword, not hardcoded.
        @test count(load_image(path; area = nothing, dq_flags = (:HOT,)).dq) == 1
        @test !load_image(path; area = nothing, dq_flags = (:DO_NOT_USE, :NO_LIN_CORR)).dq[3, 4]
        # bad_pixel_mask is off by default; with bad_pixels it adds to the DQ mask (nothing in this image is bad)
        @test l2.n_bad === nothing
        @test load_image(path; area = nothing, bad_pixels = true).n_bad == (; n_err = 0, n_cold = 0, n_hot = 0)
        err0 = copy(err); err0[1, 1] = 0                   # (y, x) = (1, 1): an infinite weight
        tree0 = OrderedDict("roman" => merge(tree["roman"], OrderedDict("err" => nd(err0, "float32"))))
        path0 = joinpath(dir, "l2_bad.asdf")
        ASDF.save(path0, tree0)
        l2b = load_image(path0; area = nothing, bad_pixels = true)
        @test l2b.dq[1, 1] && count(l2b.dq) == 4 && l2b.n_bad.n_err == 1
        @test !load_image(path0; area = nothing).dq[1, 1]
        # ramp_weights = :uniform returns data + dumo (stored as float16, like real L2 files)
        dumo = Float16[0.5(10i + j) for i in 1:nx, j in 1:ny]
        pathu = joinpath(dir, "l2_dumo.asdf")
        ASDF.save(pathu, OrderedDict("roman" => merge(tree["roman"], OrderedDict("dumo" => nd(dumo, "float16")))))
        @test load_image(pathu; area = nothing).data == masked(permutedims(data))
        l2u = load_image(pathu; area = nothing, ramp_weights = :uniform)
        @test l2u.data == masked(permutedims(data .+ Float32.(dumo))) && l2u.data isa Matrix{Float32}
        @test l2u.err == permutedims(err) && l2u.dq == l2.dq
        @test l2u.n_uniform == (; n_jump = 0, n_replaced = 0, n_saturated = 0) && l2.n_uniform === nothing
        @test_throws "has no \"dumo\" array" load_image(path; ramp_weights = :uniform)
        # the same exposure after romancal's flux step: data and err in MJy/sr (times 0.2), dumo still in DN/s
        flux_meta = merge(bm, OrderedDict("cal_step" => OrderedDict("flux" => "COMPLETE"), "photometry" => OrderedDict("conversion_megajanskys" => 0.2, "pixel_area" => 2.0e-13)))
        pathf = joinpath(dir, "l2_flux.asdf")
        ASDF.save(pathf, OrderedDict("roman" => merge(tree["roman"], OrderedDict("meta" => flux_meta, "data" => nd(0.2f0 .* data, "float32"),
                                                                                  "err" => nd(0.2f0 .* err, "float32"), "dumo" => nd(dumo, "float16")))))
        l2f = load_image(pathf; area = nothing, ramp_weights = :uniform)
        @test l2f.data ≈ 0.2f0 .* l2u.data && l2f.n_uniform == l2u.n_uniform
        ASDF.save(pathf, OrderedDict("roman" => merge(tree["roman"], OrderedDict("meta" => merge(bm, OrderedDict("cal_step" => OrderedDict("flux" => "COMPLETE"))),
                                                                                  "dumo" => nd(dumo, "float16")))))
        @test_throws "its dumo in DN/s" load_image(pathf; ramp_weights = :uniform)
        ASDF.save(pathf, OrderedDict("roman" => merge(tree["roman"], OrderedDict("meta" => merge(bm, OrderedDict("cal_step" => OrderedDict("flux" => "COMPLETE"), "photometry" => nothing)),
                                                                                  "dumo" => nd(dumo, "float16")))))
        @test_throws "its dumo in DN/s" load_image(pathf; ramp_weights = :uniform)      # a null photometry block too
        @test_throws "ramp_weights must be :optimal or :uniform" load_image(pathu; ramp_weights = :mean)
        # JUMP_DET pixels: a cosmic ray on faint sky (data 11, err 1.1, dumo 100) takes the optimal value, a small jump on
        # (y, x) = (2, 2) (data 22, err 2.2, dumo 3 < 5 err) keeps the uniform one
        dqj = copy(dq_raw); dqj[1, 1] = dqj[2, 2] = DQ_FLAGS[:JUMP_DET]
        dumoj = zeros(Float16, nx, ny); dumoj[1, 1] = 100; dumoj[2, 2] = 3; dumoj[3, 3] = 1
        pathj = joinpath(dir, "l2_jump.asdf")
        ASDF.save(pathj, OrderedDict("roman" => merge(tree["roman"], OrderedDict("dq" => nd(dqj, "uint32"), "dumo" => nd(dumoj, "float16")))))
        l2j = load_image(pathj; area = nothing, ramp_weights = :uniform)
        @test l2j.data[1, 1] == 11 && l2j.data[2, 2] == 25 && l2j.data[3, 3] == 34      # unflagged (3, 3) keeps its dumo
        @test l2j.n_uniform == (; n_jump = 2, n_replaced = 1, n_saturated = 0)
        @test load_image(pathj; area = nothing, ramp_weights = :uniform, uniform_jumps = :keep).data[1, 1] == 111
        l2d = load_image(pathj; area = nothing, ramp_weights = :uniform, uniform_jumps = :data)
        @test l2d.data[2, 2] == 22 && l2d.data[3, 3] == 34 && l2d.n_uniform.n_replaced == 2
        @test_throws "uniform_jumps must be :clip, :keep or :data" load_image(pathj; ramp_weights = :uniform, uniform_jumps = :mask)
        # uniform_delta directly: within 5 err kept, beyond replaced, no usable err replaced, NaN dumo is 0 (kept)
        J = DQ_FLAGS[:JUMP_DET]
        d = Float32[0 0 0 100]; e = Float32[1 1 0 1]; q = UInt32[J J J J]
        u = uniform_delta(d, Float32[4 6 1 NaN], q, e)
        @test u.delta == Float32[4 0 0 0] && u.n_jump == 4 && u.n_replaced == 2
        # a bright pixel's noise includes frac x signal: 5 hypot(1, 0.2 x 100) ≈ 100.1 (sky = median 0)
        @test uniform_delta(d, Float32[0 0 0 99], q, e).delta[4] == 99
        @test uniform_delta(d, Float32[0 0 0 101], q, e).delta[4] == 0
        @test uniform_delta(d, Float32[0 0 0 101], q, e; frac = 0.3).delta[4] == 101
        @test_throws DimensionMismatch uniform_delta(d, Float32[1 2], q, e)
        # a SATURATED pixel keeps its optimal value whatever its jump flag and `jumps`, and is not counted as a jump
        S = DQ_FLAGS[:SATURATED]
        qs = UInt32[S S | J J 0]
        for jumps in (:clip, :keep)
            us = uniform_delta(d, Float32[-30 -30 4 2], qs, ones(Float32, 1, 4); jumps)
            @test us.delta == Float32[0 0 4 2] && us.n_saturated == 2 && us.n_jump == 1 && us.n_replaced == 0
        end
        # through load_image: (1, 1) saturated, its uniform value 40% low, takes the optimal one
        dqs = copy(dq_raw); dqs[1, 1] |= S
        dumos = zeros(Float16, nx, ny); dumos[1, 1] = -4; dumos[3, 3] = 1
        paths = joinpath(dir, "l2_sat.asdf")
        ASDF.save(paths, OrderedDict("roman" => merge(tree["roman"], OrderedDict("dq" => nd(dqs, "uint32"), "dumo" => nd(dumos, "float16")))))
        l2s = load_image(paths; area = nothing, ramp_weights = :uniform)
        @test l2s.data[1, 1] == 11 && l2s.data[3, 3] == 34 && l2s.n_uniform.n_saturated == 1

        area_tree = OrderedDict("roman" => OrderedDict(
            "meta" => OrderedDict("useafter" => "2020-01-01"), "data" => nd(data, "float32")))
        area_path = joinpath(dir, "area.asdf")
        ASDF.save(area_path, area_tree)
        pam = load_area(area_path)
        @test pam.data == permutedims(data)
        @test size(pam.data) == (ny, nx)
        @test pam.meta["useafter"] == "2020-01-01"

        # the weights: 1 / err^2, 0 where unusable; without area, no calibration and no metadata conveniences here
        @test l2.weight == masked(1 ./ permutedims(err) .^ 2) && l2.weight isa Matrix{Float32}
        @test l2.jy_per_unit === nothing && l2.detector === nothing && l2.start_time === nothing
        # a non-finite datum and a non-positive error make a pixel unusable, flagged or not
        data_nan = copy(data); data_nan[1, 1] = NaN32          # (y, x) = (1, 1)
        err_neg = copy(err); err_neg[2, 2] = -1                # (y, x) = (2, 2)
        err_neg[1, 2] = Inf32                                  # (y, x) = (2, 1): an infinite error, a zero weight
        pathn = joinpath(dir, "l2_nan.asdf")
        ASDF.save(pathn, OrderedDict("roman" => merge(tree["roman"], OrderedDict("data" => nd(data_nan, "float32"), "err" => nd(err_neg, "float32")))))
        l2n = load_image(pathn; area = nothing)
        @test l2n.weight[1, 1] == 0 && l2n.data[1, 1] == 0 && l2n.weight[2, 2] == 0 && !l2n.dq[1, 1]
        @test l2n.weight[2, 1] == 0 && l2n.data[2, 1] == 0 && count(iszero, l2n.weight) == 6
        @test all(l2n.data[iszero.(l2n.weight)] .== 0)          # every unusable pixel's data are 0
        # the area map, as a matrix: data and errors times it, var_poisson times its square; or the errors as they are
        pam_m = Float32[1 + 0.01(i + 2j) for i in 1:ny, j in 1:nx]
        l2a = load_image(path; area = pam_m)
        @test l2a.data == masked(permutedims(data) .* pam_m) && l2a.err ≈ permutedims(err) .* pam_m
        @test l2a.var_poisson ≈ permutedims(var_poisson) .* pam_m .^ 2 && l2a.weight ≈ masked(1 ./ (permutedims(err) .* pam_m) .^ 2)
        l2s = load_image(path; area = pam_m, scale_err = false)
        @test l2s.data == l2a.data && l2s.err == permutedims(err) && l2s.var_poisson == permutedims(var_poisson)
        # var_poisson = false: the plane is not read; everything else is the same
        l2v = load_image(path; area = pam_m, var_poisson = false)
        @test l2v.var_poisson === nothing && propertynames(l2v) == propertynames(l2a) &&
              all(k -> isequal(getproperty(l2v, k), getproperty(l2a, k)), (:data, :dq, :err, :weight, :jy_per_unit, :zeropoint, :flux_scale, :flux_unit))
        @test l2a.jy_per_unit === nothing                    # this file has no photometric calibration
        @test_throws DimensionMismatch load_image(path; area = ones(Float32, 2, 2))
        # the metadata: band, detector, start time, the GWCS, and Jy per unit with the area map (from a file here)
        # the start time as a real file holds it: a tagged astropy time
        meta = OrderedDict("exposure" => OrderedDict("start_time" => ASDF.TaggedScalar("tag:stsci.edu:asdf/time/time-1.4.0", "2026-09-29T19:58:33.129456")),
                           "instrument" => OrderedDict("optical_element" => "F146", "detector" => "WFI02"),
                           "photometry" => OrderedDict("conversion_megajanskys" => 0.5, "pixel_area" => 2.0e-13), "wcs" => wcs)
        pathm = joinpath(dir, "l2_meta.asdf")
        ASDF.save(pathm, OrderedDict("roman" => merge(tree["roman"], OrderedDict("meta" => meta))))
        l2m = load_image(pathm; area = area_path)
        @test l2m.band == "F146" && l2m.detector == "WFI02"
        @test l2m.start_time == DateTime(2026, 9, 29, 19, 58, 33, 129)
        @test l2m.jy_per_unit ≈ 0.5e6 * 2.0e-13 && l2m.data == masked(permutedims(data) .* permutedims(data))
        @test all(l2m.to_sky(2.0, 2.5) .≈ (268.5, -28.6))        # CRPIX (1-based x, y) is CRVAL
        @test load_image(pathm; area = nothing).jy_per_unit === nothing   # it holds only for data times the area map
        # the units: nJy and AB when calibrated, flux_scale the data units per nJy; else the file's own
        @test (l2m.flux_unit, l2m.mag_system, l2m.zeropoint) == ("nJy", "AB", 31.4) && l2m.flux_scale ≈ 1 / (l2m.jy_per_unit * 1e9)
        l2u = load_image(pathm; area = nothing)
        @test (l2u.flux_unit, l2u.mag_system, l2u.zeropoint, l2u.flux_scale) == ("DN/s", "instrumental", 0.0, 1.0)
        # Vega magnitudes, with the observatory's AB-Vega offset from a CRDS abvegaoffset file (as CRDS lays it out:
        # roman.data, a filter's entry {abvega_offset}, null for the dispersers); ST is not published, so not offered
        abv = joinpath(dir, "abvegaoffset.asdf")
        ASDF.save(abv, OrderedDict("roman" => OrderedDict("meta" => OrderedDict("reftype" => "ABVEGAOFFSET"),
                                                          "data" => OrderedDict("F146" => OrderedDict("abvega_offset" => 1.03271),
                                                                                "GRISM" => OrderedDict("abvega_offset" => nothing)))))
        @test CrowdPhot.Roman.abvega_offset(abv, :F146) == 1.03271
        @test_throws "gives no AB-Vega offset for \"GRISM\"" CrowdPhot.Roman.abvega_offset(abv, "GRISM")
        l2v = load_image(pathm; area = area_path, mag_system = :vega, abvegaoffset = abv)
        @test (l2v.flux_unit, l2v.mag_system) == ("nJy", "Vega") && l2v.zeropoint ≈ 31.4 - 1.03271 && l2v.flux_scale == l2m.flux_scale
        @test_throws "Roman publishes no conversion to ST magnitudes" load_image(pathm; mag_system = :st)
        @test_throws "mag_system = :vega needs Roman's AB-Vega offsets" load_image(pathm; mag_system = :vega)
        @test_throws "mag_system = :vega needs calibrated data" load_image(pathm; area = nothing, mag_system = :vega, abvegaoffset = abv)
        # the encircled energies of a CRDS apcorr file (roman.data, a filter's ee_radii, arcsec, and ee_fractions), here a
        # Gaussian of σ = 1 native px (0.11"); null for the dispersers
        apcorr = joinpath(dir, "apcorr.asdf")
        rad = collect(0.025:0.025:5.0)
        gauss(r) = 1 .- exp.(-(r ./ 0.11) .^ 2 ./ 2)
        apentry(r, f) = OrderedDict("ee_radii" => nd(r, "float64"), "ee_fractions" => nd(f, "float64"))
        save_apcorr(q, entry) = (ASDF.save(q, OrderedDict("roman" => OrderedDict("meta" => OrderedDict("reftype" => "APCORR"),
                                                                                 "data" => OrderedDict("F146" => entry, "GRISM" => OrderedDict("ee_radii" => nothing))))); q)
        save_apcorr(apcorr, apentry(rad, gauss(rad)))
        @test CrowdPhot.Roman.encircled_energy(apcorr, "F146", 0.55) ≈ 1 - exp(-12.5)          # 5 px, a point of the grid
        @test_throws "gives no encircled energy for \"GRISM\"" CrowdPhot.Roman.encircled_energy(apcorr, "GRISM", 0.5)
        @test_throws "covers radii 0.025 to 5.0 arcsec, not 6.0" CrowdPhot.Roman.encircled_energy(apcorr, "F146", 6.0)
        # older files give the radii in pixels: read as arcseconds, too little light within 1"; and a curve that falls
        pixels = save_apcorr(joinpath(dir, "apcorr_px.asdf"), apentry(rad ./ 0.11, gauss(rad)))
        @test_throws "its radii are not in arcseconds (older apcorr files give them in pixels)" CrowdPhot.Roman.encircled_energy(pixels, "F146", 0.5)
        falling = save_apcorr(joinpath(dir, "apcorr_fall.asdf"), apentry(rad, reverse(gauss(rad))))
        @test_throws "falls with radius" CrowdPhot.Roman.encircled_energy(falling, "F146", 0.5)
        # load_image passes the file through; calibrate_psf scales each node so its light within the radius is the
        # encircled energy there (12 px by default), and the dispatcher reaches it by the loader's name
        @test load_image(pathm; area = area_path, apcorr).apcorr == apcorr && load_image(pathm; area = area_path).apcorr === nothing
        psf = CrowdPhot.PSF.tabulate_epsf(CrowdPhot.PSF.CircularGaussianPSF(; y = 0.0, x = 0.0, fwhm = 4.0, flux = 1.0, bkg = 0.0); oversampling = 2, size_fwhm = 4)
        # an image of square 0.11" pixels (to_sky, by which each node's pixel scales are measured)
        img = (; band = "F146", apcorr, ny = 64, nx = 64, to_sky = (y, x) -> (10.0 + x * 0.11 / 3600, y * 0.11 / 3600))
        c = CrowdPhot.Roman.calibrate_psf(psf, img)
        @test c.calibration.radius ≈ 1.32 && c.calibration.table == "apcorr.asdf" && c.calibration.encircled_energy ≈ CrowdPhot.Roman.encircled_energy(apcorr, "F146", 1.32)
        c2 = CrowdPhot.Roman.calibrate_psf(psf, img; radius = 0.22)       # 2 px, where the PSF, broader than the curve's, holds less
        @test CrowdPhot._light_within(c2.psf, 0.22; scale = (0.11, 0.11)) ≈ c2.calibration.encircled_energy && only(c2.calibration.node_scale) > 1
        @test CrowdPhot.PSF.scale_nodes(c2.psf, inv.(c2.calibration.node_scale)).data ≈ psf.data
        @test CrowdPhot.calibrate_psf(psf, img; loader = :roman).calibration.table == "apcorr.asdf"
        small = CrowdPhot.PSF.tabulate_epsf(CrowdPhot.PSF.CircularGaussianPSF(; y = 0.0, x = 0.0, fwhm = 2.0, flux = 1.0, bkg = 0.0); oversampling = 2, size_fwhm = 4)
        @test_throws "less than the 12.0 x 12.0 px of the 1.32\" circle Roman's WFI's PSFs are calibrated within; a bootstrap's needs a larger size" CrowdPhot.Roman.calibrate_psf(small, img)
        @test_throws "needs the CRDS apcorr reference file" CrowdPhot.Roman.calibrate_psf(psf, (; band = "F146"))
        @test l2m.name == "l2_meta" && isnan(l2m.epoch) && l2m.observer === nothing      # no end time, no ephemeris
        # the epoch, halfway between start and end (UTC), and Roman's position from the ephemeris, carried to the epoch
        t0, t1 = "2026-09-29T19:58:33.129", "2026-09-29T19:59:42.703"
        mjd(s) = Dates.datetime2julian(DateTime(s)) - 2400000.5
        epoch = (mjd(t0) + mjd(t1)) / 2
        eph = OrderedDict("ephemeris_reference_frame" => "EME2000", "time" => epoch - 10 / 86400, "spatial_x" => 1.5e8, "spatial_y" => 1.4e7,
                          "spatial_z" => 5.9e6, "velocity_x" => -3.5, "velocity_y" => 27.1, "velocity_z" => 11.8)
        with_meta(m) = (q = joinpath(dir, "l2_epoch.asdf"); ASDF.save(q, OrderedDict("roman" => merge(tree["roman"], OrderedDict("meta" => merge(bm, m))))); q)
        tag(s) = ASDF.TaggedScalar("tag:stsci.edu:asdf/time/time-1.4.0", s)
        q = with_meta(OrderedDict("exposure" => OrderedDict("start_time" => tag(t0), "end_time" => tag(t1)), "ephemeris" => eph))
        mq = load_metadata(q)
        @test abs(mq.epoch - epoch) * 86400 < 1e-3
        @test mq.observer ≈ ([1.5e8, 1.4e7, 5.9e6] .+ 10 .* [-3.5, 27.1, 11.8]) ./ 149_597_870.7
        @test load_image(q; area = nothing).epoch == mq.epoch          # the same parser
        # an incomplete ephemeris: a position that is not finite is none; without a usable time, the position as given
        q = with_meta(OrderedDict("exposure" => OrderedDict("start_time" => tag(t0), "end_time" => tag(t1)), "ephemeris" => merge(eph, OrderedDict("spatial_y" => NaN))))
        @test load_metadata(q).observer === nothing
        q = with_meta(OrderedDict("exposure" => OrderedDict("start_time" => tag(t0), "end_time" => tag(t1)), "ephemeris" => merge(eph, OrderedDict("time" => NaN))))
        @test load_metadata(q).observer ≈ [1.5e8, 1.4e7, 5.9e6] ./ 149_597_870.7
        # a time with its scale stated (TT): UTC is 69.184 s earlier in 2026
        q = with_meta(OrderedDict("exposure" => OrderedDict("start_time" => OrderedDict("value" => t0, "scale" => "tt"),
                                                            "end_time" => OrderedDict("value" => t1, "scale" => "tt"))))
        @test abs((load_metadata(q).epoch - epoch) * 86400 + 69.184) < 1e-3
        q = with_meta(OrderedDict("exposure" => OrderedDict("start_time" => tag(t0), "end_time" => tag(t1)),
                                  "ephemeris" => merge(eph, OrderedDict("ephemeris_reference_frame" => "GALACTIC"))))
        md = @test_logs (:warn, r"meta.ephemeris is in the frame \"GALACTIC\", not barycentric on ICRS's axes .*: the file gives no observer position") load_metadata(q)
        @test md.observer === nothing && isfinite(md.epoch)
        # flight files' frame, ICRS's axes about the barycenter, in either case: the position as with EME2000
        for f in ("ICRS/BCRS", "icrs/bcrs")
            q = with_meta(OrderedDict("exposure" => OrderedDict("start_time" => tag(t0), "end_time" => tag(t1)), "ephemeris" => merge(eph, OrderedDict("ephemeris_reference_frame" => f))))
            @test (@test_logs load_metadata(q)).observer ≈ mq.observer
        end
        # another origin, or a position far from 1 AU (a geocentric one, 1.5e6 km): no position, with a warning
        q = with_meta(OrderedDict("exposure" => OrderedDict("start_time" => tag(t0), "end_time" => tag(t1)), "ephemeris" => merge(eph, OrderedDict("ephemeris_reference_frame" => "ICRS/GCRS"))))
        @test (@test_logs (:warn, r"frame \"ICRS/GCRS\", not barycentric") load_metadata(q)).observer === nothing
        q = with_meta(OrderedDict("exposure" => OrderedDict("start_time" => tag(t0), "end_time" => tag(t1)),
                                  "ephemeris" => merge(eph, OrderedDict("spatial_x" => 1.5e6, "spatial_y" => 1.4e5, "spatial_z" => 5.9e4))))
        @test (@test_logs (:warn, r"places Roman 0.0101 AU from the barycenter") load_metadata(q)).observer === nothing
        # the top-level functions, with the loader chosen by the file's content
        @test CrowdPhot.load_image(pathm; roman = (; area = nothing)).data == l2u.data
        @test CrowdPhot.load_metadata(pathm).epoch === l2m.epoch
        # the default is area = :wcs; a file without a GWCS or a nominal pixel area needs area = nothing or a map
        @test load_image(pathm).data == load_image(pathm; area = :wcs).data && load_image(pathm).jy_per_unit ≈ 0.5e6 * 2.0e-13
        @test_throws "no meta.photometry.pixel_area to normalize the GWCS's pixel areas by, so area = :wcs (the default) is unavailable" load_image(path)
        # area = :wcs: each pixel's solid angle from the GWCS, over the nominal pixel area
        A = permutedims(GWCS.pixel_area(GWCS.parse_fits_wcs(h), 1:nx, 1:ny; origin = 1)) ./ 2.0e-13
        l2w = load_image(pathm; area = :wcs)
        @test l2w.data ≈ masked(permutedims(data) .* A) && l2w.err ≈ permutedims(err) .* A && l2w.jy_per_unit ≈ 0.5e6 * 2.0e-13
        @test all(A .≈ (deg2rad(3e-5))^2 / 2.0e-13)               # a TAN this small: the same area everywhere, to rounding
        @test_throws "area must be nothing, a path, a matrix or :wcs" load_image(path; area = :gwcs)
        ASDF.save(pathm, OrderedDict("roman" => merge(tree["roman"], OrderedDict("meta" => merge(meta, OrderedDict("photometry" => OrderedDict("conversion_megajanskys" => 0.5)))))))
        @test_throws "no meta.photometry.pixel_area" load_image(pathm; area = :wcs)
        ASDF.save(pathm, OrderedDict("roman" => merge(tree["roman"], OrderedDict("meta" => merge(meta, OrderedDict("photometry" => OrderedDict("conversion_megajanskys" => 0.5, "pixel_area" => Inf)))))))
        @test_throws "no meta.photometry.pixel_area" load_image(pathm; area = :wcs)          # not a usable one
        ASDF.save(pathm, OrderedDict("roman" => merge(tree["roman"], OrderedDict("meta" => meta))))
        # a CRDS area file relative to another nominal pixel area than the L2's: rescaled to the L2's, with a warning naming both,
        # so the data times the map are the pixels' solid angles over the L2's nominal area, as with area = :wcs
        area_other = joinpath(dir, "area_other.asdf")
        ASDF.save(area_other, OrderedDict("roman" => OrderedDict("meta" => OrderedDict("photometry" => OrderedDict("pixelarea_steradians" => 2.1e-13)),
                                                                 "data" => nd(ones(Float32, nx, ny), "float32"))))
        l2o = @test_logs (:warn, r"nominal pixel area of 2.1e-13 sr, and .* 2.0e-13 sr .* rescaled by 1.05,") load_image(pathm; area = area_other)
        @test l2o.data ≈ masked(permutedims(data) .* 1.05f0) && l2o.err ≈ permutedims(err) .* 1.05f0
        ASDF.save(area_other, OrderedDict("roman" => OrderedDict("meta" => OrderedDict("photometry" => OrderedDict("pixelarea_steradians" => 2.00001e-13)),
                                                                 "data" => nd(ones(Float32, nx, ny), "float32"))))
        l2q = @test_logs load_image(pathm; area = area_other)          # within 1e-4: rescaled without a warning
        @test l2q.data ≈ masked(permutedims(data) .* Float32(1.000005))
        ASDF.save(area_other, OrderedDict("roman" => OrderedDict("meta" => OrderedDict("photometry" => OrderedDict()),
                                                                 "data" => nd(ones(Float32, nx, ny), "float32"))))
        @test load_image(pathm; area = area_other).data == masked(permutedims(data))      # no nominal area of its own: as it is
        # an infinite nominal area in the L2 is not a ratio to rescale by (it would zero the map): the map as it is
        ASDF.save(area_other, OrderedDict("roman" => OrderedDict("meta" => OrderedDict("photometry" => OrderedDict("pixelarea_steradians" => 2.1e-13)),
                                                                 "data" => nd(ones(Float32, nx, ny), "float32"))))
        pathinf = joinpath(dir, "l2_inf.asdf")
        ASDF.save(pathinf, OrderedDict("roman" => merge(tree["roman"], OrderedDict("meta" => merge(meta, OrderedDict("photometry" => OrderedDict("conversion_megajanskys" => 0.5, "pixel_area" => Inf)))))))
        @test load_image(pathinf; area = area_other).data == masked(permutedims(data))
        # start times: a space for the T and any number of fractional digits; an offset or other text is an error
        with_time(t) = (ASDF.save(pathm, OrderedDict("roman" => merge(tree["roman"], OrderedDict("meta" => merge(meta, OrderedDict("exposure" => OrderedDict("start_time" => t))))))); load_image(pathm; area = nothing).start_time)
        @test with_time("2026-09-29 19:58:33.1") == DateTime(2026, 9, 29, 19, 58, 33, 100)
        @test with_time("2026-09-29T19:58:33") == DateTime(2026, 9, 29, 19, 58, 33)
        @test_throws "is not a time: 23:59:60 exists only on a UTC day that ends with a leap second" with_time("2026-09-29T23:59:60.5")
        @test with_time("2016-12-31T23:59:60.5") == DateTime(2016, 12, 31, 23, 59, 59, 999)     # a real leap second
        for t in ("yesterday", "2026-09-29T19:58:33.129-05:00", "2026-09-29T19:58:33Z", "2026-09-29T19:58:33.129 UTC")
            @test_throws "is not an ISO time" with_time(t)
        end

        bad = joinpath(dir, "bad.asdf")
        ASDF.save(bad, OrderedDict("not_roman" => OrderedDict()))
        @test_throws "does not contain a top-level \"roman\" key" load_image(bad)
        @test_throws "does not contain a top-level \"roman\" key" load_area(bad)
    end
end

@testset "jansky_per_flux_unit" begin
    # Unlike the rest of this file, this reads only the `meta` tree, so a plain
    # Dict stands in for a file.  `load_image` passes `meta` through untouched.
    meta = Dict("photometry" => Dict("conversion_megajanskys" => 0.5,
                                     "pixel_area" => 2.0e-13))
    # MJy/sr -> Jy is the 1e6; the steradian factor is the pixel solid angle.
    @test jansky_per_flux_unit(meta) ≈ 0.5e6 * 2.0e-13 rtol = 1.0e-12
    @test jansky_per_flux_unit(meta) isa Float64

    # Values from a real romanisim f129 exposure, to pin the magnitude of the result.
    real_meta = Dict("photometry" => Dict("conversion_megajanskys" => 0.772980320486332,
                                          "pixel_area" => 2.7796187051343e-13))
    @test jansky_per_flux_unit(real_meta) ≈ 2.1486e-7 rtol = 1.0e-4

    # Data in MJy/sr (romancal's flux step done): the conversion from DN/s is already in them, and not needed.
    done(m, s) = merge(m, Dict("cal_step" => Dict("flux" => s, "photom" => "COMPLETE")))
    @test jansky_per_flux_unit(done(meta, "COMPLETE")) ≈ 1.0e6 * 2.0e-13 rtol = 1.0e-12
    @test jansky_per_flux_unit(done(meta, "INCOMPLETE")) ≈ 0.5e6 * 2.0e-13 rtol = 1.0e-12
    @test jansky_per_flux_unit(done(meta, ASDF.TaggedScalar("tag:example.org:step", "COMPLETE"))) ≈ 1.0e6 * 2.0e-13 rtol = 1.0e-12
    @test jansky_per_flux_unit(done(Dict("photometry" => Dict("conversion_megajanskys" => nothing, "pixel_area" => 2.0e-13)), "COMPLETE")) ≈ 2.0e-7
    @test_throws "is missing or null" jansky_per_flux_unit(done(Dict("photometry" => Dict("conversion_megajanskys" => 0.5)), "COMPLETE"))
    @test CrowdPhot.Roman._calibrated(done(Dict("photometry" => Dict("pixel_area" => 2.0e-13)), "COMPLETE"))
    @test !CrowdPhot.Roman._calibrated(done(Dict("photometry" => Dict("pixel_area" => 2.0e-13)), "INCOMPLETE"))

    # Integer-valued metadata must not trip the Float64 conversion.
    @test jansky_per_flux_unit(Dict("photometry" => Dict("conversion_megajanskys" => 1,
                                                        "pixel_area" => 1))) == 1.0e6

    @testset "error handling" begin
        @test_throws "has no \"photometry\" key" jansky_per_flux_unit(Dict("exposure" => 1))
        @test_throws "is this the `meta` from a Roman L2 file?" jansky_per_flux_unit(Dict())
        # The message names the offending key, so check that and the reason.
        @test_throws "[\"pixel_area\"]" jansky_per_flux_unit(
            Dict("photometry" => Dict("conversion_megajanskys" => 1.0)))
        @test_throws "is missing or null" jansky_per_flux_unit(
            Dict("photometry" => Dict("conversion_megajanskys" => 1.0)))
        @test_throws "[\"conversion_megajanskys\"]" jansky_per_flux_unit(
            Dict("photometry" => Dict("pixel_area" => 1.0)))

        # The Roman schema types both as `anyOf: [number, null]`, so a
        # present-but-null value is a valid file and must not fall through to a
        # `MethodError` from `Float64(nothing)`.
        @test_throws "is missing or null" jansky_per_flux_unit(
            Dict("photometry" => Dict("conversion_megajanskys" => 1.0, "pixel_area" => nothing)))
        @test_throws "is missing or null" jansky_per_flux_unit(
            Dict("photometry" => Dict("conversion_megajanskys" => nothing, "pixel_area" => 1.0)))
        @test_throws "carries no photometric calibration" jansky_per_flux_unit(
            Dict("photometry" => Dict("conversion_megajanskys" => nothing, "pixel_area" => nothing)))
    end
end

@testset "band_limit" begin
    # D / λ_min in cycles per native pixel: 2.36 m, 0.11"/px, F146's 0.927 µm edge
    @test CrowdPhot.Roman.band_limit("F146") ≈ 2.36 * deg2rad(0.11 / 3600) / 0.927e-6 rtol = 1e-9
    @test CrowdPhot.Roman.band_limit(:F158) ≈ CrowdPhot.Roman.band_limit("f158")
    @test CrowdPhot.Roman.band_limit("F087"; pixel_scale = 0.22) ≈ 2 * CrowdPhot.Roman.band_limit("F087")
    @test CrowdPhot.Roman.band_limit("F087") > CrowdPhot.Roman.band_limit("F158") > CrowdPhot.Roman.band_limit("F213")
    @test_throws "Roman.band_limit knows the imaging filters" CrowdPhot.Roman.band_limit("PRISM")
end
