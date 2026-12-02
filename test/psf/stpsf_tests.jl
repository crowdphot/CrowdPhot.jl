import CrowdPhot
using CrowdPhot.PSF: ImagePSF, GriddedPSFModel, CircularGaussianPRF, read_stpsf, write_stpsf, is_stpsf, read_stdpsf, is_stdpsf, evaluate
import ConstructionBase
import FITSIO
using Test

# A node stamp: a circular Gaussian of `fwhm` native px sampled at oversampling `os` on `n` x `n` samples, centered on the
# central sample, summing to os²; its width identifies the node.
function stamp(fwhm; os = 4, n = 45)
    g = CircularGaussianPRF(y = 0.0, x = 0.0, fwhm = fwhm, flux = 1.0, bkg = 0.0)
    c = (n + 1) / 2
    S = [evaluate(g, (i - c) / os, (j - c) / os) for i in 1:n, j in 1:n]
    return S .* (os^2 / sum(S))
end

# A file laid out as STPSF writes its grids: stamps sorted by (y, x), DET_YX keys in STPSF's own order, x varying slowest
function stpsf_like(path; positions, fwhms, os = 4, keyorder = positions)
    order = sortperm(positions)                                   # by y, then x
    cube = cat((permutedims(stamp(fwhms[i]; os)) for i in order)...; dims = 3)
    cards = Tuple{String, Any, String}[("OVERSAMP", os, ""), ("NUM_PSFS", length(positions), "")]
    append!(cards, [("DET_YX$(k - 1)", "($(Float64(p[1])), $(Float64(p[2])))", "") for (k, p) in enumerate(keyorder)])
    FITSIO.FITS(path, "w") do f
        write(f, cube; header = FITSIO.FITSHeader(first.(cards), Any[c[2] for c in cards], last.(cards)))
    end
    return path
end

@testset "reading STPSF's grids" begin
    mktempdir() do dir
        # 0-based detector pixels (y, x), the nodes' widths telling them apart; STPSF lists the keys x-major
        pos = [(0.0, 0.0), (0.0, 4095.0), (4095.0, 0.0), (4095.0, 4095.0)]
        fwhms = [1.6, 2.0, 2.4, 2.8]
        keyorder = [(0.0, 0.0), (4095.0, 0.0), (0.0, 4095.0), (4095.0, 4095.0)]    # STPSF's: key 1 is the (y = 4095, x = 0) node
        f = stpsf_like(joinpath(dir, "grid.fits"); positions = pos, fwhms, keyorder)
        @test is_stpsf(f) && !is_stpsf(joinpath(dir, "missing.fits"))
        g = read_stpsf(f; border = 4)
        # every node has its own stamp, whatever the keys' order: pairing key i with slice i would swap two corners
        for (p, w) in zip(pos, fwhms)
            k = findfirst(i -> (g.grid_y[i], g.grid_x[i]) == (p[1] - 3, p[2] - 3), eachindex(g.psfs))
            @test k !== nothing && g.psfs[k].data == stamp(w)
        end
        @test all(m -> m.oversampling == (4, 4) && m.origin == (y = 23.0, x = 23.0), g.psfs)
        # one stamp, as a 2-D image: a grid of one node
        FITSIO.FITS(joinpath(dir, "one.fits"), "w") do h
            write(h, permutedims(stamp(2.0)); header = FITSIO.FITSHeader(["OVERSAMP", "DET_YX0"], Any[4, "(10.0, 20.0)"], ["", ""]))
        end
        g1 = read_stpsf(joinpath(dir, "one.fits"))
        @test length(g1.psfs) == 1 && (g1.grid_y[1], g1.grid_x[1]) == (11.0, 21.0)
        # what isn't an STPSF grid
        FITSIO.FITS(h -> write(h, zeros(5, 5)), joinpath(dir, "plain.fits"), "w")
        @test !is_stpsf(joinpath(dir, "plain.fits"))
        @test_throws "no OVERSAMP in the primary header" read_stpsf(joinpath(dir, "plain.fits"))
        bad = stpsf_like(joinpath(dir, "bad.fits"); positions = pos[1:2], fwhms = fwhms[1:2], keyorder = pos[1:1])
        @test_throws "1 DET_YX keys for 2 stamps" read_stpsf(bad)
    end
end

@testset "writing STPSF grids" begin
    mktempdir() do dir
        # nodes given out of order: written sorted by (y, x), with each key describing its own stamp
        ys = [3000.0, 3000.0, 1000.0, 1000.0]; xs = [500.0, 3500.0, 500.0, 3500.0]; fwhms = [1.6, 2.0, 2.4, 2.8]
        g = GriddedPSFModel([ImagePSF(stamp(w); oversampling = 4) for w in fwhms], ys, xs)
        f = write_stpsf(joinpath(dir, "psf.fits"), g; border = 4, window = 3, instrument = "WFI", detector = "SCA02", filter = "F158")
        FITSIO.FITS(f) do h
            hdr = FITSIO.read_header(h[1])
            @test size(h[1]) == (45, 45, 4) && hdr["OVERSAMP"] == 4 && hdr["NUM_PSFS"] == 4 && hdr["WINDOW"] == 3.0
            @test [hdr["DET_YX$i"] for i in 0:3] == ["(1003.0, 503.0)", "(1003.0, 3503.0)", "(3003.0, 503.0)", "(3003.0, 3503.0)"]
            @test (hdr["INSTRUME"], hdr["DETECTOR"], hdr["FILTER"]) == ("WFI", "SCA02", "F158") && haskey(hdr, "CRPHTVER")
            # key i is slice i: the (y = 1000, x = 3500) node is slice 2, the 2.8-px one
            @test permutedims(read(h[1])[:, :, 2]) == stamp(2.8)
        end
        r = read_stpsf(f; border = 4)
        for (y, x, w) in zip(ys, xs, fwhms)
            k = findfirst(i -> (r.grid_y[i], r.grid_x[i]) == (y, x), eachindex(r.psfs))
            @test k !== nothing && r.psfs[k].data == g.psfs[findfirst(==(w), fwhms)].data
        end
        # the round trip evaluates the same
        for (y, x) in ((1200.3, 900.7), (2500.0, 3100.2))
            a = ConstructionBase.setproperties(g, (y = y, x = x, flux = 1.0)); b = ConstructionBase.setproperties(r, (y = y, x = x, flux = 1.0))
            @test evaluate(a, y + 0.4, x - 0.3) ≈ evaluate(b, y + 0.4, x - 0.3)
        end
        # a PSF the same everywhere: a cube of one node, at the position given
        p = ImagePSF(stamp(2.0); oversampling = 4)
        f1 = write_stpsf(joinpath(dir, "one.fits"), p; position = (2044.5, 2044.5))
        FITSIO.FITS(h -> @test(size(h[1]) == (45, 45, 1)), f1)
        r1 = read_stpsf(f1)
        @test length(r1.psfs) == 1 && (r1.grid_y[1], r1.grid_x[1]) == (2044.5, 2044.5) && r1.psfs[1].data == p.data
        # what STPSF can't hold
        @test_throws "the oversampling must be the same in y and x" write_stpsf(joinpath(dir, "x.fits"), ImagePSF(stamp(2.0); oversampling = (4, 2)); position = (1, 1))
        @test_throws "not its central sample" write_stpsf(joinpath(dir, "x.fits"), ImagePSF(stamp(2.0); oversampling = 4, origin = (y = 20.0, x = 23.0)); position = (1, 1))
        @test_throws "an STPSF grid holds ImagePSF nodes" write_stpsf(joinpath(dir, "x.fits"), GriddedPSFModel([CircularGaussianPRF(y = 0.0, x = 0.0, fwhm = 2.0, flux = 1.0, bkg = 0.0)], [1.0], [1.0]))
    end
end

# An STDPSF file as Anderson's codes write it: a cube of stamps, x fastest in FITS, on a grid listed in IPSFX01... and
# JPSFY01... padded with 9999, some keys in mixed case (NXPSFs), no oversampling in the header (it is 4).
function write_stdpsf_file(path, stamps, xs, ys; keys_case = "NXPSFs")
    cube = stack(permutedims.(stamps))                     # FITS's axis 1 is the stamp's x
    names = vcat([keys_case, replace(keys_case, "X" => "Y")], ["IPSFX" * lpad(i, 2, '0') for i in 1:10], ["JPSFY" * lpad(i, 2, '0') for i in 1:10])
    vals = vcat(Any[length(xs), length(ys)], [i <= length(xs) ? xs[i] : 9999 for i in 1:10], [i <= length(ys) ? ys[i] : 9999 for i in 1:10])
    FITSIO.FITS(f -> write(f, Float32.(cube); header = FITSIO.FITSHeader(names, vals, fill("", length(names)))), path, "w")
    return path
end

@testset "STDPSF files" begin
    mktempdir() do dir
        # a 3 x 2 grid (x, y); each node's stamp a Gaussian of its own width, with one marked sample above the center
        # (stamp row 11 + 3, column 11), so a transposed reading would show
        xs, ys = [0.0, 500.0, 1000.0], [0.0, 800.0]
        widths = [1.0 + 0.1k for k in 0:5]
        stamps = [(S = stamp(w; n = 21); S[14, 11] *= 2; S) for w in widths]      # stamp k: the node (ys[(k - 1) ÷ 3 + 1], xs[(k - 1) % 3 + 1])
        p = write_stdpsf_file(joinpath(dir, "STDPSF_TEST.fits"), stamps, xs, ys)
        @test is_stdpsf(p) && !is_stpsf(p) && !is_stdpsf(joinpath(dir, "missing.fits"))
        m = read_stdpsf(p; normalize = false)
        @test m.grid_y == [0, 0, 0, 800, 800, 800] && m.grid_x == [0, 500, 1000, 0, 500, 1000]
        @test all(isapprox(m.psfs[k].data, stamps[k]; rtol = 1e-6) for k in 1:6) && all(n -> n.oversampling == (4, 4), m.psfs)
        mn = read_stdpsf(p)                                 # normalized: each stamp sums to 4^2
        @test all(n -> isapprox(sum(n.data), 16; rtol = 1e-6), mn.psfs) && sum(m.psfs[1].data) != 16
        # several detectors (a repeated position), a missing grid, and stamps that don't fit oversampling 4 are errors
        @test_throws "do not increase" read_stdpsf(write_stdpsf_file(joinpath(dir, "two.fits"), stamps, xs, [0.0, 0.0]))
        # the multi-detector layouts photutils knows, even with positions that increase (WFPC2's 6 x 6, say)
        six = [stamp(1.0; n = 21) for _ in 1:36]
        @test_throws "the layout of a file holding several detectors" read_stdpsf(write_stdpsf_file(joinpath(dir, "wfpc2.fits"), six, 0.0:100:500, 0.0:100:500))
        q = joinpath(dir, "even.fits")
        write_stdpsf_file(q, [s[1:20, 1:20] for s in stamps], xs, ys)
        @test_throws "not square and a whole number of native pixels" read_stdpsf(q)
        FITSIO.FITS(f -> write(f, Float32.(stack(permutedims.(stamps))); header = FITSIO.FITSHeader(["NXPSFS", "NYPSFS"], Any[3, 2], ["", ""])), q, "w")
        @test_throws "no IPSFX01" read_stdpsf(q)
        @test_throws "6 stamps for a grid of 2 x 2" read_stdpsf(write_stdpsf_file(joinpath(dir, "count.fits"), stamps, xs[1:2], ys))
    end
end
