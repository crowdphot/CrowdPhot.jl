import CrowdPhot
using CrowdPhot.PSF: ImagePSF, GriddedPSFModel, CircularGaussianPRF, read_stpsf, write_stpsf, is_stpsf, evaluate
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
