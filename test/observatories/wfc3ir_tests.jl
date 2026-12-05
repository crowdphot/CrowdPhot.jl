using Test
import CrowdPhot
using CrowdPhot.WFC3IR: recognizes, load_metadata, load_image, band_limit, encircled_energy, calibrate_psf, default_psf, DQ_FLAGS
import FITSIO
using CrowdPhot.ReferenceData: REGISTRY, DataFile
using SHA: sha256

const ny, nx = 30, 40
fhdr(d) = FITSIO.FITSHeader(collect(keys(d)), collect(values(d)), fill("", length(d)))
const PRIMARY = Dict{String, Any}("TELESCOP" => "HST", "INSTRUME" => "WFC3", "DETECTOR" => "IR", "FILTER" => "F160W", "EXPSTART" => 58369.47823705,
                                  "EXPTIME" => 142.94, "PHOTFNU" => 1.5346605e-07, "PHOTFLAM" => 1.9477444e-20)
const SCI = Dict{String, Any}("CTYPE1" => "RA---TAN", "CTYPE2" => "DEC--TAN", "CRPIX1" => (nx + 1) / 2, "CRPIX2" => (ny + 1) / 2, "CRVAL1" => 287.9,
                              "CRVAL2" => -59.9, "CD1_1" => -3.4e-5, "CD1_2" => 0.0, "CD2_1" => 0.0, "CD2_2" => 3.6e-5, "BUNIT" => "ELECTRONS/S", "INHERIT" => true)
# A calwf3 _flt file's layout: the primary header (band, times, calibration), then SCI (with the WCS), ERR, DQ (int16), SAMP.
function write_flt(path; primary = PRIMARY, sci = SCI, data = fill(2.0f0, ny, nx), err = fill(0.1f0, ny, nx), dq = zeros(Int16, ny, nx),
                   names = ("SCI", "ERR", "DQ", "SAMP"))
    FITSIO.FITS(path, "w") do f
        write(f, zeros(Float32, 1); header = fhdr(primary))
        for (name, a) in zip(names, (data, err, dq, fill(Int16(16), ny, nx)))
            write(f, permutedims(a); header = name == "SCI" ? fhdr(sci) : fhdr(Dict{String, Any}("INHERIT" => true)), name)
        end
    end
    return path
end

# Run `f` with a pixel area map `pam` ((y, x)) in place of STScI's: a registry entry of its own, the file in a cache of
# its own, and the real entry restored after.
function with_pam(f, pam)
    dir = mktempdir()
    src = joinpath(dir, "pam.fits")
    FITSIO.FITS(g -> (write(g, zeros(Float32, 1)); write(g, permutedims(Float32.(pam)))), src, "w")
    cp(src, joinpath(mkpath(joinpath(dir, "cache", "wfc3ir")), "WFC3IR_PAM.fits"))
    real = REGISTRY["WFC3IR_PAM"]
    REGISTRY["WFC3IR_PAM"] = DataFile(url = "file://" * src, sha256 = bytes2hex(open(sha256, src)), filename = "ir_wfc3_map.fits", bytes = filesize(src),
                                      description = "", credit = "")
    try
        withenv(f, "CROWDPHOT_CACHE_WRITABLE" => joinpath(dir, "cache"), "CROWDPHOT_CACHE_READONLY" => nothing)
    finally
        REGISTRY["WFC3IR_PAM"] = real
    end
end
const PAM = [1 + 0.02 * (j - 20) / 20 for i in 1:ny, j in 1:nx]

@testset "WFC3/IR loader" begin
    with_pam(PAM) do
    mktempdir() do dir
        p = write_flt(joinpath(dir, "x_flt.fits"))
        # recognized by its primary header and extensions, ahead of the generic FITS loader
        @test recognizes(p) && CrowdPhot.image_loader(p) === :wfc3ir
        @test !recognizes(write_flt(joinpath(dir, "uvis.fits"); primary = merge(PRIMARY, Dict("DETECTOR" => "UVIS"))))
        @test !recognizes(write_flt(joinpath(dir, "ima.fits"); names = ("SCI", "ERR", "DQ", "SCI")))        # one SCI per read
        @test CrowdPhot.image_loader(joinpath(dir, "uvis.fits")) === :generic_fits
        # the metadata: the band and times from the primary header, through INHERIT; the WCS from SCI
        m = load_metadata(p)
        @test m.band == "F160W" && (m.ny, m.nx) == (ny, nx) && m.pixel_origin == 1 && m.observer === nothing
        @test m.epoch ≈ 58369.47823705 + 142.94 / 2 / 86400
        @test all(m.to_sky((ny + 1) / 2, (nx + 1) / 2) .≈ (287.9, -59.9))
        # the DQ: by default the pixels without a measurement or with an unreliable one; a warm pixel or a cosmic ray
        # only when asked
        dq = zeros(Int16, ny, nx); dq[1, 1] = DQ_FLAGS[:DETECTORPROB]; dq[2, 2] = DQ_FLAGS[:SATPIXEL]; dq[3, 3] = DQ_FLAGS[:WARMPIX]
        dq[4, 4] = DQ_FLAGS[:CROSSTALK] | DQ_FLAGS[:SOFTERR]; dq[6, 6] = DQ_FLAGS[:HOTPIX]; dq[7, 7] = DQ_FLAGS[:DATAREJECT]
        err = fill(0.1f0, ny, nx); err[5, 5] = 0
        q = write_flt(joinpath(dir, "dq_flt.fits"); dq, err)
        img = load_image(q)
        @test findall(iszero, img.weight) == CartesianIndex.([(1, 1), (2, 2), (4, 4), (5, 5), (6, 6)])
        # the data and errors times the pixel area map
        @test img.data[1, 1] == 0 && img.data[3, 3] ≈ 2 * PAM[3, 3] && img.err[3, 30] ≈ 0.1 * PAM[3, 30] && img.weight[3, 3] ≈ 1 / (0.1 * PAM[3, 3])^2
        @test img.pixel_area_map == "WFC3IR_PAM"
        @test iszero(load_image(q; dq_flags = (:WARMPIX,)).weight[3, 3]) && !iszero(load_image(q; dq_flags = (:WARMPIX,)).weight[6, 6])
        @test_throws "unknown WFC3/IR DQ flag NOPE" load_image(q; dq_flags = (:NOPE,))
        # the calibration: nJy from PHOTFNU; AB, ST from PHOTFLAM / PHOTFNU, Vega from the published AB - Vega offset
        @test img.flux_unit == "nJy" && img.flux_scale ≈ 1 / (1.5346605e-07 * 1e9) && img.jy_per_unit == 1.5346605e-07
        @test img.mag_system == "AB" && img.zeropoint == 31.4 && img.zeropoint_source === nothing && img.reference_set == "wfc3ir_v1"
        st = load_image(p; mag_system = :st)
        @test st.mag_system == "ST" && isapprox(st.zeropoint, 33.6412; atol = 1e-4)        # STScI's table: STMAG - ABMAG = 2.241 for F160W
        v = load_image(p; mag_system = :vega)
        @test v.mag_system == "Vega" && v.zeropoint ≈ 31.4 - (25.941 - 24.667) && occursin("WFC3IR_ZEROPOINTS_2024", v.zeropoint_source)
        @test_throws "mag_system must be :ab, :vega or :st" load_image(p; mag_system = :johnson)
        nb = write_flt(joinpath(dir, "nb.fits"); primary = merge(PRIMARY, Dict("FILTER" => "F999W")))
        @test_throws "have no band F999W, so mag_system = :vega is unavailable" load_image(nb; mag_system = :vega)
        @test_throws "is in \"COUNTS\", not ELECTRONS/S" load_image(write_flt(joinpath(dir, "c.fits"); sci = merge(SCI, Dict("BUNIT" => "COUNTS"))))
        @test_throws "has no photometric calibration (PHOTFNU)" load_image(write_flt(joinpath(dir, "n.fits"); primary = delete!(copy(PRIMARY), "PHOTFNU")))
        @test_throws "is not a reference set of the wfc3ir loader" load_image(p; reference_set = "wfc3ir_v0")
        # an exposure the header reports a problem with is read with a warning quoting it; a normal one without
        gs = write_flt(joinpath(dir, "gs.fits"); primary = merge(PRIMARY, Dict("EXPFLAG" => "INDETERMINATE", "QUALITY" => "GSFAIL",
                                                                              "QUALCOM1" => "Guide star acquisition failed.", "QUALCOM2" => "")))
        @test_logs (:warn, r"reports a problem with the exposure \(EXPFLAG = \"INDETERMINATE\", QUALITY = \"GSFAIL\"\): Guide star acquisition failed\.; its stars may be trailed") load_image(gs)
        @test_logs load_image(write_flt(joinpath(dir, "ok.fits"); primary = merge(PRIMARY, Dict("EXPFLAG" => "NORMAL", "QUALITY" => ""))))
        # a subarray: its region of the map, placed by LTV1 and LTV2 (the full frame's pixels before its first)
        @test img.detector_offset == (0, 0)
        sub(name, ltv; n = (10, 20), extra = Dict{String, Any}()) = write_flt(joinpath(dir, name); primary = merge(PRIMARY, Dict("SUBARRAY" => true, "APERTURE" => "IRSUB256")),
            sci = merge(SCI, Dict{String, Any}("LTV1" => ltv[2], "LTV2" => ltv[1]), extra), data = fill(2.0f0, n), err = fill(0.1f0, n), dq = zeros(Int16, n))
        s = load_image(sub("s.fits", (-5.0, -12.0)))
        @test s.detector_offset == (5, 12) && size(s.data) == (10, 20) && s.data ≈ 2 .* PAM[6:15, 13:32] && s.err ≈ 0.1 .* PAM[6:15, 13:32]
        @test_throws "at (5, 25) (y, x) in the full frame, beyond the pixel area map WFC3IR_PAM, 30 x 40" load_image(sub("s2.fits", (-5.0, -25.0)))
        @test_throws "LTV1 = -12.5, LTV2 = -5.0 do not place it on the full frame's pixels" load_image(sub("s3.fits", (-5.0, -12.5)))
        @test_throws "LTM1_1 and LTM2_2 are not 1, a binned image" load_image(sub("s4.fits", (-5.0, -12.0); extra = Dict{String, Any}("LTM1_1" => 0.5, "LTM2_2" => 0.5)))
        # a full-frame image whose size is not the map's is an error
        @test_throws "and the pixel area map WFC3IR_PAM is 30 x 40" load_image(write_flt(joinpath(dir, "z.fits"); data = fill(2.0f0, 30, 30),
            err = fill(0.1f0, 30, 30), dq = zeros(Int16, 30, 30)))
    end
    end
    # the band limit, D θ / λ at the larger pixel axis
    @test band_limit("F160W") ≈ 2.4 * deg2rad(0.1354 / 3600) / 1.3854e-6 && round(band_limit("F160W"); digits = 2) == 1.14
    @test_throws "WFC3IR.band_limit knows the filters" band_limit("F606W")
end

@testset "WFC3/IR encircled energy and aperture correction" begin
    ee_file = joinpath(@__DIR__, "data", "ir_ee_corrections.txt")      # STScI's table, the registry's WFC3IR_EE
    @test encircled_energy(ee_file, "F160W", 1.3) == 0.935 && encircled_energy(ee_file, "F160W", 6.0) == 1
    @test encircled_energy(ee_file, "F160W", 1.65) ≈ (0.935 + 0.966) / 2                     # linear between 1.3" and 2.0"
    @test_throws "covers radii 0.13 to 6.0 arcsec, not 7.0" encircled_energy(ee_file, "F160W", 7.0)
    @test_throws "has no band F606W" encircled_energy(ee_file, "F606W", 1.0)
    mktempdir() do dir
        cp(ee_file, joinpath(mkpath(joinpath(dir, "wfc3ir")), "WFC3IR_EE.txt"))         # the cache, as reference_file keeps it
        withenv("CROWDPHOT_CACHE_WRITABLE" => dir, "CROWDPHOT_CACHE_READONLY" => nothing) do
            # an image with WFC3/IR's rectangular pixels on the sky, 0.1209" (y) x 0.1354" (x), the same everywhere
            sy, sx = 0.1209, 0.1354
            linear(sy, sx) = (y, x) -> (150.0 + x * sx / 3600, y * sy / 3600)
            img = (; band = "F160W", reference_set = "wfc3ir_v1", ny = 100, nx = 100, to_sky = linear(sy, sx))
            @test all(CrowdPhot._pixel_scales(img.to_sky, 30.0, 40.0) .≈ (sy, sx))
            R = CrowdPhot.WFC3IR.NORM_RADIUS                  # 5.5 px at the pixel-area map's reference scale, 0.128243"
            @test R ≈ 5.5 * 0.128243
            ee = encircled_energy(ee_file, "F160W", R)
            # a flat ePSF of 61 x 61 samples at oversampling 4 (7.5 px from its center to its edge); its light within the
            # circle of R" on the sky, by exact overlap: the ellipse's area in native px, π R² / (sy sx), times its value
            within(d) = d[31, 31] * π * R^2 / (sy * sx)
            psf = CrowdPhot.PSF.ImagePSF(fill(1.0, 61, 61); oversampling = 4, normalize = true)
            c = calibrate_psf(psf, img; offline = true)
            @test within(c.psf.data) ≈ ee && only(c.calibration.node_scale) ≈ ee / within(psf.data)
            @test c.calibration.radius == R && c.calibration.encircled_energy == ee && c.calibration.table == "WFC3IR_EE"
            @test c.psf.origin == psf.origin && c.psf.oversampling == psf.oversampling
            # unequal oversampling along x and y: each sample's cell measured on the sky, the same light within the circle
            ca = calibrate_psf(CrowdPhot.PSF.ImagePSF(fill(1.0, 61, 61); oversampling = (2, 4), normalize = true), img; offline = true)
            @test CrowdPhot._light_within(ca.psf, R; scale = (sy, sx)) ≈ ee && CrowdPhot._light_within(CrowdPhot.PSF.ImagePSF(fill(1.0, 61, 61); oversampling = (2, 4)), 5.5) ≈ π * 5.5^2
            # undone by the inverse factors
            @test CrowdPhot.PSF.scale_nodes(c.psf, inv.(c.calibration.node_scale)).data ≈ psf.data
            # a grid's nodes, each scaled on its own; the dispatcher calls the loader's calibration, and other loaders have none
            nodes = [CrowdPhot.PSF.ImagePSF(fill(v, 61, 61); oversampling = 4) for v in (1.0, 2.0, 3.0, 4.0)]
            g = CrowdPhot.PSF.GriddedPSFModel(nodes, [1.0, 1.0, 50.0, 50.0], [1.0, 50.0, 1.0, 50.0])
            cg = CrowdPhot.calibrate_psf(g, img; loader = :wfc3ir)
            @test all(n -> within(n.data) ≈ ee, cg.psf.psfs) && cg.calibration.node_scale ≈ ee ./ within.(getfield.(nodes, :data)) && cg.psf.grid_x == g.grid_x
            @test CrowdPhot.calibrate_psf(g, img; loader = :generic_fits) == (; psf = g, calibration = nothing)
            @test_throws DimensionMismatch CrowdPhot.PSF.scale_nodes(g, [1.0, 2.0])
            # pixels that grow along y (0.1209" at y = 0, 1% larger by y = 100): each node measured in its own scales, so
            # equal nodes at different y get different factors
            grow = (y, x) -> (150.0 + x * sx / 3600, (sy * y + sy * 0.01 * y^2 / 200) / 3600)
            g2 = CrowdPhot.PSF.GriddedPSFModel([CrowdPhot.PSF.ImagePSF(fill(1.0, 61, 61); oversampling = 4) for _ in 1:4], [1.0, 1.0, 100.0, 100.0], [1.0, 100.0, 1.0, 100.0])
            c2 = calibrate_psf(g2, merge(img, (; to_sky = grow)); offline = true)
            expect = [ee / (π * R^2 / prod(CrowdPhot._pixel_scales(grow, y, x))) for (y, x) in zip(g2.grid_y, g2.grid_x)]
            @test c2.calibration.node_scale ≈ expect && isapprox(c2.calibration.node_scale[3] / c2.calibration.node_scale[1], 1.01; rtol = 1e-3)
            # a stamp that does not reach the circle (R / 0.1209" = 5.83 px along y, R / 0.1354" = 5.21 px along x)
            @test_throws "the PSF's stamp reaches 2.5 x 2.5 px (y x) from its center, less than the 5.83 x 5.21 px of the 0.7053\" circle WFC3/IR's PSFs are calibrated within" calibrate_psf(CrowdPhot.PSF.ImagePSF(fill(1.0, 21, 21); oversampling = 4), img; offline = true)
            # and a stamp large enough whose center is off its middle, so the circle would be clipped on one side
            @test_throws "the PSF's stamp reaches 2.25 x 7.5 px (y x) from its center" calibrate_psf(CrowdPhot.PSF.ImagePSF(fill(1.0, 61, 61); oversampling = 4, origin = (y = 10.0, x = 31.0)), img; offline = true)
            # a stamp shorter along x than along y holds the circle when each axis reaches its half-width (7.5 x 5.5 px)
            @test calibrate_psf(CrowdPhot.PSF.ImagePSF(fill(1.0, 61, 45); oversampling = 4), img; offline = true).calibration.radius == R
            # the default PSF is fetched as any reference file: offline, a missing one is an error naming it
            @test_throws "the reference file STDPSF_WFC3IR_F160W (STDPSF_WFC3IR_F160W.fits) is not in CrowdPhot's cache" default_psf("F160W"; offline = true)
            @test_throws "the reference set wfc3ir_v1 has no PSF for the band F126N" default_psf("F126N")
        end
    end
end
