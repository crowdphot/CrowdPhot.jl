import CrowdPhot
using CrowdPhot.Roman: projection_regions, projection_region, region_to_world, skycells, SKYCELL_NXY, SKYCELL_BORDER, SKYCELL_SCALE, SKYCELL_CORE,
    region_name, skycell_name, parse_skycell, skycell_at, skycell_frame, skycell_core
using CrowdPhot.Joint: grid_to_world
using CRDSClient: best_references, fetch_reference
using Test

# The bundled projection-region table and the skycell rules, against values read from the SKYCELLS reference
# (roman_wfi_skycells_0002.asdf).  With CROWDPHOT_TEST_SKYCELLS=true, CRDS must still select that file, and every
# one of its 8,045,034 skycells is checked against it (fetched with CRDSClient into $CRDS_PATH: 1.3 GB, once).

@testset "bundled projection regions" begin
    P = projection_regions()
    @test length(P) == 4058
    @test [r.index for r in P] == 0:4057
    @test first(P).skycell_start == 0 && last(P).skycell_end == 8045034
    @test all(P[k].skycell_end == P[k + 1].skycell_start for k in 1:(length(P) - 1))
    @test all(r -> r.orientat == 0 && r.x_tangent == (r.nx - 1) / 2 && r.y_tangent == (r.ny - 1) / 2, P)
    @test count(r -> r.dec_max == 90 || r.dec_min == -90, P) == 2
end

@testset "skycells of the region holding 1054 pointing 1" begin
    r = projection_region(268.5872, -28.5918)
    @test r.index == 2991 && r.ra_tangent == 270.0
    @test region_to_world(r, r.x_tangent, r.y_tangent) == (r.ra_tangent, r.dec_tangent)
    c = skycells(r)
    @test length(c) == r.skycell_end - r.skycell_start == 1978
    @test c.name[1:2] == ["270m27x29y27", "270m27x29y28"]
    # 21 cells west of the tangent point (roman_wfi_skycells_0001 named it 270m27x50y29)
    k = findfirst(==("270m27x71y50"), c.name)
    @test k == 1956 && (c.i[k], c.j[k]) == (21, 0)    # 1955 0-based in the file's region slice
    @test (c.x_tangent[k], c.y_tangent[k]) == (-98300.5, 2499.5)
    @test c.ra_center[k] ≈ 268.26457673661304 atol = 1e-11
    @test c.dec_center[k] ≈ -27.475665122431217 atol = 1e-11
    @test all(isapprox.((c.ra_corn1[k], c.dec_corn1[k]), (268.307005817775, -27.514369769709532); atol = 1e-11))
    @test all(isapprox.((c.ra_corn3[k], c.dec_corn3[k]), (268.2221789775288, -27.43694900965203); atol = 1e-11))
    @test c.orientat[k] == 1.73542320728302f0
    # +x west, +y north (vparity -1)
    @test c.ra_corn2[k] < c.ra_corn1[k] && c.dec_corn4[k] > c.dec_corn1[k]
    @test skycells(projection_regions()[1]).name[1:2] == ["135p90x25y49", "135p90x25y50"]
end

@testset "skycell names, lookup, and region frames" begin
    r = projection_region(268.5872, -28.5918)
    c = skycells(r)
    @test region_name(r) == "270m27"
    @test parse_skycell("270m27x71y50") == (r, 21, 0) && parse_skycell("270m27x50y51") == (r, 0, 1)
    @test all(n -> skycell_name(parse_skycell(n)...) == n, c.name[1:97:end])
    @test_throws "is not a skycell name" parse_skycell("270m27x5y29")
    @test_throws "no projection region is named" parse_skycell("271m27x50y29")
    # each cell's center lies in that cell, found from far away (no hint) and from a neighbor's region (a hint); a cell on the
    # region's edge exists when a corner of its core is inside, so its center can be the next region's (and its cell's)
    inside = [k for k in 1:131:length(c) if CrowdPhot.Roman._in_region(r, c.ra_center[k], c.dec_center[k])]
    @test length(inside) > 10
    for k in inside
        @test skycell_at(c.ra_center[k], c.dec_center[k]) == (r, c.i[k], c.j[k])
        @test skycell_at(c.ra_center[k], c.dec_center[k]; hint = projection_regions()[1]) == (r, c.i[k], c.j[k])
    end
    k = findfirst(m -> !CrowdPhot.Roman._in_region(r, c.ra_center[m], c.dec_center[m]), eachindex(c.name))
    r2, i2, j2 = skycell_at(c.ra_center[k], c.dec_center[k])
    @test r2.index != r.index && skycell_name(r2, i2, j2) != c.name[k]
    # near a high-declination region's edge, a core can meet the region with no corner inside, and the skymap has no such
    # cell: the point is in a neighboring region's cell (000p76's would-be x67y76 here)
    r3, i3, j3 = skycell_at(354.385, 77.37839899913209)
    @test CrowdPhot.Roman.region_name(r3) != "000p76" && skycell_name(r3, i3, j3) in skycells(r3).name
    @test CrowdPhot.Roman.region_name(projection_region(354.385, 77.37839899913209)) == "000p76"
    for n in (2400, 2064)
        f = skycell_frame(r, n)
        @test f.scale * n ≈ SKYCELL_CORE
        for k in 1:211:length(c)
            i, j = c.i[k], c.j[k]
            rows, cols = skycell_core(r, n, i, j)
            @test length(rows) == length(cols) == n
            @test all(isapprox.(grid_to_world(f, (first(rows) + last(rows)) / 2, (first(cols) + last(cols)) / 2), (c.ra_center[k], c.dec_center[k]); atol = 1e-9))
            # the core's south-east corner: cell pixel (border - 1/2) on both axes, the frame's row below and column left of it
            x0, y0 = CrowdPhot.Roman._cell_origin(r, i, j)
            @test all(isapprox.(grid_to_world(f, first(rows) - 0.5, first(cols) - 0.5), region_to_world(r, x0 + SKYCELL_BORDER - 0.5, y0 + SKYCELL_BORDER - 0.5); atol = 1e-9))
            # neighbors' cores are adjacent: west (i + 1) is right, north is up
            @test first(skycell_core(r, n, i + 1, j)[2]) == last(cols) + 1 && first(skycell_core(r, n, i, j + 1)[1]) == last(rows) + 1
        end
    end
end

# --- the full check against the reference file ---

# ASDF block header at byte `i` (0-based) of `b`: data start (0-based), allocated and used sizes, compression.
function block_header(b, i)
    b[(i + 1):(i + 4)] == [0xd3, UInt8('B'), UInt8('L'), UInt8('K')] || error("no ASDF block at byte $i")
    be(T, o) = ntoh(reinterpret(T, b[(o + 1):(o + sizeof(T))])[1])
    hs = be(UInt16, i + 4)
    return (; data = i + 6 + Int(hs), alloc = Int(be(UInt64, i + 14)), used = Int(be(UInt64, i + 22)), compression = b[(i + 11):(i + 14)])
end

const SC_RECORD = 164   # name (16 UCS4), ra_center, dec_center (f8), orientat (f4), x_tangent, y_tangent, 8 corner coordinates (f8)

le(T, b, o) = ltoh(reinterpret(T, b[(o + 1):(o + sizeof(T))])[1])
ucs4(b, o) = String([Char(u) for u in reinterpret(UInt32, b[(o + 1):(o + 64)]) if u != 0])

if get(ENV, "CROWDPHOT_TEST_SKYCELLS", "false") == "true"
    @testset "every skycell against the SKYCELLS reference" begin
        # a far-future date selects the newest delivery: a new skycells file fails here, before the comparison
        sel = best_references(Dict("ROMAN.META.INSTRUMENT.NAME" => "WFI", "ROMAN.META.EXPOSURE.START_TIME" => "2100-01-01 00:00:00");
                              reftypes = ["skycells"], observatory = "roman")
        @test sel["skycells"] == CrowdPhot.Roman.SKYCELLS_REFERENCE == "roman_wfi_skycells_0002.asdf"
        path = fetch_reference(CrowdPhot.Roman.SKYCELLS_REFERENCE)
        b = read(path)
        first_block = findfirst([0xd3, UInt8('B'), UInt8('L'), UInt8('K')], b)
        tree = String(b[1:(first(first_block) - 1)])
        @test occursin("nxy_skycell: $SKYCELL_NXY", tree) && occursin("skycell_border_pixels: $SKYCELL_BORDER", tree)
        @test occursin("pixel_scale: $SKYCELL_SCALE", tree) && occursin("vparity: -1", tree)
        @test occursin("shape: [4058]", tree) && occursin("shape: [8045034]", tree)
        h0 = block_header(b, first(first_block) - 1)
        h1 = block_header(b, h0.data + h0.alloc)
        @test all(iszero, h0.compression) && all(iszero, h1.compression)
        @test h1.used == 8045034 * SC_RECORD
        bundled = read(joinpath(pkgdir(CrowdPhot), "data", "roman_wfi_skycells_0002_projection_regions.bin"))
        @test b[(h0.data + 1):(h0.data + h0.used)] == bundled

        P = projection_regions()
        n_count = Threads.Atomic{Int}(0); n_name = Threads.Atomic{Int}(0); n_tangent = Threads.Atomic{Int}(0); n_orient = Threads.Atomic{Int}(0)
        err_center = zeros(length(P)); err_corner = zeros(length(P)); err_orient = zeros(length(P))
        sep(ra1, dec1, ra2, dec2) = max(abs(rem(ra1 - ra2, 360, RoundNearest)) * cosd(dec2), abs(dec1 - dec2))
        Threads.@threads for k in eachindex(P)
            r = P[k]; c = skycells(r)
            if length(c) != r.skycell_end - r.skycell_start
                Threads.atomic_add!(n_count, 1); continue
            end
            for (m, s) in enumerate(r.skycell_start:(r.skycell_end - 1))
                o = h1.data + s * SC_RECORD
                ucs4(b, o) == c.name[m] || Threads.atomic_add!(n_name, 1)
                (le(Float64, b, o + 84), le(Float64, b, o + 92)) == (c.x_tangent[m], c.y_tangent[m]) || Threads.atomic_add!(n_tangent, 1)
                err_center[k] = max(err_center[k], sep(c.ra_center[m], c.dec_center[m], le(Float64, b, o + 64), le(Float64, b, o + 72)))
                ours = (c.ra_corn1[m], c.dec_corn1[m], c.ra_corn2[m], c.dec_corn2[m], c.ra_corn3[m], c.dec_corn3[m], c.ra_corn4[m], c.dec_corn4[m])
                for q in 1:4
                    err_corner[k] = max(err_corner[k], sep(ours[2q - 1], ours[2q], le(Float64, b, o + 100 + 16(q - 1)), le(Float64, b, o + 108 + 16(q - 1))))
                end
                # equal modulo 360 to Float32 rounding: the file holds floating-point residues (~1e-14) where the offset
                # is 0, and one polar cell at -225 for 135
                t = le(Float32, b, o + 80); d = abs(rem(Float64(c.orientat[m]) - t, 360, RoundNearest))
                err_orient[k] = max(err_orient[k], d)
                d <= eps(abs(t)) + 1e-12 || Threads.atomic_add!(n_orient, 1)
            end
        end
        println("skycells vs the reference: max center error $(maximum(err_center)) deg, corner $(maximum(err_corner)) deg, orientat $(maximum(err_orient)) deg")
        @test n_count[] == 0
        @test n_name[] == 0
        @test n_tangent[] == 0
        @test n_orient[] == 0
        @test maximum(err_center) < 1e-11
        @test maximum(err_corner) < 1e-11
    end
else
    @info "Skipping the check of every skycell against the SKYCELLS reference (1.3 GB); set CROWDPHOT_TEST_SKYCELLS=true to run it"
end
