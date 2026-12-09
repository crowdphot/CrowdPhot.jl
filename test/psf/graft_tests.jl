using CrowdPhot.PSF: ImagePSF, GriddedPSFModel, graft_psf, bicubic_interpolate
using Test

# a profile with a core and an extended halo, and an angular pattern (four spikes along the axes) to test orientation
prof(dy, dx) = (r = hypot(dy, dx); exp(-r^2 / 2) + 1e-3 / (1 + r^2) * (1 + 0.8 * cos(4 * atan(dy, dx))^8))
# a table of half-width R px at oversampling 4, the profile centered at (cy, cx) native px from the center sample
table(R; a = 1.0, cy = 0.0, cx = 0.0, f = prof) =
    (h = 4R; ImagePSF([a * f((i - h - 1) / 4 - cy, (j - h - 1) / 4 - cx) for i in 1:(2h + 1), j in 1:(2h + 1)];
                      origin = (y = h + 1 + 4cy, x = h + 1 + 4cx), oversampling = 4))

@testset "graft_psf: the core within radius, the matched wings beyond, the blend between" begin
    core = table(10); wings = table(40; a = 3.0)                   # the wings: the same PSF, three times as bright
    g = graft_psf(core, wings; radius = 9, extent = 30)
    @test size(g.data) == (2 * (4 * 30 + 2) + 1, 2 * (4 * 30 + 2) + 1) && g.oversampling == (4, 4)
    oy, ox = Int(g.origin.y), Int(g.origin.x)
    d∞(i, j) = max(abs(i - oy), abs(j - ox)) / 4
    truth(i, j) = prof((i - oy) / 4, (j - ox) / 4)
    # the same PSF on both sides: the default (:ee) and the edge match both recover the scale 1/3, the model the profile
    @test maximum(abs(g.data[i, j] - truth(i, j)) for i in axes(g.data, 1), j in axes(g.data, 2)) < 1e-12
    ge = graft_psf(core, wings; radius = 9, extent = 30, scale = :edge)
    @test maximum(abs(ge.data[i, j] - truth(i, j)) for i in axes(g.data, 1), j in axes(g.data, 2)) < 1e-12
    # the core's samples are kept within radius, its normalization with them
    ci, cj = Int(core.origin.y), Int(core.origin.x)
    @test all(g.data[oy + a, ox + b] == core.data[ci + a, cj + b] for a in -36:36, b in -36:36)
    # a numeric scale sets the wings directly: beyond radius + blend, scale × wings
    g2 = graft_psf(core, wings; radius = 9, extent = 30, scale = 0.5)
    @test g2.data[oy, ox + 80] ≈ 0.5 * wings.data[Int(wings.origin.y), Int(wings.origin.x) + 80]
    # the blend is linear in the square distance, core weight 1 at radius and 0 at radius + blend
    w(d) = clamp((9.5 - d) / 0.5, 0, 1)
    @test g2.data[oy, ox + 37] ≈ w(37 / 4) * core.data[ci, cj + 37] + (1 - w(37 / 4)) * 0.5 * wings.data[Int(wings.origin.y), Int(wings.origin.x) + 37]
    @test g2.data[oy + 37, ox + 37] ≈ w(37 / 4) * core.data[ci + 37, cj + 37] + (1 - w(37 / 4)) * 0.5 * wings.data[Int(wings.origin.y) + 37, Int(wings.origin.x) + 37]
    # a wider blend, also continuous
    g3 = graft_psf(core, wings; radius = 8, blend = 2, extent = 20)
    o3 = Int(g3.origin.y)
    @test maximum(abs(g3.data[i, j] - prof((i - o3) / 4, (j - o3) / 4)) for i in axes(g3.data, 1), j in axes(g3.data, 2)) < 1e-12
end

@testset "graft_psf: the scale by the light within radius (:ee)" begin
    # the same PSF on both sides: :ee recovers the scale exactly, as :edge does
    core = table(10); wings = table(40; a = 3.0)
    g = graft_psf(core, wings; radius = 9, extent = 30, scale = :ee); oy = Int(g.origin.y)
    @test maximum(abs(g.data[i, j] - prof((i - oy) / 4, (j - oy) / 4)) for i in axes(g.data, 1), j in axes(g.data, 2)) < 1e-12
    # a core whose outermost samples are off (its last pixel 30% high): :edge follows them, :ee does not
    bad = table(10; f = (dy, dx) -> prof(dy, dx) * (max(abs(dy), abs(dx)) >= 9 ? 1.3 : 1.0))
    ge = graft_psf(bad, wings; radius = 9, extent = 30, scale = :edge); gee = graft_psf(bad, wings; radius = 9, extent = 30)
    @test ge.data[oy, oy + 100] ≈ 1.3 * prof(0, 25) rtol = 1e-10
    @test gee.data[oy, oy + 100] ≈ prof(0, 25) rtol = 1e-3
end

@testset "graft_psf: a circular join" begin
    # a core known only within a circle of 9.5 px (zero beyond): the circular join and match use only that circle
    core = table(10; f = (dy, dx) -> hypot(dy, dx) <= 9.5 ? prof(dy, dx) : 0.0); wings = table(40; a = 2.0)
    g = graft_psf(core, wings; radius = 9, extent = 30, shape = :circle)
    oy = Int(g.origin.y)
    @test maximum(abs(g.data[i, j] - prof((i - oy) / 4, (j - oy) / 4)) for i in axes(g.data, 1), j in axes(g.data, 2)) < 1e-12
    # square and matched at the join, the zeroed corners enter the match and the join
    gs = graft_psf(core, wings; radius = 9, extent = 30, scale = :edge)
    @test gs.data[oy, oy + 100] < 0.99 * prof(0, 25) && gs.data[oy + 36, oy + 36] == 0   # at 9 px square, r = 12.7: the core's zero
    @test_throws "shape must be :square or :circle" graft_psf(core, wings; radius = 9, extent = 30, shape = :disk)
    # ee_radius: the light matched within another circle (here the core's whole 9.5 px)
    g2 = graft_psf(core, wings; radius = 7, blend = 2, extent = 30, shape = :circle, ee_radius = 9.5)
    @test g2.data[oy, oy + 100] ≈ prof(0, 25) rtol = 1e-10
    @test_throws "ee_radius must be positive and within the core's reach" graft_psf(core, wings; radius = 9, extent = 30, ee_radius = 11)
    # the circle must lie within the output too (the light is summed over its samples)
    @test_throws "and extent (8.5 px)" graft_psf(core, wings; radius = 7, blend = 1, extent = 8.5, shape = :circle, ee_radius = 9)
end

@testset "graft_psf: a core of another shape, and the element type" begin
    # a core 20% narrower in its halo than the wings: edge-matched, the model is continuous at the join
    core = table(10; f = (dy, dx) -> prof(1.2dy, 1.2dx)); wings = table(40)
    g = graft_psf(core, wings; radius = 9, extent = 30, scale = :edge)
    oy = Int(g.origin.y); row = g.data[oy, :]
    jump = abs(row[oy + 38] - row[oy + 37]) / abs(row[oy + 37] - row[oy + 36])     # the step across the blend's end
    @test jump < 3
    @test sum(g.data) > sum(core.data)                     # the wings add light; the core keeps its own
    c32 = ImagePSF(Float32.(core.data); origin = map(Float32, core.origin), oversampling = 4)
    @test eltype(c32.data) == Float32 && eltype(graft_psf(c32, wings; radius = 9, extent = 20).data) == Float32
end

@testset "graft_psf: the wings' origin may differ, interpolated onto the core's samples" begin
    # the wings' profile is off its table's center sample by a fraction of a sample, its origin set to its true center
    core = table(10); wings = table(40; cy = 0.13, cx = -0.07)
    g = graft_psf(core, wings; radius = 9, extent = 30, scale = 1.0)
    oy, ox = g.origin.y, g.origin.x
    # beyond the blend, the wings evaluated at the core's sample offsets: the profile there, to the interpolation's error
    err = maximum(abs(g.data[i, j] - prof((i - oy) / 4, (j - ox) / 4)) for i in axes(g.data, 1), j in axes(g.data, 2)
                  if max(abs(i - oy), abs(j - ox)) / 4 >= 10)
    @test err < 1e-7
    # a core off its center sample: the output keeps its origin's fractional part
    c2 = table(10; cy = 0.25); g2 = graft_psf(c2, wings; radius = 9, extent = 30, scale = 1.0)
    @test g2.origin.y - floor(g2.origin.y) == c2.origin.y - floor(c2.origin.y)
end

@testset "graft_psf: GriddedPSFModel nodes, each with its own scale" begin
    nodes = [table(10; a = a) for a in (1.0, 2.0, 0.5, 1.5)]
    g = GriddedPSFModel(nodes, [100.0, 100.0, 300.0, 300.0], [100.0, 300.0, 100.0, 300.0])
    wings = table(40)
    gg = graft_psf(g, wings; radius = 9, extent = 30)
    @test gg isa GriddedPSFModel && gg.grid_y == g.grid_y && gg.grid_x == g.grid_x
    o = Int(gg.psfs[1].origin.y)
    for (k, a) in enumerate((1.0, 2.0, 0.5, 1.5))           # each node's wings at its own level
        @test gg.psfs[k].data[o, o + 100] ≈ a * prof(0, 25) rtol = 1e-10
    end
end

@testset "graft_psf: the wings' orientation" begin
    # an asymmetric pattern: spikes along y only; wings transposed (spikes along x) are flagged, the right ones are not
    fy(dy, dx) = (r = hypot(dy, dx); exp(-r^2 / 2) + 1e-3 / (1 + r^2) * (1 + 2 * exp(-(dx / 0.3)^2)))
    core = table(10; f = fy)
    @test_logs graft_psf(core, table(40; f = fy); radius = 9, extent = 20)
    @test_logs (:warn, r"better transposed") match_mode = :any graft_psf(core, table(40; f = (dy, dx) -> fy(dx, dy)); radius = 9, extent = 20)
end

@testset "graft_psf: validation" begin
    core = table(10); wings = table(40)
    @test_throws "radius must be finite and positive" graft_psf(core, wings; radius = 0, extent = 20)
    @test_throws "blend must be finite and positive" graft_psf(core, wings; radius = 9, blend = 0, extent = 20)
    @test_throws "extent must be at least radius + blend" graft_psf(core, wings; radius = 9, extent = 9.2)
    @test_throws "scale must be :edge, :ee or a finite positive number" graft_psf(core, wings; radius = 9, extent = 20, scale = :ring)
    @test_throws "scale must be :edge, :ee or a finite positive number" graft_psf(core, wings; radius = 9, extent = 20, scale = -1)
    @test_throws "the core reaches 10.0 px from its center, less than radius + blend" graft_psf(core, wings; radius = 9.8, extent = 20)
    @test_throws "the wings reach" graft_psf(core, wings; radius = 9, extent = 40)
    w2 = ImagePSF(wings.data; origin = wings.origin, oversampling = 2)
    @test_throws "the wings' oversampling (2, 2) differs from the core's (4, 4)" graft_psf(core, w2; radius = 9, extent = 20)
    @test_throws "the wings sum to" graft_psf(core, table(40; f = (dy, dx) -> 0.0); radius = 9, extent = 20)
end
