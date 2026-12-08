# Fixtures for the bootstrap tests: a sparse field of bright stars on a grid (well isolated), rendered with a known
# tabulated PSF that has wings, in `nimg` dithers of one band.
using CrowdPhot
using CrowdPhot.Joint
using CrowdPhot.PSF: CircularGaussianPRF, ImagePSF, GriddedPSFModel, evaluate, core_fwhm
using StableRNGs: StableRNG
const J = CrowdPhot.Joint

affine_sky(frame, ang, t) = (A = [cosd(ang) -sind(ang); sind(ang) cosd(ang)]; (y, x) -> (uv = A * [y, x] .+ t; grid_to_world(frame, uv[1], uv[2])))

"A tabulated PSF (oversampling `os`, half-width `R` native px): a pixel-integrated Gaussian core plus a broad wing."
function winged_psf(; fwhm = 2.0, wing = 0.06, wing_fwhm = 6.0, os = 4, R = 12)
    n = 2R * os + 1; c = (n + 1) / 2
    core = CircularGaussianPRF(y = c, x = c, fwhm = fwhm * os, flux = os^2 * (1 - wing), bkg = 0)
    halo = CircularGaussianPRF(y = c, x = c, fwhm = wing_fwhm * os, flux = os^2 * wing, bkg = 0)
    return ImagePSF([evaluate(core, i, j) + evaluate(halo, i, j) for i in 1:n, j in 1:n]; oversampling = os)
end

"""
`nimg` dithers (rotated, offset) of one band, each `npix` x `npix` px, of stars on a jittered 14 px grid rendered with
`truth` out to `rad` px, sky 20, Gaussian noise of the sky's and the stars' Poisson variance (the weights its inverse),
carrying the PSF `start`; `origin` sets each image's window origin.
"""
function boot_field(; truth = winged_psf(), start = CircularGaussianPRF(y = 0, x = 0, fwhm = 1.6, flux = 1, bkg = 0), nimg = 1,
                    seed = 7, flux = 2e5, origin = (0, 0), sky = 20.0, extra = zeros(3, 0), npix = 120, rad = 12)
    frame = TanGrid(80.0, -69.0, 0.11, npix + 40, npix + 40); rng = StableRNG(seed)
    g = [(u, v) for u in 30.0:14:(npix + 10), v in 30.0:14:(npix + 10)]
    θ = reduce(hcat, [[u + 3 * (rand(rng) - 0.5), v + 3 * (rand(rng) - 0.5), flux * exp(0.6 * randn(rng))] for (u, v) in vec(g)])
    θ = hcat(θ, extra)
    specs = [(0.0, [20.0, 22.0]), (31.0, [26.0, 15.0]), (57.0, [24.0, 27.0]), (83.0, [29.0, 19.0])][1:nimg]
    mk(p) = [JointImage(zeros(npix, npix), fill(1 / sky, npix, npix), p, affine_sky(frame, a, t); band = :A, origin) for (a, t) in specs]
    sct = JointScene(mk(truth), frame)
    rt = J.RadiusTable(sct, fill(truth, nimg), [ones(npix, npix) for _ in 1:nimg]; model_rad = rad, fit_rad = 3, model_rad_max = rad)
    model = zeros(length(sct.data)); J.render!(model, sct, θ, J.footprint(sct, θ, rt))
    imgs = map(enumerate(mk(start))) do (e, im)
        var = sky .+ max.(J.image_view(sct, model, e), 0.0)
        JointImage(J.image_view(sct, model, e) .+ sky .+ sqrt.(var) .* randn(rng, npix, npix), 1 ./ var, start, im.to_sky; band = :A, origin)
    end
    return (; frame, imgs, θ, truth)
end
