```@meta
CurrentModule = CrowdPhot.Joint
```

# [PSF Bootstrap](@id joint_bootstrap)

[`bootstrap_psf`](@ref) builds an effective PSF (ePSF) from the stars of the images themselves, starting from a PSF
that only needs to be good enough to find them. It selects bright, isolated stars on the stellar locus, stacks them
into a median ePSF, and then refines that ePSF by least squares: the PSF's samples and every star's position and flux
are fitted together, and the background is re-estimated after each step. With `nodes = (ny, nx)` it builds a
spatially varying ePSF, a [`GriddedPSFModel`](@ref CrowdPhot.PSF.GriddedPSFModel) whose nodes are fitted jointly.

This page describes how the spatially varying build works, how to choose a grid, and what our tests on simulated and
real Roman images show about its accuracy, including the pixel-phase bias and the centering convention that matter
for astrometry. The function's arguments are documented in its docstring.

## Spatially varying builds

Every node starts as the median ePSF, and the refinement fits all nodes at once. A star's model is the bilinear blend
of the four nodes at the corners of its grid cell, weighted by its distance to each, which is exactly how a
`GriddedPSFModel` is evaluated. The least-squares problem therefore fits the same model that photometry will use.

Each node is constrained only by the stars near it. A star's cutout in one image counts toward its cell's four
nodes by its bilinear weights, so a star seen in six dithered images counts six times. `report.nodes.weighted_count`
gives the total per node. In our simulations:

- a 2 x 2 grid improved on a constant ePSF from about 12 cutouts per node on average;
- a 3 x 3 grid improved on a 2 x 2 grid from about 50 cutouts per node;
- where the PSF did not vary at all, a 2 x 2 grid cost about 10% in held-out χ² at 12 cutouts per node, a few
  percent at 30, and under 1% from about 100.

The node prior controls how far each node may move away from the median. Its width has two parts, a fraction of the
reference's value at each sample (`node_prior_width`) and a floor proportional to the reference's peak
(`prior_floor`). In the core the fraction dominates, and in the wings the floor does, so a smaller floor holds the
wings of the nodes closer to the median. With more than one node the builder uses `node_prior_width = 0.05`, wider
than the refinement's default, because every node starts from the same median and must move by the whole spatial
variation. It uses `prior_floor = 3e-4`, lower than the default, so that sparsely covered nodes do not follow the
noise in their wings. Both can be overridden through `refine_kw`.

If you are unsure whether your data support a grid, set `check_constant = true` together with `reserve_frac > 0`.
The builder then also builds a constant ePSF from the same stars, reports its held-out score as
`report.heldout.constant`, and warns if the grid scores worse. The result is the grid you asked for either way.

## Tests on simulated images

The simulations are full 4088 x 4088 Roman F146 images whose true PSF is a 3 x 3 CRDS ePSF grid, for two detectors
whose PSFs vary by different amounts. Stars are drawn from a luminosity function, and those below S/N 3 are replaced
by their mean light added to the sky. Each build is compared with the truth on a 5 x 5 grid of positions across the
detector, and with a constant build on reserved stars.

We measure the spatial variation recovered in the core (within 3 px) as one minus the summed absolute difference
between the build's and the truth's departures from their own detector averages, over the truth's. One is a perfect
recovery and zero recovers nothing. With one image and a 2 x 2 grid:

| PSF stars | Cutouts per node | Core variation recovered | Held-out χ², 2 x 2 over constant | Cost where the PSF is constant |
|----------:|-----------------:|-------------------------:|---------------------------------:|-------------------------------:|
| ~50       | ~12              | 47–66%                   | 0.47–0.74                        | 11–14%                         |
| ~130      | ~32              | 69–77%                   | 0.36–0.54                        | 0.5–4%                         |
| ~480      | ~120             | 83–86%                   | 0.40–0.47                        | 0.3%                           |

With six sub-pixel dithers, about 75 PSF stars (about 110 cutouts per node) recovered 84–86% of the core variation
at a cost of 0.2% where the PSF was constant. In these tests, whose stars were spread over the detector and whose
dithers spread them over the sub-pixel phases, what limited a grid was the number of cutouts per node, not the number
of stars. Repeated images at the same position and phase would add cutouts without adding as much information.

The wings are harder. Below a few hundred cutouts per node, the differences between a 2 x 2 grid's nodes in the
wings are larger than the truth's, even with the lower floor, so most of the wings' spatial variation there is noise.
Their error against the truth is still about the same as a constant build's. The core, which dominates the
photometry, is recovered well.

## Tests on real images

On six dithered F146 exposures of one detector in a crowded field, a 2 x 2 build lowered the median held-out χ² of
the reserved stars to 0.63 of a constant build's with one exposure (433 PSF stars) and to 0.72 with all six (538 PSF
stars, 2938 cutouts). With all six, it was better than the constant build in every ninth of the detector. A 3 x 3
build was no better than the 2 x 2.

The build's spatial variation agreed in size with the CRDS ePSF grid for those images, but pointed the opposite way
(a correlation of −0.65). That CRDS file was made with STPSF 2.0.0, whose WFI field variation is rotated 180°
(corrected in STPSF 2.3.1). Rotated 180°, the CRDS grid correlated +0.65 to +0.72 with the build. Given no
information about orientation, the builder recovered the direction of the corrected model. A CRDS ePSF made with an
older STPSF is therefore a poor reference for spatial variation.

## Pixel-phase bias

A star's pixel phase φ is the offset of its position from the nearest pixel center, between −0.5 and 0.5 px.
Because the stars that build an ePSF are measured with that same ePSF, the ePSF's sub-pixel structure and the stars'
positions can trade off against each other. A build can then converge to an ePSF that places stars with an error
b(φ) that depends on their phase, the pixel-phase bias of [Anderson2000](@citet).

With one image the trade-off is nearly exact. Move every star by an amount b(φ) that depends only on its pixel phase,
and shift the ePSF's samples at each sub-pixel phase by the same amount. In one image, each star is seen at only its own
phase, so the predicted pixels barely change. In a simulated test, shifts of up to 30 mpx raised the χ² of the fit by
about 54,000 with the true PSF, but only by about 3,900 with the shifted ePSF, and a fitted ePSF would close more of the
gap. One image's pixels therefore cannot determine the bias. It has to come from a constraint outside them, such as a
smoothness prior on the ePSF, positions known before the ePSF is built, or dithers that show each star at several
phases.

To measure b(φ), we fitted the stars of a simulated image with each ePSF held fixed and binned their position errors
by true phase, after removing each image's mean offset and gradient. The first harmonic of the bias,
b(φ) ≈ A sin 2πφ + B cos 2πφ, summarizes it. With one image and about 480 PSF stars:

| ePSF              | Largest of A and B in either axis | Position scatter |
|-------------------|----------------------------------:|-----------------:|
| the true PSF      | 0.2 mpx (± 0.3)                   | 4.4 mpx          |
| the median ePSF   | 26 mpx                            | 26–34 mpx        |
| the constant build| 1.0 mpx                           | 4.7–5.1 mpx      |
| the 2 x 2 build   | 0.7 mpx                           | 4.7 mpx          |

The median ePSF is strongly biased: it is stacked from samples placed on the nearest cell of its grid, and each
star's centroid is refit against it independently. The refinement removes that bias without any reference frame,
through its band prior (`band_limit`). Shifting the sub-pixel phases against each other puts power at spatial
frequencies beyond the optics' cutoff, which the true PSF does not have and the prior penalizes. These builds used
the band prior. Without it, the same single-image builds had a bias of 20–30 mpx and four to seven times the position
scatter. [`bootstrap_psf`](@ref) applies no band prior by default (`band_limit = nothing`), so pass `band_limit`
whenever positions matter; for Roman, [`CrowdPhot.Roman.band_limit`](@ref) gives it, and the command-line pipeline
sets it. These simulations favor the builder, though: the true PSF is a CRDS table close to what the ePSF can
represent, and they include no intrapixel sensitivity variations.

A histogram of the fitted phases, which should be flat for stars at random positions, is a weak test. The bias makes
the density proportional to 1/(1 + b′(φ)), so a bias that varies with phase shows, but a constant offset and position
errors that vary across the detector leave it flat. The mean ⟨cos 2πφ⟩ of the fitted phases summarizes it: about −πA,
it does not see B to first order. With a few hundred stars its noise corresponds to about 10 mpx, ten times the bias
measured above.

In a joint fit of several images, each star has one position shared by all of them. Dithers that place a star at
phases half a pixel apart cancel the first harmonic of the bias in that shared position: a half-pixel shift reverses
the sign of both sin 2πφ and cos 2πφ. With six such dithers, the median ePSF placed stars with a bias of up to 10 mpx
in each image fitted alone, but under 1 mpx in the joint fit. A joint catalog from such dithers is therefore less
sensitive to a residual pixel-phase bias than single-image positions are. The cancellation is only partial when the
dither offsets drift across the detector or a star is missing from some images.

With six random sub-pixel dithers, which cancel nothing by design, the median ePSF's bias in the joint fit fell only
from up to 11 mpx to 2 mpx, but the builds' stayed below 0.3 mpx: in these tests, the builds did not rely on the
half-pixel pattern's cancellation.

With several images, the builder also needs their maps to the sky to agree. With six dithers and exact maps, the
builds' bias was below 0.2 mpx in A and B, and within 1.5 mpx at any phase. When each image's map was off by a smooth
error (an offset and a gradient across the detector) of about 40 mpx rms, it rose to about 3 mpx, and with about
100 mpx to about 7 mpx: the ePSF absorbs part of the inconsistency between the images. The joint positions also gained a phase-dependent error of the
same size, even with the true PSF, because an undersampled star's position is measured more precisely at some phases
than at others, so the joint fit averages the maps' errors with weights that depend on phase. A single image needs no
map and is immune to both effects. To build from several images, register their maps well first, to about 0.01 px.
[`bootstrap_psf`](@ref) reports how far each image's own view of the PSF stars sits from their shared positions
(`report.image_offsets`) and warns above 10 mpx. In the simulations above it read under 1 mpx with exact maps and
followed the injected errors otherwise; because the ePSF absorbs part of a disagreement, it understates it.

## Centering and astrometry

A star's fitted position depends on where the ePSF's center is defined. The data cannot determine it: moving an ePSF
by some offset and every star by the opposite offset leaves the model unchanged. [`bootstrap_psf`](@ref) takes the
center from the median ePSF, which is centered on its center of light. Positions measured with a built ePSF are
therefore offset from those measured with another ePSF, such as the CRDS ePSF that a Roman image's astrometric
calibration was made with; on the real images above, by about 0.1 px. If you need positions on an existing
astrometric calibration, refit at least its offset and linear terms with positions measured with the built ePSF.

A gridded build has a center for each node, and they must agree for positions to be consistent across the detector.
If each node kept its own center of light, the centers would drift apart with the nodes' wings. On simulated images
whose true PSF was a CRDS 3 x 3 grid, that left a position error varying across the detector of about 20 mpx rms in
one axis and 9 mpx in the other. With nodes at an even oversampling, the builder instead holds each node's core: every
node keeps the median's differences between the samples half a pixel either side of its center
(`gauge = :equal_split` in the refinement), so all nodes place stars alike, and the error fell to 1–2 mpx. The drift is almost
all an affine field across the detector, so refitting the calibration's linear terms also removes most of it, to about
2 mpx. At an odd oversampling the builder cannot hold the cores, warns, and that refit is the remedy.
