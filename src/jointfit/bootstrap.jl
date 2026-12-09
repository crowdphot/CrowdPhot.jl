# The PSF bootstrap: an image's (or a set of same-band images') ePSF built from its own stars, before the stage's
# fit.  A detection pass with the start PSF; the bright, isolated stars on the stellar locus; a median ePSF stacked
# from their cutouts (fit_psf, smoothing chosen on half the stars); a second detection pass with it; then a warm-started
# fit whose PSF refinement, in builder mode (a window to the stamp, the band prior, several steps), refines it with the
# stars' neighbors modeled.

# The joint fitter's usable pixel (`JointScene`'s cleaning): finite data and a finite, positive weight.
_valid_pixel(d, w) = isfinite(d) && isfinite(w) && w > 0

# `x` with the fields `kw` changed, for the keyword-constructed option structs.
_with(x::T; kw...) where {T} = T(; (f => getfield(x, f) for f in fieldnames(T))..., kw...)

"""
    _locus_keep(v, mag, idx; side::Symbol, w::Integer, k::Real)

The locus cut of one statistic `v` over the candidates `idx`: each candidate's value against the running median
and scale (1.4826 MAD) of the `w` candidates nearest in magnitude `mag` among those whose value is finite.  `side`:
`:low` rejects values more than `k` scales below, `:high` above.  A non-finite value fails; a window of fewer than 5
values cannot judge and passes (counted); a zero-scale window (a constant locus) passes values equal to its median and
fails any departure on the cut's side.  Returns the kept candidates and the number that could not be judged.
"""
function _locus_keep(v, mag, idx; side::Symbol, w::Integer, k::Real)
    fin = filter(i -> isfinite(v[i]), idx)
    order = sortperm(mag[fin]); sorted = fin[order]; nf = length(sorted)
    pos = Dict(s => p for (p, s) in enumerate(sorted))
    keep = Int[]; unjudged = 0
    for i in idx
        isfinite(v[i]) || continue
        p = pos[i]; lo = clamp(p - w ÷ 2, 1, max(1, nf - w + 1)); win = v[sorted[lo:min(nf, lo + w - 1)]]
        if length(win) < 5
            push!(keep, i); unjudged += 1; continue
        end
        med = median(win); sc = 1.4826 * median(abs.(win .- med))
        d = v[i] - med
        ok = if sc > 0
            side === :low ? d / sc > -k : d / sc < k
        else
            abs(d) <= 1e-12 * max(1.0, abs(med)) || (side === :low ? d > 0 : d < 0)
        end
        ok && push!(keep, i)
    end
    return keep, unjudged
end

"""
    psf_star_candidates(catalog, images, maps, band; R, Rp, snr_min = 100, snr_max = Inf, iso_ratio = 30, iso_pad = 1.5,
                        k_mad = 3, locus_window = 25, max_masked = 0.25) -> (; chosen, entries, counts)

Selects the bootstrap's PSF stars from a run's `catalog` (its sources in `band`). This function is internal and its cuts may change.
A candidate must have S/N above `snr_min` and at most `snr_max`; at least one image in which its cutout of half-width `Rp` (the padded reference's, the exact
`floor`/`ceil` bounds `fit_psf` extracts) lies inside the image and at most the fraction `max_masked` of the pixels within
`R` (the box of side `2R + 1`) is invalid (data not finite, or a weight not finite and positive; the median build and
the refinement skip such pixels); and no source within `R + iso_pad` native px brighter than `1 / iso_ratio` of it (any
source, those above `snr_max` included).  Then the
stellar-locus cuts are applied (`_locus_keep`, `k_mad` scales, `locus_window` nearest in magnitude): sharpness (low side),
`log10(chisq)` (high side; the catalog's reduced χ², with `npix > 0`), and `compactness_core` (low side).  Positions are each image's own
array pixels (`maps[e]` gives the parent image's, less the image's `origin`).  `entries` lists each chosen star's
usable (image, y, x); `counts` the sources left after each cut and the stars each locus cut could not judge.
"""
function psf_star_candidates(catalog, images, maps, band::Symbol; R::Integer, Rp::Integer, snr_min::Real = 100, snr_max::Real = Inf,
        iso_ratio::Real = 30, iso_pad::Real = 1.5, k_mad::Real = 3, locus_window::Integer = 25, max_masked::Real = 0.25)
    0 <= max_masked < 1 || throw(ArgumentError("max_masked must be in [0, 1), got $max_masked"))
    nmax = floor(Int, max_masked * (2R + 1)^2)
    col(k) = Float64.(getproperty(catalog, k)); pb(k) = col(Symbol(k, :_, band))
    u = col(:u); v = col(:v); N = length(u)
    flux = pb(:flux); snr = flux ./ pb(:flux_err)
    mag = [f > 0 ? -2.5log10(f) : NaN for f in flux]
    npix = pb(:npix); rchi = [n > 0 && c > 0 ? log10(c) : NaN for (c, n) in zip(pb(:chisq), npix)]   # chisq is already per dof
    sharp = col(:sharpness); compact = col(:compactness_core)
    # each source's usable cutouts: (image, y, x) in the image's array pixels
    usable = [Tuple{Int, Float64, Float64}[] for _ in 1:N]; scale = fill(NaN, N)        # native px per frame px
    bright = [s for s in 1:N if snr_min < snr[s] <= snr_max]
    for (e, im) in enumerate(images)
        # a summed-area table of the image's invalid pixels: a box is usable when it holds at most nmax (four lookups, not
        # the box's (2R + 1)² pixels for each of the bright sources)
        ny, nx = size(im.data); B = zeros(Int32, ny + 1, nx + 1)
        for j in 1:nx, i in 1:ny
            B[i + 1, j + 1] = Int32(!_valid_pixel(im.data[i, j], im.weight[i, j])) + B[i, j + 1] + B[i + 1, j] - B[i, j]
        end
        for s in bright
            yp, xp, Jm = maps[e](u[s], v[s]); y = yp - im.origin[1]; x = xp - im.origin[2]
            (floor(Int, y - Rp) >= 1 && ceil(Int, y + Rp) <= ny && floor(Int, x - Rp) >= 1 && ceil(Int, x + Rp) <= nx) || continue
            yc, xc = round(Int, y), round(Int, x); i0, i1, j0, j1 = yc - R, yc + R, xc - R, xc + R
            B[i1 + 1, j1 + 1] - B[i0, j1 + 1] - B[i1 + 1, j0] + B[i0, j0] <= nmax || continue
            push!(usable[s], (e, y, x)); isnan(scale[s]) && (scale[s] = sqrt(abs(Jm[1, 1] * Jm[2, 2] - Jm[1, 2] * Jm[2, 1])))
        end
    end
    n_snr = length(bright)
    cand = [s for s in 1:N if !isempty(usable[s])]; n_cutout = length(cand)
    # isolation on the frame (catalog positions): no source within R + iso_pad native px brighter than 1/iso_ratio of it
    ix = Dict{NTuple{2, Int}, Vector{Int}}(); cell = (R + iso_pad + 1) / minimum(filter(isfinite, [scale; 1.0]))
    for s in 1:N; isfinite(u[s]) && push!(get!(ix, (floor(Int, u[s] / cell), floor(Int, v[s] / cell)), Int[]), s); end
    isolated = filter(cand) do s
        r = (R + iso_pad) / scale[s]; cu, cv = floor(Int, u[s] / cell), floor(Int, v[s] / cell)
        !any(t != s && hypot(u[t] - u[s], v[t] - v[s]) <= r && flux[t] * iso_ratio > flux[s] for a in -1:1, b in -1:1 for t in get(ix, (cu + a, cv + b), Int[]))
    end
    kw = (; w = locus_window, k = k_mad)
    k1, j1 = _locus_keep(sharp, mag, isolated; side = :low, kw...)
    k2, j2 = _locus_keep(rchi, mag, isolated; side = :high, kw...)
    k3, j3 = _locus_keep(compact, mag, isolated; side = :low, kw...)
    chosen = sort(intersect(k1, k2, k3))
    counts = (; catalog = N, snr = n_snr, cutout = n_cutout, isolated = length(isolated), sharpness = length(k1), chisq = length(k2),
              compactness = length(k3), chosen = length(chosen), unjudged = (; sharpness = j1, chisq = j2, compactness = j3))
    return (; chosen, entries = Dict(s => usable[s] for s in chosen), counts)
end

"""
    _psf_mosaic(images, sub, entries, Rp; masked = [NTuple{2, Float64}[] for _ in images], mask_rad = 0)

A mosaic of the cutouts `entries` (vectors of (image, y, x) per star), each in its own tile of side `2Rp + 3`, from
`sub[e]` (image `e`'s data less its background), with each tile's star position.  The mask holds the invalid pixels,
the tiles' unfilled margins, and the pixels within `mask_rad` of the `masked` positions (per image, (y, x)).
"""
function _psf_mosaic(images, sub, entries, Rp; masked = [NTuple{2, Float64}[] for _ in images], mask_rad = 0)
    n = length(entries); ts = 2Rp + 3; nt = max(1, ceil(Int, sqrt(n)))
    M = zeros(nt * ts, nt * ts); bad = trues(nt * ts, nt * ts); ym = zeros(n); xm = zeros(n)
    # per image, the pixels within mask_rad of its masked positions, marked once
    mk = map(enumerate(images)) do (e, im)
        isempty(masked[e]) && return nothing
        m = falses(size(im.data)); r = mask_rad
        for (py, px) in masked[e], j in floor(Int, px - r):ceil(Int, px + r), i in floor(Int, py - r):ceil(Int, py + r)
            checkbounds(Bool, m, i, j) && hypot(i - py, j - px) <= r && (m[i, j] = true)
        end
        return m
    end
    for (k, (e, y, x)) in enumerate(entries)
        ylo, yhi, xlo, xhi = floor(Int, y - Rp), ceil(Int, y + Rp), floor(Int, x - Rp), ceil(Int, x + Rp)
        ty = ((k - 1) ÷ nt) * ts; tx = ((k - 1) % nt) * ts
        im = images[e]
        for j in xlo:xhi, i in ylo:yhi
            a, b = ty + i - ylo + 1, tx + j - xlo + 1
            d = sub[e][i, j]
            ok = _valid_pixel(d, im.weight[i, j]) && (mk[e] === nothing || !mk[e][i, j])
            M[a, b] = ok ? d : 0.0; bad[a, b] = !ok
        end
        ym[k] = ty + y - ylo + 1; xm[k] = tx + x - xlo + 1
    end
    return M, bad, ym, xm
end

"""
    _heldout_score(psf::ImagePSF, images, sub, entries; r::Integer)

The direct held-out score of `psf` on the cutouts `entries`: each star fitted alone (position, flux and a background
free, `fit_star`) on its image less the background, over the valid pixels within `r` of it; the median of χ²/dof
(dof = valid pixels - 4) over the cutouts with more than 4 valid pixels whose fit converged.
"""
function _heldout_score(psf::Union{ImagePSF, GriddedPSFModel}, images, sub, entries; r::Integer)
    p0 = _float64_psf(psf)
    chi = fill(NaN, length(entries))
    Threads.@threads for k in eachindex(entries)
        e, y, x = entries[k]
        yc, xc = round(Int, y), round(Int, x); im = images[e]; s = sub[e]
        rows, cols = yc - r:yc + r, xc - r:xc + r
        # the circle the builds mask around a held-out star (`_psf_mosaic`'s mask_rad = r), not the square: its corners
        # could be in a training star's cutout
        okm = [_valid_pixel(s[i, j], im.weight[i, j]) && hypot(i - y, j - x) <= r for i in rows, j in cols]
        nv = count(okm); nv > 4 || continue
        S = [okm[a, b] ? Float64(s[i, j]) : 0.0 for (a, i) in enumerate(rows), (b, j) in enumerate(cols)]
        Wt = [okm[a, b] ? Float64(im.weight[i, j]) : 0.0 for (a, i) in enumerate(rows), (b, j) in enumerate(cols)]
        m0 = _stamp_model(p0, im, first(rows), first(cols), y, x, max(sum(S), 1.0))
        best, res = PSF.fit_star(m0, S; inv_var = Wt)
        res.converged || continue
        c2 = sum(Wt[a, b] * (S[a, b] - PSF.evaluate(best, a, b))^2 for a in axes(S, 1), b in axes(S, 2) if okm[a, b])
        isfinite(c2) && (chi[k] = c2 / (nv - 4))
    end
    ok = filter(isfinite, chi)         # (a new name: rebinding `chi` would make the threaded loop's capture shared)
    return isempty(ok) ? NaN : median(ok)
end

"""
Per image, how far the PSF stars (`stars`, catalog `source_id`s) sit from their shared positions in that image's own
fit: an offset and a gradient across the image fitted to the forced table's per-image steps `F` (weighted by their
errors; the offset alone when the stars are too few or too nearly collinear to determine a gradient), per axis its
value at the image's center (`center`), its rms over the image (`rms`), and that rms's noise (`noise`), in px. The
maps of the images disagree where `rms` is well above `noise`.
"""
function _image_offsets(F, stars, images)
    sel = [i for i in eachindex(F.source_id) if F.source_id[i] in stars]
    good(v) = isfinite(v) && v > 0
    return map(eachindex(images)) do e
        rows = [i for i in sel if F.image[i] == e && isfinite(F.dy[i]) && isfinite(F.dx[i]) && good(F.dy_err[i]) && good(F.dx_err[i])]
        im = images[e]; c = im.origin .+ (size(im.data) .+ 1) ./ 2; h = size(im.data) ./ 2
        fit(z, σ) = begin
            length(rows) >= 3 || return (; center = NaN, rms = NaN, noise = NaN)
            w = [1 / Float64(σ[i])^2 for i in rows]; zz = Float64.(z[rows])
            X = hcat(ones(length(rows)), [(F.y[i] - c[1]) / h[1] for i in rows], [(F.x[i] - c[2]) / h[2] for i in rows])
            A = X' * (w .* X); ev = eigvals(Symmetric(A))
            if length(rows) < 6 || first(ev) <= 1e-8 * last(ev)
                # stars too few or too nearly collinear to determine a gradient: the offset alone (copilot)
                m = sum(w .* zz) / sum(w); s = 1 / sqrt(sum(w))
                return (; center = m, rms = abs(m), noise = s)
            end
            β = A \ (X' * (w .* zz)); C = inv(A)
            # the mean square over the image of β₁ + β₂ y' + β₃ x', y' and x' uniform in [-1, 1]
            (; center = β[1], rms = sqrt(β[1]^2 + (β[2]^2 + β[3]^2) / 3), noise = sqrt(C[1, 1] + (C[2, 2] + C[3, 3]) / 3))
        end
        (; image = e, n = length(rows), dy = fit(F.dy, F.dy_err), dx = fit(F.dx, F.dx_err))
    end
end

# The table the builder fits and returns: the median's samples within R of the origin and the 2 the renderer's cubic
# stencil reaches beyond R (cropped before the fit, so the fit, the refinement and the result use one table)
function _fitted_table(p::ImagePSF, R)
    sx, sy = p.oversampling; hy = sy * R + 2; hx = sx * R + 2
    oy, ox = round(Int, p.origin.y), round(Int, p.origin.x)
    (oy - hy >= 1 && oy + hy <= size(p.data, 1) && ox - hx >= 1 && ox + hx <= size(p.data, 2)) ||
        throw(ArgumentError("bootstrap_psf: the built table ($(size(p.data))) does not reach R + 2 samples (R = $R)"))
    return ImagePSF(p.data[(oy - hy):(oy + hy), (ox - hx):(ox + hx)]; origin = (y = p.origin.y - (oy - hy - 1), x = p.origin.x - (ox - hx - 1)),
                    oversampling = p.oversampling, fill_value = p.fill_value)
end
_fitted_table(g::GriddedPSFModel, R) = GriddedPSFModel([_fitted_table(p, R) for p in g.psfs], g.grid_y, g.grid_x)

_float64_psf(p::ImagePSF) =ImagePSF(Float64.(p.data); origin = (y = Float64(p.origin.y), x = Float64(p.origin.x)), oversampling = p.oversampling)
_float64_psf(g::GriddedPSFModel) = GriddedPSFModel(_float64_psf.(g.psfs), Float64.(g.grid_y), Float64.(g.grid_x))

# The model of a star at array pixel (y, x) of `im`, in the coordinates of a cutout whose first pixel is (r1, c1): a
# gridded model's grid moves with it (its nodes sit in the parent's pixels), so the fit evaluates the GriddedPSFModel
# itself, its node weights following the star as it moves
_stamp_model(p::ImagePSF, im, r1, c1, y, x, f) = ConstructionBase.setproperties(p, (y = y - r1 + 1, x = x - c1 + 1, flux = f, bkg = 0.0))
function _stamp_model(g::GriddedPSFModel, im, r1, c1, y, x, f)
    dy, dx = im.origin[1] + r1 - 1, im.origin[2] + c1 - 1
    return ConstructionBase.setproperties(PSF.shift_nodes(g, (-dy, -dx)), (y = y - r1 + 1, x = x - c1 + 1, flux = f, bkg = 0.0))
end

# A `(ny, nx)` grid of node positions in the parent's pixels, placed as STPSF places a grid's: evenly from the images'
# first pixel to their last in each direction (the union of their windows), one node at the center along an axis of 1
function _node_grid(images, (ny, nx))
    (ny == nx == 1 || (ny >= 2 && nx >= 2)) ||
        throw(ArgumentError("nodes must be (1, 1) or at least 2 in each direction (a GriddedPSFModel's grid), got ($ny, $nx)"))
    lo(k) = minimum(im.origin[k] + 1 for im in images); hi(k) = maximum(im.origin[k] + size(im.data, k) for im in images)
    at(k, n) = n == 1 ? [(lo(k) + hi(k)) / 2] : collect(range(lo(k), hi(k); length = n))
    ys, xs = at(1, ny), at(2, nx)
    return [y for y in ys for x in xs], [x for y in ys for x in xs]
end

# Per phase sub-lattice of an ePSF's samples (offsets from its origin mod the oversampling), the sums
function _phase_sums(p::ImagePSF)
    sx, sy = p.oversampling; oy, ox = round(Int, p.origin.y), round(Int, p.origin.x)
    sums = zeros(sy, sx)
    for c in axes(p.data, 2), r in axes(p.data, 1); sums[mod(r - oy, sy) + 1, mod(c - ox, sx) + 1] += p.data[r, c]; end
    return sums
end

# Their relative spread (std / mean), the per-phase flux pattern a builder leaves
_phase_spread(p::ImagePSF) = (sums = _phase_sums(p); m = sum(sums) / length(sums); sqrt(sum(abs2, sums .- m) / length(sums)) / m)

_start_fwhm(p::ImagePSF) = PSF.core_fwhm(p)
_start_fwhm(p::GriddedPSFModel) = PSF.core_fwhm(sum(nd -> Float64.(nd.data), p.psfs) / length(p.psfs); oversampling = sqrt(prod(p.psfs[1].oversampling)))
_start_fwhm(p::CircularGaussianPRF) = Float64(p.fwhm)
_start_fwhm(p) = throw(ArgumentError("bootstrap_psf cannot measure the FWHM of a $(nameof(typeof(p))); pass start_fwhm"))

"""
    bootstrap_psf(images, frame; size_fwhm, oversampling, options = JointLoopOptions(), start_fwhm = nothing,
                  band_limit = nothing, band_prior_width = 1e-4, steps = 15, step_tol = 1e-3, smooth = :auto, reserve_frac = 0.0, seed = 1,
                  snr_min = 100, snr_max = Inf, iso_ratio = 30, iso_pad = 1.5, k_mad = 3, locus_window = 25, max_masked = 0.25, cg_iterations = 1000,
                  cg_tol = 1e-4, model_rad = :auto, model_rad_nsigma = 0.5, wings = nothing, extent = 45,
                  redetect = true, nodes = nothing, check_constant = false, refine_kw = (;), backend, T) -> (; psf, report)

Build an ePSF from the stars of `images` (`JointImage`s of one band and one detector, whose PSF in their own pixels
is the same; one image is a one-element vector), starting from their PSF, which only needs to find the stars.  The
result `psf` is an `ImagePSF` (a `GriddedPSFModel` of them with `nodes`) of half-width `R = ceil(size_fwhm · FWHM)` native px at `oversampling`, the FWHM the
start's (`start_fwhm`, or measured: [`core_fwhm`](@ref CrowdPhot.PSF.core_fwhm) of a tabulated start, the `fwhm` of a
`CircularGaussianPRF`).  `size_fwhm` and `oversampling` have no defaults: the ePSF's extent and sampling depend on the
data (about 9 FWHM and 4 for an undersampled space PSF with diffraction wings, about 4 and 2 for a well-sampled
seeing-limited one).  Its table holds what the refinement fitted: the samples within `R` and the 2 beyond it that the
renderer's cubic stencil reaches when rendering pixels near `R`, `2 · oversampling · R + 5` per side (101 at `R = 12`,
`oversampling = 4`). The builder fits that table itself, so the result renders as it was fitted.  With `wings`
(below) the table continues beyond to `extent`.

`model_rad` and `model_rad_nsigma` size each source's render box in the redetection pass and the builder (steps 4 and
5), as `JointFitOptions`' keys of those names do, capped at `R`: `:auto` (the default) renders a source out to where
its light falls below `model_rad_nsigma` times the image's noise, so faint sources get small boxes and bright ones reach
`R` (the builder twice as fast as with every box at `R`, the ePSF the same within the noise on Roman's F146); a number
fixes the box.  They are the bootstrap's own: `options.fit`'s are the main fit's and are not used for these passes.

`wings` (an [`ImagePSF`](@ref) at `oversampling`, such as Roman's CRDS extended PSF from
[`crds_extended_epsf`](@ref CrowdPhot.Roman.crds_extended_epsf)) is grafted beyond `R` onto the median ePSF for the
redetection pass and the builder, and onto the built ePSF, with [`graft_psf`](@ref CrowdPhot.PSF.graft_psf) (blended
over the core's last two samples, `R` to `R + 2 / oversampling`, and scaled to the core's light within `R`): the result
reaches `extent` native px.  Bright
stars' wings beyond `R` are then in the model: their light no longer leaks into neighbors' fits, the background, and
the ePSF's own wings, and their spikes are not detected as sources.  Sources are then rendered out to `extent` (by
`model_rad`), and the builder refines the ePSF within `R` while the wings beyond stay as grafted.  At the end the
built ePSF's wings are rescaled to match its final core, node by node; the samples the refinement fitted, including
the blend between core and wings, are left as they were fitted.  Without `wings` (the default), the ePSF stops at `R`.

The procedure:
1. A detection pass of [`fit_joint_multipass`](@ref) with `options` (one pass, no refinement), its fit and detection
   settings as given.
2. The PSF stars are selected with S/N above `snr_min` and at most `snr_max` (to leave out stars bright enough to be
   saturated or nonlinear, say; brighter stars still count as neighbors in the isolation cut), a cutout of the stamp's
   size inside an image with at most the fraction `max_masked` of its pixels within `R` unusable (a detector's static
   bad-pixel mask leaves few large boxes entirely clean; the default, 0.25, leaves each star at least three quarters of
   its box to fit; the refinement drops a star from a step by the same fraction, counted over its stamps' pixels in
   every image),
   no source within `R + iso_pad` px brighter than `1/iso_ratio` of the star, and on the stellar locus in sharpness,
   `chisq` (the reduced χ²) and `compactness_core` (`k_mad` robust sigma of the running median of the `locus_window` stars nearest
   in magnitude).
3. A median ePSF (`fit_psf`, one vote per star) built from their cutouts in every image, of the data less the detection
   pass's background, with no per-star sky.  `smooth = :auto` chooses whether to smooth it on held-out stars (seeded
   halves: one builds a smoothed and an unsmoothed ePSF, the other scores them), and builds from every star; with
   fewer than four stars it smooths at oversampling 4 and above. `true` and `false` fix the choice.
4. With `redetect`, a second detection pass with the median ePSF, every source rendered within `R` by the bootstrap's
   `model_rad` and `model_rad_nsigma` (below): the start's missing
   structure (e.g., a Gaussian start lacks diffraction features) is then in the model, enabling better detection and
   more robust statistics to define the stellar locus. Steps 2 and 3 are
   repeated on its catalog and background: the star statistics are measured against the median ePSF, the reserve is
   drawn again, and the median is rebuilt with the new reserve masked.
5. Up to `steps` fits are warm-started from that catalog (`initial_catalog`; without `redetect`, the first pass's), the first with the median
   ePSF and each later one from the last one's catalog and PSF, every source rendered as in step 4, each with one step of the
   PSF refinement in builder mode on the PSF stars: a window to `R` and, with a `band_limit`, the band prior of width
   `band_prior_width` on the PSF above the band (see [`PSFRefineOptions`](@ref)). The band limit is the optics' cutoff
   in cycles per native pixel, `D θ / λ` for an aperture of diameter `D`, a pixel scale `θ` in radians, and the band's
   shortest wavelength `λ`; for Roman, [`CrowdPhot.Roman.band_limit`](@ref) gives it.
   The gauge holds each sub-pixel phase's sum fixed and keeps the PSF's center where the median ePSF put it. A constant
   build penalizes changes to the window's center of light (`gauge = :phase_sums`). With `nodes` at an even
   `oversampling`, each node instead keeps the median's differences between the samples half a pixel either side of
   its center (`gauge = :equal_split`), so that every node, started from the same median, places stars alike; with
   center-of-light penalties the nodes' centers drift apart with their wings. Each fit re-estimates
   the background with the last PSF, which the wings need (a background held fixed keeps the light the start's wings
   lack).  The steps stop once one changes the PSF by at most `step_tol` of its peak within `R` px; the faint outer
   wings may still be converging then (on a test field, 0.1% of the flux at the stop, 0.02% after 15 steps).  Each
   step's conjugate-gradient solve runs to `cg_iterations` or a residual `cg_tol` of its initial one (for debugging).
   The last refined PSF is the result.

`refine_kw` (a `NamedTuple`) is passed last to the builder's [`PSFRefineOptions`](@ref), overriding the bootstrap's own
settings of any field: for debugging and experiments only, not normal processing (it can override what the builder
needs, such as `window`, `star_selection` or `gauge`).

On the CPU with a `band_limit`, a window much larger than 12 px at oversampling 4 makes the band prior's matrix
products large enough for BLAS to run them on its own threads, which then contend with Julia's and slow the refinement
several-fold. Calling `LinearAlgebra.BLAS.set_num_threads(1)` beforehand avoids it.

`reserve_frac` holds that fraction of the PSF stars (seeded by `seed`) out of both builds, for an out-of-sample check
of the result; by default every star builds it.

For a PSF that varies across the detector, `nodes = (ny, nx)` builds a `GriddedPSFModel` of `ny` by `nx` nodes instead
(`(1, 1)`, or at least 2 in each direction), placed evenly from the images' first pixel to their last in the parent's
pixels. Every node starts as the median ePSF, and the refinement fits them jointly, each star's model the bilinear
blend of its corner nodes, as the `GriddedPSFModel` evaluates it. Each node needs its own share of the PSF stars: a
star's cutout in each image counts toward the nodes of its grid cell by its bilinear weights
(`report.nodes.weighted_count`), so a star in six dithered images counts six times. On simulated Roman F146 images, a
2 x 2 grid improved on a constant ePSF from about 12 cutouts per node on average, and a 3 x 3 grid improved on the
2 x 2 from about 50. Where the PSF does not vary, a 2 x 2 grid cost about 10% in held-out χ² at 12 cutouts per node,
a few percent at 30, and under 1% from about 100, with one image or six. With more than one node, the builder's node prior is wider than the refinement's
default (`node_prior_width = 0.05`), since every node starts as the median, and its floor lower (`prior_floor =
3e-4`), which keeps the wings of sparsely covered nodes close to the median; `refine_kw` overrides both. A lower
floor holds the wings closer still, at some cost where they vary. `check_constant = true` (which needs
`reserve_frac > 0`) also builds a constant ePSF from the same median and catalog, scores it on the reserved stars
(`report.heldout.constant`), and warns if the gridded result scores worse; the result is the gridded one either way.
Without `nodes`, a start with several nodes is built into one constant ePSF, with a warning.

Positions measured with a built PSF follow the median's centering: a constant build keeps the median's center of
light (by a penalty), and the nodes of a gridded build at even oversampling keep its core-based center (the gauge
above). They are therefore offset from the positions a reference PSF gives, such as Roman's CRDS ePSFs, by an amount
that can vary across the detector. An astrometric calibration made with the reference PSF (such as a Roman image's
GWCS) then needs to be redone with the built one, at least its offset and linear terms.

`report` holds the sizes (`R`; `Rp`, the half-width of the median builds' tables, which reach the stencil's 2 samples
beyond `R`; `extent` with `wings`, else `nothing`; the FWHM used; the result's `core_fwhm`), the median ePSF (`reference`, cropped as
the result), the star counts
after each cut (`stars`), the smoothing choice and its scores, the refinement's statistics and step records
(`refine`), the fit's in-sample reduced χ² of the PSF stars (`chi2_fit`, from the warm-started fit's catalog, as
DAOPHOT reports a PSF's fit) and, with `reserve_frac`, of the reserved stars, the direct held-out scores of the median
ePSF and the result on the reserved stars, the result's per-phase flux spread (`phase_spread`), and the warm start's
catalog (`catalog`, the second detection pass's with `redetect`), whose rows `psf_stars.row` gives. With `redetect`,
`stars` counts the second pass's star choice and `first_stars` the first's. `times` holds the wall time (s) of each
detection pass, each star choice with its median builds, and the builder's run (`build`; of it, the refinement's own
setup and solves, `build_refine`, over `build_passes` passes) and, with `check_constant`, the constant build's
(`build_constant`, zero otherwise). With `nodes`, `core_fwhm` and `phase_spread` are per
node, and `nodes` holds the grid, the PSF stars' weighted count per node and their coverage Σ (S/N)² w wᵀ over their
cutouts (`w` the bilinear weights; a measure of how well the data separate the nodes, not their information); without,
`nodes` is `nothing`.

With several images, `image_offsets` holds, per image, how far its own view of the PSF stars sits from their shared
positions: an offset and a gradient fitted across the image to each star's position step in that image alone (the
forced table's `dy` and `dx`, from `:position_steps`), with its value at the center, its rms over the image, and that rms's noise, per axis
in px. Images whose maps to the sky disagree bias the ePSF, so the builder warns when an image's rms exceeds 10 mpx
and three times its noise; register the images to each other first, or build from each image alone. The ePSF absorbs
part of a disagreement (about a third, in a test), so these offsets understate it. With one image it is `nothing`.
"""
function bootstrap_psf(images::AbstractVector{<:JointImage}, frame::TanGrid; size_fwhm::Real, oversampling::Integer,
        options::JointLoopOptions = JointLoopOptions(), start_fwhm::Union{Nothing, Real} = nothing,
        band_limit::Union{Nothing, Real} = nothing, band_prior_width::Real = 1e-4,
        steps::Integer = 15, step_tol::Union{Nothing, Real} = 1e-3, smooth::Union{Symbol, Bool} = :auto, reserve_frac::Real = 0.0,
        seed::Integer = 1, snr_min::Real = 100, snr_max::Real = Inf, iso_ratio::Real = 30, iso_pad::Real = 1.5, k_mad::Real = 3,
        locus_window::Integer = 25, max_masked::Real = 0.25, model_rad::Union{Symbol, Real} = :auto, model_rad_nsigma::Real = 0.5,
        wings::Union{Nothing, ImagePSF} = nothing, extent::Real = 45,
        cg_iterations::Integer = 1000, cg_tol::Real = 1e-4, redetect::Bool = true, nodes::Union{Nothing, NTuple{2, Integer}} = nothing,
        check_constant::Bool = false, refine_kw::NamedTuple = (;), backend = KA.CPU(), T::Type{<:AbstractFloat} = Float64)
    isempty(images) && throw(ArgumentError("bootstrap_psf needs at least one image"))
    grid = nodes === nothing ? nothing : _node_grid(images, nodes)
    check = check_constant && grid !== nothing && length(grid[1]) > 1
    check && reserve_frac == 0 && throw(ArgumentError("check_constant compares the builds on the reserved stars: it needs reserve_frac > 0"))
    band = images[1].band
    all(im -> im.band === band, images) || throw(ArgumentError("bootstrap_psf builds one ePSF from images of one band, got $(unique(im.band for im in images))"))
    isfinite(size_fwhm) && size_fwhm > 0 || throw(ArgumentError("size_fwhm must be finite and > 0, got $size_fwhm"))
    oversampling >= 1 || throw(ArgumentError("oversampling must be >= 1, got $oversampling"))
    0 <= reserve_frac < 1 || throw(ArgumentError("reserve_frac must be in [0, 1), got $reserve_frac"))
    smooth isa Bool || smooth === :auto || throw(ArgumentError("smooth must be :auto, true or false, got $(repr(smooth))"))
    snr_max > snr_min || throw(ArgumentError("snr_max must be above snr_min, got snr_min = $snr_min and snr_max = $snr_max"))
    model_rad === :auto || (model_rad isa Real && isfinite(model_rad) && model_rad > 0) ||
        throw(ArgumentError("model_rad must be :auto or a finite positive number of native px, got $(repr(model_rad))"))
    isfinite(model_rad_nsigma) && model_rad_nsigma > 0 || throw(ArgumentError("model_rad_nsigma must be finite and > 0, got $model_rad_nsigma"))
    start = images[1].psf
    nodes === nothing && start isa GriddedPSFModel && length(start.psfs) > 1 &&
        @warn "bootstrap_psf builds one constant ePSF: the start's $(length(start.psfs)) nodes (its spatial variation) are not kept"
    fw = start_fwhm === nothing ? _start_fwhm(start) : Float64(start_fwhm)
    isfinite(fw) && fw > 0 || throw(ArgumentError("the start's FWHM must be finite and > 0, got $fw"))
    os = Int(oversampling); f = options.fit
    R = ceil(Int, size_fwhm * fw); Rp = R + ceil(Int, 2 / os)        # the window's 2-sample stencil reach in the table
    R >= f.fit_rad || throw(ArgumentError("size_fwhm = $size_fwhm gives a stamp half-width of $R px, below fit_rad = $(f.fit_rad) px"))
    # the redetection's and the builder's render boxes: the bootstrap's own rule within R, not the caller's (`options.fit`
    # is the main fit's)
    wings === nothing || (isfinite(extent) && extent >= R + 2 / os) ||
        throw(ArgumentError("extent must reach past the ePSF's half-width R + 2 / oversampling = $(R + 2 / os) px to graft wings, got $extent"))
    # with wings, the median and the built ePSF cropped to R and the wings grafted on beyond, blended over the core's last
    # two samples (half a pixel at oversampling 4, the narrowest join, which scored best on Roman's F146), the wings put on
    # the core's flux scale within R (:ee, which on a built F146 core scored better than matching them at the join)
    withwings(p) = wings === nothing ? p : PSF.graft_psf(_fitted_table(p, R), wings; radius = R, blend = 2 / os, extent, scale = :ee)
    reach = wings === nothing ? R : ceil(Int, extent)
    rfit = _with(f; model_rad = model_rad isa Real ? Float64(model_rad) : model_rad, model_rad_nsigma = Float64(model_rad_nsigma), model_rad_max = reach)
    # 1. the detection pass
    o1 = _with(options; max_iter = 1, psf_refine = nothing, detect = true)
    t_detect1 = @elapsed (R1 = fit_joint_multipass(images, frame; options = o1, columns = (:compactness_core,), products = (:background,), backend, T))
    # 2-3. the PSF stars, the reserve and the median reference from a detection pass `Rd` (its catalog, maps and background)
    function choose(Rd, pass)
        sub = [Float64.(im.data) .- Float64.(bg) for (im, bg) in zip(images, Rd.products.background)]
        sel = psf_star_candidates(Rd.catalog, images, Rd.maps, band; R, Rp, snr_min, snr_max, iso_ratio, iso_pad, k_mad, locus_window, max_masked)
        nch = length(sel.chosen)
        if nch < 2
            c = sel.counts; steps_ = [(:snr, c.catalog - c.snr), (:cutout, c.snr - c.cutout), (:isolation, c.cutout - c.isolated),
                                      (:locus, c.isolated - c.chosen)]
            worst = first(argmax(last, steps_))
            throw(ArgumentError("bootstrap_psf found $nch PSF star(s)$pass, and needs 2; the $worst cut removed the most ($(sel.counts))"))
        end
        rng = Random.MersenneTwister(seed)
        perm = sel.chosen[Random.randperm(rng, nch)]
        nres = min(max(round(Int, reserve_frac * nch), reserve_frac > 0 ? 1 : 0), nch - 2)
        reserve = sort(perm[1:nres]); build = sort(perm[nres + 1:end])
        ents(ss) = [e for s in ss for e in sel.entries[s]]
        # the positions of the stars `ss` in every image (array pixels), to mask from the builds wherever they fall, also
        # in an image where their own cutout is unusable
        function positions(ss)
            out = [NTuple{2, Float64}[] for _ in images]
            for s in ss, (e, im) in enumerate(images)
                yp, xp, _ = Rd.maps[e](Rd.catalog.u[s], Rd.catalog.v[s]); push!(out[e], (yp - im.origin[1], xp - im.origin[2]))
            end
            return out
        end
        held = positions(reserve)
        # the median reference (held-out stars' cores masked from every build)
        function median_ref(ss, sm; masked = held)
            M, bad, ym, xm = _psf_mosaic(images, sub, ents(ss), Rp; masked, mask_rad = f.fit_rad)
            return PSF.fit_psf(ImagePSF, M, ym, xm; psf_rad = Rp, fit_rad = f.fit_rad, oversampling = os, smooth = sm, recenter = true,
                               fit_bkg = false, local_bkg = false, badmask = bad, maxiters = 8)
        end
        scores = nothing
        if smooth === :auto && length(build) >= 4
            hp = build[Random.randperm(rng, length(build))]; half = length(hp) ÷ 2
            a, b = sort(hp[1:half]), sort(hp[half + 1:end])
            # the scoring half masked from the training builds too (padded cutouts of isolated stars can overlap)
            mb = positions(vcat(reserve, b))
            sc = Dict(sm => _heldout_score(first(median_ref(a, sm; masked = mb)), images, sub, ents(b); r = f.fit_rad) for sm in (true, false))
            # a score without one converged fit falls back to the fixed rule
            sm_used = isfinite(sc[true]) && isfinite(sc[false]) ? !(sc[false] < sc[true]) : os >= 4
            scores = (; smoothed = sc[true], unsmoothed = sc[false])
        else
            sm_used = smooth === :auto ? os >= 4 : smooth
        end
        ref, res = median_ref(build, sm_used)
        n_used = count(res.used)
        n_used >= 2 || throw(ArgumentError("bootstrap_psf: only $n_used PSF star cutout(s) survived the median build$pass"))
        return (; sel, build, reserve, nres, held_ents = ents(reserve), n_cut = length(ents(build)), ref, n_used, sm_used, scores, sub,
                catalog = Rd.catalog)
    end
    t_choose1 = @elapsed (ch1 = choose(R1, ""))
    # 4. with `redetect`, a second detection pass with the median reference, every source rendered within R: the start's
    # missing structure (a Gaussian start's diffraction features) is then in the model, not the residual, where a deep
    # detection takes it for sources that the builder would fit and the ePSF lose. The PSF stars, the reserve and the
    # median are chosen again from it: S/N, isolation and the locus statistics are measured against the better PSF,
    # and the first catalog's fragments no longer veto candidates
    ch = ch1; t_detect2 = 0.0; t_choose2 = 0.0
    if redetect
        imgs_r = [JointImage(im.data, im.weight, withwings(ch1.ref), im.to_sky; im.band, im.flux_scale, im.origin, im.epoch) for im in images]
        o1r = _with(o1; fit = rfit)
        t_detect2 = @elapsed (Rr = fit_joint_multipass(imgs_r, frame; options = o1r, columns = (:compactness_core,), products = (:background,), backend, T))
        t_choose2 = @elapsed (ch = choose(Rr, " in the second detection pass"))
    end
    (; build, reserve, nres, held_ents, n_cut, ref, n_used, sm_used, scores, sub) = ch; c1 = ch.catalog; sel = ch.sel
    # the builder fits, and returns, the median cropped to what pixels within R read (the median's outer samples are its
    # noisiest; the redetection pass above keeps them, its catalog is all it hands on)
    ref = _fitted_table(ref, R)
    per_phase = n_cut / os^2
    per_phase < 15 && @warn "bootstrap_psf has $(round(per_phase; digits = 1)) PSF star cutouts per sub-pixel phase at oversampling $os (below 15): the ePSF will be noisy; a lower oversampling needs fewer"
    # 5. the builder call, warm-started from that detection pass's catalog
    N = length(c1.u)
    flag = falses(N); flag[build] .= true; flag[reserve] .= true; rflag = falses(N); rflag[reserve] .= true
    ini = merge((; u = c1.u, v = c1.v), NamedTuple{Tuple(Symbol(:flux_, b) for b in R1.bands)}(Tuple(getproperty(c1, Symbol(:flux_, b)) for b in R1.bands)),
                (; psf_star = collect(flag), psf_reserve = collect(rflag)))
    # CG to 1000 iterations and a relative tolerance of 1e-4: the window to the stamp has (2·os·R + 5)² samples per node,
    # which the refinement's defaults (10 and 1e-6, sized for one step in a fit_rad window) leave unconverged, and
    # step_tol counts only converged steps. Later steps start near the solution, where 1e-6 of their small initial
    # residual is out of reach although the PSF no longer moves (a single image's 147 stars at R = 8, os = 4: 1e-4 gave
    # the same PSF in fewer steps). Spatial nodes need more: on a 4088² image a 2 x 2 grid took 500-850 iterations per
    # round, a 3 x 3 up to 1000.
    # With `nodes`, every node starts as the median, so the node prior must allow the whole spatial variation, not only a
    # reference's error: node_prior_width 0.05 recovered more of the core than the refinement's 0.02 below ~250 PSF stars
    # (CRDS-truth simulations), and prior_floor 3e-4 kept the sparse nodes' wings from following the noise (1e-3
    # invented 2-4 times the truth's wing variation below ~300 stars; 1e-4 held them closer still but scored worse on
    # held-out stars where the wings vary most)
    # (one node keeps the constant build's priors, so that (1, 1) is that build)
    multi = grid !== nothing && length(grid[1]) > 1
    node_kw = multi ? (; node_prior_width = 0.05, prior_floor = 3e-4) : (;)
    # The gauge. With several nodes, :equal_split holds every node to the median's core-based center: with :phase_sums
    # (a moment penalty on each node's whole stamp) the nodes' centers drift apart with their wings, a position error
    # across the detector of ~20 mpx rms on CRDS-grid simulations, almost all of it affine (1-2 mpx with :equal_split).
    # It needs an even oversampling. One node has nothing to drift against: :phase_sums, which in small scenes held the
    # shape better than :equal_split (whose held center differences come from a noisy median)
    multi && isodd(os) &&
        @warn "bootstrap_psf with nodes at an odd oversampling ($os) uses the :phase_sums gauge, whose nodes' centers can drift apart by tens of mpx across the detector; an even oversampling uses :equal_split, which holds them together"
    refopts(nkw, gridded = false) = PSFRefineOptions(; window = R, star_selection = :flagged, gauge = gridded && iseven(os) ? :equal_split : :phase_sums,
                                    band_limit = band_limit === nothing ? nothing : Float64(band_limit),
                                    band_prior_width = Float64(band_prior_width), steps = 1,
                                    step_tol = step_tol === nothing ? nothing : Float64(step_tol), passes = 1:steps, snr_min = 0.0, snr_max = Inf,
                                    max_stars = typemax(Int), cg_iterations, cg_tol = Float64(cg_tol), max_masked = Float64(max_masked), nkw...,
                                    refine_kw...)
    ro = refopts(node_kw, multi)
    # Each step is one pass (the background of data - model, the fit, one refinement step), so that the background is
    # re-estimated with the last step's PSF and fluxes: the wings and a background mesh near the stamp's size are
    # degenerate, and with the background held, light the start's wings lack stays in it and the refinement confirms the
    # wrong wings, even from the true PSF when the fluxes are the start's. One run, so the refinement's priors and its
    # correction stay anchored to the median reference; without detection, the run ends at the pass within step_tol
    o2 = _with(options; detect = false, max_iter = steps, initial_fixed_positions = false, initial_prune = false, psf_refine = ro,
               fit = rfit)
    # with `nodes`, every node starts as the median reference; the refinement fits the nodes jointly, each star's model
    # the bilinear blend of its corner nodes (the GriddedPSFModel's own evaluation)
    refw = withwings(ref)
    ref2 = grid === nothing ? refw : GriddedPSFModel(fill(refw, length(grid[1])), grid[1], grid[2])
    imgs2 = [JointImage(im.data, im.weight, ref2, im.to_sky; im.band, im.flux_scale, im.origin, im.epoch) for im in images]
    # with several images, the per-image position steps (:position_steps, in the forced table), for the maps' agreement
    multi = length(images) > 1
    t_build = @elapsed (R2 = fit_joint_multipass(imgs2, frame; options = o2, initial_catalog = ini, columns = multi ? (:position_steps,) : (), backend, T))
    hs = filter(h -> h.refine !== nothing, R2.history)
    (!isempty(hs) && R2.psf_stars !== nothing && any(R2.psf_stars.fit) && (nres == 0 || any(R2.psf_stars.reserve))) ||
        throw(ArgumentError("bootstrap_psf: the builder's refinement did not run on the PSF stars"))
    built = grid === nothing ? only(R2.psfs[1].psfs) : R2.psfs[1]
    records = reduce(vcat, (h.refine[1].steps for h in hs)); met = last(hs).refine[1].steps_converged   # refine_kw may set steps > 1
    refine = [merge(last(hs).refine[1], (; steps = records, steps_converged = met))]
    # the PSF stars' rows in the warm start's catalog (the report's `catalog`), not the builder's
    c2 = R2.catalog
    image_offsets = multi ? _image_offsets(R2.forced, Set(c2.source_id[R2.psf_stars.row]), images) : nothing
    if multi
        bad = [o for o in image_offsets if (r = hypot(o.dy.rms, o.dx.rms); r > 0.01 && r > 3hypot(o.dy.noise, o.dx.noise))]
        isempty(bad) || @warn "bootstrap_psf: the images' maps disagree: the PSF stars' own positions in image(s) $(join([o.image for o in bad], ", ")) " *
                              "sit $(join([string(round(Int, 1e3 * hypot(o.dy.rms, o.dx.rms))) for o in bad], ", ")) mpx (rms over the image) from their " *
                              "shared positions, which biases the ePSF; register the images to each other first, or build from each image alone"
    end
    ps = StructArray(merge(StructArrays.components(R2.psf_stars), (; row = c2.initial_row[R2.psf_stars.row])))
    # the report
    rows = Dict(r => k for (k, r) in enumerate(c2.initial_row))
    # the catalog's chisq is already per degree of freedom
    rchi(ss) = (v = [Float64(c2[rows[s]][Symbol(:chisq_, band)]) for s in ss if haskey(rows, s)]; v = filter(isfinite, v); isempty(v) ? NaN : median(v))
    # with check_constant, the constant build from the same median and catalog, for its held-out score only
    t_constant = 0.0; sc_constant = nothing
    if check && nres == 0
        @warn "bootstrap_psf: no star was reserved (too few PSF stars), so check_constant was skipped"
    elseif check
        imgs0 = [JointImage(im.data, im.weight, refw, im.to_sky; im.band, im.flux_scale, im.origin, im.epoch) for im in images]
        # the constant path's priors, not the multi-node defaults (copilot's review)
        t_constant = @elapsed (R0 = fit_joint_multipass(imgs0, frame; options = _with(o2; psf_refine = refopts((;))), initial_catalog = ini, backend, T))
        sc_constant = _heldout_score(only(R0.psfs[1].psfs), images, sub, held_ents; r = f.fit_rad)
    end
    held_scores = nres == 0 ? nothing : (; reference = _heldout_score(ref, images, sub, held_ents; r = f.fit_rad),
                                          built = _heldout_score(built, images, sub, held_ents; r = f.fit_rad), constant = sc_constant)
    sc_constant !== nothing && held_scores.built > sc_constant &&
        @warn "bootstrap_psf: the $(nodes[1]) x $(nodes[2]) build's held-out χ²/dof ($(round(held_scores.built; sigdigits = 4))) is worse than a constant build's ($(round(sc_constant; sigdigits = 4))): too few PSF stars per node, or a PSF that varies too little to fit"
    # with `nodes`, per node: its position, core FWHM, phase spread, and the fitting stars' coverage, Σ (S/N)² w wᵀ over
    # their (star, image) entries with w their bilinear corner weights (a coverage proxy, not the marginal information)
    node_info = grid === nothing ? nothing : let n = length(built.psfs), F = zeros(n, n), cnt = zeros(n)
        snr2 = Float64.(getproperty(c1, Symbol(:flux_, band)) ./ getproperty(c1, Symbol(:flux_err_, band))) .^ 2
        for s in build, (e, y, x) in sel.entries[s]
            im = images[e]; ws = filter(c -> c[1] > 0, PSF._grid_corners(built, y + im.origin[1], x + im.origin[2]))  # a 1-node grid's unused corners are index 0
            for (i, wi) in ws, (j, wj) in ws; F[i, j] += snr2[s] * wi * wj; end
            for (i, wi) in ws; cnt[i] += wi; end
        end
        (; grid_y = built.grid_y, grid_x = built.grid_x, core_fwhm = PSF.core_fwhm.(built.psfs), phase_spread = _phase_spread.(built.psfs),
         coverage = F, coverage_eigenvalues = eigvals(Symmetric(F)), weighted_count = cnt)
    end
    report = (; R, Rp, extent = wings === nothing ? nothing : Float64(extent), oversampling = os, fwhm = fw, core_fwhm = grid === nothing ? PSF.core_fwhm(built) : node_info.core_fwhm, size_fwhm = Float64(size_fwhm),
              stars = merge(sel.counts, (; build = length(build), reserve = nres, cutouts = n_cut, cutouts_used = n_used,
                                       refined = count(ps.fit), per_phase)),
              smooth = (; used = sm_used, chosen = scores !== nothing, scores), refine,
              chi2_fit = rchi(build), chi2_reserve = nres == 0 ? NaN : rchi(reserve), heldout = held_scores,
              phase_spread = (; reference = _phase_spread(ref), built = grid === nothing ? _phase_spread(built) : node_info.phase_spread),
              nodes = node_info, image_offsets, reference = ref, psf_stars = ps, catalog = c1, first_stars = redetect ? ch1.sel.counts : nothing,
              times = (; detect1 = t_detect1, choose1 = t_choose1, detect2 = t_detect2, choose2 = t_choose2, build = t_build,
                       build_refine = sum(r -> r.t_build + r.t_solve, (h.refine[1] for h in hs)), build_passes = length(R2.history),
                       build_constant = t_constant))
    # with wings, the built ePSF's wings put on its own core's flux scale (the fitted samples kept: grafting again would
    # blend the fitted join a second time)
    return (; psf = wings === nothing ? built : _rescale_wings(built, refw, R), report)
end

# The built ePSF's wings on its own flux scale: the samples beyond the refined table (R and the stencil's 2 samples), the
# grafted median's wings, scaled by the change in the light within R from the median's (graft_psf's :ee); the refined
# samples, the blended join among them, kept as fitted
function _rescale_wings(b::ImagePSF, m::ImagePSF, R)
    os = b.oversampling[1]; oy, ox = b.origin.y, b.origin.x; i0, j0 = round(Int, oy), round(Int, ox)
    within(p) = sum(p.data[i, j] for i in axes(p.data, 1), j in axes(p.data, 2) if hypot(i - oy, j - ox) / os <= R)
    k = within(b) / within(m); h = os * R + 2
    d = copy(b.data)
    for j in axes(d, 2), i in axes(d, 1)
        max(abs(i - i0), abs(j - j0)) > h && (d[i, j] *= k)
    end
    return ImagePSF(d; b.y, b.x, b.flux, b.bkg, b.origin, b.oversampling, b.fill_value)
end
_rescale_wings(g::GriddedPSFModel, m::ImagePSF, R) = GriddedPSFModel([_rescale_wings(n, m, R) for n in g.psfs], g.grid_y, g.grid_x)
