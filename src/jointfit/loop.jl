# The joint detect -> fit -> subtract multipass loop, step for step the single-image
# `_fit_all_stars_multipass`:
#
#   per pass: render the model at θ -> per image, the package's `estimate_background_multipass`
#   on raw - model (host) -> joint detection on all residuals (maps, peaks accepted on
#   `accept >= detect_sigma`, wing gate, blend gate) -> dedup against the catalog and the discard log (prunes after pass 1) at
#   `min_separation` (frame px) -> seeds: refined peak position and per-band fluxes from
#   `joint_point` -> `fit_pass` -> prune on the joint signed significance (Stouffer over bands of
#   f_b sqrt(H_bb)) and close pairs.
#   Stop on relative catalog growth (min_growth, from pass 3) or max_iter, then a terminal refit
#   without detection or pruning and the finalize step.

"""
    JointLoopOptions(; kwargs...)

- `detection = JointDetectionOptions()`, `detect_sigma = 5.0`, `accept = :nu`: peaks are thresholded on
  `accept` (`:nu` or `:snm`) at `detect_sigma`
- `dedup = 1.5`: peak suppression radius (frame px)
- `gate = 2.0`: wing-gate factor (`0` disables it).  It compares each peak with the brighter
  peaks of the same pass only, so it acts in pass 1, where bright stars are still peaks, and
  gates almost nothing once they are fitted and subtracted.  With it, a masked core (frame pixels
  masked in most of the images covering them: a saturated star's core, or a bad pixel the dithers
  do not move off; `masked_cores`) keeps only the most significant of the peaks both gates
  kept in pass 1, whatever their offsets, since no data there tell the peaks apart and the model
  is still empty (`one_per_core`); the history counts those with the wing gate's
- `blend_threshold = 0.2`, `blend_threshold_initial = blend_threshold === nothing ? nothing : 2.0`,
  `blend_passes = 2`: the single-image fitter's model-based blend gate (see
  [`CrowdPhot.fit_all_stars_simultaneous_multipass`](@ref)), based on crowdsource.  A peak
  is kept only if its seed's light (the detector's `joint_point` flux without the local level, as
  the new source starts with) in its own pixel exceeds `t` times the rendered model's there,
  summed over the images with S/N weights (`blend_terms`); `t = blend_threshold_initial`
  on passes `1:blend_passes`, `blend_threshold` afterwards, and `nothing` does not gate.  It cannot
  gate in pass 1 (the model is empty), so it complements the wing gate.  A peak whose pixel is
  masked in every image (a saturated core) is judged with those images weighted equally, against
  the model rendered there, so that a fitted star's core admits no fragments of it; gated peaks
  are not logged as discarded.  Helps prevent spurious detections in the wings of bright stars.
- `band_weights = Dict()`: detection weights per band (missing bands weigh 1)
- `min_separation = 1.0` (frame px): new peaks within this of a catalog or discarded source are dropped
  (discarded: pruned in a pass after the first, whose background still holds the stars' light);
  `0` drops none
- `discard_passes = nothing`: how many passes a discarded source blocks re-detection for
  (`nothing`: the rest of the run; `0`: never).  The log stops a spurious peak from being
  re-detected and pruned in every pass, but also keeps out real stars pruned while a bright
  neighbor's flux was still converging
- `prune_snr_min = 3 detect_sigma / 5`, `prune_separation = 0.5` (frame px): after each pass's fit, sources below
  `prune_snr_min` (joint significance) are pruned, then, from the most significant down, any source within
  `prune_separation` of one already kept

  Both are tighter than the single-image defaults (1.5 and 1.0): a blend's second star can only
  enter as a residual peak near the first, which `min_separation = 1.5` rejects.  On simulated
  Roman fields 1.0 / 0.5 resolved 3x more input pairs closer than 1.5 px and gained ~2% true
  sources at a fixed false count; 0.5 / 0.5 gained no more pairs and, with one exposure per
  band, doubled the split-star fragments.
- `min_growth = 0.01`, `max_iter = 10`: from pass 3 on, stop once a pass's new sources that
  survive pruning are at most `min_growth` times the catalog; `max_iter` caps the passes
  (`min_growth = 0` runs exactly `max_iter`).  A relative rule, unlike an absolute count of
  new sources, so the pass count does not grow with the field's area: on simulated
  Roman fields of 6k to 100k sources, growth after passes 2, 3 and 4 was ~17%, ~2.5% and
  0.3-0.8%, so the default stops after 4 passes at every size.
- `fit = JointFitOptions()`, `error_neighbors = 8`
- `background`: the background keywords `bkg_box_size = 20` (the side of a mesh box, native pixels of each image, or
  `(ny, nx)`; one mesh for the level and RMS maps, in every pass), `bkg_estimator = SExtractorBackground()`,
  `bkg_rms_estimator = MADStdRMS()`, and the mesh's settings, `Background2D`'s: `fill_value = 0.0`, `filter_size = 3`
  (the median filter over the mesh, in boxes, or `(ny, nx)`), `exclude_percentile = 10.0`, `sigma = 3.0` (the
  clipping of each box's pixels; `nothing` clips none) and `maxiters = 10`.  Any other key throws when the options are
  made.  The options hold every key, the defaults filled in and the sizes as `(ny, nx)`, so options given with or
  without a default's key are the same.  Pixels with zero fit weight are masked.
- `device_background = true`: estimate the background on the backend ([`background2d!`]);
  boxes over $MAX_BOX_PIXELS pixels and the biweight estimators use the host `Background2D`
- `psf_refine = nothing`: a [`PSFRefineOptions`](@ref) refines the PSFs after the fit and prune
  of its passes (off by default)
- `background_covariance = false`: account for background structure that a band's images share
  (nebulosity, unresolved stars) in the final positions, fluxes, and their errors.
  The per-pixel weights treat the noise as
  independent, so on structured backgrounds the errors are too small, and each flux carries the local background
  error the mesh cannot follow.  After the terminal fit, the covariance of the background left in the residual is
  estimated per `bkg_box_size` mesh cell (in frame pixels) from the covariances between each band's images, as a
  PSF-shaped (confusion) term plus a smooth one. Cells too few images cover use the images' own estimates.  Each
  source then gets one Gauss-Newton step of its position and fluxes, with its neighbors held fixed, against the final
  residual weighted by the pixel noise plus that covariance and a PSF-model error (a per-band fraction of the sources'
  models, fitted from the residual where they are bright), and its errors gain the variance these add.
  The catalog gains `bkg_struct_b` and `bkg_flag_b` with this option enabled, and on request `bkg_err_ratio_b`
  and `bkg_shift_b` (see [Joint Output](@ref joint_output)).  Runs on the host, on any backend.  The estimate's time
  grows in proportion to the number of images per band.  Requires `fit.grad_support = :fit`
- `background_covariance_tol = 0.01`: how close to the best this background model allows each flux error is
  certified to be (relative excess); it states the result's accuracy and rarely needs changing
- `detect = true`: `false` skips detection in every pass, so the run fits, prunes, and refines the sources of
  `fit_joint_multipass`'s `initial_catalog` only (the `initial_catalog` is required). The growth rule does not
  apply, so the run takes `max_iter` passes, unless `psf_refine` has a `step_tol`: the run then ends after the first
  pass whose refinement met it (the PSF bootstrap's builder runs one refinement step per pass this way)
- `initial_prune = true`: if `false`, never drops a source of `initial_catalog` for its significance. Such a source is
  not pruned below `prune_snr_min`, wins a close pair against a detected source (two given sources both stay), and is
  kept by the terminal step even when its combined flux is not positive. A source its pixels do not constrain (none
  left, or too few to determine its position and fluxes) is still dropped
- `initial_fixed_positions = false`: `true` holds every source of `initial_catalog` at its given position, so only
  its fluxes are fitted (detected sources stay free)
"""
Base.@kwdef struct JointLoopOptions
    detection::JointDetectionOptions = JointDetectionOptions()
    detect_sigma::Float64 = 5.0
    accept::Symbol = :nu
    dedup::Float64 = 1.5
    gate::Float64 = 2.0
    blend_threshold::Union{Nothing, Float64} = 0.2
    blend_threshold_initial::Union{Nothing, Float64} = blend_threshold === nothing ? nothing : 2.0
    blend_passes::Int = 2
    band_weights::Dict{Symbol, Float64} = Dict{Symbol, Float64}()
    min_separation::Float64 = 1.0
    discard_passes::Union{Nothing, Int} = nothing
    prune_snr_min::Float64 = 3 * detect_sigma / 5
    prune_separation::Float64 = 0.5
    min_growth::Float64 = 0.01
    max_iter::Int = 10
    fit::JointFitOptions = JointFitOptions()
    error_neighbors::Int = 8
    background::NamedTuple = (;)
    device_background::Bool = true
    psf_refine::Union{Nothing, PSFRefineOptions} = nothing
    background_covariance::Bool = false
    background_covariance_tol::Float64 = 0.01
    detect::Bool = true
    initial_prune::Bool = true
    initial_fixed_positions::Bool = false
    # the background options are checked, and resolved, when the options are made
    function JointLoopOptions(args...)
        i = Base.fieldindex(JointLoopOptions, :background)
        return new(args[1:(i - 1)]..., _background_resolved(args[i]), args[(i + 1):end]...)
    end
end

# The `background` keywords, the types a plan reads them as, and their defaults.  Of the keywords of `Background2D` and
# `background2d!`, the mesh's settings are here; the rest are the loop's own (`mask`, `coverage_mask`, which a shared
# value would replace for every image, `estimator` and `rms_estimator`, which `bkg_estimator` and `bkg_rms_estimator`
# set) or internal (`mesh`).  `background2d!` takes its defaults from here.
const _BACKGROUND_OPTIONS = (; bkg_box_size = Union{Int, NTuple{2, Int}}, bkg_estimator = CrowdPhot.Background.AbstractBackgroundEstimator,
                              bkg_rms_estimator = CrowdPhot.Background.AbstractBackgroundRMSEstimator, fill_value = Float64,
                              filter_size = Union{Int, NTuple{2, Int}}, exclude_percentile = Float64, sigma = Union{Nothing, Float64, NTuple{2, Float64}},
                              maxiters = Int)
const _BACKGROUND_DEFAULTS = (; bkg_box_size = (20, 20), bkg_estimator = CrowdPhot.SExtractorBackground(), bkg_rms_estimator = CrowdPhot.MADStdRMS(),
                               fill_value = 0.0, filter_size = (3, 3), exclude_percentile = 10.0, sigma = 3.0, maxiters = 10)

_pair(n::Integer) = (Int(n), Int(n))
_pair(n) = Tuple(Int.(n))

# The background keywords `kw` with every default filled in and the sizes as `(ny, nx)`: the one check of them, wherever
# they are given (`JointLoopOptions`, and the generic FITS loader's `background`).
function _background_resolved(kw::NamedTuple)
    bad = setdiff(keys(kw), keys(_BACKGROUND_OPTIONS))
    isempty(bad) || throw(ArgumentError("unsupported background keyword(s) $(join(bad, ", ")); accepted: $(join(keys(_BACKGROUND_OPTIONS), ", "))"))
    r = merge(_BACKGROUND_DEFAULTS, kw)
    return merge(r, (; bkg_box_size = _pair(r.bkg_box_size), filter_size = _pair(r.filter_size)))
end

# The background keywords `kw` as the estimators take them: the mesh's box, the two estimators, and the mesh's settings.
function _background_settings(kw::NamedTuple)
    r = _background_resolved(kw)
    return (; box = r.bkg_box_size, estimator = r.bkg_estimator, rms_estimator = r.bkg_rms_estimator,
              kws = (; r.fill_value, r.filter_size, r.exclude_percentile, r.sigma, r.maxiters))
end

"""
Announce once per run why the background falls back to the host
`Background2D`: a `@warn` on a GPU, where each affected pass copies every image to the host and
back and the host estimator is ~25x slower than `background2d!`; an `@info` on the CPU, where it
costs ~1.3x.  Nothing is reported when `device_background = false` was asked for.
"""
function _report_background_fallback(b, o::JointLoopOptions, backend)
    o.device_background || return nothing
    why = String[]
    _device_estimator(b.estimator) || push!(why, "bkg_estimator = $(nameof(typeof(b.estimator)))")
    _device_rms(b.rms_estimator) || push!(why, "bkg_rms_estimator = $(nameof(typeof(b.rms_estimator)))")
    _device_box(b.box) || push!(why, "bkg_box_size = $(b.box)")
    isempty(why) && return nothing
    msg = "Joint background falls back to the host Background2D: " * join(why, ", ") *
          ".  The device estimator supports Mean/Median/SExtractor/MMM locations, Std/MADStd RMS and boxes up to $MAX_BOX_PIXELS pixels."
    is_cpu(backend) ? (@info msg) : (@warn msg)
    return nothing
end

# Whole-array steps of `_backgrounds!` as kernels: Base broadcasts over CPU arrays run on one
# thread, and the three outputs after the background share one pass on every backend.
@kernel function sub_kernel!(out, @Const(a), @Const(b))
    i = @index(Global)
    @inbounds out[i] = a[i] - b[i]
end

# detection residual raw - bkg - model and detection inverse variance 1 / rms² (zero where the
# rms or the fit weight is unusable)
@kernel function post_background_kernel!(det, div, @Const(raw), @Const(bkg), @Const(model), @Const(rms), @Const(w))
    i = @index(Global)
    T = eltype(det)
    @inbounds begin
        det[i] = (raw[i] - bkg[i]) - model[i]
        r = rms[i]; wi = w[i]
        div[i] = ifelse(isfinite(r) & (r > 0) & isfinite(wi) & (wi > 0), inv(r * r), zero(T))
    end
end

"""
Per image: the model at θ, then the background of raw - model, on the backend
(`background2d!`) or, for options it does not support, with the host `Background2D` (the
single-image `estimate_background_multipass`, threaded over images).  Writes the background into
`st.bkg` (the fit data is `sc.data - st.bkg`, formed in the cost kernel; `sc.data` stays the raw
images), and the detection residual (raw - background - model) and detection inverse variance
(1 / rms², zero where the fit weight is) into `st`.
"""
function _backgrounds!(st, θ, pass, o::JointLoopOptions)
    sc = st.sc; T = eltype(sc); b = st.bset; E = nimages(sc)
    model = st.work.model
    if size(θ, 2) > 0
        fp = footprint(sc, θ, st.rt)
        render!(model, sc, θ, fp)
        KA.synchronize(sc.backend); foreach(KA.unsafe_free!, (fp.ay, fp.ax, fp.mR))
    else
        fill!(model, zero(T))
    end
    if o.device_background && device_background_ok(b.box, b.estimator, b.rms_estimator)
        launch!(sub_kernel!, sc.backend, length(model), st.tmp, sc.data, model)
        for e in 1:E
            v(x) = image_view(sc, x, e)
            kw = (; estimator = b.estimator, rms_estimator = b.rms_estimator, mask = v(st.bmask), b.kws...)
            background2d!(v(st.bkg), v(st.rms), v(st.tmp), b.box; kw...)
        end
    else
        # the scene's cleaned arrays (JointScene's guard), not the raw images; no copy on the CPU backend
        host(x) = x isa Array ? x : Array(x)
        mh = host(model); dh = host(sc.data); wh = host(sc.weight)
        bk = Vector{Matrix{T}}(undef, E); rm = similar(bk)
        Threads.@threads :dynamic for e in 1:E
            v(x) = reshape(view(x, sc.offsets[e] + 1:sc.offsets[e + 1]), sc.dims[e])
            w = v(wh)
            opts = (; bkg_box_size = b.box, bkg_coarse_passes = 0, bkg_rms_box_size = b.box,
                      bkg_estimator = b.estimator, bkg_rms_estimator = b.rms_estimator, bkg_kws = b.kws, bkg_mask = map(x -> !(x > 0), w),
                      coverage_mask = nothing, fixed_inv_var = w)
            r = CrowdPhot.estimate_background_multipass(v(dh), v(mh), pass, opts)
            bk[e] = r.background; rm[e] = r.rms
        end
        copyto!(st.bkg, reduce(vcat, vec.(bk))); copyto!(st.rms, reduce(vcat, vec.(rm)))
    end
    launch!(post_background_kernel!, sc.backend, length(model), st.det_data, st.det_iv, sc.data, st.bkg, model, st.rms, sc.weight)
    return nothing
end

# The detection with its detector's local level off, for the new sources' seed fluxes (and the blend gate's): the model
# has no level, and a level fitted next to a bright star's over-subtracted wing (a negative residual) inflates the flux
# above it 2-4x.  Detection keeps the level, which absorbs the ePSF's wing and diffraction structure.  The banks do not
# depend on it.
_without_level(jd::JointDetection) = (d = jd.det;
    JointDetection(JointDetectionOptions(d.method, d.aperture_rad_fwhm, d.chi2_rad_fwhm, false, d.model_error, d.kernel_rad, d.subpixel_phases,
                                d.detection_oversampling, d.psf_regions), jd.grid, jd.banks, jd.tptr, jd.timg, jd.wf, jd.tile, jd.ntr))

# Uniform-bucket index answering "is there a point within `sep`?" (strictly, so `sep = 0` finds none).
# The buckets only need to be at least `sep` wide for the 3x3 scan to cover it; at least 1 px, as
# `find_peaks`' dedup grid, so a zero or tiny `sep` gives no infinite or overflowing bucket keys.
_sep_index(sep) = (; sep, cs = max(Float64(sep), 1.0), cells = Dict{NTuple{2, Int}, Vector{NTuple{2, Float64}}}())
_sep_add!(ix, u, v) = push!(get!(() -> NTuple{2, Float64}[], ix.cells, (floor(Int, u / ix.cs), floor(Int, v / ix.cs))), (u, v))
function _sep_hit(ix, u, v)
    cu = floor(Int, u / ix.cs); cv = floor(Int, v / ix.cs)
    for a in -1:1, b in -1:1, p in get(ix.cells, (cu + a, cv + b), NTuple{2, Float64}[])
        (p[1] - u)^2 + (p[2] - v)^2 < ix.sep^2 && return true
    end
    return false
end

"Joint detection on the pass's residuals: new (u, v) and per-band seed fluxes after the gate and dedup."
function _detect_new(st, θh, disc, o::JointLoopOptions, pass)
    sc = st.sc; jd = st.jd; K = jd.det.detection_oversampling
    maps = joint_maps(jd, sc, st.det_data, st.det_iv)
    pk = find_peaks(maps; floor = o.detect_sigma, dedup = o.dedup * K, accept = o.accept)
    foreach(KA.unsafe_free!, maps)                 # find_peaks' host reads have synchronized
    n_peaks = length(pk.y)
    n_gated = 0
    if st.tmpl !== nothing
        keep = wing_gate(pk, st.tmpl; gate = o.gate)
        n_gated = count(!, keep)
        pk = map(x -> x[keep], pk)
    end
    # the blend gate against the rendered model (st.work.model, set by _backgrounds! this pass)
    thr = pass <= o.blend_passes ? o.blend_threshold_initial : o.blend_threshold
    n_blend = 0
    jds = _without_level(jd)
    gate_flux = nothing                            # the gate's seed fluxes, per kept peak: the survivors' seeds
    if thr !== nothing && !isempty(pk.y)
        B = nbands(sc)
        uv = to_device(sc.backend, eltype(sc), permutedims(hcat((pk.y .- 0.5) ./ K .+ 0.5, (pk.x .- 0.5) ./ K .+ 0.5)))
        jpd = joint_point(jds, sc, st.det_data, st.det_iv, uv); seed = jpd[4:3 + B, :]
        btd = blend_terms(jd, sc, st.work.model, st.det_iv, uv, seed); bt = Array(btd)
        # a peak no image covers is not gated (a pixel masked in every image that covers it is: blend_terms)
        keep = [bt[3, i] == 0 || bt[1, i] > thr * bt[2, i] for i in axes(bt, 2)]
        n_blend = count(!, keep)
        pk = map(x -> x[keep], pk)
        gate_flux = Array(seed)[:, keep]
        foreach(KA.unsafe_free!, (uv, jpd, seed, btd))
    end
    # last, in pass 1, one peak per masked core among those both gates kept (counted with the wing gate's); later passes
    # the blend gate judges a core's peaks against the model, which then holds its star
    if pass == 1 && st.cores !== nothing && !isempty(pk.y)
        keep = one_per_core([core_of(st.cores, (pk.y[i] - 0.5) / K + 0.5, (pk.x[i] - 0.5) / K + 0.5) for i in eachindex(pk.y)])
        n_gated += count(!, keep)
        pk = map(x -> x[keep], pk)
        gate_flux === nothing || (gate_flux = gate_flux[:, keep])
    end
    occ = _sep_index(o.min_separation); dsc = _sep_index(o.min_separation)
    for s in axes(θh, 2); _sep_add!(occ, θh[1, s], θh[2, s]); end
    for (u, v) in disc; _sep_add!(dsc, u, v); end
    us = Float64[]; vs = Float64[]; nd_cat = 0; nd_disc = 0; kept = Int[]
    for i in eachindex(pk.y)                       # find_peaks orders by snm, descending
        u = (pk.y[i] - 0.5) / K + 0.5; v = (pk.x[i] - 0.5) / K + 0.5
        _sep_hit(occ, u, v) && (nd_cat += 1; continue)
        _sep_hit(dsc, u, v) && (nd_disc += 1; continue)
        push!(us, u); push!(vs, v); push!(kept, i)
        _sep_add!(occ, u, v)                       # mutual dedup within the batch
    end
    B = nbands(sc)
    flux = zeros(B, length(us))
    if gate_flux !== nothing
        flux .= map(x -> isfinite(x) ? Float64(x) : 0.0, gate_flux[:, kept])
    elseif !isempty(us)
        uv = to_device(sc.backend, eltype(sc), permutedims(hcat(us, vs)))
        jpd = joint_point(jds, sc, st.det_data, st.det_iv, uv); jp = Array(jpd)
        foreach(KA.unsafe_free!, (uv, jpd))
        flux .= map(x -> isfinite(x) ? Float64(x) : 0.0, jp[4:3 + B, :])
    end
    return (; u = us, v = vs, flux, n_peaks, n_gated, n_blend, nd_cat, nd_disc)
end

"Joint signed significance Stouffer_b(f_b sqrt(H_bb)) over bands with data (NaN without any)."
function _flux_significance(θh::AbstractMatrix, hdiag::AbstractMatrix)
    P, N = size(θh)
    js = fill(NaN, N)
    for s in 1:N
        acc = 0.0; nb = 0
        for b in 3:P
            h = hdiag[b, s]
            h > 0 || continue
            acc += θh[b, s] * sqrt(h); nb += 1
        end
        nb > 0 && (js[s] = acc / sqrt(nb))
    end
    return js
end

# Whether source `s`'s equilibrated own block (a `Linearization`'s `Hd`, over its parameters with information, the
# position only if free) is nonsingular to the precision `T` H was accumulated in: every parameter's information
# conditional on the others, 1/(A⁻¹)_pp, above 100 eps(T) (within a factor of the block's size of its least
# eigenvalue, and independent of the parameters' order).  `_flux_significance` sees only the fluxes' diagonal, so a
# source whose usable pixels cannot fix its position passes it (a star beyond a detector's edge, its wing on two
# unflagged pixels), and its covariance and background-covariance step are then the ridge's.  `M`, `V`: P x P buffers.
function _own_block_ok(M, V, Hd, hdiag, s, free_position::Bool, ::Type{T}) where {T}
    use(p) = hdiag[p, s] > 0 && (free_position || p > 2)
    m = 0
    @inbounds for p in axes(Hd, 1)
        use(p) || continue
        m += 1; k = 0
        for q in 1:p; use(q) && (M[k += 1, m] = Hd[q, p, s]); end
    end
    m <= 1 && return true
    _chol_upper!(M, m) || return false
    @inbounds for c in 1:m, r in m:-1:1                  # V = U⁻¹, so A⁻¹ = V Vᵀ
        t = r == c ? 1.0 : 0.0
        for j in (r + 1):m; t -= M[r, j] * V[j, c]; end
        V[r, c] = t / M[r, r]
    end
    @inbounds for i in 1:m
        t = 0.0; for j in i:m; t += V[i, j]^2; end
        100 * eps(T) * t < 1 || return false
    end
    return true
end

"""
Keep mask: finite parameters and significance >= snr_min, then close pairs (greedy by significance).  `protect[s]`:
kept whatever its finite significance, and kept in every close pair (protected sources are not tested against
each other).
"""
function _prune_keep(θh, js, snr_min, separation, protect = nothing)
    prot(s) = protect !== nothing && protect[s]
    keep = [all(isfinite, view(θh, :, s)) && isfinite(js[s]) && (prot(s) || js[s] >= snr_min) for s in eachindex(js)]
    n_snr = count(!, keep)
    ix = _sep_index(separation); n_close = 0
    for s in findall(keep); prot(s) && _sep_add!(ix, θh[1, s], θh[2, s]); end
    for s in sort(filter(!prot, findall(keep)); by = s -> -js[s])
        if _sep_hit(ix, θh[1, s], θh[2, s])
            keep[s] = false; n_close += 1
        else
            _sep_add!(ix, θh[1, s], θh[2, s])
        end
    end
    return keep, n_snr, n_close
end

"Why a given source `s` left the catalog in a pass's prune (`keep[s]` false), by the precedence of `initial_dropped`."
_prune_reason(θh, js, s, o::JointLoopOptions) = !all(isfinite, view(θh, :, s)) ? :nonfinite : !isfinite(js[s]) ? :unconstrained :
                                                 o.initial_prune && js[s] < o.prune_snr_min ? :pruned_snr : :pruned_close

"""
`fit_joint_multipass`'s `initial_catalog`, validated: `θ` (`nparams x N`, unknown fluxes 0), `known` (`B x N`, false
where a flux is to be seeded), and the `psf_star` and `psf_reserve` flags (`nothing` without the column).  Its
columns are read as properties (a NamedTuple of vectors, a StructArray such as a run's catalog, a DataFrame).
"""
function _initial_catalog(tbl, sc::JointScene{T}) where {T}
    for c in (:u, :v); c in Symbol.(propertynames(tbl)) || throw(ArgumentError("initial_catalog needs a column $c (frame coordinates)")); end
    # only the columns read here (a run's catalog has dozens more)
    names = filter(in(Symbol.(propertynames(tbl))), [:u, :v, (Symbol(:flux_, b) for b in sc.bands)..., :psf_star, :psf_reserve])
    cols = NamedTuple{Tuple(names)}(Tuple(collect(getproperty(tbl, c)) for c in names))
    N = length(cols.u); B = nbands(sc)
    all(c -> length(c) == N, cols) || throw(ArgumentError("initial_catalog's columns must have equal lengths"))
    θ = zeros(2 + B, N); known = trues(B, N)
    num(c, i) = (x = cols[c][i]; x isa Real ? Float64(x) : x === missing ? NaN : throw(ArgumentError("initial_catalog column $c row $i is not a number: $(repr(x))")))
    for (k, c) in enumerate((:u, :v)), i in 1:N
        x = num(c, i)
        isfinite(T(x)) || throw(ArgumentError("initial_catalog column $c row $i is not finite in $T: $x"))
        θ[k, i] = x
    end
    for (b, band) in enumerate(sc.bands)
        c = Symbol(:flux_, band)
        if c in names
            for i in 1:N
                x = num(c, i)
                isnan(x) && (known[b, i] = false; continue)
                isfinite(T(x)) || throw(ArgumentError("initial_catalog column $c row $i is not finite in $T: $x"))
                θ[2 + b, i] = x
            end
        else
            known[b, :] .= false
        end
    end
    flag(c) = c in names ? Bool[x isa Bool ? x : throw(ArgumentError("initial_catalog column $c must hold Bools, got $(repr(x))")) for x in cols[c]] : nothing
    return (; θ, known, psf_star = flag(:psf_star), psf_reserve = flag(:psf_reserve))
end

"""
How far a tabulated PSF reaches from its center in its shortest direction (native px): over its four table edges and,
for a `GriddedPSFModel`, over every node.  `Inf` for an analytic PSF, which has no edge.
"""
_psf_reach(p) = Inf
_psf_reach(p::GriddedPSFModel) = minimum(_psf_reach, p.psfs)
function _psf_reach(p::ImagePSF)
    ny, nx = size(p.data); sx, sy = p.oversampling; ox, oy = p.origin.x, p.origin.y   # as PSF.extent reads them
    return Float64(min((oy - 1) / sy, (ny - oy) / sy, (ox - 1) / sx, (nx - ox) / sx))
end

"""
A tabulated PSF (an `ImagePSF`, or a `GriddedPSFModel` of them) must reach the fit stamp's edge in every direction
(images `idx` of `psfs`).  Beyond its table a PSF is 0, so a smaller table can only be a wrong input (its oversampling
or size, say), which would bias every fit rather than just shorten the stamps.
"""
function _check_psf_extent(psfs, fit_rad, idx = eachindex(psfs))
    for e in idx
        r = _psf_reach(psfs[e])
        r >= fit_rad || throw(ArgumentError("image $e's PSF table reaches $(round(r; digits = 2)) px from its center (in its shortest " *
                                            "direction), less than fit_rad = $fit_rad px; set fit_rad <= $(floor(Int, r)), or check the PSF " *
                                            "(its oversampling and size)"))
    end
    return nothing
end

"""
Which sources of `θ` have a usable pixel (positive weight) within their fit stamp (half-width `R`) in some image,
as `linearize` builds the stamps (`stamp_eligible_kernel!`, `stamp_pixel`); `w` is the scene's weight on the host.
"""
function _supported(sc::JointScene, θ::AbstractMatrix, rt::RadiusTable, R::Integer, w = Array(sc.weight))
    N = size(θ, 2); E = nimages(sc)
    N == 0 && return Bool[]
    fp = footprint(sc, to_device(sc.backend, eltype(sc), θ), rt)
    ay, ax, mR = Array(fp.ay), Array(fp.ax), Array(fp.mR); foreach(KA.unsafe_free!, (fp.ay, fp.ax, fp.mR))
    return map(1:N) do s
        any(1:E) do e
            mR[s, e] > 0 || return false
            ny, nx = sc.dims[e]; o = sc.offsets[e]
            any(w[o + i + (j - 1) * ny] > 0 for j in max(1, ax[s, e] - R):min(nx, ax[s, e] + R), i in max(1, ay[s, e] - R):min(ny, ay[s, e] + R))
        end
    end
end

"""
Seed the unknown fluxes of the given sources (`known[b, s]` false) as `_detect_new` seeds a new peak's: the
detector's flux without its local level at the source's position, on the residual of a background estimated with
the known fluxes modeled.  Where no image of the band has data the seed is 0, as for new detections.
"""
function _seed_fluxes!(θh, known, st, o::JointLoopOptions)
    sc = st.sc; T = eltype(sc); B = nbands(sc)
    todo = findall(s -> !all(view(known, :, s)), axes(θh, 2))
    isempty(todo) && return θh
    θd = to_device(sc.backend, T, θh)
    _backgrounds!(st, θd, 1, o)                                    # the unknown fluxes are 0, so they model nothing
    uv = to_device(sc.backend, T, θh[1:2, todo])
    jpd = joint_point(_without_level(st.jd), sc, st.det_data, st.det_iv, uv); jp = Array(jpd)
    foreach(KA.unsafe_free!, (θd, uv, jpd))
    for (k, s) in enumerate(todo), b in 1:B
        known[b, s] && continue
        x = jp[3 + b, k]
        θh[2 + b, s] = isfinite(x) ? Float64(x) : 0.0
    end
    return θh
end

# Rough peak memory (bytes) of a pass over `npix` image pixels of `E` images in `B` bands with N sources and
# np pairs: the per-pixel arrays at a constant per image pixel (live arrays plus uncollected garbage, the input images'
# pixels included): on the CPU 87 B in Float64 (the measured Roman-field peak at 2000 px images less its source rows)
# and 56 B in Float32 (the M13 core cell's fit, 4 to 18 images: 48 B for the fit's rise and 8 B for the cutouts); 56 B on
# Metal; plus H (own and pair blocks) and its finalize host copy exactly, plus on GPUs the render's stamp buffer and pair
# buckets, live during the fit's trial renders (the run's peak).  `plan_tiles` uses it before any scene exists.
_memory_estimate(npix, E, B, N, np, backend, ::Type{T}) where {T} =
    (is_cpu(backend) ? (sizeof(T) <= 4 ? 56 : 87) : 56) * npix + 2 * (2 + B)^2 * sizeof(T) * (N + np) +
    (is_cpu(backend) ? 0 : sizeof(T) * RENDER_WORDS + 4 * N * (E + 1))
_memory_estimate(sc::JointScene, N, np) = _memory_estimate(length(sc.data), nimages(sc), nbands(sc), N, np, sc.backend, eltype(sc))

"""
    fit_joint_multipass(images, frame; backend = KernelAbstractions.CPU(), T = Float64, product_eltype = Float32,
                        options = JointLoopOptions(), show_trace = false, products = (), coadd_options = (;), columns = (),
                        initial_catalog = nothing) -> NamedTuple

Joint multipass photometry of `images` (`JointImage`s) with source positions on `frame`.
Results are reproducible run to run and across thread counts; `backend`, `T` and package versions change
them at the rounding level, which the multipass loop can grow into catalog differences (see
"Reproducibility" in the documentation).
Returns `catalog`, a `StructArray` (a Tables.jl table) with one row per source: `source_id`, the position on `frame` and
the sky with its errors, the band fluxes and their errors, significances, `nimg`, `pass_number` and the statistics
([Joint Output](@ref joint_output) describes every column); `forced`, the forced-photometry table when `columns`
includes `:flux_forced` (else `nothing`); the `bands` order (the order of the catalog's per-band columns); the per-pass
`history` (with PSF refinement, `refine` holds per PSF group the step's star counts, IRLS
iterations, median χ²/dof of fitting and reserved stars, and their mean residual / flux by ring
and S/N bin), whose `mem_est` is a rough peak memory in bytes (a warning is logged once on the CPU
or an Apple GPU if it exceeds half of `Sys.total_memory()`); whether the stopping rule fired
(`converged`; also when a pass ends with an empty catalog); `products`; with PSF refinement, the refined `psfs` and `psf_stars`, a
`StructArray` with one row per (star, PSF group) of the last refinement's step: `row` (the
star's `catalog` row), `group`, `band`, `reserve`, `rejected` (by the star-level test or `max_masked`), `fit`
(constrained the PSF to the end of the step), `snr`, and the star's `chi2` over its usable pixels
at the solution with `dof` (pixels - 3); and `maps`, the frame-to-image maps the fit used, one
[`PolyMap`](@ref) per image in `images` order: `maps[e](u, v)` gives a frame position's `(y, x)` in
image `e`'s parent's pixels (1-based, as its `to_sky` takes them: a window's own indices plus its `origin`)
and the Jacobian `[dy/du dy/dv; dx/du dx/dv]`, which carries the position covariance to the image,
`J * [u_err² uv_cov; uv_cov v_err²] * J'`.  The maps are Float64 on the host; the fit evaluated them in `T`.
`background_covariance` is `nothing` unless `options.background_covariance` is on; then it summarizes the model:
per band the frame mesh's (`box` frame px) covariance parameters `a`, `b` and `ell`
(NaN where no cell estimate), the PSF-model error's `eps2`, `mean_columns` (the solve's mean size), the counts of
the catalog's `bkg_flag` values 1 (`n_capped`), 2 (`n_unavailable`) and of sources with flag 3 (`n_failed`), and the
times `t_estimate`, `t_solve` and `t_steps`.

`columns` adds statistics to the catalog's default set by name (Symbols or strings), and `:flux_forced` returns the
`forced` table. [Joint Output](@ref joint_output) lists them, how they are measured, and which are computed together.
An unknown name, or one whose option is off, throws.  `t_setup`, `t_final` and `t_statistics` (part of `t_final`) are
the seconds spent.

`show_trace = true` logs the run as it goes (Julia's logging, `@info`, so it goes where the active logger sends it,
by default stderr): the setup's time, then a table with a row per pass as it ends (the peaks found, the new sources,
those pruned, the catalog's size, its growth, which the `min_growth` rule stops on, and the pass's seconds),
with PSF refinement a line per PSF group (its stars, reserved and rejected, and the χ²/dof of the fitted and of the
reserved stars), and how the passes ended and the final fit's time.

`initial_catalog` starts the run from given sources (a warm start) instead of an empty catalog. Its columns are read
by name, so it may be a NamedTuple of vectors, a `StructArray` such as a run's `catalog`, or a DataFrame. `u` and `v`
(frame px) are required; sky positions convert with `world_to_grid(frame, ra, dec)`. A band's `flux_<band>` is its
starting flux, and a missing column, `NaN`, or `missing` means the flux is unknown, which the run then seeds as it
seeds a new detection's. `psf_star` flags the stars that `PSFRefineOptions(star_selection = :flagged)` may use, and
`psf_reserve` sets the refinement's reserved stars. Other columns are ignored. The first pass's background is
estimated with the given sources modeled, and `JointLoopOptions`' `detect`, `initial_prune`, and
`initial_fixed_positions` control detection, the given sources' pruning, and their positions. The catalog then gains
`initial_row`, and `initial_dropped` lists the given sources the run dropped and why (see
[Joint Output](@ref joint_output)); without an `initial_catalog` it is `nothing`. A warm start is a new fit from the
given catalog, not a continuation of the run that made it.

`products` lists the arrays to return, on the host in `product_eltype` regardless of `T` (the image
counts `:nimg` and `:coadd_nimg` in `Int32`), at the final catalog (the background and RMS are
the terminal pass's, the ones the final fit used); `products.grid` is always the detection grid
(`TanGrid`):
- per image, one matrix per image in `images` order on its pixel grid (a window's own, for a window), in the image's
  data units (divide by its `flux_scale` for its band's flux units): `:background`, `:rms` (the measured background
  RMS), `:model` (the fit's model of the image: the background plus every source), `:residual` (data - model; `NaN`
  where the fit had a weight of 0), so that data, model and residual compare side by side;
- detection maps, one matrix on `products.grid`: `:nu` (the calibrated joint significance),
  `:snm` (`ν / √(χ²_red + 0.25)`, the statistic peaks are found on), `:chi2` (`χ²_red`), each
  computed on data - background, the same three with suffix `_residual` computed on the final
  residual (what a further detection pass would search), and `:nimg` (images with data at each
  node).  `:chi2` needs `method = :dolphot`;
- per-band coadds on `products.grid` ([`coadd`](@ref) of the images with the final background,
  RMS and sources' model, computed from the scene's own arrays; `:coadd_model` the background plus the sources, as
  `:model`), each a `NamedTuple` keyed by band:
  `:coadd_data`, `:coadd_background`, `:coadd_model`, `:coadd_residual`, `:coadd_rms`,
  `:coadd_weight`, `:coadd_nimg`, which `:coadd` requests together (one pass per band), and `:coadd_rms_aperture`,
  the per-pixel noise for sums over large areas such as aperture photometry on the coadd, which
  must be requested by name (it costs two more passes per band and an array of the band's input
  pixels; see `coadd`).  `coadd_options` passes `pixfrac`, `units`, `weight`, `clip`,
  `clip_grow`, `clip_model_error` and `clip_min_images` to `coadd`.
"""
function fit_joint_multipass(images::AbstractVector{<:JointImage}, frame::TanGrid; backend = KA.CPU(), T::Type{<:AbstractFloat} = Float64,
        product_eltype::Type{<:AbstractFloat} = Float32, options::JointLoopOptions = JointLoopOptions(), show_trace::Bool = false, products = (),
        coadd_options::NamedTuple = (;), columns = (), initial_catalog = nothing)
    o = options
    warm = initial_catalog !== nothing
    o.detect || warm || throw(ArgumentError("detect = false needs an initial_catalog: there is nothing to fit"))
    o.psf_refine !== nothing && o.psf_refine.star_selection === :flagged && !warm &&
        throw(ArgumentError("psf_refine star_selection = :flagged needs an initial_catalog with a psf_star column"))
    products = _check_run_args(o, products, coadd_options)
    request = catalog_request(columns, o)
    _check_epochs(images, request); _check_wings(images, request)
    t_setup = @elapsed begin
        sc = JointScene(images, frame; backend, T)
        _check_bands(sc.bands, request)
        psfs = [im.psf for im in images]; offs = [Float64.(im.origin) for im in images]
        f = o.fit
        _check_psf_extent(psfs, f.fit_rad)
        rt = RadiusTable(sc, psfs, [im.weight for im in images]; model_rad = f.model_rad, nsigma = f.model_rad_nsigma, f.fit_rad, f.model_rad_max)
        jd = JointDetection(sc, psfs, offs, o.detection; weights = o.band_weights)
        bset = _background_settings(o.background)
        _report_background_fallback(bset, o, backend)
        det_data = similar(sc.data); det_iv = similar(sc.data)
        # the template depends only on the exposures' PSFs, orientations and weights: once per run,
        # with the detection buffers (not yet in use) as scratch
        ivs = [median(filter(w -> isfinite(w) && w > 0, vec(im.weight))) for im in images]
        tmpl = o.gate > 0 ? wing_template(jd, sc, ivs; data = det_data, iv = det_iv) : nothing
        cores = tmpl === nothing ? nothing : masked_cores(sc)              # the wing gate's masked cores
        # the scene's data stay the raw images; the fit subtracts each pass's background (work.bkg)
        bkg = KA.zeros(sc.backend, T, length(sc.data))
        st = (; sc, images, rt, jd, tmpl, cores, work = LinearizeWork(sc; bkg), bset,
                bkg, rms = similar(sc.data), tmp = similar(sc.data), bmask = map!(w -> !(isfinite(w) && w > 0), KA.allocate(sc.backend, Bool, length(sc.weight)), sc.weight),
                det_data, det_iv, psfs, offs, ivs)
        groups = o.psf_refine === nothing ? nothing : _refine_setup(sc, psfs, o.psf_refine, f.fit_rad)
    end
    P = nparams(sc); B = nbands(sc)
    θh = zeros(P, 0); born = Int[]; disc = NTuple{3, Float64}[]   # (u, v, pass pruned)
    # reserved PSF stars, drawn per source at detection in detection order; the last refinement's star rows
    rrng = groups === nothing ? nothing : Random.MersenneTwister(o.psf_refine.reserve_seed)
    resv = Bool[]; psf_stars = nothing
    # warm start: each source's initial_catalog row (0: detected) and psf_star flag, and the given sources dropped
    irow = Int32[]; pstar = Bool[]; dropped = (; initial_row = Int32[], pass = Int[], reason = Symbol[]); uv0 = zeros(2, 0)
    drop!(rows, pass, why) = (append!(dropped.initial_row, rows); append!(dropped.pass, fill(pass, length(rows))); append!(dropped.reason, fill(why, length(rows))))
    if warm
        ini = _initial_catalog(initial_catalog, sc)
        groups !== nothing && o.psf_refine.star_selection === :flagged && ini.psf_star === nothing &&
            throw(ArgumentError("psf_refine star_selection = :flagged needs a psf_star column in initial_catalog"))
        sup = _supported(sc, ini.θ, rt, f.fit_rad)
        drop!(Int32.(findall(!, sup)), 0, :no_support)
        θh = ini.θ[:, sup]; irow = Int32.(findall(sup)); n = length(irow); born = zeros(Int, n); uv0 = ini.θ[1:2, :]
        pstar = ini.psf_star === nothing ? falses(n) : ini.psf_star[sup]
        resv = ini.psf_reserve !== nothing ? ini.psf_reserve[sup] : rrng === nothing ? falses(n) : rand(rrng, n) .< o.psf_refine.reserve_frac
        _seed_fluxes!(θh, ini.known[:, sup], st, o)
        nd = let ix = _sep_index(o.min_separation), c = 0
            for s in 1:n; _sep_hit(ix, θh[1, s], θh[2, s]) ? (c += 1) : _sep_add!(ix, θh[1, s], θh[2, s]); end; c
        end
        nd > 0 && @info "initial_catalog: $nd sources lie within min_separation = $(o.min_separation) of another given source"
    end
    n_given = length(irow)
    # fixed positions: out of every fit's solve (`fixed`), and restored from the input after each fit and refinement,
    # in Float64 (a fit in T = Float32 would round them)
    fixpos = warm && o.initial_fixed_positions
    restore!(θ) = (fixpos && for s in axes(θ, 2); irow[s] > 0 && (θ[1, s] = uv0[1, irow[s]]; θ[2, s] = uv0[2, irow[s]]); end; θ)
    warm_h() = warm ? (; n_initial = n_given, n_initial_surviving = count(>(0), irow)) : (;)
    no_det = (; u = Float64[], v = Float64[], flux = zeros(B, 0), n_peaks = 0, n_gated = 0, n_blend = 0, nd_cat = 0, nd_disc = 0)
    λ = f.damping_init; history = NamedTuple[]; converged = false; pass_run = 0; mem_warned = false
    show_trace && (@info "  setup $(_seconds(t_setup)) s: $(length(images)) image$(length(images) == 1 ? "" : "s"), bands $(join(sc.bands, ", ")), frame $(frame.ny) x $(frame.nx) px";
                   @info _TRACE_HEADER)
    for pass in 1:o.max_iter
        pass_run = pass
        θd = to_device(backend, T, θh)
        t_bkg = @elapsed _backgrounds!(st, θd, pass, o)
        KA.unsafe_free!(θd)                        # _backgrounds! has synchronized
        o.discard_passes === nothing || filter!(d -> pass - d[3] <= o.discard_passes, disc)
        t_det = @elapsed dn = o.detect ? _detect_new(st, θh, disc, o, pass) : no_det
        θh = hcat(θh, vcat(dn.u', dn.v', dn.flux)); append!(born, fill(pass, length(dn.u)))
        append!(resv, rrng === nothing ? falses(length(dn.u)) : rand(rrng, length(dn.u)) .< o.psf_refine.reserve_frac)
        append!(irow, zeros(Int32, length(dn.u))); append!(pstar, falses(length(dn.u)))
        n_new = length(dn.u)
        # an empty catalog leaves the model blank, so every later pass would repeat this one exactly: done
        # (an empty field or tile is a result, not an error)
        if isempty(born)
            push!(history, merge((; pass, dn.n_peaks, n_new = 0, n_catalog = 0), warm_h()))
            show_trace && _trace_row(pass, dn.n_peaks, 0, 0, 0, "-", t_bkg + t_det)
            converged = true
            break
        end
        # the given sources are new to the first fit's damping floor, as a cold run's first detections are
        fx = fixpos ? to_device(backend, UInt8, irow .> 0) : nothing
        θd = to_device(backend, T, θh)
        t_fit = @elapsed r = fit_pass(sc, θd, rt, f, λ; n_new = n_new + (pass == 1 ? n_given : 0), work = st.work, fixed = fx)
        mem_est = _memory_estimate(sc, size(r.θ, 2), size(r.lin.Ho, 3))
        θh = restore!(Float64.(Array(r.θ))); λ = r.damping
        hd = Array(r.lin.hdiag)
        js = _flux_significance(θh, hd)
        js[Array(r.lin.nimg) .== 0] .= NaN
        free!(r.lin); foreach(KA.unsafe_free!, (θd, r.θ)); fx === nothing || KA.unsafe_free!(fx)   # the host reads above have synchronized
        keep, n_snr, n_close = _prune_keep(θh, js, o.prune_snr_min, o.prune_separation, o.initial_prune ? nothing : irow .> 0)
        # pass 1 fits against a background that still holds every star's light, so its prunes include
        # real faint stars; logging them would block their re-detection for the rest of the run (on
        # a crowded Roman tile, leaving them out kept 123 more true sources for 10 more spurious ones).
        # Given sources were modeled in pass 1's background, so their prunes are logged
        for s in findall(!, keep)
            (pass > 1 || irow[s] > 0) && push!(disc, (θh[1, s], θh[2, s], pass))
            irow[s] > 0 && drop!(irow[s], pass, _prune_reason(θh, js, s, o))
        end
        θh = θh[:, keep]; born = born[keep]; resv = resv[keep]; irow = irow[keep]; pstar = pstar[keep]
        psf_stars = _remap_psf_stars(psf_stars, keep)
        n_surv = count(==(pass), born)
        # PSF refinement after the prune (refining before it hurt on undithered data); the stars' updates are kept
        t_refine = 0.0; refine = nothing
        if groups !== nothing && pass in o.psf_refine.passes && size(θh, 2) > 0
            # the refinement moves fixed sources as nuisance parameters; their positions are restored after it
            flagged = o.psf_refine.star_selection === :flagged ? pstar : nothing
            t_refine = @elapsed (st, θh, refine, psf_stars) = _refine!(st, groups, θh, hd[:, keep], o; reserve = resv, flagged)
            restore!(θh)
            rt = st.rt
            # the fit's arrays are still live during the refinement, whose groups run one at a time
            mem_est += maximum(g -> g.mem_est, refine)
        end
        if !mem_warned && (is_cpu(backend) || Sys.isapple()) && mem_est > Sys.total_memory() / 2
            mem_warned = true
            @warn "Estimated peak memory $(round(mem_est / 1e9, digits = 1)) GB at pass $pass ($(size(r.θ, 2)) sources) exceeds half of the system memory ($(round(Sys.total_memory() / 1e9, digits = 1)) GB); fit a smaller area per run."
        end
        h = (; pass, dn.n_peaks, dn.n_gated, n_blend_rejected = dn.n_blend, n_dup_cat = dn.nd_cat, n_dup_disc = dn.nd_disc, n_new, n_pruned_snr = n_snr,
               n_pruned_close = n_close, n_catalog = length(born), n_new_surviving = n_surv, damping = λ, r.stats..., mem_est, t_bkg, t_det, t_fit,
               t_refine, refine)
        h = merge(h, warm_h())
        push!(history, h)
        show_trace && _trace_pass(h)
        # everything pruned: as an empty detection, the next pass would repeat this one
        if isempty(born)
            converged = true
            break
        end
        # growth after passes 1 and 2 is always large, so the rule starts at pass 3; without detection nothing grows
        if o.detect && pass >= 3 && o.min_growth > 0 && n_surv <= o.min_growth * length(born)
            converged = true
            break
        end
        # without detection, a pass whose refinement met psf_refine's step_tol ends the run: a later pass would refit the
        # same sources with a PSF that no longer changes
        settled = refine !== nothing && o.psf_refine.step_tol !== nothing && all(r -> r.steps_converged, refine)
        if !o.detect && settled
            converged = true
            break
        end
        !o.detect && o.psf_refine !== nothing && o.psf_refine.step_tol !== nothing && pass == o.max_iter &&
            @warn "psf_refine's step_tol = $(o.psf_refine.step_tol) was not met in max_iter = $(o.max_iter) passes without detection"
    end
    show_trace && @info "  " * (converged ? "converged after $pass_run pass$(pass_run == 1 ? "" : "es")" : "stopped at max_iter = $(o.max_iter) passes, not converged") *
                        "; the final fit follows"
    t_final = @elapsed begin
        cat, prods, ok, why, bkgcov, forced, t_statistics = _terminal_and_finalize(st, θh, born, λ, pass_run + 1, o, products, coadd_options,
                                                                                   product_eltype, request; irow = warm ? irow : nothing,
                                                                                   fixuv = fixpos ? [irow[s] > 0 ? uv0[k, irow[s]] : NaN for k in 1:2, s in eachindex(irow)] : nothing)
        psf_stars = _remap_psf_stars(psf_stars, ok)
        for s in findall(!, ok); irow[s] > 0 && drop!(irow[s], pass_run + 1, why[s]); end
    end
    initial_dropped = warm ? StructArray(map(x -> x[sortperm(dropped.initial_row)], dropped)) : nothing
    # every result is on the host: return the device memory now, since a GPU array's is otherwise held
    # until the GC finalizes it, which host memory pressure barely drives (a no-op on the CPU)
    bk = st.jd.banks
    foreach(KA.unsafe_free!, (sc.data, sc.weight, st.bkg, st.rms, st.tmp, st.bmask, st.det_data, st.det_iv, st.work.model, st.work.resid,
                              st.work.mask, bk.P, bk.c, bk.cχ, bk.rng))
    psf_stars = psf_stars === nothing ? nothing : StructArray(merge((; row = psf_stars.col), Base.structdiff(psf_stars, (; col = 0))))
    show_trace && @info "  final fit and statistics $(_seconds(t_final)) s: $(length(cat)) sources"
    maps = [_shift(m, im.origin) for (m, im) in zip(sc.maps, images)]      # in the parents' pixels
    return (; catalog = cat, bands = sc.bands, history, converged, products = prods, psfs = st.psfs, psf_stars, maps, background_covariance = bkgcov,
            forced, initial_dropped, t_setup, t_final, t_statistics)
end

# `show_trace`'s table: one row per pass, and with PSF refinement one line per PSF group, each a logged message.
_seconds(t) = round(t; digits = 1)
const _TRACE_HEADER = "  pass    peaks      new   pruned   catalog   growth  seconds"
_trace_row(cols...) = @info "  " * join(lpad.((cols[1:6]..., _seconds(cols[7])), (4, 8, 8, 8, 9, 8, 8)), " ")
function _trace_pass(h)
    growth = h.n_catalog > 0 ? "$(round(100 * h.n_new_surviving / h.n_catalog; digits = 1))%" : "-"
    _trace_row(h.pass, h.n_peaks, h.n_new, h.n_pruned_snr + h.n_pruned_close, h.n_catalog, growth, h.t_bkg + h.t_det + h.t_fit + h.t_refine)
    h.refine === nothing && return
    for r in h.refine
        @info "        PSF $(r.band): $(r.nsel) stars ($(r.n_reserve) reserved, $(r.n_rejected) rejected), χ²/dof fit $(round(r.chi2_fit; sigdigits = 3)), reserved $(round(r.chi2_reserve; sigdigits = 3))"
    end
end

# The `coadd_options` `fit_joint_multipass` passes to `coadd`, with the types a plan file reads them as.
const _COADD_OPTIONS = (; pixfrac = Float64, units = Symbol, weight = Symbol, clip = Union{Nothing, Float64}, clip_grow = Int, clip_model_error = Float64,
                         clip_min_images = Int)

"Checks of `fit_joint_multipass`'s arguments that need no data; `products` with `:coadd` expanded."
function _check_run_args(o::JointLoopOptions, products, coadd_options)
    o.accept in (:nu, :snm) || throw(ArgumentError("accept must be :nu or :snm"))
    o.discard_passes === nothing || o.discard_passes >= 0 || throw(ArgumentError("discard_passes must be nothing or >= 0, got $(o.discard_passes)"))
    o.min_separation >= 0 && o.prune_separation >= 0 ||
        throw(ArgumentError("min_separation and prune_separation must be >= 0 (0 turns the check off), got $(o.min_separation) and $(o.prune_separation)"))
    o.fit.grad_support in (:fit, :model) || throw(ArgumentError("grad_support must be :fit or :model, got :$(o.fit.grad_support)"))
    o.fit.max_flux_step > 0 || throw(ArgumentError("max_flux_step must be > 0, got $(o.fit.max_flux_step)"))
    0 < o.background_covariance_tol < 1 ||
        throw(ArgumentError("background_covariance_tol must be in (0, 1), got $(o.background_covariance_tol)"))
    # the finalize step's increment compares its stamps' information with the fit's own block, which then also holds
    # model-wing pixels
    o.background_covariance && o.fit.grad_support === :model &&
        throw(ArgumentError("background_covariance needs fit.grad_support = :fit"))
    products = Tuple(unique(Iterators.flatten(p === :coadd ? _COADD_DEFAULT : (p,) for p in products)))
    avail = (_IMAGE_PRODUCTS..., _MAP_PRODUCTS..., _COADD_PRODUCTS...)
    bad = setdiff(products, avail)
    isempty(bad) || throw(ArgumentError("unknown products $(join(bad, ", ")); available: $(join(avail, ", ")), coadd"))
    okc = keys(_COADD_OPTIONS)
    badc = setdiff(keys(coadd_options), okc)
    isempty(badc) || throw(ArgumentError("unsupported coadd_options $(join(badc, ", ")); accepted: $(join(okc, ", "))"))
    !uses_chi(o.detection) && any(in(products), (:chi2, :chi2_residual)) &&
        throw(ArgumentError("products :chi2 and :chi2_residual need a detector with a χ² (method = :dolphot), not method = $(repr(o.detection.method))"))
    return products
end


# The `products` of `fit_joint_multipass`: per-image arrays on each image's pixel grid, and
# detection maps on the detection grid (`_residual`: on the final residual, else on data - background).
const _IMAGE_PRODUCTS = (:background, :rms, :model, :residual)
const _MAP_PRODUCTS = (:nu, :snm, :chi2, :nu_residual, :snm_residual, :chi2_residual, :nimg)

"The requested `products` at the final catalog θh, in `product_eltype` (counts `Int32`), plus the detection `grid`."
function _products(st, θh, products, coadd_options, product_eltype; rendered = false)
    sc = st.sc; be = sc.backend; T = eltype(sc); model = st.work.model
    isempty(products) && return (; grid = st.jd.grid)
    # the final model and residual raw - bkg - model, and the detection inverse variance, as each pass forms them;
    # `rendered`: the finalize step formed them at θh already
    if !rendered
        θd = to_device(be, T, θh)
        size(θh, 2) > 0 ? render!(model, sc, θd, footprint(sc, θd, st.rt)) : fill!(model, zero(T))
        launch!(post_background_kernel!, be, length(model), st.det_data, st.det_iv, sc.data, st.bkg, model, st.rms, sc.weight)
    end
    host(x) = convert(Array{product_eltype}, Array(x))   # no copy when the fit's `T` is `product_eltype`
    per_image(x) = (h = host(x); [reshape(h[(sc.offsets[e] + 1):sc.offsets[e + 1]], sc.dims[e]) for e in 1:nimages(sc)])
    vals = Dict{Symbol, Any}()
    for (p, x) in ((:background, st.bkg), (:rms, st.rms), (:residual, st.det_data))
        p in products && (vals[p] = per_image(x))
    end
    :model in products && (vals[:model] = per_image(model .+ st.bkg))      # the sources and the background
    if haskey(vals, :residual)  # NaN where the fit had weight 0, as a viewer should show it
        w = Array(sc.weight)
        for (e, r) in enumerate(vals[:residual]); r[view(w, (sc.offsets[e] + 1):sc.offsets[e + 1]) .== 0] .= NaN; end
    end
    want(names) = any(in(products), names)
    function maps!(data, suffix)
        m = joint_maps(st.jd, sc, data, st.det_iv)
        vals[Symbol(:nu, suffix)] = host(m.ν); vals[Symbol(:snm, suffix)] = host(m.snm); vals[Symbol(:chi2, suffix)] = host(m.χ2)
        vals[:nimg] = Array(m.nimg)
    end
    want((:nu_residual, :snm_residual, :chi2_residual)) && maps!(st.det_data, :_residual)
    if want((:nu, :snm, :chi2)) || (:nimg in products && !haskey(vals, :nimg))
        launch!(sub_kernel!, be, length(model), st.tmp, sc.data, st.bkg)
        maps!(st.tmp, Symbol(""))
    end
    cq = Tuple(q for (q, p) in zip(_COADD_QUANTITIES, _COADD_PRODUCTS) if p in products)
    if !isempty(cq)
        # the scene's arrays and PolyMaps (frame -> image; the detection grid is K times finer)
        inp = (; data = sc.data, weight = sc.weight, bkg = st.bkg, rms = st.rms, model)
        C = _coadd(sc.dev, sc.footprints, sc.bands, st.jd.grid, st.jd.det.detection_oversampling, inp, cq; backend = be, T, coadd_options...)
        for q in cq; vals[Symbol(:coadd_, q)] = q === :nimg ? C[q] : map(host, C[q]); end   # per band
    end
    names = Tuple(p for p in (_IMAGE_PRODUCTS..., _MAP_PRODUCTS..., _COADD_PRODUCTS...) if p in products)
    return NamedTuple{(names..., :grid)}((map(p -> vals[p], names)..., st.jd.grid))
end

"""
The terminal pass (background, refit, no detection or pruning), finalize (with the background covariance and PSF-model
error when `background_covariance` is on) and the requested products; the sources kept; and the background covariance's summary (`nothing` when
off).  `request`: the optional catalog statistics (`catalog_request`).
"""
function _terminal_and_finalize(st, θh, born, λ, pass, o::JointLoopOptions, products, coadd_options, product_eltype, request; irow = nothing,
        fixuv = nothing)
    sc = st.sc; be = sc.backend; T = eltype(sc); f = o.fit
    θd = to_device(be, T, θh); _backgrounds!(st, θd, pass, o); KA.unsafe_free!(θd)   # _backgrounds! has synchronized
    ok = trues(size(θh, 2)); why = fill(:ok, size(θh, 2))
    if size(θh, 2) > 0
        # fixuv: each fixed source's given position (NaN for the free ones)
        fx = fixuv === nothing ? nothing : to_device(be, UInt8, isfinite.(view(fixuv, 1, :)))
        θd = to_device(be, T, θh)
        r = fit_pass(sc, θd, st.rt, f, λ; work = st.work, fixed = fx)
        θh = Float64.(Array(r.θ))
        fixuv === nothing || for s in axes(θh, 2); isfinite(fixuv[1, s]) && (θh[1:2, s] .= view(fixuv, :, s)); end
        hd = Array(r.lin.hdiag); js = _flux_significance(θh, hd)
        # a source its pixels cannot determine is dropped as unconstrained (its own block singular).  shortcut: r.lin
        # predates the last accepted step, which can change a stamp's usable pixels; the background covariance's
        # acceptance check catches a block singular only at the final θh. Test the final linearization if that matters
        # without it
        Hd = Array(r.lin.Hd); M = zeros(size(Hd, 1), size(Hd, 1)); V = similar(M)
        for s in axes(θh, 2)
            isfinite(js[s]) && !_own_block_ok(M, V, Hd, hd, s, fixuv === nothing || !isfinite(fixuv[1, s]), T) && (js[s] = NaN)
        end
        free!(r.lin); foreach(KA.unsafe_free!, (θd, r.θ)); fx === nothing || KA.unsafe_free!(fx)
        given(s) = irow !== nothing && irow[s] > 0
        # r.lin is from before the fit's last accepted step, so a given source that step moved off its last pixels
        # still shows information there; nothing after this step would catch it.  A usable pixel has information, since
        # a tabulated PSF reaches the fit stamp's edge (`_check_psf_extent`), except in a table's zero samples or the
        # stamp's outer half pixel (its anchor is rounded): a source left only those is kept, with NaN errors
        if irow !== nothing
            sup = _supported(sc, θh, st.rt, f.fit_rad)
            for s in axes(θh, 2); given(s) && !sup[s] && (js[s] = NaN); end
        end
        why = [!all(isfinite, view(θh, :, s)) ? :nonfinite : !isfinite(js[s]) ? :unconstrained :
               js[s] > 0 || (given(s) && !o.initial_prune) ? :ok : :nonpositive for s in axes(θh, 2)]
        ok = why .=== :ok
        θh = θh[:, ok]; born = born[ok]; irow = irow === nothing ? nothing : irow[ok]; fixuv = fixuv === nothing ? nothing : fixuv[:, ok]
    end
    N = size(θh, 2); B = nbands(sc)
    σ = fill(NaN, 2 + B, N); uv_cov = fill(NaN, N); nimg = zeros(Int32, N)
    stats = Dict{Symbol, Any}(); bkgcov = nothing; forced = nothing; rendered = false; t_statistics = 0.0
    if N > 0
        θd = to_device(be, T, θh)
        lin = linearize(sc, θd, st.rt, st.work; f.fit_rad, f.stamp_budget, f.grad_support)
        fixed = fixuv === nothing ? nothing : isfinite.(view(fixuv, 1, :))
        # fixed positions: the errors are conditional on them, except with the background covariance, whose correction
        # (V_GLS - V_diagonal, positions free) needs the position-free base; there they are nuisance parameters
        if fixed !== nothing && !o.background_covariance
            fx = to_device(be, UInt8, fixed); fix_positions!(lin, fx, be); KA.synchronize(be); KA.unsafe_free!(fx)
        end
        Σ = marginal_covariances(lin; k = o.error_neighbors)
        fp = lin.fp                       # work.model is the model at θh, on this footprint
        if o.background_covariance
            # θh's positions and fluxes and Σ updated in place; the sources moved, so the final model is rendered again
            (; stats, summary) = _bkgcov!(θh, Σ, st, lin, θd, o)
            bkgcov = summary
            fixed === nothing || for s in axes(θh, 2); fixed[s] && (θh[1:2, s] .= view(fixuv, :, s)); end
            KA.unsafe_free!(θd)                    # _bkgcov! returned host results: synchronized
            θd = to_device(be, T, θh); fp = footprint(sc, θd, st.rt); render!(st.work.model, sc, θd, fp)
        end
        # fixed sources' position covariance is 0 (marginal_covariances leaves coordinates it omits NaN)
        fixed === nothing || for s in axes(θh, 2); fixed[s] && (Σ[1:2, :, s] .= 0; Σ[:, 1:2, s] .= 0); end
        # the residual raw - bkg - model at the final positions and fluxes: the statistics measure it, the products share it
        launch!(post_background_kernel!, be, length(sc.data), st.det_data, st.det_iv, sc.data, st.bkg, st.work.model, st.rms, sc.weight)
        rendered = true
        σ = Float64.(marginal_errors(Σ)); uv_cov = Float64.(Σ[1, 2, :])
        nimg = Array(lin.nimg)
        if any(k -> _OPTIONAL_STATS[k].group ∉ (:bkgcov, :spike), request)
            q = _joint_statistics(_statistics_host(st, fp, request), sc, θh, request, o, st.offs; epochs = [im.epoch for im in st.images])
            merge!(stats, q.stats); forced = q.forced; t_statistics = q.t
            # the statistics' host copies are GBs of garbage now (4.6 GB in a 66-image cell): collected at once, so
            # that what follows does not stack on them
            GC.gc()
        end
        :spike_ratio in request && (t_statistics += @elapsed (stats[:spike_ratio] = _spike_ratio(st, θh, σ, o)))
        fp === lin.fp || foreach(KA.unsafe_free!, (fp.ay, fp.ax, fp.mR))
        free!(lin); KA.unsafe_free!(θd)
    end
    sb, joint = final_significance(θh, σ)
    radec = [grid_to_world(sc.frame, θh[1, s], θh[2, s]) for s in 1:N]
    sky = [_sky_errors(sc.frame, θh[1, s], θh[2, s], σ[1, s], σ[2, s], uv_cov[s]) for s in 1:N]
    # one column per band and quantity, named by band symbol
    perband(q, M) = NamedTuple{Tuple(Symbol(q, :_, b) for b in sc.bands)}(Tuple(M[:, k] for k in 1:B))
    core = merge((; source_id = Int32.(1:N), u = θh[1, :], v = θh[2, :], ra = first.(radec), dec = last.(radec), u_err = σ[1, :], v_err = σ[2, :], uv_cov,
                  ra_err = getindex.(sky, 1), dec_err = getindex.(sky, 2), radec_cov = getindex.(sky, 3)),
                 perband(:flux, permutedims(θh[3:end, :])), perband(:flux_err, permutedims(σ[3:end, :])), (; significance = joint),
                 perband(:significance, sb), (; nimg, pass_number = born), irow === nothing ? (;) : (; initial_row = irow))
    :flux_forced in request && forced === nothing && (forced = _empty_forced(:position_steps in request))
    return (_build_catalog(sc.bands, request, core, stats), _products(st, θh, products, coadd_options, product_eltype; rendered), ok, why, bkgcov,
            forced, t_statistics)
end
