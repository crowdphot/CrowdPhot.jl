# The catalog's optional :spike_ratio statistic: how much of a source's significance the light of the bright stars'
# PSF wings beyond the fitted PSF's table could give it.  Each image's `wings` (JointImage) less its median around each
# radius (the smooth halo, which the fit's background absorbs) leaves its non-round structure, chiefly the diffraction
# spikes; beyond the PSF's table the fit renders none of it, and a bright star's spikes there are fitted as chains of
# faint sources.  The final sources are rendered with that structure (as far as the fit's own :auto rule would render
# it), and at each source its significance in the bands whose images carry wings is compared with the source's own.

# :spike_ratio needs a band's images all to carry wings or none to, and, with `require`, some image to carry them.
function _check_wings(images, request; require::Bool = true)
    :spike_ratio in request || return nothing
    for b in unique(im.band for im in images)
        n = count(im -> im.band == b, images); w = count(im -> im.band == b && im.wings !== nothing, images)
        0 < w < n && throw(ArgumentError("columns :spike_ratio needs all of a band's images to carry `wings` or none to: band $b has $w of $n"))
    end
    require && all(im -> im.wings === nothing, images) &&
        throw(ArgumentError("columns :spike_ratio needs `wings` (an extended PSF, JointImage's `wings`) on the images of at least one band; no image has any"))
    return nothing
end

# A table's offsets from its origin in native px: rows by its y oversampling, columns by its x (ImagePSF's
# `oversampling` is (x, y)).
_native(n, i, j) = ((i - n.origin.y) / n.oversampling[2], (j - n.origin.x) / n.oversampling[1])

# `wings`' scale to `psf`: the ratio of their mean values over the table's outer square ring (1.5 to 5.5 native px
# inside its edge), averaged over the nodes.  Values are per native pixel at any oversampling, so means compare.
function _wings_scale(wings::ImagePSF, psf, H)
    ring(n, lo, hi) = begin
        acc = 0.0; k = 0
        for j in axes(n.data, 2), i in axes(n.data, 1)
            r = maximum(abs, _native(n, i, j))
            lo <= r <= hi || continue
            acc += n.data[i, j]; k += 1
        end
        k > 0 ? acc / k : NaN
    end
    lo, hi = H - 5.5, H - 1.5
    lo > 0 || throw(ArgumentError("columns :spike_ratio: the PSF's table reaches $(round(H; digits = 2)) native px, too little to scale `wings` to it"))
    nodes = psf isa GriddedPSFModel ? psf.psfs : (psf,)
    p = sum(n -> ring(n, lo, hi), nodes) / length(nodes); w = ring(wings, lo, hi)
    isfinite(w) && w > 0 && return p / w
    # a compact PSF, all of whose light lies within its table: nothing beyond it either
    p > 1e-6 * maximum(n -> maximum(n.data), nodes) && throw(ArgumentError("columns :spike_ratio: `wings` has no light $lo to $hi native px from its origin, where the PSF has some: " *
                                 "they are not an extended model of it"))
    return 0.0
end

# The box (native px about the origin: y from, y to, x from, x to) that every node of a tabulated PSF covers, i.e. what
# the fit renders of a source in every direction (PSF.extent's, which a rectangular or off-center table sets apart).
function _psf_box(psf)
    b = map(psf isa GriddedPSFModel ? psf.psfs : (psf,)) do n
        (ylo, yhi), (xlo, xhi) = PSF.extent(n)
        (ylo - n.y, yhi - n.y, xlo - n.x, xhi - n.x)
    end
    return (maximum(x -> x[1], b), minimum(x -> x[2], b), maximum(x -> x[3], b), minimum(x -> x[4], b))
end

# `wings`' non-round structure beyond the PSF table's box `box` (`_psf_box`): less its median in each half-pixel radius
# bin, clipped at 0, and zero within the box.
function _spike_table(wings::ImagePSF, box)
    A = Float64.(wings.data)
    bin = [round(Int, 2hypot(_native(wings, i, j)...)) + 1 for i in axes(A, 1), j in axes(A, 2)]
    p = sortperm(vec(bin)); vals = vec(A)[p]; bins = vec(bin)[p]
    med = zeros(maximum(bins)); k = 1
    while k <= length(bins)
        k1 = k
        while k1 < length(bins) && bins[k1 + 1] == bins[k]; k1 += 1; end
        med[bins[k]] = median!(view(vals, k:k1)); k = k1 + 1
    end
    for j in axes(A, 2), i in axes(A, 1)
        dy, dx = _native(wings, i, j)
        A[i, j] = box[1] <= dy <= box[2] && box[3] <= dx <= box[4] ? 0.0 : max(A[i, j] - med[bin[i, j]], 0.0)
    end
    return A
end

# The largest value of table `A` (`wings`' sampling) at square distance r or more, r = 1 .. R native px: the fit's
# :auto rule on it grows a box to where its light last exceeds the threshold.
function _outer_envelope(A, wings::ImagePSF, R)
    m = zeros(R + 1)
    for j in axes(A, 2), i in axes(A, 1)
        r = min(R, round(Int, maximum(abs, _native(wings, i, j)))); m[r + 1] = max(m[r + 1], A[i, j])
    end
    for r in R:-1:1; m[r] = max(m[r], m[r + 1]); end
    return m[2:end]
end

"""
`spike_ratio` of the sources `θh` (host, `P x N`) with flux errors `σ` (`P x N`, rows 3:P): the wings' structure beyond
each image's PSF table rendered from every source, and its flux at each source (the detection's statistic without the
local level) over the source's flux errors, summed over the bands whose images carry wings, divided by the source's
fluxes over the same errors summed over the same bands.  NaN without a band with wings, a finite error and data.
"""
function _spike_ratio(st, θh, σ, o)
    sc = st.sc; be = sc.backend; T = eltype(sc); images = st.images; E = nimages(sc); B = nbands(sc); N = size(θh, 2)
    winged = [any(im -> im.band == b && im.wings !== nothing, images) for b in sc.bands]
    out = fill(Float32(NaN), N)
    (N == 0 || !any(winged)) && return out
    # one table per (wings, PSF table's box): the image's scale to the PSF the fit ended with (st.psfs: refined, if
    # refinement ran) goes into its flux scale, as the structure is linear in it, so images sharing their wings share
    # the table on the device
    tables = Dict{Tuple{UInt, NTuple{4, Float64}}, Matrix{Float64}}(); key = Vector{Any}(nothing, E); scale = zeros(E)
    for (e, im) in enumerate(images)
        im.wings === nothing && continue
        box = Float64.(_psf_box(st.psfs[e]))
        key[e] = (objectid(im.wings), box)
        haskey(tables, key[e]) || (tables[key[e]] = _spike_table(im.wings, box))
        scale[e] = _wings_scale(im.wings, st.psfs[e], _psf_reach(st.psfs[e]))   # on the square ring within the box
    end
    # every table at one size (device_psf's), padded about its own; zeros for the images without wings.  The render
    # reaches as far as the farthest wings do (native px)
    ny = maximum(size(t, 1) for t in values(tables)); nx = maximum(size(t, 2) for t in values(tables))
    R = maximum(e -> key[e] === nothing ? 1 : CrowdPhot.PSF.box_half_width(images[e].wings), 1:E)
    psfs = Vector{ImagePSF}(undef, E); env = zeros(T, R, E)
    for (e, im) in enumerate(images)
        if key[e] === nothing
            psfs[e] = ImagePSF(zeros(ny, nx))
            continue
        end
        A = tables[key[e]]; dy = (ny - size(A, 1)) ÷ 2; dx = (nx - size(A, 2)) ÷ 2
        P = zeros(ny, nx); P[(dy + 1):(dy + size(A, 1)), (dx + 1):(dx + size(A, 2))] .= A
        w = im.wings
        psfs[e] = ImagePSF(P; origin = (y = w.origin.y + dy, x = w.origin.x + dx), oversampling = w.oversampling)
        env[:, e] .= _outer_envelope(A, w, R)
    end
    # the fit's threshold per image (`:auto`'s nsigma of the image's noise), whatever its own model_rad
    th = T[CrowdPhot._model_radius_table(st.psfs[e], o.fit.model_rad_nsigma, 1, vec(im.weight), T)[2] for (e, im) in enumerate(images)]
    # the images' maps out to the render's reach: the fit's stop 40 px beyond each image, and a bright star farther out
    # than that still lights the image with its spikes
    g = _image_geometry(images, sc.frame, be, T; degree = 5, max_degree = 9, margin = R + 1, tol = 1e-4)
    ip = Array(g.dev.ip); ip[IP_SCALE, :] .*= scale
    dpsf = device_psf(be, T, psfs, [Float64.(im.origin) for im in images])
    ipd = to_device(be, T, ip)
    d = g.dev
    scx = JointScene(be, sc.frame, g.bands, g.dims, g.offsets, g.maps, g.footprints, sc.data, sc.weight,
                     DeviceImages(ipd, d.cy, d.cx, d.dims, d.band, d.degree, dpsf))
    rt = RadiusTable(to_device(be, T, env), to_device(be, T, th), Int32(1), Int32(R))
    # shortcut: only this fit's sources are rendered, so in a tiled run a bright star outside the tile's padded area
    # is not counted where its spikes reach in; pass such stars in if tiles prove small against the spikes' reach
    θd = to_device(be, T, θh)
    fp = footprint(scx, θd, rt)
    far = KA.zeros(be, T, length(sc.data))
    render!(far, scx, θd, fp)
    foreach(KA.unsafe_free!, (fp.ay, fp.ax, fp.mR, rt.sb, rt.thresh, ipd, d.ip, d.cy, d.cx, d.dims, d.band))
    _free_device_psf!(dpsf)
    jds = _without_level(st.jd)
    for r in Iterators.partition(1:N, 1 << 18)
        uv = to_device(be, T, θh[1:2, r])
        s = Array(joint_point(jds, sc, far, sc.weight, uv))[4:(3 + B), :]
        KA.unsafe_free!(uv)
        for (k, i) in enumerate(r)
            num = 0.0; den = 0.0
            for b in 1:B
                winged[b] || continue
                e_ = σ[2 + b, i]; sf = s[b, k]; f = θh[2 + b, i]
                (isfinite(e_) && e_ > 0 && isfinite(sf) && isfinite(f)) || continue
                num += sf / e_; den += f / e_
            end
            den > 0 && (out[i] = num / den)
        end
    end
    foreach(KA.unsafe_free!, (far, θd))
    return out
end

# A device PSF's arrays freed (on a CPU backend a no-op).
_free_device_psf!(p) = foreach(f -> (x = getfield(p, f); x isa AbstractArray && KA.unsafe_free!(x)), fieldnames(typeof(p)))
