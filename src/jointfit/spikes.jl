# The catalog's optional :spike_ratio statistic: how much of a source's significance the light of the bright stars'
# PSF wings beyond the fitted PSF's table could give it.  Each image's `wings` (JointImage) less its median around each
# radius (the smooth halo, which the fit's background absorbs) leaves its non-round structure, chiefly the diffraction
# spikes; beyond the PSF's table the fit renders none of it, and a bright star's spikes there are fitted as chains of
# faint sources.  The final sources are rendered with that structure (sparsely: its samples above a cutoff tied to
# the fit's threshold), and at each source its significance in the bands whose images carry wings is compared with the source's own.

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
    W = wings.data
    bin(i, j) = round(Int, 2hypot(_native(wings, i, j)...)) + 1
    # the values grouped by bin in one counting pass, not a sort of the whole table (~13M samples for a Roman extended
    # PSF, whose sort's index arrays were ~0.5 GB per table); a bin's median depends only on its values.  The farthest
    # bin is a corner's
    nb = maximum(bin(i, j) for i in (firstindex(W, 1), lastindex(W, 1)), j in (firstindex(W, 2), lastindex(W, 2)))
    cnt = zeros(Int, nb + 1)
    for j in axes(W, 2), i in axes(W, 1); cnt[bin(i, j) + 1] += 1; end
    start = cumsum(cnt)                                   # bin b's values: start[b] + 1 : start[b + 1]
    vals = Vector{Float64}(undef, length(W)); next = copy(start)
    for j in axes(W, 2), i in axes(W, 1)
        b = bin(i, j); next[b] += 1; vals[next[b]] = W[i, j]
    end
    med = [start[b] < start[b + 1] ? median!(view(vals, (start[b] + 1):start[b + 1])) : 0.0 for b in 1:nb]
    A = similar(W, Float64)
    for j in axes(W, 2), i in axes(W, 1)
        dy, dx = _native(wings, i, j)
        A[i, j] = box[1] <= dy <= box[2] && box[3] <= dx <= box[4] ? 0.0 : max(Float64(W[i, j]) - med[bin(i, j)], 0.0)
    end
    return A
end

# The sparse render's cutoff: a (source, image) pair adds a table sample where its light (flux x scale x value)
# exceeds SPIKE_CUT times the fit's threshold of the image.  The dense render this replaced added whole boxes out to
# where the light last exceeded the threshold, which left out the spikes beyond the boxes (~14% of the far light on
# M13); at 0.1 the faint flanks the cutoff drops about match that, so spike_ratio keeps the calibration it was
# validated with (a median 1.8% from it, 99.8% of sources on the same side of 1).
const SPIKE_CUT = 0.1

# Table `A` (`wings`' sampling) as lists of its samples above `floor`, one list per sub-pixel phase: a star at phase
# (qy, qx) (`_spike_phase`: -os ÷ 2 .. os ÷ 2 samples along each axis) reads every os-th sample, those at native-px
# offsets (dy, dx) from its anchor pixel.  Each list is sorted by value, largest first, so a star's samples
# above any cutoff are a prefix.  Returns the lists (offsets and values) in phase order, column-major over (qy, qx).
function _phase_lists(A, wings::ImagePSF, floor)
    sx, sy = wings.oversampling; oy = round(Int, wings.origin.y); ox = round(Int, wings.origin.x); hy, hx = sy ÷ 2, sx ÷ 2
    nph = (2hy + 1) * (2hx + 1)
    dys = [Int32[] for _ in 1:nph]; dxs = [Int32[] for _ in 1:nph]; vs = [Float64[] for _ in 1:nph]
    for j in axes(A, 2), i in axes(A, 1)
        v = A[i, j]; v > floor || continue
        for qx in -hx:hx, qy in -hy:hy
            (mod(i - oy + qy, sy) == 0 && mod(j - ox + qx, sx) == 0) || continue
            p = (qy + hy) + 1 + (qx + hx) * (2hy + 1)
            push!(dys[p], (i - oy + qy) ÷ sy); push!(dxs[p], (j - ox + qx) ÷ sx); push!(vs[p], v)
        end
    end
    for p in 1:nph
        o = sortperm(vs[p]; rev = true); dys[p] = dys[p][o]; dxs[p] = dxs[p][o]; vs[p] = vs[p][o]
    end
    return dys, dxs, vs
end

# The phase and anchor pixel of a source at pixel position (y, x) on a table oversampled (sy, sx) whose origin lies
# (φy, φx) samples from its nearest sample: the table's sample nearest pixel py + dy is round(origin.y) - qy + sy dy
# (likewise along x), so phase (qy, qx)'s list (`_phase_lists`) gives the source's samples by their offsets from (py, px).
# A phase past ±os ÷ 2 is the neighboring pixel's.  Returns the phase's 1-based index among the table's, py, px.
@inline function _spike_phase(y, x, sy, sx, φy, φx)
    py = unsafe_trunc(Int32, round(y)); px = unsafe_trunc(Int32, round(x)); hy = sy ÷ Int32(2); hx = sx ÷ Int32(2)
    qy = unsafe_trunc(Int32, round((y - py) * sy - φy)); qx = unsafe_trunc(Int32, round((x - px) * sx - φx))
    qy > hy && (qy -= sy; py += Int32(1)); qy < -hy && (qy += sy; py -= Int32(1))
    qx > hx && (qx -= sx; px += Int32(1)); qx < -hx && (qx += sx; px -= Int32(1))
    return qy + hy + Int32(1) + (qx + hx) * (Int32(2) * hy + Int32(1)), py, px
end

# Pair t = (source s, image e): its phase list `lst[t]` (table tid[e]'s, at the phase of the source's pixel position)
# and `n[t]`, the count of that list's samples above the image's cutoff over the source's light, found by bisection.
# 0 for an image without wings, or a source off the image's map or without positive flux.
@kernel function spike_count_kernel!(n, lst, @Const(θ), d, @Const(tid), @Const(cut), @Const(lbase), @Const(tos), @Const(tph), @Const(start), @Const(len), @Const(vv), N)
    t = @index(Global)
    s = (t - 1) % N + 1; e = (t - 1) ÷ N + 1
    m = Int32(0); l = Int32(1)
    k = tid[e]
    if k > 0
        ok, y, x = source_pixel(d, e, θ[1, s], θ[2, s])
        F = d.ip[IP_SCALE, e] * θ[2 + d.band[e], s]
        if ok & isfinite(y) & isfinite(x) & (F > 0)
            l = lbase[k] + _spike_phase(y, x, tos[1, k], tos[2, k], tph[1, k], tph[2, k])[1]
            a = start[l]; c = cut[e] / F
            lo = Int32(0); hi = len[l]
            while lo < hi
                mid = lo + ((hi - lo + Int32(1)) >> 1)
                vv[a + mid] > c ? (lo = mid) : (hi = mid - Int32(1))
            end
            m = lo
        end
    end
    n[t] = m; lst[t] = l
end

# One RENDER_G-item group per pair of one image (`pairs`): count its samples into the image's pixels (`place = false`:
# cnt[p + 1]), or place their light into each pixel's slots (`place = true`: from ptr[p], by the slot counter fillc).
# Integer atomics only, so the counts are exact whatever the order; the slots' order is fixed after (segment_sort).
@kernel function spike_bin_kernel!(cnt, vals, fillc, @Const(ptr), @Const(pairs), @Const(n), @Const(lst), @Const(θ), d, @Const(tid), @Const(tos), @Const(tph), @Const(start), @Const(dyv), @Const(dxv), @Const(vv), N, place::Bool)
    g = @index(Group, Linear); li = @index(Local, Linear)
    t = pairs[g]; s = (t - 1) % N + 1; e = (t - 1) ÷ N + 1
    ok, y, x = source_pixel(d, e, θ[1, s], θ[2, s])
    F = d.ip[IP_SCALE, e] * θ[2 + d.band[e], s]
    a = start[lst[t]]; m = n[t]
    k = tid[e]; _, py0, px0 = _spike_phase(y, x, tos[1, k], tos[2, k], tph[1, k], tph[2, k])
    ny = d.dims[1, e]; nx = d.dims[2, e]
    i = Int32(li)
    while i <= m
        py = py0 + dyv[a + i]; px = px0 + dxv[a + i]
        if (Int32(1) <= py <= ny) & (Int32(1) <= px <= nx)
            p = py + (px - Int32(1)) * ny
            if place
                j = Atomix.@atomic fillc[p] += Int32(1)        # the post-increment value
                vals[ptr[p] + j - Int32(1)] = F * vv[a + i]
            else
                Atomix.@atomic cnt[p + 1] += Int32(1)
            end
        end
        i += Int32(RENDER_G)
    end
end

# Each pixel's slots (sorted) summed in order into the far light at image offset `off`.
@kernel function spike_sum_kernel!(far, @Const(vals), @Const(ptr), off)
    p = @index(Global)
    lo = ptr[p]; hi = ptr[p + 1] - Int32(1)
    if hi >= lo
        acc = zero(eltype(far))
        for q in lo:hi; acc += vals[q]; end
        far[off + p] = acc
    end
end

"""
`spike_ratio` of the sources `θh` (host, `P x N`) with flux errors `σ` (`P x N`, rows 3:P): the wings' structure beyond
each image's PSF table rendered from every source, and its flux at each source (the detection's statistic without the
local level) over the source's flux errors, summed over the bands whose images carry wings, divided by the source's
fluxes over the same errors summed over the same bands.  NaN without a band with wings, a finite error and data.

The structure is mostly zero (the spikes), so it is rendered sparsely: each (source, image) pair adds the table
samples whose light exceeds `SPIKE_CUT` times the fit's threshold of the image, a prefix of the sample list of the
source's sub-pixel phase.  Per image, the samples are counted into their pixels, the counts scanned to each pixel's
slots, the light placed in them, each pixel's slots sorted and summed: the far light does not depend on the order the
device adds in, so it is the same on every backend and thread count.
"""
function _spike_ratio(st, θh, σ, o)
    sc = st.sc; be = sc.backend; T = eltype(sc); images = st.images; E = nimages(sc); B = nbands(sc); N = size(θh, 2)
    winged = [any(im -> im.band == b && im.wings !== nothing, images) for b in sc.bands]
    out = fill(Float32(NaN), N)
    (N == 0 || !any(winged)) && return out
    # one table per (wings, PSF table's box): the image's scale to the PSF the fit ended with (st.psfs: refined, if
    # refinement ran) goes into its flux scale, as the structure is linear in it, so images sharing their wings share
    # the table
    tables = Dict{Tuple{UInt, NTuple{4, Float64}}, Matrix{Float64}}(); key = Vector{Any}(nothing, E); scale = zeros(E)
    for (e, im) in enumerate(images)
        im.wings === nothing && continue
        box = Float64.(_psf_box(st.psfs[e]))
        key[e] = (objectid(im.wings), box)
        haskey(tables, key[e]) || (tables[key[e]] = _spike_table(im.wings, box))
        scale[e] = _wings_scale(im.wings, st.psfs[e], _psf_reach(st.psfs[e]))   # on the square ring within the box
    end
    # the render reaches as far as the farthest wings do (native px): the images' maps out to there (the fit's stop 40 px
    # beyond each image, and a bright star farther out than that still lights the image with its spikes)
    R = maximum(e -> key[e] === nothing ? 1 : CrowdPhot.PSF.box_half_width(images[e].wings), 1:E)
    # 0.01 px: the maps reach R (hundreds of px) beyond each image, where a register map of order 5, extrapolated, can miss
    # the fit's 1e-4 px at degree 9 (NGC 300, program 1089: 1.7e-4 px); a spike placed to 0.01 px flags the same sources
    g = _image_geometry(images, sc.frame, be, T; degree = 5, max_degree = 9, margin = R + 1, tol = 1e-2)
    ip = Array(g.dev.ip); ip[IP_SCALE, :] .*= scale
    # the fit's threshold per image (`:auto`'s nsigma of the image's noise), whatever its own model_rad, and the cutoff
    th = [CrowdPhot._model_radius_table(st.psfs[e], o.fit.model_rad_nsigma, 1, vec(im.weight), T)[2] for (e, im) in enumerate(images)]
    cut = SPIKE_CUT .* th
    # the lists: per table, its samples above the lowest cutoff any pair of its images can reach (its brightest source's)
    keys_ = unique(filter(!isnothing, key)); tid = Int32[key[e] === nothing ? 0 : findfirst(==(key[e]), keys_) for e in 1:E]
    fmax = [maximum(f -> isfinite(f) ? f : 0.0, view(θh, 2 + b, :); init = 0.0) for b in 1:B]; band = Array(g.dev.band)
    dyv = Int32[]; dxv = Int32[]; vv = Float64[]; start = Int32[]; len = Int32[]; lbase = Int32[]; tos = zeros(Int32, 2, length(keys_))
    tph = zeros(2, length(keys_))         # each table's origin less its nearest sample (_phase_lists counts from that sample)
    for (k, kk) in enumerate(keys_)
        es = findall(==(k), tid); w = images[es[1]].wings
        floor_k = minimum(e -> fmax[band[e]] > 0 ? cut[e] / (ip[IP_SCALE, e] * fmax[band[e]]) : Inf, es)   # Inf: no positive flux, no samples
        dys, dxs, vs = _phase_lists(tables[kk], w, floor_k)
        push!(lbase, length(start)); tos[:, k] .= (w.oversampling[2], w.oversampling[1])
        tph[:, k] .= (w.origin.y - round(w.origin.y), w.origin.x - round(w.origin.x))
        for p in eachindex(vs)
            push!(start, length(vv)); push!(len, length(vs[p]))
            append!(dyv, dys[p]); append!(dxv, dxs[p]); append!(vv, vs[p])
        end
    end
    # (less a stride: the render's items step past their list's end by up to RENDER_G)
    length(vv) < typemax(Int32) - RENDER_G || throw(ArgumentError("columns :spike_ratio: the wings' lists hold $(length(vv)) samples, more than typemax(Int32)"))
    ipd = to_device(be, T, ip); d = g.dev
    dd = DeviceImages(ipd, d.cy, d.cx, d.dims, d.band, d.degree, nothing)
    θd = to_device(be, T, θh)
    startd = to_device(be, start); vvd = to_device(be, T, vv); dyd = to_device(be, dyv); dxd = to_device(be, dxv)
    nd = KA.zeros(be, Int32, N * E); ld = KA.zeros(be, Int32, N * E)
    tidd = to_device(be, tid); cutd = to_device(be, T, cut); lbased = to_device(be, lbase); tosd = to_device(be, tos); tphd = to_device(be, T, tph)
    lend = to_device(be, len)
    launch!(spike_count_kernel!, be, N * E, nd, ld, θd, dd, tidd, cutd, lbased, tosd, tphd, startd, lend, vvd, Int32(N))
    nh = Array(nd); act = findall(>(0), nh)
    # shortcut: only this fit's sources are rendered, so in a tiled run a bright star outside the tile's padded area
    # is not counted where its spikes reach in; pass such stars in if tiles prove small against the spikes' reach
    far = KA.zeros(be, T, length(sc.data)); dims = Array(d.dims)
    for e in 1:E
        r = searchsortedfirst(act, (e - 1) * N + 1):searchsortedlast(act, e * N)
        isempty(r) && continue
        total = sum(t -> Int(nh[t]), view(act, r))               # at least the samples that land on the image
        total < typemax(Int32) || throw(ArgumentError("columns :spike_ratio: image $e receives $total wing samples, more than typemax(Int32)"))
        npx = Int(dims[1, e]) * Int(dims[2, e])
        pe = to_device(be, Int32.(act[r])); ptr = KA.zeros(be, Int32, npx + 1)
        spike_bin_kernel!(be, RENDER_G)(ptr, ptr, ptr, ptr, pe, nd, ld, θd, dd, tidd, tosd, tphd, startd, dyd, dxd, vvd, Int32(N), false; ndrange = RENDER_G * length(r))
        fill!(view(ptr, 1:1), one(Int32)); scan!(ptr)
        vals = KA.allocate(be, T, max(total, 1)); fc = KA.zeros(be, Int32, npx)
        spike_bin_kernel!(be, RENDER_G)(ptr, vals, fc, ptr, pe, nd, ld, θd, dd, tidd, tosd, tphd, startd, dyd, dxd, vvd, Int32(N), true; ndrange = RENDER_G * length(r))
        launch!(segment_sort_kernel!, be, npx, vals, ptr)
        launch!(spike_sum_kernel!, be, npx, far, vals, ptr, dims[3, e])
        KA.synchronize(be); foreach(KA.unsafe_free!, (pe, ptr, vals, fc))    # freed only after the kernels finish
    end
    KA.synchronize(be)
    foreach(KA.unsafe_free!, (nd, ld, startd, vvd, dyd, dxd, tidd, cutd, lbased, tosd, tphd, lend, ipd, d.ip, d.cy, d.cx, d.dims, d.band))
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
