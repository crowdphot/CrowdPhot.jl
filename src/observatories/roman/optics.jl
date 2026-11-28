# The band limit of Roman's WFI imaging filters, for the PSF refinement's band prior.

# Each imaging filter's short-wavelength edge (µm), from the WFI technical pages (NASA GSFC, roman.gsfc.nasa.gov/science/WFI_technical.html)
const WFI_BLUE_EDGE = Dict("F062" => 0.48, "F087" => 0.76, "F106" => 0.927, "F129" => 1.131, "F158" => 1.380, "F184" => 1.683,
                           "F213" => 1.95, "F146" => 0.927)
const APERTURE_DIAMETER = 2.36          # m, the aperture stop (the 2.4 m primary's effective diameter)
const PIXEL_SCALE = 0.11                # arcsec per WFI pixel (nominal)

"""
    band_limit(filter; pixel_scale = 0.11) -> Float64

The optical cutoff of a Roman WFI imaging filter in cycles per native pixel, `D θ / λ`: the aperture stop's diameter
`D = 2.36` m, the pixel scale `θ` in radians (`pixel_scale` is in arcsec), and the filter's short-wavelength edge `λ`.
For F062, 2.36 m × 0.11″ in radians (5.33e-7) / 0.48 µm = 2.62. An ePSF has no power above it, so it is the
`band_limit` of the PSF refinement's band prior ([`PSFRefineOptions`](@ref CrowdPhot.Joint.PSFRefineOptions)) and of
[`bootstrap_psf`](@ref CrowdPhot.Joint.bootstrap_psf). `filter` is the band's name (`"F146"` or `:F146`); the grism
and prism have no entry.
"""
function band_limit(filter; pixel_scale::Real = PIXEL_SCALE)
    λ = get(WFI_BLUE_EDGE, uppercase(String(filter)), nothing)
    λ === nothing && throw(ArgumentError("Roman.band_limit knows the imaging filters $(join(sort(collect(keys(WFI_BLUE_EDGE))), ", ")), not $(repr(filter))"))
    return APERTURE_DIAMETER * deg2rad(pixel_scale / 3600) / (λ * 1e-6)
end
