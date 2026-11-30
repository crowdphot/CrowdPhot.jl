```@meta
CurrentModule = CrowdPhot
```

# Parametric PSF Models

Parametric PSF models represent the point-spread function with analytic
formulas. Each model implements [`evaluate`](@ref) and [`evaluate_fg`](@ref)
(value and gradient), making them efficient for
[Levenberg-Marquardt fitting](@ref lm_fitter).

Models suffixed with "PSF" (e.g. [`GaussianPSF`](@ref)) sample the continuous PSF.
Models suffixed with "PRF" (pixel response function, e.g.
[`GaussianPRF`](@ref)) integrate the PSF over each pixel, modeling the
detector pixel response, which can be important for undersampled imaging.

## Gaussian Models

```@docs
CircularGaussianPSF
GaussianPSF
CircularGaussianPRF
GaussianPRF
```

## Moffat Models

Moffat profiles have heavier wings than Gaussians, often providing a better
match to ground-based imaging.

```@docs
CircularMoffatPSF
MoffatPSF
```

## Airy Model

```@docs
AiryPSF
```

## Tabulating an analytic PSF as an ePSF

An analytic profile becomes an ePSF, an [`ImagePSF`](@ref), by integrating it over a detector pixel at each sample of
an oversampled grid. The PRF types are already integrated over a pixel, so only the PSF types are tabulated. The
Moffat and Airy types also take their size as a FWHM in their keyword constructors (`fwhm`, or `y_fwhm` and
`x_fwhm`), and the Moffat types take `beta` for `β`.

```julia
using CrowdPhot.PSF
p = CircularMoffatPSF(; y = 0, x = 0, fwhm = 4.2, beta = 2.8, flux = 1, bkg = 0)
epsf = tabulate_epsf(p; oversampling = 2, size_fwhm = 4)     # half-width ceil(4 × 4.2) = 17 native px
```

```@docs
tabulate_epsf
```

## API Internals

```@docs
CrowdPhot.PSF.GAUSS_PRE
CrowdPhot.PSF.AIRY_RZ
```
