@doc raw"""
    GAUSS_PRE

Gaussian exponent coefficient for profiles parameterized by FWHM.

```math
\mathrm{GAUSS\_PRE} = -4\ln 2
```

For effective radius ``r``, the Gaussian exponent is written as

```math
\exp\!\left(-4\ln 2\,\frac{r^2}{\mathrm{FWHM}^2}\right)
=
\exp\!\left(\mathrm{GAUSS\_PRE}\,\frac{r^2}{\mathrm{FWHM}^2}\right).
```
"""
const GAUSS_PRE = -4 * log(2)

@doc raw"""
    AIRY_RZ

Dimensionless radius of the first dark ring in the Airy pattern.

```math
J_1(\pi R_z) = 0,
\qquad
R_z = \frac{j_{1,1}}{\pi} \approx 1.2197
```

Here ``J_1`` is the first-order Bessel function of the first kind, and
``j_{1,1}`` is its first positive zero. `AIRY_RZ` converts the Airy first-dark-ring
`radius` to the effective scale ``a = \mathrm{radius}/R_z`` used by [`AiryPSF`](@ref).
"""
const AIRY_RZ = 1.2196698912665045

@doc raw"""
    CircularGaussianPSF(y, x, fwhm, flux, bkg) → CircularGaussianPSF{T}

Circular, symmetric Gaussian PSF with centroid ``(y_0, x_0)`` and FWHM given by `fwhm`.
The `flux` is the integral of the PSF over all space, and `bkg` is a scalar
background level added to the PSF. The model is evaluated by sampling the 2D
circularly-symmetric Gaussian function at the given position and adding the background:

```math
I(y, x) = \frac{F}{\pi\,\mathrm{FWHM}^2/(4\ln 2)}
\exp\!\left[-4\ln 2\,
\frac{(x-x_0)^2 + (y-y_0)^2}{\mathrm{FWHM}^2}\right]
+ B
```

Here ``(y_0, x_0)`` is the centroid, ``F`` is the total flux, and ``B`` is the background level.

# Examples
```jldoctest
julia> using CrowdPhot.PSF: CircularGaussianPSF

julia> CircularGaussianPSF(2.0, 1.0, 3.0, 4.0, 5.0) isa CircularGaussianPSF{Float64}
true
```
"""
Base.@kwdef struct CircularGaussianPSF{T} <: AbstractPSFModel{T}
    y::T
    x::T
    fwhm::T
    flux::T
    bkg::T
    function CircularGaussianPSF(y, x, fwhm, flux, bkg)
        T = promote_type(typeof(y), typeof(x), typeof(fwhm), typeof(flux), typeof(bkg))
        T = T <: Integer ? Float64 : T # promote to Float if all inputs are integers
        return new{T}(T(y), T(x), T(fwhm), T(flux), T(bkg))
    end
end
peak(model::CircularGaussianPSF{T}) where {T} = model.flux / (π * model.fwhm^2 / -T(GAUSS_PRE)) + model.bkg
effective_area(model::CircularGaussianPSF{T}) where {T} = π * model.fwhm^2 / T(2 * log(2))

function evaluate(model::CircularGaussianPSF{T}, py, px) where {T}
    dx = px - model.x
    dy = py - model.y
    sqmahab = (dx^2 + dy^2) / model.fwhm^2
    norm = -(π * model.fwhm^2 / T(GAUSS_PRE))
    amp = model.flux / norm
    return muladd(amp, exp(T(GAUSS_PRE) * sqmahab), model.bkg)
end

# using ForwardDiff: gradient
# using CrowdPhot.PSF: CircularGaussianPSF, evaluate_fg, evaluate
# using ConstructionBase: getproperties
# t = CircularGaussianPSF(x=1.0, y=2.0, fwhm=3.0, flux=6.0, bkg=7.0)
# _, g = evaluate_fg(t, -1, 1)
# gradient(x->evaluate(CircularGaussianPSF(x...), -1, 1), collect(getproperties(t))) ≈ collect(g)
function evaluate_fg(model::CircularGaussianPSF{T}, py, px) where {T}
    _gauss_pre = T(GAUSS_PRE)
    dx = px - model.x
    dy = py - model.y
    fwhm = model.fwhm
    fwhm² = fwhm^2
    sqmahab = (dx^2 + dy^2) / fwhm²
    norm = -(T(π) * fwhm² / _gauss_pre)
    amp = model.flux / norm
    g = exp(_gauss_pre * sqmahab)
    Ag = amp * g
    f = muladd(amp, g, model.bkg)
    # Gradient ↓
    γ_f2 = _gauss_pre / fwhm²
    df_dx = -2 * Ag * γ_f2 * dx
    df_dy = -2 * Ag * γ_f2 * dy
    df_dfwhm = -2 * Ag * (1 + _gauss_pre * sqmahab) / fwhm
    df_dflux = g / norm
    df_dbkg = one(T)
    G = SA[df_dy, df_dx, df_dfwhm, df_dflux, df_dbkg]
    return f, G
end

# using ForwardDiff: hessian
# using CrowdPhot.PSF: CircularGaussianPSF, evaluate_fgh, evaluate
# using ConstructionBase: getproperties
# t = CircularGaussianPSF(x=1.0, y=2.0, fwhm=3.0, flux=6.0, bkg=7.0)
# _, _, h = evaluate_fgh(t, -1, 1)
# hessian(x->evaluate(CircularGaussianPSF(x...), -1, 1), collect(getproperties(t))) ≈ collect(h)
function evaluate_fgh(model::CircularGaussianPSF{T}, py, px) where {T}
    _gauss_pre = T(GAUSS_PRE)
    dx = px - model.x
    dy = py - model.y
    fwhm = model.fwhm
    fwhm² = fwhm^2
    sqmahab = (dx^2 + dy^2) / fwhm²
    norm = -(T(π) * fwhm² / _gauss_pre)
    amp = model.flux / norm
    g = exp(_gauss_pre * sqmahab)
    Ag = amp * g
    f = muladd(amp, g, model.bkg)

    # Shared sub-expressions
    γ_f2 = _gauss_pre / fwhm²  # γ/fwhm²
    one_γr2 = 1 + _gauss_pre * sqmahab  # (1 + γr²)

    # Gradient
    df_dx = -2 * Ag * γ_f2 * dx
    df_dy = -2 * Ag * γ_f2 * dy
    df_dfwhm = -2 * Ag * one_γr2 / fwhm
    df_dflux = g / norm
    df_dbkg = one(T)
    G = SA[df_dy, df_dx, df_dfwhm, df_dflux, df_dbkg]

    # second partials w.r.t. position
    dxx = 2 * Ag * γ_f2 * (1 + 2 * _gauss_pre * dx^2 / fwhm²)
    dyy = 2 * Ag * γ_f2 * (1 + 2 * _gauss_pre * dy^2 / fwhm²)
    dxy = 4 * Ag * _gauss_pre^2 * dx * dy / fwhm²^2

    # position × fwhm
    dxf = 4 * Ag * _gauss_pre * dx / fwhm^3 * (2 + _gauss_pre * sqmahab)
    dyf = 4 * Ag * _gauss_pre * dy / fwhm^3 * (2 + _gauss_pre * sqmahab)

    # position × flux
    dxfl = -2 * _gauss_pre * g * dx / (fwhm² * norm)
    dyfl = -2 * _gauss_pre * g * dy / (fwhm² * norm)

    # fwhm × fwhm
    dff = Ag / fwhm² * (4 * one_γr2^2 + 2 * (1 + 3 * _gauss_pre * sqmahab))

    # fwhm × flux
    dff_l = -2 * g * one_γr2 / (fwhm * norm)

    # assemble symmetric 5×5 matrix
    H = SA[
        dyy   dxy   dyf    dyfl   0
        dxy   dxx   dxf    dxfl   0
        dyf   dxf   dff    dff_l  0
        dyfl  dxfl  dff_l  0      0
        0     0     0      0      0
    ]
    return f, G, H
end

############################################

@doc raw"""
    GaussianPSF(y, x, y_fwhm, x_fwhm, theta, flux, bkg) -> GaussianPSF{T}

General asymmetric Gaussian PSF with centroid ``(y_0, x_0)``, FWHM values
``\mathrm{FWHM}_y`` and ``\mathrm{FWHM}_x`` given by `y_fwhm` and `x_fwhm`,
and rotated by `theta` degrees counter-clockwise from the x-axis. The `flux`
is the integral of the PSF over all space, and `bkg` is a scalar background
level added to the PSF.

The model is evaluated by sampling the general 2D
Gaussian function at the given position and adding the background:

```math
I(y, x) = \frac{F}{\pi\,\mathrm{FWHM}_x\,\mathrm{FWHM}_y/(4\ln 2)} \,
\exp\!\left[-4\ln 2\,
\left(
\frac{u^2}{\mathrm{FWHM}_x^2}
+
\frac{v^2}{\mathrm{FWHM}_y^2}
\right)\right]
+ B,
```

where

```math
u = \cos\theta\,(x-x_0) + \sin\theta\,(y-y_0),
\qquad
v = -\sin\theta\,(x-x_0) + \cos\theta\,(y-y_0),
```

Here ``(y_0, x_0)`` is the centroid, ``F`` is the total flux, and ``B`` is the background level.

# Examples
```jldoctest
julia> using CrowdPhot.PSF: GaussianPSF

julia> GaussianPSF(2.0, 1.0, 3.0, 4.0, 35.0, 4.0, 5.0) isa GaussianPSF{Float64}
true
```
"""
Base.@kwdef struct GaussianPSF{T} <: AbstractPSFModel{T}
    y::T
    x::T
    y_fwhm::T
    x_fwhm::T
    theta::T
    flux::T
    bkg::T
    function GaussianPSF(y, x, y_fwhm, x_fwhm, theta, flux, bkg)
        T = promote_type(typeof(y), typeof(x), typeof(y_fwhm), typeof(x_fwhm), typeof(theta), typeof(flux), typeof(bkg))
        T = T <: Integer ? Float64 : T # promote to Float if all inputs are integers
        return new{T}(T(y), T(x), T(y_fwhm), T(x_fwhm), T(theta), T(flux), T(bkg))
    end
end
peak(model::GaussianPSF{T}) where {T} = model.flux / (π * model.x_fwhm * model.y_fwhm / -T(GAUSS_PRE)) + model.bkg
effective_area(model::GaussianPSF{T}) where {T} = π * model.x_fwhm * model.y_fwhm / T(2 * log(2))

function evaluate(model::GaussianPSF{T}, py, px) where {T}
    θ = deg2rad(model.theta)
    dx = px - model.x
    dy = py - model.y
    sn, cs = sincos(θ)
    u = cs * dx + sn * dy
    v = -sn * dx + cs * dy
    ax = model.x_fwhm
    ay = model.y_fwhm
    sqmahab = (u / ax)^2 + (v / ay)^2
    norm = -(T(π) * ax * ay / T(GAUSS_PRE))
    amp = model.flux / norm
    return muladd(amp, exp(T(GAUSS_PRE) * sqmahab), model.bkg)
end

# using ForwardDiff: gradient
# using CrowdPhot.PSF: GaussianPSF, evaluate_fg, evaluate
# using ConstructionBase: getproperties
# t = GaussianPSF(x=1.0, y=2.0, x_fwhm=3.0, y_fwhm=4.0, theta=35.0, flux=6.0, bkg=7.0)
# _, g = evaluate_fg(t, -1, 1)
# gradient(x->evaluate(GaussianPSF(x...), -1, 1), collect(getproperties(t))) ≈ collect(g)
function evaluate_fg(model::GaussianPSF{T}, py, px) where {T}
    _gauss_pre = T(GAUSS_PRE)
    d = deg2rad(one(T))  # factor to convert degrees to radians for theta derivatives
    dx = px - model.x
    dy = py - model.y
    ax = model.x_fwhm
    ay = model.y_fwhm
    ax² = ax^2
    ay² = ay^2
    θ = deg2rad(model.theta)
    sn, cs = sincos(θ)
    u = cs * dx + sn * dy
    v = -sn * dx + cs * dy
    sqmahab = u^2 / ax² + v^2 / ay²
    norm = -(T(π) * ax * ay / _gauss_pre)
    amp = model.flux / norm
    g = exp(_gauss_pre * sqmahab)
    Ag = amp * g
    f = muladd(amp, g, model.bkg)

    # Gradient ↓
    γ = _gauss_pre
    D = 1 / ax² - 1 / ay²
    Qx = -2 * (cs * u / ax² - sn * v / ay²)
    Qy = -2 * (sn * u / ax² + cs * v / ay²)
    Qax = -2 * u^2 / ax^3
    Qay = -2 * v^2 / ay^3
    Qtheta = d * 2 * u * v * D
    df_dx = Ag * γ * Qx
    df_dy = Ag * γ * Qy
    df_dax = Ag * (-1 / ax + γ * Qax)
    df_day = Ag * (-1 / ay + γ * Qay)
    df_dtheta = Ag * γ * Qtheta
    df_dflux = g / norm
    df_dbkg = one(T)
    G = SA[df_dy, df_dx, df_day, df_dax, df_dtheta, df_dflux, df_dbkg]
    return f, G
end

# using ForwardDiff: hessian
# using CrowdPhot.PSF: GaussianPSF, evaluate_fgh, evaluate
# using ConstructionBase: getproperties
# t = GaussianPSF(x=1.0, y=2.0, x_fwhm=3.0, y_fwhm=4.0, theta=35.0, flux=6.0, bkg=7.0)
# _, _, h = evaluate_fgh(t, -1, 1)
# hessian(x->evaluate(GaussianPSF(x...), -1, 1), collect(getproperties(t))) ≈ collect(h)
function evaluate_fgh(model::GaussianPSF{T}, py, px) where {T}
    γ = T(GAUSS_PRE)
    d = deg2rad(one(T))  # factor to convert degrees to radians for theta derivatives
    dx = px - model.x
    dy = py - model.y
    ax = model.x_fwhm
    ay = model.y_fwhm
    ax² = ax^2
    ay² = ay^2
    θ = deg2rad(model.theta)
    cs = cos(θ)
    sn = sin(θ)
    u = cs * dx + sn * dy
    v = -sn * dx + cs * dy
    sqmahab = u^2 / ax² + v^2 / ay²
    norm = -(T(π) * ax * ay / γ)
    amp = model.flux / norm
    g = exp(γ * sqmahab)
    Ag = amp * g
    f = muladd(amp, g, model.bkg)

    # First derivatives of sqmahab w.r.t. each parameter (used for both gradient and Hessian)
    D = 1 / ax² - 1 / ay²  # (1/ax² - 1/ay²), used in theta terms
    Qx = -2 * (cs * u / ax² - sn * v / ay²)
    Qy = -2 * (sn * u / ax² + cs * v / ay²)
    Qax = -2 * u^2 / ax^3
    Qay = -2 * v^2 / ay^3
    Qtheta = d * 2 * u * v * D

    # Gradient
    df_dx = Ag * γ * Qx
    df_dy = Ag * γ * Qy
    df_dax = Ag * (-1 / ax + γ * Qax)
    df_day = Ag * (-1 / ay + γ * Qay)
    df_dtheta = Ag * γ * Qtheta
    df_dflux = g / norm
    df_dbkg = one(T)
    G = SA[df_dy, df_dx, df_day, df_dax, df_dtheta, df_dflux, df_dbkg]

    # Second derivatives of sqmahab
    Rxx = 2 * (cs^2 / ax² + sn^2 / ay²)
    Ryy = 2 * (sn^2 / ax² + cs^2 / ay²)
    Rxy = 2 * cs * sn * D
    Rxax = 4 * cs * u / ax^3
    Rxay = -4 * sn * v / ay^3
    Ryax = 4 * sn * u / ax^3
    Ryay = 4 * cs * v / ay^3
    Raxax = 6 * u^2 / ax^4
    Rayay = 6 * v^2 / ay^4
    Rxtheta = d * 2 * (sn * u - cs * v) * D
    Rytheta = -d * 2 * (cs * u + sn * v) * D
    Raxtheta = -d * 4 * u * v / ax^3
    Raytheta = d * 4 * u * v / ay^3
    Rtheta2 = d^2 * 2 * (v^2 - u^2) * D

    # Hessian entries (row/col order: y, x, y_fwhm, x_fwhm, theta, flux, bkg)
    # Second derivatives involving only sqmahab (∂A/∂x = ∂A/∂y = ∂A/∂theta = 0)
    dxx = Ag * (γ^2 * Qx^2 + γ * Rxx)
    dyy = Ag * (γ^2 * Qy^2 + γ * Ryy)
    dxy = Ag * (γ^2 * Qx * Qy + γ * Rxy)
    dxtheta = Ag * (γ^2 * Qx * Qtheta + γ * Rxtheta)
    dytheta = Ag * (γ^2 * Qy * Qtheta + γ * Rytheta)
    dtheta2 = Ag * (γ^2 * Qtheta^2 + γ * Rtheta2)

    # Cross terms: position × fwhm (∂A/∂ax = -A/ax, ∂A/∂ay = -A/ay)
    dxax = Ag * γ * (γ * Qx * Qax + Rxax - Qx / ax)
    dxay = Ag * γ * (γ * Qx * Qay + Rxay - Qx / ay)
    dyax = Ag * γ * (γ * Qy * Qax + Ryax - Qy / ax)
    dyay = Ag * γ * (γ * Qy * Qay + Ryay - Qy / ay)

    # Cross terms: fwhm × theta (∂A/∂theta = 0)
    daxtheta = Ag * γ * (γ * Qax * Qtheta + Raxtheta - Qtheta / ax)
    daytheta = Ag * γ * (γ * Qay * Qtheta + Raytheta - Qtheta / ay)

    # fwhm × fwhm (∂²A/∂ax² = 2A/ax², ∂²A/∂ay² = 2A/ay², ∂²A/∂ax∂ay = A/(ax*ay))
    daxax = Ag * (2 / ax² + γ^2 * Qax^2 + γ * Raxax - 2 * γ * Qax / ax)
    dayay = Ag * (2 / ay² + γ^2 * Qay^2 + γ * Rayay - 2 * γ * Qay / ay)
    daxay = Ag * (1 / (ax * ay) - γ * Qay / ax - γ * Qax / ay + γ^2 * Qax * Qay)

    # Cross terms with flux (∂A/∂flux = 1/norm, ∂²A/∂flux∂ax = 1/(norm*ax), etc.)
    dxflux = γ * g * Qx / norm
    dyflux = γ * g * Qy / norm
    daxflux = g / norm * (-1 / ax + γ * Qax)
    dayflux = g / norm * (-1 / ay + γ * Qay)
    dthetaflux = γ * g * Qtheta / norm

    H = SA[
        dyy     dxy     dyay     dyax     dytheta     dyflux     0
        dxy     dxx     dxay     dxax     dxtheta     dxflux     0
        dyay    dxay    dayay    daxay    daytheta    dayflux    0
        dyax    dxax    daxay    daxax    daxtheta    daxflux    0
        dytheta dxtheta daytheta daxtheta dtheta2     dthetaflux 0
        dyflux  dxflux  dayflux  daxflux  dthetaflux  0          0
        0       0       0        0        0           0          0
    ]
    return f, G, H
end

############################################
# ```math
# f(px, py) = \frac{\mathrm{flux}}{4}
#     \left[\mathrm{erf}\!\left(\frac{2\sqrt{\ln 2}\,(px + 0.5 - x)}{\mathrm{fwhm}}\right)
#          -\mathrm{erf}\!\left(\frac{2\sqrt{\ln 2}\,(px - 0.5 - x)}{\mathrm{fwhm}}\right)\right]
#     \left[\mathrm{erf}\!\left(\frac{2\sqrt{\ln 2}\,(py + 0.5 - y)}{\mathrm{fwhm}}\right)
#          -\mathrm{erf}\!\left(\frac{2\sqrt{\ln 2}\,(py - 0.5 - y)}{\mathrm{fwhm}}\right)\right]
#     + \mathrm{bkg}
# ```

@doc raw"""
    CircularGaussianPRF(y, x, fwhm, flux, bkg) -> CircularGaussianPRF{T}

Circular, symmetric Gaussian pixel response function (PRF) with centroid
``(y_0, x_0)`` and FWHM given by `fwhm`. The PRF is the underlying Gaussian
PSF integrated analytically over each pixel. The `flux` is the total flux
(sum of PRF values over all pixels equals `flux`), and `bkg` is a scalar
background level added to the PRF.

The PRF value at detector pixel ``(y, x)`` (row, column) is the integral of the Gaussian PSF
over the pixel area ``[y-0.5, y+0.5] \times [x-0.5, x+0.5]``. The model is
evaluated as

```math
\begin{aligned}
I(y, x) ={}& \frac{F}{4}
\left[\mathrm{erf}\!\left(\frac{2\sqrt{\ln 2}\,(x + 0.5 - x_0)}{\mathrm{FWHM}}\right)
      -\mathrm{erf}\!\left(\frac{2\sqrt{\ln 2}\,(x - 0.5 - x_0)}{\mathrm{FWHM}}\right)\right] \\
&\times
\left[\mathrm{erf}\!\left(\frac{2\sqrt{\ln 2}\,(y + 0.5 - y_0)}{\mathrm{FWHM}}\right)
      -\mathrm{erf}\!\left(\frac{2\sqrt{\ln 2}\,(y - 0.5 - y_0)}{\mathrm{FWHM}}\right)\right]
+ B
\end{aligned}
```

where ``(y_0, x_0)`` is the centroid, ``F`` is the total flux, ``B`` is the background level, and ``\mathrm{erf}`` is the error function.

# Examples
```jldoctest
julia> using CrowdPhot.PSF: CircularGaussianPRF

julia> CircularGaussianPRF(2.0, 1.0, 3.0, 4.0, 5.0) isa CircularGaussianPRF{Float64}
true
```
"""
Base.@kwdef struct CircularGaussianPRF{T} <: AbstractPSFModel{T}
    y::T
    x::T
    fwhm::T
    flux::T
    bkg::T
    function CircularGaussianPRF(y, x, fwhm, flux, bkg)
        T = promote_type(typeof(y), typeof(x), typeof(fwhm), typeof(flux), typeof(bkg))
        T = T <: Integer ? Float64 : T
        return new{T}(T(y), T(x), T(fwhm), T(flux), T(bkg))
    end
end

# Peak occurs when centroid is exactly at a pixel center: flux * erf(√ln2 / fwhm)² + bkg
peak(model::CircularGaussianPRF{T}) where {T} =
    model.flux * erf(sqrt(T(log(2))) / model.fwhm)^2 + model.bkg
# Unlike the PSF, a PRF is pixel-integrated, and pixel integration broadens the
# profile: its effective area is therefore *larger* than the underlying
# Gaussian's `π*fwhm^2/(2log2)`.  Exact rather than approximate: the zero-lag
# autocorrelation of (Gaussian * pixel) is `N(0, 2σ²)` integrated against the
# unit triangle, which has a closed form.  Ratio to the Gaussian is 1.02 at
# FWHM 5, 1.05 at FWHM 3 and 1.21 at FWHM 1.5.
function effective_area(model::CircularGaussianPRF{T}) where {T}
    σ = model.fwhm / (2 * sqrt(2 * T(log(2))))
    a = erf(1 / (2σ)) - (2σ / sqrt(T(π))) * (1 - exp(-1 / (4 * σ^2)))
    return inv(a * a)
end

function evaluate(model::CircularGaussianPRF{T}, py, px) where {T}
    α = 2 * sqrt(T(log(2))) / model.fwhm
    dx = px - model.x
    dy = py - model.y
    Ex = erf(α * (dx + T(0.5))) - erf(α * (dx - T(0.5)))
    Ey = erf(α * (dy + T(0.5))) - erf(α * (dy - T(0.5)))
    return muladd(model.flux / 4, Ex * Ey, model.bkg)
end

# using ForwardDiff: gradient
# using CrowdPhot.PSF: CircularGaussianPRF, evaluate_fg, evaluate
# using ConstructionBase: getproperties
# t = CircularGaussianPRF(x=0.0, y=0.0, fwhm=10.0, flux=1.0, bkg=10.0)
# _, g = evaluate_fg(t, 1, 2)
# gradient(x->evaluate(CircularGaussianPRF(x...), 1, 2), collect(getproperties(t))) ≈ collect(g)
function evaluate_fg(model::CircularGaussianPRF{T}, py, px) where {T}
    α = 2 * sqrt(T(log(2))) / model.fwhm
    dx = px - model.x
    dy = py - model.y
    u_p = α * (dx + T(0.5))
    u_m = α * (dx - T(0.5))
    v_p = α * (dy + T(0.5))
    v_m = α * (dy - T(0.5))
    Ex = erf(u_p) - erf(u_m)
    Ey = erf(v_p) - erf(v_m)
    f = muladd(model.flux / 4, Ex * Ey, model.bkg)

    # Derivative factors: d/du erf(u) = (2/√π) exp(-u²)
    _2_sqrtpi = 2 / sqrt(T(π))
    Gxp = _2_sqrtpi * exp(-u_p^2)
    Gxm = _2_sqrtpi * exp(-u_m^2)
    Gyp = _2_sqrtpi * exp(-v_p^2)
    Gym = _2_sqrtpi * exp(-v_m^2)

    df_dx = model.flux / 4 * Ey * α * (Gxm - Gxp)
    df_dy = model.flux / 4 * Ex * α * (Gym - Gyp)
    df_dfwhm = model.flux / 4 / model.fwhm * ((Gxm * u_m - Gxp * u_p) * Ey + Ex * (Gym * v_m - Gyp * v_p))
    df_dflux = Ex * Ey / 4
    df_dbkg = one(T)
    G = SA[df_dy, df_dx, df_dfwhm, df_dflux, df_dbkg]
    return f, G
end

############################################

@doc raw"""
    GaussianPRF(y, x, x_fwhm, y_fwhm, theta, flux, bkg) -> GaussianPRF{T}

Asymmetric Gaussian pixel response function (PRF) with centroid
``(y_0, x_0)``, FWHM values ``\mathrm{FWHM}_x`` and ``\mathrm{FWHM}_y`` given
by `x_fwhm` and `y_fwhm`, and rotated by `theta` degrees counter-clockwise
from the x-axis. The PRF is the underlying Gaussian PSF integrated analytically
over each pixel. The `flux` is the total flux (sum of PRF values over all
pixels equals `flux`), and `bkg` is a scalar background level added to the PRF.

The PRF value at pixel center ``(y, x)`` is the integral of the Gaussian PSF
over the pixel area ``[y-0.5, y+0.5] \times [x-0.5, x+0.5]``, evaluated after
rotating the coordinates by `-theta` to align with the principal axes. The
model is evaluated as

```math
\begin{aligned}
I(y, x) ={}& \frac{F}{4}
    \left[\mathrm{erf}\!\left(\frac{2\sqrt{\ln 2}\,(u + 0.5)}{\mathrm{FWHM}_x}\right)
         -\mathrm{erf}\!\left(\frac{2\sqrt{\ln 2}\,(u - 0.5)}{\mathrm{FWHM}_x}\right)\right] \\
&\times
    \left[\mathrm{erf}\!\left(\frac{2\sqrt{\ln 2}\,(v + 0.5)}{\mathrm{FWHM}_y}\right)
         -\mathrm{erf}\!\left(\frac{2\sqrt{\ln 2}\,(v - 0.5)}{\mathrm{FWHM}_y}\right)\right]
    + B
\end{aligned}
```

where

```math
\begin{aligned}
u &= \cos\theta\,(x - x_0) + \sin\theta\,(y - y_0), \\
v &= -\sin\theta\,(x - x_0) + \cos\theta\,(y - y_0)
\end{aligned}
```

Here ``(y_0, x_0)`` is the centroid, ``F`` is the total flux, and ``B`` is the background level.

```jldoctest
julia> using CrowdPhot.PSF: GaussianPRF

julia> GaussianPRF(2.0, 1.0, 3.0, 4.0, 35.0, 4.0, 5.0) isa GaussianPRF{Float64}
true
```
"""
Base.@kwdef struct GaussianPRF{T} <: AbstractPSFModel{T}
    y::T
    x::T
    y_fwhm::T
    x_fwhm::T
    theta::T
    flux::T
    bkg::T
    function GaussianPRF(y, x, y_fwhm, x_fwhm, theta, flux, bkg)
        T = promote_type(typeof(y), typeof(x), typeof(y_fwhm), typeof(x_fwhm), typeof(theta), typeof(flux), typeof(bkg))
        T = T <: Integer ? Float64 : T
        return new{T}(T(y), T(x), T(y_fwhm), T(x_fwhm), T(theta), T(flux), T(bkg))
    end
end

# Peak occurs when centroid is at a pixel center: flux * erf(√ln2/x_fwhm) * erf(√ln2/y_fwhm) + bkg
peak(model::GaussianPRF{T}) where {T} =
    model.flux * erf(sqrt(T(log(2))) / model.x_fwhm) * erf(sqrt(T(log(2))) / model.y_fwhm) + model.bkg
# Pixel-integrated, so broader than the Gaussian's `π*x_fwhm*y_fwhm/(2log2)`;
# see `effective_area(::CircularGaussianPRF)`.  A rotated profile against an
# axis-aligned pixel is not separable, so this uses the Gaussian approximation
# to the pixel, which adds `1/12` to the variance along each axis (accurate to
# <0.5% for FWHM >= 1.5).
function effective_area(model::GaussianPRF{T}) where {T}
    c = 8 * T(log(2))
    v = inv(T(12))
    return 4 * T(π) * sqrt((model.x_fwhm^2 / c + v) * (model.y_fwhm^2 / c + v))
end

function evaluate(model::GaussianPRF{T}, py, px) where {T}
    c = sqrt(-T(GAUSS_PRE)) # 2 * sqrt(T(log(2)))
    αx = c / model.x_fwhm
    αy = c / model.y_fwhm
    dx = px - model.x
    dy = py - model.y
    # rotate coordinates into axis-aligned frame
    θ = deg2rad(model.theta)
    sn, cs = sincos(θ)
    u = cs * dx + sn * dy
    v = -sn * dx + cs * dy
    Ex = erf(αx * (u + T(0.5))) - erf(αx * (u - T(0.5)))
    Ey = erf(αy * (v + T(0.5))) - erf(αy * (v - T(0.5)))
    return muladd(model.flux / 4, Ex * Ey, model.bkg)
end

# using ForwardDiff: gradient
# using CrowdPhot.PSF: GaussianPRF, evaluate_fg, evaluate
# using ConstructionBase: getproperties
# t = GaussianPRF(x=0.0, y=0.0, x_fwhm=10.0, y_fwhm=6.0, theta=45.0, flux=1.0, bkg=10.0)
# _, g = evaluate_fg(t, 1, 2)
# gradient(x->evaluate(GaussianPRF(x...), 1, 2), collect(getproperties(t))) ≈ collect(g)
function evaluate_fg(model::GaussianPRF{T}, py, px) where {T}
    c = sqrt(-T(GAUSS_PRE)) # 2 * sqrt(T(log(2)))
    αx = c / model.x_fwhm
    αy = c / model.y_fwhm
    dx = px - model.x
    dy = py - model.y
    # rotate coordinates into axis-aligned frame
    θ = deg2rad(model.theta)
    sn, cs = sincos(θ)
    u = cs * dx + sn * dy
    v = -sn * dx + cs * dy
    u_p = αx * (u + T(0.5))
    u_m = αx * (u - T(0.5))
    v_p = αy * (v + T(0.5))
    v_m = αy * (v - T(0.5))
    Ex = erf(u_p) - erf(u_m)
    Ey = erf(v_p) - erf(v_m)
    f = muladd(model.flux / 4, Ex * Ey, model.bkg)

    # Derivative factors: d/du erf(u) = (2/√π) exp(-u²)
    _2_sqrtpi = T(2 / sqrt(π))
    Gxp = _2_sqrtpi * exp(-u_p^2)
    Gxm = _2_sqrtpi * exp(-u_m^2)
    Gyp = _2_sqrtpi * exp(-v_p^2)
    Gym = _2_sqrtpi * exp(-v_m^2)

    fl4 = model.flux / 4
    # partials of the difference-of-erfs w.r.t. the rotated coordinates
    dEx_du = αx * (Gxm - Gxp)
    dEy_dv = αy * (Gym - Gyp)

    # ∂f/∂x: ∂u/∂x = -cs, ∂v/∂x = sn
    #   ∂f/∂x = fl4*((-dEx_du)*(-cs)*Ey + Ex*(-dEy_dv)*sn) = fl4*(dEx_du*cs*Ey - dEy_dv*sn*Ex)
    df_dx = fl4 * (cs * dEx_du * Ey - sn * dEy_dv * Ex)
    # ∂f/∂y: ∂u/∂y = -sn, ∂v/∂y = -cs
    #   ∂f/∂y = fl4*((-dEx_du)*(-sn)*Ey + Ex*(-dEy_dv)*(-cs)) = fl4*(dEx_du*sn*Ey + dEy_dv*cs*Ex)
    df_dy = fl4 * (sn * dEx_du * Ey + cs * dEy_dv * Ex)
    # ∂f/∂x_fwhm: same form but with u replacing dx
    df_dax = fl4 / model.x_fwhm * (Gxm * u_m - Gxp * u_p) * Ey
    df_day = fl4 / model.y_fwhm * Ex * (Gym * v_m - Gyp * v_p)
    # ∂f/∂θ: ∂u/∂θ = d*v, ∂v/∂θ = -d*u, where d = deg2rad(1) = π / 180
    #   ∂f/∂θ = fl4*((-dEx_du)*d*v*Ey + Ex*(-dEy_dv)*(-d*u)) = fl4*d*(dEy_dv*u*Ex - dEx_du*v*Ey)
    df_dtheta = fl4 * deg2rad(one(T)) * (dEy_dv * u * Ex - dEx_du * v * Ey)
    df_dflux = Ex * Ey / 4
    df_dbkg = one(T)
    G = SA[df_dy, df_dx, df_day, df_dax, df_dtheta, df_dflux, df_dbkg]
    return f, G
end

@doc raw"""
    CircularMoffatPSF(y, x, α, β, flux, bkg) -> CircularMoffatPSF{T}

Circular Moffat PSF with centroid ``(y_0, x_0)``, scale length `α`, wing parameter
`β`, total `flux`, and background `bkg`.

The model is evaluated by sampling the Moffat PSF at the given position and
adding the background:

```math
I(y, x) =
F\,\frac{\beta - 1}{\pi\,\alpha^2}
\left(
1 + \frac{(x-x_0)^2 + (y-y_0)^2}{\alpha^2}
\right)^{-\beta}
+ B.
```

Here ``(y_0, x_0)`` is the centroid, ``F`` is the total flux, and ``B`` is the background level.

# Examples
```jldoctest
julia> using CrowdPhot.PSF: CircularMoffatPSF

julia> CircularMoffatPSF(2.0, 1.0, 3.0, 2.5, 4.0, 5.0) isa CircularMoffatPSF{Float64}
true
```
"""
struct CircularMoffatPSF{T} <: AbstractPSFModel{T}
    y::T
    x::T
    α::T
    β::T
    flux::T
    bkg::T

    function CircularMoffatPSF(y, x, α, β, flux, bkg)
        T = promote_type(typeof(y), typeof(x), typeof(α), typeof(β), typeof(flux), typeof(bkg))
        T = T <: Integer ? Float64 : T
        return new{T}(T(y), T(x), T(α), T(β), T(flux), T(bkg))
    end
end
# Exactly one of two ways to give a parameter, as keyword arguments: `name` names it in errors.
function _one_of(a, b, name)
    (a === nothing) == (b === nothing) && throw(ArgumentError("give exactly one of $name"))
    return something(a, b)
end
# α from the FWHM, in the arguments' floating-point type (an integer β or the constants mustn't widen a Float32 width)
_moffat_α(fwhm, β) = (T = float(promote_type(typeof(fwhm), typeof(β))); T(fwhm) / (2 * sqrt(exp2(1 / T(β)) - 1)))

"""
    CircularMoffatPSF(; y, x, α | fwhm, β | beta, flux, bkg)

The keyword form, with the width given as `α` or as the FWHM, `fwhm = 2α√(2^{1/β} - 1)` (native px), and the wing
parameter as `β` or `beta`.
"""
function CircularMoffatPSF(; y, x, α = nothing, fwhm = nothing, β = nothing, beta = nothing, flux, bkg)
    b = _one_of(β, beta, "β and beta") # same quantity, just different keyword names
    w = _one_of(α, fwhm, "α and fwhm") # different quantities, need conversion
    a = α === nothing ? _moffat_α(w, b) : w
    return CircularMoffatPSF(y, x, a, b, flux, bkg)
end
amplitude(model::CircularMoffatPSF{T}) where {T} = model.flux * (model.β - 1) / (π * model.α^2)
peak(model::CircularMoffatPSF) = amplitude(model) + model.bkg
effective_area(model::CircularMoffatPSF{T}) where {T} = T(π) * model.α^2 * (2 * model.β - 1) / (model.β - 1)^2
function fwhm(model::CircularMoffatPSF{T}) where {T}
    _f = 2 * model.α * sqrt(exp2(1 / model.β) - 1)
    return (_f, _f)
end
function evaluate(model::CircularMoffatPSF{T}, py, px) where {T}
    r2 = (px - model.x)^2 + (py - model.y)^2
    amp = model.flux * (model.β - 1) / (π * model.α^2)
    return muladd(amp, (1 + r2 / model.α^2)^(-model.β), model.bkg)
end
# using ForwardDiff: gradient
# using CrowdPhot.PSF: CircularMoffatPSF, evaluate_fg, evaluate
# using ConstructionBase: getproperties
# t = CircularMoffatPSF(x=0.0, y=0.0, α=5.0, β=3.0, flux=50.0, bkg=10.0)
# _, g = evaluate_fg(t, 1, 2)
# gradient(x->evaluate(CircularMoffatPSF(x...), 1, 2), collect(getproperties(t))) ≈ collect(g)
function evaluate_fg(model::CircularMoffatPSF{T}, py, px) where {T}
    α, β = model.α, model.β
    α² = α^2
    dx = px - model.x
    dy = py - model.y
    r2 = dx^2 + dy^2
    u = 1 + r2 / α²
    profile = u^(-β)
    norm = T(π) * α² / (β - 1)
    amp = model.flux / norm
    Ag = amp * profile
    f = muladd(amp, profile, model.bkg)

    df_dx = 2 * Ag * β * dx / (α² * u)
    df_dy = 2 * Ag * β * dy / (α² * u)
    df_dα = Ag * (-2 / α + 2 * β * r2 / (α^3 * u))
    df_dβ = Ag * (1 / (β - 1) - log(u))
    df_dflux = profile / norm
    df_dbkg = one(T)
    return f, SA[df_dy, df_dx, df_dα, df_dβ, df_dflux, df_dbkg]
end

@doc raw"""
    MoffatPSF(y, x, x_α, y_α, theta, β, flux, bkg) -> MoffatPSF{T}

General asymmetric Moffat PSF with centroid ``(y_0, x_0)``, scale lengths
``\alpha_x`` and ``\alpha_y`` given by `x_α` and `y_α`, rotation angle `theta`
in degrees counter-clockwise from the x-axis, wing parameter `β`, total `flux`,
and background `bkg`.

The model is evaluated by sampling the Moffat PSF
at the given position and adding the background:

```math
I(y, x) =
F\,\frac{\beta - 1}{\pi\,\alpha_x\,\alpha_y}
\left(
1 + \frac{u^2}{\alpha_x^2} + \frac{v^2}{\alpha_y^2}
\right)^{-\beta}
+ B,
```

where

```math
u = \cos\theta\,(x-x_0) + \sin\theta\,(y-y_0),
\qquad
v = -\sin\theta\,(x-x_0) + \cos\theta\,(y-y_0).
```

Here ``(y_0, x_0)`` is the centroid, ``F`` is the total flux, and ``B`` is the background level.

# Examples
```jldoctest
julia> using CrowdPhot.PSF: MoffatPSF

julia> MoffatPSF(2.0, 1.0, 3.0, 4.0, 35.0, 2.5, 4.0, 5.0) isa MoffatPSF{Float64}
true
```
"""
struct MoffatPSF{T} <: AbstractPSFModel{T}
    y::T
    x::T
    y_α::T
    x_α::T
    theta::T
    β::T
    flux::T
    bkg::T

    function MoffatPSF(y, x, y_α, x_α,theta, β, flux, bkg)
        T = promote_type(typeof(y), typeof(x), typeof(y_α), typeof(x_α), typeof(theta), typeof(β), typeof(flux), typeof(bkg))
        T = T <: Integer ? Float64 : T
        return new{T}(T(y), T(x), T(y_α), T(x_α), T(theta), T(β), T(flux), T(bkg))
    end
end
amplitude(model::MoffatPSF) = model.flux * (model.β - 1) / (π * model.x_α * model.y_α)
"""
    MoffatPSF(; y, x, y_α | y_fwhm, x_α | x_fwhm, theta, β | beta, flux, bkg)

The keyword form, with each axis's width given as its `α` or its FWHM (`y_fwhm`, `x_fwhm`, each `2α√(2^{1/β} - 1)`,
native px), and the wing parameter as `β` or `beta`.
"""
function MoffatPSF(; y, x, y_α = nothing, y_fwhm = nothing, x_α = nothing, x_fwhm = nothing, theta, β = nothing, beta = nothing, flux, bkg)
    b = _one_of(β, beta, "β and beta") # same quantity, just different keyword names
    wy = _one_of(y_α, y_fwhm, "y_α and y_fwhm") # different quantities, need conversion
    wx = _one_of(x_α, x_fwhm, "x_α and x_fwhm")
    ya = y_α === nothing ? _moffat_α(wy, b) : wy
    xa = x_α === nothing ? _moffat_α(wx, b) : wx
    return MoffatPSF(y, x, ya, xa, theta, b, flux, bkg)
end
peak(model::MoffatPSF) = amplitude(model) + model.bkg
effective_area(model::MoffatPSF) = π * model.x_α * model.y_α * (2 * model.β - 1) / (model.β - 1)^2
function fwhm(model::MoffatPSF)
    f = 2 * sqrt(exp2(1 / model.β) - 1)
    return (model.y_α * f, model.x_α * f)
end
function evaluate(model::MoffatPSF{T}, py, px) where {T}
    θ = deg2rad(model.theta)
    dx = px - model.x
    dy = py - model.y
    sn, cs = sincos(θ)
    u = cs * dx + sn * dy
    v = -sn * dx + cs * dy
    ax = model.x_α
    ay = model.y_α
    q = u^2 / ax^2 + v^2 / ay^2
    amp = model.flux * (model.β - 1) / (T(π) * ax * ay)
    return muladd(amp, (1 + q)^(-model.β), model.bkg)
end
# using ForwardDiff: gradient
# using CrowdPhot.PSF: MoffatPSF, evaluate_fg, evaluate
# using ConstructionBase: getproperties
# t = MoffatPSF(x=1.0, y=2.0, x_α=3.0, y_α=4.0, theta=35.0, β=2.5, flux=6.0, bkg=7.0)
# _, g = evaluate_fg(t, -1, 1)
# gradient(x->evaluate(MoffatPSF(x...), -1, 1), collect(getproperties(t))) ≈ collect(g)
function evaluate_fg(model::MoffatPSF{T}, py, px) where {T}
    d = deg2rad(one(T))
    dx = px - model.x
    dy = py - model.y
    ax, ay, β = model.x_α, model.y_α, model.β
    ax² = ax^2
    ay² = ay^2
    θ = deg2rad(model.theta)
    sn, cs = sincos(θ)
    u = cs * dx + sn * dy
    v = -sn * dx + cs * dy
    q = u^2 / ax² + v^2 / ay²
    h = 1 + q
    profile = h^(-β)
    norm = π * ax * ay / (β - 1)
    amp = model.flux / norm
    Ag = amp * profile
    f = muladd(amp, profile, model.bkg)

    D = 1 / ax² - 1 / ay²
    Qx = -2 * (cs * u / ax² - sn * v / ay²)
    Qy = -2 * (sn * u / ax² + cs * v / ay²)
    Qax = -2 * u^2 / ax^3
    Qay = -2 * v^2 / ay^3
    Qtheta = d * 2 * u * v * D
    scale = -β / h
    df_dx = Ag * scale * Qx
    df_dy = Ag * scale * Qy
    df_dax = Ag * (-1 / ax + scale * Qax)
    df_day = Ag * (-1 / ay + scale * Qay)
    df_dtheta = Ag * scale * Qtheta
    df_dβ = Ag * (1 / (β - 1) - log(h))
    df_dflux = profile / norm
    df_dbkg = one(T)
    G = SA[df_dy, df_dx, df_day, df_dax, df_dtheta, df_dβ, df_dflux, df_dbkg]
    return f, G
end


@doc raw"""
    AiryPSF(y, x, radius, flux, bkg) -> AiryPSF{T}

Airy disk point spread function (PSF) with centroid ``(y_0, x_0)``, first-dark-ring `radius`,
total `flux`, and scalar background `bkg`.

The `radius` parameter is the radial distance from the centroid to the first dark ring
(also called the first zero) of the Airy pattern. This is the limiting angular
resolution of an optical system with ``R = R_z \lambda/D``, where ``D`` is the
aperture diameter, ``\lambda`` is the wavelength of the light, and ``R_z \approx 1.2197``
is defined by ``J_1(\pi R_z) = 0``.

The model is evaluated by sampling the Airy disk PSF
at the given position and adding the background:

```math
I(y, x) = \frac{\pi\,F}{4\,a^2}
          \left(\frac{2\,J_1(u)}{u}\right)^2 + B
```

where

```math
r = \sqrt{(x - x_0)^2 + (y - y_0)^2}, \qquad
u = \frac{\pi\,r}{a}, \qquad
a = \frac{\mathrm{radius}}{R_z}, \qquad
R_z = \frac{j_{1,1}}{\pi} \approx 1.2197
```

Here ``(y_0, x_0)`` is the centroid, ``F`` is the total flux, ``B`` is the background level,
and $j_{1,1}$ is the first positive zero of the first-order Bessel function $J_1$.
The singularity at $u = 0$ is handled analytically; the peak value at the centroid
is $\pi\,F/(4a^2) + B$.
The FWHM is approximately $0.8437 \times \mathrm{radius}$ along each axis.

```jldoctest
julia> using CrowdPhot.PSF: AiryPSF

julia> AiryPSF(2.0, 1.0, 3.0, 4.0, 5.0) isa AiryPSF{Float64}
true
```
"""
struct AiryPSF{T} <: AbstractPSFModel{T}
    y::T
    x::T
    radius::T
    flux::T
    bkg::T

    function AiryPSF(y, x, radius, flux, bkg)
        T = promote_type(typeof(y), typeof(x), typeof(radius), typeof(flux), typeof(bkg))
        T = T <: Integer ? Float64 : T
        return new{T}(T(y), T(x), T(radius), T(flux), T(bkg))
    end
end
const AIRY_FWHM_PER_RADIUS = 0.8436659602162364      # the FWHM over the first dark ring's radius

"""
    AiryPSF(; y, x, radius | fwhm, flux, bkg)

The keyword form, with the size given as the first dark ring's `radius` or as the FWHM, `fwhm ≈ 0.8437 radius`
(native px).
"""
function AiryPSF(; y, x, radius = nothing, fwhm = nothing, flux, bkg)
    w = _one_of(radius, fwhm, "radius and fwhm") # different quantities, need conversion
    r = radius === nothing ? w / float(typeof(w))(AIRY_FWHM_PER_RADIUS) : w
    return AiryPSF(y, x, r, flux, bkg)
end
amplitude(model::AiryPSF{T}) where {T} = model.flux / (model.radius / T(AIRY_RZ))^2 * T(π) / 4
peak(model::AiryPSF) = amplitude(model) + model.bkg
# 0.919... is 16 ∫ besselj1(u)^4 / u^3 du from 0 to ∞, numerically integrated
effective_area(model::AiryPSF{T}) where {T} = 8 * (model.radius / T(AIRY_RZ))^2 / π / T(0.9192407077670396)
function fwhm(model::AiryPSF{T}) where {T}
    _f = T(AIRY_FWHM_PER_RADIUS) * model.radius
    return (_f, _f)
end

function evaluate(model::AiryPSF{T}, py, px) where {T}
    # r = hypot(px - model.x, py - model.y) # hypot is slow...
    r = sqrt((px - model.x)^2 + (py - model.y)^2)
    a = model.radius / T(AIRY_RZ)
    u = π * r / a
    A2 = ifelse(abs(u) < eps(T), one(T), (2 * besselj1(u) / u)^2)
    norm = a^2 / π * 4
    amp = model.flux / norm
    return muladd(amp, A2, model.bkg)
end
# using ForwardDiff: gradient
# using CrowdPhot.PSF: AiryPSF, evaluate_fg, evaluate
# using ConstructionBase: getproperties
# t = AiryPSF(x=0.0, y=0.0, radius=10.0, flux=1.0, bkg=10.0)
# _, g = evaluate_fg(t, 1, 2)
# gradient(x->evaluate(AiryPSF(x...), 1, 2), collect(getproperties(t))) ≈ collect(g)
function evaluate_fg(model::AiryPSF{T}, py, px) where {T}
    dx = px - model.x
    dy = py - model.y
    # r = hypot(dx, dy) # hypot is slow...
    r = sqrt(dx^2 + dy^2)
    a = model.radius / T(AIRY_RZ)
    u = π * r / a
    A2, dA2_du = ifelse(abs(u) < eps(T),
        (one(T), zero(T)),
        let J0 = besselj0(u), J1 = besselj1(u),
            A  = 2J1 / u,
            # J2 eliminated via the Bessel recurrence J2 = (2/u)J1 - J0:
            # Ap = (u * (J0 - J2) - 2J1) / u^2 = 2J0/u - 4J1/u^2
            Ap = 2 * J0 / u - 4 * J1 / u^2
            (A^2, 2A * Ap)
        end)
    norm = a^2 / π * 4
    amp = model.flux / norm
    f = muladd(amp, A2, model.bkg)

    # Gradients ↓
    df_dflux = A2 / norm
    df_dbkg = one(T)
    # avoid division by zero at center
    if r == 0
        return f, SA[zero(T), zero(T), zero(T), df_dflux, df_dbkg]
    end
    du_dr = π / a
    df_dr = amp * dA2_du * du_dr
    df_dx = -df_dr * dx / r
    df_dy = -df_dr * dy / r
    da_dR = inv(T(AIRY_RZ))
    df_da = amp / a * (-u * dA2_du - 2 * A2)
    df_dradius = df_da * da_dR
    return f, SA[df_dy, df_dx, df_dradius, df_dflux, df_dbkg]
end
