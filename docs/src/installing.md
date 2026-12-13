# [Installing](@id installing)

!!! note "Not yet released"
    CrowdPhot is under active development and has not been released yet. Its first version is being registered in
    Julia's General registry; until then, install it from GitHub as described below.

CrowdPhot is a Julia package, and its command line, `crowdphot`, is a second package in the same repository,
CrowdPhotCLI. The package works with Julia 1.10 or later, and the command line needs Julia 1.12 or later.

## [Julia](@id install_julia)

The recommended way to install Julia is [Juliaup](https://github.com/JuliaLang/juliaup), Julia's version manager
(similar to how `uv` manages Python versions). On macOS, Linux, or FreeBSD, run in a terminal:

```
curl -fsSL https://install.julialang.org | sh
```

The installer says where it will install, installs the current release of Julia, and makes the release channel the
default, which is usually what you want. On Windows, we recommend WSL2, which gives a Linux environment where the
command above works; Juliaup's page describes installing on Windows itself. Other versions install with
`juliaup add 1.13`, `juliaup default 1.13` makes one the default, and `julia +1.13` starts a version that isn't the
default.

Then check that a new terminal finds Julia with `which julia`. If it doesn't, add Juliaup's folder to your `PATH`,
together with `~/.julia/bin`, where Julia's package manager puts the commands of the apps it installs, such as
`crowdphot`. For bash:

```
echo 'export PATH="$HOME/.juliaup/bin:$HOME/.julia/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc
```

Where new terminals start login shells, as on the Roman Research Nexus, add the same line to `~/.bash_profile` too
(or to `~/.profile`, if that is the one you have).

## Julia projects

Julia's *projects* serve the same purpose as virtual environments in Python: each has its own set of packages, resolved
on its own. Started as `julia`, Julia uses the **global** environment; started as `julia --project=my_project/`, it uses
the project in the folder `my_project` (`julia --project=.` uses the current folder, and creates a project there if
there is none). A project's `Project.toml` lists the packages it depends on, with loose version bounds or none; its
`Manifest.toml`, written by the package manager, records the **exact versions** installed. Only the `Manifest.toml`
guarantees an exactly reproducible environment, though in practice people usually share the `Project.toml`.

We recommend adding CrowdPhot to the projects where you use it rather than to the global environment. The command line
needs no project: it has an environment of its own (below).

## [The package](@id install_crowdphot)

Start Julia in your project (`julia --project=<path to project>`) and enter the package manager by pressing `]` at the
`julia>` prompt; the prompt changes to `(my_project) pkg>` or similar. Add CrowdPhot from GitHub:

```
pkg> add https://github.com/crowdphot/CrowdPhot.jl
```

Once CrowdPhot is registered, `pkg> add CrowdPhot` does the same. Press backspace to return to the `julia>` prompt,
where `using CrowdPhot` should then complete. `update` at the package manager prompt updates CrowdPhot and the project's
other packages. The package alone installs neither the command line nor the GPU packages.

## [The command line](@id cli_install)

The command line is the package CrowdPhotCLI, installed as an *app* of Julia's package manager (Julia 1.12 or later),
which puts the command `crowdphot` in `~/.julia/bin` (on your `PATH`, as above). The app has an environment of its own,
with CrowdPhot and the GPU packages (CUDA.jl, AMDGPU.jl, and Metal.jl), so it neither depends on nor changes any of your
projects. Until CrowdPhotCLI is registered, install it from a clone of the repository:

```
git clone https://github.com/crowdphot/CrowdPhot.jl
cd CrowdPhot.jl
julia -e 'using Pkg; Pkg.Apps.develop(path="CrowdPhotCLI")'
```

Then `crowdphot --version` should print the versions of the command line, CrowdPhot, and Julia. The app runs the code
in the clone, so keep the clone: to update the command line, run `git pull` in it, then the last command again.

Once CrowdPhotCLI is registered, it installs without a clone. To change from the clone to the registered version, remove
the app and add it again, after which the clone is no longer used:

```
pkg> app rm CrowdPhotCLI
pkg> app add CrowdPhotCLI
```

`pkg> app update CrowdPhotCLI` then updates it, bringing in a newer CrowdPhot within the command line's compatibility
bounds without a new release of the command line.

**GPUs.** The command line runs its fits on an NVIDIA, AMD, or Apple GPU when the configuration asks for one and the
machine has it ([Backend and precision](@ref cli_backend)); `crowdphot backends` shows what a machine offers.
