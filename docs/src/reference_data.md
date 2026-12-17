# [Reference Data](@id reference_data)

Some of CrowdPhot's loaders need external reference files, such as reference PSF models or enclosed energy curves.
CrowdPhot downloads such files the first time they are needed and keeps them in a cache,
so that later runs use the local copies. This page describes where those caches are and how to set them up, on a
laptop and on a cluster with shared storage.

There are two caches. Files from CRDS are managed by [CRDSClient.jl](https://github.com/JuliaAstro/CRDSClient.jl) in its
own cache, which shares the layout of STScI's Python `crds` client ([below](@ref reference_data_crds)). Every other reference
file is kept in CrowdPhot's cache.

## [CRDS files (Roman)](@id reference_data_crds)

The [Roman loader](@ref cli_roman_loader)'s reference files come from Roman's CRDS server. Which files are used is set by the CRDS context
([`crds_context`](@ref cli_roman_loader)). [CRDSClient.jl](https://github.com/JuliaAstro/CRDSClient.jl) finds and
downloads them, and keeps them in a cache of its own. It follows the Python `crds` client's layout and environment
variables, so the two can share one cache. The ones you are most likely to need:

| Variable | Meaning |
|:--|:--|
| `CRDS_PATH` | the cache's directory (`mappings/`, `references/` and `config/` under it). Without it, a Julia scratch space |
| `CRDS_READONLY_CACHE` | the cache is read-only, such as one shared on a cluster: nothing is downloaded or written |
| `CRDS_SERVER_URL` | the CRDS server, by default Roman's, `https://roman-crds.stsci.edu` |

CRDSClient.jl's documentation lists every variable it reads, including the Python client's other cache variables and
the choice of whether to contact the server.

## [CrowdPhot's reference files](@id reference_data_cache)

Each loader that uses them says which on its page ([Loaders](@ref cli_loaders)).

**What is downloaded.** Every file CrowdPhot may download is listed in the package under a descriptive name, such as
`STDPSF_WFC3IR_F160W` (J. Anderson's ePSF for WFC3/IR's F160W filter), with the address it is downloaded from and its
SHA-256 checksum. A download is checked against that checksum, and a file whose content differs is an error, never
used. A newer version of a file is listed under a new name (`STDPSF_WFC3IR_F160W_v2`), and the old one stays listed,
so that a result made with it can always be traced to the exact file. A loader's files come in versioned reference
sets (`wfc3ir_v1`, `wfc3ir_v2`, ...), each a consistent choice of everything that loader uses, such as its PSFs and
its calibration tables; a loader uses its newest set by default, and naming an older set in the configuration
(`[images.wfc3ir].reference_set = "wfc3ir_v1"`) keeps it, for instance to keep a long project consistent. The records of each stage name the reference set and the
files an image used, by their names in the list, each of which stands for one checksum.

If the upstream data source updates the files in place (serving new products from the same URL), or stops serving it,
a CrowdPhot release that lists the old checksum can no longer
download it, and says so. A copy you already have is still used, since only its checksum matters. In such a case,
update CrowdPhot, or for a PSF, the one reference that can be replaced, give the file you want to use as a path in
the configuration ([`[photometry.image.psf].file`](@ref cli_starting_psf)). If a reference is broken and no
CrowdPhot release has been issued to fix it, please open an issue on the repository asking for a fix.

**Where it is kept.** Two environment variables set the cache:

| Variable | Meaning |
|:--|:--|
| `CROWDPHOT_CACHE_WRITABLE` | the directory CrowdPhot downloads into. Without it, a scratch space in your Julia depot (from [Scratch.jl](https://github.com/JuliaPackaging/Scratch.jl)), under `~/.julia/scratchspaces` by default |
| `CROWDPHOT_CACHE_READONLY` | directories CrowdPhot only reads from, such as a cache your group shares; several are separated by `:` (`;` on Windows) |
| `CROWDPHOT_OFFLINE` | `1` forbids every network access, so that a missing file is an error ([below](@ref reference_data_offline)) |

CrowdPhot looks for a file in the writable directory and then in the read-only ones, and uses the first copy whose
checksum matches; it only downloads a file if it cannot find it in either cache. A writable directory that cannot be written to is an
error, not a reason to write somewhere else. Each file is stored under the name it is listed by, in one folder per
loader that uses it (`wfc3ir/STDPSF_WFC3IR_F160W.fits`, beside that loader's other reference files), so that the references of an
instrument you no longer work with can be deleted together; a deleted file is downloaded again if it is ever needed.

**On a laptop**, nothing needs to be set: files are downloaded into the Julia depot as they are needed.

**On a cluster**, two things differ. A group can keep one shared copy of the files, filled once by someone who can
write to it, and read by everyone:

```sh
export CROWDPHOT_CACHE_READONLY=/project/mygroup/crowdphot-cache  # shared, read by everyone
export CROWDPHOT_CACHE_WRITABLE=$SCRATCH/crowdphot-cache          # your own, for anything missing from it
```

Compute nodes may have no internet access, so a job issued to a compute node may be unable to download the
references it requires. Download what a run needs before submitting its jobs, from a login node (or other node with
internet access). A large job array should not download anything either, even where it could: every task would
download the same files at once from their hosts, some of which are small institutional servers.

### [Working offline](@id reference_data_offline)

Setting `CROWDPHOT_OFFLINE=1` forbids CrowdPhot every network access, so that a missing file is an error naming it rather than a download, and an incomplete download of a run's references fails instead of being
repaired by each job. It covers every network access CrowdPhot makes:

- CrowdPhot's own reference files: a file missing from the caches is an error naming it and the directories searched;
- CRDS: CRDSClient.jl runs in its local mode, which never contacts the server, so a CRDS file missing from its cache
  is an error, and so is a `crds_context` the server resolves (`"latest"`, or a date): name a context's file instead;
- TAP queries of Gaia DR3, and downloads of Gaia's files (DR3's from Amazon S3 and DR4's) that are not in
  `crowdphot query`'s cache: an error, not a request.

Set it where the jobs run (a batch script, a container image, a group's shell profile), after the files are in a
cache. It takes `1`, `true`, `yes` or `on`; unset, empty, `0`, `false`, `no` or `off` leave CrowdPhot online, and
any other value is an error. Without it, as on a laptop, a missing file is simply downloaded.

## In Julia

The registry is the module `CrowdPhot.ReferenceData`. [`reference_file`](@ref CrowdPhot.ReferenceData.reference_file)
finds or downloads an entry's file as the command line does (its `offline` keyword defaults to `CROWDPHOT_OFFLINE`), and
[`reference_set`](@ref CrowdPhot.ReferenceData.reference_set) gives a loader's set by name, or its newest.

```@docs
CrowdPhot.ReferenceData
CrowdPhot.ReferenceData.DataFile
CrowdPhot.ReferenceData.DataValues
CrowdPhot.ReferenceData.ReferenceSet
CrowdPhot.ReferenceData.REGISTRY
CrowdPhot.ReferenceData.REFERENCE_SETS
CrowdPhot.ReferenceData.reference_set
CrowdPhot.ReferenceData.reference_file
CrowdPhot.ReferenceData.cache_dirs
CrowdPhot.ReferenceData.check_registry
```
