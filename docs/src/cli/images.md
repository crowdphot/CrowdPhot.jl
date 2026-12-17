# [Images](@id cli_images)

!!! warning "Partly implemented"
    Part of the command-line contract, being built to: the planned additions at the end are not implemented. Items marked **Open** are not decided.

Every stage that reads pixels (`photometry image`, `photometry joint`) reads the run's images through the same
loaders with the same options, so they see the same data, weights and masks. The images and their loaders are
therefore run-wide settings, in the `[images]` table and its loaders' subtables ([Configuration](@ref cli)).

Each kind of image is read by a *loader*, whose page under [Loaders](@ref cli_loaders) gives its options, how it
reads an image, and its Julia functions. This page describes what every image shares: its name, the choice of its
loader, and its epoch.

## Image list and names

An image is a file and, in a multi-extension file (planned, [below](@ref cli_planned_hst)), an extension. Roman L2
files hold one image each, so an image's name is its file's. How an extension is named will be decided with the
loader of multi-extension files; until then names are file names, and adding extensions later doesn't change them.

Each line of the image list (`[images].list`) is a path, relative to `[images].data_dir` when it is set: with
`data_dir = "/data"`, `r0102/image.asdf` and `/r0102/image.asdf` both mean `/data/r0102/image.asdf`. Without a
`data_dir`, a path is a full path, or relative to the configuration's folder, as relative paths in the
configuration are (`list` and `data_dir` themselves included). Blank lines are skipped, and so is a line whose first character other than a space
is `#`, which makes it a comment; a `#` later in a line is part of the path, since a path may contain one. (In an
[`exclude` file](@ref cli_register), which holds names, `#` starts a comment anywhere on a line.)

An image's *name* is its file name without folders, a compression suffix (`.gz` or `.fz`), or its final extension:
`/data/r0102/image.asdf` is `image`, and so is `image.fits.gz`. Every
output, record and plan refers to an image by its name, and `--image` takes it. Names must be unique within a run,
ignoring case, so two paths whose file names differ only in folder, extension or case (`a/image.asdf` and
`b/Image.fits`) are an error: a filesystem that ignores case (macOS's and Windows' defaults) would give them one output.
Observatories generally name files uniquely (by observation and time), so this only rejects files renamed to collide.
A name made only of digits is also an error, since `--image` reads digits as an index. So is a name in the form of the
run's own bookkeeping beside each output ([How Runs Work](@ref cli_runs)): one ending in `.running` or `.failed`, or in `.tmp-`
or `.old-` and 8 letters or digits, case insensitive. No observatory names files that way.

**Choosing the loader.** The images of a run may be of different kinds, and each is read by its own loader.
`[images].loader` chooses how: `"auto"` (the default) sends each file to the loader that recognizes it by its
content (its format and header keywords), with the generic FITS loader last, which takes any FITS image; a loader's
name sends every file to that loader. A file no loader takes, or one the named loader cannot read, is an error.
The loaders are listed under [Loaders](@ref cli_loaders).

Each loader's options are its own table, `[images.<loader>]`, which applies to the images that loader reads, so one
run can hold images read by different loaders with different options. Images read by the same loader share its
options.

A stage that needs only where the images are on the sky (`query`, and `plan`) reads each image's *footprint*: its
size and its WCS, without its pixels ([`query`'s footprints](@ref cli_query_footprints)). Of the loaders' options,
only the generic FITS loader's `science` decides it (the HDU whose header holds the WCS).

## [Streaming from MAST](@id cli_images_mast)

Roman WFI files and HST WFC3/IR exposures can be read straight from MAST's archive on S3, without downloading them
first. With `[images].source = "mast"` each line of the image list is a file's name on MAST, the name MAST's search
gives it:

```toml
[images]
list = "images.txt"        # r0105501001001001001_0001_wfi02_f213_cal.asdf or idho07guq_flt.fits, one per line
source = "mast"            # the default, "files", reads the lines as paths
```

`data_dir` doesn't apply, and `loader` must be `"auto"` or a loader that streams (`"roman"` or `"wfc3ir"`). With
`"auto"` each file's loader is chosen by its name, without asking MAST: a Roman WFI Level 2 file is `r…_cal.asdf`, and a
WFC3 calibrated exposure `i…_flt.fits`. A WFC3/UVIS exposure's name looks like a WFC3/IR one's, and reading it is an
error saying it isn't WFC3/IR. An image's name is the file name without its
extension, as for a local file, so outputs are named the same whichever way the file is read. In Julia, the same
files are `mast:<name>` paths to the loader functions (`CrowdPhot.load_image("mast:r0105…_cal.asdf")`).

MAST's locator gives each file's S3 URL, and the file is read from S3. A stage that needs only the image's metadata (its
footprint, WCS, epoch and band) reads a Roman file's head, its ASDF tree: about 70 kB of a 200 MB file. It reads a
WFC3/IR exposure whole, since the file is only 16 MB. A stage that needs
pixels reads the whole file into memory in 8 ranged requests at once, and nothing is written to disk. Within AWS's
us-east-1, beside the archive, that takes about 1 s for a 200 MB file, which is held in memory only while the loader
reads it. `CROWDPHOT_OFFLINE` forbids streaming, as it does every network access.

**The same file throughout.** A file on MAST can be replaced, by a new calibration, between one stage and the next. An
image streamed from MAST is identified by its size, the archive's MD5 of its content, and the values in its metadata
that say how it was made ([How each image was made](@ref cli_image_provenance)). The first stage to use an image reads
this identity from the file and records it in
the run's image index (`<run>/images/<name>.toml`). Every later stage, and every other process, takes it from there
without asking MAST, and uses its hash as the image's input, as a local file's content hash is. Each
unit's record copies the three values, as it does a local Roman file's (`image_provenance`, [How each image was
made](@ref cli_image_provenance)). Every read of the file is checked against the recorded identity, the whole file's MD5
computed from the bytes read, so a run uses one version of each file: one replaced on MAST after the run first read it
is an error when it is next read, never a mix of the two versions. To use the new version, delete the image's file in
`<run>/images/` (or the folder, for every image): what was made from the old one is then stale ([Stale
units](@ref cli)).

**Many processes.** Before starting a stage as many processes, let one process write the index: `query` does, when it
finds the sky area from the images. Otherwise each process asks MAST for every image at its start, and MAST answers too
many requests at once with HTTP 429. Such a request is tried again for up to about 10 minutes, then is an error. Files
MAST hasn't yet released to its public bucket, as in the first days after an observation, are the exception: each
process asks MAST for them again every few minutes.

## [Epochs](@id cli_images_epoch)

Every image has an epoch, defined as the middle of its exposure; CrowdPhot uses the Modified Julian Date (MJD) in UTC.
The file loaders parse appropriate epochs from input images when their metadata matches conventional standards. Centralizing
the parsing of the epoch in the load stage means that every stage that loads an image gets the same epoch, and
`photometry joint` needs no earlier stage's
outputs for it. It is the time the per-image astrometric fit carries Gaia stars to, the time `register` moves matched
detections from, and the time `photometry joint`'s `epoch` statistic averages. Each loader's page names the times
it reads.

A file's times are in the time scale it states: for a FITS header its `TIMESYS` keyword (UTC when absent, as the FITS
standard has it), for a Roman file the scale of its tagged times. The loader converts them to UTC: TAI by the leap
seconds before the date (LeapSeconds.jl), TT by TAI = TT - 32.184 s, GPS by TAI = GPS + 19 s, TDB as TT (they differ by
less than 2 ms), and TCG and TCB by the IAU's rate definitions to TT and TDB. Any other scale (UT1, or a local clock) is
an error naming it. UTC follows ERFA's (and astropy's) conventions: a UTC MJD is ERFA's quasi-Julian date, whose day
that ends with a leap second has 86401 seconds, and the middle of an exposure is found in TAI, which has no leap
seconds, so an exposure spanning one has the same epoch as astropy gives. A time of 23:59:60 is accepted only during a
leap second.

An image without one is an error only in a stage that needs it.

## [Planned, not in the first release: multi-chip HST, multi-detector STDPSF, and multi-extension images](@id cli_planned_hst)

These add to the loaders without changing them.

- **Multi-extension images.** The `_flc` and `_flt` files of HST's two-chip cameras (ACS/WFC, WFC3/UVIS) hold one
  image per chip (an ACS/WFC file holds chip 2 in `SCI,1` and chip 1 in `SCI,2`), so reading them needs images that
  name an extension. WFC3/IR's hold one image, which its loader reads.
- **STDPSF files of several detectors.** Files of one detector are read ([PSF files](@ref cli_psf_files)). Some hold several detectors in one
  grid over one frame covering them all: HST WFPC2 (4), ACS/WFC (2), WFC3/UVIS (2), and JWST NIRCam's
  short-wavelength channel (8), some with their grid in `IPSFXA5`-style keys. Reading them would take the detector's
  share of the nodes and shift their positions into its pixels, choosing the detector from the image's header.
