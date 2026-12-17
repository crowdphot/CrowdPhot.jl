# [How Runs Work](@id cli_runs)

This page describes the bookkeeping behind every stage: how a unit knows its output is finished, how units running at
once share the work, what a failed or interrupted attempt leaves behind, and what makes an output stale. You don't need
it to run a reduction; [What a run guarantees](@ref cli_guarantees) has what to expect. It is for debugging a run,
writing a tool that reads a run's outputs, or working on CrowdPhot.

## Outputs

- **Finished by content, and resumable.** A unit's output is finished when its `record.toml` exists, was written
  last, and lists every output file's size and content hash, and they match the files. The test depends on no
  filesystem feature: a unit that crashed at any point leaves no record, or one that doesn't match, so it counts as
  unfinished and is redone. Rerunning skips finished units, comparing sizes, which is cheap; a stage reading an output
  checks its hashes (below). A unit writes into a temporary folder of its own beside its output folder and moves it
  into place when finished, so a run that is still writing never appears at the final name: where the filesystem
  renames in one step the move is instant, and where it copies instead, an interrupted copy fails the test above.
  The record carries a hash of its own content (all of it but that hash), so a record cut short, or edited, fails
  the test too. A redo moves the old output aside only once the new one is finished, and moves the new one in; a
  crash between the two leaves the old one beside its folder, and the next run puts it back before doing anything
  else.
- **Claimed while running.** In the stages whose units run in parallel (`photometry image` and `photometry joint`), a
  unit claims each output before working on it, so that two units don't do the same work: it creates a `.running` file
  beside the output folder (`photometry/joint/cells/<cell>.running`). The file holds the unit's host,
  process ID and start time, and a counter the unit increments while it works. A unit that finds the file reads it,
  waits one interval (60 seconds; the holder increments its counter every 15), and reads it again: if it changed,
  another unit is working and this one skips the output; if not, the other unit died, and this one takes over the
  claim, deletes the dead unit's temporary folder, and does the work. A file that a crash left empty or cut short is
  judged the same way. Claims found are waited on together, one interval for all of them, and only after the
  process has tried its other outputs: the work on a claimed output may be what stopped the unit that claimed it (it ran
  out of memory, say), so it is tried last. The log says when a claim is found. This compares no clocks and reads no
  file metadata. A unit that finishes or fails removes its file. A unit that is interrupted or cancelled
  (Ctrl-C, or the SIGTERM with which SLURM cancels a job or ends it at its time limit) removes it too, but only on a
  best-effort basis: SLURM follows its SIGTERM with a SIGKILL after a grace period the cluster sets, and a killed
  process can do nothing. One that is killed or crashes leaves its file, which is what the counter is for. The counter is kept on Julia's
  interactive thread, which Julia 1.12 starts by default, so that a unit busy computing on the others still counts;
  a process started without one (`--threads=N,0`) can be taken for dead while it computes.
  Claims are best effort. Where the filesystem can create a file only if it doesn't exist (local disks, NFS), two
  units never hold one claim; where it can't (some S3 mounts), two can, and then both do the work, each in its own
  temporary folder: the first to finish moves its folder into place, and the second finds a finished output and
  discards its copy. Results are right either way, since being finished is judged by content (above); only time is
  lost. `crowdphot report` lists the claims, live and dead.
- **What an attempt leaves, cleared by the next.** Beside each output, the run keeps its bookkeeping under the output's
  name: its claim (`<output>.running`), the record of a failure (`<output>.failed`, below), the temporary folder a unit
  builds the output in (`<output>.tmp-` and 8 random letters or digits) and, while a replacement moves in, the finished
  output moved aside (`<output>.old-` and 8 random letters or digits). An image can't be given one of these names
  ([Images](@ref cli_images)). A temporary folder is partial, and only an output whose record matches is finished, so a
  script that reads results should check their records, or use `crowdphot report`. A unit that takes a claim, free or
  taken over, first deletes every temporary folder of that output, since no other live unit can be working on it. So
  what a killed or interrupted unit left is deleted by the next attempt at the same output, with no cleanup by hand.
  Where the filesystem can't create a file atomically and two units hold one claim (above), one can delete the other's
  folder, which makes that unit fail; the other finishes, so only time is lost. A temporary folder of an output that
  is never attempted again stays, and `crowdphot report` lists such leftovers apart from the orphaned outputs
  ([below](@ref cli_orphans)), which are finished results kept on purpose.
- **Failures recorded where possible.** A unit that fails with an error (rather than being killed) writes an
  `<output>.failed` file beside its output folder, holding its host, the time, the error and its trace, so that the reason survives the
  logs. Taking a claim on an output removes its `.failed` file, and so does finishing it, so a `.failed` file
  always describes the most recent attempt. Beside a finished output, it describes a failed attempt to replace it (a redo of a stale output, say),
  which left the finished output in place. Writing it is best effort, since a killed unit can't. `crowdphot report`
  shows an unfinished unit in one of three states: failed (a `.failed` file, with its error), running or killed (a
  claim, live or dead), or not started (neither).
- **Recorded.** Each output folder has a `record.toml`: the format version, the versions of CrowdPhot, the command
  line and Julia, the host, the backend the unit ran on and its threads, the outputs with their sizes and content hashes, the options
  used (every one, defaults included), the inputs with their content hashes, how each Roman image it read was made
  (`image_provenance`, [below](@ref cli_image_provenance)), timings and status, and every warning the unit gave (those
  given before the units started, such as a backend's fallback, included), so that `crowdphot report` can list them
  after the logs are gone.
- **Checked.** A content hash covers each output; a stage refuses inputs whose hash doesn't match, or whose format
  version it doesn't know.
- **Formats.** Records are TOML. Catalogs are Parquet: flat columns of numbers and strings, with units and other values
  in the file's metadata and the record. Arrays (ePSFs, coadds, maps) are FITS, in the usual layout (axis 1 is the
  column, so they read back with `permutedims(read(hdu))` into CrowdPhot's `[y, x]`), with a WCS where they have one.

## [Images as inputs](@id cli_image_inputs)

Every stage that reads an image file (`query` for the images' footprints, `photometry image`, `register`, `plan`, and
`photometry joint`) counts it as an input: the record of each unit that read it holds the file's content hash
(SHA-256). A file reprocessed under the same name, with new pixels or a new WCS, therefore makes every unit that read
it stale ([below](@ref cli_stale_rules)), and through their outputs everything made from them.

Hashing a file means reading all of it: about half a second for a 200 MB Roman file on a local disk, and longer on a
slow network filesystem. So the run keeps each image's hash in `images/<image>.toml`, with the file's path, size and
modification time when it was hashed. A stage that reads an image takes the hash from there when the file's size and
modification time are unchanged, and otherwise hashes the file again. If the content is the same (a file copied without
its times, say), only the size and time are updated. If it is new, the new hash replaces the old one, and the units
that read the old content become stale. The first stage to read an image makes its file. Each image has its own file,
so units running at once never write the same one, and no stage has to run first.

The one change this misses is a file whose content changed while its size and its modification time stayed the same,
which takes restoring old timestamps onto different content. An image must not change while a stage runs: one that
changes while it is hashed is an error naming it, and one that changes later in a unit's work is not noticed.
Deleting `images/`, or one image's file in it, makes the
next stage hash every file it reads again.

An image streamed from MAST ([Streaming from MAST](@ref cli_images_mast)) is hashed by its identity instead: its name,
size, the archive's MD5 of its content, and the values that say how it was made ([How each image was
made](@ref cli_image_provenance)), read from the file when a stage first uses it. Its
`images/<image>.toml` records them, with the hash, and later stages take them from there. Its hash differs from the
SHA-256 of the same bytes on disk, so moving a run's images between a disk and MAST makes its units stale. A file
replaced on MAST after that is an error when it is next read: every read is checked against the recorded identity, and
the whole file's MD5 against the archive's. Deleting its `images/<image>.toml` takes the new version.

An image is identified by its content, and its path is only where to find it, so an image given by a symbolic link is
hashed through the link. Two images of the run with the same content are an error naming both, in the stages that
read every image (`query`, `plan`): one exposure listed twice would count its measurements twice.

### [How each image was made](@id cli_image_provenance)

A unit's record also says how each Roman or WFC3/IR image it read was made, in a table `image_provenance` keyed by
the image's name. It holds the values in the file's metadata that together say so. For a Roman file they are `sdf_software_version`,
`calibration_software_version` and `crds_context` (the file's `meta.ref_file.crds.context`, the context whose darks,
flats and other references it was calibrated with), each `""` when the file lacks it:

```toml
[image_provenance.r0105501001001001001_0001_wfi02_f213_cal]
calibration_software_version = "1.2.0"
crds_context = "roman_0104.pmap"
sdf_software_version = "2026.4.2"
```

The values come from the image's `images/<image>.toml`. For a local file they are read when the file is hashed, and
kept there in a table `provenance`; an index file from before CrowdPhot recorded them keeps its hash, and gets them
by reading only the file's ASDF tree. For a WFC3/IR file they are `cal_ver` (`CAL_VER`, calwf3's version), `crds_ctx`
(`CRDS_CTX`, the CRDS context it was calibrated with) and `opus_ver` (`OPUS_VER`, the pipeline's build), from its
primary header. For a file streamed from MAST they are part of the identity already there. Images whose loader records
no such values (the generic FITS loader's) have no entry, and a unit that read none leaves the table out. In `query`, `photometry
image`, `register` and `plan` the images are the unit's `image <name>` inputs; a `photometry joint` cell, whose inputs
are its tiles, names the images its tiles fitted. The values are informational: they never make a unit stale, since a
file made differently has a different hash already. In Julia, [`CrowdPhot.provenance`](@ref) gives them for a
file.

The references CrowdPhot itself takes from CRDS are another matter, recorded apart, in the table `crds`: the `context`
they come from, by default each file's own ([`[images.roman].crds_context`](@ref cli_roman_loader), whose value is
`context_requested`), and the name of each file (`epsf`, `apcorr`, `area`, `abvegaoffset`) the unit used. `photometry
image` records one such table; a `photometry joint` cell records one per image, by name:

```toml
[crds.r0105501001001001001_0001_wfi02_f213_cal]
apcorr = "roman_wfi_apcorr_0019.asdf"
context = "roman_0104.pmap"
context_requested = "file"
```

## [What makes a unit stale](@id cli_stale_rules)

Before skipping a finished unit, a command compares its record with the present:

- **Options.** The options recorded (fully merged) against those the stage would use now. Any difference counts,
  whether it changes the fit or only what is written. Only the stage's own options are compared, so a change to
  another stage's table makes nothing stale here. An option given as a file of values (an `exclude` file) is recorded
  as the values it holds, compared as a set, so editing the file makes the unit stale, and reordering or commenting
  it does not. The one exception is `backend`, which says where a unit runs: the record states the backend that ran,
  but a different one now does not make the unit stale, so that one run can mix machines with GPUs and without. In
  `plan` it is an ordinary option, since there the backends listed set the memory estimates, and so the tiling.
- **Inputs.** The content hashes recorded for its inputs against those of the inputs now, the image files among
  them ([images as inputs](@ref cli_image_inputs)). A unit made from an upstream output that has since been redone is
  stale, so redoing an image in `photometry image` makes the `register` output that read it stale in turn.

A redone unit is built in its own temporary folder, like any other, so a redo that fails or is interrupted leaves the
old output in place.

The same rule applies to an output another unit finished while this one waited for its claim or computed (with
other settings, say): a current one is kept and this unit's copy discarded; a stale one is replaced with
`--rerun-stale`, kept with a line naming what changed with `--keep-stale`, and otherwise this unit fails: naming what changed when it
found the output on taking its claim, and naming the output, with other settings, when the output appeared while it
computed.

## [Orphaned outputs](@id cli_orphans)

An output that nothing in the current run refers to is *orphaned*, not stale: a `photometry/image/<name>/` for an image
since removed from the list, a `photometry/joint/cells/<cell>/` for a cell since dropped from the target, or a tile's
working files kept with `keep_tiles` after a re-plan changed that tile (its identity hash changed, so the new tile has a
new folder and the old one is no longer used). Orphans are never removed automatically. They cost only disk, they become current again if the
change is undone (the old hashes return), and some took hours of fitting. `crowdphot report` lists them with their
total size; removing them is a separate command, run on request (planned). Until `report` exists, a stage run for
all its units (no unit flag) gives the number of its orphaned outputs and their size in its summary line, when it
has any.

## [Memory](@id cli_memory)

`photometry joint` also holds Julia's own memory to `[plan].max_memory` when that budget is the host's memory. That is
the CPU budget on the CPU, and the GPU budget on a Metal GPU, which shares the host's memory. A CUDA or AMD GPU has
memory of its own, so there no such limit is set. The limit makes Julia's garbage collector reclaim unused memory
sooner as Julia's memory nears the budget, and GPU buffers are not counted in it. A limit given with Julia's
`--heap-size-hint` option or `JULIA_HEAP_SIZE_HINT` is kept instead. Each tile's record states the limit it ran with as
`heap_limit`.

## Plan files

The plan's pixel positions are 1-based indices, unlike the [output convention](@ref cli) of the catalogs: the `rows`
and `cols` of a tile's pixel ranges (its `cutouts`) index the image's pixel array, and a tile's `core`, `padded`, and
`offset` the region's frame. The plan is read by CrowdPhot, not by users' tools, and `plan.toml` and each `cells.toml`
state the convention (`pixel_indices = "1-based"`).
