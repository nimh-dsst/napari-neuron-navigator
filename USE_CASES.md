# Neuron Navigator Use Cases

This document describes what the Neuron Navigator plugin can do through concrete,
repeatable user workflows. Each use case also serves as a manual test case for
confirming that the documented capability works in napari.

Use cases are added as workflows are described and refined. They document
observable behavior rather than implementation details.

## Running the Manual Tests

Begin each neuron-data workflow with **Data → Project → New Project...** and
an empty writable folder, **Open Project...** and an existing recipe project,
or a temporary project created using **Settings...** as described in UC-009.
Source loading, Data edits and clustering require this project context.
The original Parquet stays external. Source verification may take time for large
files and can be cancelled. Query, annotation, clustering and set-revision changes
save automatically; **Save Project** also checkpoints app-created layers and
appearance/comparison settings. These startup steps apply to the use cases below.

Unless a use case says otherwise:

1. From the repository root, launch napari with the development build:

   ```bash
   pixi run napari
   ```

2. Open the **Neuron Navigator** plugin from napari's **Plugins** menu.
3. Follow the selected use case from a clean napari session.
4. Record the result in that use case's **Manual verification** section. A use
   case remains `Not run` until someone actually performs it in napari.

## Use-Case Index

| ID | Capability | Manual status |
| --- | --- | --- |
| [UC-001](#uc-001-download-an-allen-mouse-atlas) | Download and cache a supported Allen Mouse Brain Atlas | Passed |
| [UC-002](#uc-002-convert-swc-files-to-parquet) | Convert a folder or selected SWC files into one Parquet file | Passed |
| [UC-003](#uc-003-prepare-a-whole-neuron-parquet-for-flatmap-viewing) | Append bilateral shaped/square flatmap and depth coordinates to a whole Parquet | Passed |
| [UC-004](#uc-004-build-and-reuse-a-flatmap-region-cache) | Build, reopen, parse, and switch shaped/square region-cache data | Partially run |
| [UC-005](#uc-005-view-selected-allen-isocortex-layers-as-a-flatmap-projection-or-stack) | View selected Allen-layer node counts as one projection or a compact stack | Not run |
| [UC-006](#uc-006-inspect-and-query-custom-isocortex-layer-regions) | Inspect and query exact terminal regions grouped by Isocortex layer | Not run |
| [UC-007](#uc-007-refine-and-save-multiple-cluster-assignments) | Preserve a soma clustering and refine selected neurons with a second method | Not run |
| [UC-008](#uc-008-create-combined-individual-and-enhanced-neuron-heatmaps) | Create combined, individual or cluster heatmaps, enhance fine projections and blur heatmaps | Partially run |
| [UC-009](#uc-009-start-automatically-save-and-reopen-a-project) | Configure quick startup, keep temporary work, autosave recipes and reopen verified data | Not run |
| [UC-010](#uc-010-identify-axon-termini-and-prune-neurons-lacking-them) | Locate termini as childless axon-typed nodes, then select and remove the neurons that have none (see the annotation caution) | Partially run |
| [UC-011](#uc-011-view-a-depth-free-2d-flatmap-and-per-neuron-vector-traces) | View a plain flatmap with no depth axis as a 2D heatmap or per-neuron vector traces, and place somas in the current render's space | Not run |
| [UC-012](#uc-012-balance-cortical-depth-against-flat-map-position-when-clustering-somas) | Cluster somas with an isotropic flatmap metric and an explicit cortical-depth weight | Partially run |
| [UC-013](#uc-013-overlay-cached-brain-regions-on-a-2d-flat-map) | Overlay cached region fills and outlines on depth-free flatmap renders | Not run |
| [UC-014](#uc-014-control-and-share-region-appearance-across-ccfv3-and-flatmap-views) | Assign, stage, share, save, and restore region colors and visibility across CCFv3 and flatmap overlays | Partially run |
| [UC-015](#uc-015-compare-cluster-assignments-in-an-interactive-board) | Compare flatmap and CCFv3 cluster mappings side by side in a linked grid | Not run |
| [UC-016](#uc-016-compare-multiple-flatmap-windows-side-by-side) | Compare several independently navigable flatmap viewers side by side | Partially run |
| [UC-017](#uc-017-resize-the-floating-neuron-viewer-panel) | Increase the Neuron Viewer panel height after detaching it from napari | Not run |
| [UC-018](#uc-018-include-and-exclude-atlas-regions-when-clustering) | Include or exclude independently dilated atlas regions before voxel or soma clustering | Partially run |
| [UC-019](#uc-019-filter-voxel-correlation-by-node-type-dendrite-label-coverage-or-soma-distance) | Exclude soma and possible dendrites from voxel correlation using annotation-aware or geometric filters | Not run |
| [UC-020](#uc-020-find-neurons-with-similar-voxel-count-patterns) | Search scoped neurons in CCFv3 or flatmap space by Pearson distance, annotate the cohort, and transfer Search distance colors into Data and Flatmap | Partially run |
| [UC-021](#uc-021-build-and-run-a-compound-regional-profile-query) | Query regional soma/neurite measurements and annotate matching neurons in an existing cohort | Partially run |
| [UC-022](#uc-022-adjust-clustermap-contrast-and-compare-color-scales) | Reveal small distance differences and lock clustermap color limits across comparable runs | Not run |
| [UC-023](#uc-023-keep-region-surfaces-aligned-when-transposing-axes) | Keep region meshes and cached flatmap surfaces aligned when changing display axes | Not run |
| [UC-024](#uc-024-report-cohort-neurite-coverage-by-anatomical-region) | Report regional cohort coverage and tag neurons from selected report regions | Not run |
| [UC-025](#uc-025-cluster-mos-neurons-by-regional-neurite-profiles) | Cluster regional neurite profiles and inspect MOs cohorts with post hoc annotation overlays | Not run |
| [UC-026](#uc-026-tag-data-neurons-and-build-queries-with-chosen-columns) | Search single/multiple Tags, delete Tags, and color annotated neurons while retaining the cohort | Not run |
| [UC-027](#uc-027-save-reproducible-neuron-set-revisions-and-compare-spatial-regions) | Save immutable set recipes, subtract sets to find unique members, recall and rebuild them, and compare spatial regions | Not run |
| [UC-033](#uc-033-display-atlas-references-while-editing-masks) | Display an atlas background, selected region segmentation, and meshes in the Mask Editor | Not run |
| [UC-034](#uc-034-view-voxel-overlap-and-convert-it-to-masks) | View total node counts and distinct neuron coverage in shared atlas voxels, then threshold either heatmap into a mask | Not run |

### UC-001: Download an Allen Mouse Atlas

**Capability**

The user can download the Allen Adult Mouse Brain Atlas at the resolution
needed for their data. The plugin supports the BrainGlobe atlas identifiers
`allen_mouse_10um`, `allen_mouse_25um`, `allen_mouse_50um`, and
`allen_mouse_100um`.

The underlying atlas is the Allen Institute's Adult Mouse Brain Atlas, which
provides the commonly used CCFv3 coordinate space. The plugin obtains it
through the [BrainGlobe Atlas API](https://brainglobe.info/documentation/brainglobe-atlasapi/index.html),
which standardizes the Allen data into a reference image, anatomical annotation
volume, region hierarchy, region meshes, and metadata. BrainGlobe distributes
the packaged atlas archives from its
[dedicated GIN atlas repository](https://gin.g-node.org/BrainGlobe/atlases).
The plugin downloads from that BrainGlobe repository rather than directly from
the Allen Institute during this workflow.

Atlas downloads verify HTTPS using the operating system's certificate store
through `truststore`, so institution-managed trusted certificates are available
inside the Pixi environment. Connection failures report the certificate,
network, or HTTP error. A connection error alone does not establish that the
remote server is down.

These files are not bundled with the plugin because the volumetric images and
meshes are large and users may need different resolutions. The plugin needs the
selected atlas locally to place registered SWC morphologies and point data in a
shared anatomical coordinate space, identify the brain region at a coordinate,
display reference images, outlines, and region meshes, and support region-aware
queries and analyses. BrainGlobe caches each downloaded atlas so later sessions
can reuse it without another download. By default, the cache is under
`~/.brainglobe`, although the location can be changed in the BrainGlobe
configuration; see BrainGlobe's
[atlas file documentation](https://brainglobe.info/documentation/brainglobe-atlasapi/usage/using-the-files-directly.html).

**Prerequisites**

- The computer has an internet connection and enough free disk space for the
  selected atlas.
- The user can write to the BrainGlobe cache directory.
- At least one of `allen_mouse_10um`, `allen_mouse_25um`,
  `allen_mouse_50um`, or `allen_mouse_100um` is not already present in the
  configured BrainGlobe cache.
- Start from a clean napari session with the **Neuron Navigator** plugin open.

**Steps and expected results**

1. **Action:** Open the **Data** tab and expand **Atlas**.
   **Expected:** The atlas selector offers `allen_mouse_10um`,
   `allen_mouse_25um`, `allen_mouse_50um`, and `allen_mouse_100um`, with a
   **Load Atlas** button and an atlas status area.
2. **Action:** Select an Allen mouse atlas that is not in the local BrainGlobe
   cache, then click **Load Atlas**.
   **Expected:** The plugin checks the cache, displays a text warning that the
   selected atlas is not cached, and asks whether to download it. The prompt
   identifies the selected atlas and explains that it will be downloaded via
   BrainGlobe.
3. **Action:** Cancel the download prompt.
   **Expected:** No atlas is downloaded or loaded. The Atlas controls remain
   available, and the status text makes it clear that the download was
   cancelled.
4. **Action:** Click **Load Atlas** again and confirm the download when
   prompted.
   **Expected:** The plugin starts the download through BrainGlobe. The Atlas
   controls are disabled during the operation, status text identifies the
   current phase, and the progress bar reports download progress before showing
   that the atlas is being installed in the local cache. If the server does
   not supply a total size, the progress bar is indeterminate and the status
   reports received MiB until installation begins.
5. **Action:** Wait for the download and installation to finish.
   **Expected:** The Atlas controls are enabled again, the progress indicator
   closes, and the status identifies the loaded atlas and its number of
   structures. The plugin reports that the atlas is loaded and that its
   template, outline, or selected region meshes can be shown from the
   **Reference** tab.
6. **Action:** Close napari, start a new session, select the same atlas, and
   click **Load Atlas**.
   **Expected:** The plugin finds and loads the cached atlas without showing the
   download prompt or downloading the files again.

Repeat this use case for each supported resolution that needs to be available
locally.

**Manual verification**

- Status: Passed
- Last verified: 2026-11-09
- Last attempted: 2026-11-09
- Notes: The user confirmed that UC-001 passes manual testing after the native
  certificate-trust fix. Cached loading of both `allen_mouse_25um` and
  `allen_mouse_10um` was also explicitly confirmed.
  During the earlier manual uncached-atlas loading check, the user reported
  `Atlas: Error - GIN server is down`. The download/install path did not
  complete on that attempt.
  Investigation reproduced an underlying `SSLCertVerificationError`
  (`self-signed certificate in certificate chain`), which BrainGlobe 2.3.0
  replaced with the generic server-down message. System curl reached GIN with
  HTTP 200. After switching atlas transport to native certificate trust, a
  headless fresh download of `allen_mouse_50um_v1.2` succeeded in an isolated
  temporary cache: 69,141,078 archive bytes, shape `(264, 160, 228)`, 840
  structures, and 28.4 seconds for download/install/load. Reference and
  annotation shapes matched; a cached reload succeeded with network access
  forbidden. The user's existing atlas cache was not modified by this check.
  The Passed status records the user's subsequent manual confirmation.

### UC-002: Convert SWC Files to Parquet

**Capability**

The user can combine multiple SWC morphology files into one Parquet file from
the **Data** tab. The Parquet stores each SWC node with its source filename,
node type and topology, coordinates, radius, filename-derived neuron metadata,
and Allen atlas region information. This format lets the plugin load and query
large groups of registered neurons as one dataset and supports its downstream
visualization and analysis tools.

The **Convert SWC to Parquet** section offers two ways to choose the input. Both
produce one Parquet file, but they differ in which SWCs are included:

| Input action | Files included | Use it when |
| --- | --- | --- |
| **From Directory...** | Every file with an `.swc` extension, including uppercase variants such as `.SWC`, in the selected folder and all of its subfolders | A folder represents the complete dataset to convert |
| **From Files...** | Only the files explicitly selected in the multi-file picker; other SWCs in the same folder or its subfolders are not discovered automatically | Only a particular group or subset of SWCs should be converted |

`Resolution (μm)` is a dropdown offering only `10`, `25`, `50`, and `100`.
It selects the Allen atlas resolution used to annotate node coordinates with
brain regions. Each successful atlas load, including startup loading from
cache, sets the dropdown to the loaded atlas's resolution. Before any atlas
loads, it defaults to `25`. The user can choose another supported resolution
for conversion; selecting an atlas without loading it does not change the
default. `Hemisphere alignment` controls whether source
coordinates are kept as-is (`None`) or morphologies on the opposite side are
reflected into a common `Left` or `Right` hemisphere. The atlas resolution and
the coordinate space of the SWCs must match for region annotations and
hemisphere alignment to be meaningful.

The optional **Add bilateral flatmap/depth columns** setting chains flatmap
preprocessing onto the same background conversion. **Lookup directory...**
selects a directory containing `flatmap_both_shaped.nrrd`,
`flatmap_both_square.nrrd`, and `depth.nrrd`. When enabled, the output is a
version-3 Parquet that can be rendered without reading the NRRDs again.
Only nodes covered by the cortical lookup maps can appear in the flatmap;
noncortical SWCs can convert successfully with no valid projected nodes.
**Lookup resolution** normally reads the transform from the NRRD headers; enter
an explicit micrometer value when those headers do not contain a usable
transform. With or without flatmap preprocessing, **Cancel conversion**
cooperatively stops the operation and prevents a partial output from being
published. An existing destination is replaced only after successful completion.

**Prerequisites**

- Have `allen_mouse_25um` available locally and confirm that it loads from
  cache in UC-001. A fresh download is unnecessary when it is already cached.
- Use valid SWC files registered to the Allen CCF in micrometers.
- To test the optional chained preprocessing, prepare a lookup directory whose
  shaped, square, and depth NRRDs have the same spatial grid and transform.
- Prepare this input layout, where each SWC has a distinct filename:

  ```text
  swc_batch/
  ├── cell_a.swc
  ├── cell_b.swc
  ├── notes.txt
  └── nested/
      └── cell_c.SWC
  ```

- Start from a clean napari session with the **Neuron Navigator** plugin open.

**Steps and expected results**

1. **Action:** Open the **Data** tab and expand **Convert SWC to Parquet**.
   **Expected:** The section shows **From Directory...**, **From Files...**,
   `Resolution (μm)`, `Hemisphere alignment`, **Add bilateral flatmap/depth
   columns**, **Lookup directory...**, `Lookup resolution`, **Cancel
   conversion**, a status area, and a progress indicator that is initially
   hidden.
2. **Action:** Load `allen_mouse_25um` through **Atlas**, then inspect
   `Resolution (μm)` under **Convert SWC to Parquet**. Set `Hemisphere alignment`
   to `None`. Repeat the resolution-default check when loading another cached
   supported atlas, then restore `allen_mouse_25um` for conversion.
   **Expected:** The dropdown automatically matches each loaded atlas and offers
   only `10`, `25`, `50`, and `100`. After restoring the 25 μm atlas, conversion
   will use its annotation while preserving the SWC coordinates. A different
   supported resolution can still be selected explicitly.
3. **Action:** Click **From Directory...**, select `swc_batch`, and save the
   output as `directory.parquet` when **Save Parquet File** opens.
   **Expected:** The plugin recursively searches the selected folder, discovers
   `cell_a.swc`, `cell_b.swc`, and `nested/cell_c.SWC`, and ignores `notes.txt`.
   The progress indicator and status text report discovery and conversion of
   three files.
4. **Action:** Wait for directory conversion to finish.
   **Expected:** `directory.parquet` is created. The progress indicator closes,
   and the status reports `Done! Converted 3 file(s) -> directory.parquet`.
5. **Action:** Click **From Files...**, multi-select only `cell_a.swc` and
   `cell_b.swc`, and save the output as `selected_files.parquet`.
   **Expected:** The conversion starts with two explicitly selected files. It
   does not discover `nested/cell_c.SWC` or include `notes.txt`.
6. **Action:** Wait for selected-file conversion to finish.
   **Expected:** `selected_files.parquet` is created. The progress indicator
   closes, and the status reports
   `Done! Converted 2 file(s) -> selected_files.parquet`.
7. **Action:** Click **Project → Load Parquet** and open each new
   Parquet in turn.
   **Expected:** The statistics for `directory.parquet` report `Files: 3`,
   while the statistics for `selected_files.parquet` report `Files: 2`. The
   difference confirms that directory selection is recursive and file selection
   is explicit.
8. **Action:** Start either input-selection flow again, but cancel the input
   picker or the **Save Parquet File** dialog.
   **Expected:** No conversion starts and no additional Parquet file is created.
9. **Action:** Enable **Add bilateral flatmap/depth columns**, click **Lookup
   directory...**, select the prepared lookup directory, leave `Lookup
   resolution` at `From NRRD header`, convert the three-file directory again,
   and save it as `directory_flatmap.parquet`.
   **Expected:** SWC conversion and flatmap augmentation run as one progress
   operation. The published Parquet contains all three neurons plus shaped and
   square bilateral flatmap columns and shared depth columns. No intermediate
   Parquet remains beside the output.
10. **Action:** Start the chained conversion once more and cancel while it is
    running. Repeat with **Add bilateral flatmap/depth columns** unchecked.
    Test both a new destination and an existing output selected for replacement.
    **Expected:** The worker stops, temporary artifacts are removed, any
    existing output remains unchanged, and all conversion controls become
    available again.
11. **Action:** Uncheck **Add bilateral flatmap/depth columns**, click **From
    Directory...**, choose an empty directory, and save to `empty.parquet`
    outside that directory.
    **Expected:** The status reports `No SWC files found`, no output Parquet is
    created, and the conversion controls become available again.
12. **Action:** Prepare a malformed `broken.swc` containing
    `not_an_id 1 10 20 30 1 -1`. With flatmap preprocessing still unchecked,
    click **From Files...**, select one valid SWC and `broken.swc`, and save to
    `mixed.parquet`. Load the output through **Project → Load Parquet**.
    **Expected:** The completion status reports `Converted 1 file(s), skipped 1`.
    The output contains only the valid neuron and loads successfully.
13. **Action:** Click **From Files...**, select only `broken.swc`, and save to
    `invalid.parquet`.
    **Expected:** The status reports `No SWC files were successfully processed`,
    no output Parquet is created, and the conversion controls become available
    again.

If an individual SWC cannot be parsed, the converter skips it, keeps processing
the valid files, and includes the skipped count in the completion status. If no
SWC files are found or none can be processed successfully, the status displays
an error instead of reporting successful conversion.

**Manual verification**

- Status: Passed
- Last verified: 2026-11-09
- Notes: The user completed the directory-conversion/load check and confirmed
  that three neurons appeared in the Data table. The test was instructed with
  `allen_mouse_25um`, conversion resolution `25`, hemisphere alignment `None`,
  and chained flatmap preprocessing disabled. The instructed output was
  `/private/tmp/nn-manual-tests-2026-11-09/directory.parquet`.
  The user also confirmed that **From Files...** converted only the two
  selected SWCs. The instructed inputs were `cell_a.swc` and `cell_b.swc`,
  with output
  `/private/tmp/nn-manual-tests-2026-11-09/selected_files.parquet`.
  The user confirmed that cancelling the **From Files...** input picker and
  cancelling **Save Parquet File** both leave conversion idle, create no
  additional Parquet file, and keep the controls usable.
  The user confirmed that `directory_flatmap.parquet` loads after the chained
  conversion. Local inspection found 59,001 nodes across three `file_id` values
  and the expected version-3 shaped, square, and depth columns. All nodes have
  invalid flatmap/depth lookup values; their atlas annotations are CP, GPe,
  int, STR, or PAL. These ingestion fixtures therefore cannot verify a visible
  cortical flatmap projection. The user confirmed cancellation works with
  **Add bilateral flatmap/depth columns** enabled. Cancellation with it unchecked
  initially left a partial output. After the fix to stage plain-conversion
  output and check cancellation before publishing it, the user manually
  confirmed that cancelling with the checkbox unchecked leaves no partial
  output. The user also confirmed that cancelling conversion targeting an
  existing Parquet leaves the original file unchanged and that it still loads
  successfully. The user confirmed that selecting the empty directory
  `/private/tmp/nn-manual-tests-2026-11-09/empty_swc` reports `No SWC files found`,
  creates no output Parquet, and leaves the conversion controls usable.
  The user confirmed that selecting `cell_a.swc` and `broken.swc` from
  `/private/tmp/nn-manual-tests-2026-11-09/mixed_swc` with flatmap preprocessing
  unchecked reports `Converted 1 file(s), skipped 1` and produces a Parquet
  that loads with only the valid neuron. The user confirmed that selecting only
  `broken.swc` reports `No SWC files were successfully processed`, creates no
  output Parquet, and leaves the conversion controls usable.
  The user confirmed that the resolution dropdown offers only `10`, `25`,
  `50`, and `100`, and automatically follows successfully loaded
  `allen_mouse_10um` and `allen_mouse_25um` atlases.
  Inputs prepared for the 2026-11-09 manual run at
  `/private/tmp/nn-manual-tests-2026-11-09/swc_batch/`, using the layout above.
  `cell_a.swc` and `nested/cell_c.SWC` copy the committed
  `tests/data/hemisphere/1119749665_17545_3134-X21894-Y19320_reg.swc` fixture;
  `cell_b.swc` copies its `_reg_right.swc` counterpart. These are controlled
  ingestion fixtures with three distinct filenames/file IDs, not three
  biologically distinct neurons. Save outputs in the parent
  `/private/tmp/nn-manual-tests-2026-11-09/` directory.
  The chained-preprocessing lookup directory is
  `/Users/lawrimorejg/repos/atlas-enhancement/data/allen_ccf_25/25-micron/`.
  All three required NRRDs are present. Their headers record the same spatial
  grid `(528, 320, 456)`, 25 μm spacing, and origin `(0, 0, 0)`, so use
  `Lookup resolution: From NRRD header`. This header inspection is setup
  validation, separate from the user's load confirmation.

### UC-003: Prepare a Whole Neuron Parquet for Flatmap Viewing

**Capability**

The user can preprocess every node in an existing neuron Parquet once and save
bilateral shaped-flatmap, square-flatmap, and shared depth coordinates in a
version-3 Parquet. The output retains the original CCFv3 coordinates, custom
columns, and schema metadata. Later flatmap viewing reads the stored columns
and does not need to load or query the NRRDs.

**Prerequisites**

- Prepare a neuron Parquet containing multiple neurons and at least one custom
  column. Use **Data → Project → Load Parquet** and run a Regions query
  so that only a subset of its neurons is in the visible data table.
- Prepare one lookup directory containing `flatmap_both_shaped.nrrd`,
  `flatmap_both_square.nrrd`, and `depth.nrrd`. All three files must describe
  the same spatial grid and transform.
- If the NRRD headers do not provide a usable spatial transform, know the
  lookup resolution in micrometers so it can be entered explicitly.
- Start from a clean napari session with the **Neuron Navigator** plugin open.

**Steps and expected results**

1. **Action:** Open the **Flatmap** tab, click **Lookup directory...**, and
   select the prepared directory.
   **Expected:** The selected lookup directory is shown. Validation and lookup
   set identification begin with **Prepare Whole Parquet...**, off the UI
   thread.
2. **Action:** Click **Prepare Whole Parquet...** and accept the suggested
   output name ending in `_flatmap.parquet`.
   **Expected:** A background, cancellable operation processes every source row,
   including neurons excluded from the current table query. Progress does not
   depend on which table rows are selected.
3. **Action:** Wait for preprocessing to finish, then load the output through
   **Data → Project → Load Parquet**.
   **Expected:** The output has the same source row count and custom columns.
   It adds `x_flat_shaped`, `y_flat_shaped`, shaped validity/provenance columns,
   matching square columns, and shared `depth_um` validity/provenance columns.
   Its metadata identifies format version 3 and the lookup-set ID.
4. **Action:** Restore the same table subset with the Regions query if loading
   the output cleared it. In **Flatmap**, choose **Precomputed Parquet + Cache**,
   set **Render** to **2D Heatmap**, switch between **Both hemispheres, shaped**
   and **Both hemispheres, square**, and click **Project to Flatmap** for each.
   **Expected:** Both styles render from the stored columns on their recorded
   canonical grids. The plugin does not ask for or load the NRRDs.
5. **Action:** Run **Prepare Whole Parquet...** again, choose the source file as
   the destination, and choose **No** in **Replace Source Parquet?**. If the
   system file dialog first asks whether to replace the existing file, accept
   that prompt to reach the plugin's separate confirmation.
   **Expected:** Preprocessing does not start and the source is unchanged.
6. **Action:** Start preprocessing to a new output and click **Cancel
   Preparation** while it is running.
   **Expected:** The temporary output is removed and no partial Parquet is
   published. If an output already existed, its previous contents are intact.
7. **Action:** Use **Lookup directory...** to select lookup files with mismatched
   grids or transforms. Click **Prepare Whole Parquet...** and choose a new
   output path.
   **Expected:** Validation reports the exact mismatch and does not create an
   output, and the preparation controls become usable again.
8. **Action:** Select a lookup directory whose three files share a spatial grid
   but lack spatial transforms in their NRRD headers. Leave **Lookup resolution**
   at **From NRRD header**, click **Prepare Whole Parquet...**, and choose a new
   output path.
   **Expected:** Validation reports the missing spatial transforms and requests
   `lookup_resolution_um` explicitly. No output is created, and the preparation
   controls become usable again.

**Manual verification**

- Status: Passed
- Last verified: 2026-11-09
- Notes: The user confirmed loading the prepared input in napari and querying
  `MOs5` with soma-only membership to leave only `17099_004_reg.swc` in the Data
  table. The user then confirmed loading the prepared output
  `/private/tmp/nn-manual-tests-2026-11-09/cortical_input_flatmap.parquet`.
  Local artifact inspection verified all three files and all 156,996 source
  rows survived preprocessing despite the one-neuron table filter. Every
  original column, including `manual_test_label`, and all source schema metadata
  match the input. The output records format version 3 and a nonempty lookup-set
  ID, with 8,882 projection-valid nodes in each bilateral style. The user
  confirmed that, after restoring the MOs5 soma query, **Precomputed Parquet +
  Cache**, **Both hemispheres, shaped**, and **2D Heatmap** produce a visible
  heatmap in **Neuron Navigator Flatmap** without requesting NRRD files.
  The user also confirmed that **Both hemispheres, square** renders the same
  neuron as a visible 2D heatmap without requesting NRRD files. The user
  confirmed that choosing **No** in **Replace Source Parquet?** prevents
  preprocessing from starting. A local SHA-256 comparison against the checksum
  saved before this check verified that `cortical_input_flatmap.parquet` is
  unchanged. The user confirmed that **Cancel Preparation** stops a running
  preparation to `cortical_cancelled.parquet`, leaves no output, and makes
  **Prepare Whole Parquet...** usable again. Local inspection confirmed that
  the cancelled output is absent and the loaded source checksum is unchanged.
  The user confirmed that the mismatched lookup set reports the square/depth
  grid mismatch, creates no output, and leaves controls usable. Local inspection
  confirmed that `cortical_mismatch.parquet` is absent. The user also confirmed
  that lookup files without usable header transforms report the missing
  transforms and request `lookup_resolution_um` explicitly, create no output,
  and leave controls usable. Local inspection confirmed that
  `cortical_missing_transform.parquet` is absent. The input
  `/private/tmp/nn-manual-tests-2026-11-09/cortical_input.parquet` contains
  156,996 nodes across three complete `file_id` values, selected from the local
  `isocortex_total_right_brainglobe_flatmap.parquet`: `17099_002_reg.swc`
  (62,141 nodes), `17099_003_reg.swc` (82,873 nodes), and `17099_004_reg.swc`
  (11,982 nodes). Their source somas have valid shaped and square projections;
  the first two are annotated ORBm5 and the third MOs5. All nodes for each file
  were retained, with unique node IDs, one root, and no dangling parents
  verified locally. The input omits existing flatmap/depth columns and their
  metadata, and adds a `manual_test_label` column (`UC003-1`, `UC003-2`,
  `UC003-3`) plus `manual_test.source_json` schema metadata for preservation
  checks. Use the same 25 μm lookup directory as UC-002. Save generated outputs
  beside the input, leaving the full source dataset untouched.
  For the subset prerequisite, use **Regions** with **Query source: Atlas
  Regions**, **Search scope: Whole Parquet**, and **Node types: Soma** only.
  Clear any region selection, select `MOs5`, and click **Find Neurons in Selected
  Regions**. The user confirmed that the resulting Data table contains only
  `17099_004_reg.swc`; the loaded Parquet still contains all three files.
  A synthetic invalid lookup set was prepared at
  `/private/tmp/nn-manual-tests-2026-11-09/mismatched_lookup`: shaped and depth
  grids are `(4, 4, 4)`, while the square grid is `(4, 4, 5)`. All headers record
  25 μm spacing and zero origin. Both local validation and the user-led napari
  check reject the square/depth grid mismatch.
  Another synthetic lookup set at
  `/private/tmp/nn-manual-tests-2026-11-09/headerless_lookup` has matching
  `(4, 4, 4)` grids with no spatial transforms in its headers. Local validation
  rejects automatic resolution and accepts an explicit 25 μm fallback. The user
  confirmed the automatic-resolution rejection in napari; the explicit fallback
  was checked locally. These tiny synthetic volumes test validation and are not
  suitable for cortical rendering.

### UC-004: Build and Reuse a Flatmap Region Cache

**Capability**

The user can build a versioned, reusable cache that projects BrainGlobe atlas
regions into the same fixed shaped and square flatmap grids used by a version-3
neuron Parquet. The cache stores label occupancy, closed region surfaces, and
depth-slice outlines. Reopening it avoids loading atlas annotation voxels,
projecting meshes, or converting region coordinates while viewing.

**Prerequisites**

- Complete UC-003 and keep its version-3 Parquet and lookup directory.
- Load the intended BrainGlobe atlas. Its annotation shape and voxel resolution
  must exactly match the lookup grid; its atlas name and version are recorded
  as cache-profile identity.
- Ensure there is enough writable disk space for both shaped and square cache
  profiles. Use the default 256 Y bins and 25 μm depth bins for this test. The
  X bin count is derived per style so bins are square, giving 512 X bins for
  the square style and 491 for the shaped style.
- Select at least one parent region with descendants in the **Regions** tab.
- Put at least two main-view layers in different visibility states and select
  one of them before testing that the flatmap window leaves the main viewer
  untouched.

**Steps and expected results**

1. **Action:** Open **Flatmap**, choose the lookup directory, set **New profile Y
   bins** to `256` and the cache section's **Depth bin** to `25 um`, then click
   **Build Cache Profile...** and choose a new cache directory when prompted.
   **Expected:** The plugin validates the exact atlas/lookup grid match and
   builds one profile containing a shaped/square pair. Progress covers
   annotation scanning, occupancy, surfaces, and outlines. The manifest is
   published only after all referenced arrays are complete.
2. **Action:** Change **New profile Y bins** to `272`, start a second build,
   and click the cache section's **Cancel** button while it is running.
   **Expected:** Temporary files from that build are removed, the prior profile
   remains listed and usable, and the controls are restored.
3. **Action:** Close and reopen napari, load the version-3 Parquet and a
   BrainGlobe atlas with the same atlas/version structure catalog, and query a
   few neurons into the Data table. Choose **Precomputed Parquet + Cache** and
   **Both hemispheres, shaped**, set **Render** to **3D Heatmap** and its color
   mode to **Single color**, and set **Y bins** to `256` and **Depth bin** to
   `25 um`. Click **Project to Flatmap**. After the
   heatmap appears in **Neuron Navigator Flatmap**, click **Choose Cache
   Directory...** and select the existing cache. Repeat the cache selection
   several times on both Windows and macOS when those systems are available.
   **Expected:** Cache validation runs without freezing either napari window.
   The main viewer stays visible and unchanged during computation. The separate
   flatmap viewer is first shown with its populated 3D heatmap; there is no
   blank intermediate window.
   The plugin parses `flatmap-region-cache.json`, memory-maps its arrays, and
   lists only profiles compatible with the Parquet lookup-set ID and selected
   style. A heatmap whose fixed grid matches the selected profile remains
   visible and is not recreated. Napari does not crash or show an operating
   system crash report, and the plugin does not access atlas annotation or
   region mesh data.
4. **Action:** Select the new cache profile.
   **Expected:** Y bins, depth-bin size, canonical bounds, and exclusion of the
   depth `-1` sentinel plane are set from the profile and locked. The profile's
   stored X bin count is used verbatim rather than re-derived. If the profile
   grid differs from an existing heatmap, that heatmap is hidden before being
   removed and the status asks the user to click **Project to Flatmap** again.
5. **Action:** Select a parent region, enable child regions, then click **Show
   Region Labels**, **Show Region Surfaces**, and **Show Region Outlines**.
   Then choose **Custom Regions**, select two terminal leaves, and click the
   same actions again.
   **Expected:** Labels apply the include-child-expanded selection. The surface
   and outlines use the selected parent's cached descendant union and atlas
   color. With Custom Regions active, labels and one atlas-colored
   surface/outline layer per exact terminal ID replace the Atlas selection.
   The resulting **Flatmap Region Labels**, **Flatmap Region Surfaces**, and
   **Flatmap Region Outlines** layers align with the neuron heatmap.
6. **Action:** Switch between **Both hemispheres, shaped** and **Both
   hemispheres, square** without changing the Parquet or cache directory, then
   project and show the desired cached region layers again.
   **Expected:** Choosing a style leaves the current scene visible until
   **Project to Flatmap** is clicked. Overlay actions are disabled while the
   controls differ from the displayed scene. Projecting retires the old layers
   with their owning OpenGL canvas current. Neurons and newly shown cached
   region layers use the matching profile grid and remain aligned, including
   when the queried neurons occupy only a small part of the global flatmap.
7. **Action:** Load a Parquet or atlas that is incompatible with every cached
   profile, or prepare a separate cache copy with one referenced array omitted
   and select it through **Choose Cache Directory...**. Keep a valid cache and
   heatmap active while testing the invalid candidate directory.
   **Expected:** The plugin reports the exact lookup, atlas, grid, missing-file,
   or validation mismatch. A failed candidate directory does not replace the
   active cache or clear its heatmap. It never starts NRRD recomputation
   automatically.
8. **Action:** Explicitly choose **Recompute from NRRDs**.
   **Expected:** The legacy runtime lookup workflow becomes available only for
   this explicit fallback choice. The status reports
   `NRRD recomputation is selected explicitly.`, single-hemisphere style
   choices become available, and the cache grid controls unlock. With
   **3D Heatmap** selected, **Y bins** and **Depth bin** are editable.
9. **Action:** After a projection appears, use the flatmap window's
   operating-system close control. Verify that the main layers, order,
   visibility, active selection, dimensions, and camera never changed, then
   project again. Repeat three times. Finally, trigger a projection error or
   cancellation before any flatmap layer is committed.
   **Expected:** The Flatmap tab has no plugin-provided close button. On macOS
   the operating-system close control hides the visible Qt top-level and clears
   its transient layers, but its live viewer and canvas are reused by the next
   projection; `Viewer.close()` is not called on the visible secondary window.
   On Windows and Linux napari's public close API is used and the next
   projection creates one fresh viewer. A failed first render never exposes an
   empty window, while a failed re-render retains an already valid flatmap. The
   main viewer remains unchanged throughout.
10. **Action (macOS only):** Put the main napari window in macOS Full Screen,
    project, and dismiss/redisplay **Neuron Navigator Flatmap** three times using its
    operating-system close control. Then put the flatmap window itself in Full
    Screen and use the same close control.
    **Expected:** The main window remains fullscreen and responsive. The
    flatmap window opens populated, disappears without a ghost window, and can
    be reused. Closing a fullscreen flatmap first exits Full Screen, keeping its
    content intact during the native transition, then hides the window and
    clears its transient layers. Dismissal produces no native crash or
    operating-system crash report. The plugin retains the macOS hide guard and
    binds the owning canvas for flatmap layer removal; it performs no private
    slicer, status-thread, viewer-registry, or model cleanup.

**Manual verification**

- Status: Partially run
- Last verified: 2026-11-10
- Notes: **Current rerun:** The user confirmed completing the cache build with
  256 Y bins and 25 μm depth bins. The resulting cache is at
  `/private/tmp/nn-manual-tests-2026-11-09/region_profile_cache` (rather than the
  initially prepared `region_cache_uc004` directory). Local inspection verified
  manifest format version 2, one `allen_mouse_25um` v1.2 profile with a lookup-set
  ID matching the UC-003 output, shaped grid `(75, 256, 491)`, square grid
  `(75, 256, 512)`, and the presence, dtype, and shape of all 26 referenced
  arrays. The user confirmed cancelling a second build at 272 Y bins. Local
  comparison against the saved pre-cancellation snapshot verified that the
  manifest checksum and profile IDs are unchanged: only the original 256-bin
  profile remains, and its directory is the only entry under `profiles`, with
  no temporary build directory left behind. The user confirmed reopening napari,
  loading `allen_mouse_25um` and the UC-003 output, restoring the MOs5 soma query,
  and rendering a shaped **3D Heatmap** in **Single color** at 256 Y bins and
  25 μm depth bins before choosing the existing cache directory. The cache opens
  without freezing either window, the heatmap remains visible, and the 256-bin
  profile appears. The user confirmed that the active profile locks
  **Projection Options** to **Y bins: 256**, **Depth bin: 25 μm**, and checked
  **Exclude depth -1 nodes**; all three controls are disabled and the heatmap
  remains visible. The user confirmed selecting the Atlas Regions parent
  `MOs` with **Include child regions** enabled and creating **Flatmap Region
  Labels**, **Flatmap Region Surfaces**, and **Flatmap Region Outlines** in the
  flatmap viewer; all three overlays align with the current neuron heatmap.
  The user confirmed switching to **Custom Regions** with **Whole Parquet**
  scope, selecting only `MOs2/3` and `MOs5`, and recreating labels, surfaces,
  and outlines. The overlays represent only those two terminal regions,
  replace the previous MOs overlays, and remain aligned with the heatmap.
  **Failed style-switch check:** Selecting **Both hemispheres, square** with
  the shaped 3D heatmap and Custom Regions labels/surfaces/outlines visible
  crashed napari before **Project to Flatmap** was clicked. Apple report
  `python3.12-2026-11-09-164410.ips` records macOS 26.7.1, `EXC_BAD_ACCESS`
  (`SIGSEGV`) on the main thread in `gleRunVertexSubmitImmediate` during a Qt
  backing-store repaint. The style-change handler removed live GPU layers
  synchronously. The first fix hid those layers and queued their removal
  after the signal handler returned. Validation of that attempt passed 184 related tests and a
  desktop Qt/VisPy regression test with six style-dropdown changes and rendered
  labels, surfaces, outlines, and somas. A separate desktop check using this
  run's actual cortical Parquet, atlas, cache, and MOs2/3/MOs5 selection passed
  four style changes with complete heatmap/overlay re-rendering each time; the
  main viewer's layers and camera were unchanged. **Failed retest on
  2026-11-10:** The user confirmed that choosing the square style still closes
  napari. Apple report `python3.12-2026-11-10-124254.ips` records the same native
  OpenGL/backing-store crash. These passing automated checks therefore did not
  establish a fix.
  **Current correction:** A full-plugin check using the normal Qt event loop,
  the production secondary-window factory, and no screenshot readbacks
  reproduced drawing errors and a native crash. Installed napari 0.9 flushes
  its layer-deletion GL commands without first making the owning canvas current;
  another window's context can be active after a popup interaction. Flatmap
  cleanup now binds the owning VisPy canvas before every immediate or queued
  removal. Queued cleanup retains the original viewer even if another window
  becomes active. Style selection keeps the displayed scene intact until an
  explicit projection, including when the user switches back to the displayed
  style. This correction passed 190 related tests and a full-plugin desktop
  regression with six style changes, explicit owning-context assertions, and
  fatal handling of rendering errors. A strict desktop run with the actual
  cortical Parquet, atlas, cache, and MOs2/3/MOs5 selection passed four complete
  style changes and re-projections. The user subsequently confirmed that the
  crash correction works and that a square flatmap with region overlays is
  visible. They then reported disabled region buttons after opening a shaped
  heatmap in a new window while retaining the square window; that regression
  and its correction are recorded in UC-016. The user has now confirmed that
  the new-window region actions work while the older window remains open.
  The crash and new-window regression are manually resolved; the remaining
  UC-004 checks keep this use case partially run.
  Repeated cache selection and projection failure/cancellation are pending.
  The invalid-cache fixture was prepared on 2026-11-10 at
  `/private/tmp/nn-manual-tests-2026-11-09/invalid_region_cache_uc004`, using the
  working `region_profile_cache` manifest and hardlinks to its other 25 arrays.
  The shaped `occupancy-linear-bins.npy` array is omitted. Local validation
  reports `Cache array is missing`, and the working manifest's SHA-256 is
  unchanged. The user confirmed that opening this candidate fails while
  everything else stays unchanged: the active valid cache, visible heatmap,
  and region overlays remain usable and napari stays responsive. The invalid
  candidate does not replace the working cache.
  The user confirmed that explicitly selecting **Recompute from NRRDs** clears
  the active projection, reports `NRRD recomputation is selected explicitly.`,
  enables single-hemisphere style choices, and unlocks **Y bins** and **Depth
  bin** with **3D Heatmap** selected. This verifies the fallback controls;
  a runtime NRRD projection was not part of this check.
  An automated pre-check for step 9 detected that native macOS dismissal cleared
  the retained viewer without first binding its OpenGL canvas when the main
  window's context was current. The close handler now binds the closing viewer
  before clearing its layers, including when closing an older comparison
  window. A strict desktop check using the real UC-003/004 artifacts passed
  three close/reopen cycles with canvas reuse, restored region overlays, and
  unchanged main layers. On 2026-11-10 the user confirmed restarting napari,
  restoring the cached 3D heatmap and regions, and completing three normal
  close/reopen cycles using the flatmap window's red macOS close control.
  Each projection reopened populated without a crash or ghost window; the
  main viewer's layers, visibility, selection, and camera stayed unchanged.
  The user also confirmed three close/reopen cycles with the main napari
  window in macOS Full Screen. The main window stayed fullscreen and
  responsive, and each flatmap reopened populated without a crash or ghost
  window. **Failed fullscreen-flatmap dismissal on 2026-11-10:** Closing the
  flatmap while it is itself fullscreen removes its content but leaves a gray
  ghost window. The ghost remains until **Project to Flatmap** populates the
  viewer again. At that point step 10 remained incomplete despite the passing
  main-window fullscreen cycles. The projection failure/cancellation checks in
  step 9 also remain pending.
  **Fullscreen dismissal correction:** A desktop reproduction using the actual
  cortical Parquet and cache confirmed that Qt reported the window hidden
  while AppKit still reported it visible after the fullscreen exit animation.
  The close guard now waits for a spontaneous window-state change confirming
  the native exit, then queues the hide and owning-canvas layer cleanup after
  the notification handler returns. A local requested-state change is ignored;
  repeated close actions do not restart the transition, and reusing the viewer
  cancels a pending dismissal. The real-data desktop check passed three native
  fullscreen close/reopen cycles with restored region overlays, unchanged main
  layers, and no remaining visible native window or fullscreen state. Validation
  also passed 21 window-management tests and the desktop regression covering six
  style switches, three normal close/reopen cycles, and three native fullscreen
  close/reopen cycles. On 2026-11-10 the user confirmed that the corrected
  fullscreen-flatmap dismissal works on manual retest. The flatmap closes
  without the gray ghost window and can be populated again with **Project to
  Flatmap**. Step 10 now passes manual testing.
  Setup for the 2026-11-09 rerun uses the UC-003
  `cortical_input_flatmap.parquet` output, `allen_mouse_25um`, and the real lookup
  directory `/Users/lawrimorejg/repos/atlas-enhancement/data/allen_ccf_25/25-micron/`
  with **Lookup resolution: From NRRD header**. Restore this directory after the
  synthetic invalid-lookup checks in UC-003.
  **Historical rerun requirement:** On 2026-08-11 the flat map grid moved to per-axis
  bin counts: the control is now **Y bins** and the X count is derived from each
  style's aspect ratio, so one profile holds a 512-wide square grid and a
  491-wide shaped grid instead of two 256x256 grids. The region-cache manifest
  went to format version 2 and any cache built before that date is refused with a
  rebuild message rather than opened. Steps 1, 2, and 4 therefore describe
  different labels and different profile contents than the last passing run, and
  step 3's "reopen an existing cache" path must be re-exercised with a cache
  rebuilt under the new format. The earlier run below still stands for the
  previous cache format, but it does not verify napari 0.9 or the revised
  flatmap-window dismissal path.
  **Failed experiments:** On 2026-08-26, napari 0.9.0 on macOS 26.5.1 arm64
  crashed when **Close Flatmap Window** called `Viewer.close()` directly. It
  crashed again when the plugin first hid the window, disabled painting, waited
  50 ms, and then called `Viewer.close()`. Both macOS reports recorded
  `EXC_BAD_ACCESS` in `gleRunVertexSubmitImmediate` while Qt flushed a queued
  backing-store repaint. The resource-tracker semaphore warning after the
  second crash was shutdown fallout from `SIGSEGV`, not its cause.
  **Partial manual result:** The revised retain-and-reuse guard was stable when
  reached through the macOS operating-system close control, but invoking the
  same dismissal from the plugin button still caused a native crash. The plugin
  button and its callback were therefore removed. At that time, the complete
  repeated and fullscreen sequence in steps 9 and 10 had not been run; the
  current rerun above records subsequent verification.
  **Superseded historical result:** macOS 26.5.1 arm64 with napari 0.6.6 and
  PyQt6 6.8.1 passed cache build/reopen/parse, shaped/square switching, and the
  former detached-window close/fullscreen checks without a crash or retained
  window. The napari 0.9 implementation now retains a macOS hide/reuse guard,
  so steps 3, 9, and 10 must be run again.

### UC-005: View Selected Allen Isocortex Layers as a Flatmap Projection or Stack

**Capability**

The user can choose any combination of the six Allen Isocortex layer groups:
`L1`, `L2/3`, `L4`, `L5`, `L6a`, and `L6b`. The chosen nodes can be rendered
as a **Single 2D projection**, which sums their raw node counts by flatmap XY
bin, or as a **2D stack** containing only the checked layers in superficial-to-
deep order. Layer membership comes from each node's Allen `region_id`, not
from numeric flatmap depth or SWC `type`.

All six layers and **2D stack** are selected by default, preserving the original
six-plane behavior. Single-color mode creates one image; Individual and Cluster
color modes create one corresponding image per `file_id` or cluster. The layer
selection also governs **Add Soma** and cache-backed region labels so every
visible layer uses the same coordinate space.

A stack has an **Allen layer** plane axis and an on-canvas caption naming the
current selected layer. A projection is a rank-2 image with only **Flatmap Y**
and **Flatmap X** axes, with no plane slider or plane caption.

The images are binned in index space, so the axis arrows name and orient the
axes without asserting physical units or anatomical direction.

**Prerequisites**

- Load a supported Allen mouse atlas in **Data** > **Atlas**.
- Load a neuron Parquet with Allen `region_id` annotations and valid flatmap
  coordinates. For **Precomputed Parquet + Cache**, use a version-3 Parquet
  produced by UC-003.
- Complete UC-004 and keep a compatible flatmap region cache. Select at least
  one Atlas Regions parent or Custom Regions terminal leaf so the planar label
  overlay can be checked.
- Include neurons with nodes in at least two Allen Isocortex layers. Include an
  agranular cortical area without layer 4 when test data is available.
- Start from a clean napari session with the **Neuron Navigator** plugin open.

**Steps and expected results**

1. **Action:** In the neuron table, select one or more rows. Open **Flatmap**,
   choose **Precomputed Parquet + Cache**, select **Both hemispheres, shaped**,
   choose the compatible cache profile, and set **Render** to **Allen Layer
   Heatmap**.
   **Expected:** **Allen Layer Options** appears with all six layers checked and
   **View** set to **2D stack**. **Y bins** remains available unless cache-
   locked. Numeric depth controls are disabled. Cached labels are available;
   cached surfaces and outlines remain unavailable because they are depth-based.
2. **Action:** Uncheck every layer except `L2/3` and `L5`, set **View** to
   **Single 2D projection**, keep **Heatmap colors** at **Single color**, and
   click **Project to Flatmap**.
   **Expected:** **Isocortex Flatmap Allen Layer Projection** is one rank-2
   node-count image. Every pixel equals the sum of the matching `L2/3` and `L5`
   stack pixels. Only **Flatmap Y** and **Flatmap X** axes appear; there is no
   plane slider or caption. The summary reports the two selected layer counts
   and separately counts nodes excluded because their Allen layer was unchecked.
3. **Action:** In **Regions**, select a cortical Atlas parent or Custom Region
   leaves spanning the chosen layers, then click **Show Region Labels**.
   **Expected:** **Flatmap Region Labels Allen Projection** is a rank-2 label
   image aligned with the heatmap and filtered to `L2/3` and `L5`. At XY
   collisions, greatest summed source-voxel occupancy wins and smaller region
   ID breaks ties. It reads the active cache rather than NRRDs or
   `atlas.annotation`.
4. **Action:** Click **Add Soma**.
   **Expected:** Only somas assigned by `region_id` to `L2/3` or `L5` appear,
   as XY-only points aligned with the projection. A selection with no matching
   soma reports that no soma mapped instead of falling back to numeric depth.
5. **Action:** Change **View** to **2D stack**, select `L1`, `L5`, and `L6b`,
   and project again.
   **Expected:** Changing **View** or the layer checkboxes leaves the existing
   flatmap scene visible and does not crash napari. Clicking **Project to
   Flatmap** safely retires the previous projection, soma, and label layers.
   The new **Isocortex Flatmap Allen Layers** image has exactly three planes in
   the order `L1`, `L5`, `L6b`; unchecked layers do not remain as blank planes.
6. **Action:** Click **Show Region Labels** and **Add Soma**, then move through
   all three planes.
   **Expected:** Heatmap, labels, and somas use the same compact plane indices.
   The canvas reads `Allen layer: L1  (plane 1 of 3)` through
   `Allen layer: L6b  (plane 3 of 3)` and each plane contains only nodes and
   regions belonging to its named Allen layer.
7. **Action:** Compare the summary and a recomputed CSV with independent
   `region_id` counts for the selected neurons.
   **Expected:** Rendered and per-selected-layer counts agree. Export retains
   canonical `allen_layer_index`/`allen_layer_label` and adds
   `allen_layer_selected` plus compact `allen_layer_render_index`. Flatmap-
   invalid, non-laminar, and valid but unchecked-layer nodes remain exported
   with `render_valid == false` and are reported separately.
8. **Action:** Use **Select All**, project the default six-plane stack, then
   repeat both views with **Both hemispheres, square**, **All table rows**,
   **Individual neurons**, and **Cluster**.
   **Expected:** Select All plus stack reproduces the original six-plane
   behavior. Shaped and square views use their recorded rectangular grids.
   Individual grouping remains by unique `file_id`, even when `neuron_id`
   repeats across subjects; Cluster uses the current assignment colors.
9. **Action:** Choose **Recompute from NRRDs**, select matching lookup files,
   and project the same layer subsets in both views.
   **Expected:** Materialized output matches the precomputed node-count and
   selection semantics. CSV export is available. Cache-backed labels, surfaces,
   and outlines are unavailable in this explicit fallback mode.
10. **Action:** Clear every Allen layer.
    **Expected:** **Project to Flatmap**, **Add Soma**, and **Show Region
    Labels** are disabled and the status reads **Select at least one Allen
    layer.** Selecting any layer enables the otherwise valid actions again.
11. **Action:** Switch **Render** to **3D Heatmap**, project, then switch to
    **3D Points**.
    **Expected:** Allen options hide, numeric-depth controls and compatible
    cached actions return, and no Allen layer filter affects the depth renders.
12. **Action:** Retry without a loaded atlas, with a Parquet missing
    `region_id`, with no flatmap-valid nodes in the selected Allen layers, and
    with selected regions that are either outside the chosen layers or absent
    from the active cache.
    **Expected:** Each attempt reports a corrective message, retains an already
    valid render when appropriate, and leaves no blank window or stale overlay.

**Manual verification**

- Status: Not run
- Last verified: Never
- Notes: Selectable layers and the projection/stack choice were added on
  2026-09-04. Automated tests cover data parity, rank, metadata, compact plane
  indices, labels, somas, rectangular grids, preserving the live GPU layer
  during checkbox events, and deferred retirement on re-projection. The
  controls and visual alignment have not yet been exercised in napari.

### UC-006: Inspect and Query Custom Isocortex Layer Regions

**Capability**

Select custom cortical regions for anatomical display in Reference and use
their exact numeric IDs independently in Query. Each completed query saves a set.

**Prerequisites**

- Create a project; load `isocortex_total_right_brainglobe_flatmap.parquet`
  and matching `allen_mouse_25um` v1.2. Record their paths and identities.
- Record two terminal custom IDs and independently expected source memberships.
- For flatmap overlays, prepare the compatible cache from UC-004.

**Steps and expected results**

1. **Action:** Open **Reference → Reference Region Selection**, choose **Custom
   Regions**, and search by name/acronym. Expand one cortical layer.
   **Expected:** Matching leaves and their ancestors remain visible. Terminal
   selections retain original numeric atlas IDs rather than synthetic unions.
2. **Action:** Select two leaves and enable Reference segmentation or meshes.
   **Expected:** Segmentation uses those terminal IDs; meshes show directly
   selected top-level parents. Query editing does not change the selection.
3. **Action:** In **Query**, **Add rule → Atlas region**, click
   **Use Reference Selection**, and choose **Soma** node types and **Parquet
   superset** scope. Fill **New set name (required)** and click **Run Query /
   Create Set — Keep Current Annotations**. Use a fresh name for later runs.
   **Expected:** Exact custom IDs are captured without descendant expansion.
   A new saved set contains the independently expected distinct file IDs.
4. **Action:** Edit using **Choose Regions… → Custom Regions**, then run with
   **Selected set** scope. Reopen the picker, change selections, and click
   **Cancel**. Try zero matches and **Cancel Query**.
   **Expected:** The picker opens on **Custom Regions** with the rule's exact
   terminal IDs selected. Cancelling the picker preserves the rule. Each query
   success, including zero matches, saves a child. Its parent remains available.
   Query cancellation changes no sets or annotations.
5. **Action:** Use **Show Regions in Reference**, save/reopen, then switch
   between two installed atlases and return to the original atlas.
   **Expected:** Only explicit copying changes Reference. Per-atlas selections
   and descendant options are restored independently of query drafts.
6. **Action:** Try an unavailable custom hierarchy or a source without numeric
   region annotations.
   **Expected:** Actionable feedback preserves existing sets and Data selection.

**Manual verification**

- Status: Not run
- Last verified: Never for the revised workflow
- Updated: 2026-12-17
- Notes: Automated membership/Qt checks do not establish overlay alignment.

### UC-007: Refine and Save Multiple Cluster Assignments

**Capability**

Retain independently named clustering results for the same neurons. Queries
refer to a particular run by stable identity, while the active assignment
controls colors, flatmap grouping, and Analysis heatmaps. Creating or activating
another run preserves the existing Data query. Columns are chosen individually.

**Prerequisites**

- Load `isocortex_total_right_brainglobe_flatmap.parquet` and a compatible atlas.
  Create a saved cohort through Query and record its set ID/revision, source path, and atlas name/resolution.
- Choose a repeatable cohort of at least six distinct `file_id` values with
  valid somas, including at least two neurons for each intended refinement.
- For flatmap checks, use version-3 bilateral flatmap/depth coordinates.
- Record existing assignment names and choose unused names for these runs.

**Steps and expected results**

1. **Action:** In **Analysis → Clustering**, choose **Soma Location**,
   **CCFv3 Coordinates**, **Input neurons: All Set Members**, and at least two
   requested clusters. Leave **Clustering name** empty, then enter spaces.
   **Expected:** **Run Clustering** remains disabled for blank input and no
   computation starts. Existing assignments remain unchanged.
2. **Action:** Enter `Soma comparison` in **Clustering name** and click
   **Run Clustering**. Try using the same name for another run.
   **Expected:** The completed run creates a column named **Soma comparison**.
   Its submitted name is retained in assignment provenance and exports. A
   duplicate name is rejected before another computation starts.
3. **Action:** In **Data**, click **Add rule**, choose **Field: Cluster**, select
   **Soma comparison** as the source and **Is one of** as the condition. Open
   **Values**, check **All clusters**, then uncheck it.
   **Expected:** Every assigned cluster can be selected together. Unchecking
   All clusters leaves every assigned value unchecked and displays zero
   matches. It does not silently restore all neurons. **Unclustered** remains
   independently selectable. **All neurons** removes that cluster condition.
4. **Action:** Select one cluster's value and select all displayed rows with
   Ctrl+A or Cmd+A. Return to Analysis, choose **Voxel Correlation** and
   **Input neurons: Selected Rows**, enter `Voxel refinement`, and run.
   **Expected:** Only the selected `file_id` values enter the refinement. The assignment records the input set/revision and exact included IDs. With a preview and All Set Members scope, explicitly choose the full parent or commit displayed matches as a child first.
   **Voxel refinement** is a new, initially visible sparse column. The parent
   assignment, its selected cohort, and run parameters remain recorded. The
   Data query still refers to **Soma comparison**.
5. **Action:** Switch **Cluster assignment** between the two runs. Rename the
   soma assignment with **Rename...**.
   **Expected:** Active colors and Analysis/flatmap controls follow the active
   run. The query retains its original source identity and membership after
   switching or renaming, even when both runs contain the same cluster numbers.
6. **Action:** Open **Columns** and independently toggle both named clustering
   columns, Tags, Notes, and neuron name. Deselect every column, then restore a
   useful selection.
   **Expected:** The dropdown stays open across checkbox changes. Hidden
   columns remain queryable. Hiding every column shows a Choose columns message
   while preserving matching counts, selection, and the cohort.
7. **Action:** Click **Save Project**. Use **Open Project...** in a
   fresh session and inspect the query, columns, tags, and assignments.
   **Expected:** The full saved cohort, named sparse assignments, source IDs,
   active query, and column choices return. Runtime matrices are not required
   for membership; matrix-dependent actions may require rerunning analysis.
8. **Action:** Delete a run referenced by a query, cancelling once first.
   **Expected:** Cancellation changes nothing. Confirmed deletion removes the
   assignment and its column but no neurons. The query remains visibly invalid
   until its missing reference is repaired or removed. Saving does not erase it.
9. **Action:** Repeat named Soma Location and Voxel Correlation runs in
   **Flat map + Depth**, and enter a name for every repeat. Cancel one oversized
   run at its existing **Large Clustering Run** confirmation.
   **Expected:** Name validation and request capture apply in both coordinate
   spaces. Cancelled/failed runs create no assignment and release their name.
   The existing node-count confirmation, numerical parameters, and clustering
   algorithms retain their behavior.

**Manual verification**

- Status: Not run
- Last verified: Never for the revised workflow
- Updated: 2026-12-16
- Notes: Automated query, column, naming, sparse-assignment, and persistence
  checks do not establish that this complete workflow passed in napari.

### UC-008: Create Combined, Individual, and Enhanced Neuron Heatmaps

**Capability**

The user can turn selected rows in the Data-tab neuron table into either one
combined node-count heatmap or one color-matched heatmap per neuron. Individual
layers preserve the selected cohort captured when the run starts and make it
possible to compare neuron occupancy independently. A monochrome cohort is
automatically assigned distinct palette colors so its rendered neurons, table
swatches, and heatmaps remain visually associated. One or more heatmaps can be
selected in **Tools** and given the minimum supported gamma to make faint,
fine projections easier to see without changing the underlying voxel data.
For comparisons across clustering runs, the user can also create one heatmap
per cluster of the active assignment from either Data or Analysis. The names
identify the run and cluster even when different runs use the same numbers.

**Prerequisites**

- Have an Allen mouse atlas available locally and a neuron Parquet containing
  at least four neurons with morphology nodes inside the atlas bounds.
- Know three neurons to use as the heatmap cohort and retain a fourth neuron as
  a non-selected color control.
- To exercise the memory warning, use an atlas resolution and selected-neuron
  count whose displayed estimate exceeds 1 GiB.
- Start from a clean napari session with the **Neuron Navigator** plugin open.
- For steps 11–15 use a private project with two named assignments as in
  UC-007. Use at least two clusters per assignment, including cluster 1 in
  both. Record each assignment's name, cluster colors and member `file_id`
  values. Include a neuron outside the second assignment and a region
  containing nodes from both runs. Use a cohort large enough to observe
  progress. Record the atlas, resolution and source Parquet.

**Steps and expected results**

1. **Action:** Open **Data** > **Selected Neurons**, click **Add Heatmap**, and
   inspect its menu before loading a neuron Parquet.
   **Expected:** The menu offers **Single Heatmap**, **Individual Heatmaps**
   and **All Cluster Heatmaps**. Each action asks for a neuron Parquet in
   Data and creates no layer.
2. **Action:** Load the test neuron Parquet, add its four neurons to **Selected
   Neurons**, leave the atlas unloaded, select three rows, and choose **Add
   Heatmap** > **Single Heatmap**, then **All Cluster Heatmaps**. Clear
   the table selection, load the atlas and repeat both actions before
   creating a cluster assignment.
   **Expected:** Without an atlas, the first attempt reports **Load an atlas
   before creating a neuron heatmap**. With no selected rows, **Single Heatmap**
   reports **Select at least one neuron row to create a heatmap**. Neither
   attempt creates a layer. The cluster action reports the missing atlas
   and then asks for clustering or an assignment. No worker starts.
3. **Action:** Give the three cohort neurons visibly different colors with
   their color swatches, select their rows, and choose **Add Heatmap** >
   **Single Heatmap**.
   **Expected:** One Greek-named image layer such as **alpha Heatmap** is added
   with the `hot` colormap. Its node counts combine all three selected neurons.
   Each cohort row lists that layer in the **Heatmap** column, the fourth row
   does not, and choosing the layer under **Manual Heatmap** shows only its
   three source rows.
4. **Action:** Keep the same distinctly colored rows selected and choose **Add
   Heatmap** > **Individual Heatmaps**. Change the table selection while the
   sequential progress messages are visible.
   **Expected:** **Add Heatmap** is disabled for the full queue. Three new
   Greek-named layers are added in deterministic order, one for each originally
   selected neuron, regardless of the later selection change. Each layer uses
   a transparent-to-neuron-color colormap, contains only that neuron's counts,
   initially sets its upper contrast limit to 20% of its maximum node count,
   and appears only on that neuron's **Heatmap** cell and **Manual Heatmap**
   filter result. Lower-density structures are more visible than with the full
   contrast range, and the limit remains editable in napari. The existing
   neuron colors do not change.
5. **Action:** Select the same three cohort rows, set all three color swatches
   to the same RGB color, record the fourth neuron's color, and choose **Add
   Heatmap** > **Individual Heatmaps** again.
   **Expected:** The three selected neurons receive distinct palette colors in
   stable neuron-ID order, and rendered versions of those neurons update to the
   same colors. The fourth neuron's color is unchanged. Each newly created
   heatmap matches its source neuron's new color.
6. **Action:** Set one cohort neuron back to the same color as another while
   leaving the third different, then create individual heatmaps for all three.
   Repeat with only one selected neuron.
   **Expected:** A partially duplicated but non-monochrome cohort keeps its
   existing colors, including the duplicate. A one-neuron request creates one
   individual layer without recoloring that neuron.
7. **Action:** Select enough neurons for the projected individual heatmap data
   to exceed 1 GiB and choose **Add Heatmap** > **Individual Heatmaps**. Leave
   **Cancel** selected in **Large Individual Heatmap Request** and confirm.
   **Expected:** The warning shows the selected layer count and estimated GiB
   before rendering overhead. Cancelling starts no worker, adds no layers, and
   changes no neuron colors.
8. **Action:** Delete or rename one of the individual heatmap layers, then use
   the table's **Heatmap** column and **Manual Heatmap** selector.
   **Expected:** Layer membership and names stay synchronized. Deleting a layer
   removes its membership; renaming it updates the affected row and selector
   without changing the recorded source neuron.
9. **Action:** Open **Tools** > **Heatmap Sources**. With no source highlighted,
   inspect **Enhance Fine Projections** and **Reset Gamma**. Select one heatmap
   and click **Enhance Fine Projections**.
   **Expected:** Both buttons are disabled with no selection and enabled when a
   heatmap is selected. The selected layer's gamma becomes `0.20`, faint
   low-intensity projections brighten, other heatmaps do not change, and the
   status reports the number of layers updated. The heatmap voxel data and
   contrast limits are unchanged.
10. **Action:** Use Ctrl-click (Windows/Linux) or Command-click (macOS) to
    select multiple entries under **Heatmap Sources**, then click **Enhance Fine
    Projections**. Leave at least one heatmap unselected as a control. Click
    **Reset Gamma** with the same entries selected.
    **Expected:** Enhancement applies gamma `0.20` to every selected heatmap and
    does not affect the unselected control. Reset restores gamma `1.00` on every
    selected heatmap. If the project is saved and reopened, each saved
    heatmap's current gamma is restored.
11. **Action:** Activate the first **Cluster assignment** in Data. In
    **Analysis → Node Count Heatmap**, choose **Cluster 1**, set **Depth bin
    factor** to 1 and click **Build Heatmap Volume**. Repeat after selecting
    a represented region in **Select Heatmap Region**.
    **Expected:** For a run named `Soma comparison` the new layers are
    `Soma comparison 1` and `Soma comparison 1 (2)`. Both remain visible
    in the layer list. The second respects the region filter. Earlier
    heatmaps remain intact.
12. **Action:** Click **Clear Selection** in **Select Heatmap Region**.
    Set **Cluster filter** to **All neurons** and click **Add All Cluster
    Heatmaps**. Scroll down in Analysis during the build.
    **Expected:** **Progress** stays at the top. One new heatmap appears
    per assigned cluster, using its color and number. No population or
    unassigned heatmap appears. Only name collisions get numbered suffixes.
13. **Action:** Activate the second assignment. Select just one row in Data,
    choose **Add Heatmap → All Cluster Heatmaps** and try the action again
    while it runs. Switch back to the first assignment during this batch.
    Then repeat the second assignment's batch with no rows selected.
    **Expected:** Data points to **Analysis → Progress** and reports a busy
    Analysis operation on the second attempt. Each completed batch uses
    the second assignment's original name, membership, filters and colors
    for every cluster, independent of selection. Previous layers remain.
14. **Action:** In **Tools → Heatmap Sources** select two native-grid
    cluster heatmaps. Open **Blur Generation**, choose **Separate heatmaps**
    and click **Create Blurred Heatmap**. Reselect the same sources and
    repeat with **Merged heatmap**.
    **Expected:** The first action creates two blurred heatmaps. The second
    creates one from the sum. The two sources remain unchanged.
15. **Action:** Set **Depth bin factor** to 2, run another cluster batch,
    rename a new layer and reorder the slicing axis in napari. After the
    rebuild, use **Save Project** and **Open Project...** in a fresh session.
    Run **All Cluster Heatmaps** again.
    **Expected:** The latest batch re-bins along the new axis without
    duplicating layers or replacing earlier copies. Saved names, including
    the custom name, survive reopening. The restored assignment can build
    heatmaps without rerunning clustering.

**Manual verification**

- Status: Partially run
- Last verified: 2026-12-21 (#191 checks only)
- Updated: 2026-12-21
- Notes: The maintainer confirmed that all recommended #191 checks passed in
  napari. These covered named assignments, cluster membership and colors,
  individual and batch creation from Analysis, batch creation from Data,
  preservation of earlier heatmaps, progress while scrolling, axis reordering,
  both blur modes and project reopening. The older selected-neuron checks in
  steps 1–10 remain **Not run**.

### UC-009: Start, Automatically Save, and Reopen a Project

**Capability**

Start with saved defaults or choose a dedicated project folder manually. Temporary
projects let users open a Parquet immediately and choose where to keep their
work later. Save recipes,
tags/notes, clustering assignments and set revisions as work proceeds, while
keeping the source Parquet external. App-created layers and their display settings
save automatically. Native Data heatmaps retain instructions for rebuilding from
the original source; other app-created layers retain their array data. Explicit
checkpoints also retain region appearance, flatmap-cache references and comparison
settings.

**Prerequisites**

- A neuron Parquet containing at least two neurons; record its full path.
- An empty writable project folder and a second empty folder for a copy.
- For Quick Start, use a separate disposable root, an empty permanent destination
  and a version-3 neuron Parquet with a matching cached Allen atlas, regional
  profile and flatmap region cache from UC-004. Move a copy of the matching
  profile outside the Parquet folder. Record existing preferences to restore
  after the test. Use disposable projects for cleanup tests.
- For the layer restoration check, a compatible atlas and an app-created heatmap
  or mask with recognizable data and display settings. Record at least two
  distinct `file_id` values, preferably sharing a displayed `neuron_id`.

**Steps and expected results**

1. **Action:** With **Temporary project root** blank, start the plugin and
   cancel **New Project...**.
   **Expected:** **Load Parquet**, Data editing and clustering remain disabled.
2. **Action:** Choose **New Project...** and the empty folder. Also test an
   unrelated nonempty folder and an unwritable destination.
   **Expected:** Only a writable dedicated destination starts a project. Its path
   and save status are visible. Existing unrelated files are preserved.
3. **Action:** Use **Project → Load Parquet**, create a set through Query, edit a tag and
   note, and create a named clustering. Open **View Provenance**.
   **Expected:** The source reference, exact region query and subsequent operations
   appear in order. The **Set Lineage** tab shows population branches and dependencies without a Parquet scan. Completed changes report **Saved** without a separate save
   action. The project folder contains no copied neuron Parquet.
4. **Action:** Select two neurons and use **Add Heatmap → Single Heatmap**.
   Create **Individual Heatmaps** as well. Rename one layer, change its opacity,
   and hide another. Wait for **Saved**, then reopen the folder in a fresh viewer
   using **Open Project...**, without first clicking **Save Project**. Also test
   an app-generated mask and an explicit **Save Project** checkpoint.
   **Expected:** Source verification precedes restoration. Table, assignments,
   annotations, actual heatmap/mask layers and display settings return. The
   **Heatmap** column names real layers with the original per-file membership;
   reopening again adds no duplicate layers. Removing a layer and waiting for
   **Saved** keeps it removed after reopening. No overwrite dialog is needed.
   If the recorded atlas is unavailable, the project opens with a visible layer
   recovery message; load the original atlas and click **Rebuild Layers**.
   Older project formats are rejected explicitly; this is a breaking change.
5. **Action:** Use **Save Project As...** and the second empty folder.
   **Expected:** A project copy is created with its external source reference.
   The original project remains active. Nonempty copy destinations are rejected.
6. **Action:** Move the source Parquet and reopen the project. At the prompt
   for the original source, try a different file first. Reopen and select the
   moved original. Move it again with the project open and choose the new
   path with **Load Parquet**. Finally load a different database.
   **Expected:** The recovery prompt rejects different contents. Reconnecting
   the original preserves the active set and history. Loading a different
   database through **Load Parquet** creates a separate source record. The
   project shows the current filename and statistics. The original Parquet
   remains unchanged and all project records stay in the project folder.
7. **Action:** Interrupt a running computation, then reopen the project. Separately
   make the project folder unavailable while saving, then restore it and click
   **Retry Saving**.
   **Expected:** Interrupted operations are reported and are not completed results.
   Save failures block edits; retry restores saving and publishes recoverable work.
   Opening the same project in a second writer is rejected.

**Quick Start and temporary storage**

1. In a fresh session, choose **Data → Project → Settings...**. Set
   **Temporary project root** to the disposable root, **Projects to keep**
   to 1 and **Total temporary storage** to 10240 MiB. Leave the Parquet blank.
   Choose **Cancel**, reopen settings to verify nothing changed, then repeat
   and choose **Save**. Cancel **Project → Load Parquet**.
   **Expected:** Loading is enabled without a project. Cancelling the file
   picker leaves the root empty.
2. Use **Load Parquet** to select the Parquet. Create a saved set, then choose
   **Save Project As...** and the empty permanent destination. Add a tag.
   **Expected:** A new temporary folder appears after verification. Saving
   switches the displayed folder and autosaves to the permanent copy. Reopen
   that copy to confirm the set and tag. The source stays external.
3. In **Settings...**, choose the matching **Default Allen atlas**, **Default
   neuron Parquet**, external **Regional profile** and **Flatmap cache** folder.
   Check **Open the default Parquet on startup** and save. Restart the plugin.
   **Expected:** Saving leaves the open project in place and disables
   **Quick Start**. Restarting verifies the default source and starts a fresh
   temporary project without a folder or file picker. **Quick Start** stays
   disabled and **Load Parquet** remains available. Choose **Cancel** in the
   cleanup prompt to keep the first temporary project. The cached atlas loads.
   The Flatmap tab offers a compatible
   cache profile. A regional query, report and clustering work using the
   external profile. A different database uses its own neighboring profile.
4. Clear **Open the default Parquet on startup** in **Settings...** and save.
   Verify **Quick Start** becomes available immediately without changing the
   open project. Click **Quick Start** and approve removal of only the listed disposable
   folders. Repeat with **Projects to keep** set to 5 and **Total temporary
   storage** at 1 MiB after saving a mask larger than 1 MiB on disk.
   **Expected:** Cancelling keeps every folder. Each limit independently
   triggers review of older closed projects on the next temporary start.
   The active project, permanent copy, database, profile and cache remain.
5. Restart with automatic startup still disabled. Click **Quick Start** and cancel
   verification on a large file. Then try a missing default file and a cache
   folder without a manifest in **Settings...**.
   **Expected:** Startup waits for the user. Cancelling creates no project.
   Invalid paths show an error and leave saved preferences intact. Restore
   the previous preferences at the end of the test.

**Manual verification**

- Status: Not run
- Last verified: Never for the revised workflow
- Updated: 2026-12-21
- A scripted napari check on 2026-12-21 started a temporary project with
  `isocortex_total_right_brainglobe_flatmap.parquet` (18,621 files), the
  cached 25 µm Allen atlas, a matching regional profile and the local flatmap
  cache. **Save Project As...** switched autosaving to a permanent folder
  without copying the database. The complete manual workflow remains untested.
- Notes: Automated tests exercise startup, storage, recovery and recall, including
  actual layer rebuilding, automatic saving, display settings, removal, missing
  atlas recovery, legacy table-only recovery and duplicate displayed neuron IDs.
  A scripted visible desktop check on 2026-12-03 created one combined and two
  individual heatmaps, reopened in a fresh viewer without a manual checkpoint,
  and verified identical voxel data, names, colors, visibility, opacity and
  per-file memberships. Dark/light controls were inspected. Local evidence:
  `/private/tmp/project-layer-rebuild-desktop/`. The full automated suite passed
  with 1,826 passed and 9 skipped. This
  complete manual workflow has not been exercised in napari.

### UC-010: Identify Axon Termini and Prune Neurons Lacking Them

**Capability**

The user can locate the tips of traced neurites. A terminus is a node no other
node claims as its parent, so restricting termini to axon-typed nodes yields the
tips of everything the source file typed as axon.

> **Caution: axon-typed does not mean axon.** Visual inspection on 2026-08-05
> found neurons in `isocortex_total_right_brainglobe_flatmap.parquet` whose
> **dendritic** projections are typed `2` (axon). Those dendrite tips are
> therefore reported as axon termini. This is a defect in the source SWC
> annotations, not in the detection: a reported node genuinely has no children,
> but the `type` on it cannot be trusted to identify the compartment. Treat every
> count below as **axon-typed** termini — an upper bound on true axon termini,
> contaminated by an unknown number of dendrite tips. The extent has not been
> quantified. Verify visually before drawing a biological conclusion from these
> points, and do not assume node types partition a neuron into clean axon and
> dendrite subtrees.

The other risk the node-type restriction carries is coverage. Reconstructions
whose neurites are all typed `Undefined` contain no axon-typed nodes, so they
contribute nothing. The plugin therefore always reports how many neurons were
skipped instead of quietly returning a partial answer.

Because those skipped neurons are exactly the ones worth excluding from a
clustering run, the section doubles as a data-quality gate on the neuron table:
after a run it can select either the neurons that produced termini or the ones
that did not, so the unwanted group can be removed with **Remove Selected From
Table** before clustering.

Two rules keep the count correct, and both follow from the childless test needing
to see the whole tree: the node-type restriction narrows only which termini are
reported, and any region restriction is applied after detection. Filtering nodes
away before the test would leave their parents looking childless.

**Prerequisites**

- A neuron Parquet with `file_id`, `node_id`, `parent_id`, `type`, `x`, `y`, and
  `z` columns loaded through **Data → Project → Load Parquet**.
- No atlas is required; terminus detection is pure topology.
- For the reference numbers below, use
  `isocortex_total_right_brainglobe_flatmap.parquet` (18,621 neurons,
  728,703,227 nodes). Useful individual neurons in that file:
  - `17099_002_reg.swc` — axon labelled, 295 axon termini, no dendrite nodes.
  - `192309_031_reg.swc` — axon and dendrite labelled, 91 axon termini and 89
    dendrite termini.
  - `212064_001.swc` — every neurite typed `Undefined`, so 0 axon termini.

**Steps and expected results**

1. **Action:** Open the **Data** tab, scroll below **Selected Neurons**, and
   expand **Termini**.
   **Expected:** The section explains that it finds childless nodes of the
   selected types, that neurons typed entirely `Undefined` are reported as
   skipped, and how to use the selection to prune the table. **Neurons:**
   defaults to **Current Table**, **Node types:** shows **Axon**, and **Point
   size:** shows `20.0`. **Find Termini** is enabled once a Parquet is loaded,
   with or without an atlas. **Select in Table** is disabled until a run
   finishes.
2. **Action:** Add `17099_002_reg.swc` to **Selected Neurons**, set **Neurons:**
   to **Selected Rows**, and click **Find Termini**.
   **Expected:** Progress is shown, then a **Termini (Axon)** points layer
   appears. The coverage line reads **295 termini (Axon) in 1 of 1 neurons** with
   no skipped-neuron clause, and **Copy Skipped Neuron IDs** stays disabled.
3. **Action:** Hide every layer except the neuron trace and the new points layer,
   then inspect the arbor in 3D.
   **Expected:** Points sit at the visible free ends of the axon branches, not
   mid-branch and not at branch points. The soma carries no point.
4. **Action:** Select `192309_031_reg.swc` alone and click **Find Termini** with
   **Node types:** still **Axon**.
   **Expected:** The coverage line reads **91 termini (Axon) in 1 of 1 neurons**,
   and it also reports that **89 childless nodes of other types** were not
   counted. Points land on the far-reaching axon branches, none on the compact
   arbor next to the soma.
5. **Action:** Change **Node types:** to **Basal dendrite** only and click **Find
   Termini** again.
   **Expected:** A **Termini (Basal dendrite)** layer replaces nothing — it is a
   separate layer — and reports **89 termini (Basal dendrite) in 1 of 1
   neurons**. For this particular neuron its points form a compact cluster close
   to the soma, distinct from the axon-typed termini of the previous step. Note
   that this separation is a property of how *this* file was annotated, not a
   guarantee: see the caution above and step 6.
6. **Action:** Repeat steps 2-4 on several other neurons, hiding all layers
   except the neuron trace and the **Termini (Axon)** points, and look
   specifically for axon-typed points sitting on short, soma-proximal,
   dendrite-shaped arbors rather than on long-range projections.
   **Expected:** At least some neurons show axon-typed termini on plainly
   dendritic branches. This is the annotation defect described in the caution
   above, not a detection error — the plugin faithfully reports the tips of
   whatever the file typed as axon. Record which neurons show it; the extent
   across the file has not been measured.
7. **Action:** Select `212064_001.swc` alone, set **Node types:** back to
   **Axon**, and click **Find Termini**.
   **Expected:** No points layer is added, and the coverage line still appears,
   reading **0 termini (Axon) in 0 of 1 neurons — 1 neurons skipped (no nodes of
   the selected types)** along with the count of childless nodes not counted.
   **Copy Skipped Neuron IDs** becomes enabled.
8. **Action:** Click **Copy Skipped Neuron IDs** and paste into a text editor.
   **Expected:** The status line reports how many IDs were copied, and the
   clipboard holds `212064_001.swc`.
9. **Action:** Set **Neurons:** to **Whole Parquet**, keep **Node types:** as
   **Axon**, and click **Find Termini**.
   **Expected:** Progress advances in neuron batches, reporting
   **Scanning neurons for termini (N/18,621)**, and napari stays responsive
   throughout. The run takes roughly 70 seconds on a workstation with the file on
   local disk. The coverage line then reads **3,207,618 termini (Axon) in 13,750
   of 18,621 neurons — 4,871 neurons skipped (no nodes of the selected types);
   1,521,610 childless nodes of other types not counted**. Because more than 200
   neurons were skipped, the line also states that only the first 200 skipped
   neuron IDs are listed. Memory use stays bounded: detection runs a batch of
   neurons at a time rather than the whole file in one query.
10. **Action:** Set **Neurons:** to **Selected Rows** with no table rows selected
    and click **Find Termini**.
    **Expected:** No worker starts and no layer is added. The status line reports
    that no table rows are selected and suggests switching to **Whole Parquet** or
    populating the table.
11. **Action:** Select the **Termini (Axon)** layer and inspect its metadata (for
    example through the napari console).
    **Expected:** `file_ids_per_point`, `node_ids`, and `point_types` are present
    and the same length as the point data, so each point traces back to its
    source node. `coverage_summary` and `skipped_file_ids` are also recorded.
12. **Action:** Populate **Selected Neurons** with a mix of neurons including
    `17099_002_reg.swc` and `212064_001.swc`, leave **Neurons:** on **Current
    Table** and **Node types:** on **Axon**, then click **Find Termini**.
    **Expected:** The coverage line reports one skipped neuron, and **Select in
    Table** becomes enabled.
13. **Action:** Set the selection dropdown to **Neurons lacking termini** and
    click **Select in Table**.
    **Expected:** Only `212064_001.swc` is selected in the table, and the status
    line reads **Selected 1 of N table neurons lacking termini.**
14. **Action:** Set the dropdown to **Neurons with termini** and click **Select
    in Table** again, without re-running detection.
    **Expected:** The complement is selected — every table neuron except
    `212064_001.swc` — and the status line reports that count. The dropdown
    switches groups without another detection run.
15. **Action:** Switch back to **Neurons lacking termini**, click **Select in
    Table**, then click **Remove Selected From Table** in **Selected Neurons**.
    **Expected:** `212064_001.swc` leaves the table, the table summary updates,
    and a new saved child set records the exact removal. Its parent remains available. Clustering from **Analysis** with **All Set Members** uses the child membership and excludes it.
16. **Action:** With the table still populated, set **Neurons:** to **Selected
    Rows**, select only a subset of rows, click **Find Termini**, then use
    **Select in Table** on either group.
    **Expected:** Only rows inside the analyzed subset are considered, and the
    status line additionally reports how many table rows were outside the
    analyzed scope, suggesting a re-run to cover them. Rows the run never
    examined are never selected on a guess.
17. **Action:** Select a saved zero-match Query result, leave **Neurons:** on **Current Table**,
    and click **Find Termini**.
    **Expected:** No worker starts and no layer is added. The status line reports
    that the current table is empty and suggests switching to **Whole Parquet**
    or populating the table.

**Manual verification**

- Status: Partially run
- Last verified: 2026-08-05
- Notes: **Step 6 found the annotation defect.** Visual inspection in napari
  confirmed that some neurons in
  `isocortex_total_right_brainglobe_flatmap.parquet` have dendritic projections
  typed `2` (axon), so their dendrite tips are reported as axon termini. The
  detection itself is behaving correctly — the source SWC types are wrong. The
  number of affected neurons was not counted; quantifying it is open work.
  Because of this, every "axon termini" count in this use case is really a count
  of **axon-typed** termini.
  The counts in steps 2, 4, 5, 7, and 9 were confirmed against that same file by
  running the detection functions over all 728,703,227 rows, but those UI steps
  have not been exercised. Steps 1 and 12-17 cover the move to the **Data** tab
  and the table-selection dropdown and have not been exercised in napari either.

### UC-011: View a Depth-Free 2D Flatmap and Per-Neuron Vector Traces

**Capability**

The user can view selected neuron morphology on a plain flatmap with no depth
axis at all, either as one 2D node-count image (**2D Heatmap**) or as per-neuron
line traces (**2D Vector**). This is for collaborators who want the flatmap
footprint of an arbor without cortical-depth structure.

Collapsing removes the depth *axis*, not any node: **Exclude depth -1 nodes**
still decides whether depth `-1` nodes render, so a **2D Heatmap** is exactly the
matching **3D Heatmap** summed over its planes and reports the same node counts.
The dedicated flatmap canvas uses 2D with only **Flatmap Y** / **Flatmap X**
axes, no plane slider, and no plane caption.

**2D Vector** draws one line per parent-child edge on the same pixel grid the
**2D Heatmap** uses, colored per neuron from the table. It is a per-node render
limited to 250,000 segments; above that it refuses rather than drawing an
incomplete subset of neurons.

**Add Soma** places somas in whichever coordinate space the current **Render**
mode uses, so soma points land on the visible render in all five modes.

The collapsed **Heatmap Appearance** section lists rendered flatmap heatmap
layers from the dedicated flatmap viewer. It can apply the minimum supported
gamma to one or several selected 3D, 2D, or Allen-layer heatmaps so faint
projections remain visible without changing their node-count data.

**Prerequisites**

- Load a neuron Parquet with valid flatmap coordinates. For **Precomputed
  Parquet + Cache**, use a version-3 Parquet produced by UC-003.
- Include neurons whose nodes span a range of cortical depths, so collapsing is
  visibly different from a single depth plane.
- To check the over-limit behavior, have a table large enough that all selected
  neurons together exceed 250,000 rendered nodes.
- Start from a clean napari session with the **Neuron Navigator** plugin open.

**Steps and expected results**

1. **Action:** Select a few neuron rows, open **Flatmap**, choose **Precomputed
   Parquet + Cache** and **Both hemispheres, shaped**, set **Render** to **2D
   Heatmap**, and click **Project to Flatmap**.
   **Expected:** **Neuron Navigator Flatmap** shows one image named **Isocortex Flatmap
   2D Heatmap** in 2D. There is no plane slider and no plane caption in the
   upper-left corner. Labelled **Flatmap X** / **Flatmap Y** axis arrows are
   drawn at the image origin. The summary panel ends with `Depth: collapsed into
   one flatmap plane`.
2. **Action:** Inspect the control row.
   **Expected:** **Y bins** is available unless locked by the cache profile.
   **Depth bin** is disabled because there are no depth bins to size, while
   **Exclude depth -1 nodes** stays enabled. **Show Region Labels**, cached
   surfaces, and outlines are all disabled because their geometry is depth-based.
3. **Action:** Note the rendered-node count, switch **Render** to **3D Heatmap**,
   click **Project to Flatmap**, and compare.
   **Expected:** The rendered-node and flatmap-valid counts match the 2D render
   exactly for the same **Exclude depth -1 nodes** setting. The depth-binned
   stack has a plane slider captioned **Depth bin**.
4. **Action:** Switch back to **2D Heatmap**, toggle **Exclude depth -1 nodes**,
   and project again.
   **Expected:** The rendered-node count changes by the number of depth `-1`
   nodes, confirming the checkbox still governs a depth-free render.
5. **Action:** Set **Heatmap colors** to **Individual neurons** and project.
   **Expected:** One tinted 2D image per neuron appears, each named `Isocortex
   Flatmap 2D Heatmap: <file id>`, and the images overlay additively.
6. **Action:** With a small selection, set **Render** to **2D Vector** and click
   **Project to Flatmap**.
   **Expected:** A layer named **Isocortex Flatmap 2D Vectors** draws each
   neuron's arbor as connected lines in its table color. **Heatmap colors** is
   disabled. The summary reports the rendered segment count.
7. **Action:** Re-project **2D Heatmap** so both layers are present, then zoom in
   on a soma and on a distal arbor tip.
   **Expected:** The vector lines sit **on** the lit heatmap pixels with no
   visible half-pixel offset in either direction. This is the check automated
   tests cannot make.
8. **Action:** Select every neuron in the table and project in **2D Vector**.
   **Expected:** The projection is refused with a message naming the segment
   count and the 250,000 limit and suggesting 2D Heatmap. No vector layer is
   added, the existing flatmap remains usable (or no window opens on a first
   failure), and both viewers stay responsive.
9. **Action:** In each of the five **Render** modes in turn — **3D Heatmap**, **3D
   Points**, **2D Heatmap**, **2D Vector**, **Allen Layer Heatmap** —
   project, then click **Add Soma**.
   **Expected:** In every mode the somas appear on the render that is on screen.
   In the two 2D modes and the Allen stack the flatmap canvas stays in 2D. In the
   Allen stack the plane caption (for example `Allen layer: L2/3  (plane 2 of 6)`) and
   the **Flatmap X** / **Flatmap Y** labels survive adding the somas, and moving
   the plane slider shows somas only on their own layer's plane.
10. **Action:** With a soma layer visible, change **Render** to a different mode.
    **Expected:** The **Isocortex Flatmap Somas** layer is removed, because its
    bin coordinates belong to the previous coordinate space. **Add Soma** can be
    clicked again to rebuild it for the new mode.
11. **Action:** With **Render** set to **Allen Layer Heatmap** and a
    Parquet that has no `region_id` column, click **Add Soma**.
    **Expected:** The action reports that `region_id` is required and names both
    remedies (regenerate the Parquet, or switch to a depth or 2D mode). No soma
    layer is added and no somas are silently placed on depth bins.
12. **Action:** Before rendering a heatmap, expand **Heatmap Appearance** in the
    **Flatmap** tab. Then render a **2D Heatmap** and inspect the section again.
    **Expected:** Initially the section reports that no rendered flatmap
    heatmaps are available and both gamma buttons are disabled. After rendering,
    **Isocortex Flatmap 2D Heatmap** appears in the section's layer list. Points,
    vectors, region labels, surfaces, and outlines never appear in this list.
13. **Action:** Render at least three heatmaps with **Heatmap colors** set to
    **Individual neurons**. Select two entries in **Heatmap Appearance** with
    Ctrl-click (Windows/Linux) or Command-click (macOS), leaving the third as a
    control. Click **Enhance Fine Projections**, then **Reset Gamma**.
    **Expected:** Enhancement applies gamma `0.20` to the two selected flatmap
    heatmaps, brightening their faint projections without changing their data,
    contrast limits, or the unselected control. Reset restores gamma `1.00` on
    both selected layers. Renaming or removing a heatmap in **Neuron Navigator
    Flatmap** refreshes the list. Using the flatmap window's operating-system
    close control clears the transient heatmaps and the list.

**Manual verification**

- Status: Not run
- Last verified: Never
- Notes: Added on 2026-08-05 and not yet exercised in napari. On 2026-08-11 the
  grid gained per-axis bin counts, which makes step 7's vector/heatmap overlay
  check the most important one here: the vector builder and the heatmap now take
  two counts, and a single shared count would compress every vector about 2x
  along X. `tests/test_flatmap_rectangular_grid.py` asserts per-node
  co-registration on a deliberately non-square grid, but only the canvas shows
  whether the lines sit on lit pixels. The control is now labelled **Y bins**.
  Automated tests
  cover the collapse invariant, the pixel-centering math, the segment limit, and
  the per-mode soma coordinate space, and the vector/heatmap alignment was
  confirmed numerically against `AUDpo_left_brainglobe_flatmap.parquet` (interior
  vector endpoints round to exactly their heatmap bin). None of that shows
  whether the overlay reads correctly on the canvas, so step 7 still needs eyes.

### UC-012: Balance Cortical Depth Against Flat Map Position When Clustering Somas

**Capability**

The user can control how heavily cortical depth counts when clustering neurons
by soma location in **Flat map + Depth** space, and can ignore depth entirely —
in either **Soma Location** or **Voxel Correlation** — to cluster on flat map
position alone.

This exists because the raw Parquet columns mix units. `x_flat` and `y_flat` are
normalized floats — a hemisphere spans 1.0 — while `depth_um` is raw microns
spanning up to about 1,856. Clustering those together with an unweighted
Euclidean metric let depth supply over 99.99% of the variance, so results were a
laminar partition with no flat map contribution: measured on
`isocortex_total_right_brainglobe_flatmap.parquet`, every k-means cluster at
k=10 spanned essentially the whole hemisphere tangentially while carving depth
into contiguous bands, and the labels matched a depth-only clustering at
ARI 0.85.

Soma coordinates are now scaled before any distance is computed: **both flat
map axes are divided by the same number** (the `y` span, which is one
hemisphere tall), so flat map space is scaled without being distorted.
**Depth scale** then weights the depth axis:

- `1.0` (default) treats a full cortical thickness of depth separation as
  equivalent to one hemisphere height of tangential separation.
- Higher values weight depth **more**, pulling clusters toward cortical layers.
- Lower values weight depth **less**, pulling clusters toward flat map position.
- **Ignore depth (flat map X/Y only)** drops the depth axis outright, clustering
  in two dimensions.

**Depth scale is a ratio of axis fractions, not of physical distances.** The
flat map projection — produced by a separate research group, not this
repository — distorts the cortical surface, so flat map `x`/`y` have no reliable
conversion to microns. Measuring the local scale empirically against CCF
coordinates gives values that vary by roughly 2x across the map and drift
systematically with the separation being measured, which is the distortion
showing through. Do not convert flat map `x`/`y` to microns, and do not describe
a depth scale as equivalent to some number of microns of tangential distance.
Scaling both flat map axes by one shared divisor is what keeps the metric well
defined without making that claim.

One divisor serves both flat map axes, so equal distances in the metric mean
equal distances on the flat map whichever direction they run. This is the same
policy the voxel grid uses, where the derived `x` bin count makes a bin as wide
as it is tall; both take `y` as the reference axis because `y` spans one
hemisphere while `x` spans two.

Earlier versions divided each axis by its own span, which forced every style's
hemisphere into a square bounding box. The bilateral square style is an exact
2:1 map, so its divisors were already equal and its results are unchanged. The
bilateral shaped style is about 4% off square, so it carried a 4.2% anisotropy.
Removing it moves about 38% of shaped somas to a different cluster, measured on
all 18,518 somas in `isocortex_total_right_brainglobe_flatmap.parquet` with
hierarchical/ward at **Depth scale** `1.0` — about 37% at k=5 and about 39% at
k=10. Results from before the change are not comparable, and `distance_metric`
was renamed so they cannot be mistaken for each other.

Quote the algorithm and the neuron count whenever you cite one of those rates,
because nothing else reproduces them: k-means over the same somas moves about
1% at k=5, and ward over an 833-soma subset moves about 2%. Ward is
agglomerative, so removing a small distortion flips near-tied merges and the
reordering cascades; a larger table has more near-ties available to flip. A
rate measured on a partial table does not bound the full-dataset rate.

DBSCAN's **Eps** changes units with the coordinate space: microns in **CCFv3
Coordinates**, normalized flat map units in **Flat map + Depth**, where
1.0 is one hemisphere height. The radius is circular because both flat map
axes share one divisor. Each space remembers its own value.

**Ignore depth in Voxel Correlation** collapses the voxel grid's depth planes,
so nodes at one flat map position share a voxel whatever their depth. Two
neurons then correlate on flat map footprint regardless of which layers they
occupy. Depth still decides which nodes are counted, so the rendered node count
is unchanged and **Include depth -1 plane** keeps its meaning; **Depth bin**
greys out because a collapsed grid has no depth bins to size.

There is deliberately **no depth scale for Voxel Correlation.** That path
compares voxel occupancy with a Pearson correlation, which treats voxels as an
unordered set of categories — two neurons in adjacent voxels correlate exactly
as poorly as two in opposite corners of the volume, so there is no distance for a
weight to act on. Scaling depth would also be redundant: since
`depth_bin = floor(depth / depth_bin_um)`, multiplying depth by *k* is identical
to setting **Depth bin** to `depth_bin_um / k`. Bin *resolution* is the real knob
there, and it already exists.

**Prerequisites**

- A version-3 Parquet with flatmap and depth columns from UC-003; the canonical
  bounds in its metadata are what make the metric independent of which neurons
  are in scope. `isocortex_total_right_brainglobe_flatmap.parquet` works.
- Neurons whose somas span several cortical layers *and* a wide area of the flat
  map, so laminar and areal groupings are visibly different. A single small
  region will not show the difference.
- A Parquet lacking canonical bounds is still usable but falls back to observed
  data bounds; results are then comparable only within that fixed dataset.
- Start from a clean napari session with the **Neuron Navigator** plugin open.

**Steps and expected results**

1. **Action:** Open the **Analysis** tab, expand **Clustering**, and set
   **Coordinate space** to **Flat map + Depth** and **Method** to **Soma
   Location**.
   **Expected:** **Ignore depth (flat map X/Y only)** and **Depth scale** appear.
   **Depth scale** reads `1.00` and is enabled. **Y bins**, **Depth bin**, and
   **Include depth -1 plane** stay hidden, since binning applies only to voxel
   correlation.
2. **Action:** Hover over **Depth scale**.
   **Expected:** The tooltip states that higher values weight depth MORE
   (laminar grouping) and lower values weight depth LESS (areal grouping), and
   explains that 1.0 equates one cortical thickness with one hemisphere height,
   and states that both flat map axes share one divisor so the space is scaled
   without distortion.
3. **Action:** Set **Method** to **Voxel Correlation**, then back to **Soma
   Location**.
   **Expected:** **Depth scale** hides for voxel correlation and reappears for
   soma location, while **Ignore depth (flat map X/Y only)** stays visible for
   both. Switching **Coordinate space** to **CCFv3 Coordinates** hides both.
4. **Action:** With **Algorithm** set to **Hierarchical**, **Clusters** to 10,
   and **Depth scale** at `1.00`, click **Run Clustering**. Color the table by
   cluster and project the somas to the flatmap.
   **Expected:** Clusters are compact patches on the flat map that each still
   cover a range of depths — not hemisphere-wide laminar sheets. This is the
   check automated tests cannot make.
5. **Action:** Set **Depth scale** to `20.00` and re-run.
   **Expected:** Clusters become depth bands: each spans a wide area of the flat
   map but a narrow depth range, reproducing the old depth-dominated behavior on
   purpose.
6. **Action:** Set **Depth scale** back to `1.00`, check **Ignore depth (flat
   map X/Y only)**, and re-run.
   **Expected:** **Depth scale** greys out. Clusters are flat map patches that
   ignore layer entirely, so one cluster contains both superficial and deep
   somas at the same tangential position.
7. **Action:** Set **Algorithm** to **DBSCAN** and read the **Eps** row.
   **Expected:** The label reads **Eps (hemisphere fraction):** with no micron
   suffix and a value of `0.050`. Switching **Coordinate space** to **CCFv3
   Coordinates** restores **Eps (μm):** at `100.0`; switching back restores the
   normalized value. Editing one space's value and returning to the other leaves
   that other value intact.
8. **Action:** Run DBSCAN in flat map space at **Eps** `0.050`, then at `1.000`.
   **Expected:** `0.050` produces multiple clusters plus noise. `1.000` — one
   whole hemisphere height — collapses nearly everything into a single cluster,
   confirming the control now spans a useful range rather than saturating.
9. **Action:** Export the clustering result and inspect the run metadata.
   **Expected:** `distance_metric` reads
   `euclidean_flatmap_isotropic_plus_depth`, or
   `euclidean_flatmap_isotropic` when depth was ignored. A
   `flatmap_normalization` entry records the single `flatmap_divisor` shared by
   both flat map axes, the `depth_divisor_um`, `depth_scale`,
   `include_depth`, `axis_count`, and whether bounds came from `canonical`
   metadata or `observed` data.
10. **Action:** Set **Method** to **Voxel Correlation** with **Y bins** 128 and
    **Depth bin** 25 µm, note the reported rendered-node count from a run, then
    check **Ignore depth (flat map X/Y only)** and run again.
    **Expected:** **Depth bin** greys out while **Y bins** and **Include depth
    -1 plane** stay enabled. The rendered-node count is **identical** across the
    two runs — collapsing changes how nodes are grouped, not which are counted —
    while the occupied-voxel count drops sharply as depth planes merge.
11. **Action:** Color the table by cluster after the collapsed run and project
    the neurons to the flatmap in **2D Heatmap**.
    **Expected:** Clusters group neurons whose flat map footprints overlap, even
    when their arbors sit in different layers. Neurons that overlap in flat map
    projection but not in depth now cluster together, which the uncollapsed run
    cannot do.
12. **Action:** Export the collapsed correlation result and inspect the metadata.
    **Expected:** `distance_metric` reads `one_minus_pearson_r_flatmap_xy`,
    `flatmap_collapse_depth` is `true`, and `flatmap_volume_shape` has two
    entries instead of three.

**Manual verification**

- Status: Partially run — step 9 (export metadata) and the isotropy change
  verified in napari on 2026-08-13; steps 1-8 and 10-12 not run
- Last verified: 2026-08-13 (step 9 and the metric change only)
- Notes: Added on 2026-08-06 and not yet fully exercised in napari. On
  2026-08-11 the voxel-correlation control became **Y bins** with a derived X
  count, so step 10's grid is rectangular and its occupied-voxel counts differ
  from any earlier run. The same date also made the soma-clustering metric
  isotropic: both flat map axes now share one divisor, which removed the shaped
  style's 4.2% anisotropy. Steps 1-8 therefore still need re-running for the
  shaped style, and the **Depth scale** and **Eps** tooltips now say
  "hemisphere height" rather than "width".

  On 2026-08-13 the metric change itself was verified in napari by exporting
  paired clustering runs before and after the fix and comparing them with
  `scripts/compare_clustering_exports.py` (run it with
  `--dir anisotropy_fix_data`; that directory is gitignored, so the workbooks
  are local-only and must be regenerated to repeat this). Step 9's metadata was
  confirmed
  directly: `distance_metric` reads `euclidean_flatmap_isotropic_plus_depth`,
  and `flatmap_normalization` carries a single `flatmap_divisor` with no
  `x_divisor`/`y_divisor`, plus `bounds_source: canonical` and `axis_count: 3`.
  Twelve exports in six pairs were compared. Over all 18,518 somas with
  hierarchical/ward at
  **Depth scale** `1.00`, the shaped style moved 37.5% of somas at k=5 and 38.7%
  at k=10 (ARI 0.44 and 0.47). Two controls held exactly: the square style moved
  0.0% (ARI 1.000000, all ten cluster sizes identical) because its old divisors
  were already equal, and a voxel-correlation pair moved 0.0% because it never
  reaches the soma normalization. The square control is the stronger of the two,
  since it runs the same code path the fix changed under the most
  perturbation-sensitive settings available. `ANISOTROPY_FIX_RESULTS.MD` records
  the full analysis. Automated tests in
  `tests/test_flatmap_depth_normalization.py` cover the shared-divisor math,
  isotropy as a distance property on both styles, agreement with the voxel
  grid's reference axis, depth exclusion versus a zero weight, monotonic
  reweighting, the observed-bounds fallback, and provenance;
  `tests/test_flatmap_clustering_from_parquet.py` covers the collapsed
  correlation, including that collapsing preserves the node count while shrinking
  the grid, and that neurons sharing a footprint across layers correlate at 1.0
  once collapsed but below 0.5 before. The variance rebalance was confirmed
  numerically against `isocortex_total_right_brainglobe_flatmap.parquet`: depth's
  share of the feature-space variance drops from 99.9998% to 11.9% at **Depth
  scale** `1.00` for the bilateral square style, and falls monotonically as the
  scale is lowered. The collapse invariant was confirmed on a 40-neuron subset of
  the same file — 575,098 nodes counted either way, with occupied voxels falling
  from 11,321 to 1,538. None of that shows whether the resulting clusters read as
  sensible anatomy on the canvas, so steps 4-6 and 11 still need eyes. Choosing a
  defensible depth scale is a judgement about the biological question, not
  something the numbers settle — the flat map distortion rules out calibrating it
  against physical distance.

### UC-013: Overlay Cached Brain Regions on a 2D Flat Map

**Capability**

In the two depth-free renders (**2D Heatmap**, **2D Vector**) the user can draw
the regions selected in **Reference** directly onto the flat map, either as a
filled atlas-colored label image or as region outlines. Both are derived at read
time from an existing flatmap region cache, without rebuilding it and without
loading NRRDs, `atlas.annotation`, or BrainGlobe meshes. Before this, a 2D flat
map had no anatomical frame of reference at all.

The filled Labels overlay preserves descendant region identity after depth is
collapsed. Each source region's counts are first summed through depth; when
several descendants occupy the same flatmap column, the region with the largest
count supplies that pixel's label ID, with the smaller ID winning a tie. This
lets **Region Appearance** recolor a child independently while unchanged
children still inherit an overridden parent color. A 2D pixel can represent
only one of its depth-overlapping descendants, so this majority rule is an
explicit part of the view rather than a biological partition of the column.

Outlines keep different semantics: they union all selected descendants under
each directly selected parent. Selecting `Isocortex` therefore produces one
outer Isocortex perimeter even though its filled overlay retains the winning
descendant ID in each pixel.

**Prerequisites**

- Complete UC-003 and keep its version-3 flatmap Parquet.
- Complete UC-004 and keep a compatible flatmap region cache directory.
- A loaded BrainGlobe atlas whose name/version structure catalog matches the
  cache profile (`allen_mouse_25um` v1.2 for the UC-004 cache). Its voxel
  resolution may differ from the cache's.
- Neurons whose arbors span several isocortical areas, so area boundaries are
  visible. `isocortex_total_right_brainglobe_flatmap.parquet` works.
- Start from a clean napari session with the **Neuron Navigator** plugin open.

**Steps and expected results**

1. **Action:** Select a few neuron rows, open **Flatmap**, set **Source** to
   **Precomputed Parquet + Cache** and **Style** to **Both hemispheres, shaped**,
   click **Choose Cache Directory...** and pick the compatible profile, set
   **Render** to **2D Heatmap**, and click **Project to Flatmap**.
   **Expected:** An **Isocortex Flatmap 2D Heatmap** layer appears on the main
   canvas with no plane slider. In **Cached Regions**, **Show Region Labels**,
   **Show Region Outlines**, and **Clear Geometry** are enabled, while **Show
   Region Surfaces** and the **Atlas** combo are disabled. Hovering **Show Region
   Surfaces** explains that cached surfaces are 3D voxel shells and points to
   **Show Region Labels**.
2. **Action:** In **Reference**, set **Reference Region Selection** to **Atlas Regions**, enable
   **Include child regions**, check only `Isocortex`, and click **Show Region
   Labels**.
   **Expected:** A layer named **Flatmap Region Labels 2D** draws the Isocortex
   footprint with descendant source-region IDs retained. Each pixel shows the
   descendant with the largest depth-summed occupancy in that flatmap column;
   equal counts choose the smaller ID. There is no plane slider or plane
   caption, and the **Flatmap X** / **Flatmap Y** axis captions are shown. The
   status line reports the collapsed bin count, the number of directly selected
   regions represented, and the profile ID.
3. **Action:** Zoom into a boundary between lit heatmap pixels and unlabeled
   background.
   **Expected:** The label edge sits exactly on heatmap pixel boundaries, with no
   half-pixel offset in either axis, even though the flat map's X axis spans twice
   the range of its Y axis in the same number of bins. This is the check
   automated tests cannot make.
4. **Action:** Click **Show Region Outlines**.
   **Expected:** A layer named **Flatmap Region Outlines 2D** draws a single
   closed Isocortex perimeter in the Isocortex color, with **no arrowheads**,
   tracing the same boundary as the label image and including interior holes. The
   camera stays where it was rather than re-centring.
5. **Action:** Uncheck `Isocortex`, check `MOp` and `SSp`, then click **Show
   Region Labels** followed by **Show Region Outlines**.
   **Expected:** Every nonzero label ID belongs to the selected `MOp` or `SSp`
   descendant sets, with overlaps resolved by depth-summed occupancy. Two
   parent-union outline layers appear, named
   `Flatmap Region Outlines 2D: MOp (985)` and
   `Flatmap Region Outlines 2D: SSp (322)`.
6. **Action:** Hover the cursor over a labeled pixel.
   **Expected:** napari's status bar reports the winning descendant/source ID
   stored in that pixel, such as `MOp5`, rather than rewriting every pixel to
   the directly selected parent ID (`985` or `322`).
7. **Action:** Switch **Reference Region Selection** to **Custom Regions**, check two terminal
   layer regions, and click **Show Region Outlines**.
   **Expected:** One acronym/ID-named, atlas-colored outline layer appears per
   checked terminal region. No structure catalog beyond the loaded atlas is
   required, because terminal selections name their own labels.
8. **Action:** Switch **Render** to **2D Vector**, click **Project to Flatmap**,
   then click **Show Region Outlines**.
   **Expected:** The overlays built in the previous mode were removed when
   **Render** changed and have to be rebuilt. The rebuilt region perimeters and
   the neuron trace vectors sit on the same grid with no offset.
9. **Action:** Switch **Render** to **3D Heatmap** and click **Project to
   Flatmap**.
   **Expected:** The 2D overlays are gone. **Show Region Surfaces** becomes
   available, and **Show Region Outlines** now builds the per-depth 3D outline
   layers — also without arrowheads.
10. **Action:** Return to **2D Heatmap**, select **Recompute from NRRDs** as
    **Source**, and click **Show Region Labels**.
    **Expected:** The action reports that *recomputed* region labels are built on
    the depth grid and names both remedies — choose **Precomputed Parquet +
    Cache**, or switch to a 3D render. No layer is added.
11. **Action:** Return to **Precomputed Parquet + Cache**, select a region with no
    isocortical occupancy (for example a thalamic nucleus), and click **Show
    Region Labels**.
    **Expected:** The action reports that the selection has no occupancy in the
    active flatmap cache. No empty layer is left behind.
12. **Action:** Set **Reference Region Selection** to **Mask Layer** and click **Show Region
    Labels**.
    **Expected:** The existing actionable error naming **Atlas Regions** and
    **Custom Regions**; no layer is added.
13. **Action:** Click **Clear Geometry**, then **Clear Region Labels**.
    **Expected:** Both 2D overlay families are removed. The **Isocortex Flatmap
    2D Heatmap** and **Isocortex Flatmap 2D Vectors** layers remain.
14. **Action:** Note the `flatmap-region-cache.json` modification time and the
    profile ID reported in the status line before step 2 and again after step 13.
    **Expected:** Both are unchanged. No profile was rebuilt and no manifest was
    rewritten — the 2D overlays are read-time derivations of the occupancy
    arrays.

**Manual verification**

- Status: Not run
- Last verified: Never
- Notes: Added on 2026-08-10 and not yet exercised in napari. On 2026-08-11 the
  region cache moved to per-axis bin counts and manifest format version 2, so
  this use case needs a cache rebuilt under the new format; the 2D label image
  is now `Y bins x X bins` rather than square. Automated tests in
  `tests/test_flatmap_region_cache.py` cover the depth-collapse arithmetic,
  source-ID retention beneath a single selected root, majority and tie
  resolution, assignment of members to several outline roots from either an
  explicit descendant map or a structure catalog, the refusal when neither is
  available, reuse of the stored depth-free perimeter tracer, agreement between
  the flat and Allen-layer footprints, and that neither materializer changes
  `profile_id` or the manifest. `tests/test_flatmap_widget.py` covers the
  button-enable matrix in both flat modes, agreement between the two gating call
  sites across five render modes and two sources, the 2D layer names, descendant
  colormap IDs, axis captions, plane-mode metadata, `ndisplay`, absence of
  `scale`/`translate`, a single materializer call for a multi-region outline
  request, and overlay retirement. Verified numerically against
  `/Users/lawrimorejg/Downloads/flatmap_cache_25` (shaped, 240 leaf regions):
  the `Isocortex` union occupies 43,967 bins with a 1,506-segment perimeter in
  0.105 s; 43,863 columns contain competing descendant sources (L5 wins 53% and
  L2/3 33% under the majority rule measured before this UI change). Those
  existing measurements need to be rerun against the retained-ID Labels layer.
  None of this shows whether the overlays or child recoloring read correctly on
  the canvas, so steps 2-6 and 8 still need eyes.

### UC-014: Control and Share Region Appearance Across CCFv3 and Flatmap Views

**Capability**

The user can give atlas subregions a consistent visual identity across CCFv3
segmentation and mesh layers and flatmap label, surface, and outline layers.
The **Region Appearance** panel edits one atlas-scoped palette without changing
which region IDs are selected for neuron queries. Edits remain staged until
**Apply** is clicked, so several colors, fill/outline visibility settings, and
opacity values can be reviewed as one change.

Each region uses its own atlas color when no override exists. An explicit
parent setting is inherited by descendants; a child can override individual
properties, select **Use Atlas Color** to break inherited color, or select
**Inherit** to remove all of its explicit settings. Filled labels stay in one
combined napari Labels layer: hidden IDs become transparent colormap entries
rather than separate volumes. CCFv3 has no per-region contour layer, so outline
settings affect flatmap outlines only.

The depth-free 2D flatmap retains descendant/source IDs in that combined Labels
layer. Where descendants overlap in one XY column, depth-summed occupancy picks
one displayed ID by majority, with the smaller ID breaking a tie. Child colors
therefore remain independently addressable, but only the winning descendant is
visible at a given 2D pixel; the 3D layer continues to preserve depth planes.

**Prerequisites**

- A loaded Allen Mouse Brain Atlas. Use `allen_mouse_25um` v1.2 when following
  UC-003 and UC-004 with their example data and cache.
- A neuron Parquet with atlas `region_id` data, plus at least two selected atlas
  areas or custom terminal regions. `MOp` and `SSp` make a useful pair.
- To check both coordinate spaces, complete UC-003 and UC-004 and open the
  compatible flatmap region cache.
- Start from a clean napari session with the **Neuron Navigator** plugin open.

**Steps and expected results**

1. **Action:** Load the atlas and Parquet, open **Reference**, set **Reference Region Selection**
   to **Atlas Regions**, select `MOp` and `SSp`, then expand **Region
   Appearance** at the bottom of the tab.
   **Expected:** The query buttons and status text remain above the collapsed
   section. Expanding **Region Appearance** shows a searchable tree containing
   the selected regions and their descendants. Each row shows a color swatch,
   **Fill**, **Fill %**, **Outline**, **Outline %**, and the setting source.
   Regions without overrides display their own atlas colors.
2. **Action:** From **Reference**, enable **Show selected region segmentation**
   and **Show selected region meshes**. In **Flatmap**, create cached region
   labels, surfaces, and outlines in render modes that support each overlay.
   **Expected:** The initial CCFv3 and flatmap fills and flatmap outlines agree
   on each region's atlas color. Filled regions share combined Labels layers;
   the plugin does not create one full annotation volume per region. The
   **Region Meshes** message explains that only directly selected top-level
   parents receive meshes; descendant meshes are omitted because of their
   higher loading and rendering cost, even though descendant IDs remain visible
   in segmentation.
3. **Action:** Select the `MOp` and `SSp` rows in **Region Appearance** and click
   **Assign Distinct Colors**.
   **Expected:** The two swatches change to deterministic colors suitable for
   napari's dark canvas, and the status reports unapplied changes. Existing
   overlays do not change yet, and the selected query regions and query results
   are unchanged.
4. **Action:** Choose a child row, click its swatch to set a custom color, set
   **Fill** to **Hide**, and give another row partial **Fill %** and **Outline
   %** values. Select a child of a custom-colored parent and click **Use Atlas
   Color**.
   **Expected:** The source indicators distinguish custom, inherited, and
   explicit atlas color. The atlas-color child keeps its own atlas color even
   though its parent has a custom color. All changes remain staged.
5. **Action:** Click **Apply**.
   **Expected:** Existing CCFv3 segmentation/mesh fills and flatmap
   label/surface fills update to the shared colors, fill visibility, and fill
   opacity. Existing flatmap outlines update to the same colors and their
   outline visibility/opacity. In the depth-free **Flatmap Region Labels 2D**
   layer, a child override recolors pixels whose retained label value is that
   child ID, while sibling IDs without an override inherit the parent setting.
   Hidden combined-label entries are transparent; visible IDs remain available
   as label values. No CCF contour layer appears. No atlas volume, NRRD,
   flatmap projection, mesh geometry, or region cache is rebuilt.
6. **Action:** Change a Reference opacity slider and toggle a styled napari
   layer's eye icon, then apply another region edit.
   **Expected:** The family opacity remains the global value and each per-region
   opacity remains a multiplier beneath it. A layer hidden with napari's eye
   icon stays globally hidden after **Apply**. Region visibility still does not
   alter query selection.
7. **Action:** Stage a different color or visibility value and click **Revert**.
   **Expected:** The staged controls return to the applied palette and every
   rendered layer remains unchanged.
8. **Action:** Click **Export Applied Palette...**, save the JSON file, clear or
   change several overrides with **Inherit** and **Apply**, then click **Import
   Palette...** and choose the exported file. Try **Merge**, repeat the import,
   and try **Replace**; click **Apply** after each accepted import.
   **Expected:** Import first summarizes matching overrides and offers
   **Merge**, **Replace**, and **Cancel**. **Merge** preserves unrelated staged
   overrides; **Replace** removes them. The imported palette remains staged
   until **Apply**, after which the two coordinate spaces again agree.
9. **Action:** Attempt to import a palette whose atlas name differs, then one
   with the same name but a different version, and one containing an unknown
   numeric region ID.
   **Expected:** An atlas-name mismatch is rejected. A version mismatch requires
   confirmation before matching IDs are imported. Unknown IDs are skipped and
   their count is reported.
10. **Action:** Stage an unapplied edit and click **Save Project As...**. Test
    **Cancel**, then repeat and test **Discard**, and finally repeat with an edit
    and test **Apply**.
    **Expected:** **Cancel** stops the save. **Discard** saves the previously
    applied palette and removes the draft. **Apply** first updates the overlays
    and saves that newly applied palette, so the project never silently records
    an ambiguous draft.
11. **Action:** Close the project, click **Open Project...**, and reopen the
    saved bundle. Also open a project bundle created before Region Appearance
    was added.
    **Expected:** The new project restores its applied palette and newly created
    overlays use it. The older project opens normally with an empty palette and
    atlas-color defaults.
12. **Action:** In a fresh session, load the atlas, select `MOp` in **Atlas
    Regions**, and click **Export Applied Palette...** before changing any
    appearance settings. Then select the `MOp` row in **Region Appearance**,
    click **Assign Distinct Colors**, and try exporting again before clicking
    **Apply**. Finally, click **Apply** and export.
    **Expected:** Both export attempts before **Apply** show a warning that
    there are no applied overrides to export and explain that staged edits
    must be applied first. No Save dialog opens, no file is created or
    overwritten, and staged edits remain available. After **Apply**, the Save
    dialog opens normally and the exported JSON contains a nonempty
    `overrides` object for `MOp`.

**Manual verification**

- Status: Partially run — empty palette export warnings and palette export/import
  checks passed; the full appearance workflow remains unverified.
- Last verified: 2026-11-10
- Notes: Added on 2026-08-20. Automated tests cover ancestry resolution,
  explicit atlas-color breaks, transparent combined-label entries, per-region
  mesh and flatmap styling, retained descendant IDs and inherited/overridden
  colors in a 2D Labels layer, in-place restyling without cache/NRRD work,
  palette JSON and project round trips, import filtering, and old-project
  compatibility. Updated on 2026-11-10 to cover empty palette export warnings;
  automated tests also check that empty exports cannot create or overwrite a
  file. On 2026-11-10, the user confirmed the manual palette checks: empty and
  staged-only palettes show a warning without opening the Save dialog; staged
  colors remain available; applying enables an export with nonempty overrides;
  removing the only override with **Inherit** and **Apply** restores the warning;
  and importing the saved palette with **Merge** and **Apply** restores its color
  and permits export again. Full CCFv3/flatmap visual checks, import edge cases,
  and project round trips still require manual verification.

### UC-015: Compare Cluster Assignments in an Interactive Board

**Capability**

The user can compare as many as 16 saved cluster mappings in a separate **SWC
Viewer Comparison Board** window without duplicating full napari viewers. Each
cell shows flatmap somas, flatmap arbor density, CCFv3 somas, or an existing
Analysis heatmap set. The board keeps each cell bound to a saved assignment ID,
matches display colors to a chosen reference by shared `file_id` membership,
and links navigation only where the cells share coordinate provenance.

This is intended for judging how alternate clustering runs split or preserve
the same neuron cohort. It is a visual comparison surface, not a replacement
for full napari inspection: v1 supports pan, zoom, and coordinate/value hover,
but no point picking or brush selection.

**Prerequisites**

- A loaded neuron Parquet containing CCFv3 coordinates. To test flatmap cells,
  use the v3-prepared Parquet from UC-003 with both shaped and square metadata.
- A loaded atlas matching the CCFv3 data, such as `allen_mouse_25um` v1.2.
- At least two saved assignment sets produced as in UC-007. Use assignments
  with partly overlapping cohorts or relabeled clusters to make matching
  visible.
- To test CCF heatmap cells, use **Analysis** to create one complete
  cluster-heatmap set for each assignment with identical region, node-type,
  soma-radius, depth-axis, and bin-factor settings.
- If those heatmaps filter `type = 2`, interpret the result as **axon-typed**,
  not confirmed axon: this dataset contains dendritic projections mislabeled
  as type 2, so a biological comparison still needs visual verification.
- Start with the **Neuron Navigator** plugin open. A 4×4 check needs enough screen
  space to keep titles and hover readouts legible.

**Steps and expected results**

1. **Action:** Open **Compare** and click **Open Comparison Board**.
   **Expected:** A separate **Neuron Navigator Comparison Board** window opens with a
   2×2 layout and a selected-cell inspector. Closing it hides the same board;
   clicking **Open Comparison Board** again restores its cells and camera state.
2. **Action:** Set **Rows** and **Columns** through the boundary layouts 1×1,
   1×4, 4×1, and 4×4. Use **Add Cell**, **Duplicate**, **Move Earlier**, **Move
   Later**, and **Remove**.
   **Expected:** The board accepts only values 1–4 on each axis and at most 16
   cells. It refuses to shrink below the current cell count and reports that
   cells must be removed first. Duplicates retain the source recipe but get a
   distinct title and board identity.
3. **Action:** Add two cells. For each, set **Map** to **Flatmap somas**, choose
   a different **Assignment**, set a useful **Title**, choose **Both
   hemispheres, shaped**, and click **Apply and Render**. Set **Reference** to
   the first run.
   **Expected:** Both cells show the assignments' soma centroids and report
   assigned and omitted/unassigned neuron counts. The reference keeps its saved
   palette. The other cell's legend reports the maximum-overlap mappings to
   reference clusters; split, sparse, and unmatched clusters remain separate
   without changing either saved assignment.
4. **Action:** Return to the napari **Compare** tab. Under **Cluster Membership
   Comparison**, choose the first run as **Reference assignment** and the
   second as **Candidate assignment**.
   **Expected:** The tab reports ARI, NMI, optimally matched agreement, shared
   and one-sided cohort counts, a reference-by-candidate cluster overlap
   matrix, and per-pair Jaccard values. Changing **Reference assignment** also
   changes the board's color-matching reference. All membership joins use
   `file_id`; neurons unassigned in either run are reported in coverage and
   excluded from ARI, NMI, and matched agreement.
5. **Action:** Pan and zoom either shaped flatmap cell, then change one cell to
   **Both hemispheres, square** and click **Apply and Render**.
   **Expected:** Shaped cells navigate together. The square cell does not join
   that camera group. No flatmap cell ever links to a CCFv3 cell.
6. **Action:** Change one cell to **Flatmap arbor heatmap**. Set **Y bins** to
   256 for shaped, apply, then repeat with square.
   **Expected:** The inspector shows the resolved **X bins** as 491 for the
   canonical shaped bounds and 512 for square. Each image is `Y × X`, aligns
   with the corresponding soma points without a transpose, and is not
   horizontally squashed. Returning to a saved cell or project uses its stored
   X count verbatim.
7. **Action:** Configure three cells as **CCFv3 somas**, using **Coronal**,
   **Sagittal**, and **Horizontal** under **CCF plane**, and select **Full
   projection**.
   **Expected:** Each point cloud is projected through the full hidden axis.
   Coronal displays left-right horizontally and dorsal-ventral vertically;
   sagittal displays rostral-caudal horizontally and dorsal-ventral vertically;
   horizontal displays left-right horizontally and rostral-caudal vertically.
8. **Action:** Set two same-plane CCF cells to **Slice / slab**, use the same
   **Slab thickness**, leave **Link when compatible** checked, and change
   **Slice position** in one cell before clicking **Apply and Render**.
   **Expected:** The physical slice position is copied to the compatible cell,
   both cells retain only somas in that slab, and their pan/zoom stays linked.
   Uncheck **Link when compatible** for one cell to opt it out.
9. **Action:** Set a cell to **Existing CCFv3 heatmap(s)** and choose a complete
   cluster set under **Heatmap source**. Repeat for the second assignment with
   the same geometry and filters.
   **Expected:** Cluster volumes are reduced with count-preserving sums through
   the chosen slab or the full projection axis. Compatible cells use the same
   displayed count maximum when **Share comparable intensity** is checked.
   A set with mismatched atlas, shape, scale, assignment, or filter provenance
   is not composed as one source.
10. **Action:** Enable **Use per-cell maximum** in one heatmap cell, set
   **Maximum**, and apply. Then uncheck **Share comparable intensity** globally.
   **Expected:** The per-cell maximum is used and an `intensity override` badge
   appears in that cell. Disabling the global option gives each non-overridden
   heatmap its own observed maximum.
11. **Action:** Hover over soma and heatmap cells, click between cells, and try
    dragging and scrolling in each plot.
    **Expected:** The footer reports physical/flatmap coordinates and heatmap
    count where applicable. Clicking selects the cell for the inspector. Drag
    and scroll pan/zoom; no neuron selection, brush, or napari layer is created.
12. **Action:** Delete an assignment used by a cell, or delete an Analysis
    heatmap layer referenced by a cell, then click **Refresh Sources**.
    **Expected:** The affected cell becomes an explanatory **Source
    unavailable** placeholder. A same-named assignment or layer is never used
    as a substitute for the missing stable ID; other cells still render.
13. **Action:** Click **Export Board...** and save `comparison.png`.
    **Expected:** The labeled grid is written as `comparison.png`, and
    `comparison.comparison.json` records the complete board recipe, source file
    signature, cohort counts, source IDs, original and display palettes,
    overlap mappings, intensity maxima, and per-cell provenance. Its
    `membership_comparisons` section contains one ARI/NMI/agreement, overlap
    matrix, coverage, and Jaccard record for each unique non-reference
    assignment represented on the board; repeated cells share one record and
    retain all source cell IDs.
14. **Action:** Save the project, close and reload it, then reopen **Compare**.
    Also load a project created before Comparison Board support.
    **Expected:** The new project restores its one board after assignments,
    heatmaps, atlas, and flatmap references are available. The legacy project
    loads normally with an empty 2×2 board.

**Manual verification**

- Status: Not run
- Last verified: Never
- Notes: Added on 2026-08-25. Automated tests cover `file_id`-only overlap
  matching (including duplicate display `neuron_id` values), relabeled/split/
  sparse/unmatched clusters, CCF plane orientation and count-preserving slab
  reductions on non-cubic volumes, stored rectangular flatmap recipes, every
  layout through 4×4, cell recipe operations, shared-intensity grouping and
  overrides, stable heatmap source metadata, missing-source refusal, project
  and legacy-project round trips, cluster membership statistics and cohort
  accounting, and export-sidecar provenance. The 4×4 visual result, anatomical
  screen orientation, pyqtgraph navigation links, metrics-table layout, window
  close/reopen behavior, and PNG output still require this manual napari run.

### UC-016: Compare Multiple Flatmap Windows Side by Side

**Capability**

The user can keep several complete napari flatmap viewers open at once to
compare different neuron selections, flatmap styles, render modes, clusters, or
display settings side by side. **Project to Flatmap** continues to update the
newest flatmap viewer, while **Project in New Window** preserves it and renders
into another viewer. Older viewers remain independently navigable snapshots;
projection, soma, and cached-region controls in the plugin's **Flatmap** tab
target the newest viewer, while **Heatmap Appearance** can target any open
viewer.

**Prerequisites**

- Load a neuron Parquet with valid flatmap coordinates. For **Precomputed
  Parquet + Cache**, use a version-3 Parquet produced by UC-003.
- For the cached-region checks, load a matching atlas and the compatible region
  cache from UC-004, and select the regions to overlay.
- Select enough neurons or clusters to make two visibly different projections.
- Start from a clean napari session with the **Neuron Navigator** plugin open.

**Steps and expected results**

1. **Action:** In **Flatmap**, choose the first neuron selection and render
   options, then click **Project to Flatmap**.
   **Expected:** A populated viewer named **Neuron Navigator Flatmap** appears.
   The main napari viewer is unchanged.
2. **Action:** Change the selection, style, or render mode, then click **Project
   in New Window**.
   **Expected:** Changing **Render** or **Style** does not remove or alter the first viewer.
   A second populated viewer named **Neuron Navigator Flatmap 2** appears after
   projection. The first viewer, all of its layers, and its camera remain
   unchanged, so the two projections can be arranged side by side.
3. **Action:** In the plugin tab, expand **Heatmap Appearance**, choose each
   viewer in **Window**, and select one or more of that viewer's heatmaps. Apply
   **Enhance Fine Projections** or **Reset Gamma**. Then use **Add Soma** or a
   cached region action.
   **Expected:** The heatmap list changes to show only the selected window's
   heatmaps, and the gamma action changes only the selected layers in that
   window. Returning to a window restores its heatmap selection. **Add Soma**
   and cached region actions continue to change only the newest flatmap viewer.
   With a compatible cache and **3D Heatmap**, **Show Region Labels**, **Show
   Region Surfaces**, and **Show Region Outlines** become enabled automatically
   when the new projection finishes, even if older viewers use another style.
   Check this by keeping a square window with overlays open, choosing shaped,
   clicking **Project in New Window**, and adding the same regions there.
4. **Action:** Move the plane slider and camera independently in both flatmap
   viewers.
   **Expected:** Each viewer keeps its own dimensions and camera. Its on-canvas
   depth or Allen-layer caption follows that viewer's slider independently.
5. **Action:** Close the older viewer, leaving the newest open, then click
   **Project in New Window** again with another configuration.
   **Expected:** Closing the older viewer does not close or modify the newest
   viewer. The next successful projection opens another independently tracked
   flatmap viewer without exposing a blank window.
6. **Action:** Cause a validation error while using **Project in New Window**,
   such as selecting an incompatible input or render option.
   **Expected:** The failed target is never shown as an empty viewer. Every
   already populated comparison viewer remains open and unchanged, and the
   status reports the corrective error.

**Manual verification**

- Status: Partially run
- Last verified: 2026-11-10
- Notes: **Resolved regression:** The user confirmed that the style-switch crash
  is resolved, but initially keeping a square heatmap and its region overlays
  open, switching to shaped, and choosing **Project in New Window** left the new
  window's region buttons disabled. They only recovered after closing every
  flatmap window and changing styles again. Rendering reset the pending-settings
  flag without refreshing the cached-region buttons, leaving their previous
  disabled state on screen. The render-ready and viewer-release paths now
  recompute compatibility for the current viewer and refresh those controls.
  Regression tests cover both style directions in 2D and 3D and verify that
  older viewers remain untouched. An automated desktop check with the actual
  UC-003/004 artifacts opened square, shaped, and square in three simultaneous
  windows, clicked all three region actions in each, and verified preserved
  layers, visibility, style metadata, and cameras in older viewers. After the
  correction, the user confirmed that the same square-to-shaped new-window
  workflow works: the region buttons enable after rendering and overlays can
  be added while the older square window stays open. All 194 related tests and
  the desktop style-change regression passed. The remaining UC-016 checks have
  not been manually verified in this rerun.
  **Earlier result (2026-09-08):** Manually confirmed on a MacBook Pro with an M3 chip that changing
  **Render** after creating the initial flatmap window no longer shuts down
  napari. Automated tests cover retaining two populated viewers, active-viewer
  scoping, per-window heatmap selection and gamma changes, independent plane
  captions, retiring an older closed viewer without changing the active viewer,
  stale-render generation guards, preserving a scene while **Render** changes,
  and deferring incompatible GPU-layer removal outside Qt selection events. The
  remaining UC-016 steps have not been manually run.

### UC-017: Resize the Floating Neuron Viewer Panel

**Capability**

The user can detach the **Neuron Viewer** panel from the main napari window and
make the resulting floating window taller than its initial preferred height.
This exposes more of long, scrollable tabs while preserving napari's normal
layout policy whenever the panel is docked.

**Prerequisites**

- Use a display whose available work area is taller than the panel's opening
  height.
- To inspect table behavior, load a Parquet and populate **Selected Neurons**
  with at least 20 rows while **Adaptive table height** is checked.
- Start from a clean napari session with the **Neuron Viewer** panel open.

**Steps and expected results**

1. **Action:** Open the **Data** tab, then click the panel title bar's **float
   this panel** control.
   **Expected:** **Neuron Viewer** becomes a separate floating window without
   changing the state of its controls or the main napari viewer.
2. **Action:** Drag the floating window's bottom edge downward beyond its
   opening height.
   **Expected:** The window continues to grow up to the operating system's
   available work area instead of stopping at its initial content size. Its
   width does not change unless the user also drags a horizontal edge.
3. **Action:** Inspect **Data**, **Analysis**, and **Histogram** at the larger
   height, then make the window shorter again.
   **Expected:** Each tab receives the available vertical space, existing
   scroll areas remain usable, and controls are neither clipped nor stretched
   to a fixed height. The Selected Neurons table retains its existing adaptive
   row cap and its own scrolling behavior.
4. **Action:** Click **dock this panel** in the floating title bar.
   **Expected:** The panel returns to napari's dock area and follows napari's
   original docked sizing behavior without forcing the main window taller.
5. **Action:** Detach and enlarge the panel again, then close and reopen the
   plugin from napari's **Plugins** menu and repeat the detach operation.
   **Expected:** Every floating instance can be enlarged, no duplicate window
   or resize handling appears, and reopening the plugin starts with normal
   docked behavior.

**Manual verification**

- Status: Not run
- Last verified: Never
- Notes: Automated tests cover floating-policy activation, exact docked-policy
  restoration, initial floating state, idempotent signal setup, and a missing
  dock parent. Manual verification is still required on macOS and at least one
  Windows or Linux system because native window-manager behavior is platform
  dependent.

### UC-018: Include and Exclude Atlas Regions When Clustering

**Capability**

The user can define independent anatomical include and exclude rules before
clustering neurons. Each selected atlas region has its own volume-increase
dilation. Exclusions win where masks overlap. Voxel Correlation removes nodes
inside excluded masks, while Soma Location can reject a whole neuron when a
per-region count of selected node types reaches its threshold. The same rules
are available for CCFv3 and Flat map + Depth clustering; anatomical membership
is always evaluated from CCFv3 node coordinates.

**Prerequisites**

- Load an Allen mouse atlas and a neuron Parquet containing at least four
  neurons with valid `file_id`, `type`, and CCFv3 `x`, `y`, and `z` columns.
- Choose two represented atlas regions whose masks overlap after one rule is
  dilated, and include neurons with nodes inside, outside, and in the overlap of
  those masks.
- Include at least one neuron whose every usable voxel node can be excluded.
- Include node types `0`, `1`, `2`, and at least one nonstandard numeric type in
  the Parquet. Treat type `2` only as axon-typed because source annotations may
  label dendritic projections as type `2`.
- For Flat map + Depth checks, use a version-3 Parquet with valid bilateral
  flatmap and depth columns. Include one morphology node that has valid CCFv3
  coordinates but an invalid flatmap projection.
- Create a saved set through Query, then select it in **Selected Neurons** and select at least two rows so **All Set Members**
  and **Selected Rows** can be tested independently.

**Steps and expected results**

1. **Action:** Open **Analysis** > **Clustering**, expand **Region Filters**,
   and inspect the **Include** and **Exclude** tabs for each **Input neurons**
   scope.
   **Expected:** All Set Members and Selected Rows each retain
   their own rules. Both tabs show a default dilation of `0%`. Include rows have
   **Region** and **Dilation %**; Exclude rows also have **Soma node types** and
   **Minimum nodes**.
2. **Action:** On **Include**, set the default dilation to `20%`, check the first
   region, change the default to `40%`, and check the second region. Edit the
   first row to `10%`.
   **Expected:** The first rule starts at `20%`, the second starts at `40%`, and
   changing either the default or one row does not modify the other existing
   row. Selected atlas parents represent their dataset descendants.
   Check a parent and one of its children explicitly, and give the child a
   different dilation. Both rows must remain present with their own settings;
   unchecking the parent must preserve the child's rule. Repeat on Exclude
   with different node types and thresholds as well.
3. **Action:** On **Exclude**, check a region that overlaps an included mask.
   Inspect its node-type choices and then switch **Method** between **Soma
   Location** and **Voxel Correlation**.
   **Expected:** The new rule defaults to **Soma** and **Minimum nodes** `1`.
   The choices reflect distinct `type` values in the loaded Parquet, including
   **Undefined**, **Axon-typed (type 2)**, known labels, and `Type N` for the
   nonstandard code. The annotation caution remains visible. Node types and the
   threshold are enabled for Soma Location, disabled for Voxel Correlation, and
   retain their values while disabled.
4. **Action:** Switch among all three **Input neurons** scopes, both methods,
   and **CCFv3 Coordinates** / **Flat map + Depth**.
   **Expected:** Every scope restores its complete Include and Exclude state,
   including per-rule dilation, node types, and thresholds. **Region Filters**
   remains visible in both coordinate spaces.
5. **Action:** Choose **CCFv3 Coordinates** and **Voxel Correlation**, configure
   overlapping Include and Exclude rules, leave **Nonoverlapping neurons use
   zero cross-product; zero-variance neurons excluded** checked, and run
   clustering.
   **Expected:** Included masks are unioned after their independent dilations.
   Every node in any excluded mask is removed even if it is also included and
   regardless of the Exclude row's node-type and threshold values. The
   large-run warning, if shown, reports the final surviving node count.
   The checkbox defaults to checked in a new widget session and is disabled
   during preflight and clustering. Its tooltip explains both policies.
6. **Action:** Inspect the assignment when one neuron has no usable nodes after
   voxel filtering. Repeat with filters that leave fewer than two clusterable
   neurons.
   **Expected:** A neuron with no usable nodes remains blank under
   **Unclustered**, while the other neurons cluster normally. With fewer than
   two clusterable neurons, the run stops with a corrective message and creates
   no assignment.
   For corrected CCFv3, also test a neuron with identical counts in every voxel
   of the cohort's occupied union. Its Pearson correlation is undefined; it remains
   **Unclustered**, and the completion message reports the zero-variance count.
   If fewer than two nonconstant vectors remain, the error explains this reason.
7. **Action:** Choose **Soma Location**. Confirm that each retained neuron's
   averaged soma lies in an Include mask. Configure two Exclude rules with
   different node types and thresholds, testing counts immediately below and
   exactly at each threshold.
   **Expected:** Below-threshold neurons remain eligible. Reaching either
   rule's threshold rejects the whole neuron. Counts are independent per rule;
   an overlapping node may contribute once to each rule, but a source row is
   counted only once within a rule. Neurons sharing `neuron_id` or `node_id`
   values remain independent because counting uses `file_id`.
   Nodes in the upper half of an outermost excluded voxel must still count.
   At zero dilation, an immediately adjacent unmasked voxel must not count.
8. **Action:** For **All Set Members** and **Selected Rows**, clear Include rules,
   keep at least one Exclude rule, and run both clustering methods. Then try the
   same exclusion-only setup with an all-neurons saved set created by running a cleared Query root.
   **Expected:** All Set Members and Selected Rows analyze all eligible scoped
   rows except excluded matches; finite CCFv3 nodes outside the atlas remain
   eligible. An all-neurons saved set is an explicit population; clustering does not silently expand beyond set membership.
9. **Action:** Repeat the voxel and soma checks in **Flat map + Depth**.
   **Expected:** CCFv3 masks determine anatomical eligibility before retained
   nodes or somas are clustered in flatmap/depth space. For Soma Location, a
   morphology node with valid CCFv3 coordinates counts toward an exclusion even
   when its flatmap projection is invalid.
10. **Action:** Save the project and a clustering workbook. Reopen the project
    and compare the saved provenance with the workbook.
    **Expected:** Assignment provenance preserves the versioned Include and
    Exclude rule mapping, direct and represented regions, each dilation,
    numeric node types and labels, thresholds, and the `exclude_wins` policy.
    Legacy selected/represented fields summarize Include rules. The legacy
    dilation value is `null` when Include rules use different dilations.
    New CCFv3 voxel runs record `extra_metadata.correlation.implementation` as
    `ccf_pearson_complete_pairs_v2` when checked or `ccf_pearson_legacy_v1` when
    unchecked, together with `use_corrected_pearson`, the effective policies,
    occupied voxel count, and zero-variance neuron count and `file_id` list.
    Cluster and distance workbooks preserve these fields. Previously saved
    assignments keep their original results; missing policy metadata remains
    unspecified. Selecting a saved assignment displays its recorded policy
    independently of the checkbox's current value.
11. **Action:** Reproduce the MOs challenge using
    `isocortex_total_right_brainglobe_flatmap.parquet`, the cached
    `allen_mouse_25um` v1.2 atlas, and the 1,898 distinct `file_id` values whose
    soma (`type = 1`) has `region_id` in MOs or its descendants
    (`993, 656, 962, 767, 1021, 1085`). Populate **All Set Members** with that cohort.
    Select **Voxel Correlation**, **CCFv3 Coordinates**, Ward linkage, and five
    clusters. Leave Include empty, exclude **MOs** at `0%`, and leave additional
    voxel node filters disabled.
    **Expected:** Exclusion removes 24,872,435 of the cohort's 106,576,190 node
    rows and retains 81,703,755. All 1,898 neurons remain clusterable. An
    independent annotation lookup must find no retained node inside MOs or its
    descendants. Exclusion changes the nodes used to calculate similarity;
    it does not guarantee that cortical and brainstem projection populations
    receive separate cluster labels.
12. **Action:** Repeat steps 5, 6, and 11 with **Nonoverlapping neurons use zero
    cross-product; zero-variance neurons excluded** unchecked. Switch to Soma
    Location and Flat map + Depth, then return to CCFv3 Voxel Correlation.
    Inspect the independent Search
    checkbox. Change the Analysis checkbox after completing a run and export
    its workbooks without rerunning.
    **Expected:** Unchecked restores the full legacy policy: disjoint or
    undefined pair correlations are `-1`, zero-variance neurons remain eligible,
    and every retained neuron's diagonal is `1`. A run with fewer than two
    usable neurons still stops. Legacy completion messages do not describe
    constant vectors as excluded. Checked uses zero cross-products for disjoint
    pairs and excludes undefined vectors. The occupied voxel universe, filters,
    and preflight counts are identical in both modes. The checkbox is hidden
    for Soma Location and flatmap, retains its choice on returning to CCFv3,
    and does not change Search's choice. Completed-result messages and exports
    retain the run's recorded policy after later checkbox changes.
    For step 11's 1,898-neuron Ward k=5 run, corrected cluster sizes are
    206, 2, 511, 301, and 878; legacy sizes are 469, 497, 443, 278, and 211.
    Cluster labels are arbitrary; compare assignments after label matching.

**Manual verification**

- Status: Partially run — the MOs Voxel Correlation comparison in step 5 was
  verified; the remaining scenarios have not been run.
- Last verified: 2026-09-21 (MOs Voxel Correlation comparison only)
- Notes: Two cluster assignments were created manually from MOs neurons using
  **Voxel Correlation**. The comparison run that excluded the selected MOs
  region nodes produced a visibly different saved cluster grouping, confirming
  that the Exclude rule affected the clustering result. This was a qualitative
  comparison; no label-aligned movement rate was calculated. The
  overlap-precedence details in step 5 and the unclustered-neuron, Soma
  Location, scope, Flat map + Depth, and export checks in steps 1-4 and 6-10
  remain to be exercised manually.

  The nested-rule and voxel-boundary additions and step 11 are **Not run** in
  napari. A backend audit on 2026-10-06 reproduced step 11's cohort and counts,
  checked every retained node against an independent atlas annotation lookup,
  and matched retained counts for every `file_id`. Ward at k=5 clustered all
  1,898 neurons into groups of 469, 497, 443, 278, and 211 with the original
  correlation calculation. Of 1,800,253 neuron pairs, 981,643 (54.53%) shared no
  remaining 25 µm voxel. The original CCF matrix incorrectly assigned these
  pairs `r = -1`, giving them all distance 2.

  A second backend audit on 2026-10-06 used complete Pearson correlations with
  zero cross-products for disjoint pairs. The same 1,898-neuron cohort, MOs
  exclusion, 25 µm grid, Ward linkage, k=5, and `1 - r` distance produced cluster
  sizes 206, 2, 511, 301, and 878. After optimal cluster-label matching,
  545/1,898 neurons (28.71%) changed assignment; adjusted Rand index was 0.5576.
  All previously computed correlations for overlapping pairs were unchanged
  at float32 precision. Corrected disjoint-pair correlations ranged from
  -0.00301638 to -0.00000238 over 5,041,328 occupied voxels. No neuron had zero
  variance. These backend checks do not verify anatomical cluster quality or
  the manual rendering workflow; the new zero-variance UI checks are **Not run**
  in napari.

  The selectable-policy workflows in steps 5, 6, 10, and 12 are **Not run**
  manually (added 2026-10-06). A backend rerun on that date reproduced both
  saved MOs baselines with the same 1,898 neurons, 25 µm atlas, MOs exclusion
  at 0%, Ward linkage, and k=5: both matrices were bit-identical at float32
  precision, and each mode's assignments matched its own baseline completely
  after label alignment (adjusted Rand index 1.0). Automated tests cover real
  Qt checkbox defaults, visibility and disabled state, request snapshots,
  policy-specific numerical behavior, and metadata persistence through
  assignment/project and workbook exports. These do not establish a manual
  napari pass or verify anatomical cluster quality.

  Automated tests cover rule validation and metadata, mask unions and
  precedence, exclusion-only out-of-atlas behavior, per-rule soma thresholds
  keyed by `file_id`, CCFv3 and flatmap voxel filtering, flatmap soma exclusion,
  exact preflight counts, unclustered neurons, and legacy inclusion adapters.
  Regression coverage also checks nested direct selections, complete boundary
  voxels on all three axes with unequal resolutions, and a synthetic bilateral
  MOs challenge through preflight and the correlation worker. The latter
  compares exclusion with a separately filtered projection-only Parquet under
  Ward and average linkage, both with and without a root Include rule.
  Pearson regression tests compare every pair against NumPy, check file scope
  and unused mask voxels, reject incomplete/nonfinite matrices, and verify
  zero-variance omissions, worker errors, user messages, and export provenance.

### UC-019: Filter Voxel Correlation by Node Type, Dendrite-Label Coverage, or Soma Distance

**Capability**

The user can restrict which morphology nodes contribute to **Voxel
Correlation** without changing the source Parquet or the Selected Neurons
table. Node types can be included or excluded explicitly. For mixed-annotation
datasets, a button can retain only neurons that contain at least one basal or
apical dendrite label. As an independent geometric fallback, nodes at or within
a physical radius of each neuron's soma centroid can be excluded before CCFv3
voxelization or flatmap binning.

These controls do not establish biological compartment identity. Type `2`
means axon-typed, not verified axon, and some source neurons have dendritic
projections typed `2`. Finding one type `3` or `4` node proves only that a
neuron contains a dendrite label; it does not prove every dendrite was labelled
correctly. Soma distance is likewise a geometric proxy that can remove proximal
axon and retain dendrites extending beyond the chosen radius.

**Prerequisites**

- Load an Allen mouse atlas and a neuron Parquet with valid `file_id`, `type`,
  and CCFv3 `x`, `y`, and `z` columns.
- Include at least three neurons. At least one should contain type `3` or `4`
  nodes, one should contain only soma plus axon-typed or undefined morphology,
  and one should contain no valid soma node for the missing-soma check.
- Include a node exactly on a chosen soma-distance boundary and nodes just
  inside and outside it.
- For Flat map + Depth checks, use a version-3 Parquet containing valid shaped
  or square flatmap and depth columns.
- Confirm the expected source annotation policy independently before treating
  any type-filtered result as an axon-only biological result.

**Steps and expected results**

1. **Action:** Open **Analysis** > **Clustering**, choose **Voxel Correlation**,
   and expand **Voxel Node Filters**.
   **Expected:** **Node-type filter** defaults to **Off**. The soma-distance
   option is unchecked, no dendrite-label cohort restriction is active, and
   clustering with these defaults follows the prior unfiltered behavior. The
   section hides for **Soma Location** and returns with its values intact when
   **Voxel Correlation** is restored.
2. **Action:** Inspect the node-type choices.
   **Expected:** Only numeric `type` values represented in the loaded Parquet
   appear. Standard values have readable names, type `2` is labelled
   **Axon-typed (type 2)**, and nonstandard values appear as **Type N**. The
   visible caution explains that labels must be verified and that type `0` or
   type `2` can contain dendrites.
3. **Action:** Select **Include selected**, choose **Axon-typed (type 2)**, and
   run CCFv3 voxel correlation. Repeat using **Exclude selected** with **Soma**
   and every represented dendrite type.
   **Expected:** The first run uses only type `2` rows. The second removes the
   explicitly selected types but retains other represented and missing types.
   The exact preflight count and large-run warning, if shown, use the surviving
   rows. A run leaving fewer than two neurons with usable nodes stops without
   creating an assignment.
4. **Action:** Click **Find and exclude neurons lacking dendrite labels**.
   **Expected:** A background scan examines the complete morphology of every
   neuron in the active **Input neurons** scope, grouping by `file_id` rather
   than `neuron_id`. It reports retained and excluded neuron counts and
   activates the restriction only when at least one neuron contains a
   represented type `3` or `4`. Region, node-type, and coordinate filters do
   not hide dendrite labels from this whole-neuron check.
5. **Action:** Run voxel correlation with the dendrite-label restriction active,
   then click **Clear restriction** and rerun.
   **Expected:** Neurons lacking type `3` or `4` are unclustered in the first
   run rather than deleted from the table. Clearing restores them to the input
   cohort. Changing **Input neurons** clears the scanned restriction and asks
   for a new scope-specific scan.
6. **Action:** Enable **Exclude nodes within soma distance**, enter a test
   radius in microns, turn the node-type filter **Off**, and run CCFv3 voxel
   correlation.
   **Expected:** Each soma centroid is averaged from all finite type `1` rows
   in that `file_id`. Nodes whose raw CCFv3 Euclidean distance is less than or
   equal to the radius are excluded; nodes just outside remain. A neuron with
   no valid soma is unclustered and counted in exported provenance. The
   geometric-proxy warning remains visible.
7. **Action:** Enable both a node-type rule and soma-distance exclusion, with
   the dendrite-label restriction active, then run again.
   **Expected:** The three restrictions compose: a row contributes only when
   its neuron passes the whole-neuron coverage rule, its node type passes the
   include/exclude rule, and its distance is greater than the chosen radius.
   Anatomical Region Filters also compose with these rules.
8. **Action:** Repeat steps 3, 5, and 7 in **Flat map + Depth**, both with and
   without **Ignore depth (flat map X/Y only)**.
   **Expected:** The same source rows survive as in CCFv3 before projection.
   Soma distance is always measured in raw CCFv3 XYZ microns, never distorted
   flatmap coordinates. Collapsing depth changes voxel identity but not the
   filtered source-node count.
9. **Action:** Save a project, a cluster workbook and a distance workbook.
   Inspect the run metadata and reopen the project.
   **Expected:** Provenance records the versioned node-type mode, numeric types
   and labels, dendrite-label codes and cohort counts, soma radius, inclusive
   exclusion boundary, CCFv3 micron coordinate space, valid/missing soma counts,
   and all existing region and flatmap settings. Restored assignments retain
   this provenance.

**Manual verification**

- Status: Not run
- Last verified: Never
- Notes: Automated tests cover dataset-backed choices, `file_id`-scoped
  dendrite coverage, duplicate display IDs, type include/exclude behavior,
  exact soma-distance boundaries, missing somas, combined filters, CCFv3 and
  flatmap agreement, preflight reuse, unclustered neurons, and metadata. Manual
  napari verification is still required for the warnings, background-scan
  interaction, visible status counts, and biological/geometric interpretation.

### UC-020: Find Neurons With Similar Voxel-Count Patterns

**Capability**

The user can search the loaded Parquet for neurons whose filtered CCFv3 or
flatmap-space voxel-count vectors are most similar to either one reference
neuron or the summed voxel-count vector of several reference neurons. Results
are ranked by the same **Pearson distance (1 - r)** used by Analysis
voxel-correlation clustering, where a lower value means a more similar spatial
count pattern.

The search can apply the same anatomical region, node-type, whole-neuron
dendrite-label coverage, and CCFv3 soma-distance filters as Analysis. In
**Flat map + Depth**, the user can choose a bilateral style and grid, retain
cortical depth or collapse it to compare flatmap X/Y footprints only, and
include or omit the depth `-1` plane. Search can evaluate the **Whole
Parquet**, **Current Table**, or **Selected Rows** candidate scope without
narrowing the reference catalog. Every completed Search automatically saves references and all ranked hits as a new set. References receive per-run reference tags; hits receive per-run rank tags. Earlier run tags and unrelated annotations remain. Candidate scope and numerical filters are retained in its recipe.

Version-2 Search CSVs include every reference as a rank-zero row and retain the
completed-run context needed to reproduce annotations and filtered heatmaps.
For CCFv3 results, Search can create one combined query heatmap and one heatmap
per selected or all ranked hits. The reference heatmap is fixed magenta so it
remains visually distinct. A reversed-hot mapping spans the observed
result-table distance range for hits, making the closest result white/yellow
and the farthest dark red while voxel count controls intensity. **Scored
Voxels** shows the exact filtered rows used by the distance calculation;
**Whole Neuron** instead shows all valid, in-atlas source voxels while retaining
the score-derived color. The separate **Apply Search Colors to Data** action is
available for both CCFv3 and flatmap results. It colors every matching reference
row magenta and every matching hit from the full result-table reversed-hot
distance mapping. This lets Flatmap's table-color rendering reuse the Search
palette. Missing Data rows are reported but are not added implicitly. CCFv3
heatmap actions remain disabled for flatmap results because those results were
not scored on a CCFv3 grid.

Node-type filtering retains the source-annotation cautions from Analysis. In
particular, type `2` means axon-typed rather than verified axon, and the extent
of dendritic projections mislabeled as type `2` has not been quantified.

**Prerequisites**

- Load an Allen mouse atlas and a neuron Parquet containing valid `file_id`,
  `neuron_id`, `subject`, `type`, and CCFv3 `x`, `y`, and `z` columns.
- To test flatmap Search, use a version-3 Parquet with bilateral shaped and/or
  square flatmap columns, shared depth columns, and canonical grid metadata.
- Include at least five neurons with overlapping and non-overlapping occupied
  voxels, plus one neuron that will have no usable nodes under a test filter.
- For the region hierarchy check, use a Parquet whose `region_id` values
  include at least two descendants of a parent that is not directly represented
  (for example, `FRP1`/`68` and `FRP2/3`/`667` under `FRP`/`184`). Record the
  parent and descendant IDs used if choosing a different branch.
- For the rank-tag sorting check, include at least 12 usable non-reference
  candidates so the Search results contain both single- and double-digit ranks.
- Include two neurons that share the same display `neuron_id` across different
  subjects so identity handling can be verified by `file_id`.
- Include at least one neuron with no valid soma for the soma-distance check.
- Populate **Data** > **Selected Neurons** with at least three possible
  reference or candidate neurons, and leave at least one Parquet neuron outside
  the table for scope-boundary checks.
- For the large-batch cancellation check, choose enough results that the
  displayed float32 volume estimate exceeds 1 GiB, or use a suitably large
  atlas. Do not continue unless that memory use is safe on the test system.

**Steps and expected results**

1. **Action:** Open **Search** before loading a Parquet or atlas, then load both
   prerequisites from **Data**.
   **Expected:** Search cannot run without its required data. After the Parquet
   and atlas load, the reference and filter controls become available.
2. **Action:** In **Search**, choose **Single neuron**, find a neuron in the
   searchable selector, and select it. Then select exactly one row in **Data** >
   **Selected Neurons** and test **Use selected Data row**.
   **Expected:** The whole-Parquet selector can match `file_id`, `subject`, or
   display `neuron_id`, but resolves the choice by `file_id`. Duplicate display
   IDs remain separate. The Data shortcut snapshots exactly one `file_id` and
   displays a readable reference summary. Selecting a different Data row
   afterward does not silently replace that captured reference.
3. **Action:** Set **Input neurons** to **Whole Parquet**, leave Region Filters
   and Voxel Node Filters empty, set **Top results** lower than the available
   candidate count, enter `Whole-source similarity` in **New set name
   (required)**, and click **Run Search**. Enter a fresh name before each later
   search; a blank or reused name blocks generation before preflight.
   **Expected:** Search runs in the background and returns at most the requested
   number of non-reference neurons. Rows are ordered by ascending **Pearson
   distance (1 - r)**, with `file_id` breaking ties. The results table defaults
   to ascending **Rank**, placing rank 1 at the top. The status reports scanned,
   usable, omitted, and returned neuron counts, names the resolved Whole
   Parquet scope and counts, and explains that lower is more similar.
4. **Action:** Repeat with **Current Table** and **Selected Rows**. Include a
   reference that is outside the chosen candidate scope, change the Data-table
   membership or selection immediately after starting a valid run, and also
   try an empty scope and a scope containing only references.
   **Expected:** Only the snapshotted scope members can become hits. The
   out-of-scope reference still supplies the complete query vector and never
   becomes a hit. Later table changes do not alter the running request or its
   result. Empty and reference-only scopes stop before background work with an
   actionable message. Changing scope clears only an active dendrite-label
   cohort restriction and asks for a new scan.
5. **Action:** Populate the Data table with the same candidate cohort, run
   Analysis voxel-correlation clustering with an explicit **Clustering name**, **All Set Members** and matching
   filters and **Nonoverlapping neurons use zero cross-product; zero-variance
   neurons excluded** checked in both tabs, and compare the reference neuron's
   exported distance row with Search.
   **Expected:** Every single-reference Search distance matches the
   corresponding Analysis distance. In CCFv3, pairs with no shared voxel use a
   zero cross-product in the Pearson formula rather than a fixed correlation.
   Candidates whose count vector has zero variance are omitted and counted in
   the status message. A constant aggregate reference stops the search with an
   explanation. Search CSV context records
   `missing_correlation_policy = zero_cross_product_omit_zero_variance` and the
   zero-variance candidate count. These updated CCFv3 checks are **Not run**
   manually; automated tests cover the distances, omissions, errors, and CSV
   provenance round trip. Repeat with the checkbox unchecked in both tabs:
   distances must still agree, but disjoint or undefined correlations become
   `-1` (distance `2`), constant candidates remain eligible, and a constant
   reference returns legacy distances. Legacy status must not report those
   constant candidates as omitted. CSV context records
   `use_corrected_pearson`, the implementation identifier, and both effective
   policies; legacy `missing_correlation_policy` is `pearson_r_minus_one`.
6. **Action:** With the version-3 Parquet loaded, change **Coordinate space**
   to **Flat map + Depth**, choose each available **Flatmap style**, set **Y
   bins**, **Depth bin (μm)**, and **Include depth -1 plane**, then run Search.
   Repeat with **Ignore depth (flat map X/Y only)** enabled. Run Analysis voxel
   correlation with the same input cohort and settings for comparison.
   **Expected:** **Flat map + Depth** is offered only for compatible Parquets.
   X-bin count is derived from each style's aspect ratio, so it is larger than
   Y and can differ between shaped and square styles. Each Search result
   matches the corresponding Analysis flatmap Pearson distance. Depth-aware
   runs distinguish laminar occupancy; ignoring depth collapses voxel identity
   to flatmap X/Y while depth validity and the `-1` choice still determine
   which nodes contribute. Status, CSV context, and annotation tags identify
   flatmap space, style, resolved X/Y grid, and depth mode. **Add Search
   Heatmaps** is disabled for flatmap results with an explanation directing the
   user to add the cohort to Data, click **Apply Search Colors to Data**, and
   inspect it in **Flatmap**. The color action remains enabled. Switching back
   to **CCFv3 Coordinates** restores the original CCFv3 heatmap controls and
   behavior. **Nonoverlapping neurons use zero cross-product; zero-variance
   neurons excluded** is visible only for CCFv3 Search, defaults to checked in
   a new widget session, retains its choice across space changes, and is
   independent of Analysis. Changing this option
   has no effect on flatmap calculations. It is disabled during preflight and
   Search execution and becomes available again after completion, error, or
   cancellation of the large-run prompt.
7. **Action:** Expand **Search Filters** and inspect both **Include** and
   **Exclude** trees. Compare the available hierarchy with **Analysis** >
   **Clustering** > **Region Filters** for the same atlas and Parquet. Search
   by the chosen parent's name and acronym, clear the search, then select that
   parent on **Include** and one represented child on **Exclude**. Set different
   dilation percentages and rerun. Clear the selections and verify that both
   rule tables empty.
   **Expected:** Both Search trees show represented regions and their ancestors,
   matching Analysis; unrelated branches are absent. Parents remain selectable
   even when their own IDs do not appear in the Parquet. A parent rule covers
   its represented descendants automatically. Include and Exclude selections
   and dilation values are independent. Included masks are unioned, exclusions
   win in overlaps, and the same filtered node rows contribute to both the
   reference and every candidate vector. A candidate with no surviving node is
   omitted and counted in the status rather than appearing with a fabricated
   score.
8. **Action:** Under **Voxel Node Filters**, test **Include selected** and
   **Exclude selected**, the dendrite-label cohort restriction, and **Exclude
   nodes within soma distance** both separately and together.
   **Expected:** The controls use the same labels, inclusive soma-distance
   boundary, whole-neuron coverage behavior, and warnings as Analysis. A
   candidate without a valid soma is omitted when soma distance is active.
   Neurons sharing a display `neuron_id` remain separate results.
9. **Action:** Select a reference that has no surviving node under the current
   filters, capture it, and run Search. Repeat with a reference that lacks a
   valid soma while soma-distance filtering is enabled.
   **Expected:** Search stops with an actionable message naming the unusable
   reference `file_id`; it never silently changes the requested sample.
10. **Action:** Select at least two Data rows, choose **Aggregate selected rows**,
   click **Use selected Data rows**, and run Search.
   **Expected:** Search reports the captured reference count, sums their
   filtered counts per voxel into one aggregate vector, omits all reference
   members from the result list, and returns one distance per candidate. Later
   Data-table selection changes do not affect the completed result.
11. **Action:** Complete Search and inspect Data and Sets without any append action.
    **Expected:** A new saved set contains every reference and hit. References
    have `Search <run identity>: reference`; hits have per-run `rank N` tags.
    Publication of membership and annotations is automatic and atomic.
12. **Action:** Repeat with other references/ranks; **Show Saved Search Set in
    Data**, then union/intersect it with another set or manually add neurons.
    **Expected:** Runs have distinct set/tag identities. Previous tags, notes,
    and clustering remain. Append actions are absent. Failed/cancelled Search
    publishes no partial population or annotations.
13. **Action:** With a CCFv3 result active, select several Search result rows
    and choose **Add Search
    Heatmaps** > **Scored Voxels** > **Selected Results + Reference**. Then
    repeat with **Whole Neuron**.
    **Expected:** Each request creates one magenta reference layer first,
    followed by one layer per selected hit in rank order. Layer names include
    the voxel mode, `Rank N`, and the exact displayed distance. **Scored
    Voxels** uses the completed run's immutable region and voxel-node filters;
    **Whole Neuron** bypasses those filters and displays all valid, in-atlas
    source voxels. Both modes retain score-derived result colors but do not
    change Data-table colors or membership. The Search layers are discoverable
    through the existing heatmap membership and tool controls.
14. **Action:** Compare close and distant result layers using the legend, then
    run aggregate-reference Search and choose either mode's **All Results +
    Reference**. Click **Apply Search Colors to Data**. In Flatmap, choose
    individual-neuron or vector coloring and project the cohort. Repeat the
    color action with an active flatmap-space Search result.
    **Expected:** The full result table's observed minimum and maximum distances
    are shown in the legend and span the visible result color range: the
    reference is magenta, the closest hit is white/yellow, and the farthest is
    dark red. Rendering only selected results retains that full-table scale,
    switching voxel mode does not change score-derived colors, and equal
    distances receive the same hottest color. Voxel counts control intensity.
    Aggregate mode creates one combined reference volume whose voxel counts are
    the sum of all reference members, not one layer per member. The explicit
    color action gives every matching aggregate-reference Data row the same
    magenta and maps all matching result rows using the full result-table
    domain, independent of Search coordinate space. Missing rows are counted
    but not added, unrelated rows retain their colors, and Flatmap inherits the
    transferred palette. If the estimated retained image data exceeds 1 GiB, a
    dialog defaults to **Cancel**; canceling creates no layer. An error after
    partial completion keeps completed layers and reports `completed/total`.
15. **Action:** Click **Save Results CSV...**, inspect the file, clear or replace
    the visible Search results, then click **Load Results CSV...** and reopen it.
    **Expected:** Every reference appears before the hits with
    `row_role=reference`, rank `0`, and an empty Pearson distance. Hits retain
    ranks `1..N`, exact `file_id`, display metadata, and distance. Every row has
    matching run-context JSON. Reference order, scope, filters, rank, and
    availability round trip. Loading does not alter Data until an explicit Add
    action is clicked, and reopened version-2 results can reproduce annotation
    and heatmap actions. Change **Nonoverlapping neurons use zero cross-product;
    zero-variance neurons excluded** after completing a run, then save and reopen
    its CSV: the results and status retain their recorded policy regardless of
    the current checkbox. Repeat
    with a historical CSV lacking policy metadata; its results remain
    unchanged and no policy is inferred or displayed.
16. **Action:** Reopen the version-2 CSV with a different Parquet loaded,
    including some but not all exported reference and result `file_id` values.
    Also open a release-1 Search CSV.
    **Expected:** Known IDs can be added. Unknown IDs remain visibly unavailable
    and are counted, but are never matched by `neuron_id` or added as the wrong
    neuron. A heatmap request involving any unavailable ID is blocked. A
    release-1 CSV still loads its results, but because it has no recoverable
    references or filter context, Search explains that heatmaps require a rerun.
17. **Action:** Try an empty Data selection, multiple rows in single mode, one
    row in aggregate mode, malformed CSV columns, duplicate CSV `file_id`
    values across either role, bad role/rank pairs, a non-empty reference
    distance, non-finite result distances, conflicting context JSON, and a
    version-2 heatmap with a mismatched atlas or resolution.
    **Expected:** Each invalid input produces a corrective message and leaves
    the prior Data-table membership and valid Search results unchanged.

**Manual verification**

- Status: Not run
  in step 12 confirmed by the user.
- Last verified: Never for the revised workflow
- Updated: 2026-12-03
- Notes: Releases 1, 2, and 3 implemented on 2026-09-22. Automated coverage includes
  single-reference parity with Analysis, aggregate vectors and heatmaps,
  `file_id` identity and scoped candidates, filtered-out references and
  candidates, version-1/version-2 CSV validation and availability, idempotent
  table metadata updates, annotation handoff, explicit CCFv3/flatmap
  Search-distance color transfer, distance-color/layer metadata, append
  semantics, flatmap rectangular-grid/depth-mode parity, and background
  workers. The remaining manual checks have not been confirmed.
- On 2026-10-06, the user confirmed manually that the similarity-search rank
  labels sort correctly in the Data table after the numeric-aware sorting fix.
- Region hierarchy checks in step 7: **Not run** (added 2026-10-06). Automated
  regression coverage checks ancestor visibility, parent-to-descendant
  resolution, and retention of independent rules and dilation on refresh.
- Both Pearson checkbox workflows in steps 5, 6, and 15: **Not run** manually
  (added 2026-10-06). Automated regressions cover both calculation policies,
  constant references/candidates, agreement with Analysis, immutable requests,
  real Qt controls, cancellation, CSV provenance, and recorded-result messages.

### UC-021: Build and Run a Compound Regional-Profile Query

**Capability**

One **Query** builder combines atlas/custom regions, regional-profile
measurements, masks, metadata, saved sets, and named clustering using nested
AND/OR/NOT. Every successful run saves a new set before display. Run Query
keeps current neuron annotations; historical regeneration is a separate action.

**Prerequisites**

- Create a project; load `isocortex_total_right_brainglobe_flatmap.parquet`
  and matching `allen_mouse_25um` v1.2. Record paths/source and atlas identities.
- Record independent memberships for MOs5 somas (ID `767`) and TH projections
  (ID `549`, descendants included), plus a native-grid mask from UC-028.
- Give controlled file IDs a unique `query-check` tag. For optional cluster/set
  criteria, record the assignment and set IDs from UC-007/027.
- Type 2 means axon-typed; source annotation defects have an unquantified extent.
  Compartment types alone do not establish a biological conclusion.

**Steps and expected results**

1. **Action:** Open Query before loading a source, then load the prerequisites.
   **Expected:** Feedback names missing inputs. A cleared root explicitly means
   all neurons in scope; an unfinished new rule blocks execution.
2. **Action:** In **Data → Project → Settings... → Display**, set **Query
   result colors** to **Color** and click **Save**. In **Query**, use
   **Add rule → Atlas region → Choose Regions… → Atlas Regions**,
   choose MOs5 and **Include child regions**, then confirm. Choose **Soma** and
   **Parquet superset**. Enter
   `MOs5 first run` in **New set name (required)** and click **Run Query / Create
   Set — Keep Current Annotations**. Use a fresh name before every later query
   in this workflow, including mask conditions.
   **Expected:** Blank names and existing names block execution. Each success
   saves a distinct set with its entered name. Data identifies its selected set.
   Membership is unique by
   file ID despite repeated display neuron IDs. Type exclusions are reported.
   The condition and query summary show `MOs5 + descendants`, using the
   selected acronym without listing numeric IDs or individual child regions.
   Turning off **Include child regions** removes the suffix. Saved-set query
   text and lineage details retain this compact form after reopening.
   The Data swatches follow the per-neuron palette, which repeats after
   256 file IDs.
3. Change **Query result colors** to **Gray** and choose **Cancel**.
   Reopen **Settings...**, verify **Color** is still selected, then choose
   **Gray** and **Save**. Verify that the current swatches stay unchanged.
   Repeat the first query with **Include child regions** as `MOs5 second run`.
   The same file IDs should now have gray swatches. Use **Sets → Recall Set**
   to verify each set restores its initial colors and keeps current tags and
   notes. Restore **Color** in **Settings...** and click **Save**.
4. **Action:** Click **Build Regional Profile**, cancel once with **Cancel
   Profile Build**, then complete a build.
   **Expected:** Visible progress remains responsive; cancellation preserves an
   earlier valid sidecar. Completion reports counts/time. Missing or incompatible
   profiles block profile conditions before publication.
5. **Action:** Add an **Advanced region query** rule: **Projection (all non-soma
   neurites)**, **Termini**, **> 0**, **Either**, TH with descendants through
   **Choose Regions…**. Keep **All rules (AND)**.
   **Expected:** Applicable controls and a readable expression describe both
   criteria, with `TH + descendants` for the TH selection. Different nodes of
   one neuron can satisfy different clauses.
   Switching to **Advanced region query** from another condition kind opens a
   complete editor without an exception. An unfinished region selection keeps
   Run Query disabled and leaves saved sets and Data membership unchanged.
   Both region query types offer **Atlas Regions** and **Custom Regions** tabs
   in **Choose Regions…**. Confirming uses the active tab's selection. Custom
   selections use exact terminal IDs without descendant expansion; reopening
   restores their tab and IDs. Cancelling preserves the rule and Reference.
6. **Action:** Add a group using **Any rule (OR)** with **Mask membership** and
   a **Neuron Annotations** Tags condition for `query-check`. Exercise **Duplicate**,
   **Duplicate group**, **NOT group**, and **Remove**.
   **Expected:** Each condition retains independent selections. OR branches
   evaluate over the full scope, and NOT complements that scope. Invalid
   references in any branch block execution even if another branch matches.
7. **Action:** Run with **Selected set** scope, then a known zero-match query.
   Cancel a run and change Data selection while another finishes.
   **Expected:** Each success saves a child, including an empty set. The parent
   remains available. Cancellation creates no partial set. A captured result
   still saves when Data changes, without replacing the newly chosen Data set.
8. **Action:** Use **Use Reference Selection** on a matching region condition,
   edit it, then **Show Regions in Reference**.
   **Expected:** Selection copying is explicit. Editing Query or Data previews
   does not otherwise change Reference overlays.
9. **Action:** Tag members of the saved result in Data with `TH termini`, recall
   its parent, then **Sets → Load Query** and run again in Query.
   **Expected:** Recall and the new run keep current tags, notes, and clustering,
   including annotations outside Data. Run start pins the current annotation
   revision. Older recipes remain unchanged. Spatial queries have no direct
   tag-in-place result action or Label action.
10. **Action:** Reopen and choose **Regenerate Set — Restore Historical
    Annotations**. Inspect/cancel its confirmation, then confirm a repeat. Test
    missing inputs, source changes, divergent reconstruction, and cancellation.
    **Expected:** The confirmation names target/source and destructive source-wide
    tags/notes/clustering restoration. Verification precedes replacement; failure
    or cancellation preserves current annotations, sets, and Data selection.

**Manual verification**

- Status: Not run
- Last verified: Never for the revised human workflow
- Updated: 2026-12-21
- Notes: Scripted desktop and automated evidence is recorded separately in
  COMPOUND_QUERY_VALIDATION.md. It does not mark this full human procedure passed.

### UC-022: Adjust Clustermap Contrast and Compare Color Scales

**Capability**

Analysis can stretch clustermap colors over a narrow range of distances while
preserving the numerical analysis. Automatic contrast uses the 1st and 99th
percentiles of finite distances between different neurons. Manual limits and
an optional lock allow comparisons between runs on the same color scale.
Preview and PNG export share the same resolved limits; clustering, dendrogram
order, assignments, and workbook/Parquet numerical exports remain unchanged.

**Prerequisites**

- Complete a clustering run with its distance matrix still available in the
  current session. Restored assignments without runtime matrices require a
  rerun before building or exporting a clustermap.
- For the MOs contrast example, use UC-018 step 11: the 1,898-neuron cohort in
  `isocortex_total_right_brainglobe_flatmap.parquet`, `allen_mouse_25um` v1.2,
  CCFv3 Voxel Correlation, no Include rules, MOs exclusion at 0%, Ward, k=5,
  no additional voxel node filters, and corrected Pearson enabled.
- Have a second clustering result using Pearson distance, and a CCFv3 Soma
  Location result using distance in micrometres, for the lock checks.

**Steps and expected results**

1. **Action:** Open **Analysis** > **Clustermap** after the MOs clustering run
   and click **Build Dendrogram**.
   **Expected:** **Auto contrast** is the default, and **Lock limits across
   runs** is unchecked. **Color minimum** and **Color maximum** show about
   `0.9916492772` and `1.001549363`. Within-cluster variation is visible instead
   of nearly uniform red. The colorbar shows actual distances and **Auto**;
   endpoint triangles indicate values outside the displayed range. Self-distance
   zeros do not influence automatic limits. Resizing retains the same limits.
2. **Action:** Click **Full range**, then **Auto contrast**.
   **Expected:** Full range includes the entire finite matrix, including its
   diagonal: approximately `0` to `1.003016353` for this MOs run. The plot
   returns to nearly uniform red. Auto contrast restores the percentile limits
   and stronger contrast. Neither action reruns clustering or changes labels.
3. **Action:** Enter `0.995` in **Color minimum** and `1.001` in **Color maximum**,
   pressing Enter or leaving each field to apply. Also try scientific notation.
   Then try blank text, `nan`, `inf`, equal bounds, and reversed bounds.
   **Expected:** Valid limits update an already built plot and identify the
   scale as **Manual contrast**. Invalid entries show an explanatory message
   while retaining the previous valid scale. Auto contrast and Full range also
   restore valid values in the fields. Focus changes without edits do not
   change the active scale or mode.
4. **Action:** With manual limits applied, check **Lock limits across runs**
   and run another Pearson clustering. Build its dendrogram, then switch to
   CCFv3 Soma Location and run clustering again.
   **Expected:** The second Pearson result retains exactly the locked limits
   and uses a manual scale. The metric change clears the lock, explains why,
   and computes fresh automatic limits. When unlocked, each new result starts
   in automatic mode. Selecting another live assignment follows these same
   rules, and the previous result's plot is cleared until rebuilt.
5. **Action:** Set manual limits, choose an export DPI, click **Save Dendrogram**,
   and compare the PNG with the preview. Repeat at another DPI and in automatic
   mode. Export a distance workbook as well.
   **Expected:** PNG colors, limits, mode, and endpoint extensions match the
   preview even when the number of rendered cells differs. Colorbar ticks
   distinguish small differences without rounding them all to `1`. The
   workbook retains the full original distances. Contrast choices are session
   display settings; reopening a project does not restore them.
6. **Action:** Test a result with identical finite off-diagonal distances, for
   example clustering exactly two usable neurons. Also test a result where
   percentiles coincide but some pairs have different distances.
   **Expected:** Identical pair distances receive one uniform color and an
   explanation that there is no contrast to stretch. Coincident percentiles
   with remaining variation fall back to the full off-diagonal range. Finite
   off-diagonal values alone determine automatic statistics.

**Manual verification**

- Status: Not run
- Last verified: Never
- Added: 2026-10-06
- Notes: Automated regressions cover numerical edge cases, unchanged analysis
  arrays, real Qt controls, invalid edits, cached statistics, lock/reset behavior,
  metric changes, and preview/export agreement. On 2026-10-06, full-range and
  automatic PNGs were generated and visually inspected from the saved corrected
  1,898-neuron MOs matrix with Ward k=5. Automatic limits were
  `0.9916492772102355–1.0015493631362915`, full limits were
  `0–1.0030163526535034`, and distances remained bit-identical. The automatic
  image revealed visible block structure and variation. This is an exported
  image check, not a manual napari workflow pass or biological validation.

### UC-023: Keep Region Surfaces Aligned When Transposing Axes

**Capability**

Region meshes follow the reference image's displayed axis order, including
meshes added after a transpose. Individual atlas regions, grouped Custom
Regions, the brain outline, and cached flatmap region surfaces use the same
compatibility fix for napari 0.9's surface slicing. Source coordinates, region
colors, and atlas resolution scaling remain unchanged.

**Prerequisites**

- Launch with `pixi run napari` and open **Neuron Navigator**.
- Load the cached `allen_mouse_25um` v1.2 atlas as in UC-001. No neuron Parquet
  is required for the CCF reference-layer checks.
- For the optional flatmap check, complete UC-003 and UC-004 and load the
  matching version-3 Parquet and region cache.
- Use ordinary clicks on napari's transpose button. Option/Alt-click applies
  a different operation to existing layer transforms and is outside this case.

**Steps and expected results**

1. **Action:** In **Reference**, choose **Atlas Regions** as **Reference Region Selection** and
   select `MOs`. In **Reference**, enable **Show template** and **Show selected
   region segmentation**. Start in 2D and click napari's transpose-axes button.
   **Expected:** The reference image and region segmentation transpose together.
2. **Action:** Enable **Show selected region meshes**.
   **Expected:** The viewer switches to 3D while retaining the chosen axis order.
   The MOs mesh lies over MOs in the template and segmentation. It does not
   retain the orientation from before the transpose.
3. **Action:** In 3D, use transpose and roll-axes to inspect all six axis orders.
   Enable **Show brain outline** while the view is transposed.
   **Expected:** The template, segmentation, MOs mesh, and whole-brain outline
   remain anatomically registered in every order. Atlas meshes are smoothed
   surfaces, so exact voxel-boundary coincidence is not required.
4. **Action:** Hide the MOs surface using its eye icon, transpose, and show it
   again. Turn **Show selected region meshes** off and on to recreate it. Change
   opacity and a region color through **Region Appearance** and **Apply**.
   **Expected:** Reappearing and recreated meshes have the current orientation;
   styling changes preserve registration and do not accumulate axis swaps.
5. **Action:** Switch to 2D, change the slice and displayed axes, then return
   to 3D. Repeat with a small **Custom Regions** selection as described in UC-006.
   **Expected:** Image and segmentation slicing remain normal. Grouped meshes
   align on return to 3D. A surface can be absent on a 2D slice that contains
   none of its triangles; this is native napari surface-slicing behavior.
6. **Action:** For a loaded flatmap cache, click **Show Region Labels** and
   **Show Region Surfaces** in the depth view. Transpose before creating surfaces, then
   transpose/roll with surfaces present. Repeat for shaped and square styles.
   **Expected:** Cached surfaces stay registered with the matching cached region
   labels and neuron layers. No cache rebuild or coordinate change is needed.

**Manual verification**

- Status: Not run
- Last verified: Never
- Added: 2026-10-07
- Notes: Automated coverage uses real napari layer models, synthetic atlas
  meshes, and materialized flatmap geometry. It includes every 3D permutation,
  2D/3D transitions, asynchronous response handling, unequal axis scales,
  visibility, and a simulated corrected upstream implementation. Automated
  checks do not establish completion of this interactive use case.
  On 2026-10-07, a separate scripted Qt/VisPy check passed all six axis orders
  in synchronous and asynchronous modes; screenshots of `allen_mouse_25um`
  MOs, a Custom MOs1/MOp1 layer-1 group, and the brain outline were inspected
  after transpose and roll. The complete button-driven workflow above remains
  unrun; details are recorded in the poster workflow's Step 8.

### UC-024: Report Cohort Neurite Coverage by Anatomical Region

**Capability**

The collapsible **Region Report** in **Analysis → Regional Analysis** summarizes neurite coverage,
cable length, and reconstructed childless non-soma termini for a selected
cohort. Its anatomical tree contains only regions with positive neurite node
count or cable length in the cohort, together with their grouping ancestors.
Expanded branches show individual direct-region contributions. Collapsing a
branch combines its direct label and retained descendants, deduplicating
neurons by `file_id`. Regions with only soma contributions appear in **Somas** and stay out of the neurite tree.

| Column | Meaning |
| --- | --- |
| Region | Atlas region name and acronym |
| Neurons present | Distinct cohort `file_id` values with positive neurite node count or cable length |
| Cohort present (%) | Neurons present divided by the entire selected cohort, times 100 |
| Total cable (mm) | Summed neurite cable length in micrometres, divided by 1,000 |
| Mean cable per cohort neuron (mm) | Total cable divided by the entire cohort, including zero contributions |
| Neurons with termini (%) | Distinct cohort neurons with at least one reconstructed terminus, divided by the entire cohort, times 100 |
| Total termini | Summed childless non-soma nodes |
| Neurite nodes | All non-soma nodes with a stored label in the reported region or group |
| Neurons with termini | Distinct files with at least one reconstructed terminus |
| Mean cable per contributing neuron (mm) | Total cable divided by neurons present, including node-only contributors |
| Cable-only neurons | Files with positive cable and no neurite nodes across the entire reported group and side |
| Region ID | Direct or grouping atlas structure ID |

All non-soma source node types contribute to these measurements. The report
does not separate axonal and dendritic compartments. Region `0` appears as
**Outside / unmapped**, independently of the atlas root.

Selecting report rows previews the union of their matching cohort neurons.
**Tag Neurons in Data** appends a separate **Region: acronym** tag for each
selected region that a neuron actually contributes to. Parent rows cover
retained descendants; **[direct]** rows cover their direct label only. Split
rows include the laterality in the tag, for example **Region: CP
(contralateral)**. This uses report membership by `file_id`, including
cable-only intersections, and preserves existing Tags, Notes, named clustering assignments,
colors, visibility, and Data row selection. Reapplying the same tag does not
create duplicates. Report selection alone does not change annotations.

**Prerequisites**

- Load `isocortex_total_right_brainglobe_flatmap.parquet` and its compatible
  `allen_mouse_25um` atlas, version `1.2`.
- Keep `isocortex_total_right_brainglobe_flatmap.region_profile.parquet` beside
  the source, or complete **Build Regional Profile** first. The profile is
  validated against the source and loaded atlas before report generation.
- Populate **Data** > **Selected Neurons**, for example with an Atlas Regions
  query. Include neurons with overlapping regional projections, neurons with
  contralateral contributions, and neurons that do not contribute to at least
  one represented region. Note the table's unique `file_id` cohort size.
- For an independent numerical check, sum the profile's `compartment = neurite`
  rows restricted to the same `file_id` cohort. Determine region presence from
  `node_count > 0 OR cable_length_um > 0`. Count termini-positive neurons from
  `terminus_count > 0`. Resolve grouping ancestors from atlas structure paths.

**Steps and expected results**

1. **Action:** Open **Analysis → Regional Analysis** and expand **Region Report**. Set **Cohort** to
   **All Set Members** and leave **Split by laterality** unchecked.
   **Expected:** The report updates in the background and names the cohort
   size. **Region Summary** shows the columns above and initially sorts **Cohort present
   (%)** descending within anatomical siblings. All branches start expanded.
   Grouping ancestors with no direct contribution show no separate direct row;
   no unrelated or soma-only regions appear.
2. **Action:** Compare a direct-region row with the independently restricted
   profile rows. Include a region crossed by an edge without a sampled node.
   **Expected:** Counts use distinct `file_id`, cable includes cable-only
   intersections, and both percentage denominators and the mean denominator
   are the entire cohort. A neuron absent from the region contributes zero.
   Counts and percentages sort numerically when their column headers are used.
3. **Action:** Collapse an anatomical branch containing several represented
   child regions. Expand it again, and try **Collapse All** and **Expand All**.
   **Expected:** A collapsed row shows combined measurements over the region's
   direct label and retained descendants. A neuron present in multiple children
   is counted once. Expanded grouping rows have blank numeric cells; a parent
   with its own contribution also has a **[direct]** child, keeping visible
   direct contributions separate from subtree totals. Outside/unmapped stays
   separate from the atlas root.
4. **Action:** Enable **Split by laterality**, then disable it.
   **Expected:** A **Laterality** column appears and separates soma-relative
   ipsilateral, contralateral, midline, and unknown contributions that actually
   exist. Each side retains the full cohort denominator. Disabling the option
   recombines sides and deduplicates neurons present on multiple sides.
5. **Action:** Expand **Exclude Regions**, search for a represented child
   region, and check it. Then exclude a parent and an overlapping child.
   **Expected:** The familiar clustering hierarchy picker offers exclusion
   only, without inclusion, dilation, or soma eligibility controls. Selected
   regions and their descendants contribute no cable, presence, or termini.
   Remaining parent totals are recomputed. Overlapping exclusions remove each
   contribution once. The cohort and all denominators stay unchanged. Excluded
   branches remain in the picker so they can be unchecked.
6. **Action:** In **Data**, select a smaller set of rows. Return to the report
   and choose **Selected rows**. Change the selected rows, then clear selection.
   **Expected:** The report follows the selected `file_id` cohort, independently
   of the independent Query scope. With no selected rows it clears and asks for a row
   selection. It never falls back to the full table. Table membership changes
   similarly update **All Set Members** reports; color-only edits do not regenerate
   measurements. Neuron tables, colors, and rendering are unchanged by reporting.
7. **Action:** Exclude every represented region, including Outside/unmapped
   if present. Clear the exclusions, and click **Refresh Report**.
   **Expected:** Complete exclusion produces an empty report with the original
   cohort size. Clearing exclusions restores contributions. A cohort with only
   soma nodes likewise has no neurite rows, without a division-by-zero failure.
8. **Action:** Try a missing or incompatible profile, then use **Build Regional
   Profile**. Change the source, atlas, or cohort while a report is running.
   **Expected:** Missing/incompatible inputs show an actionable report status
   and no stale measurements. A completed build refreshes the report. Older
   background results are discarded after context changes. A cohort containing
   file IDs absent from the profile produces an explicit error. Closing the
   plugin cancels pending report work.
9. **Action:** Switch napari between its dark and light themes while the
   populated report is open.
   **Expected:** Region labels and numeric cells stay readable on every row.
   Row backgrounds follow the active theme, including after switching themes.
10. **Action:** Select multiple report rows using the platform's multi-selection
    keys. Check the matching-neuron preview, then click **Tag Neurons in Data**.
    **Expected:** Data reveals **Tags** additively through **Columns**;
    other column choices are retained. Each matching neuron gets
    only the tags for the selected rows it contributes to. Neurons outside the
    report cohort and non-contributors retain their previous metadata. Existing
    Tags and other metadata are preserved. Clicking the action again does not duplicate
    tags. Save and reopen the project to check tag persistence.
11. **Action:** Repeat tagging with a collapsed parent, a **[direct]** row,
    laterality-specific rows, active exclusions, and a **Selected rows** cohort.
    Change the cohort after selecting report rows, before applying tags.
    **Expected:** Tag membership agrees with **Neurons present** for each row,
    respects exclusions and laterality, and distinguishes direct labels from
    descendants. Selecting a parent and child adds both tags to shared neurons
    without duplicate tags. Children hidden by a collapsed ancestor are not
    applied. Tagging retains Data row selection, so it does not change a
    **Selected rows** cohort. A changed cohort invalidates the report selection
    and disables tagging until current rows are selected again.

12. **Action:** Open **Somas**. Compare a cohort member's type-1 coordinates
    with the loaded atlas annotation at the voxel containing the point. Inspect
    the stored source region, hemisphere and the soma membership table. Toggle
    **Split by laterality** and exclude the soma region.
    **Expected:** One row per `file_id` shows the direct coordinate lookup,
    source ID and agreement status, physical hemisphere, position in µm,
    recorded radius and doubled diameter in raw SWC units, and count of
    immediate non-soma children. Zero is outside/unmapped. Missing values use
    a dash and a status or reason. Direct and aggregate soma counts use the
    original cohort and remain independent of process side and exclusions.
13. **Action:** In **Neuron Regions**, select a direct total and click
    **Show Connected Segments for Selected Total**. Compare the pieces against
    the total. Use **Previous** and **Next** for tables over 100 rows.
    **Expected:** Each row in the lower table identifies a connected portion by
    `file_id`, direct region, laterality and local segment ID. Cable in µm,
    stored node counts and full-tree termini reconcile to the selected total.
    Cable-only and node-only contributions remain explicit, including any
    node-label discrepancies. No cut generates a terminus. Browsing leaves
    Data selection, tags and layers unchanged.
14. **Action:** Inspect **Whole Neurons**, then exclude a region with positive
    cable and compare the same file in **Neuron Regions**. Repeat after
    changing the laterality mode.
    **Expected:** Whole cable, neurite nodes and reconstructed termini include
    all regions, including region zero. Exclusions reduce retained cable.
    Fractions compare the individual direct contribution to the whole neuron.
    An undefined percentage has a blank export cell and a reason. A neuron
    with only a soma still has a whole row with zero neurite measurements.
15. **Action:** Choose **Export Report…** twice, once with **Excel workbook**
    and once with **CSV and JSON**. Compare each output against the same
    on-screen report. Also cancel an export, then repeat while changing the
    cohort.
    **Expected:** Both formats have Metadata, RegionSummary, Somas, SomaRegions,
    WholeNeurons, NeuronRegions and NeuronSegments. The ZIP holds CSV tables
    and Metadata.json. Excel continues long tables on numbered sheets.
    Metadata records the input identity, cohort scope, atlas geometry,
    exclusions, measurements and units. Add only direct summary rows for
    regional totals. Never sum segment rows together with their regional
    total. Cancelling or invalidating the report preserves any prior file.
16. **Action:** On a temporary source copy, retain two files and change all
    type-1 nodes in one file to type 0. Mark one additional node in the other
    file as type 1. Load the copy without a sidecar and populate Data with
    both files. Open **Somas** and export the report.
    **Expected:** The rows show missing and multiple soma status. The report
    explains that regional measurements are unavailable. Only soma tables
    and metadata are exported. The regional profile builder still rejects
    these invalid trees.

For a numerical re-entry check, the synthetic atlas in
`tests/test_region_report_details.py` has x bands 11, 22, 22, 11 with 10 µm
spacing. File a runs from x = 5 to x = 35 at y = 10 and z = 15 µm. Its
single edge contributes two 5 µm segments to 11 and one 20 µm segment to
22. Excluding 22 keeps the two segments separate and the whole length at
30 µm. Its terminal carries stored label 33, producing a node-only row
with one terminus.

**Manual verification**

- Status: Not run
- Last verified: Never for the revised workflow
- Updated: 2026-12-21
- Added: 2026-10-27
- Notes: The complete interactive napari workflow above has not been exercised.
  Automated tests cover cohort denominators, duplicate display identifiers,
  direct and descendant aggregation, cable-only/node-only presence, laterality,
  unmapped regions, overlapping exclusions, and empty or missing cohorts. Qt
  tests cover table columns, numeric sorting, expand/collapse, exclusion-only
  controls, cohort changes, stale results, and background report execution.
  A backend audit on 2026-10-27 used all 18,621 neurons in the named profile:
  combined and laterality-split reports both preserved 1,818,485,456.545 µm of
  cable and 4,729,228 termini. A scripted napari-widget screenshot was inspected;
  this does not establish completion of the manual workflow above.
  Row-to-neuron tagging and metadata preservation were added on 2026-10-27;
  their complete manual workflow remains Not run.

### UC-025: Cluster MOs Neurons by Regional Neurite Profiles

**Capability**

**Analysis → Regional Analysis → Regional-Profile Clustering** clusters neurons by their regional
non-soma neurite profiles. Each row is one `file_id`; `neuron_id` is never the
identity. Each feature is a retained region/group and laterality bucket.
Absent contributions are zero. The initial modes are independent:

| Measurement | Feature values | Distance | Linkage |
| --- | --- | --- | --- |
| Neurite cable distribution | Summed `cable_length_um` | Cosine | Average |
| Regions reached | Binary presence: positive node count **or** cable length | Jaccard | Average |
| Reconstructed terminus distribution | Summed `terminus_count` | Cosine | Average |

Anatomical grouping uses direct atlas IDs or the outermost collapsed Region
Report branches. Each retained direct region contributes to one group only;
uncollapsed regions keep their own direct feature. Parent and child totals
are never included twice. Grouping choices are applied consistently across
laterality. Exclusions remove selected regions, their direct labels, and all
descendants without removing neurons from the input cohort. Region zero is
outside/unmapped, independent of the atlas root, and can also be excluded.

All measurements cover **neurites**, not a biological axon/dendrite partition.
Termini are reconstructed childless non-soma nodes from the complete source
graphs. Zero-feature neurons are excluded from distance computation, remain
unassigned, and are listed by `file_id` in **Zero-Feature Neurons (Excluded)**.
Labels and tags are never used as clustering inputs. Random forests, combined
measurement weights, and automatic biological class labels are outside this
first pass.

**Prerequisites**

- Load `isocortex_total_right_brainglobe_flatmap.parquet`, its matching
  `.region_profile.parquet` sidecar, and `allen_mouse_25um` version `1.2`.
  Build a compatible profile using UC-021 if necessary.
- In **Query**, use **Atlas region**, **Parquet superset**, **Soma** node types,
  and MOs (**Secondary motor area**, atlas ID `993`) with **Include child
  regions** to populate Data with an MOs soma cohort. Record the exact `file_id`
  membership. A backend-only audit of the named sidecar found 1,898 such neurons;
  this count is not a record of passing the manual UI workflow.
- Keep separately obtained IT-like/PT-like annotations keyed by `file_id`,
  with their source and annotation method recorded. Hold them aside for the
  initial clustering run; enter them as Data Tags only afterward.
  Use only the available annotated subset for overlay inspection and record
  the number of unlabelled neurons.

**Steps and expected results**

1. **Action:** Expand **Regional-Profile Clustering**. Set **Cohort scope** to
   **All Set Members**, **Measurement** to **Neurite cable distribution**,
   **Anatomical grouping** to **Direct atlas regions**, **Laterality** to
   **Separate sides (including midline / unknown)**, and **Requested clusters**
   to `5`. Leave the annotation overlay at **None**.
   **Expected:** Ipsilateral and contralateral features are distinct, with
   midline/unknown retained when present. The next-run cohort and pairwise
   memory estimate are visible. The working estimate covers distance/feature
   buffers and an isolated linkage process; existing app/atlas memory is
   additional. No class labels are requested or inferred.
2. **Action:** In this section's **Exclude Regions**, search for MOs and check
   it, then click **Run Regional Clustering** after entering a unique **Clustering name**.
   **Expected:** The profile is validated against source and atlas. MOs and its
   descendants contribute no features, including the direct MOs label. Other
   projections remain. Progress runs in the background. Memory is checked
   before allocating condensed distances; jobs over **Working memory limit**
   fail with an actionable message. A successful run records the full input
   cohort, used features, exclusions, source/atlas identities, metric, linkage,
   requested cluster count, and zero-feature IDs.
3. **Action:** Inspect **Zero-Feature Neurons (Excluded)** and the completed
   heatmap. Toggle **Normalize heatmap rows (display only)**.
   **Expected:** All excluded IDs are listed, never silently assigned a cluster.
   The heatmap contains nonzero neurons in linkage leaf order, with a cluster
   strip and region/laterality columns. Normalization changes only the display
   to within-neuron fractions; stored cable/terminus vectors and assignments
   are unchanged. Binary reached features stay binary. Too few nonzero neurons
   for the requested count produce an explicit error with the zero list retained.
4. **Action:** Choose **Cluster 1** in **Inspect cluster** or click its heatmap
   rows, then choose another cluster.
   **Expected:** Its neurons are selected by `file_id` in Data, row filters are
   cleared so members can be exposed, and Region Report switches to **Selected
   rows** with the same exclusions. The current heatmap retains the completed
   input snapshot. Changing selection only changes the next-run cohort when
   **Cohort scope** is **Selected rows**. Named assignments appear in Data's
   existing assignment registry and cluster columns, including unassigned zeros.
5. **Action:** Enter a descriptive neuron-list name and click **Save & Tag Neuron List...**.
   Save a JSON file. Also use **Save Clustering Result...** to save an NPZ.
   **Expected:** JSON contains the selected cluster's `file_id` membership and
   clustering provenance. The list name is added as a tag to current matching
   Data rows; existing Tags, Notes, and table membership are retained. NPZ contains raw
   nonzero feature rows, file IDs, assignments, linkage, leaf order, and JSON
   provenance, including zero-feature IDs and the full original cohort. The NPZ
   can be read with `numpy.load(..., allow_pickle=False)`; no pickle is needed.
   Save/reopen a project to verify assignment settings, feature definitions,
   cohorts, unassigned IDs, and tags persist. Runtime heatmaps can be
   regenerated from the recorded configuration; project assignment storage
   does not embed the complete runtime matrix.
6. **Action:** Return to Region Report, collapse anatomical branches to the
   desired groups, and choose **Collapsed Region Report groups** for a new run.
   Try a parent and previously collapsed child, then exclude a child region.
   **Expected:** The outermost collapsed group takes precedence. Each retained
   direct contribution is allocated once; excluded children disappear from
   group totals. A direct-parent label and its descendants are combined only
   when that parent is a chosen grouping root. If no branches are collapsed,
   the grouping is direct. Feature definitions record their exact direct IDs.
7. **Action:** Run **Regions reached** and **Reconstructed terminus distribution**
   separately with the same cohort and settings. Include a cable-only regional
   intersection in an independent spot check.
   **Expected:** Reached is binary Jaccard and counts cable-only intersections.
   Termini uses reconstructed counts and cosine. Both use average linkage, and
   feature-zero exclusions can differ by mode. Each run has a separate explicitly named
   assignment with its own definitions; no measurement weighting is applied.
8. **Action:** Select a smaller Data cohort and run using **Selected rows**.
   Exercise **Cancel Clustering** during distance computation and linkage.
   Change the cohort or loaded source/atlas during a run.
   **Expected:** Input membership is captured by `file_id`. Cancellation stops
   the job, terminates active linkage work, cleans temporary files, and publishes
   no partial assignment. Cohort changes during a run cancel that snapshot;
   source/atlas changes discard stale results. Earlier saved assignments remain.
9. **Action:** After completing a run, enter separately obtained IT-like/PT-like
   annotations as **Tags** in Data, using **Columns** to reveal Tags. Choose
   **Overlay Data annotations: Tags** and **Refresh Overlay**.
   **Expected:** A categorical strip and cluster-by-annotation count table
   support inspecting agreement and unlabelled coverage. Raw feature vectors,
   distances, cluster assignments, and input settings are unchanged. No IT/PT
   labels were used to select features, optimize clusters, or name biological
   classes automatically. Agreement is a **consistency check**, not independent
   biological validation. Record annotation provenance and any manual choices
   of grouping, exclusions, mode, or cluster count made after viewing labels.

**Manual verification**

- Status: Not run
- Last verified: Never for the revised workflow
- Updated: 2026-12-16
- Added: 2026-10-27
- Notes: The MOs workflow and IT-like/PT-like overlay have not been exercised
  manually in napari. Synthetic backend and Qt checks do not establish manual
  verification or biological validation. Backend-only five-cluster runs over the
  named 1,898-neuron MOs soma cohort with MOs excluded found 1,142 cable features
  and zero zero-feature neurons, 1,160 reached features and zero zero-feature
  neurons, and 1,051 terminus features with one zero-feature neuron. The default
  separate-laterality working estimates were about 165–169 MiB, below the
  512 MiB default limit. All three average-linkage runs completed and exported
  their raw features and provenance. These are backend measurements, not class-agreement
  results. Focused automated checks cover aggregation, identity, zero filling,
  intersection semantics, grouping, exclusions, distances, zero neurons,
  cancellation, memory guards, persistence, and post hoc overlay isolation.

### UC-026: Tag Data Neurons and Build Queries with Chosen Columns

**Capability**

Preview metadata/membership filters within the selected saved set. **Apply Filter / Create Set** or **Create New Set** commits a child; previews do not save populations. Spatial criteria are available in Query. Choose visible columns independently. Tags support categorical annotation. Tag editing, deleting,
undoing, and recoloring use explicit action scopes and preserve neuron identity.

**Prerequisites**

- Load `isocortex_total_right_brainglobe_flatmap.parquet` and its compatible
  atlas. Populate Data using the MOs5 soma query in UC-021. Record its actual
  source path, atlas, cohort count, and three distinct `file_id` values A/B/C.
- Include repeated displayed neuron names across subjects when available;
  all actions must still address the complete `file_id`.
- Use unique test tags `ui-check-TH`, `ui-check-CP`, and `ui-check-keep`; ensure
  no other Data row has them. Record and preserve pre-existing annotations.
- For cluster combinations, create named assignments using UC-007 and record
  their membership. Use a selected-row run if Unclustered coverage is needed.

**Steps and expected results**

1. **Action:** Open **Columns** and check **Tags** and **Notes**.
   Independently toggle visibility, added-state, heatmap, color, neuron-name,
   and any named clustering columns.
   **Expected:** Checkboxes show exactly which columns are visible and the
   dropdown stays open across changes. There is no preset Table view selector
   and no Label or Group annotation field. Row membership and scene visibility do not
   change with column choices.
2. **Action:** Through Tags cells, give A `ui-check-TH, ui-check-keep`, B
   `ui-check-CP`, and C `ui-check-TH`, retaining existing tags. In A's Notes
   enter the unique text `review this controlled trace`.
   **Expected:** Metadata stays attached to the right `file_id` after sorting.
   Inline tag edits refresh the query's available values.
3. **Action:** Click **Add rule**, select **Tags → Has any**, and check
   `ui-check-TH` and `ui-check-CP` under **Values**. Change to **Has all**.
   **Expected:** Has any matches A/B/C. Has all matches zero controlled rows.
   **Has exactly** compares the neuron's complete tag set, including pre-existing
   tags. **Is empty** reports genuinely untagged neurons; it does not mean that
   the current selection is unrestricted.
4. **Action:** Use **Match All rules (AND)** with a TH tag condition and a
   **Tag count → At least** condition. Exercise **Add group**, **Any rule (OR)**,
   **Has none**, and **Remove**.
   **Expected:** Grouping and exclusions combine as displayed. Counts refer
   to distinct tags. Removing one rule retains the others. Zero matches show
   an explicit empty result without removing cohort rows.
5. **Action:** Choose **Search in: Notes** and search for `controlled trace`.
   Hide Notes and change other column choices. Turn **Regex** on and replace
   the search with `^review.*trace$`. Replace it with `[` once, then correct it.
   Choose **Tags** and try `^ui-check-(TH|CP)$`. Finally click **Clear query**.
   **Expected:** A matches the Notes text and valid Notes pattern even while
   Notes is hidden. The Tags pattern matches the exact controlled TH/CP tags
   on A/B/C, intersected with the structured rules. Regex matches each tag
   separately and ignores case. `[` shows an invalid-pattern message and zero
   results while retaining the full cohort and query for repair. Search only
   examines the chosen identifiers/annotations, excluding Subject, clustering
   names, and numbers. Subject is absent from the search-field dropdown and
   combined Identifiers and annotations search. Clear query removes every rule
   and search term, resets Search in
   to Neuron name / File ID and Regex to off, restores the cohort count, and
   retains column choices.
6. **Action:** Add Cluster conditions identifying two different named runs.
   Change the active **Cluster assignment** below the table without changing
   those rules. If available, add **Manual heatmap membership** and choose its
   source.
   **Expected:** The query's run identities remain fixed. Manual heatmap
   membership is visible as a rule with captured source IDs. No extra hidden
   cluster or heatmap filter changes the matching cohort.
7. **Action:** Clear the query. Sort by Tags, select A and B, type
   `Reviewed manually, Keep` in **Add tags**, and click **Apply to Selected Rows**.
   Repeat using Enter. Try blank input and an empty selection.
   **Expected:** Only selected visible rows gain tags, with no duplicates.
   Existing Tags, Notes, colors, and assignments remain. Empty input or
   selection starts no update. Required metadata columns are revealed without
   replacing the user's other column choices.
8. **Action:** Expand **Tag Tools**. Select tags under **Tags to edit**, choose
   each **Tag action scope** in turn, and click **Delete Checked Tags**. Add a
   different tag, then click **Undo Tag Deletion**.
   **Expected:** **Displayed rows**, **Selected rows**, and **Entire table**
   affect only their stated scope. Editing choices do not themselves filter
   the table. Deletion uses exact tag names; undo restores removed tags while
   retaining tags added since deletion. Replacing the Data cohort clears undo.
9. **Action:** In **Cluster Membership Tags**, choose a named clustering column,
   choose one or several clusters, and click **Tag Cluster Members**.
   **Expected:** Matching neurons in the chosen action scope gain their own
   `<run name>: Cluster <number>` tag. The chosen source can differ from the
   active assignment. Other metadata and nonmembers remain unchanged. These
   tags record membership at application time.
10. **Action:** Use **Color by Tag Combination** and **Set Color...**, exercising
    each action scope and cancelling the color dialog once.
    **Expected:** Equal complete tag combinations get equal colors, untagged
    neurons are gray, and the legend describes the last application. A chosen
    color affects only the action scope. Cancellation changes nothing.
11. **Action:** Save and reload a project containing
    a restrictive query, a chosen search field with Regex enabled, and some
    hidden columns.
    **Expected:** The entire saved Data cohort returns, including hidden and
    unselected rows, with annotations, query, search field/pattern/mode, and
    column choices intact. Saving while a reference is missing retains that
    invalid definition for repair.

**Manual verification**

- Status: Not run
- Last verified: Never for the revised workflow
- Updated: 2026-12-16
- Notes: Backend and real Qt regression checks cover identity, grouping,
  field-specific text/regex search, column independence, tag editing, and
  persistence. The complete
  revised workflow still requires an actual napari session.

### UC-027: Save Reproducible Neuron Set Revisions and Compare Spatial Regions

**Capability**

Require a name before generating and saving populations from queries,
committed filters, manual edits,
union/intersection/subtraction, and Search. Subtraction keeps the members of one
set that are absent from another. Recall loads members with current annotations.
Regeneration verifies historical recipes before destructive source-wide
annotation restoration. Set Lineage visualizes the durable population graph.
Deleted sets are hidden initially; **Show deleted sets** includes their retained
provenance for inspection.

**Prerequisites**

- Complete UC-021's MOs5 query on the canonical source and matching atlas.
  Record the source identity and original set ID/revision.
- Choose distinct file IDs A/B/C. Give A `set-check-TH` and `set-check-CP`,
  B only TH, C only CP. Ensure no other source neurons have these controlled
  tags; retain unrelated annotations. Repeated display IDs are useful controls.
- Use a fresh project or copy for destructive regeneration checks.

**Required naming**

- Before every Query run, including atlas/custom region, regional-profile, and
  mask queries, fill **New set name (required)**. Before **Run Search**, fill the
  Search field with the same label. In Data, enter **New set name** before
  **Apply Filter / Create Set** or **Sets → Create New Set**; both buttons use
  the same Data name field. Each generation needs a fresh name, even when its
  conditions repeat.
- Union, intersection, subtraction, adding/removing neurons, and saving
  displayed matches before clustering open **Name New Set**. Enter **New set
  name (required)** and click **Create Set**. **Cancel** creates nothing.
- For each route, first try an empty name and whitespace only. Generation must
  remain blocked and create no population or worker operation. Try an existing
  name with different capitalization; it must be rejected. A running query or
  Search reserves its name until it completes, fails, or is cancelled. Leading
  and trailing whitespace is trimmed; the chosen name is retained in Sets and
  provenance without an automatic numeric suffix. Recall and regeneration use
  their recorded sets and do not require naming a new set.

**Steps and expected results**

1. **Action:** Preview Data **Tags → Has all → set-check-TH**. Enter `TH set`
   in **New set name**, then expand **Sets** and **Create New Set**. Recall the
   original cohort and repeat for CP.
   **Expected:** Two saved children each have two members; the parent remains
   available. Preview edits alone create no population. **Apply Filter / Create
   Set** also commits a child. Update Set from Query and Clear Table are absent.
2. **Action:** Select TH and **Recall Set** or **Show Members**. Edit A's tags
   and note; recall another set containing A.
   **Expected:** Data loads full saved membership with current annotations and
   named assignments. Saved counts are unaffected by previews or tag edits.
3. **Action:** **Load Query**, edit/run it in Query, and **Rename Set…**. Repeat
   the query unchanged.
   **Expected:** Loading preserves the Data preview. Running uses current
   annotations and saves a distinct set ID. Renaming preserves membership/recipe.
4. **Action:** Multi-select TH and CP and click **Union Sets / Create Set**, then
   **Intersect Sets / Create Set**, naming each result in **Name New Set**.
   Test disjoint and cross-source inputs.
   **Expected:** Union is A/B/C, intersection is A. Empty intersections save
   valid sets. Different source revisions are rejected. Recipes retain all
   exact input revisions; no original membership changes.
5. **Action:** Multi-select TH and CP, click **Subtract Sets / Create Set**,
   choose `TH set − CP set` in **Subtract Sets**, and click **OK**. Name the result
   `TH only` in **Name New Set** and click **Create Set**. Select the
   original inputs again and repeat with `CP set − TH set`. Try **Cancel**, zero,
   one, and three selected sets, disjoint sets, sets with identical membership,
   an empty input, and inputs from different source revisions.
   **Expected:** TH − CP saves a new one-member set containing B; CP − TH
   contains C. The result loads in Data with current annotations. Subtraction
   compares full `file_id` values, including when display IDs repeat. Original
   memberships are unchanged. Disjoint inputs keep every member of the first
   set; identical inputs save a valid empty set. Empty − TH is empty; TH − empty
   retains TH. Cancel saves nothing; invalid selection counts and different
   source revisions report an error without changing membership. **View
   Provenance** preserves input order and both exact revisions; **Visualize Set
   Lineage** labels the input arrows `keep (A)` and `subtract (B)`. Reopen the
   project and regenerate the difference to recover the same members.
6. **Action:** Recall TH, select A, and **Remove Selected from Table**. Recall
   TH again, select B, and **Remove Unselected from Table**.
   **Expected:** Each action saves a child containing B and records exact removed
   file IDs and the parent revision. Scene layers remain independent.
7. **Action:** On TH choose **Add Neurons / Create Child Set**. Search for C by
   file ID/subject and also paste its full file ID twice. Test an invalid ID.
   **Expected:** Both inputs work; duplicates collapse and A/B/C form a child.
   Invalid input changes no population or annotations.
8. **Action:** **Create Set Heatmap** for TH/CP, blur and threshold into masks,
   then **Tools → Neuron Set Overlap → Compare Sets**. Test **Membership only**.
   **Expected:** Full saved membership is used independently of Data selection.
   Counts are 2/2, intersection 1, union 3, Jaccard 1/3, Dice 1/2. Spatial
   measurements depend separately on thresholds/grid; mismatched masks are
   rejected. New blur/threshold variants preserve earlier masks and layers.
9. **Action:** Make later tags/notes and a named clustering, including a neuron
   outside TH. Reopen and **Regenerate Set — Restore Historical Annotations**.
   Cancel once, then confirm.
   **Expected:** Confirmation names the target and destructive source-wide
   scope. Only successful verified replay restores old tags, notes, and
   assignments, including outside TH. Later annotations/assignments leave
   working state. Existing set identities/catalog survive; failure or cancelled
   replay preserves the preceding working state.
10. **Action:** In **Project History**, select a later annotation or clustering
    step and **Regenerate to This Point — Replace Current Annotations**.
    **Expected:** Any recorded step is available, including after set creation.
    Verified regeneration recovers the later working state from durable history.
11. **Action:** Recall the original cohort and create five different filter
    children. **Visualize Set Lineage** from its set controls; also open
    **View Provenance → Set Lineage**.
    **Expected:** Left-to-right source → recipe → parent set → five recipe/set
    branches render clearly. Counts/details match records; overlapping/empty
    subsets remain truthful. Scope/criterion arrows differ; combined sets show
    multiple parents and cluster criteria identify assignment revisions.
12. **Action:** Test **Fit Graph**, search, **Focus on Selected Set**, **Show
    Ancestors**, **Show Descendants**, **Expand Branch**, **Collapse Branch**, and
    **Project Overview**. Use **Show in Data**, rename a set, and refresh in both
    light/dark themes.
    **Expected:** Exact set references reach the controller, shared inputs stay
    identifiable, hidden counts update, and focus/expanded branches survive.
    Inspecting a recipe does not execute it.
13. **Action:** Recall a surviving set, select a different leaf set in **Sets**,
    and **Delete Set**. Keep Set Lineage open, then use **Project Overview**,
    search, and the branch controls. Enable **Show deleted sets**, inspect the
    deleted set, and disable the checkbox again. Repeat after deleting a parent
    of a surviving set; reopen the project and inspect lineage.
    **Expected:** The view refreshes automatically. With **Show deleted sets**
    off initially, deleted sets and branches used only by them stay hidden in
    all navigation modes. Current descendants remain visible; recipe details
    identify hidden deleted inputs rather than drawing a new parent connection.
    Enabling the checkbox restores the recorded graph, marks deleted sets gray
    with `[deleted]`, and preserves their recorded details. Their **Show in
    Data** and **Regenerate Set — Restore Historical Annotations** buttons are
    disabled. Disabling hides them again and clears a deleted selection. The
    checkbox choice survives refresh and saved view restoration. If every set
    is deleted, the initial view is empty (retained clustering may still
    appear); the history view still shows the recorded provenance.
14. **Action:** **Export Interactive HTML** and open it with networking disabled,
    once with **Show deleted sets** off and once with it on.
    Reopen the project and inspect lineage again.
    **Expected:** Export retains displayed scope, labels/details and navigation
    offline, including the checkbox choice. The history export lets the reader
    hide and show its included deleted sets. A current-only export omits deleted
    branches. Plugin host actions stay disabled in standalone HTML. Saved
    records rebuild lineage without scanning source nodes.

**Manual verification**

- Status: Not run
- Last verified: Never for the revised human workflow
- Updated: 2026-12-17
- Notes: Canonical-source scripted desktop acceptance and native light/dark
  rendering evidence are recorded separately in COMPOUND_QUERY_VALIDATION.md.
  Automated subtraction checks cover direction, empty results, repeated display
  IDs, cancellation, invalid inputs, lineage roles, and regeneration after
  reopening without cached Data states. The subtraction workflow has not been
  manually exercised in napari.
  Scripted desktop WebEngine checks on 2026-12-17 passed deletion refresh,
  visibility toggling, all navigation modes, deleted-parent notes, an empty
  catalog, view restoration, and offline export. Graph and durable-project
  tests cover retained deletion records after reopening. These checks do not
  mark the complete manual workflow as passed.
  Required-name regression checks cover Query and mask inputs, filter commits,
  Search before preflight, set operations, naming cancellation, whitespace,
  duplicate and pending names, and keeping explicit names in saved recipes.
  The revised naming workflow has not been manually exercised in napari.
  Repeat with a new destination:
  `pixi run python scripts/verify_set_recipe_workflow.py --source isocortex_total_right_brainglobe_flatmap.parquet --output /private/tmp/compound-set-check`.

### UC-028: Register a Loaded TIF or Import a NRRD as an Atlas Query Mask

**Capability**

Register an existing 3D Image or Labels layer for Query mask conditions. This
allows a saved TIF to be reused after restarting napari. Positive voxel values
are inside; zero and negative values are outside. Registration updates the
layer's mask metadata and retains its data and appearance without creating an
additional volume. Projects preserve the registration and original layer type.
The separate Mask Editor also imports binary and integer-label NRRDs using an
explicit coordinate interpretation and optional nearest-neighbor alignment.

**Prerequisites**

- Load a compatible neuron Parquet and atlas. For the supplied
  `isocortex_total_right_brainglobe_flatmap.parquet` and
  `Intersection Mask Blurred Set HB+MB Heatmap ∩ Mask Blurred Set TH Heatmap.tif`,
  use `allen_mouse_25um` and the native `(528, 320, 456)` voxel grid.
- Load the TIF into napari as a single 3D Image or Labels layer. The mask must
  already be registered to the atlas anatomically and have an identity layer
  transform. Matching array shape alone does not establish anatomical alignment.
- For failure checks, have a 2D image, a differently sized volume, and a copy
  with a nonidentity scale or translation available.

**Steps and expected results**

1. **Action:** Highlight the loaded TIF in napari's layer list. Open **Query**, add a rule, choose **Mask membership**, and click **Use Active Layer as Mask**.
   **Expected:** The same layer becomes available in the selector; select it explicitly for this condition. A status
   confirms registration. No additional layer or volume is created. All positive
   values, including integer labels greater than one, belong to the query mask.
2. **Action:** Inspect the mask summary, then choose **Search scope: Parquet superset** and **Node types: All node types**. Fill **New set name (required)** before **Run Query / Create Set — Keep Current Annotations**. Repeat with **Selected set**, another node-type selection, and a fresh set name.
   **Expected:** Every successful background query, including zero matches, saves a new set with pinned mask UUID/revision and exclusion policy. Source-neuron exclusions cannot be inferred from a standalone TIF;
   the summary states this when no source identities are recorded. Known source
   metadata on an existing generated mask is preserved when registering it.
3. **Action:** Click **Use Active Layer as Mask** again for the same layer.
   **Expected:** Registration is repeatable, without duplicating the layer or
   altering its data. Choose masks explicitly per condition; registration leaves other conditions unchanged.
4. **Action:** Try registering with no atlas or no active layer. Try a Points
   layer, a 2D/4D image, an incorrect grid shape, a transformed volume, or a layer
   recording a different atlas.
   **Expected:** A specific error appears and the incompatible layer is not
   registered. The grid error directs the user to match atlas resolution and
   reset transforms. No automatic resampling or anatomical registration occurs.
   The registration button is disabled during an active query/profile build.
5. **Action:** Save a project containing the imported mask, close, and reload it.
   **Expected:** The mask is available for Query conditions without registering
   it again. Image masks retain their Image type and original floating-point
   values; Labels masks retain their Labels type. The standalone TIF itself
   does not acquire plugin metadata or recover neuron-set provenance.
6. **Action:** Click **Open Mask Editor...**, select **Import**, and choose the
   coordinate interpretation and units. For an anatomically registered NRRD,
   check **I confirm this volume is anatomically registered to the selected
   atlas**, then **Import NRRD...**. For headerless data already matching the
   atlas, explicitly choose **Already on atlas grid (explicit native
   interpretation)**. For a different sampling grid, explicitly check **Align
   to Atlas Grid (nearest neighbor)**. Inspect the preview and click **Create
   Mask(s)**.
   **Expected:** Binary/label voxels and integer IDs are retained, including IDs
   above 255. The imported mask is a new saved layer, eligible for Query
   conditions only after verified native alignment. Missing directions, units,
   orientation, invalid dimensions, or unconfirmed registration give specific
   errors. Grid conversion does not perform anatomical image registration.
7. **Action:** Import with no atlas using complete supported anatomical header
   metadata; save and reopen the project. Load the matching atlas, confirm
   registration in **Import**, choose the saved source mask, and click **Align
   Selected Mask to Atlas Grid** followed by **Create Mask(s)**.
   **Expected:** The unaligned mask survives as an editor source but is absent
   from atlas query selection. Alignment creates another mask from saved voxels
   without requiring the original NRRD file to remain available.
8. **Action:** In **Data → Project → Settings... → Display**, check
   **Remove somas outside the Data table** (the default) and click **Save**.
   With a matching atlas, choose a region containing at least eight
   somas. Record the region, source, atlas, mask names and revisions, and
   expected `file_id` values. Use native masks A and B with overlapping
   membership, C disjoint from both, and a positive mask outside the cohort.
   Combine **Atlas region** and **Mask membership** with **All rules (AND)**,
   **Soma** and **Parquet superset**. Start with **Clear Layers → Both**.
   Run A, then use **Add Soma Only** for its members. Repeat A in **Gray**
   and B, C, the outside mask and B again in **Color**, following UC-021
   for the settings and giving each run a new name.
   **Expected:** The first query leaves the empty scene alone. After adding
   somas, each accepted result replaces the displayed somas and their slice
   projection. Compare colors to Data by `file_id`, including shared display
   IDs. The outside mask saves an empty set and removes all soma points.
   B brings back just its own somas. No reselection is needed.
9. **Action:** Repeat with **Selected set** scope, then cancel a running query
   or edit its mask. In another run, recall a different set before completion.
   **Expected:** The scoped result respects its input membership. Cancellation
   or a discarded result leaves the display intact. If a different set was
   recalled, a successful background result is saved without taking over Data
   or refreshing its somas.

**Automated reproduction for #192**

The offscreen widget test uses eight synthetic MOs neurons (fixture region
11), each with display ID `shared` and distinct file IDs `s1/shared` through
`s8/shared`. The grid is `(48, 32, 40)` at 1 µm. Soma x coordinates are
`10, 11, 14, 16, 20, 25, 31, 38` at y = 20 and z = 30. A covers the first
three somas, B covers 3–5, C covers 6–7 and the outside mask covers x = 44.
With hierarchical Ward soma clustering at both six and five clusters, the
original display kept 1–3 after B and showed three gray somas after zero
matches. The regression expects B to show 3–5 and zero matches to show none.
This fixture is independent of the desktop check above.

**Manual verification**

- Status: **Not run**
- Date recorded: **2026-12-04**
- Mask-result display steps added **2026-12-21**. Desktop status **Not run**.
- Notes: Real Qt tests exercise NRRD import/alignment and loaded Image/Labels TIFF registration, querying,
  source-provenance preservation, grid/type/atlas rejection, repeat registration,
  and float-image project persistence. The complete manual workflow remains to
  be exercised in napari.

### UC-029: Clear Neuron Traces and Somas Independently

**Capability**

In **Data** > **Selected Neurons**, **Clear Layers** opens a dropdown like
**Add Heatmap**. Choose **Neuron Traces**, **Soma**, or **Both** to clear that
category across the main scene, independently of table selection and filters.
Neuron Traces includes line/point traces and their 2D slice projection. Soma
includes soma labels/markers and their 2D slice projection; raw soma markers
within neuron point clouds are also suppressed. Clearing one category retains
the other category, so somas can be replaced using a new row selection while
keeping neuron traces. Atlas/reference layers, heatmaps, and Data rows remain.

**Prerequisites**

- Load `isocortex_total_right_brainglobe_flatmap.parquet`, or another neuron
  Parquet containing soma nodes and connected traces. Populate Data with at
  least three known `file_id` values and record their annotations and colors.
- Load an atlas/reference layer and create a separate heatmap using
  **Add Heatmap** so their preservation can be checked.
- Use **Visualization** > **Render Mode** > **Both** to exercise both neuron lines
  and point clouds. Keep **Show in 2D slices** enabled for projection checks.
- For the large saved-set regression, use a disposable copy of the external
  `/Users/lawrimorejg/nn_demo` project, its original canonical Parquet reference,
  and `allen_mouse_25um` version 1.2. The recorded project contains **MOs** (1,898
  members), **Soma 7 VC 4** (22), and **SS+Strd** (2,033). SS+Strd is disjoint
  from both other sets. The project/data files are not distributed with this
  repository; retain an equivalent fixture if that project is unavailable.

**Steps and expected results**

1. **Action:** Select two Data rows and click **Add Full Neurons**. Select a
   third row and click **Add Soma Only**. Open **Clear Layers**.
   **Expected:** The scene contains traces and somas for the first two neurons
   and a soma for the third. The menu lists **Neuron Traces**, **Soma**, and
   **Both**. Opening or dismissing it alone does not clear anything.
2. **Action:** Select just one row, or filter the table to a subset, then
   choose **Clear Layers** > **Neuron Traces**. Check 2D and 3D displays.
   **Expected:** All Data neuron line/point traces and their slice projection
   disappear. Soma labels/markers and their slice projection remain. Rows with
   retained somas still show **Added: Yes**. Table membership, annotations,
   selection, filters, reference layers, and heatmaps remain.
3. **Action:** Select just one neuron and click **Add Full Neurons**.
   **Expected:** That neuron's traces return. Other neurons retain their somas
   without having their cleared traces restored.
4. **Action:** Choose **Clear Layers** > **Soma**, inspect 2D and 3D, then
   change a retained neuron's color and toggle **Show in 2D slices**.
   **Expected:** Soma labels/markers and soma slice projections disappear,
   including raw soma-node markers within retained neuron point clouds. Traces
   remain. Recoloring or changing display mode does not restore cleared soma
   markers. Rows with retained traces still show **Added: Yes**; neurons with
   no remaining scene geometry show **Added: No**.
5. **Action:** Select exactly one Data row and click **Add Soma Only**.
   **Expected:** The soma layer contains only that selected neuron, with its
   soma slice projection. Other neurons' retained traces remain, and their
   cleared somas do not return. For a selected neuron that previously had full
   traces, **Add Soma Only** retains the existing behavior of switching that
   neuron to soma-only rendering.
6. **Action:** Choose **Clear Layers** > **Both**, then repeat each menu choice
   when no corresponding layers remain. Add neurons again afterward.
   **Expected:** Both clears all Data neuron geometry and both slice
   projections. Every row shows **Added: No**. The Data table, reference layers,
   and heatmaps remain. Repeating a clear causes no error, and neurons can be
   added again normally.
7. **Action:** Open the regression project copy, select **SS+Strd** in **Sets**,
   and click **Recall Set**. Select all 2,033 displayed rows and click **Add Soma
   Only**. Inspect **Project History**, then clear the somas and repeat.
   **Expected:** The loading indicator completes and **Soma Labels** contains
   the selected set's soma coordinates keyed by `file_id`. The **Added** column
   updates in one batch; scene/heatmap cell refreshes create no annotation-edit
   records. Set membership, tags and notes remain unchanged. A real subsequent
   tag/note edit still creates one saved annotation operation.
8. **Action:** Repeat the mask sequence in UC-028 with a mix of **Add Full
   Neurons** and **Add Soma Only**. Include traces both inside and outside B.
   Hide a matching neuron in Data. Record the trace colors and positions.
   Inspect **Soma Labels**, **Show in 2D slices** and **Added** in 2D and 3D.
   **Expected:** Trace geometry, colors and slice projections stay in place.
   Old soma selections disappear. Only matching somas with coordinates get
   markers, using the result colors from UC-021 and respecting visibility.
   Excluded raw soma markers stay hidden even inside retained point clouds.
   **Added** reflects remaining geometry. The reference, heatmap and masks
   remain intact. Project History shows no annotation edits from the refresh.
9. **Action:** Run the outside mask while somas are displayed. Choose
   **Clear Layers → Soma** before running B again. Repeat with **Both**.
   **Expected:** Neither run adds somas automatically. Clearing **Soma** keeps
   the traces, and **Both** leaves the neuron scene empty. Adding somas
   manually enables subsequent mask refreshes again.
10. **Action:** Use the overlapping A and B sets and disjoint C from UC-028.
    Start with **Remove somas outside the Data table** checked in
    **Data → Project → Settings... → Display**. Clear both layers, recall
    A, select its members and click **Add Soma Only**. Deselect one row
    while keeping another selected. Use **Sets → Recall Set** to switch to
    B, C and A. Repeat after running a new mask query for C.
    **Expected:** Deselecting a row dims its marker. Recalling B shows just
    the overlap with A. C shows no markers until its somas are added or its
    mask query runs. Recalling A brings back the original somas. Compare
    the visible markers in 2D and 3D by `file_id`.
11. **Action:** Clear both layers and add A's somas again. Uncheck
    **Remove somas outside the Data table** and click **Save**. Recall B,
    then run the mask query for B twice, followed by the outside mask.
    **Expected:** Recall keeps A's somas in place. Members of B take their
    Data colors and the other somas appear as white squares. Running B
    adds its new matches once. A zero-match query leaves all previously
    displayed somas as white squares. Neither mode adds markers to a scene
    with no active soma display.
12. **Action:** Under **Somas outside Data**, choose **Diamond** and a
    distinctive color. Try **Cancel**, then repeat with **Save**. Toggle
    **Show in 2D slices**, recall A, and reopen settings after restarting
    the plugin. Finally, restore the default square, white and checked
    settings and try **Clear Layers → Soma** followed by recall.
    **Expected:** Cancel leaves the previous style in place. Save updates the
    comparison markers immediately in both views. Returning neurons use
    their Data colors and circular markers. The settings persist across
    sessions. Explicit clearing prevents recall from restoring old somas.
    Changing these display preferences makes no annotation edits.

**Manual verification**

- Status: **Not run**
- Date recorded: **2026-11-12**
- Updated: **2026-12-21**. Desktop status for steps 8–9 **Not run**.
- Added **2026-12-22**. Desktop status for steps 10–12 **Not run**.
- Notes: Automated checks exercise the Qt menu, independent 2D/3D clearing,
  retained layers and table metadata, repeated clearing, raw soma suppression,
  and adding only selected somas or traces after a partial clear. The complete
  workflow has not been manually exercised in napari. The large saved-set
  regression was additionally reproduced and profiled in a visible scripted
  napari session on 2026-12-03 using a disposable project copy. The original
  program spent more than 180 seconds updating 22 Added cells, repeatedly
  recording empty annotation edits, before reaching the soma database query.
  With the fix, the same recalled SS+Strd set produced all 2,033 soma points in
  6.27 seconds under profiling; annotation-edit record counts stayed at 460
  before and after the action. Project opening/source verification (26.03 s)
  and set recall (15.12 s) were measured separately. Timings are local
  observations, not performance guarantees. The original project and Parquet
  were not edited. Evidence is in `/private/tmp/nn-demo-soma-3au_j8ps/`.
  A second fresh-copy run produced the same 2,033 soma points in 6.00 seconds,
  again without adding annotation-edit records, and closed the 3D viewer cleanly.
  Regression tests cover batched updates for 2,033 distinct file IDs sharing a
  displayed neuron ID and preservation of genuine inline tag/note persistence.
  The full automated suite passed with 1,828 passed and 9 skipped. The desktop
  reproduction also exposed and fixed a camera-orientation error when closing
  a 3D viewer after its final layer is removed; camera-model coverage includes
  that dimensionality transition.

### UC-030: Edit and Split 3D Masks in a Separate Window

**Capability**

Inspect, correct, and split a mask into independent saved masks. Connected
components separate disconnected objects; the atlas hemisphere boundary also
splits bilateral objects connected across the midline.

**Prerequisites**

- Open a project and its neuron Parquet. For anatomical splitting, load the
  matching atlas with hemisphere annotations.
- Have a registered native-grid mask with at least two objects. Include one
  component spanning several slices and a separate example with a thin bridge
  joining the hemispheres. Record the input layer names and voxel counts.
- The automated synthetic desktop setup can be generated with
  `pixi run python scripts/verify_mask_editor.py --output-dir <external folder>`.
  Its bridged mask is one connected object with an exact left/right partition.

**Steps and expected results**

1. **Action:** At the bottom of **Tools**, expand **Mask Editor**. Inspect
   **Masks in main window:** and the explanation below it, then click **Open
   Mask Editor...**. The button is also available in Histogram and Query.
   Collapse and expand **Mask Editor**, **Blur Generation**, **Neuron Set
   Overlap**, and **Region Isolation**.
   **Expected:** A separate napari window opens with source selection, slice/3D
   rendering, and editor controls. Clicking again raises the same window.
   The four Tools subsections start collapsed and toggle independently;
   **Heatmap Sources** stays visible without a collapse control.
   The mask list matches the editor's available sources and updates when masks
   are added, renamed, or removed. With no masks, it reads **No masks available
   in the main window.** The explanation says the editor opens in a separate
   window and **Create Mask(s)** imports edited masks as new main-window layers.
   Resize the editor to an ordinary window height (600–760 pixels). In **Masks**, use **Tool**
   to switch between **Objects**, **Morphology**, **Combine Masks**, **Allen
   Regions**, and **Import**, and scroll each tool's contents.
   **Expected:** **Source and labels**, **Tool**, the output name, **Create
   Mask(s)**, and **Discard All** remain accessible outside the tool's scroll
   area. **Source and labels** starts expanded and can be collapsed to make
   more room. **Advanced / grid details** starts collapsed and contains the
   memory budget and grid information. **Choose regions** in **Allen Regions**
   starts collapsed; expanding it reveals the region tree and region operations.
   **References** provides independent atlas display controls; see UC-033.
2. **Action:** Select **Source mask** and open **Label values**. For an imported
   integer-label mask, use a volume containing background `0` and at least two
   known positive values, such as `7` and `300`. Search and check multiple values,
   or use **Select all labels**. Click **Preview Editable Copy**.
   **Expected:** The searchable dropdown lists the positive values actually
   present in the selected mask, in numeric order, with every value checked by
   default. Zero is excluded. The dropdown stays open when toggling checkboxes;
   **Clear selection** makes preview actions request at least one label.
   Selecting another source refreshes the choices and selects all its values.
   Renaming preserves a subset; painting/erasing a source updates its choices.
   A binary mask offers only `1`; an empty mask reads **No nonzero labels**.
   With all values selected, an editable copy retains the original label IDs;
   a restricted selection produces a binary copy of only the checked values.
   In the editor's napari layer list, select the draft and select a positive
   **label** value in the layer controls. Click **Set label color…**, choose a
   specific color, and accept. Repeat and cancel the color dialog.
   **Expected:** Only the chosen label's display color changes. Other existing
   label colors and all voxels stay unchanged, and background `0` stays
   transparent. Cancelling leaves the palette unchanged. The button is disabled
   for background, source context, or an absent preview. Chosen colors survive
   **Create Mask(s)**, project reopening, and making a new editable copy.
   **Action:** Paint/erase using napari's Labels tools, enter an output name,
   then click **Create Mask(s)**.
   **Expected:** The draft changes independently. A new layer appears in the
   main viewer and is saved in the project; the source is unchanged. Renaming
   the source preserves its identity and selector checkmarks.
   Repeat with a binary dilation preview and paint label `2` before saving.
   The new label stays visible in the preview and saved layer, including after
   project reopening; saved foreground counts reflect the edited voxels.
3. **Action:** On **Objects**, choose **6 neighbors** and click **Find Objects**.
   Inspect the map and table; repeat with **18 neighbors** and **26 neighbors**.
   Select object rows, click **Preview Selected Objects**, then **Create Mask(s)**.
   **Expected:** Components are detected in 3D, including across slices.
   Connectivity controls edge/corner contacts. Distinct integer labels stay
   separate unless **Combine selected labels into binary foreground** is
   explicitly enabled. Only chosen objects become independent binary masks.
4. **Action:** Select the bridged bilateral source. Choose **Left / right (no
   reference)** and **Preview Hemisphere Split**, then **Create Mask(s)**.
   Repeat with **Ipsilateral to left** or **Ipsilateral to right**.
   **Expected:** Splitting works even though object detection finds one
   connected object. Outputs do not overlap, and their union equals the full
   source foreground. Anatomical side follows atlas hemisphere codes; relative
   names follow the chosen reference.
5. **Action:** Cancel an operation; edit/remove/transform its source during
   computation; switch projects; close/reopen the editor. Try a grid mismatch,
   absent hemisphere annotations, and an operation exceeding the memory budget.
   **Expected:** Cancelled/stale results cannot create final masks. Closing
   hides the reusable editor while active work continues. Source/project
   changes retain existing previews but disable saving stale results. Errors are specific;
   no objects are silently dropped or downsampled. More than 10,000 detected
   objects requires narrowing the input or refining the mask before display.
6. **Action:** Save/reopen the project and query the new masks in Query.
   **Expected:** Names, identities, integer voxels, alignment, source provenance,
   and edited results survive. Known source neurons remain eligible for the
   existing exclusion rule; missing provenance is reported explicitly.
7. **Action:** Translate, scale, or rotate a preview layer, then click **Create
   Mask(s)** and reopen the project. For a translated result, select it in the
   editor, confirm registration under **Import**, and click **Align Selected
   Mask to Atlas Grid**, then **Create Mask(s)** again.
   **Expected:** The saved/reopened layer retains the preview's complete
   transform and physical grid. A changed grid is unavailable for atlas
   queries until explicit alignment creates a new native-grid mask. Changes
   to a preview during saving discard that save without creating final masks.
8. **Action:** On macOS, display an editable preview, use the green window
   button to enter Full Screen, wait for the transition to finish, and close
   the editor using its native red close button. Reopen it with **Open Mask
   Editor...** and repeat three times, including once with an operation running.
   **Expected:** Closing exits Full Screen with the canvas intact and hides the
   native window completely. No frozen image or ghost window remains. The main
   viewer stays responsive and saved/source masks stay unchanged. Reopening
   shows the same editor, preview layers, painted labels, transforms, and output
   name. Active work continues while hidden; reopening during fullscreen exit
   cancels the pending hide.
9. **Action:** With unsaved edits and object/overlap results displayed, click
   **Discard All**, alongside **Create Mask(s)**. Repeat during an operation
   and during saving. Then click **Preview Editable Copy** again.
   **Expected:** Temporary editor layers, edits, pending outputs, result tables,
   and output name clear. Active work is cancelled without late results or a
   partial save appearing. Source and saved masks in the main viewer stay
   unchanged. The same editor window and canvas remain usable for a new preview.

**Manual verification**

- Status: **Partially verified** — fullscreen dismissal passed; complete workflow **Not run**
- Date recorded: **2026-12-07**
- Notes: Automated backend and real Qt tests cover splitting, editing, stale
  results, rollback, and persistence. An automated visible desktop script is
  supplied separately; the complete human workflow has not been exercised.
  Label/transform regression steps were added on 2026-12-07.
  Tools subsection layout checks were added on 2026-12-07; human verification
  of that layout is **Not run**.
  Label-value dropdown checks were added on 2026-12-07; human verification
  of those controls is **Not run**.
  Color-picker and compact editor layout checks were added on 2026-12-07;
  human verification of these controls is **Not run**.
  **Fullscreen dismissal failed on 2026-12-07 (user report):** Closing the mask
  editor while it is in macOS Full Screen leaves a frozen image/ghost window;
  Python keeps running. This is distinct from the Python crash seen during
  automated teardown. Step 8 records the manual regression; the other steps
  still require complete human verification.
  **Automated follow-up on 2026-12-07:** Closing now waits for completed native
  fullscreen exit and hides the editor, retaining the window, canvas, edits,
  and active work. Three native hide/reopen cycles verified the same window,
  canvas, draft, edited voxels, and transform. **Discard All** then cleared only
  temporary work, and another preview succeeded in that viewer. The main
  layers stayed unchanged.
  **User-confirmed retest on 2026-12-07:** Closing the fullscreen mask editor
  on macOS now works. This confirms the dismissal portion of step 8; manual
  verification of retained edits, active work, and **Discard All** is pending.

### UC-031: Create Morphological, Intersection, and Union Masks

**Capability**

Dilate or erode a mask and combine generated/imported masks without replacing
the inputs or requiring neuron-set membership.

**Prerequisites**

- Open a project/source and the **Mask Editor**. Use two compatible saved masks
  with both shared and exclusive foreground voxels, plus a disjoint mask.
- For physical morphology, use a calibrated orthogonal grid with known spacing.
  Keep a transformed copy for rejection checks. Record masks and parameters.

**Steps and expected results**

1. **Action:** Select a mask, open **Morphology**, choose **Iterations (voxels)**,
   and set **Iterations**. Choose connectivity under **Objects**, then click
   **Preview Dilation** or **Preview Erosion** and **Create Mask(s)**.
   **Expected:** A new binary mask contains the expected added/removed voxels.
   Erosion treats the outside of the volume as background. Multiple selected
   label IDs require explicit combination for binary morphology.
2. **Action:** Select **Physical radius (µm)** and test a radius on anisotropic
   voxels, including zero. Try an uncalibrated or sheared grid.
   **Expected:** Physical distance accounts for spacing; zero creates an
   independent unchanged result. Unsupported physical geometry explains the
   need to align/calibrate first. Region-query percentage dilation is unchanged.
3. **Action:** Under **Combine Masks**, select at least two sources and click
   **Preview Intersection** or **Preview Union**, then **Create Mask(s)**.
   Repeat with imported masks, disjoint masks, and three inputs.
   **Expected:** **Label values** lists the union of positive integer values
   present in the selected masks; checked values apply to every input. All
   values are selected initially. Foreground is finite positive voxels or
   explicitly checked labels. Intersection retains shared voxels; union retains
   any included voxels. Empty outputs are identified. Inputs stay unchanged and
   queries do not require set membership.
4. **Action:** Repeat an operation under the same output name. Try mismatched
   shapes, origins, scales, rotations, and frames; cancel a job; reopen the project.
   **Expected:** New identities/names preserve earlier results. Incompatible
   grids are rejected without automatic resampling. Cancel leaves no final
   outputs; successful results survive project restoration.

**Manual verification**

- Status: **Not run**
- Date recorded: **2026-12-04**
- Notes: Exact synthetic array tests cover morphology, empty results,
  connectivity, Boolean operations, transform validation, and cancellation.
  Label-value dropdown checks were added on 2026-12-07 and remain **Not run**
  as a human workflow.

### UC-032: Inspect Allen Region Overlap and Create Anatomical Masks

**Capability**

See which Allen regions overlap a mask, preview the intersecting locations,
and create masks by intersection or union with selected anatomical regions.

**Prerequisites**

- Open a project/source, a matching atlas, and the **Mask Editor** with a mask
  verified on the native atlas grid.
- Choose a mask crossing known regions/hemispheres and some annotation
  background. Record atlas name/version/resolution and selected region IDs.

**Steps and expected results**

1. **Action:** Choose the mask, set **Tool** to **Allen Regions**, and click
   **Calculate Allen Overlap**.
   **Expected:** The table lists region ID, acronym/name, overlap voxels,
   physical volume in µm³, and **% of selected mask**. The denominator is
   reported; background/unknown IDs are distinct from named regions.
2. **Action:** Enable **Roll up ancestor regions (rows overlap)** and repeat.
   Select a named table row and click **Preview Selected Overlap**. Inspect
   slices and switch napari to 3D.
   **Expected:** Ancestors aggregate each direct region once. Parent/child rows
   overlap and should not be summed as disjoint totals. The preview is spatially
   co-registered with the dim source context, without creating a final layer.
   Repeat with rollups disabled and a parent region with its own annotated
   voxels. **Preview Selected Overlap** matches the selected table count using
   the hierarchy and hemisphere settings of that calculation, independently
   of **Include descendants** for region-tree operations. Recalculate overlap
   to change the table's settings.
3. **Action:** Expand **Choose regions**. Select regions in the region tree,
   choose **Include descendants**
   and **Both hemispheres**, **Left**, or **Right**. Click **Preview Region
   Intersection** or **Preview Region Union**, then **Create Mask(s)**.
   **Expected:** Selected region operands are unioned before the chosen Boolean
   operation. Parent/child selections do not duplicate voxels. Hemisphere
   selection uses anatomical atlas codes. Source mask, chosen/resolved region
   IDs, parameters, and atlas identity remain recorded with the result.
4. **Action:** Test empty overlap, background rows, incompatible grids, absent
   atlas, cancellation, and project save/reload.
   **Expected:** Empty overlap has no invented percentage; background cannot be
   selected as a named-region operand. Invalid inputs produce an explanation.
   Cancelled results stay temporary; saved masks restore without changing inputs.

**Manual verification**

- Status: **Not run**
- Date recorded: **2026-12-04**
- Notes: Synthetic atlas counts and editor integration are automated. Biological
  interpretation still requires visual inspection of the chosen real dataset.

### UC-033: Display Atlas References While Editing Masks

**Capability**

Use the loaded atlas's reference background, selected region segmentation, and
3D region meshes as anatomical context in the Mask Editor. A dedicated region
picker controls these displays independently of the regions used for mask
intersection, union, and overlap operations.

**Prerequisites**

- Open a project and neuron Parquet, load the matching atlas, and register or
  generate a mask in the main viewer. For the canonical
  `isocortex_total_right_brainglobe_flatmap.parquet`, use `allen_mouse_25um` and
  a native-grid `(528, 320, 456)` mask as described in UC-028.
- Record the source mask name and foreground voxel count. Use `MOs` and its
  child `MOs5` to exercise parent/child selection; use `SSp-bfd` as a second
  independent region. Keep a copy of the original mask for comparison.
- The automated synthetic setup is available through
  `pixi run python scripts/verify_mask_editor.py --output-dir <external folder>`.

**Steps and expected results**

1. **Action:** Click **Open Mask Editor...**. In **Masks**, select the source
   and click **Preview Editable Copy**. In **Tool → Allen Regions**, choose a
   region for mask operations and record the selection.
   **Expected:** The draft is independent of the source. The editor has
   separate **Masks** and **References** tabs.
2. **Action:** Open **References → Background** and inspect **Show atlas
   fluorescent background**. Scroll through slices and adjust **Background
   opacity**. Turn the background off and click **Apply references**, then
   turn it back on and apply again.
   **Expected:** The background starts checked and loads automatically at 30%
   opacity when the editor opens with an atlas, or when an atlas becomes
   available while it is open. No initial **Apply references** click is needed.
   The grayscale template appears behind the draft. Clearing references or
   explicitly switching it off is respected when reopening the same editor.
   The source and draft voxel values remain unchanged; the existing draft
   remains selected and can still be saved. No layer is added to the main viewer.
3. **Action:** Open **References → Regions**, search for and check `MOs`, enable
   **Show region segmentation**, and click **Apply references**. Adjust
   **Segmentation opacity**. Return to **Masks** and inspect the mask-operation
   region selection recorded in step 1.
   **Expected:** `MOs` and its descendants appear in atlas colors, with other
   voxels transparent. The reference picker and mask-operation picker retain
   their independent selections. Opacity changes update the reference display.
4. **Action:** Enable **Show region meshes (3D)** and click **Apply references**.
   Inspect the draft, segmentation, and surface in 3D; transpose the display axes.
   Also check `MOs5` and apply again, then add `SSp-bfd` and repeat.
   **Expected:** Mesh display switches the editor to 3D. Surfaces surround the
   corresponding anatomical regions and follow the same atlas axes and spacing
   as the volume. A selected parent suppresses its redundant child mesh, while
   an independent selected region gets its own surface. Missing meshes are
   reported by region rather than silently omitted. Reapplying replaces prior
   references without accumulating duplicate layers.
5. **Action:** Return to **Masks**, make another preview, run **Find Objects**,
   and use **Discard All**. Close/reopen the editor. Create another editable
   copy, then click **References → Clear references**.
   **Expected:** Preview replacement, object detection, **Discard All**, and
   closing/reopening retain the atlas references. **Clear references** removes
   only reference layers and resets their display checkboxes; the current
   editable draft and all main-viewer masks remain intact.
6. **Action:** Display references again and click **Create Mask(s)** for a
   current draft. Repeat reference loading with no regions selected, cancel a
   load, and change/unload the atlas during loading. Try without a loaded atlas.
   **Expected:** Only the draft becomes a saved mask; reference volumes and
   surfaces remain editor context. A missing region selection produces an
   explanation while retaining existing references. Cancelled or stale loads
   cannot add new reference layers. Atlas changes clear the previous atlas's
   references and selections. Without an atlas, reference controls explain
   that one must be loaded in the main window.

**Manual verification**

- Status: **Not run**
- Date recorded: **2026-12-07**
- Notes: Synthetic Qt and desktop rendering checks are separate from human
  verification of this workflow on the chosen atlas and biological mask.

### UC-034: View Voxel Overlap and Convert It to Masks

**Capability**

Show where the node-count heatmaps of a chosen cohort share voxels, at the
loaded atlas's native resolution. **Voxel Overlap Heatmaps** creates two 3D
images: total node counts in shared voxels (`hot`) and the number of distinct
neurons represented in each shared voxel (`viridis`). A neuron counts once
toward coverage even when many of its nodes occupy that voxel. All other
voxels are zero. **Minimum neurons per voxel** defaults to 2; setting it to the
cohort size shows the intersection of the entire cohort.

This visualizes shared support of the CCFv3 voxel-count vectors. Pearson
correlation uses the union of occupied voxels after filtering, with zero counts
where a neuron is absent; it does not restrict the entire calculation to the
intersection. The overlap views do not change that policy or run clustering.

**Use active voxel-correlation exclusions** is enabled by default. When a
matching CCFv3 voxel-correlation assignment is active, overlap reuses its saved
region rules (including dilation), node filters, Pearson policy, and participating
neurons. Editing the live Clustering controls does not remove the completed
run's exclusions. The selected input scope can show a subset of that run;
neurons outside it contribute no nodes or coverage. **All Set Members** keeps the selected saved population explicit; an all-neurons source query can create a full-source set when needed. The **Exclusions** label
names the source run. Clearing the checkbox previews current settings; those
are also used when no matching voxel run is active.

In corrected Pearson mode, zero-variance neurons contribute neither node
counts nor coverage. Legacy mode retains them, matching its correlation policy.
For a subset of a completed run, the run's recorded eligibility remains in
effect, so shrinking the displayed cohort does not reclassify its neurons.

**Prerequisites**

- Start a project, load a neuron Parquet, and load its matching atlas. For a
  biological check, use `allen_mouse_25um` and
  `isocortex_total_right_brainglobe_flatmap.parquet`, then populate the Data
  table with a small cohort and record the selected `file_id` values.
- Use at least two neurons with known shared voxels and retain a neuron with
  no shared voxels as a control. Keep neuron identities separate by `file_id`,
  including any neurons whose display `neuron_id` values match.
- For an exact numerical check, prepare a Parquet with the usual node and
  region columns and this count pattern on a 25 μm grid. Coordinates below
  are SWC `(x, y, z)` in microns; all listed rows may use type 0. Put the three
  files in the Data table. Use distinct `file_id` values `a/shared`, `b/shared`,
  and `c/shared`, with the same display `neuron_id` (`shared`) and distinct
  subjects. Repeated node IDs across files are allowed.

  | Coordinate | a/shared rows | b/shared rows | c/shared rows |
  |---|---:|---:|---:|
  | `(31.25, 56.25, 81.25)` | 3 | 2 | 1 |
  | `(6.25, 31.25, 56.25)` | 1 | 4 | 0 |
  | `(6.25, 6.25, 31.25)` | 0 | 0 | 7 |

**Steps and expected results**

1. **Action:** In **Analysis → Clustering**, choose **CCFv3 Coordinates**,
   **Voxel Correlation**, and **Input neurons → Selected Rows**. Select the
   cohort's rows in **Data**, leave its **Region Filters** empty and
   **Voxel Node Filters** off, and leave **Clustering name** blank.
   **Expected:** **Build Overlap Heatmaps** is available without a clustering
   run or name. With no atlas or Parquet it is disabled. With fewer than two
   selected rows, building reports that at least two neurons are required.
2. **Action:** In **Voxel Overlap Heatmaps**, leave **Minimum neurons per
   voxel** at 2 and click **Build Overlap Heatmaps**.
   **Expected:** Two images appear: **Voxel Overlap Total Node Counts (≥2
   neurons)** and **Voxel Overlap Neuron Counts (≥2 neurons)**. Progress
   reports the shared-voxel count and the number of input neurons that have
   nodes after filtering on the atlas grid, including the excluded count.
   For the numerical fixture there are exactly two shared voxels. At native
   indices `(1, 2, 3)` the values are 6 nodes and 3 neurons; at `(0, 1, 2)`
   they are 5 nodes and 2 neurons. The voxel occupied only by `c/shared` is
   zero in both outputs. Toggle layer visibility to inspect each metric.
3. **Action:** Set **Minimum neurons per voxel** to the cohort size and build
   again. Then set it above that size and build once more.
   **Expected:** Only voxels shared by every input neuron survive the first
   change. For the fixture, minimum 3 retains just `(1, 2, 3)` with values 6
   and 3. Minimum 4 produces two empty layers and reports 0 shared voxels.
   The minimum remains relative to the input cohort; neurons without usable
   nodes are reported rather than silently lowering it.
4. **Action:** Return to minimum 2. Apply the same **Region Filters** and
   **Voxel Node Filters** that will be used for CCF voxel correlation, then
   clear **Use active voxel-correlation exclusions** to preview these settings
   and build again. Also try changing **Node Count Heatmap → Depth bin factor**
   and changing napari's slicing-axis order.
   **Expected:** Anatomical include/exclude masks, their dilation, node-type
   restrictions, dendrite-label cohort restrictions, and soma-distance
   exclusions govern which nodes are counted. Excluded neuron counts remain
   visible. The separate node-count heatmap's settings do not affect overlap;
   these volumes keep the atlas shape and unit scale on every axis. They
   remain aligned with atlas references as the slicing axis changes.
5. **Action:** In **Tools → Heatmap Sources**, select either or both overlap
   layers and click **Create Masks from Selected Heatmaps...**.
   **Expected:** **Histogram** opens with those same sources selected and
   **Mask Creation** expanded. No blur is required. Set **Create mode →
   Separate layers**, **Lower bound** to 1, clear **Use upper bound**, and
   click **Create Mask Layer**. One independent saved mask appears for each
   chosen source, with exactly its positive overlap voxels. Both metrics
   produce identical masks at lower bound 1, and the masks are available
   for region queries and the Mask Editor. Each mask retains its source's
   overlap metric, minimum, cohort, and filter metadata.
6. **Action:** Select the neuron-count heatmap, set **Lower bound** to a larger
   neuron count, and create another mask. Switch **Coordinate space** to
   **Flat map + Depth** (when available) or **Method** to **Soma Location**.
   **Expected:** The larger bound retains only voxels meeting that coverage
   count (the fixture's bound 3 retains only `(1, 2, 3)`). The overlap build
   button is disabled outside CCFv3 voxel correlation. Previously built
   volumes and masks remain usable. A message beside the disabled button
   identifies the missing input, running operation, or setting to change.
   With **Soma Location** selected, it says to set **Clustering → Method** to
   **Voxel Correlation**; this does not require a clustering rerun.
7. **Action:** Run CCFv3 voxel correlation with an excluded region containing
   shared nodes, plus a node-type or soma-distance restriction. Keep its named
   assignment active, then clear or change those live filter controls. Enable
   **Use active voxel-correlation exclusions** and build overlap heatmaps.
   **Expected:** The **Exclusions** label names the active run. Voxels and
   node contributions excluded by that run remain zero in both outputs.
   Neurons excluded by the run do not raise coverage or node counts. Repeat
   after saving and reopening the project and with a smaller selected cohort;
   the recorded exclusions still apply. Clearing the checkbox explicitly
   switches to the edited live settings. In corrected mode, a cohort with
   only one occupied voxel produces empty overlap outputs because every
   count vector has zero variance; legacy mode retains its shared counts.

**Manual verification**

- Status: **Not run**
- Last verified: Never
- Date recorded: **2026-12-07**
- Notes: Automated synthetic checks cover counts, distinct file identities,
  grid boundaries, filters, and the Qt workflow through Tools to saved masks.
  The exclusion workflow was updated on **2026-12-08**. Human inspection of
  the atlas-aligned display remains to be performed.

## Use-Case Template

Copy this section when adding a use case. Remove guidance in parentheses and
replace `XXX` with the next sequential identifier.

### UC-XXX: Descriptive Workflow Name

**Capability**

(Explain what the plugin lets the user accomplish and why the workflow is
useful.)

**Prerequisites**

- (List required input files, atlas data, existing layers, configuration, or
  starting state.)

**Steps and expected results**

1. **Action:** (Describe one user action using the visible UI labels.)
   **Expected:** (Describe the observable result of that action.)
2. **Action:** (Continue until the workflow and its final outcome are
   complete.)
   **Expected:** (Describe the observable result.)

**Manual verification**

- Status: Not run
- Last verified: Never
- Notes: None
