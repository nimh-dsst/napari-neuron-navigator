# Neuron Navigator

Neuron Navigator is a napari plugin for navigating, visualizing, and analyzing
neuronal morphology data from SWC and Parquet files.

This guide covers installation, running the plugin, visualization and analysis
workflows, compatibility, and testing.

## Isocortex dataset

The isocortex dataset is available on Zenodo:
<a href="https://doi.org/10.5281/zenodo.24303220" target="_blank" rel="noopener noreferrer">DOI: 10.5281/zenodo.24303220</a>.

## Prerequisites

The project supports Windows, macOS on Apple Silicon, and Linux.
Install [Git](https://git-scm.com/downloads) to clone the repository.

The development environment requires Python 3.11 or 3.12 and napari 0.9.x;
Pixi resolves both from the repository lock file.

### Installing Pixi

This project uses [Pixi](https://pixi.sh) for environment and dependency management. To install Pixi, follow the instructions at:

https://pixi.sh/latest/#installation

## Installation

Clone the repository and enter its directory:

```bash
git clone https://github.com/nimh-dsst/napari-neuron-navigator.git
cd napari-neuron-navigator
```

### Building and Installing the Package

To build and install the package in development mode:

```bash
pixi run build
```

This will install the package in editable mode, allowing you to make changes without reinstalling.

## Running Napari

To launch napari with the plugin installed:

```bash
pixi run napari
```

This command will automatically build the package (if needed) before launching napari.

### Start a project with saved defaults

Open **Data → Project → Settings...** in Neuron Navigator. These preferences
apply to your user account across sessions.

1. Choose an existing writable **Temporary project root**. With only this
   folder configured, **Data → Project → Load Parquet** can open a database
   directly. When no project is open, the plugin creates a separate project
   folder after verifying the file.
2. Set **Default neuron Parquet** to skip the file picker. Leave **Open the
   default Parquet on startup** checked for automatic startup. With both
   paths set, this disables **Quick Start** and opens the database when you
   save settings with no project open. Clear the checkbox and save to
   re-enable **Quick Start** immediately.
3. Choose a **Default Allen atlas**. At startup, a cached atlas loads
   automatically. Use **Load Atlas** to download a missing atlas. Restart
   the plugin to apply a new preference to an already loaded atlas.
4. Optionally choose a **Regional profile** for the default Parquet and a
   **Flatmap cache** folder containing `flatmap-region-cache.json`. Regional
   queries, reports and clustering validate the profile before use. Other
   databases use their neighboring `.region_profile.parquet` file. Clear
   a custom profile path before building a replacement beside the database.
   Flatmap validates the cache and selects a compatible profile once the
   matching atlas and version-3 Parquet are available.

**Save Project As...** copies a temporary project into an empty folder and
switches future autosaves there. The original stays in temporary storage.
The Parquet and external caches stay in their original locations.

**Projects to keep** defaults to 5 and **Total temporary storage** defaults
to 10,240 MiB across projects in the chosen root. Each new temporary project
triggers a check of both limits. Review the oldest eligible projects before
confirming deletion. **Cancel** keeps them all. These are retention limits
and can be exceeded while work is open or cleanup is declined. Open projects,
permanent copies and folders with unrelated files are excluded from deletion.

Leave the root blank to use **New Project...** or **Open Project...** manually.
If you configured a default Parquet, **Load Default** opens it in the project.

### Choose query result colors

Open **Data → Project → Settings... → Display**. Set **Query result colors**
to **Color** (the default) or **Gray** and click **Save**. The next query uses
your choice, even if it returns the same neurons. **Color** assigns the shared
palette in `file_id` order, repeating after 256 neurons. **Gray** gives every
row the same gray swatch. The current table stays as it is until you run a
query or load another set. Recalling a new query set uses the color choice
saved with that result.

### Debug logging

To enable plugin debug logging for runtime diagnostics:

```bash
NAPARI_NEURON_NAVIGATOR_DEBUG=1 pixi run napari
```

To write the debug trace to a custom file:

```bash
NAPARI_NEURON_NAVIGATOR_DEBUG=1 NAPARI_NEURON_NAVIGATOR_LOG_FILE=/tmp/napari-neuron-navigator.log pixi run napari
```

The default file is `~/.napari-neuron-navigator/debug.log`. It rotates at 10 MB and
keeps three backups. Plugin DEBUG records are written to the file and console.

## Visualization

### 3D presentation flip

In **Visualization → 3D View**, **Match CCFv3 2D orientation in 3D** is enabled
by default. This corrects the display orientation difference when BrainGlobe
atlas layers are shown with CCFv3 coordinates: both AP and left/right (ML) are
flipped in 3D to match the Allen 2D presentation, while DV is unchanged. The
correction follows AP and ML when the displayed axes are transposed or rolled.
Images, region surfaces, and neurons flip together through the camera; data
coordinates, layer transforms, measurements, and data exports are unchanged.
Screenshots capture the corrected view. Returning to 2D restores the original
orientation; returning to 3D reapplies the correction. Uncheck the control to
restore the uncorrected 3D view.

### Flatmap windows

Flatmap projections use a dedicated napari window named **Neuron Navigator Flatmap**.
The main viewer and all of its layers, selection, dimensions, camera, and
overlays remain untouched while projection data is computed and displayed. The
flatmap viewer is created hidden, populated, and then shown, so a long-running
calculation does not expose a blank second window. Re-projecting reuses the open
flatmap viewer. Use **Project in New Window** to preserve the current flatmap and
render another one for side-by-side comparison. Flatmap controls such as **Add
Soma** and cached region overlays operate on the newest window. In **Heatmap
Appearance**, use **Window** to list and adjust heatmaps from any open flatmap
viewer. Older comparison windows remain independently navigable. Selecting
another plugin tab leaves every window available.

Use the flatmap window's operating-system close control to discard its transient
layers; project again to display a fresh flatmap scene. The plugin intentionally
does not provide its own close button. On Windows and Linux the window closes
through napari's public API. On macOS, napari 0.9 can leave a Cocoa repaint
queued after it deletes a visible secondary viewer's Vispy canvas. A small
macOS-only guard therefore hides and empties the private Qt top-level but keeps
its viewer and canvas alive for the next projection. It never calls
`Viewer.close()` on that visible macOS window and does not manipulate napari's
slicer, status thread, viewer registry, or model teardown.

## Similar-Neuron Search

The **Search** tab ranks neurons from the loaded Parquet by the CCFv3
voxel-count **Pearson distance (1 - r)** used by Analysis. Choose one neuron
from the searchable catalog, or capture multiple selected Data-table rows to
sum their voxel-count vectors into an aggregate reference. Region, node-type,
dendrite-label coverage, and soma-distance filters apply to both the reference
and candidate vectors.

Search results can be added to **Data** without replacing existing rows or
rendering neurons automatically. Results can also be saved as a versioned CSV
and reopened later; imported `file_id` values missing from the current Parquet
remain visible but cannot be added. Lower distance means a more similar spatial
count pattern. `file_id` is always the neuron identity; `neuron_id` and
`subject` are display fields only.

## Compound Regional-Profile Queries

The **Regions** tab includes **Compound Region Query** alongside the existing
Atlas Regions, Custom Regions, and Mask Layer modes. Its structured editor can
combine soma location with non-soma neurite intersection, cable length, node
count, termini, and soma-relative ipsilateral or contralateral conditions using
nested AND, OR, and NOT groups. Queries can use the **Whole Parquet** or
**Current Table** scope and always identify neurons by `file_id`.

Use **Result action** to choose **Replace table with matches** or **Add tag to
matches in current table**. For example, populate Data with a simple MOs5 soma
query, then run a compound query for thalamic termini with **Annotation text**
set to `TH termini`. Tagging searches Current Table and appends tags to matching
rows without replacing the cohort or other annotations.

## Data table queries and columns

The Data table has one structured query interface for **Tags**, **Tag count**,
**Cluster**, **Set**, and **Manual heatmap membership**. Use **Add rule**, choose
the field, condition, and values, and combine rules using **All rules (AND)** or
**Any rule (OR)**. **Add group** supports parenthesized combinations. Tags offer
any/all/exact matching, exclusions, and an explicit Is empty condition.

Every Cluster rule names its clustering run. Changing the active **Cluster
assignment** for colors or heatmaps preserves those query references. In a
cluster Values dropdown, **All clusters** can be checked or unchecked without
affecting an independent **Unclustered** choice. An empty positive membership
condition matches zero neurons. **All neurons** removes that Cluster condition.

Use **Search in** to choose **Neuron name / File ID** (the default), **Neuron ID**,
**Tags**, or **Notes**. **Identifiers and annotations** searches these fields
together. Neuron ID uses cached metadata when available. Subject is excluded
from Data table text search because of incorrectly parsed subject metadata;
[issue #180](https://github.com/nimh-dsst/napari-neuron-navigator/issues/180)
tracks the parser fix and repair of affected Parquet files. Search excludes
clustering names and cluster numbers; select those
with Cluster rules. Hidden columns remain searchable.

Search is case-insensitive and combines with the rule group using AND. With
**Regex** off, every space-separated word must occur in the selected field.
Turn **Regex** on to enter a regular expression: `^reviewed$` matches a complete
tag, while `^(TH|CP)$` matches either tag. Patterns are matched against each tag
separately. An invalid pattern shows **Query invalid: Invalid regular expression**
and preserves the query for correction. Search text, field, and Regex setting
are saved with projects and set recipe revisions. Earlier broad searches load under
Identifiers and annotations, with clustering text excluded.

Tags provide categorical annotations; the former Group annotation field has
been removed from Data and search. Saved Group values are imported as ordinary
tags, preserving existing tags. A saved search specifically targeting Group
remains invalid until its search field is changed, for example to Tags.
The **Add group** button continues to organize Boolean query rules.

**Clear query** removes all conditions and search text, selects Neuron name /
File ID, and turns Regex off. Missing run/set references remain visible as
invalid queries until repaired. Filtering preserves the complete Data cohort
and its annotations.

Start with [saved defaults](#start-a-project-with-saved-defaults), choose
**Data → Project → New Project...** and an empty writable folder, or use
**Open Project...**. The project stores the external Parquet's content
identity and location. Query, tag/note,
clustering and set-revision changes save automatically. **Save Project** creates
a checkpoint and saves app-created layers and display settings. Saving errors
block further edits until **Retry Saving** succeeds.

Enter **New set name** in Data, then expand **Sets** and use **Create New Set**
to save the current filter as an immutable child set. In Query and Search,
**New set name (required)** must be filled before running. Recipes retain the
source, conditions, annotations and exact clustering inputs. Later edits do not
change saved membership.
Tags added from Search results retain the saved search computation and ranking
when that search was run in this project. Imported results with unavailable
history are identified as incomplete.
Rerunning a query with a fresh name creates another set; earlier sets remain
available. **Recall Set** restores a verified saved context, and **Rebuild
from Source** reruns recorded computations and checks their membership. Both
preserve the working context on error or cancellation. **View Provenance** shows
the recorded steps and counts. **Project History** also shows failed/cancelled
requests, replay outcomes, and which steps were reused or recomputed. The Sets
**Verification** column retains the last result. **Return to Working Table**
restores the saved working context after historical browsing or edits, including
after project reopening. If the source moved, **Open Project...** prompts for
the original file and verifies its contents. In an open project, **Load Parquet**
reconnects a missing source when the selected file matches the recorded content.
A different database starts a new source record. The project folder keeps the
history and annotations. Existing enhanced Parquets can still be read.
Legacy imports keep existing annotations and assignments while identifying
missing earlier computational history; that history cannot be rebuilt by guessing.

Rebuild reconstructs cohort changes, annotation inputs and query results through
recorded transitions; intermediate Data snapshots are optional caches. All
required inputs are checked before numerical work begins. Source identity,
annotation inputs and assignment results remain required records. Data-state
version 5 reads older states without inventing their missing provenance.

App-created layers save automatically, including names, colors, visibility and
display settings. Opening a project rebuilds native Data heatmaps from the
verified Parquet and recorded atlas; other saved layers restore from their array
data. The **Heatmap** column is refreshed from the restored layers. **Rebuild
Layers** retries recovery after loading a missing atlas. Older projects retaining
only native Greek-named heatmaps and their table members can recover those
node-count volumes with default display settings; the layer status identifies
that limited recovery. Other missing layer recipes are reported explicitly.

Open **Columns** to check the fields to display, including each named clustering
column. Tags replace the former Label annotation field. Column choices persist
with saved state and remain independent of filtering, sorting, and selection.
**Clustering name** is required before any Analysis or Regional
Clustering run starts; the name follows the result into columns and exports.

Expand **Tag Tools** to choose **Tags to edit**, delete exact checked names,
undo deletion, and recolor neurons. **Displayed rows**, **Selected rows**, and
**Entire table** explicitly control action scope. Editing-tag choices do not
filter rows. **Color by Tag Combination** uses complete tag sets and gray for
untagged neurons; **Set Color...** applies one chosen color to the scope.
See [UC-026](https://github.com/nimh-dsst/napari-neuron-navigator/blob/main/USE_CASES.md#uc-026-tag-data-neurons-and-build-queries-with-chosen-columns).

Every new neuron set requires an explicit name before generation. In **Query**
and **Search**, fill **New set name (required)** before running. This includes
mask and regional-profile queries. In **Data**, enter **New set name** before
**Apply Filter / Create Set**. Empty or whitespace-only names are blocked;
names already saved or being generated are rejected, ignoring capitalization.
The chosen name is captured before work begins and saved without an automatic
suffix.

Enter **New set name** in Data, expand **Sets**, and use **Create New Set** to
commit the current metadata filter as a new child of the recalled set. Query and Search
runs also save sets automatically. **Load Query** restores conditions for
editing; running the query saves a new set. **Recall Set** and **Show Members**
load saved membership with current annotations, and **Create Set Heatmap** uses
the chosen set's whole membership. Existing version 1/2 live set definitions
retain their legacy behavior until a reproducible set is saved.
Generated heatmaps retain their creation-time source IDs and require rebuilding
when a different membership is used.

To find members unique to one of two saved sets, select both in **Sets** and
click **Subtract Sets / Create Set**. Choose the direction in **Subtract Sets**:
**A − B** keeps members of A that are absent from B; **B − A** reverses the
comparison. Click **OK**, enter a name in **Name New Set**, and click **Create
Set** to save and load the result. **Cancel** creates nothing. Empty results are
valid, and both inputs must belong to the same source revision. The recipe
records both inputs in order, and Set Lineage marks
them **keep (A)** and **subtract (B)**. **Union Sets / Create Set** and
**Intersect Sets / Create Set** remain available for combining selected sets.
These operations, manual additions/removals, and committing a filter before
clustering also require **Name New Set**. Cancelling the name dialog creates
nothing. Recalling or regenerating an existing set keeps its recorded name.

**Visualize Set Lineage** hides deleted sets and branches used only by them
initially. Enable **Show deleted sets** to inspect the retained history; deleted
sets appear gray with **[deleted]** and their Data actions are disabled. Current
descendants remain visible when a parent is deleted, with a note in the recipe
details explaining the hidden input. The checkbox choice survives refresh and
saved view restoration. **Export Interactive HTML** keeps the displayed scope
and checkbox choice, so a history export can hide and show its deleted sets
offline.

Project-owned query/annotation state is serialized separately from the source
database. A project folder is required before loading data; recipes and completed
operations save there automatically. The source Parquet stays external by
default, and **Save Project** writes a checkpoint and app-created display state.

To compare two sets, create each heatmap, blur it in **Tools**, then threshold
each blurred layer separately in **Histogram → Mask Creation**. In **Tools →
Neuron Set Overlap**, choose the sets and their masks, then **Compare Sets**.
Results include shared neurons, intersecting voxels, union, exclusive members,
directional coverage, Jaccard, and Dice. Membership and spatial overlap are
reported separately. Spatial comparisons reject changed source membership,
different atlases, or mismatched voxel grids/transforms; recreate outdated
heatmaps and masks. Sigma and thresholds are shown with the result.
**Create Intersection Mask** adds a separate binary mask containing only the
voxels shared by the selected regions. It can be used in Regions mask queries
and saved in a project with both source masks' provenance.
Mask searches run in the background with a progress bar and **Cancel Query**.
They read Parquet in bounded batches without a temporary candidate table or
spatial index. Cancellation leaves Data unchanged. See the
[real-data validation](https://github.com/nimh-dsst/napari-neuron-navigator/blob/main/docs/mask_query_validation.md) for measured time and memory.
To use an existing TIF, load it as an Image or Labels layer, select that layer,
then choose **Regions → Query source: Mask Layer → Use Active Layer as Mask**.
The volume must already match the loaded atlas's native grid; positive values
are inside the mask. Registration persists in projects. Standalone TIFs do not
restore source-neuron or set membership. See
[UC-028](https://github.com/nimh-dsst/napari-neuron-navigator/blob/main/USE_CASES.md#uc-028-register-a-loaded-tif-as-an-atlas-query-mask).
See [UC-027](https://github.com/nimh-dsst/napari-neuron-navigator/blob/main/USE_CASES.md#uc-027-save-reproducible-neuron-set-revisions-and-compare-spatial-regions).

Compound queries read a compact `source.region_profile.parquet` sidecar. Use
**Build Regional Profile** in the editor when a compatible sidecar is missing;
construction is cancellable and runs in the background. The sidecar is
validated against both the loaded source Parquet and atlas before each query.
Queries also run in the background and expose **Cancel Query** without changing
the current Data table.
See [UC-021](https://github.com/nimh-dsst/napari-neuron-navigator/blob/main/USE_CASES.md#uc-021-build-and-run-a-compound-regional-profile-query)
for the repeatable workflow and expected behavior.

The collapsible **Region Report** in **Analysis → Regional Analysis** summarizes
**All Set Members** or **Selected rows** using the same validated regional profile.
It reports neurite presence, cable length, and reconstructed termini, initially
sorted by **Cohort present (%)**. Expand the anatomical hierarchy to see direct
region contributions; collapse a branch to aggregate its descendants, counting
each neuron once. Optional laterality splitting and **Exclude Regions** retain
the full cohort as the denominator for cohort percentages and the cohort mean.
The contributor mean divides by the number of neurons present.

**Somas** shows physical hemisphere, atlas lookup, stored annotation, recorded
size and primary connections. It also reports missing or multiple somas when
a regional profile cannot be built. **Neuron Regions** compares direct totals
with **Whole Neurons**. Select a total and choose **Show Connected Segments
for Selected Total** to inspect separate visits to the region. Exclusions
leave whole-neuron denominators unchanged. **Export Report…** writes an Excel
workbook or a ZIP containing CSV tables and JSON metadata. Regional totals
and connected segments are separate tables with matching file, region and
laterality keys. Only soma tables and metadata are available without a
compatible profile.

In **Region Summary**, select one or
more report rows and click **Tag Neurons in Data** to append region tags to
their matching cohort neurons, preserving existing Labels and Tags. The action
opens Data with the Tags column visible. See
[UC-024](https://github.com/nimh-dsst/napari-neuron-navigator/blob/main/USE_CASES.md#uc-024-report-cohort-neurite-coverage-by-anatomical-region).

**Regions → Regional-Profile Clustering** clusters a current-table or selected-row
cohort from the validated sidecar. The independent modes are **Neurite cable
distribution** (cosine), **Regions reached** (binary Jaccard), and **Reconstructed
terminus distribution** (cosine), all with average linkage. Laterality stays
separate by default. Direct atlas regions or collapsed Region Report groups
partition the features without overlapping parent/descendant contributions;
**Exclude Regions** removes selected regions and descendants, including a
source region such as MOs. Zero-feature neurons are listed explicitly.

The background job checks memory before allocating pairwise distances and can
be cancelled during distance computation or linkage. Its ordered feature
heatmap supports post hoc Data Tags overlays. **Inspect cluster** selects
neurons in Data and populates Region Report. **Save & Tag Neuron List...**
exports the selected cluster's neurons as JSON and applies the list name as a
tag to matching Data rows; result NPZ files preserve
raw features, assignments, order, and provenance. Assignment definitions and
cohort membership also persist through the existing project/assignment store.
See [UC-025](https://github.com/nimh-dsst/napari-neuron-navigator/blob/main/USE_CASES.md#uc-025-cluster-mos-neurons-by-regional-neurite-profiles)
for the MOs manual workflow and its interpretation limits.

## 25 µm CCFv3-to-flatmap NRRD collection

The downsampled 25 µm NRRD collection converts atlas-registered Allen Mouse
CCFv3 isocortex coordinates into bilateral flatmap positions and cortical
depth. This supports viewing neuronal morphology in shaped or square flatmap
space and overlaying the corresponding atlas regions.

### Reference and provenance

The original laminar coordinate systems and flatmaps are described in
Bolaños-Puchet, S., Teska, A., et al. (2024),
[Enhancement of brain atlases with laminar coordinate systems: Flatmaps and barrel column annotations](https://doi.org/10.1162/imag_a_00209),
*Imaging Neuroscience*, 2. Please cite this paper when using the flatmaps.

The [upstream atlas-enhancement repository](https://github.com/openbraininstitute/atlas-enhancement)
provides the original implementation. The
[NIMH-DSST fork](https://github.com/nimh-dsst/atlas-enhancement) adds
`resample_ccf_coordinate_fields.py` to evaluate the published 10 µm flatmap and
absolute-depth fields on the official Allen CCFv3 25 µm grid. This resampling
uses mask-normalized trilinear interpolation within the target Isocortex
mask. Flatmap coordinate values retain their dimensionless units, and depth
values remain in micrometers. The 25 µm spacing describes the sampling grid.

### Collection contents

Keep these three files together in one lookup directory:

- `flatmap_both_shaped.nrrd` stores `x_flat` and `y_flat` coordinates for the
  bilateral shaped map at each CCFv3 voxel.
- `flatmap_both_square.nrrd` stores `x_flat` and `y_flat` coordinates for the
  bilateral square map at each CCFv3 voxel.
- `depth.nrrd` stores absolute cortical depth in micrometers, shared by both
  styles.

All three files use the same `(528, 320, 456)` spatial grid, 25 µm spacing,
and zero origin. Each flatmap also has a length-2 coordinate axis, which the
plugin handles automatically. These fields cover the isocortex; undefined
lookup locations retain invalid markers.

### Convert CCFv3 neuron coordinates

Start with a neuron Parquet whose `x`, `y`, and `z` coordinates are already
registered to CCFv3 in micrometers. The plugin uses the NRRD spatial transform
to find the nearest lookup voxel and reads its flatmap and depth values.
Keep the source coordinates in micrometers when using the default coordinate
mode; the plugin applies the 25 µm spacing during lookup.

1. Extract the collection into a directory containing the three filenames above.
2. Open the source neuron Parquet in **Data**.
3. In **Flatmap**, click **Lookup directory...** and select that directory.
   Leave **Lookup resolution** at **From NRRD header**.
4. Click **Prepare Whole Parquet...** and save the output. The resulting
   version-3 Parquet preserves the CCFv3 coordinates and adds independent
   shaped/square flatmap columns, shared `depth_um`, and validity/provenance
   columns. Invalid lookups remain identifiable in those columns.

The equivalent command from the repository root is:

```bash
pixi run python scripts/add_flatmap_columns_to_parquet.py neurons.parquet neurons_flatmap_25um.parquet --lookup-dir /path/to/25-micron --coordinate-mode microns
```

### Build matching flatmap region caches

Load **allen_mouse_25um** before using **Build Cache Profile...** with this
collection. Cache construction requires the atlas annotation to match the
lookup grid exactly. A cache profile containing both shaped and square styles
was successfully built and validated with BrainGlobe atlas version 1.2,
256 Y bins, and 25 µm depth bins. This was a computational validation; the
napari display was not manually verified.

Use this same lookup trio for both neuron-Parquet preprocessing and cache
construction. Lookup identities include source-file hashes and grid metadata,
so a Parquet prepared with the 10 µm collection needs reprocessing to use the
25 µm cache. Invalid source lookup voxels are excluded from cached regions.
See **Precomputed Flatmap Region Cache** below for viewing and profile selection.

## Direct Flatmap/Depth NRRD Loading

Flatmap and depth lookup NRRD files can be opened directly through napari's
File Open dialog or drag-and-drop. Shape-based detection is used:

- A 4D flatmap volume with a length-2 coordinate axis is split into two scalar
  image layers: `Flatmap X: <stem>` and `Flatmap Y: <stem>`.
- A 3D depth volume is loaded as one scalar image layer: `Depth: <stem>`.

Unsupported NRRD shapes are rejected with a clear error. Direct NRRD image
layers are displayed in voxel/pixel space, matching the plugin's reference
image layers.

The primary flatmap workflow preprocesses an entire neuron Parquet once. In the
Flatmap tab, choose the directory containing `flatmap_both_shaped.nrrd`,
`flatmap_both_square.nrrd`, and `depth.nrrd`, then use **Prepare Whole
Parquet...**. The suggested output is `<source>_flatmap.parquet`; replacing the
source requires explicit confirmation. Table queries and selections do not
limit preprocessing. The same bilateral conversion is available from the
command line:

```bash
pixi run python scripts/add_flatmap_columns_to_parquet.py neurons.parquet neurons_flatmap.parquet --lookup-dir /path/to/lookups
```

The version-3 output preserves CCFv3 coordinates, custom columns, and schema
metadata. It appends independent `x_flat_*`, `y_flat_*`, validity, invalid-code,
and lookup-mode columns for shaped and square bilateral maps, plus shared
`depth_um` validity/provenance columns. XY always comes from the original voxel;
when necessary, only depth is recovered from the mirrored voxel. Metadata
records canonical bounds, transforms, source hashes, and a portable lookup-set
ID. The old `--flatmap`/`--depth` single-style command remains available for
legacy files.

SWC conversion can perform both steps as one atomic background operation:
enable **Add bilateral flatmap/depth columns** and select **Lookup directory...**
before choosing SWC files. Cancellation or failure removes the temporary output
and does not replace an existing Parquet.

## Precomputed Flatmap Region Cache

Use **Build Cache Profile...** to project an exactly matching BrainGlobe atlas
annotation into fixed shaped and square render grids. A cache directory has a
`flatmap-region-cache.json` manifest and may hold multiple atlas/lookup/grid
profiles. Each profile stores memory-mappable sparse label occupancy, closed
voxel-faithful surfaces, and per-depth outlines. The defaults are 256 Y bins
and 25 µm depth bins; the X bin count is derived from each style's flat map
aspect ratio so bins are square, giving 512 X bins for the bilateral square
style and 491 for the bilateral shaped style.

For viewing, select **Precomputed Parquet + Cache**, click **Choose Cache
Directory...**, and choose a compatible profile. The selected profile fixes and
locks the render bounds and binning, so a small neuron query still overlays the
global region grid exactly. The plugin reads stored neuron columns and cached
region arrays without loading NRRDs, `atlas.annotation`, or BrainGlobe meshes.
It requires a matching atlas/version structure catalog for region selection and
colors, but that viewing atlas may have a different voxel resolution.

The two depth-free renders show cached regions too. In **2D Heatmap** and **2D
Vector**, **Show Region Labels** builds one depth-collapsed label image and
**Show Region Outlines** builds 2D perimeter vectors, both derived at read time
from the same occupancy arrays — these two overlays need no cache rebuild of
their own. Collapsing sums source-voxel counts across depth **per selected
region**, so a 2D overlay is a map of the areas you selected rather than of
cortical layers; use **Allen Layer Heatmap** to select Allen layers and view
them as either a compact stack or a summed 2D projection.
Cached surfaces stay 3D-only, since a voxel shell has no 2D form.

Missing or incompatible cache data reports the specific mismatch and never
recomputes automatically. Select **Recompute from NRRDs** explicitly to use the
legacy runtime conversion path. Saved project bundles retain version-3 Parquet
metadata and reference the external cache path/profile; they do not copy the
large cache directory.

## Standard Point Parquet Workflow

This repo now supports atlas-registered point datasets via a standardized
point Parquet schema:

- Required columns: `label`, `x`, `y`, `z`
- Optional columns: `region_name`, `acronym`, `id`, `hemisphere`
- Additional source columns are preserved in the standardized Parquet
- BLTR batch conversions also append `origin_csv` so point provenance can be
  selected at import time

To convert a raw CSV into standardized point Parquet, provide a JSON
mapping from standard target names to source CSV headers:

```json
{
  "label": "marker",
  "x": "atlas_x",
  "y": "atlas_y",
  "z": "atlas_z",
  "region_name": "region_name",
  "acronym": "acronym",
  "id": "id",
  "hemisphere": "hemisphere"
}
```

Run the converter from the repository root:

```bash
pixi run python scripts/convert_point_csv.py raw_points.csv mapping.json points.parquet
```

To append another raw CSV into an existing standardized point Parquet with the
same schema, use `--append`:

```bash
pixi run python scripts/convert_point_csv.py --append new_points.csv mapping.json points.parquet
```

For BLTR-format two-row-header CSV directories like `bltr cases`,
use the batch converter instead:

```bash
pixi run python scripts/convert_bltr_point_csv_directory.py "bltr cases" bltr_combined.parquet
```

In the plugin Data tab, use `Create From Directory...` or `Create From File(s)...`
to build a new point Parquet from CSV inputs. Point CSV conversions record
provenance in `origin_csv`, including single-file conversions. The conversion flow first tries known header
formats automatically (`label/x/y/z/...` standardized headers or BLTR two-row
headers) and only asks for a mapping JSON if the CSVs cannot be inferred from
headers. Use `Open Point Parquet...` to preview an existing standardized
Parquet, and `Append Point file` to add either a raw CSV or another
standardized point Parquet onto an existing point Parquet and save the combined
result as a new Parquet file. If the input is CSV, the flow auto-detects
standard headers first and only asks for mapping JSON if needed. If the input
is Parquet, its ordered columns and Arrow types must exactly match the target
Parquet schema. If a point Parquet is already loaded in the preview, the append
flow uses that file as the source by default and goes straight to a save-as
destination. When appending CSV onto an older point Parquet that predates
`origin_csv`, the output is upgraded to include the column and legacy rows are
marked as `(not recorded)`. Opening a point Parquet populates a preview table
with `Label`, `Origin CSV`, and `Points`.
Select one or more rows and click `Import Selected Heatmaps` to create only
those heatmap image layers. The selected atlas is only required for heatmap
import and atlas validation. If optional atlas metadata columns are present,
the app validates the selected subset against the loaded atlas and warns on
mismatches. For older point Parquets without `origin_csv`, the table shows
`(not recorded)` and still imports one heatmap layer per selected `label`.

In the `Tools` tab, eligible native-grid heatmaps can be turned into blurred
napari `Image` layers or post-hoc region-isolated heatmaps. The region isolation
panel reuses the atlas region tree and creates new heatmap layers that preserve
source intensities inside selected regions while zeroing values outside them. In
the `Histogram` tab, those same eligible heatmaps and blurred heatmaps can be
inspected as overlaid interactive intensity histograms and then converted into 3D
binary mask `Labels` layers using explicit lower and optional upper intensity
bounds. The histogram view supports zooming and panning so narrow intensity
ranges are easier to inspect. A typical flow is: select a heatmap in `Tools`,
create a blurred layer, open `Histogram`, inspect the distribution, optionally
tune the blurred layer's `contrast_limits` in napari,
copy those limits into the threshold bounds, and then create the mask. The
`Regions` tab can then query neurons either by Allen regions or by one or more
of these generated mask layers, using all node types or a selected combination
of SWC node types (`soma`, `axon`, `basal dendrite`, `apical dendrite`).
Mask queries read the current mask layer voxels, so manual edits to a generated
mask change the query volume. When a mask was created from heatmaps with tracked
source neurons, the `Regions` tab shows their count and can exclude them from
the mask query results.

## Hemisphere Detection and Coordinate Flipping

This plugin includes functionality to detect which brain hemisphere an SWC morphology is located in and to flip coordinates from one hemisphere to the other. This is useful for standardizing neuron reconstructions to a common hemisphere for analysis.

### Midline Calculation

The midline (midsagittal plane) is calculated based on the Allen Mouse Brain Common Coordinate Framework v3 (CCFv3) convention:

- **Coordinate system**: The CCFv3 defines a reference image with origin at (0, 0, 0), spacing of 10 µm/voxel, and size (1320, 800, 1140) voxels
- **Axes**: Rostral-to-caudal, dorsal-to-ventral, and left-to-right
- **Voxel convention**: Following the ITK convention, voxel positions are defined at voxel **centers**, so position (0, 0, 0) is at the center of the first voxel

The midline coordinate is calculated as the midpoint between the first and last voxel centers:

```
midline = ((shape - 1) * resolution) / 2
```

For the `allen_mouse_10um` atlas (shape=1140 along the left-right axis):

- First voxel center: 0.0 µm
- Last voxel center: (1140 - 1) × 10 = 11390.0 µm
- **Midline: 5695.0 µm**

### Coordinate Flipping

Coordinates are flipped by reflecting across the midline plane:

```
flipped_coordinate = 2 × midline - original_coordinate
```

This operation is vectorized using NumPy for efficient processing of large SWC files (10,000+ nodes).

## Compatibility with napari-swc-viewer data

The distribution and import package are now `napari-neuron-navigator` and
`napari_neuron_navigator`. New project bundles use the `.nnproj` suffix and new
serialized metadata uses the `napari_neuron_navigator` namespace. Existing
`.swcv` projects, enhanced/flatmap Parquet metadata, flatmap region caches,
region palettes, and the former debug environment-variable names remain
readable so data created before the rename can be migrated in place. Saving old
project bundles rewrites their manifest and generated metadata with the new
namespace. `pixi run build` also removes stale editable-install metadata for the
former distribution so napari discovers only Neuron Navigator.

## Testing

### Running Tests

To run the test suite:

```bash
pixi run test
```

The default suite checks the 3D orientation correction using camera models
without creating an OpenGL canvas. Run the screenshot integration checks
separately on a desktop with working OpenGL:

```sh
pixi run test-rendering
```

These checks are opt-in because the suite's offscreen Qt backend and hosted CI
OpenGL contexts cannot reliably render the scene (and can crash on macOS).

To run tests with coverage:

```bash
pixi run test-cov
```

To run the regional-profile sidecar tests without launching napari or loading
its pytest plugins:

```bash
pixi run test-region-profile
```

These tests generate small synthetic neuron Parquets and an in-memory atlas;
no local datasets or atlas downloads are needed. They cover sidecar creation,
validation and queries, rebuilding an existing sidecar, single and staged
batches, paths with spaces/apostrophes/Unicode, and cleanup after failed writes.
The file-flush regression also checks Windows' writable-handle requirement on
macOS and Linux.

GitHub Actions runs this suite in the dedicated **Regional-profile sidecar
(Windows, Python 3.11)** job on pull requests to `main`, pushes to `main`, and
manual runs of the **Test** workflow. It uses `pixi run -e ci test-region-profile`
and uploads a `region-profile-windows-results` JUnit report, including on test
failure. The same tests also remain part of the full cross-platform suite.

### Test Data Attribution

`tests/test_hemisphere_integration.py` uses a vendored SWC test fixture from the
Brain Image Library. The committed fixture files live under
`tests/data/hemisphere/`.

Source dataset DOI: https://doi.org/10.35077/g.73

## Existing guides

- [Repository README](https://github.com/nimh-dsst/napari-neuron-navigator/blob/main/README.md):
  dataset, prerequisites, installation, and running.
- [Use cases](https://github.com/nimh-dsst/napari-neuron-navigator/blob/main/USE_CASES.md):
  repeatable workflows and their manual verification status.
- [Build the docs](https://github.com/nimh-dsst/napari-neuron-navigator/blob/main/docs/README.md):
  building, previewing, and publishing the HTML and PDF documentation.

## Offline documentation

[Download this documentation as a PDF](https://nimh-dsst.github.io/napari-neuron-navigator/napari-neuron-navigator.pdf).
The PDF is generated from the same Markdown source as this page on every site
build. It includes the installation instructions, feature guides, testing, and
attributions on this page; the existing guides linked above remain separate
documents.

## Third Party Attribution

This repository contains modified code derived from [napari swc editor](https://github.com/LaboratoryOpticsBiosciences/napari-swc-editor) by Clément Caporal.

## AI Usage Statement

U.S. Department of Health and Human Services (HHS) ChatGPT models 5.5,
5.6 Sol, and 6.1 Sol (Extra Thinking), as well as Claude Opus 4.8, were used
for software-development assistance. All AI-assisted content was reviewed and
validated by the authors.
