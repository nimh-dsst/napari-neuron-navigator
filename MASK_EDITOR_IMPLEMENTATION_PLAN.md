# 3D Mask Editor Implementation Plan

Draft dated 2026-12-04 for [issue #182](https://github.com/nimh-dsst/napari-neuron-navigator/issues/182).
Branch: `182-mask-editor`. Status: **Implemented; automated verification recorded below**.
The original design below is based on repository revision `863aa14`.

Implementation update, 2026-12-04:

| Stage | Implementation and evidence |
| --- | --- |
| 0 Geometry/window | Asymmetric geometry, reversed hemisphere codes, NRRD flips/origins/units, and a visible secondary napari viewer are verified. Synthetic 25 µm grid measurements are recorded in `docs/mask_editor_validation.md`. |
| 1 Identity/preservation | Stable UUIDs and event revisions, rename-safe selectors, independent blur/threshold variants, pinned input arrays, source exclusions, and folder/bundle metadata persistence. |
| 2 Editor/jobs | Separate scrollable window, read-only source context, editable drafts, background snapshots/operations, cancellation/stale guards, and atomic multi-mask publication with rollback. |
| 3 Operations | Per-label 6/18/26-connected objects, exact hemisphere partitions, voxel/physical morphology, and general intersection/union. |
| 4 Allen overlap | Named-region tables, physical volumes, explicit percentage denominator, hierarchy rollups, intersection previews, region Boolean operands, descendants, and hemispheres. |
| 5 NRRD | Explicit mask intent, integer preservation, spatial validation, optional nearest-neighbor alignment, and alignment from saved voxels without the original import file. |
| 6 Verification/docs | Backend and real Qt tests, the full suite, a visible synthetic desktop scenario, benchmarks, and UC-027/028 updates plus UC-030–032. Human verification on the real dataset remains Not run. |

`mask_models.py` owns geometry/identity values; `mask_layers.py` owns revisions,
provenance assembly and publication; `analysis/mask_operations.py` and
`analysis/mask_atlas.py` own numerical operations; `mask_import.py` owns NRRD
interpretation/alignment. `widgets/mask_editor.py` owns editor controls/jobs,
and `widgets/mask_generation.py` runs histogram mask creation in the background.

See [validation details](docs/mask_editor_validation.md) for commands, results,
measured limits, and the distinction between automated desktop checks and
human use-case verification. The design sections below describe the intended
behavior and implementation sequence; their future-tense wording is retained
as a review checklist.

## Outcome

Provide a separate **Mask Editor** window where users can detect and split 3D
objects, split bilateral masks by hemisphere, dilate and erode masks, combine
masks with intersection or union, inspect their Allen region overlap, and
import NRRD masks. Every committed result is an independent layer available to
the existing Regions mask queries and project-saving workflow.

The first complete workflow is: retain two threshold-derived masks from the
same blurred heatmap, open either in the editor, split it into left/right or
ipsilateral/contralateral masks, and query either result without losing the
original masks.

## Existing implementation and integration points

| Component | Reuse | Change needed |
| --- | --- | --- |
| `widgets/neuron_viewer.py` | Histogram thresholds, blur creation, mask registration, `_unique_layer_name()`, query entry points | Stop replacement by name; delegate mask publication and editor lifecycle to focused modules. |
| `widgets/mask_layer_selector.py` | Searchable checkbox selector | Store stable IDs in item data; preserve checked masks across renames. |
| `analysis/mask.py` | Threshold masks, smoothing, atlas-region extraction, volume-increase dilation | Add distinct editor morphology semantics without changing existing percentage-based region dilation. |
| `analysis/set_overlap.py` | Full-transform grid validation and set-specific overlap checks | Extract shared grid validation and reuse a general Boolean backend after the set-specific checks. |
| `analysis/mask_query.py`, `workers.py` | Native-grid queries, background work, cancellation, progress | Preserve the bounded scanner and strengthen validation of edited/transformed mask inputs. |
| `analysis/region_profile.py` | `RegionalProfileAtlas`, `resolve_physical_midline()`, hierarchy closure | Reuse the validated hemisphere boundary and hierarchy; resolve anatomical side explicitly. |
| `_reader.py`, `flatmap_loader.py` | NRRD I/O and header-vector extraction | Add explicit mask import that preserves integer labels, units, orientation, and origin. |
| `widgets/project_workflow.py`, `project_layers.py`, `project_io.py` | Automatic layer saving, array artifacts, legacy bundles, display transforms | Persist mask identity/revisions, watch renames, and publish multiple outputs together. |
| `widgets/comparison_board.py` | Separate-window ownership and reopen pattern | Apply lifecycle conventions to an editor with its own napari view. |

Important compatibility details from the current code:

- `_add_mask_layer()` and `_add_blurred_heatmap_layer()` remove layers sharing
  the requested name. Both need preservation of earlier variants.
- Queries use `value > 0`; Set Overlap uses `value != 0`. Generated binary
  masks behave identically, but imported negative/nonfinite values need an
  explicit policy.
- Registered query masks currently use the atlas's full native array shape
  and identity viewer transform. Physical units are supplied separately by
  the atlas resolution. Applying that resolution again as a viewer scale
  would break existing alignment.
- Mask queries do not currently repeat the complete grid validation at
  launch. A mask transformed after registration must be rejected.
- Existing project bundle `layer_0000` identifiers are storage positions,
  not durable mask identities. Recipe-layer records also use names in some
  recovery paths.

## Design decisions

### Ownership, identity, and revisions

The main viewer owns committed masks. The editor owns temporary previews and
an optional editable draft. Closing hides the editor and preserves its window,
canvas, previews, edits, and active work. **Discard All** explicitly cancels work
and clears temporary editor results while keeping saved masks and the viewer.
Opening the editor again raises the same window. Source/project changes mark
retained previews stale instead of automatically clearing them. This lifecycle
was updated on 2026-12-07 at the user's request.

Use a persistent `layer_uuid` for masks and source heatmaps, with a versioned
mask metadata record. A duplicate layer receives a new UUID while retaining
its source reference. Display names are editable labels. Names and positional
bundle IDs must never become operation keys.

Record the following for each committed mask revision:

- Stable layer UUID, revision identifier, and schema version.
- Exact array artifact/digest, dtype, shape, foreground/label semantics, and
  grid description.
- Source UUIDs and pinned source revisions, with names captured for display.
- Operation and resolved parameters: thresholds, blur sigma, connectivity,
  selected labels/components, morphology settings, region IDs/descendants,
  hemisphere reference, or import/alignment settings as applicable.
- Atlas name/version/resolution and known source-neuron `file_id` provenance.

Persist exact input revisions when an operation consumes them, using the
existing project array store rather than nested copies of every ancestor's
metadata. A later paint edit, rename, deleted source layer, or regenerated
blur must not alter an earlier result's derivation. Renames change display
state; data and spatial-transform changes invalidate cached analyses and
advance the relevant revision. Capture exact edited voxels when needed;
recording individual brush strokes is unnecessary for this issue.

Legacy masks receive identity metadata when adopted/restored, without changing
their data or fabricating unavailable history. Keep existing metadata keys
readable for query, set-overlap, and older-project compatibility.

Separate mask identity from query eligibility: use a general `mask_source`
marker for editor discovery/project storage and set `mask_query_source` only
for masks verified against the active native atlas grid. Extend
`_is_app_created_layer()` and layer-type serialization accordingly. Legacy
`mask_query_source` masks are adopted compatibly; unaligned imported masks
must remain saved/editor-visible without entering neuron queries.

### Foreground and labels

Binary operations use **finite positive voxels** by default, consistent with
documented mask-query behavior. Label inputs use background `0` and retain
positive integer IDs. Reject nonfinite mask inputs with a useful message;
explain negative-value exclusion when adopting numeric Image masks. Preserve
the original Image data rather than silently rewriting it.

For a labeled input, default **Find Objects** to processing each selected
label separately. Identify objects by `(source label, component ID)` so
touching labels are not merged. An explicit **Combine selected labels** action
can create a binary foreground for subsequent operations. New binary outputs
contain only `0` and `1`; imported label volumes retain their integer dtype
and IDs, including IDs greater than 255.

Selecting specific labels produces a new binary mask for the existing query
selector. This supports per-object queries without adding per-label query
semantics throughout the Regions interface.

### Spatial contract

Represent array indices, viewer coordinates, and physical atlas coordinates
separately. The grid record includes shape, array-axis order, a finite
invertible index-to-physical transform in micrometers, the coordinate frame,
and the existing index-to-viewer transform. Avoid unqualified `XYZ`/`ZYX`
conversions: verify mappings with asymmetric landmarks.

General mask-to-mask operations require the same frame, shape, and full
transform. Atlas operations and neuron queries additionally require a verified
native-atlas grid. Revalidate these conditions when launching work and before
publication, including when a user has changed a layer transform.

Keep existing native masks in the current identity viewer convention. Imported
physical coordinates are converted to this convention once when explicitly
aligned to the atlas. Do not globally change atlas/heatmap layer scales.
Operations preserve full-grid output shape so results remain usable by the
current mask scanner; bounding boxes may reduce computation without changing
published alignment.

### Separate editor and jobs

Use a secondary napari viewer window titled **Neuron Navigator Mask Editor**,
with editor controls alongside its slice/3D canvas. Reuse napari rendering and
Labels editing. Do not put the same mutable Layer instance in two layer lists.
Source previews are read-only context; editable drafts have separate buffers.
Committing a draft creates a new mask through **Create Mask**.

Provide controls grouped as **Objects**, **Morphology**, **Combine Masks**,
**Allen Regions**, and **Import NRRD...**, plus source/label selection,
**Preview**, **Create Mask(s)**, progress, and **Cancel**. These are proposed
labels to verify during implementation, not existing interface labels.

Run one editor job at a time. Each immutable request binds project/source,
atlas identity, source UUID/revisions, selected labels, grid, and parameters.
Workers receive arrays/artifact references and values, never live Qt widgets.
Only the GUI thread publishes layers.

Reuse an existing immutable artifact when possible. Otherwise materialize the
input snapshot in a background preparation phase, validating its source
revision before using it. Do not copy/hash an atlas-sized array on the GUI
thread or rely on a read-only view of a mutable buffer as a snapshot.

Check cancellation between bounded steps. Individual SciPy calls may not be
interruptible; cancellation must still suppress publication, and shutdown
must keep worker resources alive until completion. Do not claim immediate
cancellation or terminate a thread inside numerical code. If measurements
show an unacceptable interval, use a tiled equivalent or an isolated worker
process before declaring the operation ready.

Results become visible only after all selected outputs are prepared and
durably saved together. Failure, cancellation, stale inputs, or a project
switch leaves no subset of final masks. Temporary previews are excluded from
query selectors and project saving.

## Implementation stages

Complete each stage's checks before treating it as finished. Current stage
status and evidence are summarized in the implementation update above.

### Stage 0 — Confirm coordinate and window contracts

1. Build a small asymmetric atlas/mask fixture with unequal axis lengths,
   unequal spacing, known hemisphere codes, and recognizable landmarks.
2. Verify the current atlas array, heatmap viewer, SWC-query, and NRRD axis
   mappings. Reuse `RegionalProfileAtlas` boundary resolution; validate the
   left/right mapping from atlas hemisphere values rather than assuming the
   lower array half is left. Do not use the older center-based midline helper
   for the new split.
3. Prototype the secondary viewer's read-only context, editable draft,
   close/reopen, and main-window shutdown using installed napari 0.9.x.
4. Measure representative array allocation sizes and the longest uncancellable
   step for labeling and morphology. Include the documented 25 µm native
   `(528, 320, 456)` grid and an estimate for the loaded finer-resolution grid.
   Record measured timings separately from estimates.

**Exit:** tests pin the coordinate convention; a desktop spike demonstrates
the separate editor view; memory/cancellation measurements identify any
algorithm that needs tiling or a process worker. Record unresolved platform
behavior explicitly rather than assuming the prototype passed everywhere.

### Stage 1 — Preserve masks and establish shared publication

1. Add `mask_models.py` for versioned grid, identity, revision, selection, and
   operation values; add `mask_layers.py` for layer adoption, metadata assembly,
   and publication through the existing project workflow.
2. Replace name-based deletion in mask creation with unique names and UUIDs.
   Preserve multiple blur variants by the same rule. Route histogram masks
   and set-intersection outputs through the common publisher.
3. Change mask-selector item data and selection APIs to UUIDs. Update the
   Regions callers and retain checked selections on rename/refresh. Add
   compatibility adapters where older callers still supply names.
4. Watch name, data, label-paint, metadata, and spatial-transform changes.
   Persist UUIDs/revisions in both folder projects and legacy bundles. Use
   UUIDs for pending-layer recovery, with name fallback only for legacy records.
5. Preserve known source `file_id` lists through operations. For mixed imported
   and generated sources, retain known exclusions and mark provenance as
   incomplete; never imply all source neurons are known. Propagate a neuron-set
   snapshot only when the existing same-snapshot rule is satisfied.

**Exit:** repeated same/different thresholds, merged masks with equal source
counts, blur regeneration, renames, and name collisions retain all previous
mask data and source revisions. Save/reload retains identities, selection
behavior, transforms, and original Image/Labels types.

### Stage 2 — Build the editor controller and job lifecycle

1. Add `widgets/mask_editor.py` and a focused controller, with **Open Mask
   Editor...** entry points in Tools, Histogram mask creation, and Regions
   mask selection. Keep these as thin calls from `neuron_viewer.py`.
2. Populate sources from the main viewer and update them by UUID as layers are
   added, renamed, edited, or removed. Select the active eligible mask on open.
   Respect existing project/source readiness gates for committing results;
   numerical mask operations do not scan the neuron Parquet or require a
   table selection. Atlas actions additionally require a loaded atlas.
3. Add a `MaskOperationWorker` lifecycle patterned after `MaskQueryWorker`,
   with throttled progress, cancellation, stale-result guards, and cleanup.
   Freeze/pin input revisions before launching; in-place paint changes must
   invalidate a result even if `id(layer.data)` is unchanged.
4. Connect project switching, atlas changes, source removal, and window close.
   A rename may update display text without cancelling a job. A data/grid
   change invalidates it while retaining its displayed preview. Window close
   hides and retains the editor; work continues while hidden. **Discard All**
   explicitly cancels and clears temporary work. Reopening must not attach
   duplicate event handlers or destroy/recreate the canvas.
5. Implement batch publication using project artifacts/interface persistence,
   with rollback of UI insertion on failure and a recoverable save-error state.
   Integrate with existing project serialization rather than a second save
   system. If the generic worker replay mechanism is used, register its worker
   and value adapters explicitly; unsupported worker classes currently fail.

**Exit:** a draft can be previewed and saved as a new mask; cancel, close,
project switch, save failure, and late completion preserve committed state.
Existing Data/set recipes still replay unchanged.

### Stage 3 — Add object splitting, hemisphere splitting, morphology, and Boolean operations

Implement pure numerical functions in `analysis/mask_operations.py` and expose
them through the editor. Use the existing NumPy/SciPy dependencies.

| Operation | Behavior and implementation |
| --- | --- |
| Find Objects | True 3D connected components with selectable 6/18/26 connectivity; default 6. Work per selected source label unless explicitly merged. Show component ID, source label, voxel count/volume, and bounds. Generate one component map and create full-grid binary outputs only for chosen objects. |
| Split by Hemisphere | Require verified native-atlas geometry. Partition the entire mask using the validated hemisphere boundary, including a mask joined across the midline. Map index sides to anatomical left/right using the atlas codes. Reference hemisphere is optional for left/right names and required for ipsilateral/contralateral names. |
| Dilate / Erode | Offer positive iteration counts with explicit voxel connectivity, or a physical radius in µm using spacing-aware distance transforms on orthogonal grids. Define radius zero as an explicit copy/no-op; never pass zero iterations as an implicit until-convergence request. Pad erosion so the outside of the volume is background. Require explicit alignment before physical-radius morphology on sheared grids. |
| Intersection / Union | Reduce two or more selected masks in slabs using the shared finite-positive/selected-label rule. Validate compatible frames and full transforms. Return independent binary outputs, including valid empty results with clear feedback. |

Hemisphere outputs must be disjoint and their union must equal the complete
input foreground. Use half-open index ranges at the validated voxel boundary;
do not duplicate or drop a central slice. Hemisphere splitting must not drop
foreground merely because its atlas annotation is background. Missing or
ambiguous hemisphere geometry disables this action with a useful explanation.

Do not label individual chunks independently without reconciling components
across chunk boundaries. For morphology, any crop/tile optimization needs a
sufficient halo and correct global-boundary behavior. Keep the current
`dilate_mask_to_volume_increase()` API and percentage-based callers unchanged.

After these functions exist, route Set Overlap's intersection through the
general Boolean backend while retaining its set-membership freshness checks.
Revalidate native grids at neuron-query launch. Queries continue using the
bounded Arrow implementation and `file_id` as the only per-neuron key.

**Exit:** the priority bilateral workflow works from the separate window;
known small arrays verify exact component memberships, partitions, morphology,
and Boolean results. All operations preserve the original mask and alignment.

### Stage 4 — Add Allen region overlap and region Boolean operations

1. Add `analysis/mask_atlas.py`. Scan foreground and annotation together in
   slabs to count directly annotated region IDs. Resolve names/acronyms from
   the loaded atlas. Keep annotation `0` and unknown IDs visible as separate
   background/unknown categories rather than named anatomical regions.
2. Offer direct-region counts and explicit hierarchy rollups using the existing
   hierarchy closure. Aggregate each direct region once per ancestor. Parent
   and child rows overlap by definition and must not be summed as disjoint
   totals.
3. Show overlap voxels, physical volume, and **% of selected mask** with its
   denominator. Empty-mask percentages are unavailable, not zero or 100%.
   Physical volume derives from the validated voxel transform in µm.
4. Select rows to preview mask/region intersections in the editor as temporary
   Labels overlays in slices and 3D. Reuse the region picker where practical.
   Add hemisphere filtering and an explicit **Include descendants** choice,
   defaulting to the existing region-mask behavior.
5. For selected regions, construct the union of their resolved direct IDs once,
   apply the chosen hemisphere filter, then intersect or union that region
   mask with the selected user mask. Deduplicate parent/child selections and
   publish the result with exact atlas/version, selected IDs, resolved IDs,
   descendants setting, and hemisphere parameters.

**Exit:** a synthetic atlas verifies names, locations, volume, denominators,
parent/child deduplication, hemisphere filtering, background, and both Boolean
operations. Visual checks confirm overlay co-registration.

### Stage 5 — Add explicit NRRD mask import and alignment

1. Add `mask_import.py` for import requests, validation, and alignment.
   Reuse low-level NRRD I/O without going through the existing depth-volume
   conversion, which casts to float32. Keep `_reader.py`'s depth/flatmap reader
   dispatch compatible; **Import NRRD...** supplies explicit mask intent.
2. Accept 3D binary and nonnegative integer label volumes. Preserve IDs/dtype.
   Reject time/vector/RGB or other unsupported dimensions and invalid values
   before registering a query mask. Any conversion of a nonbinary scalar
   image requires an explicit threshold choice, not an automatic cast.
3. Parse `space`, `space units`, `space directions`, and `space origin`, and
   respect the reader's array-axis order. The existing header-transform helper
   supplies vectors/origin but does not by itself establish anatomical space
   or unit compatibility. Normalize supported anatomical conventions to the
   atlas frame and µm; validate units, finite/invertible transforms, and axis
   mapping. Missing/unsupported metadata requires explicit alignment settings.
4. Show the source grid, target atlas, and import interpretation. An already
   matching grid can be adopted. Offer explicit **Align to Atlas Grid** for
   an already anatomically registered volume needing grid conversion. Use
   exact axis permutation/flips where possible and nearest-neighbor sampling
   otherwise, with `0` outside the source. Record the transform and settings.
   This step performs grid conversion, not anatomical image registration.
5. Without an atlas, retain a valid imported grid for compatible mask-only
   operations; atlas/query eligibility remains unavailable until aligned.
   Keep source path and file identity plus saved mask voxels, so reopening a
   project does not require the original NRRD to remain at that path.

**Exit:** binary and multi-label imports work through every editor operation
and, after verified native alignment, Regions queries. Tests include signed
axis directions, permutations, nonzero origins, anisotropic spacing,
mm-to-µm conversion, label IDs above float32's exact integer range, missing
metadata, and mismatched frames. Existing NRRD depth/flatmap tests still pass.

### Stage 6 — Complete integrated verification and use-case documentation

Add focused tests as each stage lands; finish with the end-to-end cases below.

| Area | Required checks | Primary test targets |
| --- | --- | --- |
| Identity/preservation | Repeated thresholds, equal-count merged sources, rename selection, copied UUIDs, source edits/deletion, independent arrays | New `tests/test_mask_layers.py`; existing `tests/test_mask_import_widget.py` and mask-generation fixtures |
| Geometry | Asymmetric axes, unequal spacing, full affine mismatch, post-registration transform edit, native-query alignment | New `tests/test_mask_geometry.py`; existing `tests/test_set_overlap.py`, `tests/test_mask_query_widget.py` |
| Objects/Boolean/morphology | Face/edge/corner contacts, objects spanning slices/chunks, touching distinct labels, empty/full inputs, boundary erosion, physical-radius spacing, exact expected unions/intersections | New `tests/test_mask_operations.py`; existing `tests/test_tools_masks.py`, `tests/test_set_overlap.py` |
| Bilateral split | Disconnected and bridged masks, even/odd axis lengths, reversed hemisphere codes, missing geometry, reference-side naming, exhaustive disjoint partition | New operation/geometry tests using regional-profile atlas fixtures |
| Atlas overlap | Direct and ancestor counts, zero/unknown IDs, explicit percentage denominator, parent/child selection, previews and hemisphere restriction | New `tests/test_mask_atlas.py` and editor integration tests |
| NRRD | Binary/labels, preserved large IDs, units/orientation/origin, explicit resampling, bad metadata and dimensions, existing reader behavior | New `tests/test_nrrd_mask_import.py`; existing `tests/test_nrrd_reader.py` |
| Jobs/editor | Responsive event loop, stale in-place edits, source removal, cancel, close/reopen, project switch, no partial outputs, cleanup | New `tests/test_mask_editor_widget.py`; existing worker/query patterns |
| Persistence/query | Folder autosave and legacy bundle round trip, manual edits and provenance, renamed pending records, save fault injection, known/unknown source exclusions, duplicate display neuron IDs | Existing `tests/test_project_layer_rebuild.py`, `tests/test_project_io.py`, `tests/test_mask_query.py`, provenance acceptance tests |

Use `pixi run build`, focused `pixi run test <test paths>`, and finally
`pixi run test`. Add a focused pure-backend pixi task if needed to avoid Qt
plugin loading, following `test-region-profile`. Run Qt checks with a working
desktop/appropriate CI; sandbox Qt results alone do not establish correctness.
Launch manual verification through `pixi run napari`.

Measure elapsed time, peak process memory, output count, and cancellation delay
for representative connected-component, morphology, overlap, and split jobs.
Preflight allocations from actual shape/dtype: retain a component map and
selected draft, avoid one full-volume copy per unselected object, and account
for float distance buffers and every selected full-grid output. If a job
exceeds the working budget, offer fewer selected outputs or explicit alignment
to a coarser grid; never silently downsample or drop components. Final output
voxels remain exact at the chosen grid.

Update UC-027's existing threshold/set-overlap workflow for preservation and
UC-028's import workflow for NRRD without duplicating them. Add sequential
use cases for the separate editor, bilateral/object split, morphology, and
Allen overlap as needed, using the next available UC IDs at implementation
time. Specify test-data paths outside version control, parameters, actions,
expected results, error/cancel boundaries, and save/reload checks. Record
status **Not run** until each workflow is actually exercised in napari.

## Completion criteria and boundaries

- All five requested feature areas and issue #182 checkboxes have evidence
  from the relevant automated and manual checks.
- The separate editor completes bilateral splitting and Allen overlap in both
  slices and 3D, with no overwritten masks or misregistered results.
- Existing mask queries, percentage-based region dilation, set-membership
  freshness validation, project recipes, and depth/flatmap loading retain
  their behavior except for the explicitly documented foreground consistency
  and result-preservation fixes.
- [Issue #169](https://github.com/nimh-dsst/napari-neuron-navigator/issues/169)
  remains the home for segmentation beyond connected components, such as
  separating touching heatmap hotspots. This editor supplies reusable draft,
  label-selection, and publication infrastructure for that work.
- [Issue #77](https://github.com/nimh-dsst/napari-neuron-navigator/issues/77)
  concerns region-query dilation. Reusing utilities does not silently change
  its query controls or percentage semantics.
- Automatic anatomical registration, a new mask export format, and replaying
  every brush stroke are outside this issue. Exact saved masks and pinned
  operation inputs still survive project restoration and neuron-query replay.

Implementation and automated verification are recorded in the linked
validation report. Human verification of the complete workflows on real data
remains **Not run** in `USE_CASES.md`.
