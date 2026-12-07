# Mask editor verification

Issue [#182](https://github.com/nimh-dsst/napari-neuron-navigator/issues/182) is
implemented on `182-mask-editor`. **Open Mask Editor...** is available in
Tools, Histogram, and the Regions mask page. Completed masks are independent
project layers; previews belong to the separate editor window.

## Reusable editor and macOS fullscreen hiding — 2026-12-07

The user reproduced a frozen image/ghost window when closing the fullscreen
mask editor while Python remained running. This manual observation is separate
from the native OpenGL crash during automated process teardown described below.

Closing now hides the editor on every platform. The same window, graphics canvas,
previews, painted labels, transforms, output name, and result tables remain
available when **Open Mask Editor...** shows it again. Active operations continue
while hidden. On macOS, hiding waits until the native fullscreen transition has
finished; reopening during that transition cancels the pending hide.

**Discard All**, directly below **Create Mask(s)**, explicitly cancels active
work and clears temporary editor layers, edits, object/overlap tables, pending
outputs, and the output name. It retains the editor window/canvas and all source
and saved masks. Late results cannot repopulate discarded work or publish a
cancelled save. If source data, selections, or the project change, existing
previews stay visible but become stale and cannot be saved until recomputed.
Owner/application shutdown stops background workers and hides the editor without
explicitly destroying its window, canvas, or working layers.

Qt's requested window state can change before AppKit finishes animating, and a
spontaneous QWidget state event was absent in the native reproduction. The
macOS helper checks both the native fullscreen style and the completed state
tracked by [Qt Cocoa's native fullscreen notifications](https://github.com/qt/qtbase/blob/v6.8.1/src/plugins/platforms/cocoa/qnswindow.mm#L31-L52).
That private Qt selector is feature checked. If unavailable, the editor stays
open and explains how to leave fullscreen manually rather than forcing teardown.
No dependency changes or napari installation patches are required.

The focused mask/editor/import/query/project group plus existing viewer lifecycle
tests passed **326 tests**, including **40 editor cases**. Checks cover retaining
edits across repeated hides, continuing hidden work, stale preview protection,
cancelling pending hides on reopen, explicit discard during detection/saving,
and owner shutdown retaining working layers. The native macOS rendering
regression also passed:

```sh
NN_RUN_RENDERING_TESTS=1 pixi run test tests/test_mask_editor_rendering.py --tb=short -q
```

Three cycles invoke AppKit's `performClose:` action, check that the native window
is invisible and no longer fullscreen, and reopen the exact same Qt window and
canvas with the same draft layer, edited voxels, and affine. The final cycle
also completes a dilation while hidden, exercises **Discard All**, and successfully
creates another preview using that same viewer. Main-viewer layer identities
and voxels stay unchanged. The expanded
script's screenshot was inspected to confirm that **Discard All** is visible
below **Create Mask(s)**. Ruff and `git diff --check` passed.

This regression is also part of `pixi run test-rendering` on macOS. On 2026-12-07,
the user confirmed that closing the fullscreen mask editor now works. Manual
verification of retained edits, active work, and **Discard All** remains pending.
UC-030 steps 8–9 record the manual sequence, original failure, and successful
dismissal retest. To run the desktop script
directly, use `pixi run python scripts/verify_mask_editor.py --output-dir
<external folder> --fullscreen-cycles 3`.

## Correctness follow-up — 2026-12-07

The three correctness gaps found while auditing issue #182 are fixed:

- Binary operation previews and saved results give newly painted labels visible
  colors. Saving recomputes foreground counts and binary/multilabel status from
  the current preview. Painting and erasing no longer leave stale statistics.
- Saving captures each preview's complete current spatial transform and physical
  grid. Translated, scaled, rotated, and affine-transformed masks retain their
  placement after reopening the project. Masks outside the native atlas grid
  require **Align Selected Mask to Atlas Grid** before neuron queries. Changes
  to preview labels or transforms during saving discard the result.
- Selected overlap rows use the hierarchy and hemisphere settings of the
  completed table calculation, so direct-annotation rows do not silently include
  descendants. Changing controls does not change the meaning of existing rows.

The focused mask/editor/import/query/project regression group passed **145 tests**
with Qt running outside the sandbox. This includes **27 editor cases**, with 12
new cases covering visible painted labels, current counts, project reopening,
four transform types, explicit alignment, recorded overlap settings, and changes
during saving. Ruff and `git diff --check` also passed. The historical full-suite
result below was not rerun for this follow-up.

The expanded visible desktop check completed with exit status 0:

```sh
pixi run python scripts/verify_mask_editor.py \
  --output-dir /private/tmp/neuron-mask-editor-correctness-isolated-2026-12-07
```

On the synthetic unequal-spacing atlas it painted visible label 2 into a dilation
preview, saved **5,438 foreground voxels** with the current multilabel status,
preserved a translated origin, and verified a selected direct-annotation parent
row produced exactly **one voxel**. The edited-label screenshot was visually
inspected. Existing bilateral splitting and exact-partition assertions also
passed. The script now uses a separate napari settings file in its output folder;
this avoids a macOS OpenGL crash during fullscreen-window teardown and leaves
the user's napari preferences untouched. Earlier attempts passed the feature
assertions but crashed during that teardown.

UC-030 and UC-032 include these regression steps. Their human manual verification
status remains **Not run**.

## Automated checks — 2026-12-04

- `pixi run build` completed successfully.
- The full suite passed with **1,862 passed and 9 skipped**. The final focused
  backend/NRRD/editor group passed **37 tests**, including the additional
  editable-background, merged-group preservation, and active-window-close cases.
- `pixi run test-mask-editor` runs the pure numerical/NRRD checks with plugin
  autoload disabled. It requires no Qt context, atlas download, or real dataset.
- The broader mask/editor/project regression group also passed **319 tests**
  before the desktop polish.
- Real Qt tests use actual napari layers and `ViewerModel`, checking editable
  copies, UUID/rename selection, duplicate-layer identity, component splitting,
  hemisphere and Allen actions, NRRD imports, known source exclusions,
  histogram thresholds, project reopening, cancellation, stale edits/transforms,
  source removal/project changes, and save-failure rollback.
- Existing depth/flatmap NRRD reading, mask queries keyed by `file_id`, set
  overlap, and project/provenance replay remain covered by the existing suite.

Run desktop-independent Qt tests with a suitable Qt platform, for example:

```sh
QT_QPA_PLATFORM=offscreen pixi run test --tb=short -q
```

Qt checks were run outside Codex's filesystem sandbox because napari needs its
normal theme cache/platform access. New modules/tests and verification scripts
pass Ruff. Existing unrelated Ruff findings in `neuron_viewer.py` were left
unchanged.

## Visible desktop check

The following command was exercised on macOS with a working OpenGL canvas:

```sh
pixi run python scripts/verify_mask_editor.py \
  --output-dir /private/tmp/neuron-mask-editor-validation-182-final
```

The script opens the main plugin and a separate Mask Editor. Its synthetic
`(40, 32, 36)` atlas uses unequal physical spacing and reversed left/right
hemisphere codes. The bilateral mask contains a thin bridge:

- Connected components finds **one** object.
- Atlas hemisphere splitting creates **two** saved masks.
- The masks are disjoint and their union equals every input foreground voxel.
- The Allen overlap table identifies the **two** synthetic named regions.
- Slice and angled 3D screenshots were captured and visually inspected for
  co-registration. The save action remains visible below the scrollable
  controls, and split previews use different colors with dim source context.

Screenshots and a JSON result are written to the chosen external folder, not
version control. This is an automated synthetic desktop check, not a claim
that a neuroanatomist has completed UC-030–032 on biological data. The use
cases remain **Not run** for human verification.

## Synthetic operation measurements

Each row is a separate process using NumPy/SciPy with one solid cuboid mask.
Timings exclude GUI rendering and project artifact compression. Peak RSS is
for the entire Python process. These are local observations, not bounds for
arbitrary geometry, more labels, or other machines.

| Operation / shape | Elapsed | Peak process memory | Observation |
| --- | --- | --- | --- |
| 6-connected objects, `(528, 320, 456)` | 0.946 s | 1,334 MiB | One component on the documented 25 µm grid shape. |
| Same operation, cancel requested after 250 ms | 0.299 s | 745 MiB | Cancellation observed about 40 ms after the timer request; no final result. |
| Physical erosion, `(132, 80, 114)`, radius 25 µm, spacing 25 µm | 0.097 s | 302 MiB | 133,760 foreground voxels remain. |

Reproduce through pixi:

```sh
pixi run python scripts/benchmark_mask_editor.py --shape 528 320 456 --operation objects
pixi run python scripts/benchmark_mask_editor.py --shape 528 320 456 --operation objects --cancel-after-ms 250
pixi run python scripts/benchmark_mask_editor.py --operation physical-erode
```

The finer `(1320, 800, 1140)` grid has about 1.20 billion voxels. The editor's
24-byte-per-voxel component-workspace estimate alone is about 27 GiB there,
before source snapshots. This is an allocation estimate, not a measured run.
The default **Working memory budget (MiB)** is 2048; oversized requests are
rejected and explain how to choose fewer outputs, a coarser explicitly selected
atlas, or a larger budget. No implicit downsampling or component removal occurs.

## Deliberate limits

- Numerical SciPy calls are not interrupted mid-call. Cancellation is checked
  between steps and prevents result publication. Closing hides a running editor
  while work continues; **Cancel** and **Discard All** explicitly cancel work.
  Owner/application shutdown requests cancellation and waits safely for workers.
- Object tables reject more than 10,000 components with an actionable message;
  users must narrow selected labels or refine their mask. Nothing is truncated.
- Physical-radius morphology requires calibrated orthogonal spacing. Sheared
  grids require explicit alignment first. The existing percentage-based atlas
  dilation API is unchanged.
- NRRD imports accept supported anatomical header conventions or explicit atlas
  axes/native-grid interpretation. Missing units/directions or unsupported
  spaces require an explicit choice. A registration confirmation is required
  when importing against an atlas; nearest-neighbor conversion changes the
  sampling grid and does not anatomically register a volume.
- Inputs and results are retained as exact array artifacts. Brush strokes are
  not individually replayed; edited voxels are saved as the next explicit input.
- No quantitative biological validation or performance claim is made for the
  canonical neuron dataset. Compartment annotations are not used by these
  geometric mask operations.
