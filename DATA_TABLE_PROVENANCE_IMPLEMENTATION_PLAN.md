# Data Table Provenance and Set Replay Implementation Plan

Draft dated 2026-12-03. This extends the Data query implementation with a
reproducible record of where a table and its saved sets came from.

Implementation update, 2026-12-03: the completion work below is implemented.
The historical "Current implementation and gaps" table describes the starting
point. The current architecture and verification record are summarized here.

| Stage | Current status and evidence |
| --- | --- |
| 1 Project/store | Required writable folder, source identity, atomic commits, interrupted-run recovery, and versioned journal events. |
| 2 Cohort origins | Explicit replace/retain/append/remove transitions, source-scoped union/intersection/difference parent edges, and dependency selection that excludes unrelated clustering runs. |
| 3 Annotations | Pinned annotation inputs and replayed edits; cluster-derived tags retain run ID, chosen clusters, scope, file IDs and template; Search-derived tags bind their saved search computation and ranking; region tag origins retain their requests. |
| 4 Clustering | Constructor inputs, whole-source file-ID ordering, actual processed ordering, explicit K-means seed/n_init, stored flatmap x_bins, exact assignment/unassigned verification and label bijections. |
| 5 Set revisions | Immutable query/context bindings, expected members, revision history and legacy completeness status. Updates consuming their own previous revision pin that revision, including complement queries. |
| 6 Replay | Preflight every required input, then execute typed state transitions and numerical workers in isolation. Intermediate Data snapshots are optional caches; fresh rebuild reconstructs state and verifies each boundary. |
| 7 UI/storage | Transactional project/source/recall publication, Return to Working Table, persistent replay reports and per-set verification statuses, readable derivation and Project History. App-created layers autosave; project opening rebuilds native Data heatmaps with pinned source/atlas/member inputs and restores cached derived layers. |
| 8 Verification | Synthetic two-method acceptance and fault-injection tests, plus a visible canonical-source desktop workflow and full-catalog query benchmark. Human-run manual use cases remain Not run. |

Operation schema version 2 separates immutable transition inputs/verification
records from optional Data snapshot caches. Data-state version 5 reads earlier
versions without inventing missing history. Provenance version 1 operations can
still be recalled from their verified snapshots; rebuilding incomplete legacy
history requires recreating its missing steps. Set state is version 3 and
assignment/query state remains version 2.

`provenance_transitions.py` owns cohort/edit/query reconstruction and dependency
bindings. `provenance_reconstruction.py` owns replay preflight, cache decisions,
verification and durable outcomes. `provenance_replay.py` supplies the supported
worker/value adapters. The atomic manifest is the commit authority; its journal
retains immutable request/outcome events and regenerates `executions.jsonl`.
All required artifacts are retained; no garbage collection removes shared inputs.
Project History reads these same records. Portable pipeline packaging under
issue 96 remains separate from the set-recipe implementation.

The user confirmed that recalling a saved set should reproduce the saved
version of its workflow. Later annotation edits, clustering runs, and source
changes must not silently change that version.

The user also requires choosing a writable project folder at project startup.
The folder must exist and the provenance writer must be ready before loading
the project's Parquet or performing work that contributes to a set recipe.

## Proposed behavior

Every saved set carries a recipe rooted in its original Parquet dataset:

```text
Original Parquet
  Region query and its input scope
    Annotation edits, clustering runs, and selections
      Final Data query
        Saved set revision
```

Recalling a set resolves its original inputs and repeats the required steps.
Each step is checked against its recorded result. Verified saved results may
accelerate recall; rebuilding from the original inputs remains possible.

The recipe defines the set. Recorded memberships and clustering assignments
provide verification and reusable results. They also preserve information that
cannot be inferred from a query, such as a user's manual selection or tag edit.

The interface presents the history as readable steps. The underlying records
form an acyclic dependency graph: two sets can share a region query or
clustering run, and a set can depend on another saved set revision.

The full History can include other work in the session. A particular set's
recipe follows only the dependencies needed for its cohort, annotation inputs,
and final membership; unrelated analyses do not become required replay steps.

## Required project folder and automatic saving

### Start or open a project before loading data

The plugin starts with **New Project...** and **Open Project...**. A new project
requires the user to choose or create a dedicated folder. An existing project
uses its existing folder; reopening it does not require a second destination.
Display the active project name, folder, and save status in Data.

Validate the destination, initialize the project manifest and provenance
storage, and establish a single writable project context before enabling
source loading, Data queries, annotation edits, clustering, or set creation.
Check actual writes and atomic file replacement, not only permission flags.
Do not choose a destination implicitly from the Parquet's directory or current
working directory.

Cancelling folder selection leaves the plugin at project setup with those
operations disabled. An unwritable destination cannot start a project. A
recognized existing project is opened rather than overwritten; unrelated
existing files must not be replaced when creating a new project folder.
Other napari functionality can remain available outside the plugin project.

This is a prerequisite for the provenance work, not a later optional save
step. There is no continuing project mode that keeps recipe history only in
memory or waits until the first named set to choose where it will be saved.

### Save the workflow as it happens

Record the project and source references from the first operation. Persist
each operation request before launching its computation. After completion,
write its outputs and completed record, commit the new Data-state reference,
and then publish that state to the interface. The commit/recovery protocol
must distinguish a durable completed operation from interrupted work.

Automatically save coherent query/filter changes, tag/note edits, clustering
results, and named set revisions. Coalesce typing and intermediate editor
drafts; committing a query or starting an operation that consumes it must
flush and capture the actual current settings. Saving a named set remains an
explicit action that creates its immutable revision. Automatic saving also
preserves the working recipe before it has a set name.

**Save Project** flushes pending edits and writes a checkpoint. It is not
required to establish the initial storage destination or retain completed
operations. Orderly close also flushes committed edits. Crash recovery starts
from the last durable state and reports unfinished operations without treating
them as successful.

If storage becomes unavailable or a write fails, show a persistent save-error
state and stop new project mutations/computations until saving is restored.
Retain the current context and any recoverable completed result for retry;
never silently continue with unrecorded work or report a failed save as saved.
Bind workers to their original project identity so switching projects cannot
write results or history into another project's folder.

### Keep the source Parquet external

The selected folder stores recipes, tags/notes, assignments, set revisions,
and required provenance artifacts. Store a reference to the original Parquet
by default; selecting the project folder does not copy or modify the dataset.
An explicit data export remains a separate option. This makes the required
folder practical even with the large isocortex Parquet.

## Example using the current workflow

| Step | Saved operation | Required details |
| --- | --- | --- |
| 0 | Create or open the project folder | Stable project identity, initialized manifest/storage, and a working durable provenance writer. |
| 1 | Open the isocortex Parquet | Original source reference, verified dataset revision, schema, and plugin version. |
| 2 | Query secondary motor neurons | Exact chosen region IDs, atlas/version/resolution, soma or neurite condition, descendants, node-type restrictions, and whole-source or prior-cohort scope. Do not infer a more specific region than the user selected. |
| 3 | Cluster somas into ten clusters | Exact input cohort and ordering, coordinate system, distance metric, algorithm, linkage or other algorithm parameters, seed where applicable, and completed assignment result. |
| 4 | Select soma cluster 7 | A query referencing the specific saved soma-clustering result and label 7, plus any additional manual selection that actually occurred. |
| 5 | Run voxel correlation on that selection | The selection's dependency, exact selected input IDs, resolved region/voxel/type/distance filters, Pearson policy, coordinate/grid parameters, clustering parameters, and result. |
| 6 | Query the desired voxel clusters and annotations | The complete existing `NeuronQuery`, including Boolean groups, named run references, tags, search field, text, and regex mode. |
| 7 | Save a set | A name and revision pointing to the final Data state, with expected member identities and count. |

The voxel run's input selection and the final set filter are distinct steps.
If a voxel run used only some manually selected members of soma cluster 7,
the recipe must preserve that narrower selection.

Recalling this set reconstructs the underlying Data cohort and applies its
final query, so the matching set members are visible while the original table
context remains available. It does not infer the workflow from the final
clustering columns or from the current contents of the region selectors.

## Current implementation and gaps

| Existing component | What can be reused | Missing connection |
| --- | --- | --- |
| `neuron_query.py` | Version 2 typed Data query, search options, named assignment/set references, validation, and evaluation. | A query currently evaluates against a supplied cohort and mutable stores; it does not identify the original cohort recipe or dependency revisions. |
| `neuron_sets.py` | Stable set IDs, names, serialized queries, dependency validation, and live membership. | Sets currently save only their query and evaluate over whichever full Data cohort is loaded. They do not recreate that cohort. |
| `neuron_state.py` | Version 4 Data state containing the full saved cohort, tags, notes, assignments, sets, query, and columns. | No durable pointer to the operations that produced the cohort and annotations. |
| `cluster_assignments.py` | Durable sparse assignments, input IDs, run metadata, parent assignment/cluster references, stable assignment IDs. | Parent references are not a complete derivation. They do not capture every Data filter, arbitrary selected-row subset, or version of annotation inputs. |
| `widgets/analysis_tab.py` | Immutable clustering request and captured input scope. | Persist the complete resolved request and a reference to the exact input Data/selection revision. An active assignment alone cannot explain a selection. |
| `analysis/region_query.py` | Versioned regional-query serialization, atlas/profile identity, scope, and execution metadata. | Connect this result to the Data state it created and persist the operation beyond its transient worker snapshot/status text. |
| `widgets/neuron_viewer.py` | Atlas/custom/compound/mask query entry points, stale-job guards, Data population, Search and annotation handoffs. | Capture origins at those entry points. `_populate_neuron_table()` receives result rows and a retain/replace flag, which are insufficient to reconstruct the query. |
| `project_io.py` | Project/table serialization, source provenance, enhanced-export source hashes, bundled-data checksums, and metadata preservation. | One source registry and recipe store, independent of the current bundled-subset save format. A checksum of a bundled subset is not the identity of the original full dataset. |

Related work:

- [Issue 173](https://github.com/nimh-dsst/napari-neuron-navigator/issues/173)
  already requests project provenance, recreation, and external Parquet
  references. This plan supplies the Data/set recipe foundation for that work.
- [Issue 96](https://github.com/nimh-dsst/napari-neuron-navigator/issues/96)
  requests a History tab and shareable pipeline export. Both should read this
  same operation record.
- [Issue 180](https://github.com/nimh-dsst/napari-neuron-navigator/issues/180)
  tracks subject parsing and existing Parquet correction. A corrected file is
  a new source revision; historical recipes must not silently adopt it.

Issue 173's older requirements mention Label annotations and live sets. Label
and Group annotations have since been removed. The confirmed requirement here
is reproducible saved revisions; reconcile that wording before implementation.

## Design decisions

### Save immutable revisions and keep the working query editable

The current Data query remains interactive while the user works. Saving a set
captures an immutable recipe revision, annotation inputs, and referenced
clustering/set results. **Update Set from Query** creates another revision of
the same set rather than overwriting the history of earlier revisions.

Referencing another saved set pins its revision. Renaming a set or clustering
changes display text; it does not change the saved recipe's identity or inputs.
Deleting a visible registry entry must not discard an artifact still required
by a saved revision.

Recompute against a changed dataset, changed tags, different parameters, or
different software produces a new execution and, when saved, a new set
revision. It cannot overwrite the original result while retaining its identity.

### Separate source identity from its filesystem location

A source record contains an assigned dataset ID, a content revision, path
locators, schema information, and verification information. A moved file can
retain the same content revision. A modified file at the same path cannot.

Use path, size, modification time, and schema for inexpensive checks. Strict
verification needs a content digest or an equivalently verified dataset
manifest; size and modification time alone cannot establish identical inputs.
Reuse trustworthy existing hashes, compute missing hashes in a background job,
and avoid rescanning a large Parquet on every query or keystroke.

All neuron identity remains `file_id`, scoped to the dataset revision. Neuron
display IDs and Subject never become repair, join, or replay identity keys.
The first implementation supports one active dataset per Data branch; do not
silently merge equal file IDs from different sources.

### Record real inputs and resolved parameters

| Operation | Inputs that must be retained |
| --- | --- |
| Atlas/custom region query | Source or parent cohort; atlas content/version/resolution; stable region IDs; chosen and resolved descendant IDs; soma/neurite condition; explicit numeric node-type filters; relevant custom-region definition and version. |
| Compound region query | Existing serialized query AST, input scope/cohort, resolved atlas/profile identity, and whether the result replaced a cohort or added tags to matches. |
| Mask query | Referenced mask data or a complete derivation, content identity, spatial transform/resolution, combination rule, node restrictions, input cohort, and source-neuron exclusions. A mutable napari layer name or Python object ID is insufficient. |
| Data filter/search | Complete `NeuronQuery` plus the exact cohort, annotation revision, and referenced assignment/set revisions. Preserve literal versus regex behavior and the selected field. |
| Selected rows | The selection expression where known and the exact ordered selected file IDs. If selection is manual, an explicit file-ID selection is the reproducible input. Never record only the text “Selected Rows.” |
| Clustering | Exact ordered input cohort, complete resolved run specification, algorithm/dependency versions, random seed where used, atlas/grid/metric inputs, and assigned/unassigned results. |
| Manual tags and notes | The edit, affected file IDs, prior annotation revision, and resulting revision. These human decisions are inputs that must be saved. |
| Tags from query or clustering | Source query/run revision, selected clusters, action scope, tag values/template, and exact affected IDs. Preserve the structured origin; do not recover lineage by parsing tag strings. |
| Cohort replacement, append, keep, or removal | Explicit parent cohorts and the operation producing the new cohort. Shared inputs form branches and merges with recorded union/intersection/difference semantics. |
| Saved set | Final Data-state reference, query, transitive dependency revisions, expected members, count, and membership digest. |

Keep all/assigned/unclustered semantics and valid cluster value zero intact.
Capture numeric type restrictions as used; do not reinterpret axon-typed nodes
as verified biological axons. Replay calls the established analysis backends
and retains their coverage reporting.

Flatmap operations must retain the actual grid and metric inputs, including
stored `x_bins` where applicable, rather than derive a different value using
new defaults. Preserve the existing isotropic flatmap metric and depth weights.

### Keep annotations independent of the visible Data cohort

Introduce project-owned annotation revisions keyed by dataset revision and
`file_id`. A Data state references an annotation revision; filtering or
replacing its displayed cohort does not delete unrelated annotations.

Tag edits can be stored as deltas with periodic checkpoints. Saved recipes pin
the revision they read. Historical recall uses that revision in its own Data
context, retaining the user's current working context so historical annotations
do not overwrite later work.

### Handle clustering identity during replay

Keep the exact completed assignment artifact associated with each run. Record
input order, seed where used, resolved parameters, software versions, and
result digests. Cluster numbers are meaningful only within that run's result.

If a fresh calculation produces the same partition with permuted cluster
numbers, establish an exact one-to-one match using the full member sets before
applying downstream conditions such as “cluster 7.” If memberships differ,
report divergence. Do not silently treat a new numeric label 7 as the old group.
Numerical tolerances for intermediate arrays do not relax exact final set
membership verification.

### Retain an ordered audit log and a dependency graph

Use a single operation system for both views. The append-only execution log
records when actions ran and their outcomes. Immutable operation specifications
and artifact references describe the dependencies required to reproduce a set.
The History tab can show a chronological summary; a set's provenance view shows
only its ancestor steps.

Record successful, failed, cancelled, and stale/discarded outcomes. Only a
successful published operation can advance the Data state or become a saved
set dependency. A successful query returning zero neurons is still a valid
completed result.

## Proposed state model

| Record | Essential fields |
| --- | --- |
| `ProjectManifest` | Stable project ID, format/schema version, source registry and current Data/set revision references. The active folder is a relocatable storage location, not dataset identity. |
| `DatasetSourceRef` | Dataset ID, content revision/digest, source schema, original/current locators, verification status. |
| `OperationSpec` | Operation ID, operation kind/schema version, named input references, canonical resolved parameters, implementation version. |
| `ExecutionRecord` | Execution ID, operation reference, ordering/timestamps, outcome, published output references, diagnostics, counts and verification results. |
| `CohortArtifact` | Ordered file-ID artifact reference, member/order digests, count, source revision, producing execution. |
| `AnnotationRevision` | Parent revision, tag/note edits or checkpoint, affected IDs, producing operation and content digest. |
| `ClusterResultRef` | Assignment/run identity, resolved specification, exact cohort, assignment artifact, unassigned IDs, result digest. |
| `DataStateRevision` | Cohort, annotation revision, required assignment results, and active Data query with pinned dependency bindings. |
| `SavedSetRevision` | Stable set ID, revision ID, name, Data-state/recipe head, expected membership artifact/digest, and provenance completeness. |
| `ReplayRun` | Saved revision requested, source/dependency verification, reused versus recomputed steps, status, result comparison, and resulting context. |

Keep existing Data and region query ASTs. Bind their stable set/assignment IDs
to exact revisions in the recipe's dependency map. Extend AST formats only
where a concrete operation cannot be represented safely with those bindings.

Start a version 1 provenance schema. Advance Data-state version 4 to 5 and set
state version 2 to 3 when their recipe references land. Keep assignment format
version 2 if versioned `run_metadata` references suffice; bump it explicitly if
the assignment payload contract changes.

## Storage and project compatibility

The required project folder owns recipes, annotations, membership records,
and assignment artifacts from the beginning of the session. It references the
original Parquet by default. No annotation or recipe write modifies that source.

A proposed layout is:

```text
project/
  project.json
  sets.json
  provenance/
    recipes.json
    executions.jsonl
    memberships/<digest>.json.gz
    annotations/<digest>.json.gz
    assignments/<digest>.json.gz
    inputs/<digest>.*
```

Required external/manual inputs, such as an otherwise unrecoverable mask, need
verified references or stored input artifacts. Large feature matrices, distance
matrices, rendered layers, and heatmaps are optional caches, not requirements
for defining an ordinary clustering-based set.

Provide storage adapters for the current project format and the external-source
reference format coordinated with issue 173. Do not introduce annotation
sidecars beside the Parquet. Project folder selection and durable writer
initialization are mandatory startup work in this plan; meaningful operations
are automatically persisted from that point. Do not defer this requirement
until the later History UI or first manual Save Project action.

Current bundled projects may contain only the Data subset. That subset can
support snapshot restoration, but it cannot replace a full original source
when replaying an upstream whole-Parquet query or analysis. Preserve the
original source reference separately and report when complete replay requires
locating it.

Write artifacts before atomically committing the execution/state references.
Interrupted saves must not publish recipes pointing to incomplete artifacts.
References shared by saved revisions protect their inputs/results from deletion.

## Replay and verification

1. Resolve the saved set revision and validate its dependency graph, schema
   versions, source identities, annotation inputs, and required external assets.
2. Build the dependency order and identify verified reusable results. Show
   missing inputs or unavailable operations before an expensive computation.
3. Execute through typed backend handlers in a separate context. **Recall** may
   reuse verified results; **Rebuild from Source** recomputes derivable steps.
   Manual annotations and selections are restored from their recorded inputs.
4. Check cohort identities and ordered clustering inputs at each boundary.
   Compare recomputed assignments to the saved result and verify exact final
   set membership. Counts alone are insufficient.
5. Publish the reconstructed Data context only after successful verification.
   Retain the previous working context. Cancellation/failure leaves it intact.
6. Record the replay execution without duplicating the original operation
   history or changing the saved recipe. A deliberately changed computation
   becomes a new execution/revision with a comparison to the original.

Resolve moved source files by verified identity. A changed source, including a
Subject-corrected replacement from issue 180, requires an explicit new source
revision and recomputation to claim a new reproducible result. It must not
silently satisfy the original saved source reference.

Unavailable inputs, unsupported operation versions, invalid regexes, missing
set/run references, dependency cycles, and divergent results have explicit
statuses. Do not drop an unrecognized step or broaden a query to all neurons.
JSON replay dispatches supported typed operations; it does not execute arbitrary
embedded Python, shell commands, or SQL.

## Proposed interface

Before a project is active, show **Choose a project folder to begin**,
**New Project...**, and **Open Project...**. Project-dependent controls remain
disabled until initialization succeeds. Once active, show the folder and
**Saved**, **Saving**, or an actionable save-error status.

At the top of Data, show the source filename, a readable current derivation,
and **Provenance**. Expanding it shows region-query conditions and subsequent
steps, with each step's input/output count, parameters, and result status.

In Sets, add **Recall Set**, **View Provenance**, and **Rebuild from Source**.
Show the saved revision and a concise status such as Verified, Missing Input,
Incomplete History, or Diverged. **Update Set from Query** creates a new saved
revision. Existing **Load Query** remains useful for editing a working query;
it is distinct from recalling the complete saved workflow.

**Return to Working Table** restores the saved working context after browsing
or editing a historical branch. Its reference survives project reopening.
**Project History** lists operation and replay outcomes, per-step counts,
reused/recomputed decisions and details. Set rows expose their latest persisted
verification status. Failed publication rolls back the prior database, table,
annotations and project writer rather than releasing the old context early.

Column selection, sorting, colors, and scene visibility can be recorded for
the broader project History work, but they are not computational dependencies
of a set's membership. Record actual selected IDs where row selection becomes
an analysis input. Do not persist every search keystroke as a separate history
step; commit the evaluated query when an operation or set uses it.

## Implementation stages

### Stage 1 Establish project startup and durable provenance storage

Add Qt-independent `neuron_provenance.py` for the records, canonicalization,
graph validation, and versioned codecs. Reuse existing source metadata/hashes
and define background source verification. Document the boundary between
source identity, output identity, and path location.

Implement the project startup gate and the initial `provenance_store.py`
writer/project adapters in this stage. Require a selected writable folder,
initialize its manifest/log/artifact locations, and persist the first project
and source operations before enabling the later workflow stages. Guard workflow
service entry points as well as buttons so shortcuts or programmatic calls cannot
bypass the requirement. Add checkpoint, error-state, and journal recovery
contracts before building capture on top of them.

Exclude mutable display names, timestamps, and file locations from computation
digests. Include literal annotation text, resolved parameters, dependency
revisions, and input ordering where they affect the result.

Completion checks: JSON round trips, deterministic canonical digests, moved
versus changed sources, dataset-scoped file IDs, cycle rejection, unsupported
versions, and zero-member artifacts. Also cover setup cancellation, unwritable
folders, existing-project reopen, unrelated nonempty folders, write failure,
and absence of any Parquet copy during initialization. No project operation
can run without a durable destination.

### Stage 2 Capture complete Data cohort origins

Add a workflow service and route atlas/custom/compound/mask population through
it. Capture immutable requests before worker launch and attach completed
execution references only when the corresponding result is published. Record
replace, retain, append, remove, and explicit-selection operations. Capture the
Data state independently of presentation controls.

Completion checks: the same result IDs reached through different queries keep
different histories; sequential queries and appended cohorts retain all
parents; cancelled, failed, and stale workers do not advance the Data head.
Completed operations survive restart without a manual Save Project action,
and workers cannot publish into another project's storage after a switch.

### Stage 3 Version annotation inputs and record derived tags

Add `annotation_store.py` with dataset/file-ID keys, revisioned edits, and
checkpoints. Route inline tags/notes, bulk edits, deletion/undo, region-derived
tags, Search annotations, and cluster-to-tag conversion through the same
service. Attach each Data state to the exact annotation revision it reads.

Completion checks: manual edits replay, unrelated annotations survive cohort
changes, cluster-derived tags retain structured origins, and historical recall
does not overwrite later annotations.

### Stage 4 Bind clustering to exact inputs and results

Persist the complete resolved clustering request and input Data/selection
reference alongside the existing durable assignment. Capture actual input
ordering, seed and dependency versions. Include Analysis and Regional
Clustering. Retain stable run identities through display renames.

Completion checks: soma-ten-clusters to selected-cluster-seven to voxel
correlation preserves its actual cohort; partially selected cluster members
are distinguishable from the whole cluster; zero/unclustered and label
permutation cases remain correct.

### Stage 5 Save reproducible set revisions

Extend `NeuronSet`/`NeuronSetStore` with revisioned recipe bindings and expected
members. Reuse the existing Data query codec and bind referenced sets/runs
transitively. Replace the new-set UI's live-membership promise with the saved
revision behavior confirmed here. Keep the working query editable.

Existing version 1/2 live definitions retain their legacy behavior until a
reproducible revision is saved; identify them clearly as legacy definitions.
Do not invent their missing region-query history. A recovered revision can
use the known saved cohort as an explicit file-ID selection, with provenance
marked incomplete for the unavailable earlier steps.

Completion checks: later tag/run/set edits do not alter a saved revision,
renaming does not break it, updates create revisions, and legacy projects
continue to open without false claims of full historical replay.

### Stage 6 Implement replay against backend services

Add `provenance_replay.py` with typed handler registration, source/artifact
resolution, dependency ordering, cancellation, result reuse, fresh rebuilding,
and verification. Reuse the numerical/query backends instead of simulating
widget clicks. Add immutable replay contexts before integrating historical
restoration into the live Data UI.

Completion checks: a fresh session reproduces the example workflow and exact
members; edited/missing inputs and numerical/membership divergence are reported;
failure/cancellation preserves the active working state.

### Stage 7 Integrate project storage and the provenance interface

Extend the storage foundation from Stage 1 to persist complete reachable
recipes and required inputs alongside source references; restore dependencies
before evaluating sets. Integrate **Provenance**, **Recall Set**, and **Rebuild
from Source** in Data/Sets. Complete legacy-format adapters and use the same
execution records for issue 96's History/pipeline export design. Folder selection
and automatic persistence are already required by this point.

Completion checks: repeated save/load/recall, relocated sources, interrupted
writes, existing bundled projects, future reference-based projects, and shared
dependency retention. A filtered bundle cannot masquerade as the original
whole source. Test disk-full/permission-loss handling, retry, crash recovery at
commit boundaries, and idempotent reopen without duplicated operations.

### Stage 8 Document and verify the scientific workflow

Extend UC-007, UC-009, UC-026, and UC-027 rather than duplicate their workflows.
Document required folder selection, automatic saving, the source, atlas, exact
region query, cohort counts, two named runs, tag operations, and final set for
a repeatable manual test. Keep status Not run until exercised in napari.

Verify both themes, folder-selection cancellation, reopening automatically
saved work, storage failure/recovery, missing-source recovery,
progress/cancellation, historical annotations, and an exact member-ID comparison
after recall from a fresh session. Report actual tested neuron counts and
algorithms for any result comparisons. Test the full canonical dataset in addition to synthetic cases
before making a full-dataset reproducibility claim.

## Validation strategy

Use pixi for automated checks and run Qt tests outside the sandbox with working
desktop support. Proposed focused modules are `test_neuron_provenance.py`,
`test_provenance_replay.py`, `test_annotation_store.py`, and
`test_provenance_widget.py`, alongside the existing query, assignment, region,
set, and project-I/O tests.

The central integration fixture should have duplicate displayed neuron IDs,
overlapping sets, manual tags, a regional query, two dependent clustering runs,
unassigned neurons, and a final saved recipe. Verify original versus replayed
file-ID memberships, annotation revisions, assignment partitions, and pinned
parameters. Include source relocation/change, legacy partial history, stale
jobs, corrupt/missing artifacts, dependency cycles, and changed defaults.

Project-lifecycle tests must verify that no source/region/tag/clustering/set
operation bypasses initialization; completed work is retained without clicking
Save Project; interrupted writes do not advance the saved state; failed saves
block further unrecorded work; and reopening uses the same project folder with
source references intact.

Canonical-source scripted acceptance passed on 2026-12-03 using
`scripts/verify_set_recipe_workflow.py`: MOs including descendants yielded 1,898
neurons from the full external isocortex Parquet. Hierarchical/Ward soma clustering
produced ten clusters; cluster seven had 118 members, of which 117 were explicitly
selected for corrected Pearson voxel correlation/hierarchical-average clustering.
The tagged final set contained 19 neurons. A fresh widget/session rebuilt identical
member IDs, and returning restored later working annotations. Rebuild took 23.50 s
in that run. No source data changed or was bundled. The full 18,621-neuron catalog
query-engine benchmark had median 13.56 ms and p95 13.89 ms over 30 evaluations;
it excludes table rendering. Dark/light controls were inspected. Local artifacts
are in `/private/tmp/nn-recipe-canonical-completion-v2/`.

Automated acceptance additionally covers missing intermediate Data caches,
cohort merges, unrelated-operation exclusion, cluster-label permutations,
changed assignments, missing/unsupported inputs before computation, durable
cancelled/failed/verified outcomes, manifest/artifact write failures and retry,
failed cross-source publication, failed project switches, annotation branch
isolation, Search ranking/tag reconstruction, self-referential set updates,
actual analysis-scope counts in replay reports, and state migration.
The complete suite passed with 1,821 tests passed and 9 skipped; after the final
history-count and regional-unassigned reporting adjustments, all 28 focused
acceptance/reconstruction/regional-widget tests passed. Ruff checks passed for
the new provenance modules, acceptance tests and verification script.
UC-007/009/026/027 remain Not run for their
complete human manual procedures; this scripted evidence does not claim otherwise.

Layer restoration follow-up on 2026-12-03: native Data single/individual/set
heatmaps automatically persist source/atlas/member inputs, result checksums and
display settings. Opening a project rebuilds these volumes before publication;
other app-created layers restore from saved arrays. Missing atlases retain their
recipes with an explicit recovery status and retry when the atlas loads, or via
Rebuild Layers. Older Greek-named table-only heatmaps recover from recorded
members with an explicit legacy-defaults notice; unknown recipes are not guessed.
The full suite passed with 1,826 passed and 9 skipped. A visible scripted desktop
check recreated three heatmaps in a fresh viewer without a manual checkpoint and
verified exact volumes and display state in both themes. Local report and
screenshots: `/private/tmp/project-layer-rebuild-desktop/`.
