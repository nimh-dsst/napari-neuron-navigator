# Data Table Query Implementation Plan

Implementation status on 2026-12-03: stages 1–7 are implemented. Stage 8's
documentation, canonical-source scripted acceptance and query-engine profiling
are complete; the full revised human-run
manual use cases remain **Not run**. This plan covers
[issue 179](https://github.com/nimh-dsst/napari-neuron-navigator/issues/179).

## Implementation record

| Stage | Status | Evidence |
| --- | --- | --- |
| 1 Independent state/query model | Implemented | `neuron_state.py`, `neuron_query.py`; pure query/state tests. |
| 2 Consolidate annotations into Tags | Implemented | Label/Group columns and writers removed; legacy Group values become tags on import. |
| 3 Full-query sets | Implemented; membership policy superseded | Complete queries and shared evaluator remain. The provenance plan now makes newly saved sets immutable revisions; v1/v2 legacy live sets remain readable. |
| 4 Unified query editor | Implemented | Nested all/any rules, text search, named sources, explicit empty selections, and invalid-query feedback. |
| 5 Columns multiselect | Implemented | Stable field/assignment keys, persistent choices, and all-hidden selection handling. |
| 6 Required clustering names | Implemented | Analysis and Regional Clustering capture names before computation and reserve them until completion/cancellation. |
| 7 Persistence/integration | Implemented | Version 5 independent Data state, version 3 sets, version 2 queries/assignments, project/enhanced-data adapters, and migration tests. |
| 8 Documentation/desktop verification | Scripted checks complete; human checks pending | Canonical-source two-clustering recipe rebuilt exactly; full-catalog query benchmark recorded below. Full UC-007/009/020/021/025/026/027 human manual workflows remain pending. |

The later provenance plan is authoritative for saved-set membership and project
startup. References below to live membership or a future project-folder adapter
describe the original query-only milestone, rather than work still to implement.

On 2026-12-03, `scripts/verify_set_recipe_workflow.py` exercised a visible napari
viewer with the full external `isocortex_total_right_brainglobe_flatmap.parquet`
source and `allen_mouse_25um_v1.2`. MOs including descendants produced 1,898 Data
neurons. Hierarchical/Ward soma clustering requested and produced ten clusters;
cluster seven contained 118 neurons. Corrected Pearson voxel correlation with
hierarchical/average clustering used an explicit 117-neuron manual subset.
Cluster-derived tags and the final query defined a 19-neuron set. Reopening a
fresh widget/session and rebuilding reproduced all 19 file IDs exactly, while
Return to Working Table restored edits made after the saved revision.

The same script profiled a combined tag/cluster/regex query over all 18,621
catalog file IDs, using synthetic categories solely as benchmark inputs. Across
30 fresh evaluations, median was 13.56 ms and p95 was 13.89 ms. This measures the
query engine, not QTableWidget rendering. Source opening/verification took 16.92 s;
the scientific recipe rebuild took 23.50 s in this run. These are local observations,
not performance guarantees. The Parquet size/mtime stayed unchanged and no neuron
Parquet was copied into the project. Dark/light set controls were inspected.
Local report and screenshots: `/private/tmp/nn-recipe-canonical-completion-v2/`.

The complete automated suite passed with 1,821 tests passed and 9 skipped.
The final history-count/regional-unassigned adjustments also passed all 28
focused acceptance/reconstruction/regional-widget checks.

On 2026-12-02, a scripted desktop smoke check exercised a visible napari viewer
with `allen_mouse_25um_v1.2` and the first 12 catalog neurons from
`/Users/lawrimorejg/repos/napari-neuron-navigator/isocortex_total_right_brainglobe_flatmap.parquet`.
It completed a named hierarchical/Ward soma clustering, combined tags with a
named-cluster query (7 of 12 matched), created a live set, hid all columns while
preserving row selection, round-tripped Data state, and used an actual mouse
click to deselect All clusters while leaving the dropdown open. Blank-name
execution was blocked. The source file's size and modification time were
unchanged. Light/dark screenshots were inspected and the table was moved ahead
of the Sets section for readability.

Local smoke artifacts are in `.cache/query-interface/` (gitignored). This
bounded smoke check does not establish that the complete manual workflows or
full-dataset query performance have been verified.

Automated validation for the initial implementation on 2026-12-02:

- `pixi run test --junitxml=/private/tmp/nn-query-final-tests.xml` outside the
  sandbox with working Qt: **1,758 passed, 9 skipped**, in 98.25 seconds.
- Ruff's full configured checks passed for the new query/state modules, the
  rewritten set store, and the new tests. Import/undefined-name checks passed
  for all changed Python files.
- `git diff --check` passed. No source-database file was changed.

Search refinement on 2026-12-03 adds field-specific identifier/annotation search
and an explicit Regex mode. The 79 focused query/state/set/widget checks passed.
A scripted napari desktop check verified field isolation from a run named
`Soma 10` with cluster values 1 and 10, exact-tag regex matching, saved search
restoration, and invalid-pattern feedback. Light/dark screenshots were inspected
in `/private/tmp/neuron-search/`. That smoke check used two synthetic display
rows and did not read or alter a source dataset. Full manual UC-026 remains
Not run.

Final validation of the search refinement: `pixi run test
--junitxml=/private/tmp/nn-field-regex-tests.xml` passed with **1,778 passed,
9 skipped** in 99.22 seconds, outside the sandbox with working Qt. The changed
query modules/tests passed Ruff, and `git diff --check` passed.

Group-annotation removal on 2026-12-03 completed with **1,784 passed, 9 skipped**
in 95.50 seconds using `pixi run test --junitxml=/private/tmp/nn-no-group-full.xml`
outside the sandbox with working Qt. Regression coverage includes legacy Group
values becoming deduplicated tags, saved Group column choices revealing Tags,
legacy Parquet import, source bytes remaining unchanged during export, and
Boolean query groups continuing to work. A scripted desktop smoke check verified
the table and search dropdown in light/dark themes; screenshots are in
`/private/tmp/neuron-no-group/`. Full manual use cases remain Not run.

Subject search was subsequently removed from both the dedicated field and the
combined identifier/annotation search. The 86 focused query/state/set/widget
checks passed in 4.66 seconds; saved Subject-specific searches remain invalid
for explicit repair. Bug #180 was created with `gh` to track the filename parser
fix and correction of existing Parquet metadata.

## Outcome

Give the Data table one query interface for tags, named cluster assignments,
sets, and text search. Replace preset table views with a Columns multiselect,
remove the Label and Group annotation fields, and require a name before starting any
clustering run. Keep queries, column visibility, row selection, and scene
visibility independent.

The query operates on the neurons loaded into Data. Filtering hides rows;
it does not change the underlying Data cohort or remove its annotations.

## Project storage boundary

The governing guardrail is:

> Keep query and annotation state independent of source-Parquet storage so it
> can be persisted in a required project folder later.

Tags, cluster assignments, set definitions, saved queries, Data cohort
membership, and column choices are project-owned state. Their serializers must
work without opening, modifying, exporting, or copying the source Parquet.
The source-dataset reference is separate from that state. A future project
loader supplies the referenced dataset and restores its saved Data cohort.

[Issue 173](https://github.com/nimh-dsst/napari-neuron-navigator/issues/173)
owns requiring a project folder, referencing the original Parquet by default,
optional bundled data exports, source relocation, and replayable provenance.
Implementing issue 179 does not require those storage changes first. Existing
Save Project behavior continues until its backend is changed by issue 173;
the new query feature must not introduce another dependency on bundled or
enhanced Parquet files.

Before implementing issue 173, reconcile its stale requirement to preserve
Label annotations with issue 179's removal of that feature.

## Integration points before implementation

| Area | Current implementation | Planned change |
| --- | --- | --- |
| Table and metadata | `widgets/neuron_table.py` defines `NeuronEntry`, `NeuronMetadataUpdate`, fixed column indices, and preset views. | Extract serializable row state from Qt, remove Label, and identify visible columns with stable keys. |
| Row filtering | `NeuronTableWidget.apply_filters()` combines widget values with cluster and manual-heatmap filters supplied by `NeuronViewerWidget`. | Evaluate one complete query against a shared context. |
| Cluster selection | `neuron_table_ops.py` treats an empty `ClusterFilterSelection` as unrestricted; `_ClusterFilterComboBox` restores All clusters when the final choice is cleared. | Distinguish an absent condition from a condition selecting zero clusters. |
| Sets | `neuron_sets.py` stores `AnnotationRule`; its members are evaluated against the full current Data cohort. | Store the common query definition and retain live membership. |
| Clustering | `AnalysisTabWidget` publishes through `ClusterAssignmentStore.add_result()`. Regional Clustering publishes through `NeuronViewerWidget._on_regional_clusters_ready()`. Both generate names. | Capture and validate an explicit run name before work starts, then publish it unchanged. |
| Other annotation writers | Compound regional queries can apply Label; Regional Clustering can overlay Label/Group. | Use Tags for categorical annotations and retain Notes. |
| Persistence | Table state already contains rows, named assignments, and set definitions. `project_io.py` also writes enhanced annotation columns. | Extend the independent state contract and adapt existing readers/writers. |
| Set-derived outputs | Set heatmaps capture member IDs; spatial overlap rejects masks with stale membership. | Preserve those contracts while changing how membership is evaluated. |

Paths in this table are relative to `src/napari_neuron_navigator/`.

## Query behavior

Use a structured rule editor with Field, Condition, and Values. The initial
interface offers Match all rules and Match any rule; an Add group action
supports parenthesized combinations. Ordinary users do not need to type a
query language.

| Field | Conditions | Stored identity |
| --- | --- | --- |
| Tags | Has any, has all, has exactly, has none, is empty, and tag-count comparisons. | Existing tag values; preserve current exact tag matching. |
| Cluster | In selected clusters, not in selected clusters, is assigned, is unclustered. | Assignment ID plus integer cluster values. Every condition identifies its run. |
| Set | In any selected set, in no selected set. | Stable set IDs. |
| Text | Literal or regex search in a selected identifier/annotation field. | Search text, field, and regex mode. |
| Manual heatmap membership | In the source-neuron membership of a chosen heatmap. | Captured `file_id` values and source description, independent of the layer's mutable name. |

Manual heatmap membership becomes a visible condition in this same editor.
It must not remain a hidden intersection controlled elsewhere in Data.

For example, the editor can express:

```text
Tags has all [reviewed, cortical]
AND (
    Cluster in run [Soma comparison] is one of [1, 3]
    OR Set is in [Reference cohort]
)
AND Tags has none [artifact]
```

Search is an additional condition in the same query definition, combined with
the rule group using AND. As revised on 2026-12-03, **Search in** defaults to
Neuron name / File ID and offers Neuron ID, Tags, Notes, and
Identifiers and annotations. Only these explicit fields are indexed; clustering
names/numbers and arbitrary cached metadata are excluded.

Literal search ignores case and requires every whitespace-separated term in
the selected field. **Regex** enables case-insensitive regular-expression
matching, applied separately to each tag for Tags searches. Invalid patterns
produce an invalid-query result and preserve the definition for correction.
Query payload version 2 stores the field and regex setting; version 1 broad
searches migrate to Identifiers and annotations with clustering text excluded.
Both settings survive live-set capture, integration restrictions, and project
state round trips. Search works independently of visible columns. Neuron ID
uses cached metadata when available. Subject is excluded from Data table text
search, including the combined field, while
[issue #180](https://github.com/nimh-dsst/napari-neuron-navigator/issues/180)
tracks the subject-parsing/data repair. Saved Subject searches remain invalid
until the field is changed. Do not scan node data per keystroke.

### Empty selections and invalid references

- No query condition means all neurons in the Data cohort are eligible.
- An enabled positive membership condition with no chosen values matches no
  neurons. Empty tag selections do not substitute for Is empty.
- Unchecking All clusters removes assigned cluster values and leaves that
  checkbox unchecked. It preserves an independently selected Unclustered
  option. With neither selected, that condition matches no neurons.
- All neurons removes the cluster restriction explicitly. Clear query removes
  every condition and search term while retaining column choices.
- Is unclustered is relative to the condition's named assignment, including
  cohort neurons that were outside that run. Preserve existing handling of
  valid cluster values such as zero.
- A missing assignment, missing set, unsupported rule, or set-reference cycle
  produces an invalid-query state. Preserve the definition for repair and
  disable actions using its matching result. Never silently drop a condition
  or replace an invalid query with All neurons.

An unfinished cluster rule shows an invalid-query message until a source is
chosen. A deliberate empty cluster selection is valid and reaches the evaluator.

## State architecture

Introduce three focused boundaries and keep existing stores where possible:

1. `neuron_state.py` holds Qt-independent row metadata and the Data-state
   encoder/decoder. Move the existing entry/update value objects here and
   re-export them from the widget module while callers are updated.
2. `neuron_query.py` holds immutable query conditions, Boolean groups,
   validation, serialization, and evaluation. A query context supplies the full
   Data cohort, cached metadata, assignments, and a set resolver. This module
   does not import widgets, perform file I/O, or choose an active clustering.
3. A Data query controller owns the active query, its validated result, and
   revision-based invalidation. Widgets edit that state and render its results;
   persistence adapters consume the same state without scraping controls.

The evaluator returns matching `file_id` values and validation diagnostics.
Evaluate each referenced live set once per evaluation context and reuse its
membership. Annotation, cohort, assignment, and set-definition edits invalidate
the relevant results. Column and sort changes do not invalidate membership.

Use `file_id` for every row lookup, join, selection, and membership operation.
Scope it to the loaded source-dataset identity; do not create a global registry
based on display names. Canonicalize persisted IDs consistently with the
existing assignment store and reject ambiguous identity collisions at import.

Serialize these components as separate fields in the table-state payload:

| State | Contents |
| --- | --- |
| Cohort and annotations | All saved Data `file_id` values and their metadata, independent of filtering and selection. |
| Cluster assignments | Existing assignment registry, stable IDs, names, sparse memberships, and run provenance. |
| Neuron sets | Stable set IDs, names, and complete query definitions. |
| Active query | Versioned search and Boolean rule definition. |
| Column visibility | Versioned visible-column keys, with clustering columns keyed by assignment ID. |

Version the new query and set payloads and advance the table-state version
when their codecs land. Reuse the current assignment format unless its content
actually changes. Keep the project bundle format and source-copy policy under
issue 173. Restore cohort/annotations, assignments, and set definitions before
validating and applying the active query and column choices.

Continue using the existing `QTableWidget` to render the first implementation.
Apply evaluated membership in one batched row-visibility update, preserving
selection by `file_id` through sorting. A model/view rewrite is unnecessary
for this issue.

## Implementation stages

The stages below describe the implementation and its intended checks. Their
current status and remaining manual verification are recorded above.

### Stage 1 Establish the independent state and query model

Add `neuron_state.py` and `neuron_query.py`, extract the existing metadata
objects, and define the query context/controller interfaces. Implement group,
tag, text, cluster, explicit-file-membership, and set-reference predicates.
Validate field/operator combinations and set-reference cycles. Keep set
resolution behind an interface to avoid circular imports between the query
model and the set store.

**Completion checks:** Pure tests cover duplicate displayed neuron IDs,
multiple named assignments with the same cluster numbers, empty selections,
missing references, nested groups, text matching, and serialization. A
state/query round trip works without a Parquet file or Qt application.

### Stage 2 Remove the Label and Group annotation fields

Remove `NeuronEntry.label`, `NeuronMetadataUpdate.label`, the Label column,
Label filters, and Label predicates. Update column-index users as the registry
is introduced; do not leave shifted indices pointing at the wrong metadata.

The 2026-12-03 refinement also removes `NeuronEntry.group`,
`NeuronMetadataUpdate.group`, the Group column, search field, and overlay option.
Search result roles and regional-neuron-list names are written as tags.
Saving a regional neuron list is labelled **Save & Tag Neuron List...** to make
its effect explicit. Boolean query groups remain available.

The version 4 Data-state reader converts saved Group values into ordinary tags
without duplication and maps a saved Group column choice to Tags. Project and
legacy-enhanced-Parquet readers use the same conversion. New exports do not
generate a Group annotation column; any pre-existing source column stays opaque.
A saved search specifically targeting Group is retained as invalid until the
user chooses a replacement field, rather than being silently broadened.

Remove the Label result action from compound regional-query controls and its
completion handler in `widgets/neuron_viewer.py`. Remove the Label annotation
overlay from `widgets/regional_clustering.py` and its provider. Stop generating
`neuron_label` annotation state/columns in `project_io.py`.

Preserve tags, Notes, neuron/region display labels, cluster integer
labels, dendrite-type coverage controls, and napari Labels layers. The existing
`label_sort_key()` also sorts tags; retain that behavior or rename the helper
with its callers. Do not remove it solely because its name contains label.

Do not add a Label compatibility mode or label-to-tag conversion. Readers
must not silently broaden a saved rule containing a removed Label predicate;
report that rule as unsupported. Retain supported tag-only definitions through
the normal state reader. Do not rewrite the source Parquet to remove a
pre-existing source column.

**Completion checks:** Annotation, regional-query, overlay, and export tests
use tags without Label or Group. Removing annotations does not change cluster labels, mask
layers, natural tag sorting, or source data.

### Stage 3 Generalize live sets to complete queries

Replace `AnnotationRule` in `neuron_sets.py` with the shared query definition.
Keep set IDs, case-insensitive name uniqueness, and live membership over the
entire current Data cohort. Saving or updating a set captures all active query
conditions, including search, named clustering, other sets, and explicit
manual-heatmap membership when present.

Validate references on save/update and evaluation, including indirect cycles.
Do not let the table's active query redefine the context against which a saved
set evaluates. Rename preserves identity; deleting a referenced set leaves a
visible unresolved reference rather than widening dependent queries.

Adapt `widgets/neuron_sets.py`, `widgets/set_overlap.py`, and the set-heatmap
handoff to request membership from the shared evaluator. Preserve Show Members,
Load Query, Update Set, and Delete Set. Show Members explicitly installs a
set-membership query and selects its matching rows.

Retain creation-time membership snapshots in heatmap metadata and existing
stale-membership validation for derived masks. A standalone frozen-membership
set type is deferred; this issue implements live sets backed by full queries.

**Completion checks:** Tests cover live updates, overlapping sets, zero-member
sets, referencing/renaming/deleting sets, cycle rejection, combined search and
cluster conditions, stable IDs, and stale heatmap rejection. Creating a set
from a narrowed query preserves the same matching membership at creation.

### Stage 4 Install one query editor above the Data table

Add `widgets/neuron_query.py` with Field, Condition, and Values rows, all/any
groups, value search, individual removal, and Clear query. Add the text search
box, result count, and an explicit empty-result or invalid-query state. Batch
annotation-driven refreshes and debounce typing so the interface does not
rebuild catalogs for every cell notification.

Replace the old Label/Tag/matching/count/exclusion/Set filter rows and the
separate cluster/manual-heatmap row filters. Reuse suitable selector behavior
from `widgets/tag_selector.py` and `_ClusterFilterComboBox`, fixing the latter's
automatic reselection and implicit empty-means-all representation.

Make `NeuronViewerWidget._apply_neuron_table_filters()` and programmatic
handoffs update the shared query rather than reapplying hidden intersections.
Audit regional-cluster selection, Show Members, and other filter-reset paths.
The active assignment for coloring and heatmap actions remains distinct from
each query condition's stored assignment ID.

Keep tag-editing tools separate from query controls and preserve their explicit
Displayed rows, Selected rows, and Entire table scopes. Filtering does not
implicitly edit layer visibility or change existing analysis-scope semantics.
Existing actions that reveal a particular cohort should perform an explicit
query replacement and preserve unrelated stored annotations.

**Completion checks:** Widget tests exercise combining conditions, clear/reset,
zero-match feedback, deselecting All clusters, independent Unclustered choices,
querying two runs, invalid references, sorted row identity, and existing action
scopes. Changing the active assignment cannot silently reinterpret a query.

### Stage 5 Replace preset views with the Columns multiselect

Introduce a column registry keyed by semantic field names and
`cluster:<assignment_id>`. Replace `_TABLE_VIEW_DEFINITIONS` and the Table view
combo with a checkable Columns dropdown that stays open across selections.
Persist visible keys rather than integer column offsets or header text.

Include all supported existing columns and individual named clustering
columns, excluding Label. Preserve choices through querying, clearing,
sorting, tagging, and saving/loading. Newly created clustering columns are
initially visible; existing explicitly hidden columns stay hidden. Renaming a
run changes its display text without changing its visibility key. Deleting a
run removes its obsolete column choice without affecting the cohort.

If every column is deselected, retain the matching count and show a Choose
columns message. Hidden fields remain searchable and usable in predicates.
Move set management to an always-accessible collapsible Sets section, since
there will be no Sets preset view. Change `show_metadata_columns()` callers
to reveal the required fields additively instead of switching to a preset.

**Completion checks:** Tests cover multiselection, all-columns-hidden behavior,
rename/delete/add cycles, stable keys after index changes, persistence, query
and selection independence, and metadata-writing workflows that reveal Tags
without overwriting the user's other choices.

### Stage 6 Require names before all new clustering runs

Add Clustering name controls to Analysis and Regional-Profile Clustering.
Trim and validate the name before scope preflight, feature construction,
workers, or other clustering computation starts. Empty or whitespace-only
names block the run with inline feedback; placeholders do not satisfy the
requirement. Run-button availability must also retain existing data, atlas,
scope, and busy-state checks.

Capture the submitted name with the immutable request/pending context. Update
`ClusterAssignmentStore.add_result()` to accept that name separately from the
algorithm/method name. Carry it through completion, assignment publication,
table headers, selectors, project state, and exports. Renaming after completion
continues to use the stable assignment ID.

Cover Soma Location and Voxel Correlation in CCFv3 and flatmap coordinates,
plus the Regional-Profile Clustering paths. Replace the regional publication
call to `next_run_name()`. Audit `NeuronTableWidget.update_cluster_assignments()`
so it cannot create an automatically named duplicate result as a fallback.
Loading an already named saved assignment does not start a new run or require
a new prompt.

Retain the registry's unique-name requirement, validating duplicate names
before starting instead of silently suffixing the submitted name at completion.
Reserve the pending name or reject a conflicting rename while the run is in
flight. Cancellation/failure releases that reservation and creates no result.

**Completion checks:** Tests prove blank names start no preflight or worker,
all supported paths retain the submitted name, edits made while a run is in
flight cannot rename its result, and failure/cancellation leaves the registry
unchanged. Numerical clustering inputs and results are unaffected by naming.

### Stage 7 Connect persistence and complete integration validation

Extend the Qt-independent table-state codec and adapt `export_state()`,
`import_state()`, enhanced-Parquet metadata, and current project save/load
paths. Restore the complete saved cohort, including hidden and unselected
rows. Restore referenced stores before evaluating saved queries. Presentation
state must not be reconstructed from whichever columns happen to be visible.

Use the existing source reference supplied by the loader. Keep the future
project-folder adapter free to store the state beside a reference to the
original Parquet; do not add source-path-derived annotation sidecars or make
enhanced Parquet metadata the authoritative state store.

Document missing-reference and unsupported-version behavior. Query errors
must not erase saved definitions when the user subsequently saves a project.
Test the state boundary independently of the current bundled-Parquet writer;
actual default reference-mode saving belongs to issue 173.

**Completion checks:** Round-trip tags, sparse named assignments, set
dependencies, query/search state, cohort membership, and column choices.
Cover repeated save/load, hidden rows, duplicate display names across subjects,
assignment renames, and a removed source reference. Direct state serialization
requires no database copy or mutation. Existing source/assignment export and
set-overlap tests retain their relevant guarantees.

### Stage 8 Update workflows and verify the interface in napari

Update the existing use cases rather than creating duplicate workflows:

- UC-007 for named runs, independent assignments, and cluster-query selection.
- UC-009 for the current project-state round trip, without claiming the future
  project-folder requirement has been implemented.
- UC-020 and UC-021 where annotation results reveal columns or offer Label.
- UC-025 for Regional Clustering names and removal of the Label overlay.
- UC-026 for tags, the unified query editor, and column multiselection.
- UC-027 for complete live-query sets and unchanged derived-mask validation.

Update affected labels and instructions in `docs/source/index.md` when the UI
changes. Record actual manual verification dates and results. Until exercised
in napari, revised workflows remain **Not run**.

## Validation commands

Run focused checks after changing the behavior they cover.

```bash
pixi run test tests/test_neuron_query.py tests/test_neuron_state.py tests/test_neuron_sets.py tests/test_neuron_table_ops.py tests/test_cluster_assignments.py tests/test_project_io.py tests/test_set_overlap.py
```

Run Qt integration checks in an environment with working Qt support. Sandboxed
Qt results alone do not establish that the interface works.

```bash
pixi run test tests/test_neuron_query_widget.py tests/test_neuron_table_widget.py tests/test_cluster_filter_widget.py tests/test_neuron_sets_widget.py tests/test_analysis_region_options.py tests/test_regional_clustering_widget.py tests/test_compound_query_annotation_widget.py
```

After the focused checks pass, run the full suite once and exercise the revised
use cases in napari:

```bash
pixi run test
pixi run napari
```

For manual checks, use the canonical Parquet named in `AGENTS.md` and record
its actual local path, the atlas, a repeatable Data cohort, and the tested
`file_id` values. Include distinct neurons with the same display name, two
named clustering runs with different memberships, overlapping sets, and
assigned/unassigned rows. Check readability and dropdown behavior at normal
dock widths and after resizing.

## Completion criteria

Issue 179 is complete when all eight stages satisfy their checks, the revised
manual workflows have recorded results, and no old independent filter or
preset-view path remains active. Tags, assignments, sets, query state, cohort
membership, and column choices must round-trip through the independent state
contract that the future project-folder implementation can reuse.
