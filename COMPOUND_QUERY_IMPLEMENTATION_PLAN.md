# Compound Query, Saved Sets, and Lineage Visualization Implementation Plan

Draft: 2026-12-16. Status: **Implemented; local automated/scripted acceptance recorded in COMPOUND_QUERY_VALIDATION.md. Human manual workflows and Windows/Linux CI execution remain unverified.**

This is an explicitly authorized breaking change. Existing project formats
need not migrate or retain compatibility. Reject unsupported older projects
clearly. Legacy adapters and project migration are outside this milestone.
Cross-platform tests must cover Windows, macOS ARM, and Linux, including the
embedded offline lineage viewer.
Based on repository revision `5e98aa4`, section **1. One compound Query
interface and clearer tab organization** of
[issue #183](https://github.com/nimh-dsst/napari-neuron-navigator/issues/183),
and the user's 2026-12-16 clarification that query results must be automatically
saved, regenerable sets, plus the request for a clean **pyVis set visualizer**.
The user's further 2026-12-16 decisions distinguish membership-only recall
from historical regeneration, require recorded manual/set operations, and make
Search references, hits, and their annotations an automatically saved result.
These clarifications bring the query-to-set backend, Data/set-menu integration,
and interactive set-lineage visualization into this milestone. The confirmed
product decisions below include the follow-up clarifications from 2026-12-16.

## Outcome and scope

Provide one **Query** tab where users combine atlas regions, custom regions,
masks, tags, saved neuron sets, and named clustering results in a nested
AND/OR/NOT expression. **Every completed query creates a new neuron set that is
automatically saved in the project and can be regenerated from the set menu.**
The Parquet is the source superset; sets are the inputs for filtering,
clustering, visualization, and further set-scoped queries. Data displays a
selected set rather than owning an independently overwritten query result.

Annotations, tags, notes, and named clustering assignments belong to neurons,
keyed by source revision and `file_id`. Selecting or recalling a set loads its
members into Data while maintaining the current annotations and assignments.
Loading a query and running it also uses current annotations. Historical
regeneration is a separate, destructive operation that restores the source's
working tags, notes, and clustering assignments to any selected point in the
provenance trail after successful replay and verification. Its restoration
scope is the recorded source's annotation state, including neurons outside
the displayed set.

Replace **Update Set from Query** with **Create New Set**, remove **Clear
Table**, and remove Search's append-to-Data actions. Manual membership edits,
set unions, and set intersections create new saved sets with recorded recipes.

Put anatomical region display selection and appearance in **Reference**.
Preserve existing membership calculations, including node-type restrictions,
regional measurements, soma-relative laterality, and cancellation. Retain
tagging as an operation on a selected or newly produced set. Replace the old
replace-table result path with query-to-set publication in this milestone.

This milestone includes the mandatory query-to-set behavior from section 2 of
#183: automatic durable saving, set selection in Data, regeneration through the
set menu, and set-bound filtering/clustering inputs. It also includes the
pyVis set-lineage view described below, covering the set-generation graph from
the original visual-provenance request. Broader readable-history improvements,
expanded reports, arbor detection, and unrelated heatmap/UI requests remain
separate milestones.

## Backend organization: queries produce saved sets

Use the following ownership model throughout the backend:

```mermaid
flowchart TD
    P[Parquet superset] --> Q[Query with recorded inputs]
    Q --> S[Automatically saved neuron set]
    S --> D[Display selected set in Data]
    S --> F[Apply set filter]
    F --> C[Automatically saved child set]
    S --> K[Cluster set members]
    K --> A[Saved assignment bound to input set revision]
    S --> R[Set menu: Regenerate Set]
    R --> V[Replay recipe and verify saved membership]
```

| User operation | Input scope | Durable result |
| --- | --- | --- |
| Run a query against the Parquet superset | Source revision plus the full query and dependency bindings | A new automatically saved set with its own ID and immutable membership/recipe revision. |
| Run a query within a set | Pinned parent set revision plus the query | A new automatically saved child set; the parent stays available. |
| Preview a filter | Selected set revision plus draft filter | A temporary view of that set. Editing controls does not save a set per keystroke. |
| Apply a filter | Selected set revision plus committed filter | An automatically saved child set recording the parent and filter. |
| Recall/select a set | Saved set revision | Data displays that membership with current neuron annotations and assignments; historical annotations are not restored. |
| Manually remove selected/unselected neurons | Selected set revision plus exact removed `file_id` values | An automatically saved child set whose recipe records the removal. |
| Manually add neurons to a set | Selected set revision plus validated added `file_id` values from the same source revision | A new automatically saved child set; the original stays available. |
| Union/intersect sets | Exact input set revisions from the same source revision | A new automatically saved set recording the operation and all input revisions. |
| Complete a similar-neuron Search | Captured references, candidate scope, parameters, and ranked hits | An automatically saved set containing references and hits, with reference/rank annotations and linked ranking artifacts. |
| Cluster a set or its explicit selection | Pinned set revision and exact included member IDs | A saved cluster assignment linked to those inputs. Querying cluster membership subsequently produces a new set. |
| Load Query, then Run Query | Loaded expression and a newly captured current annotation revision | A new automatically saved set; current annotations are maintained. Explicit dependency references remain visible and pinned unless edited. |
| Regenerate a saved set from its menu | That set's recorded recipe and pinned historical inputs | Verified reconstruction of the existing saved revision, preserving its identity and history, followed by destructive restoration of the source's historical tags, notes, and clustering assignments at that point. |
| Regenerate to a selected provenance point | Any recorded history step and its pinned inputs | Verified reconstruction to that point and destructive restoration of its working annotation/assignment state, recorded as a new execution of the historical recipe. |

Every explicit new query run produces a new set ID, including a repeat of an
identical query and a successful zero-match query. An automatic unique name
lets the result save without a naming dialog; users can rename it afterward.
Internal condition evaluations are parts of one query and do not each publish
their own set.

Every committed manual membership edit or set union/intersection also produces
a new set ID. Remove **Update Set from Query** rather than retaining a second
membership-update path under an existing ID. Preserve revisions created by this project format; renaming remains an edit to display metadata.

Any user operation that searches the source superset for a population must
publish through this same query-to-set path, regardless of which tab starts
it. Audit existing atlas/custom/compound/mask entry points and other
population-producing source searches, including similar-neuron Search. Their
algorithms and purpose stay intact; their discovered population becomes a
saved set before Data or another consumer uses it.

Reading Parquet coordinates or morphology for members of an existing set is a
set-scoped data read. It does not discover a new population or create another
set. Clustering and rendering must pass the selected set's member IDs
explicitly; absence of a selected set must not silently expand their scope to
the whole Parquet. Users can explicitly query all source neurons to create an
all-neurons set when needed.

Regeneration replays an already saved logical query and restores historical
annotation state. It verifies the original membership count/digest and
preserves the saved set's identity. A request using current/changed inputs is
a new query and creates a new set while maintaining current annotations.
Perform historical restoration only after successful verification; failed,
cancelled, or divergent regeneration preserves current annotations, existing
sets, and the selected view. Retain the previous working annotation state in
durable history so a successful historical restoration remains recoverable.

## Baseline before implementation

Paths are relative to `src/napari_neuron_navigator/`.

| Area | Current code and behavior | Planned reuse/change |
| --- | --- | --- |
| Main tabs | `widgets/neuron_viewer.py::_setup_ui()` creates **Regions**; `_setup_regions_tab()` switches between Atlas Regions, Custom Regions, Mask Layer, and Compound Region Query. | Replace source modes with one builder; rename the tab **Query**. |
| Metadata query | `neuron_query.py` and `widgets/neuron_query.py` provide serializable nested tag, cluster, set, manual-heatmap membership, and text-search queries. `widgets/neuron_table.py` evaluates these over Data entries. | Extend the existing query model and editor components with spatial conditions. Preserve metadata operators and search behavior. |
| Compound regional query | `analysis/region_query.py` and `widgets/compound_region_query.py` provide AND/OR/NOT, soma location, neurite intersections, regional thresholds, and laterality using a validated regional profile. | Reuse regional value objects, selectors, validation, and engine through condition adapters. |
| Simple region queries | `db.py` provides direct node-membership queries, including explicit node types and exact numeric region IDs. | Preserve this path for existing simple-query semantics and queries that need no regional profile. |
| Mask query | `analysis/mask_query.py` and `workers.py::MaskQueryWorker` provide bounded, cancellable scans. `mask_layers.py` tracks UUIDs and edit revisions. | Reuse the scanner and mask identities inside mixed expressions. |
| Set storage and controls | `neuron_sets.py` stores members, recipes, and revisions. `widgets/neuron_sets.py` offers manual capture, Update Set from Query, Recall Set, and Rebuild from Source. `ProjectWorkflow.save_set()` currently captures the visible Data state; recall restores historical table context. | Publish explicit query/set-operation results; replace Update with Create New Set; make Recall membership-only with current annotations and separate it from historical regeneration. |
| Provenance window | `widgets/project_workflow.py::_show_provenance()` displays a step tree and JSON details. There is currently no pyVis or Qt WebEngine dependency declared in `pixi.toml`/`pyproject.toml`. | Add a Set Lineage visualization tab and set-menu entry, backed by durable project records and pyVis-generated HTML. |
| Anatomical display | Reference owns template, outline, mesh, and segmentation toggles, but the active Regions query selection drives selected regions and flatmap providers. Region Appearance is in Regions. | Give Reference its own selection state and move Region Appearance there. |
| Project integration | `annotation_store.py`, `provenance_workflow.py`, `provenance_replay.py`, `provenance_transitions.py`, and `widgets/project_workflow.py` capture annotations, worker inputs, Data transitions, and interface state. | Add the combined query request/result adapter and save the new editor/reference state through these existing systems. |

## Proposed interaction

**Query** contains Search scope (**Parquet superset** or **Selected set**), a
structured condition builder, a readable expression summary,
prerequisite/status feedback, **Run Query / Create Set**, and Cancel Query.
Each condition chooses its own kind and applicable controls. Add condition,
Add group, Duplicate, Remove, Match all/any, and group negation support nested
expressions. Users can express a simple query with one condition. On success,
show the new saved set's name/count and make it available for selection in Data.
Tagging is available after set creation; it cannot bypass saving the result.

Example:

```text
Search scope: Parquet superset

Soma in MOs (including child regions)
AND (
    Soma in mask "Contralateral hotspot"
    OR Cluster in run "Soma positions" is one of [2, 6]
)
AND Tags has all [reviewed]
AND Set is in [Reference cohort]
```

The main Query builder owns its draft independently of the selected set's
filter preview. Data identifies the active saved set and its revision; its
filter controls sit above the table and show both total and matching counts.
These are metadata/membership filters: tags, text, saved sets, clustering, and
existing membership predicates. Spatial conditions belong in Query; querying
with a mask always produces a saved set. Data-filter editing must not start
spatial scans.

Previewing a filter changes the view. **Apply Filter / Create Set** commits
the filtered population as a saved child set and selects that result. The
parent's membership remains unchanged. A local filter never silently
contributes to a source query or changes the membership of the selected set.
Keep column choices, selected rows, and scene visibility independent.

Keep **Remove Selected From Table** and **Remove Unselected From Table** as
explicit population edits that save and select a child set. Record the parent
revision and exact removed neuron IDs so regeneration replays the removal
without relying on a historic row selection. Remove **Clear Table** from the
interface. Manual additions likewise save a new child set recording exact
added IDs; they do not mutate the existing set.

Provide a searchable source-neuron picker and pasted `file_id` entry for
manual additions. Show enough source identity to distinguish repeated display
`neuron_id` values; resolve and record only `file_id`. Validate the complete
requested addition before publication, report invalid IDs, and deduplicate
IDs already present in the parent or repeated in the input.

Provide set union and intersection controls. Capture all input set revisions,
use `file_id` membership with duplicate removal, reject cross-source inputs,
and save the result before selecting it in Data. Each input remains available.
The lineage records all input edges and the actual union/intersection recipe.

Expose **Regenerate Set** in the set menu, backed by the existing **Rebuild
from Source** path, alongside selecting/recalling a set, renaming it, and
**Visualize Set Lineage** and viewing its recorded recipe/provenance.
Regeneration works after restarting
the project and after membership/result caches are removed. A separate manual
Create Set or Save Project action is unnecessary for a completed query.
**Create New Set** replaces the old update action; it never revises an
existing set's membership in place.

Make the distinction between ordinary use and historical restoration explicit
at the action and in adjacent explanatory text:

- **Recall Set**: "Load this set's neurons. Keep current tags, notes, and
  clustering annotations."
- **Load Query** / **Run Query — Keep Current Annotations**: "Run this query
  using current annotations and create a new set."
- **Regenerate Set — Restore Historical Annotations**: "Replay the recorded
  inputs, verify the saved membership, and replace current tags, notes, and
  clustering assignments with their historical values across this source."
- **Regenerate to This Point — Replace Current Annotations**, in provenance
  history: the same destructive restoration, targeting the selected history
  step, including an annotation or clustering step after a set was created.

Before historical regeneration starts, show the selected step and date,
source identity, and source-wide replacement scope. Explicitly describe it
as destructive and require confirmation of the restoration. The set-menu
action targets the set's producing step; the history action permits any
recorded step. Report unavailable/unreconstructable targets through the
existing missing-input/history diagnostics. Replay and verify before applying
the restored state. Preserve the existing durable history and saved recipes
as the working annotation state moves back to the chosen point.

Ordinary recall must not reuse historical-state publication in a way that
silently rolls annotations or assignments backward. Historical regeneration
uses its own explicit restoration path. Loading a saved query into the editor
does not restore its historical annotations; capture current annotations when
the user runs it, retaining explicit set/assignment/mask references unless
the user changes them.

Clustering uses the active saved set revision, or an explicit subset of its
members with captured IDs. If a filter preview is active, require an explicit
choice of all set members versus the displayed subset; record that choice.
Choosing the displayed filter matches first commits the filter as a saved child
set and then clusters that child. Store the resulting assignment against the
exact input set/revision, with explicit member IDs for any manual row selection.
Later filtering, querying, or switching the displayed set does not rewrite it.

**Reference** contains an Atlas/Custom region selector, existing template and
outline controls, region meshes/segmentation controls, and Region Appearance
inside a scrollable layout. Its display selection remains stable while a user
edits or runs queries. A query condition can explicitly **Show regions in
Reference**; a region picker can explicitly **Use Reference selection**. Copy
exact IDs and descendant policy rather than sharing mutable selection state.
Mask conditions continue to offer mask registration and access to Mask Editor.

Proposed placement for the existing Region Report and Regional Clustering
panels is **Analysis > Regional Analysis**, moved intact with their current
signals and cohort providers adapted to explicit saved-set scope. This is a
layout choice in this plan; report
contents and clustering algorithms stay with their separate implementation
milestones. The similar-neuron **Search** tab retains its current purpose and
uses the same automatic set publisher for completed searches. Each saved
Search result contains the union of every captured reference and all returned
hits. Add reference tags to references and rank tags to hits automatically;
preserve other neuron annotations. Persist the ranked results and reference
roles as linked operation artifacts so set membership does not lose ranking
context. Publish the set and its required annotation changes atomically.

Remove **Add Selected to Data**, **Add All Results to Data**, and the
append-based **Add & Annotate Search in Data** path. References and hits are
already saved and annotated by completion. Users combine populations through
set union/intersection or create a child set by explicitly adding neurons.
Reference/rank tags distinguish repeated Search runs as specified below.

### Confirmed follow-up decisions

1. Keep separate reference/rank tags for every Search run. Use a readable
   per-run qualifier backed by a stable run ID and retain the structured role
   and ranking artifacts. A neuron can be a reference in one run and a ranked
   hit in another. A later Search must preserve earlier runs' tags; remove
   the existing broad replacement of all tags beginning with `Search `.
2. Support both a searchable source-neuron picker and pasted `file_id` values
   for manual additions, always producing a new saved child set with its
   explicit addition recipe.
3. Historical regeneration destructively restores the source's working
   annotation state to the selected provenance point. Its scope includes
   neurons outside the recalled or displayed set.
4. Restore historical clustering assignments, tags, and notes together.
5. Allow any recorded history step as a regeneration target, including
   annotation and clustering steps, with explicit failure feedback when the
   recorded inputs needed to reconstruct that point are unavailable.

## Query model and correctness contracts

### One expression and one fixed scope

Extend `NeuronQuery` rather than introducing another independent Boolean
language. Retain `QueryCondition` for metadata predicates, add typed spatial
conditions, and support explicit group negation. Use a new query payload
version 3 while keeping version 1/2 readers and their exact search semantics.
Update traversal, descriptions, integration-condition replacement, widget
dispatch, and saved-set handling together.

Spatial condition types should cover:

- **Atlas/custom node membership:** stable region IDs, chosen/resolved
  descendants, selection origin, and explicit node types. Preserve Soma as the
  initial node-membership choice, All node types, and explicit empty selection.
  Custom terminal selections resolve to exact direct IDs.
- **Regional profile condition:** reuse the existing regional condition
  objects for soma, non-soma neurite intersection, cable length, node count,
  termini, and laterality. Represent regional Boolean groups in the
  shared expression tree when opening them in the new editor.
- **Mask membership:** mask UUID/revision references, node types, the existing
  positive-voxel foreground policy, and the source-neuron exclusion setting.

At Run Query, snapshot the complete request and choose the universe `U`:

- **Parquet superset:** every unique `file_id` from the source catalog, with
  applicable source annotations overlaid by the pinned project annotation
  revision. Build this context independently of currently displayed Data rows.
- **Selected set:** all members of a pinned saved set revision, including rows
  hidden by a draft filter. Store its set/revision reference and display its
  count; do not derive this scope from mutable table rows. Require an explicit
  set selection. An existing empty set is valid and can produce another saved
  empty result. A committed filter becomes a child set that can be selected as
  this scope.

Evaluate every condition as a subset of `U`. AND intersects, OR unions, and
NOT computes `U - matches`. Every condition receives the same original scope.
Restricting a later OR branch to an earlier branch's matches is invalid.
Validate all referenced branches before evaluation so an invalid condition
cannot disappear behind a true OR branch.

Separate spatial conditions combine **neuron membership**. A neuron satisfying
`region A AND mask B` can have different qualifying nodes in A and B. Likewise,
two mask conditions joined by AND do not require a common occupied voxel.
Within one mask condition, multiple selected masks retain the existing
voxel-union behavior; users can choose a separately generated intersection
mask when that is the desired spatial test.

### Identity, dependencies, and exclusions

- Every membership operation and join uses `file_id`. Preserve duplicate
  display `neuron_id` values as separate neurons.
- Bind clusters to assignment IDs, their input set/revision and selected integer
  values; sets to their source/revision; masks to UUIDs and pinned array/grid
  revisions; and regions to atlas identity and numeric IDs. Names remain
  display labels.
- Use project-owned annotation revisions for whole-source tag evaluation.
  A neuron missing from Data must not lose annotations already stored in the
  project. Load applicable source annotation state before treating an
  unannotated neuron as having empty tags/notes.
- Treat membership and the displayed annotation context separately. Ordinary
  set recall, new queries, manual membership edits, and set union/intersection
  retain current neuron annotations and named assignment identities. Saved
  historical annotation revisions are replay inputs, not automatic display
  overrides. Historical regeneration alone performs the explicitly labelled
  source-wide restoration of tags, notes, and clustering assignments.
- Preserve set cycle checks, cross-source rejection, unclustered behavior,
  tag operators, manual-heatmap membership, literal/regex search, and invalid
  reference feedback. Search remains an explicit AND restriction as in the
  existing query model.
- Keep source-neuron exclusion visible **per mask condition**, defaulting on.
  Subtract known source IDs from that condition before Boolean combination.
  Consequently another OR branch can include them, and NOT complements the
  resulting condition within `U`. Test and explain this policy. Imported masks
  with unknown source-neuron provenance must not acquire invented exclusions.
- Metadata-only expressions require no atlas or regional profile. Simple
  region-node membership keeps its direct database path. Only profile-based
  conditions require a compatible profile; only mask conditions require the
  corresponding validated spatial grid/assets.
- Report per-condition node-type coverage, including neurons excluded because
  their requested types are absent. Label type 2 **axon-typed**. Reuse existing
  full-tree topology computations before reporting filtered termini.
- An unfinished new condition blocks Run Query. Preserve existing deliberate
  empty metadata selections as valid zero matches. Reject empty nested groups;
  a cleared root deliberately means all of `U` and is shown that way.

## Execution, persistence, and result handoff

Add a focused Qt-independent service, proposed as `analysis/compound_query.py`,
with request/result values alongside the query model. The service preflights
dependencies, resolves each distinct spatial condition to matching IDs, then
passes those resolved memberships into the shared Boolean evaluator. The pure
metadata evaluator must remain usable without Qt, an atlas, or node scans.
Use `db.py::get_neuron_catalog()`, the existing regional engine, and the bounded
mask scanner rather than materializing all morphology nodes in memory.

A new `CompoundQueryWorker` runs the complete plan off the GUI thread with its
own database connection, phased progress, and cancellation. Group identical
conditions by canonical definition and evaluate each once per run. Cache keys
include source/annotation revisions, scope, atlas/profile identity, and mask
revision as applicable. Data-filter keystrokes do not launch spatial scans.

The request captures the expression, source identity, exact scope, annotation
revision, assignment/set dependencies, atlas/profile identity, pinned masks,
and the new output set's ID/name before work starts. The computational result
contains deterministic unique `file_id` values, display metadata, the canonical
request, per-condition counts and coverage/exclusion diagnostics, dependency
identities, and execution timing. Consumers receive a saved set reference after
publication rather than a raw table-replacement result.

Introduce one shared publisher, proposed as
`ProjectWorkflow.publish_query_set(request, result)`. It constructs the set
from the explicit result IDs and recorded inputs, independently of whatever
Data currently displays. The existing `save_set()` derives members from a
table snapshot; refactor/reuse its persistence and revision machinery without
first putting query matches in the table to manufacture that snapshot.

Persist each set's stable ID, name, immutable revision, source revision,
canonical query, parent set/revision references where applicable, pinned
annotation/cluster/mask/atlas inputs, producing operation, member IDs or their
artifact, expected count, and membership digest. The recipe is sufficient to
regenerate the population when cached final membership/Data artifacts are
absent. Keep required external/manual inputs as project artifacts and identify
missing original sources clearly. Preserve method-specific outputs such as
Search rankings as linked operation artifacts alongside the population.

Use typed recipes for manual addition/removal and set union/intersection as
well as queries. A manual edit captures the parent revision and exact added
or removed `file_id` values; a union/intersection captures every input set
revision and the operator. Validate manual IDs against the same source
revision. Replay these operations from their parents and explicit inputs,
not a cached final member list or a reconstructed GUI selection. Apply the
shared publication/idempotency contract to these operations too.

Complete the operation record, membership artifact, and saved-set catalog
update in one durable transaction before selecting/showing the result in Data.
For Search, include required reference/rank annotation changes and their
provenance in that transaction. Failure must not leave either an unannotated
completed Search set or annotation changes without its completed set. Keep
the Search run identity and ranking artifact independently of its display tags.
If saving fails, report failure and preserve existing sets and selection.
Allocate a new identity for every explicit query run, but make publication
idempotent for a repeated completion/recovery of that same run. Recovery after
a crash must expose a completed set exactly once and identify interrupted
operations. No completed query waits for a manual save.

Freeze or pin mask input arrays through existing project artifacts; Python
object identity alone cannot protect against in-place painting. Use existing
mask revision/events to invalidate a run after relevant data/transform edits.
Renaming a mask or clustering run preserves its identity and membership.

Publish only a complete successful result through the existing project
transaction path. Cancellation, an invalidated mask, changed source/atlas, or
unrecoverable dependency change discards the result with an explanation and
creates no completed set. Pinned parent set/annotation/assignment revisions
keep their original meaning even if the user later edits other working state.
Switching the set displayed in Data does not change a running query's inputs.
Keep completion tied to its captured request; save a valid completed result
without forcibly switching away from a different set the user has since
chosen. Failure leaves Data, annotations, and earlier sets intact. A successful
zero-match result creates a saved empty set with its recipe and diagnostics.

Add the worker/request adapter to the explicit replay allowlists and transition
reconstruction before enabling the new UI. Store the complete request and its
pinned dependencies, preserving source-neuron exclusions and mask artifacts.
Existing backend numerical adapters can be reused; older projects need no migration. Saving/reopening
and rebuilding a mixed query must work without reconstructing it from widget
labels or relying on a cached final membership list. The set menu's Regenerate
Set action invokes this recorded recipe, verifies the expected count/digest,
and reconstructs the saved revision without publishing a duplicate logical
query set. After verification succeeds, restore the selected historical
annotation context through an atomic publication path that records the
previous working context. Restore the source-wide annotation and clustering
state recorded after the selected history step, including historical absence
of tags, notes, or assignments added later. Preserve assignment IDs, run-specific
Search tag origins, and the immutable dependency bindings of all saved sets.
Cancellation, missing inputs, divergent membership, or failed historical-state
publication preserves current annotations and the original saved revision,
and reports a repairable status. Running an edited or reloaded recipe through Run Query
instead captures current annotations and creates a new saved set. Ordinary
Recall Set loads membership without publishing the historical annotation
context. The old historical Recall behavior is not exposed through the new membership-only action.

Persist the Query draft/scope and Reference selection separately in project
interface state, including the active set reference and draft filter; persist
executed queries and their saved sets through operation history. Extend
existing codecs with explicit versioning where needed. The project format is a breaking version: reject unsupported older projects clearly. Project migration, imported legacy snapshots, and migration of old UI drafts are outside this milestone. Do not mutate historical payloads created by the new format.
Missing assets/references remain visible and repairable after load.

## Set visualizer using pyVis

### Purpose and graph structure

Provide a clean interactive plot of how saved populations were produced:
**Parquet superset → query recipe → saved result set → filter recipe → saved
subset**. A parent can have multiple children, and the view must make branches
and shared inputs understandable as the workflow grows. Generate the plot with
**pyVis**, using the same recorded recipes that regenerate the sets.

The requested example should appear as five sibling branches from Set A:

```mermaid
flowchart LR
    P[Parquet superset] --> Q[Query recipe]
    Q --> A[Query recipe result: Set A]
    A --> F1[Filter 1]
    F1 --> S1[Set A subset 1]
    A --> F2[Filter 2]
    F2 --> S2[Set A subset 2]
    A --> F3[Filter 3]
    F3 --> S3[Set A subset 3]
    A --> F4[Filter 4]
    F4 --> S4[Set A subset 4]
    A --> F5[Filter 5]
    F5 --> S5[Set A subset 5]
```

Each filter node represents its actual committed operation and links to the
result it produced. The five filters may overlap; the diagram must not imply
that the subsets partition Set A. Chained filtering appears at successive
levels. A real multi-output operation can have several output edges, while
five independent filter commits retain five separate recipe nodes.

| Node kind | Visible content | Identity and links |
| --- | --- | --- |
| Parquet superset | Source name and known neuron count | Source revision; root of the populations derived from it. |
| Query/filter recipe | Short operation name and concise condition summary | Immutable operation/request ID; incoming scope and criterion/dependency references, outgoing saved result set revision. |
| Saved set/subset | Set name, neuron count, and status indicator | `(set_id, revision)`; links to its producing operation and downstream consumers. |
| Clustering/assignment | Named method/run and input count, with details on selection | Operation and assignment revision; linked to the exact input set. A later cluster-membership query leads to its own saved set. |
| Union/intersection or other recorded set operation | Operation name | All actual input revisions connect to one operation and then its output, preserving the graph's multiple-parent structure. |
| Manual addition/removal | Operation name and added/removed count | Exact parent revision and recorded neuron-ID edits lead to the new child set. |

Use namespaced source/operation/set-revision/assignment IDs for graph keys;
display names can change or repeat. Distinguish a population-scope edge from
a criterion/dependency edge using labels and solid/dashed styles, including
negated set criteria. A referenced set used as a query criterion must not be
misrepresented as the population's parent scope. Keep historical revisions
distinct even when their display names match.

### Clean layout and interactions

- Default to a **left-to-right hierarchical layout** with directed arrows,
  stable node ordering, generous spacing, and physics disabled after layout.
  Use restrained, theme-aware colors and different node shapes for source,
  recipe, and set, with a small legend. Keep counts readable without scaling
  large sets into oversized nodes. The underlying vis-network layout supports
  hierarchical direction and spacing options; configure these explicitly
  rather than starting with a continuously moving force layout. See the
  [vis-network layout reference](https://visjs.github.io/vis-network/docs/network/layout.html).
- Use short wrapped labels on the canvas. Selecting a node opens a readable
  details panel with its full name, query/filter expression, input/output
  counts, source and parent revisions, relevant parameters, and verification
  status. Hover shows a compact summary. Keep raw JSON available through
  existing provenance details.
- Provide pan/zoom, **Fit Graph**, name search, **Focus on Selected Set**,
  **Show Ancestors**, **Show Descendants**, and branch expand/collapse. Focused
  mode starts with the selected set's ancestry and immediate children; a
  project overview exposes other branches. Collapsed branches show how many
  items are hidden, and shared inputs remain identifiable.
- From a selected saved-set node, offer **Show in Data** and **Regenerate Set**
  through the existing set controller. These actions target exact stable
  references; clicking a recipe to inspect it does not execute it.
- Refresh after successful query/filter publication, new assignments,
  renaming, or regeneration-status changes while preserving the user's focus
  and expanded branches. Preview filters do not become saved lineage nodes.
  Regeneration updates verification/execution details on the saved revision
  instead of adding a duplicate set branch.
- Include **Export Interactive HTML** for the displayed graph scope. The
  exported plot retains labels, details, navigation, and a scope caption; host
  actions such as Show in Data and Regenerate Set remain in the plugin.

### Data, rendering, and desktop integration

Add a Qt-independent lineage builder, proposed as `set_lineage.py`, that
projects the source registry, saved-set catalog and revisions, operation
inputs/outputs, and assignment bindings into typed graph nodes/edges. Traverse
all saved-set recipe roots and their dependencies, including sibling branches;
the active history head alone is insufficient. Derive ancestry from recorded
references rather than parsing names, tag strings, or displayed row contents.
Use recorded counts and statuses so opening the plot requires no Parquet
scan, node-level graph, query execution, or reconstruction of every set.

Validate that the saved lineage is acyclic and retain missing origins
as explicitly identified placeholders. Show failed/cancelled executions as
optional diagnostic details without inventing successful output sets.
Regeneration attempts are execution records attached to the same logical
lineage. Each separate new query run still has its distinct operation and set.

Add a renderer, proposed as `set_lineage_html.py`, using
`pyvis.network.Network(directed=True, cdn_resources="in_line")`, explicit
hierarchical options, and a packaged custom template for the toolbar and
details panel. pyVis exposes HTML generation, node/edge presentation, and
inline resources in its [API/source documentation](https://pyvis.readthedocs.io/en/latest/_modules/pyvis/network.html).
Bundle all required JavaScript/CSS and remove any remaining remote template
dependencies so both the plugin view and exported HTML work offline. Escape
names, notes, and expressions as text and serialize graph data safely.

Expose **Set Lineage** as a tab in the existing provenance/history window,
alongside its step list/details, and open that same view from **Visualize Set
Lineage** in the set menu with the selected set focused. Add a focused widget,
proposed as `widgets/set_visualizer.py`, embedding the generated HTML through
`QWebEngineView` using QtPy and the project's existing PyQt6 binding. Load a
managed local HTML file with its assets, keep it alive for the view's lifetime,
and release it on close. Qt documents the embedded view and local-file loading
in its [WebEngine view reference](https://doc.qt.io/qt-6/qwebengineview.html).
Use a narrow host bridge for node selection and the existing set actions;
the exported HTML operates independently of that bridge.

Plan a dependency/embedding check before building the viewer: add **pyVis**
and a compatible Qt6 WebEngine binding through pixi, update `pyproject.toml`
and `pixi.lock` consistently, package the template/assets, and verify a visible
offline graph on `osx-arm64`, `win-64`, and `linux-64`. Keep the existing Qt
binding rather than introducing a second binding. Provide Open/Export HTML
for browser viewing as well as the embedded view; resolve platform packaging
issues before accepting the embedded viewer stage.

For large project histories, build graph data off the GUI thread, start with
the focused neighborhood, and expand branches on demand. Cache the derived
graph by relevant durable project revisions. Store focus, expansion, and
optional display positions as interface preferences; the saved recipes remain
the authority for lineage and regeneration.

## Implementation stages

Each stage is a separate reviewable change. The completion gates below describe
future validation, not work already performed.

| Stage | Work and primary files | Completion gate |
| --- | --- | --- |
| 0. Capture semantics and check visualization dependencies | Build independently expected membership fixtures and audit source queries, manual membership edits, Search, and set operations. Inspect saved-set/operation lineage fields and separate membership recall from destructive historical annotation restoration at any history point. Check pyVis HTML generation and Qt6 WebEngine packaging/embedding on the supported platforms. | Membership/publication and annotation-restoration matrices recorded; lineage references identified; offline embedded/browser rendering has a tested packaging approach. |
| 1. Shared query/set model and codecs | Extend `neuron_query.py` with typed spatial conditions, group negation, version 3 serialization. Extend `neuron_sets.py`/`neuron_state.py` with explicit source/query/parent bindings and active-set/view state as needed. | Existing query/set fixtures round-trip with unchanged membership. Mixed expressions and parent-set dependencies round-trip without losing scope, IDs, revisions, or recipes. |
| 2. Execution and replay | Add `analysis/compound_query.py`, `CompoundQueryWorker` in `workers.py`, whole-source/set context assembly, spatial-condition resolution, diagnostics, cancellation, and input guards. Extend replay allowlists, transition reconstruction, and preflight for queries, manual edits, and set operations. Implement membership-only recall separately from verified historical restoration. | Mixed queries and recorded membership edits match independently expected IDs. Replay reproduces results from pinned inputs with cached final Data/membership outputs removed. Ordinary recall keeps current annotations; historical restoration occurs only after successful verification. |
| 3. Automatic set publication and set consumers | Add the explicit-result publisher to `provenance_workflow.py`; update durable catalog/transaction handling, `widgets/neuron_sets.py`, `widgets/neuron_table.py`, `widgets/search_tab.py`, and `widgets/project_workflow.py`. Route source queries, Search, manual additions/removals, and union/intersection through it. Add set-menu regeneration; bind filter commits and clustering to saved set revisions. Search atomically saves references, hits, and their required tags. Replace Update with Create New Set; remove Clear Table and Search append actions. | Each completed query or membership operation creates exactly one automatically saved set before display, survives restart, and regenerates from its menu. Search includes references and hits with annotations. Repeated runs create distinct sets; duplicate callbacks do not. Failure/cancellation preserves prior sets and annotations; recall and Run Query maintain current annotations. |
| 4. Reference selection and tab layout | Introduce a serializable reference-selection model and focused Reference region-controls widget. Move Region Appearance; connect reference and flatmap region providers to Reference. Add explicit selection-copy actions. Move reporting/clustering panels into Analysis and adapt their cohort providers to explicit set scope. | Reference selection and appearance survive query editing, scope changes, atlas changes, and reload. Overlays remain co-registered; moved panels operate on the intended saved set. |
| 5. Unified Query surface | Generalize metadata/regional condition widgets and add mask condition controls. Replace Regions source-mode routing with `_setup_query_tab()` and one controller. Expose superset/selected-set scope, automatic output names, set creation status, profile build/cancel, and mask registration/editor access. Keep Data filter previews metadata/membership-only. Replace direct table-result actions with saved-set selection and set-based tagging. Clearly label current-annotation query execution versus historical-annotation regeneration. | One expression combines every criterion; every Run Query path, including mask queries, creates a saved set. Data clearly identifies its selected set. No legacy source mode or alternate tab bypasses publication, and action text makes annotation preservation/restoration explicit. |
| 6. pyVis set visualizer | Add `set_lineage.py`, `set_lineage_html.py`, the packaged template, and `widgets/set_visualizer.py`. Add Set Lineage to the provenance window and the set-menu entry; connect focus/details, expansion, set actions, offline HTML export, refresh, and interface-state persistence. | The Parquet → recipe → Set A → five filter/subset branches render clearly from actual saved records. Set selection/regeneration target exact revisions. Multiple parents, historical revisions, and missing origins remain truthful and understandable. |
| 7. Acceptance, performance, and docs | Complete integration/fault coverage, measure representative queries and large lineage graphs, update use cases/screenshots, and exercise query/filter/clustering/regeneration/visualization in napari. | Query-to-set behavior and the pyVis visualizer have recorded evidence; unexercised manual workflows remain **Not run**. |

Stages 1–3 follow stage 0 in sequence. Stage 4 can be reviewed independently
after stage 0. Stage 5 requires stages 3 and 4. Stage 6 requires stage 3's
durable lineage and stage 0's desktop dependency check; it can proceed once
those are ready. Stage 7 validates the complete integration. Automatic set
saving and regeneration are prerequisites for enabling the new Query UI;
the pyVis visualizer is required for completion of this plan.

## Verification and completion criteria

Add focused backend tests, proposed as `tests/test_compound_query.py`, covering
nested mixed expressions, scope-relative NOT, all OR branches using the full
scope, duplicate `neuron_id` values, deliberate empty selections, invalid
references inside otherwise-matching OR groups, custom exact IDs, mask
source-exclusion policy, and conditions satisfied by different nodes. Include
annotations outside Data, duplicate run/layer names, source/revision mismatch,
missing profiles/assets, mask mutation, and new query/set codec round trips.

Add lifecycle tests for automatic set creation from every superset-query entry
point, including non-Query tabs; explicit set-scoped queries and filter
commits; distinct output IDs on repeated identical runs; successful empty
sets; no naming/save prompt; atomic save failures; duplicate completion
delivery; and restart recovery. Verify publication uses the captured result
IDs even if Data displays a different set when the query finishes.

Cover manual selected/unselected removal, explicit addition, union, and
intersection with independent expected memberships and exact parent/input
revision edges. Rebuild without cached final member outputs and verify the
recorded removal/addition lists are sufficient. Include duplicate IDs,
invalid/cross-source IDs, overlapping inputs, and empty intersections.
Verify source reads and scene-only actions do not create incidental sets.

Test both manual-addition interfaces, including duplicate display neuron IDs,
pasted duplicate/invalid file IDs, and additions already present in the parent.
Verify invalid input leaves the parent, catalog, and annotations intact.

Test Search completion with multiple references and ranked hits, ensuring its
set contains both and role/rank annotations publish atomically without losing
unrelated neuron annotations. Cover repeated Search runs with different roles
and ranks for the same neuron, preserving each run's separate tags and stable
identity, duplicate completion, and annotation/publication failures.
Check that none of the removed Search append actions remains available.

Test that recalling old sets and loading/running saved queries maintain
current tags, notes, and named assignments, including annotations outside
the displayed set. Verify Run Query pins the annotation revision current at
run start while saved historical recipes remain unchanged. Test source-wide
historical restoration of tags, notes, and clustering assignments, including
neurons outside the selected set and annotation/clustering history targets
after set creation. Cover removal of annotations/assignments created after
the target point, recovery of the preceding working state, and no partial
restoration on failure/cancellation. Widget checks must verify the explicit
action text, destructive-restoration scope and confirmation,
the Create New Set replacement, removal of Clear Table, and metadata-only
Data filter controls.

Extend worker/project tests for cancellation at each expensive phase, queued
late completions, failures without partial sets, tag actions retaining
nonmatches, and save/reload. Test Regenerate Set through its actual menu after
restart and without cached final outputs, preserving set identity and checking
membership digests. Cover changed/missing sources, changed dependencies,
cancellation, and divergent reconstruction without losing earlier sets.
Verify filtering preserves its parent, clustering records exact input
set/revision and subset IDs, and neither operation silently expands to the
superset. Extend widget tests for condition editing, applicable controls,
profile prerequisites, busy state, Query/set labels, and filter preview versus
committed child-set behavior.

Add lineage-builder tests, proposed as `tests/test_set_lineage.py`, with a
source → query → Set A → five sibling filter/subset fixture, deeper descendants,
multiple query branches, union/intersection and manual addition/removal inputs,
clustering followed by a cluster-membership query, repeated names, and revision
changes. Assert exact nodes/edges, input roles, and counts rather than only
rendered file existence.
Cover incomplete history, deleted/unavailable references, and regeneration
without duplicate set nodes. Verify graph construction uses saved records
without reading the source Parquet.

Add HTML/widget tests for safe labels and details, bundled offline resources,
hierarchical options, graph scope/export, search/focus and expand/collapse,
stable revision selection, and correct set-action callbacks. Exercise
QWebEngine with a visible desktop context; inspect the five-branch example in
light/dark themes and with long names, overlapping subsets, empty sets, and a
larger multi-parent graph. Measure generation time, browser responsiveness,
and memory on representative large synthetic histories and set practical
budgets from those observations.

Use pixi for validation. Run focused backend tests first, then affected existing
query/mask/project tests and `pixi run test`. Keep Qt-dependent verification
outside the sandbox with a working desktop context; headless shape assertions
do not establish that anatomical overlays render correctly. Use
`pixi run napari` for the visible acceptance workflow and inspect both light
and dark themes.

On the external canonical source, record source/atlas identities, set/revision
bindings, and input, condition, and output counts for a mixed query. Restart,
regenerate it from the set menu, and compare exact `file_id` membership. Measure
elapsed time and peak memory for metadata-only, region-only, mask-only, and
combined cases; compare
existing single-condition paths before retiring them. Establish regression
budgets from measurements. Confirm one evaluation per repeated condition and
bounded mask scanning; a performance shortcut must preserve OR/NOT semantics.

Update existing `USE_CASES.md` entries rather than duplicating them: UC-006
(custom regions), UC-013/014 (reference overlays/appearance), UC-021 (compound
query), UC-024/025 (moved regional panels), UC-026/027 (filters, saved sets, and
set-menu regeneration), UC-028 (query masks), UC-007 (set-bound clustering),
UC-009 (automatic saving/reopening), and UC-020 (source Search results).
Update UC-010's manual pruning steps to expect a saved child set, and UC-020
to expect automatic reference-plus-hit saving and annotation without append
actions. In UC-026/027 distinguish membership-only recall, current-annotation
query execution, and historical regeneration; cover Create New Set, manual
addition/removal, and set union/intersection. Remove obsolete Clear Table and
Update Set from Query steps when updating affected use cases.
Extend UC-027 with Visualize Set Lineage, the five-subset branching example,
details/focus, Show in Data, Regenerate Set, and offline HTML export; include
provenance-window access in UC-009.
Record precise data/prerequisites, observable results, actual verification
dates, and **Not run** where appropriate. Correct stale Label-action wording
when revising UC-021 and describe tagging through the saved query-result set.

The milestone is complete when the main tab reads **Query**, one expression
combines every required criterion, existing region/mask capabilities pass their
parity checks, and Reference owns anatomical display selection and appearance.
Every completed query must produce an automatically saved set that appears in
the set menu and can be regenerated after restart without final-result caches.
Data must display an identified saved set; filtering and clustering must retain
their set/revision scope. Every superset-query entry point must use this same
publication contract. This lifecycle is required for milestone completion.
Manual membership edits and set union/intersection must produce regenerable
new sets with exact input recipes. Search saves references and hits together
with their required tags. Ordinary recall and new queries retain current
annotations; historical regeneration explicitly restores old annotations only
after verification, with its target and affected scope visible. The old update,
Clear Table, and Search append actions must be absent.
The pyVis Set Lineage view must show the Parquet superset, recorded recipes,
saved sets, and sibling/descendant filters clearly; support exact set actions
and offline export; and rebuild its graph from saved records after restart.
