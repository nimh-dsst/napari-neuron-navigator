# Compound query and saved populations: validation

Recorded 2026-12-16. This is a breaking project-format change (version 2).
Older project folders are rejected; migration is outside this implementation.

## Implemented behavior

| Operation | Publication and annotations |
| --- | --- |
| Source or selected-set Query | One new immutable saved set per successful run, including zero matches; current annotations retained. |
| Data filter preview | Metadata/membership view only; no spatial scan or saved population until committed. |
| Apply Filter / Create Set; Create New Set | New child with exact parent revision and captured query. |
| Remove selected/unselected; manual addition | New child with exact removed/added `file_id` values. Addition supports source search and pasted IDs. |
| Union/intersection | New set with every input revision; inputs must share a source. |
| Similar-neuron Search | References plus all hits, ranked-hit artifact, and separate reference/rank tags for every run, published together. |
| Recall / Show Members | Load full saved membership with current source-wide tags, notes, and named assignments. |
| Load Query, then Run Query | Capture current annotation revision and create a new set. |
| Historical regeneration | Verify reconstruction first, then atomically restore source-wide historical tags, notes, and clustering; any completed recorded step can be targeted. |
| Clustering | Require an explicit saved set and record exact included IDs; a preview offers full-parent versus committed-child choices. |
| Reference | Independent anatomical selection/appearance; selections persist by atlas, with explicit copy actions to/from query conditions. |
| Set Lineage | Offline pyVis/WebEngine graph, exact revision actions, navigation, refreshed names/status, and standalone interactive HTML export. |

Update Set from Query, Clear Table, and Search append actions are absent from
the visible workflow. Failed/cancelled computations do not publish partial sets.
Switching Data while a query runs does not change its captured inputs or force
selection away from the newly chosen set when the result finishes.

## Local automated checks

The complete final suite passed with **1,972 passed, 13 skipped**.
The independent cross-platform backend task passed **75 tests**.
The skips are desktop-rendering/optional checks;
the lineage desktop suite runs separately and passes **3 tests**, including:

- Actual visible light/dark WebEngine rendering, five sibling branches, names
  and counts, directed layout, exact set/revision host actions, and rejection of
  an incorrect revision.
- Interactive HTML export loaded in a separate WebEngine view without the host
  bridge; navigation remains available and host actions remain disabled.
- Collapsed-branch preservation after a rename/refresh, screenshots after the
  Chromium compositor paints, and a 1,000-set navigation check.

Additional focused checks cover source annotations outside Data, source reload
preserving assignments, historical removal of later assignments and annotations
outside a child set, custom Reference selections in profile conditions, and mask-set regeneration after restart with a changed live mask and deleted final-result cache.
Backend coverage includes independent mixed region/profile/mask/metadata
memberships, duplicate display neuron IDs, fixed-scope OR/NOT, all-branch
preflight, mask revisions/exclusions, deduplicated conditions, cancellation,
atomic publication failure, duplicate completion, exact manual recipes, and
reconstruction after final Data-state caches are removed.

Commands use the pixi environment; Qt checks require an unrestricted desktop:

```bash
pixi run test-compound-query
pixi run test
pixi run test-lineage-rendering
```

Local JUnit reports: `/private/tmp/compound-query-full-suite.xml` and
`/private/tmp/compound-lineage-rendering.xml`. Visible evidence:
`/private/tmp/compound-lineage-evidence/` (light/dark screenshots and timing JSON).
These temporary artifacts are not repository data files.

A wheel was built without dependency downloads and inspected: it contains the
offline lineage template, napari plugin manifest, query service, and embedded
viewer. The wheel is under `/private/tmp/compound-query-wheel/`. New Python
modules pass the configured Ruff rules; modified files introduce no additional
lint diagnostics relative to the repository baseline. `git diff --check` passes.

## Canonical-source scripted desktop acceptance

`scripts/verify_set_recipe_workflow.py` exercised a real visible napari session,
closed/reopened the project, and regenerated through the set controls.

- Source: `isocortex_total_right_brainglobe_flatmap.parquet`, 19,241,887,289 bytes,
  **18,621 neurons**. SHA-256:
  `77651e846815c4a3869af2f6ff71aeb2a7d759ec09a4fd349ddf05912722ed81`.
- Atlas: `allen_mouse_25um` v1.2, 25 µm, shape `(528, 320, 456)`;
  annotation SHA-256:
  `36ed7e196bc41a850071246ed1d182f6331157df3a51b1145144848874025ad3`.
- MOs soma query, descendants included: **1,898 neurons**.
- Hierarchical/Ward soma clustering on all **1,898** inputs: ten clusters;
  cluster seven contained **118** neurons.
- Explicit **117-neuron** selection: corrected Pearson voxel correlation with
  hierarchical/average clustering, two clusters.
- Cluster-plus-tag filter: **19-neuron** saved child, membership digest
  `095b3dd3cebaff7fefe1cb8bdace6831204b7e0f7cdc4430051623581610505d`.
- Ordinary recall retained a later tag. After reopening, the Regenerate Set
  control reproduced all 19 exact file IDs and removed the later tag.
  Regeneration to the later recorded annotation step recovered that tag.
  The script supplied confirmation for its disposable test project.
- Source bytes/mtime remained unchanged; the project contains no copied Parquet.

The source/set/revision bindings, exact file IDs, and screenshots are in
`/private/tmp/compound-query-acceptance-20261216/verification.json` and adjacent
files. The recorded set producer is `f8a97494359f4a4788586f3fbc3414a9` in that
disposable project. Replay took 48.74 s; source verification/open took 20.42 s.

Repeat with a new output directory:

```bash
pixi run python scripts/verify_set_recipe_workflow.py \
  --source isocortex_total_right_brainglobe_flatmap.parquet \
  --output /private/tmp/compound-set-check
```

This is scripted desktop evidence. The full human procedures in `USE_CASES.md`
remain **Not run** where indicated, particularly anatomical-overlay alignment.

## Performance observations and regression budgets

`scripts/benchmark_compound_query.py` used the same canonical source/atlas.
It timed the source catalog separately (2.66 s), then reused that catalog for
each query. Benchmark tags mark every seventh catalog file ID; they are synthetic
inputs and were not written to the source/project. The mask is the atlas MOs
volume. The mixed expression is `MOs soma AND (MOs soma mask OR benchmark tag)`;
its output was checked against independently composed sets.

| Query | Members | Seconds | Sampled process peak RSS, MiB |
| --- | ---: | ---: | ---: |
| Metadata tag | 2,661 | 0.121 | 1,450 |
| Direct region condition | 1,898 | 1.594 | 1,491 |
| Mask condition | 1,898 | 24.716 | 1,217 |
| Mixed region/mask/tag | 1,898 | 46.421 | 1,059 |
| Repeated identical region condition | 1,898 | 1.761 | 514 |

Diagnostics recorded a scope of 18,621, match count 1,898, zero soma-type
exclusions, and exactly one evaluation per distinct spatial condition. Direct
single-condition backend comparisons matched exact file IDs: region 0.284 s,
mask 40.271 s. These observations include warmed caches and concurrent desktop
acceptance activity; they do not establish a speedup. RSS samples are every
20 ms and include resident atlas, dependencies, and retained allocator/cache
memory, so per-case RSS is not incremental allocation.

For 1,000 saved sets (2,001 nodes/2,000 edges), graph projection took 0.009 s
and warmed HTML generation 0.055 s (2.2 MB standalone HTML). The first pyVis
import/render on the smaller fixture took 1.92 s. Visible WebEngine loaded the
focused 13-node neighborhood in 0.222 s, showed the 2,001-node overview in
0.640 s, and refocused in 0.005 s; host-process RSS was 749 MiB. Chromium child
processes are not included in that host RSS figure.

Practical local investigation thresholds are 0.5 s for catalog-reused metadata,
3 s for direct regions, 60 s for mask/mixed cases, and 2 GiB sampled benchmark
RSS on this source. Graph projection/warmed generation should stay below
0.1/0.5 s at 1,000 sets. Desktop CI allows 20 s startup and a 5 s JavaScript
callback deadline for navigation, allowing slower runners. These are diagnostic
budgets, not cross-hardware performance guarantees. Never narrow an OR branch
or change NOT's universe to meet them. Mask scanning retains the existing
bounded batch implementation.

Report: `/private/tmp/compound-query-benchmark-20261216.json`. Repeat with:

```bash
pixi run python scripts/benchmark_compound_query.py \
  --source isocortex_total_right_brainglobe_flatmap.parquet \
  --output /private/tmp/compound-query-benchmark.json
```

## Cross-platform coverage and runtime

`.github/workflows/compound-query.yml` adds independent Windows, macOS ARM,
and Linux jobs for locked-environment installation, WebEngine imports, backend
transactions/query/lineage tests, and visible light/dark/offline export plus
large-graph checks. JUnit and screenshots/timings upload on every outcome.
Linux uses Xvfb and disables the Chromium sandbox only in the isolated CI
runner. The existing full-suite workflow continues to cover all three systems.

| Platform | Lock resolves | Actual local execution | CI execution for this change |
| --- | --- | --- | --- |
| macOS ARM | Yes | Backend, full Qt suite, visible WebEngine, canonical-source desktop | Pending |
| Windows x64 | Yes | Not available on this host | Pending |
| Linux x64 | Yes | Not available on this host | Pending |

The reproducible runtime is Python 3.13, PyQt6/WebEngine 6.12, napari 0.9.x,
and pyVis 0.3.2. macOS minimum is 14.0. The Qt runtime build is pinned to match
PyQt's Qt 6.12.0 requirement on every platform. This dependency update also
required adapting regional-profile streaming to DuckDB 2's relation Arrow
reader. Project/package dependencies and all three platform locks were updated
together. Windows/Linux runtime acceptance remains explicitly unverified until
these CI jobs run; no remote publication was performed.
