# Whole-neuron arbor analysis

## Method and limits

This implementation follows [Peng et al. (2021), Methods, “Arbor detection and partition”](https://pmc.ncbi.nlm.nih.gov/articles/PMC8494643/).
The authors pruned short terminal branches (<10 pixels), resampled at
64/64/16 steps before registration and visually reviewed the partitions.
Neuron Navigator uses the registered source nodes as supplied, preserving IDs.
It does not repeat those image-space operations. Node spacing affects the result.
The [supplement](https://pmc-oa-opendata.s3.amazonaws.com/PMC8494643.1/41586_2021_3941_MOESM1_ESM.pdf)
illustrates morphology. The [analysis notebooks](https://github.com/pengxie-bioinfo/BICCN_full_morphology)
consume existing labels. A [later AutoArbor implementation](https://github.com/SEU-ALLEN-codebase/full_spectrum_sources/blob/1168e999f4b799285ba73bf9beb918548a14b133/arbors/generation/autoarbor_v1_yf.py)
adds spatial links, rescales lengths and scores spatial spread. Here the paper's
graph and score take precedence. Exact agreement with the authors' partitions
is unverified.

Each validated file_id tree supplies all nodes. Each undirected parent–child
edge has similarity exp(−d), taking d as Euclidean length divided by 1 µm.
The unit convention, ARPACK normalized Laplacian embedding (including the first
eigenvector), seed 0, k-means with 10 initializations and smaller-k tie break
are implementation choices. Use k from 2 through min(8, n−1). At k=n there
cannot be any internal weight. Never filter by region or non-soma type before
partitioning. A soma arbor contains the root. Other arbors carry no anatomical
compartment inference.

For fixed total edge weight W and cut weight C, minimize C/(W−C), counting
edges once and summing internal edges directly. Exclude zero denominators.
The score increases with C. Every nested refinement adds cut weight, so it
cannot improve the score. Independent partitions at higher k can move the
cuts and occasionally win. Do not interpret a low k as proof of biological
simplicity. A tree with c cut edges has c+1 connected components. If this
exceeds k, a label occurs in disconnected subtrees. Preserve the partition and
flag this condition. Do not split labels to force continuity.

## Small synthetic benchmark

Run from the worktree with locked Pixi. The example uses one CPU thread.

```sh
LOKY_MAX_CPU_COUNT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 pixi run --locked python scripts/benchmark_arbor_detection.py
```

Observed on macOS arm64, Python 3.13, scikit-learn 1.10.0, SciPy 1.18.1,
NumPy 2.5.5. Each score column below is one candidate k. A dash indicates
an infeasible or unattempted fit. Scores are rounded. Solver versions and
degenerate eigenspaces can change candidate labels.

| Input | Nodes | Edge µm | Weight | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Selected |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bridge-5 | 6 | 1.000–5.000 | 0.006738–0.3679 | 0.00457891 | 0.339439 | 1.00916 | 218.393 | — | — | — | 2 |
| bridge-1000 | 6 | 1.000–1000 | 0.000–0.3679 | — | — | — | — | — | — | — | unresolved |
| bridge-80 | 6 | 1.000–80.00 | 1.805e-35–0.3679 | 1.22652e-35 | 0.333333 | 1.00000 | 3.00000 | — | — | — | 2 |
| near-tie | 9 | 1.000–5.000 | 0.006738–0.3679 | 0.00304332 | 0.00610521 | 0.207326 | 0.509158 | 1.01221 | excluded | excluded | 2 |
| sampling-1 | 49 | 1.000–4.000 | 0.01832–0.3679 | 0.00109414 | 0.0235890 | 0.0122889 | 0.0352955 | 0.0751778 | 0.101168 | 0.128447 | 2 |
| sampling-4 | 193 | 0.2500–1.000 | 0.3679–0.7788 | 0.00536392 | 0.0107857 | 0.0100106 | 0.0188758 | 0.0274077 | 0.0330705 | 0.0357671 | 2 |
| branch-127 | 127 | 0.1934–7.391 | 0.0006169–0.8241 | 0.000269459 | 0.00267648 | 0.00221669 | 0.00384072 | 0.00322858 | 0.00567746 | 0.00898526 | 2 |
| branch-1023 | 1023 | 0.4823–9.245 | 0.00009659–0.6174 | 0.000117819 | 0.000270084 | 0.000231326 | 0.000556601 | 0.000534566 | 0.000597007 | 0.000396208 | 2 |
| branch-4095 | 4095 | 0.3203–9.702 | 0.00006119–0.7259 | 0.000102008 | 0.0000403916 | 0.0000169812 | 0.0000303827 | 0.000200514 | 0.0000856622 | 0.000251777 | 4 |

The six-node bridge has four 1 µm edges and one 5 µm edge. Cutting only
the bridge gives exp(−5)/(4 exp(−1)) = 0.00457890972. Further cuts must
remove at least one unit edge. The near-tie has two candidate bridges
differing by 0.00000001 µm. The longer one won. At k=7 and 8 every edge
was cut despite repeated labels, giving disconnected clusters and zero
internal weight. The 80 µm connection remains representable but is
numerically very weak. At 1,000 µm the weight became zero in float64.
That neuron is unresolved to avoid silently partitioning a disconnected graph.
The paired three-arm examples trace identical geometry with fourfold different
sampling. Both selected two arbors but the cut position and score changed.

On these nine synthetic trees, independent candidate fits took 0.285 s and
embedding prefix reuse took 0.140 s. Peak process RSS across both runs
was 288,096,256 bytes including interpreter and imports. Both runs selected
k=2 seven times and k=4 once. One tree was unresolved, and no selected
partition had disconnected labels. Candidate scores and winning assignments
agreed on this sample. This does not establish equivalence under arbitrary
eigenvalue multiplicities or predict performance on a full reconstruction
dataset. Review score distributions, disconnected labels, coverage and 3D
geometry on representative data before scaling up.

An additional single synthetic tree (`--representative`, 39,000 nodes)
exercised a larger sparse solve with the same settings. Edge lengths spanned
0.09455–9.78893 µm and weights 0.00005607–0.90978. The scores in order
from k=2 through 8 were 1.43684e−6, 2.45825e−6, 3.67910e−6, 7.16076e−6,
4.93868e−6, 1.36307e−5 and 2.03576e−5. Both implementations selected
the same two connected arbors with no unresolved cases. Detector times
were 2.80 s for independent fits and 0.66 s for reuse, with process peak
RSS of 409,452,544 bytes. This measures detection alone on synthetic
geometry, excluding voxel allocation, staging and Parquet I/O.

## Sidecar and report semantics

**Build Arbor Profile** is an explicit, cancellable whole-source operation.
Plan for temporary staging space on the same filesystem. The builder reads
complete trees in bounded batches, checks node, terminal and cable totals,
then atomically replaces `<source>.arbor_profile.parquet` on success.
Changing cohort, exclusions or selection only changes the read query.
A compatible regional profile is needed for the report. Its v1 schema and
its build action remain independent.

The only writer is `build_arbor_profile`. The inspector and the lazy DuckDB
view validate v1 metadata under `napari_neuron_navigator.arbor_profile_json`.
The metadata records source identity, atlas identity including geometry,
algorithm and parameters, creation time, cable allocation method, counts by k,
noncontiguous results and unresolved reasons. Unsupported, missing or stale
profiles require a rebuild. No migration of earlier regional files, projects,
recipes or provenance is required. Moving unchanged source and sidecar
together is supported through content verification.

Each direct (file_id, arbor_id, region_id, laterality, compartment) bucket
stores the list of source node IDs, node and terminal counts, and cable in µm.
Every node belongs to exactly one bucket. The soma belongs to arbor 1.
Remaining IDs follow the minimum source node ID in each partition.
A connection belongs to the child's arbor, and exact voxel traversal
allocates the cable to every region and side crossed. A cable-only bucket
has an empty node list. Region 0 covers outside or unmapped portions.
Termini are non-soma leaves of the original whole tree. No cut generates a
new terminus. A connected regional segment and a neuronal arbor have
independent identifiers.

The v1 report provider supplies the same snapshot to the table and export
readers. Whole-arbor rows cover all neurites of each matching arbor, even
outside the selected region. Regional rows include only selected direct
buckets. Counts omit soma nodes in both views. Soma membership is explicit.
**Coverage** accounts for each cohort file independently of the displayed
regions. A resolved neuron with no selected intersections contributes no
arbor rows. Zero denotes a known absence of measurable neurite arbors.
Unavailable means the profile lacks the file. Unresolved means detection
could not be scored. Unresolved buckets retain the original node IDs and
measurements with null arbor IDs and a reason. Use the resolved subset
for comparisons with UC-024. Selecting an arbor reads its complete
membership on demand. The temporary highlight is excluded from saved
layers and from soma refresh operations.
