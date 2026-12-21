# Releasing Neuron Navigator

The human maintainer **@joshlawrimore** runs releases from the original `dev`
checkout. Only that person opens and merges the same-repository `dev` → `main`
PR and publishes the tag. Agents can continue feature development during a
freeze. See [AGENTS.md](../AGENTS.md#git-workflow-and-worktrees) for integration.

## Repository settings

These are the intended GitHub branch rulesets. Verify the live configuration
before relying on it. An agent needs separate, explicit authorization for
each administrative change, including a freeze toggle. A merge approval does
not grant it. Leave `main` as default and retain both merge commits and squash
merges at repository level. Keep automatic deletion of merged branches off.

| Ruleset | Exact branch | Rules | Bypass |
| --- | --- | --- | --- |
| Main Release Authority | `main` | Restrict updates | Only @joshlawrimore, for pull requests only |
| Main Integrity | `main` | PR required, merge commit only, required checks, block deletion and force pushes | None |
| Dev Integrity | `dev` | PR required, squash only, required checks, require branch up to date, block deletion and force pushes | None |
| Dev Release Freeze | `dev` | Restrict updates, disabled between releases | None |

Use zero required GitHub approvals. Feature approval is explicit and tied to
the PR head. Keep authority separate so its exception cannot waive integrity.
If individual exceptions are unavailable, only use a separately authorized
team containing solely the maintainer and verify its membership before use.
No admin role, app or team of other contributors gets a bypass.

In **Settings → Rules → Rulesets**, verify active rules and the matching
branch. Read back both effective rules and bypass lists. These commands are
read-only. Substitute the numeric ruleset ID from the list.

```bash
gh api 'repos/{owner}/{repo}/rulesets'
gh api "repos/{owner}/{repo}/rulesets/$RULESET_ID"
gh api 'repos/{owner}/{repo}/rules/branches/main'
gh api 'repos/{owner}/{repo}/rules/branches/dev'
```

### Stage the required checks

First run CI without unverified requirements. Confirm actual check names,
successful conclusions and GitHub Actions as the source on the setup PR
targeting `dev` and a PR targeting `main`. Configure these seven on both
branches only after successful runs and administrative authorization.

- `windows-latest (Python 3.13)`, `macos-15 (Python 3.13)`, `ubuntu-latest (Python 3.13)`
- `Regional-profile sidecar (Windows, Python 3.13)`
- `Query and WebEngine — windows-latest`, `Query and WebEngine — macos-15`, `Query and WebEngine — ubuntu-latest`

Enable strict currency only on `dev`. The previous release merge commit on
`main` can be absent from the history of the next tested `dev`. Leave optional
documentation builds and deployments outside the required list.

For the first release, verify the live **release-validation** job succeeds on
the maintainer's real release PR. Require it on **Main Integrity** after this
first successful run and separate authorization, before the first merge.
Keep it required thereafter. If a workflow is missing or fails, investigate
and fix it through a feature PR. Never substitute a skipped job or an admin
override for validation.

## Freeze and prepare

1. Finish approved integrations. Announce the freeze. Activate **Dev Release
   Freeze** and verify the effective update restriction and empty bypass list.
   If unavailable, stop before testing.
2. Close all napari sessions. In the original checkout confirm the branch is
   `dev`, the working tree is clean, and the local history has no extra commits.
   Use a full clone with GitHub CLI authenticated for this repository.
3. Refresh the checkout and its locked Pixi installation.

```bash
git status --short --branch
git fetch origin
git merge --ff-only origin/dev
git rev-parse HEAD origin/dev origin/main
pixi install --locked
pixi run --locked build
```

The first two SHAs must match. Record the third as the base. If any step
fails, stop and resolve it before continuing. Do not edit the lockfile.

### Check the installation

Run this check in each worktree after building. Each checkout should print
its own absolute paths. Compare results across worktrees.

```bash
pixi run --locked python - <<'PY'
import json, sys
from importlib.metadata import distribution
from pathlib import Path
import napari_neuron_navigator as plugin

root = Path.cwd().resolve()
prefix = Path(sys.prefix).resolve()
exe = Path(sys.executable).resolve()
module = Path(plugin.__file__).resolve()
source = json.loads(distribution("napari-neuron-navigator").read_text("direct_url.json"))
print(prefix, exe, module, source, plugin.__version__, sep="\n")
assert prefix == (root / ".pixi/envs/default").resolve()
assert exe.is_relative_to(prefix) and module.is_relative_to(root / "src")
assert source["dir_info"]["editable"] and source["url"] == root.as_uri()
PY
```

## Record and confirm regression scope

Choose an unused `vMAJOR.MINOR.PATCH` and an external evidence directory.
Run the following from the repository root. Replace the example values with
the actual dataset identifier, published version or DOI, format version,
path, installed atlas ID, version, resolution and lookup identity.
Repeat the options for each input. Omit an option if unused and record
unavailable values as `Unknown`. Use public identifiers and keep private
paths only in the dataset path argument.

```bash
VERSION=v1.0.0
mkdir -p "$HOME/neuron-release-evidence"
CHECKLIST="$HOME/neuron-release-evidence/$VERSION-attempt-1.md"
pixi run --locked python scripts/release_checklist.py create "$VERSION" "$CHECKLIST" \
  --dataset "$DATASET_ID" "$DATASET_VERSION" "$FORMAT_VERSION" "$DATA_PATH" \
  --atlas "$ATLAS_ID" "$ATLAS_VERSION" "$RESOLUTION" "$LOOKUP_ID"
```

The script reads the remote base and candidate and records the candidate tree.
It enumerates exactly `BASE_SHA..CANDIDATE_SHA`, matching commit IDs to merged
PRs into `dev` by squash SHA. This excludes changes reachable from the previous
release even across two-parent merges. The numbered headings in the candidate's
[use-case catalog](../USE_CASES.md) determine the checklist, including IDs
absent from its index. Previous manual results never carry forward.

- **Yes** indicates a case explicitly named by a PR.
- **No** indicates no declared impact with complete declarations.
- **Unknown** covers remaining cases if a commit lacks a matching PR or a
  declaration is missing, invalid or uncertain. Review the affected changes
  before deciding on the scope.

Review recorded runtime and dependency versions, lockfile digest, input
checksums and atlas metadata. Add relevant configuration and unresolved
impact considerations before confirmation. Decide **Yes** or **No** in
**Required** for every row, select at least one case, and justify each
exclusion. Preserve the table structure. Avoid literal pipe characters in
cells. Leave all results at `Not run` and test notes blank.

```bash
pixi run --locked python scripts/release_checklist.py confirm "$CHECKLIST" --tester "$TESTER"
pixi run --locked napari
```

Confirmation records the tester, date and a digest of the decisions and
evidence. Use the newly launched process. Follow the linked case prerequisites
and start clean sessions as directed. Isolate writable projects, sidecars,
caches and outputs from original data. During this freeze, put results in the
external checklist instead of editing the candidate catalog. Edit only **Result**
and **Test notes**. Record tester, date, observations and failures. Every
required case must have a fresh `Passed` result with notes.

## Verify and merge

1. Inspect the checklist for completeness and private information. Run the
   summary command. It rechecks the clean checkout, live branch SHAs, tree,
   scope and passes. A scope digest guards against accidental edits. It is
   not an authenticated signature.
2. Open the release PR personally. Use the generated lines verbatim, one
   per line, replacing the feature template. Attach the completed, reviewed
   Markdown evidence to the PR. Keep raw data and private paths local.

```bash
pixi run --locked python scripts/release_checklist.py summary "$CHECKLIST"
gh pr create --base main --head dev --title "Release $VERSION"
```

3. Set `PR` to the PR number. Set `BASE` and `CANDIDATE` to the full SHAs
   recorded in the evidence. Verify the PR description and exact head, base,
   freeze, CI and first-release setup above. The validation job checks both
   repository IDs, branches, version and SHA fields, test merge parents and
   file tree. The maintainer verifies the manual evidence.

```bash
gh pr view "$PR" --json baseRefName,baseRefOid,headRefName,headRefOid,isCrossRepository,body
gh pr checks "$PR" --watch
pixi run --locked python scripts/release_checklist.py summary "$CHECKLIST"
```

4. After comparing all values, the maintainer alone runs the merge.

```bash
gh pr merge "$PR" --merge --match-head-commit "$CANDIDATE"
```

5. Keep the freeze active. Verify the actual release commit before tagging.
   Stop on any failure. The two parents must be the recorded base and
   candidate in order, and the file tree must match the tested candidate.

```bash
git fetch origin
MERGE=$(gh pr view "$PR" --json mergeCommit --jq .mergeCommit.oid)
test "$(git rev-parse origin/main)" = "$MERGE" &&
test "$(git show -s --format=%P "$MERGE")" = "$BASE $CANDIDATE" &&
test "$(git rev-parse "$MERGE^{tree}")" = "$(git rev-parse "$CANDIDATE^{tree}")" &&
echo "Verified release commit $MERGE"
```

6. Only after verification, publish an annotated, unused tag on that specific
   merge commit. Verify the remote peeled tag resolves to `$MERGE`.

```bash
git tag -a "$VERSION" "$MERGE" -m "Release $VERSION" &&
git push origin "refs/tags/$VERSION"
git ls-remote origin "refs/tags/$VERSION^{}"
```

Archive the checklist, PR, merge SHA, tag and CI results together. Disable
**Dev Release Freeze**, verify that both integrity rulesets still apply, and
announce that integration has resumed.

## Recovery and corrective releases

- **Failed test, changed scope, input or SHA.** Preserve the failed evidence,
  invalidate the candidate and close any stale release PR. Lift the freeze
  for corrective feature PRs. Freeze again and generate a fresh checklist
  under a new attempt name. Repeat the locked refresh and restart napari.
- **CI or release validation failure.** Hold the merge. Correct a transcription
  error from the recorded evidence only if the candidate and base still match.
  Otherwise follow the invalidation procedure. Never edit the recorded SHAs to
  match a moving branch.
- **Unexpected post-merge result.** Withhold the tag, keep the evidence and
  investigate before resuming integration. Preserve history. If a tag push
  fails, verify the local and remote targets before retrying. Never move an
  existing tag.
- **Published defect.** Start a corrective feature from current `origin/dev`.
  Follow normal review, squash integration, freeze, regression and release
  validation. Publish a new patch version and reference the affected release.
  Never rewrite published history.
