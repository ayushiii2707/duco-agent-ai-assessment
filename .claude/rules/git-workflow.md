# Git workflow rules

Commit hygiene and the PR workflow are graded. Follow these exactly.

## Branches
- **Never commit to `main` or push to `main`.** Every change lands on `main` through a merged pull request.
- Before making any change, check the current branch. If it is `main`, create a branch first: `git switch -c <type>/<short-kebab-name>`.
- Branch prefixes: `feature/`, `fix/`, `chore/`, `docs/`, `test/`, `refactor/`, `ci/`. Examples: `feature/intake-agent`, `feature/cob-logic`, `feature/multi-modal-outputs`.
- Keep branches short-lived. Before opening a PR, rebase on the latest `main` (`git fetch && git rebase origin/main`).

## Commits: Conventional Commits
- Format: `<type>(<scope>): <imperative summary>`, at most 72 characters, lowercase type, no trailing period.
- Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`. Use `!` for breaking changes, e.g. `feat(schemas)!: rename ClaimCase.total`.
- Scopes match the modules: `intake`, `perception`, `clinical`, `insurers`, `cob`, `graph`, `outputs`, `letters`, `audio`, `ui`, `schemas`, `compliance`, `inputs`, `ci`, `deps`.
- One logical change per commit. Tests must pass at every commit. Never mix formatting churn with logic changes.
- The body explains *why* when it isn't obvious.
- Good: `feat(cob): carry family deductible across claims in date order`
- Bad: `update`, `fixed stuff`, `wip`, `final changes`

## Pull requests
- Push the branch (`git push -u origin HEAD`) and open a PR into `main` with `.github/pull_request_template.md` filled in.
- The PR title is itself a Conventional Commit line.
- Keep PRs small and focused on one module. Shared files (`duco/schemas.py`, `docs/PLAN.md`, …) get their own small PR.
- Every PR gets a review comment before it's merged.
- Merge with a merge commit (no squash) so the semantic commits and PR boundaries stay visible. Delete the branch after merging.

## Safety
- Never use `--no-verify`, force-push to `main`, or rewrite history that is already on `main`.
- Never put the PAT, API keys or `.env` contents into commits, PR text or logs.
