## Summary
<!-- The smallest visual that makes the change clear: a diagram, diff sketch, or tree. Link the PLAN.md section / ADR / issue (Closes #N). -->

## Evidence
- **Before:** <!-- failing test, output, or screenshot -->
- **After:** <!-- passing test, output, or screenshot -->

## Merge danger
**Door:** <!-- one-way (hard to undo: schema change, plan terms) or two-way (easy to revert) -->
**Blast radius:** <!-- one word: e.g. cob, schemas, ui -->

## Checklist
- [ ] PR title and every commit follow Conventional Commits
- [ ] Rebased on latest `main`; tests pass
- [ ] Focused on one module (or is a dedicated shared-file PR)
- [ ] No money computed by an LLM; amounts in paise via `duco/cob`
- [ ] New agent behaviour is visible in the run trace
- [ ] Policy-term changes come with recomputed golden values (PLAN.md §4)
- [ ] WORKFLOW.md has an entry if this PR made a decision or changed the plan
- [ ] No secrets (tokens, API keys, `.env`) in code, commits, or this description
- [ ] Reviewed before merge
