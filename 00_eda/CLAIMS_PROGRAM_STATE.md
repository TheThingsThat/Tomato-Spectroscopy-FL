# Claims Program — execution state

Append one line per task: `<TASK-ID> | DONE|BLOCKED|PARTIAL | <commit sha> | <result or blocker>`.
Read this first each loop iteration to find the next unstarted task.
Program spec: [`TODO_CLAIMS_PROGRAM.md`](../TODO_CLAIMS_PROGRAM.md).

## Baseline verified at program start (2026-07-27)

- `pytest` → **392 passed, 1 skipped**
- 0.738 canary → Tray1 0.292 / Tray3 0.919 / Tray4 0.912 / Tray5 0.828 / **MEAN 0.738** ✓
- HEAD at start: `0bef30b`

## Log

P0.1 | DONE | d76f241 | 5 fwd-slash Windows paths fixed; load_task('milk')=(1224,256) OK, tomato (469,300) unchanged; suite 392/1
P0.2 | DONE | eabfccf | ICL parser fixed: Q required + line-anchored, n now drops out-of-range, arrow form recovered; parse_rate/n_fallback/n_api_errors/folds added to output; +14 tests, suite 406/1
