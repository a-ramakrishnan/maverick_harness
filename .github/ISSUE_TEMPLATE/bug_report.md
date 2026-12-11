---
name: Bug report
about: Report a bug or unexpected behavior in Mel Harness
title: "[bug] "
labels: bug
---

### Summary
A short description of what happened and what you expected.

### Steps to reproduce
1. Command run (e.g. `maverick-harness --model ...`)
2. Prompt or action taken
3. Observed error or behavior

### `maverick-harness doctor` output
*(Never paste raw API keys — `doctor` only prints `yes`/`no`.)*

```text
Paste output of `maverick-harness doctor` here
```

### Redacted trace summary
If the issue happened during a session, paste the output of `maverick-harness replay --last` (traces in `~/.maverick/traces/` are automatically secret-redacted):

```text
Paste output of `maverick-harness replay --last` here
```
