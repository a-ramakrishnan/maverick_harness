---
name: verify-task
description: Checklist for thoroughly verifying code changes, builds, and edge cases before finishing a task.
---
# Verify Task Playbook

Before declaring any task complete:
1. Re-read every requirement in the prompt and confirm all required file paths and output formats match exactly.
2. Run the project's test suite or write a quick verification script to exercise edge cases.
3. Run static checks (e.g., `ruff check`, compiler warnings) and fix any errors.
4. Confirm no temporary debug files were left behind.
