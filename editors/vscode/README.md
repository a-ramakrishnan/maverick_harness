# Mel — VS Code Extension

Run [Mel Harness](https://github.com/a-ramakrishnan/maverick_harness) in a VS Code side panel beside your code.

## Features

- **Per-window managed server:** starts `mel --serve --port 0 --ready-json --session-locks --parent-pid <pid>` automatically when you open the Mel view and stops it cleanly when the window closes. The bearer token is passed via environment variable only and never enters the webview.
- **Attach mode:** point `mel.attachUrl` at a local `mel --serve` instance (`127.0.0.1` / `localhost` only) and store the token in VS Code SecretStorage via **Mel: Set Attach Server Token**.
- **Folder-scoped sessions:** lists sessions for the open workspace folder (resolved via real path), supports creating new sessions, and marks sessions held by another VS Code window as read-only.
- **Steer, Queue & Interrupt while Mel works:** press **`⌘Enter`** (or click **Steer**) while Mel is running to send a mid-turn steer that arrives at the next step without stopping the current command; use **Queue** to run a message as the next turn, **Interrupt** to stop the running command and run your message immediately, or **Stop** to cancel and return any unused messages to the input box before your draft.
- **Native diff approvals:** `write_file` and `edit_file` approvals open VS Code's native diff editor showing current vs proposed content with **Allow Once / Deny** controls. Shell and other tool approvals open a modal dialog displaying the risk class and provenance warnings.
- **Changes view & revert:** inspect changed files (`This turn`, `Uncommitted`, or `Whole branch`) in the **Changes** view, click any file to open a diff, and revert to any turn checkpoint.

## Requirements

- VS Code `^1.85.0`
- `mel` installed on your `PATH` (or configure `mel.executablePath`)

## Development & Packaging

```bash
# Build webview bundle + extension host bundle
cd editors/vscode
npm ci
npm run build

# Run typecheck and unit tests
npm run typecheck
npm test

# Package .vsix
npm run package
```
