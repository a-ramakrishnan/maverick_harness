<!-- LOVABLE:BEGIN -->

> [!IMPORTANT]
> This project is connected to [Lovable](https://lovable.dev). Avoid rewriting
> published git history — force pushing, or rebasing/amending/squashing commits
> that are already pushed — as it rewrites history on Lovable's side and the
> user will likely lose their project history.
>
> Commits you push to the connected branch sync back to Lovable and show up in
> the editor, so keep the branch in a working state.

## What Lovable manages

Rules outside this block are the project's own. Change the pieces below in
Lovable, not by hand. With the [Lovable MCP](https://mcp.lovable.dev)
connected, `send_message` asks Lovable to do it; otherwise ask the user to
use the editor.

- **Database.** Do not add or edit `supabase/migrations/` or `drizzle/`.
  Ask Lovable to change the schema.
- **Generated files.** Do not edit a file whose header says it is automatically
  generated.
- **AI gateway.** Keep model calls on Lovable's gateway, and keep
  `LOVABLE_API_KEY` out of browser code.
- **Connectors.** Lovable provides native connectors. `list_connectors` shows
  which are enabled; `add_connector` only returns the dashboard link. When a
  connector is enabled, calls go through the connector gateway and need
  `LOVABLE_API_KEY`. When Lovable does not provide one, users can bring their
  own key and store it in Secrets.
- **Secrets.** Lovable manages them. Do not put secret values in the repo.

<!-- LOVABLE:END -->

## Project rules

- All engine access goes through `src/api/client.ts` (mock or real, switched by `USE_MOCK_DATA`); UI never imports `src/api/mock/*` except the store's seed. Why: one switch connects the app to `maverick-harness serve`.
- Engine calls run in the browser only (store, `useQuery`/`useMutation` in components), never in route loaders or server functions. Why: the engine is on the user's machine, unreachable from the hosted server.
- Rules about events (approval policy, pins, usage, timeline folding, trace analysis) are pure functions in `src/lib/harness/`, tested in `src/test/harness.test.ts`. Why: mock engine and UI share them.
- Session state lives in `src/store/harness-store.tsx`, one store per app instance, in memory only. Why: the engine owns persistence; module-level state would leak across server renders.
- The sidebar shell lives in `src/routes/__root.tsx`; views are flat routes (`index`, `swarm`, `evals`, `traces`). Selected session, trace and trace filter live in URL search params.
- Light and dark themes: `:root` holds light tokens, `.dark` overrides them, and the sidebar switch persists the explicit choice while new visitors follow their device. Status colors are the semantic tokens `success`, `warning`, `info`, `pinned`, `delegate`, `compact`, `destructive`, each with one meaning.
- Timestamps render as UTC text (`formatTime`). Why: locale formatting differs between server and browser and breaks hydration.
