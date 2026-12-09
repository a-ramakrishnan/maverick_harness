# Modern dual-theme Maverick

## What changes
- Introduce a third visual direction: Manrope typography, a vivid blue primary accent, cool neutral surfaces, larger corner radii, and subtle elevation.
- Restyle the sidebar, chat timeline, composer, inspector, shared headers, statistics, tables, filters, and forms while preserving every existing workflow.
- Add complete light and dark token sets with readable status colors in both themes.
- Add a sidebar light/dark control. First visits match the device theme; a manual choice persists across reloads and can be changed at any time.
- Keep the current routes, engine access, session state, mock data, and event rules unchanged.

## Technical notes
- Theme state will be applied only after hydration, with a small head initializer preventing a theme flash. No browser storage is read during SSR or initial render.
- The existing semantic Tailwind tokens will carry both themes; no hardcoded component colors.
- Update the project’s dark-only rule to describe the new dual-theme behavior.

## Verification
- Run the existing app and harness tests.
- Exercise Chat, Swarm, Evals, and Traces in a browser in both themes.
- Toggle and reload the theme, and check desktop and mobile layouts plus existing chat interactions.
