import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  Outlet,
  Link,
  createRootRouteWithContext,
  useRouter,
  HeadContent,
  Scripts,
  type ErrorComponentProps,
} from "@tanstack/react-router";
import { useEffect, type ReactNode } from "react";

import appCss from "../styles.css?url";
import { reportLovableError } from "../lib/lovable-error-reporting";
import { AppSidebar } from "../components/shell/AppSidebar";
import { THEME_INIT_SCRIPT } from "../components/shell/ThemeToggle";
import { HarnessProvider } from "../store/HarnessProvider";
import { useHarnessStore } from "../store/harness-store";

function NotFoundComponent() {
  return (
    <div className="flex min-h-screen items-center justify-center bg-background px-4">
      <div className="max-w-md text-center">
        <h1 className="text-7xl font-bold text-foreground">404</h1>
        <h2 className="mt-4 text-xl font-semibold text-foreground">Page not found</h2>
        <p className="mt-2 text-sm text-muted-foreground">
          The page you're looking for doesn't exist or has been moved.
        </p>
        <div className="mt-6">
          <Link
            to="/"
            className="inline-flex items-center justify-center rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground transition-colors hover:bg-primary/90"
          >
            Go home
          </Link>
        </div>
      </div>
    </div>
  );
}

function ErrorComponent({ error, reset }: ErrorComponentProps) {
  console.error(error);
  const router = useRouter();
  useEffect(() => {
    reportLovableError(error, { boundary: "tanstack_root_error_component" });
  }, [error]);

  return (
    <div className="flex min-h-screen items-center justify-center bg-background px-4">
      <div className="max-w-md text-center">
        <h1 className="text-xl font-semibold tracking-tight text-foreground">
          This page didn't load
        </h1>
        <p className="mt-2 text-sm text-muted-foreground">
          Something went wrong on our end. You can try refreshing or head back home.
        </p>
        <div className="mt-6 flex flex-wrap justify-center gap-2">
          <button
            onClick={() => {
              router.invalidate();
              reset();
            }}
            className="inline-flex items-center justify-center rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground transition-colors hover:bg-primary/90"
          >
            Try again
          </button>
          <a
            href="/"
            className="inline-flex items-center justify-center rounded-md border border-input bg-background px-4 py-2 text-sm font-medium text-foreground transition-colors hover:bg-accent"
          >
            Go home
          </a>
        </div>
      </div>
    </div>
  );
}

export const Route = createRootRouteWithContext<{ queryClient: QueryClient }>()({
  head: () => ({
    // Each content route sets its own head(). Never add og:image or twitter:image here:
    // every page without its own would inherit the root's preview image.
    meta: [
      { charSet: "utf-8" },
      { name: "viewport", content: "width=device-width, initial-scale=1" },
      { title: "Mel Harness" },
      {
        name: "description",
        content: "Local-first control plane for the Mel coding agent harness.",
      },
      { property: "og:title", content: "Mel Harness" },
      {
        property: "og:description",
        content: "Local-first control plane for the Mel coding agent harness.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
    links: [
      { rel: "stylesheet", href: appCss },
      { rel: "icon", href: "/favicon.svg", type: "image/svg+xml" },
    ],
  }),
  shellComponent: RootShell,
  component: RootComponent,
  notFoundComponent: NotFoundComponent,
  errorComponent: ErrorComponent,
});

function RootShell({ children }: { children: ReactNode }) {
  if (import.meta.env["VITE_STATIC_SPA"] === "true") {
    return <>{children}</>;
  }
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
        <HeadContent />
      </head>
      <body>
        {children}
        <Scripts />
      </body>
    </html>
  );
}

/**
 * Handles in-page session switching dispatched by the macOS desktop host (F189)
 * without reloading the document, preserving unsent draft text in other chats.
 * Grants the page zero extra host/Mac capabilities.
 */
export function DesktopSessionBridge() {
  const router = useRouter();
  const store = useHarnessStore();

  // Remember the active chat URL so Back from Settings returns to the exact chat + draft.
  useEffect(() => {
    const syncLastChat = () => {
      const loc = (
        router as unknown as {
          state?: { location?: { pathname?: string; search?: Record<string, unknown> } };
        }
      )?.state?.location;
      if (loc?.pathname === "/") {
        const search = (loc.search ?? {}) as { session?: string; new?: boolean };
        store.setLastChatSearch?.({
          ...(search.session ? { session: search.session } : {}),
          ...(search.new ? { new: true } : {}),
        });
      }
    };
    syncLastChat();
    const unsub =
      typeof (router as unknown as { subscribe?: unknown }).subscribe === "function"
        ? router.subscribe("onResolved", syncLastChat)
        : undefined;
    return () => {
      unsub?.();
    };
  }, [router, store]);

  useEffect(() => {
    const onOpenSession = (event: Event) => {
      const detail = (event as CustomEvent<{ sessionId?: unknown; promise?: Promise<void> | null }>)
        .detail;
      const sessionId = typeof detail?.sessionId === "string" ? detail.sessionId.trim() : "";
      if (!sessionId) return;
      event.preventDefault();
      const work = (async () => {
        await store.syncRunningSessions();
        await router.navigate({ to: "/", search: { session: sessionId } });
        await store.ensureSessionEventsLoaded(sessionId);
        void store.refreshWorkspaces();
      })();
      if (detail && typeof detail === "object") {
        detail.promise = work;
      }
    };
    const onOpenSettings = (event: Event) => {
      event.preventDefault();
      void router.navigate({ to: "/settings", search: { section: "general" } });
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (
        (event.metaKey || event.ctrlKey) &&
        !event.altKey &&
        !event.shiftKey &&
        event.key === ","
      ) {
        event.preventDefault();
        void router.navigate({ to: "/settings", search: { section: "general" } });
      }
    };
    window.addEventListener("mel:open-session", onOpenSession);
    window.addEventListener("mel:open-settings", onOpenSettings);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("mel:open-session", onOpenSession);
      window.removeEventListener("mel:open-settings", onOpenSettings);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [router, store]);

  return null;
}

function RootComponent() {
  const { queryClient } = Route.useRouteContext();

  return (
    <QueryClientProvider client={queryClient}>
      <HarnessProvider>
        <DesktopSessionBridge />
        <div className="flex h-dvh overflow-hidden bg-sidebar text-foreground">
          <AppSidebar />
          <main className="flex min-w-0 flex-1 flex-col overflow-hidden bg-card md:my-3 md:mr-3 md:rounded-xl md:border md:border-border md:shadow-panel">
            {/* Required: nested routes render here. Removing <Outlet /> breaks all child routes. */}
            <Outlet />
          </main>
        </div>
      </HarnessProvider>
    </QueryClientProvider>
  );
}
