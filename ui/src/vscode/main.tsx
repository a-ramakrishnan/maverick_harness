import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import { VscodePanelApp } from "./VscodePanelApp";
import "./vscode.css";

function syncThemeClass(): void {
  const isDark =
    document.body.classList.contains("vscode-dark") ||
    document.body.classList.contains("vscode-high-contrast");
  document.documentElement.classList.toggle("dark", isDark);
}

syncThemeClass();
const observer = new MutationObserver(syncThemeClass);
observer.observe(document.body, { attributes: true, attributeFilter: ["class"] });

const rootEl = document.getElementById("root");
if (rootEl) {
  createRoot(rootEl).render(
    <StrictMode>
      <VscodePanelApp />
    </StrictMode>,
  );
}
