import type { KeyboardEvent } from "react";

const MENU_ITEM_SELECTOR =
  'button[role^="menuitem"]:not(:disabled), [role="menuitem"]:not([aria-disabled="true"])';

/**
 * ArrowUp / ArrowDown / Home / End keyboard navigation for role="menu" popovers.
 */
export function handleMenuKeyDown(e: KeyboardEvent<HTMLElement>, onClose: () => void): void {
  if (e.key === "Escape") {
    e.preventDefault();
    e.stopPropagation();
    onClose();
    return;
  }
  if (e.key !== "ArrowDown" && e.key !== "ArrowUp" && e.key !== "Home" && e.key !== "End") {
    return;
  }
  const items = Array.from(e.currentTarget.querySelectorAll<HTMLElement>(MENU_ITEM_SELECTOR));
  if (items.length === 0) return;
  e.preventDefault();
  const activeIdx = items.indexOf(document.activeElement as HTMLElement);
  let nextIdx = 0;
  if (e.key === "Home") {
    nextIdx = 0;
  } else if (e.key === "End") {
    nextIdx = items.length - 1;
  } else if (e.key === "ArrowDown") {
    nextIdx = activeIdx < 0 ? 0 : (activeIdx + 1) % items.length;
  } else {
    nextIdx = activeIdx <= 0 ? items.length - 1 : activeIdx - 1;
  }
  items[nextIdx]?.focus();
}

export function focusFirstMenuItem(container: HTMLElement | null): void {
  if (!container) return;
  const first = container.querySelector<HTMLElement>(MENU_ITEM_SELECTOR);
  first?.focus();
}
