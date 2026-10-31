import { useEffect, type RefObject, type SyntheticEvent } from "react";

const menuSelector = "details.molecule-tool-menu";
const positionedProperties = ["left", "top", "width", "max-height"];

function clearPosition(menu: HTMLDetailsElement) {
  const panel = menu.querySelector<HTMLElement>(".molecule-tool-menu-panel");
  for (const property of positionedProperties) panel?.style.removeProperty(`--molecule-menu-${property}`);
}

/** Shared disclosure behavior for every molecular instrument. */
export function useMoleculeMenus(dockRef: RefObject<HTMLDivElement | null>) {
  function closeMenus(except?: HTMLDetailsElement) {
    dockRef.current?.querySelectorAll<HTMLDetailsElement>(`${menuSelector}[open]`).forEach(menu => {
      if (menu === except) return;
      menu.open = false;
      clearPosition(menu);
    });
  }

  function positionMenu(menu: HTMLDetailsElement) {
    window.requestAnimationFrame(() => {
      if (!menu.isConnected || !menu.open) return;
      const panel = menu.querySelector<HTMLElement>(".molecule-tool-menu-panel");
      const dock = dockRef.current?.getBoundingClientRect();
      if (!panel || !dock) return;
      const trigger = menu.querySelector("summary")?.getBoundingClientRect();
      const origin = menu.getBoundingClientRect();
      if (!trigger) return;
      const margin = 12;
      // Scroll containers can clip a panel even when it fits the browser viewport.
      let clipLeft = 0, clipRight = window.innerWidth, clipTop = 0, clipBottom = window.innerHeight;
      for (let ancestor = menu.parentElement; ancestor; ancestor = ancestor.parentElement) {
        const style = window.getComputedStyle(ancestor);
        const rect = ancestor.getBoundingClientRect();
        if (style.overflowX !== "visible") {
          clipLeft = Math.max(clipLeft, rect.left + ancestor.clientLeft);
          clipRight = Math.min(clipRight, rect.left + ancestor.clientLeft + ancestor.clientWidth);
        }
        if (style.overflowY !== "visible") {
          clipTop = Math.max(clipTop, rect.top + ancestor.clientTop);
          clipBottom = Math.min(clipBottom, rect.top + ancestor.clientTop + ancestor.clientHeight);
        }
      }
      const narrowDock = dock.width < 320;
      const leftBound = narrowDock ? clipLeft + margin : Math.max(clipLeft + margin, dock.left);
      const rightBound = narrowDock ? clipRight - margin : Math.min(clipRight - margin, dock.right);
      const preferredWidth = menu.classList.contains("molecule-tool-menu-inspector") ? 480 : 390;
      const width = Math.max(0, Math.min(preferredWidth, rightBound - leftBound));
      const left = Math.max(leftBound, Math.min(trigger.left, rightBound - width));
      const below = clipBottom - trigger.bottom - margin - 6;
      const above = trigger.top - clipTop - margin - 6;
      const upwards = below < 180 && above > below;
      const maxHeight = Math.max(0, Math.min(560, upwards ? above : below));
      panel.style.setProperty("--molecule-menu-left", `${left - origin.left}px`);
      panel.style.setProperty("--molecule-menu-width", `${width}px`);
      panel.style.setProperty("--molecule-menu-max-height", `${maxHeight}px`);
      // Anchor an upward-opening panel by its actual content height.
      panel.style.setProperty("--molecule-menu-top", upwards
        ? `${-Math.min(panel.scrollHeight + 2, maxHeight) - 6}px`
        : `${trigger.bottom - origin.top + 6}px`);
    });
  }

  useEffect(() => {
    const openMenu = () => dockRef.current?.querySelector<HTMLDetailsElement>(`${menuSelector}[open]`);
    const dismissOutside = (event: Event) => {
      const menu = openMenu();
      if (menu && event.target instanceof Node && !menu.contains(event.target)) closeMenus();
    };
    const handleKeys = (event: KeyboardEvent) => {
      const dock = dockRef.current;
      if (!dock || !(event.target instanceof HTMLElement) || !dock.contains(event.target)) return;
      const menu = openMenu();
      if (event.key === "Escape" && menu) {
        event.preventDefault();
        closeMenus();
        menu.querySelector<HTMLElement>("summary")?.focus();
        return;
      }
      const summary = event.target.closest("summary");
      const targetMenu = summary?.parentElement;
      if (!(targetMenu instanceof HTMLDetailsElement) || !targetMenu.matches(menuSelector)) return;
      if (event.key === "ArrowLeft" || event.key === "ArrowRight" || event.key === "Home" || event.key === "End") {
        const summaries = Array.from(dock.querySelectorAll<HTMLElement>(`${menuSelector} > summary`));
        const current = summaries.indexOf(summary!);
        const next = event.key === "Home" ? 0 : event.key === "End" ? summaries.length - 1
          : (current + (event.key === "ArrowRight" ? 1 : -1) + summaries.length) % summaries.length;
        event.preventDefault(); closeMenus(); summaries[next]?.focus();
      } else if (event.key === "ArrowDown") {
        event.preventDefault(); closeMenus(targetMenu); targetMenu.open = true; positionMenu(targetMenu);
        targetMenu.querySelector<HTMLElement>(".molecule-tool-menu-panel input:not(:disabled), .molecule-tool-menu-panel select:not(:disabled), .molecule-tool-menu-panel button:not(:disabled)")?.focus();
      }
    };
    const reposition = () => { const menu = openMenu(); if (menu) positionMenu(menu); };
    document.addEventListener("pointerdown", dismissOutside);
    document.addEventListener("focusin", dismissOutside);
    document.addEventListener("keydown", handleKeys);
    window.addEventListener("resize", reposition);
    document.addEventListener("scroll", reposition, true);
    return () => {
      document.removeEventListener("pointerdown", dismissOutside);
      document.removeEventListener("focusin", dismissOutside);
      document.removeEventListener("keydown", handleKeys);
      window.removeEventListener("resize", reposition);
      document.removeEventListener("scroll", reposition, true);
    };
  }, [dockRef]);

  function onToggle(event: SyntheticEvent<HTMLDetailsElement>) {
    const menu = event.currentTarget;
    if (menu.open) { closeMenus(menu); positionMenu(menu); }
    else clearPosition(menu);
  }
  return { closeMenus, onToggle };
}
