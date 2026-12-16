import { useEffect, type RefObject } from "react";

/** Suspend native SVG animation when its viewer cannot be seen, preserving its phase. */
export function useMoleculeSvgVisibility(
  svgRef: RefObject<SVGSVGElement | null>,
  animationEnabled: boolean,
  scenePresent: boolean
) {
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg || !scenePresent) return;

    const inViewport = () => {
      const rect = svg.getBoundingClientRect();
      return rect.width > 0 && rect.height > 0 && rect.bottom > 0 && rect.right > 0
        && rect.top < window.innerHeight && rect.left < window.innerWidth;
    };
    let intersecting = inViewport();
    const synchronize = () => {
      const running = animationEnabled && !document.hidden && intersecting;
      if (running) svg.unpauseAnimations?.();
      else svg.pauseAnimations?.();
      svg.dataset.animationVisibility = !animationEnabled ? "paused" : running ? "visible" : "hidden";
    };
    const updateViewport = () => {
      intersecting = inViewport();
      synchronize();
    };
    const observer = typeof IntersectionObserver === "undefined" ? null : new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (entry.target === svg) {
          intersecting = entry.isIntersecting;
          synchronize();
        }
      }
    });
    observer?.observe(svg);
    document.addEventListener("visibilitychange", synchronize);
    if (!observer) {
      window.addEventListener("scroll", updateViewport, true);
      window.addEventListener("resize", updateViewport);
    }
    synchronize();

    return () => {
      observer?.disconnect();
      document.removeEventListener("visibilitychange", synchronize);
      if (!observer) {
        window.removeEventListener("scroll", updateViewport, true);
        window.removeEventListener("resize", updateViewport);
      }
      svg.unpauseAnimations?.();
      delete svg.dataset.animationVisibility;
    };
  }, [animationEnabled, scenePresent, svgRef]);
}
