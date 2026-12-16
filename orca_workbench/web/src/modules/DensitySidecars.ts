import { shortValue } from "./workbenchShared";

export function densityHasSidecarRole(sidecars: Record<string, unknown>[], role: string) {
  return sidecars.some((sidecar) => shortValue(sidecar.role) === role);
}

export function densityHasAnySidecarRole(sidecars: Record<string, unknown>[], roles: string[]) {
  return roles.some((role) => densityHasSidecarRole(sidecars, role));
}

export function densitySidecarFile(sidecars: Record<string, unknown>[], ...roles: string[]) {
  const match = sidecars.find((sidecar) => roles.includes(shortValue(sidecar.role)));
  return match ? shortValue(match.file) : "";
}
