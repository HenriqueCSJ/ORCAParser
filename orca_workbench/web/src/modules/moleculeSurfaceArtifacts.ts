import { orbitalFileName } from "./workbenchShared";

export function isMoleculeSurfaceArtifact(path: string) {
  return /\.(cube|cub|plt)$/i.test(path);
}

export function isElectronDensitySurfaceArtifact(path: string) {
  const name = orbitalFileName(path).toLowerCase();
  return /(eldens|electron[-_ ]?density|density|scfp)/.test(name) && !/(spin|spindens|esp|electrostatic|orbital|homo|lumo|uno|uco)/.test(name);
}

export function isSpinDensitySurfaceArtifact(path: string) {
  return /(spin|spindens)/i.test(orbitalFileName(path));
}

export function isEspSurfaceArtifact(path: string) {
  return /(esp|electrostatic|mep)/i.test(orbitalFileName(path));
}

export function isOrbitalSurfaceArtifact(path: string) {
  const name = orbitalFileName(path).toLowerCase();
  return /(mo[-_ ]?\d|orbital|homo|lumo|uno|uco|natorb|natural|nbo)/.test(name) && !isEspSurfaceArtifact(path);
}
