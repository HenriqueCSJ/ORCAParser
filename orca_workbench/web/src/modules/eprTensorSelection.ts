import { getArray, getRecord, isPlainObject } from "./workbenchShared";

export function selectEprTensorSource(epr: Record<string, unknown> | null, blocks: Record<string, unknown>[], sourceKey: string, gIndex = 0, dIndex = 0) {
  const requestedIndex = sourceKey.startsWith("qdpt:") ? Number(sourceKey.slice(5)) : -1;
  const requestedBlock = Number.isInteger(requestedIndex) ? blocks[requestedIndex] : undefined;
  const key = sourceKey === "epr" && epr ? "epr" : requestedBlock ? sourceKey : epr ? "epr" : blocks.length ? "qdpt:0" : "none";
  const blockIndex = key.startsWith("qdpt:") ? Number(key.slice(5)) : null;
  const block = blockIndex === null ? null : blocks[blockIndex];
  const gMatrices = getArray(block?.g_matrices).filter(isPlainObject);
  const dTensors = getArray(block?.d_tensors).filter(isPlainObject);
  const selectedGIndex = Math.min(Math.max(0, gIndex), Math.max(0, gMatrices.length - 1));
  const selectedDIndex = Math.min(Math.max(0, dIndex), Math.max(0, dTensors.length - 1));
  return {
    key,
    label: block ? String(block.label ?? `QDPT block ${blockIndex! + 1}`) : "EPR section",
    blockIndex,
    block,
    epr: key === "epr" ? epr : null,
    qdptBlocks: block ? [block] : [],
    gMatrices,
    dTensors,
    selectedGIndex,
    selectedDIndex,
    selectedG: getRecord(gMatrices[selectedGIndex]),
    selectedD: getRecord(dTensors[selectedDIndex])
  };
}
