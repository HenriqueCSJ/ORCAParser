export function pearsonCorrelation(left: number[], right: number[]) {
  if (left.length !== right.length || left.length < 2) {
    return null;
  }
  const leftMean = left.reduce((sum, value) => sum + value, 0) / left.length;
  const rightMean = right.reduce((sum, value) => sum + value, 0) / right.length;
  let numerator = 0;
  let leftNorm = 0;
  let rightNorm = 0;
  for (let index = 0; index < left.length; index += 1) {
    const centeredLeft = left[index] - leftMean;
    const centeredRight = right[index] - rightMean;
    numerator += centeredLeft * centeredRight;
    leftNorm += centeredLeft * centeredLeft;
    rightNorm += centeredRight * centeredRight;
  }
  if (!leftNorm || !rightNorm) {
    return null;
  }
  return numerator / Math.sqrt(leftNorm * rightNorm);
}

export function rankValues(values: number[]) {
  const ranked = values
    .map((value, index) => ({ value, index }))
    .sort((a, b) => a.value - b.value);
  const ranks = new Array(values.length).fill(0);
  let index = 0;
  while (index < ranked.length) {
    let next = index + 1;
    while (next < ranked.length && ranked[next].value === ranked[index].value) {
      next += 1;
    }
    const averageRank = (index + next + 1) / 2;
    for (let rankIndex = index; rankIndex < next; rankIndex += 1) {
      ranks[ranked[rankIndex].index] = averageRank;
    }
    index = next;
  }
  return ranks;
}
