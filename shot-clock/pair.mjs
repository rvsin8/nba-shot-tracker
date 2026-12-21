// An ordered, one-to-one assignment: first match as many events as possible,
// then minimize the sum of absolute errors. Stable ties prefer the current pair.
export function parseTimes(value) {
  const input = value.trim();
  if (!input) return [];
  if (input.length > 3600 || !/^\d+(?:[\s,]+\d+)*$/.test(input)) {
    throw new Error('Enter whole, nonnegative milliseconds separated by spaces or commas.');
  }
  const times = input.split(/[\s,]+/).map(Number);
  if (times.length > 150 || times.some(n => n > 3_600_000)) {
    throw new Error('Use at most 150 timestamps between 0 and 3,600,000 ms per lane.');
  }
  return times.sort((a, b) => a - b);
}

export function pairTimes(predictions, references, tolerance) {
  const m = predictions.length, n = references.length;
  const stride = n + 1;
  const count = new Uint16Array((m + 1) * stride);
  const cost = new Float64Array(count.length);
  const choice = new Uint8Array(count.length);
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      const k = i * stride + j;
      const options = [[1, k + stride, 0, 0], [2, k + 1, 0, 0]];
      const error = Math.abs(predictions[i] - references[j]);
      if (error <= tolerance) options.push([3, k + stride + 1, 1, error]);
      let bestCount = -1, bestCost = Infinity;
      for (const [action, next, gain, loss] of options) {
        const c = count[next] + gain, d = cost[next] + loss;
        if (c > bestCount || (c === bestCount && d <= bestCost)) {
          bestCount = c; bestCost = d; choice[k] = action;
        }
      }
      count[k] = bestCount; cost[k] = bestCost;
    }
  }
  const pairs = [], extra = [], missed = [];
  let i = 0, j = 0;
  while (i < m || j < n) {
    const action = i === m ? 2 : j === n ? 1 : choice[i * stride + j];
    if (action === 3) {
      const p = i++, r = j++;
      pairs.push({ p, r, offset: predictions[p] - references[r] });
    } else if (action === 1) extra.push(i++);
    else missed.push(j++);
  }
  return { pairs, extra, missed, absoluteError: cost[0] };
}
