// Evaluate the fitted scikit-learn pipeline with the same column order and
// float32 split inputs as RandomForestClassifier. Probabilities stay float64.
function predict(forest, row) {
  const features = [];
  for (const [name, mean, scale] of forest.numeric) {
    features.push((row[name] - mean) / scale);
  }
  for (const [name, codes] of forest.categorical) {
    for (const code of codes) features.push(Number(row[name] === code));
  }
  const x = new Float32Array(features);
  let total = 0;
  for (const tree of forest.trees) {
    let node = tree[0];
    while (node.length !== 1) {
      const [feature, threshold, left, right] = node;
      node = tree[x[feature] <= threshold ? left : right];
    }
    total += node[0];
  }
  const raw = total / forest.trees.length;
  return 1 / (1 + Math.exp(forest.a * raw + forest.b));
}

export function score(forest, row, explain = false) {
  const {version, fields, reference, orders} = forest;
  const result = {version, score: predict(forest, row)};
  if (!explain) return result;

  // Follow attribution.py's paired permutations. Different paths often visit
  // the same subset of the 17 changed fields, so score each subset just once.
  const baseline = predict(forest, reference);
  const cache = new Map();
  const deltas = fields.map(() => 0);
  for (const order of orders) {
    const current = {...reference};
    let subset = 0;
    let previous = baseline;
    for (const index of order) {
      const name = fields[index];
      if (row[name] === reference[name]) continue;
      current[name] = row[name];
      subset |= 1 << index;
      if (!cache.has(subset)) cache.set(subset, predict(forest, current));
      const next = cache.get(subset);
      deltas[index] += next - previous;
      previous = next;
    }
  }
  const contributions = fields.map((feature, i) => ({
    feature, contribution: deltas[i] / orders.length
  }));
  contributions.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  return {...result, baseline, contributions};
}
