export const N = 8;
export const uniform = () => Array(N * N).fill(1 / (N * N));
// Chance of a ping when the sonar is at cell i and the treasure is at cell t.
export function pingChance(i, t) {
  const d2 = (i % N - t % N) ** 2 + (Math.floor(i / N) - Math.floor(t / N)) ** 2;
  return 0.05 + 0.9 * Math.exp(-d2 / 6);
}
export function update(belief, cell, pinged) {
  const post = belief.map((p, t) => p * (pinged ? pingChance(cell, t) : 1 - pingChance(cell, t)));
  const total = post.reduce((a, b) => a + b, 0);
  return post.map((p) => p / total);
}
