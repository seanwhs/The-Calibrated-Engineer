import './style.css';
import { N, uniform, pingChance, update } from './bayes.js';

const $ = (id) => document.getElementById(id);
const canvas = $('bay'), ctx = canvas.getContext('2d');
let belief, treasure, pings, over, digging = false, cursor = 27, tops = [];

function setMode(value) {
  digging = value;
  $('mode').setAttribute('aria-pressed', value);
  $('mode').textContent = value ? 'Switch to sonar' : 'Switch to digging';
}
function reset() {
  belief = uniform();
  treasure = Math.floor(Math.random() * N * N);
  pings = 0; over = false; setMode(false);
  $('status').textContent = 'Every square is equally likely. Click one to send sonar.';
  draw();
}
function act(cell, dig) {
  if (over) return;
  cursor = cell;
  const where = `${'ABCDEFGH'[cell % N]}${Math.floor(cell / N) + 1}`;
  const pct = (p) => `${(p * 100).toFixed(1)}%`;
  if (dig) {
    over = true;
    $('status').textContent = (cell === treasure ? `Found it at ${where}.` : `Nothing at ${where}. The treasure is marked in orange.`)
      + ` You dug with ${pct(belief[cell])} belief after ${pings} pings.`;
  } else {
    const pinged = Math.random() < pingChance(cell, treasure);
    belief = update(belief, cell, pinged);
    pings++;
    $('status').textContent = `${where}: ${pinged ? 'ping' : 'silence'}. That square is now ${pct(belief[cell])}. Your strongest square is ${pct(Math.max(...belief))}.`;
  }
  draw();
}
function shape(points, fill) {
  const path = new Path2D();
  points.forEach(([x, y], i) => (i ? path.lineTo(x, y) : path.moveTo(x, y)));
  path.closePath();
  ctx.fillStyle = fill; ctx.fill(path); ctx.stroke(path);
  return path;
}
function draw() {
  const w = canvas.clientWidth, h = canvas.clientHeight, r = window.devicePixelRatio || 1;
  canvas.width = w * r; canvas.height = h * r;
  ctx.setTransform(r, 0, 0, r, 0, 0);
  const a = $('turn').value * Math.PI / 180, size = w / 12, max = Math.max(...belief);
  const project = (x, y, z) => [
    w / 2 + (x * Math.cos(a) - y * Math.sin(a)) * size,
    h * 0.6 + (x * Math.sin(a) + y * Math.cos(a)) * size * 0.55 - z,
  ];
  const depth = (i) => (i % N - 3.5) * Math.sin(a) + (Math.floor(i / N) - 3.5) * Math.cos(a);
  tops = [];
  ctx.strokeStyle = '#12304a';
  [...belief.keys()].sort((i, j) => depth(i) - depth(j)).forEach((i) => {
    const x = i % N - 4, y = Math.floor(i / N) - 4;
    const z = 3 + (belief[i] / max) * h * 0.24 * Math.min(1, 0.15 + max * 3);
    const corners = [[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1]];
    corners.forEach(([px, py], k) => {
      const [qx, qy] = corners[(k + 1) % 4];
      shape([project(px, py, 0), project(qx, qy, 0), project(qx, qy, z), project(px, py, z)], k % 2 ? '#3f7f8c' : '#2c6270');
    });
    const colour = over && i === treasure ? '#e4572e' : `hsl(186 40% ${88 - 45 * belief[i] / max}%)`;
    ctx.lineWidth = i === cursor ? 3 : 1;
    tops.push([i, shape(corners.map(([px, py]) => project(px, py, z)), colour)]);
    ctx.lineWidth = 1;
  });
}
canvas.addEventListener('click', (e) => {
  const r = window.devicePixelRatio || 1;
  const hit = [...tops].reverse().find(([, path]) => ctx.isPointInPath(path, e.offsetX * r, e.offsetY * r));
  if (hit) act(hit[0], digging);
});
canvas.addEventListener('keydown', (e) => {
  const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -N, ArrowDown: N }[e.key];
  if (step) {
    cursor = (cursor + step + N * N) % (N * N);
    $('status').textContent = `${'ABCDEFGH'[cursor % N]}${Math.floor(cursor / N) + 1}: ${(belief[cursor] * 100).toFixed(1)}%`;
    draw();
  } else if (e.key === 'Enter') act(cursor, false);
  else if (e.key.toLowerCase() === 'd') act(cursor, true);
  else return;
  e.preventDefault();
});
$('mode').onclick = () => setMode(!digging);
$('new').onclick = reset;
$('turn').oninput = draw;
window.addEventListener('resize', draw);
reset();
