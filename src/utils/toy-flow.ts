// Toy 1D generative flow behind the GTP flow map demo.
// Data: two narrow modes. Path: x_t = (1 - t) a + t z, so t = 1 is noise and t = 0 is an action.
// The velocity E[z - a | x_t] has a closed form, so the trajectories below are computed, not drawn by hand.
export interface Point {
  t: number;
  x: number;
}

export const MODES = [-1.2, 1.2];
export const MODE_SD = 0.12;
export const STEP_CHOICES = [1, 2, 5, 20];
export const DEFAULT_STEPS = 2;
export const STARTS = [-1.7, -0.9, -0.3, 0.35, 1.0, 1.8];

// Every step choice divides GRID, so flow map jumps land exactly on stored trajectory points.
const GRID = 400;

export const velocity = (x: number, t: number) => {
  const variance = ((1 - t) * MODE_SD) ** 2 + t * t;
  const logits = MODES.map((m) => -((x - (1 - t) * m) ** 2) / (2 * variance));
  const top = Math.max(...logits);
  let total = 0;
  let sum = 0;
  MODES.forEach((m, k) => {
    const weight = Math.exp(logits[k] - top);
    const d = x - (1 - t) * m;
    const noise = (t * d) / variance;
    const action = m + ((1 - t) * MODE_SD ** 2 * d) / variance;
    total += weight;
    sum += weight * (noise - action);
  });
  return sum / total;
};

/** Exact trajectory from noise (t = 1) to action (t = 0), integrated with RK4 on a fine grid. */
export const trajectory = (z: number): Point[] => {
  const h = -1 / GRID;
  const points: Point[] = [{ t: 1, x: z }];
  let x = z;
  for (let i = 0; i < GRID; i += 1) {
    const t = 1 - i / GRID;
    const k1 = velocity(x, t);
    const k2 = velocity(x + (h / 2) * k1, t + h / 2);
    const k3 = velocity(x + (h / 2) * k2, t + h / 2);
    const k4 = velocity(x + h * k3, t + h);
    x += (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
    points.push({ t: 1 - (i + 1) / GRID, x });
  }
  return points;
};

/** K Euler steps: each call returns the local slope. */
export const solverPoints = (z: number, steps: number): Point[] => {
  const points: Point[] = [{ t: 1, x: z }];
  let x = z;
  for (let i = 0; i < steps; i += 1) {
    x -= velocity(x, 1 - i / steps) / steps;
    points.push({ t: 1 - (i + 1) / steps, x });
  }
  return points;
};

/** K flow map jumps: each call returns a point further along the same exact trajectory. */
export const flowMapPoints = (exact: Point[], steps: number): Point[] =>
  Array.from({ length: steps + 1 }, (_, i) => exact[(i * GRID) / steps]);

// ---- Drawing helpers, shared by the static markup and the animation ----
export const VIEW = { width: 420, height: 252, left: 46, right: 40, top: 12, bottom: 30, range: 2.25 };

export const px = (t: number) => VIEW.left + t * (VIEW.width - VIEW.left - VIEW.right);
export const py = (x: number) =>
  VIEW.top + ((VIEW.range - x) / (2 * VIEW.range)) * (VIEW.height - VIEW.top - VIEW.bottom);

const f = (v: number) => v.toFixed(1);

export const polyline = (points: Point[], every = 1) =>
  points
    .filter((_, i) => i % every === 0)
    .map((p, i) => `${i ? 'L' : 'M'}${f(px(p.t))} ${f(py(p.x))}`)
    .join('');

/** Sign the bow so that arcs bend away from the middle of the plot. */
export const outward = (points: Point[], bow: number) => (points[0].x > 0 ? -bow : bow);

export interface Drawing {
  line: string;
  dots: string;
  head: { x: number; y: number };
}

/**
 * The first `progress` calls of a sampling path (2.4 = two calls done, 40% into the third).
 * `bow` bends each segment into an arc: jumps are arcs, solver steps are straight.
 */
export const drawPath = (points: Point[], progress: number, bow = 0): Drawing => {
  let head = { x: px(points[0].t), y: py(points[0].x) };
  let line = `M${f(head.x)} ${f(head.y)}`;
  let dots = `${line}h0`;
  for (let i = 0; i < points.length - 1 && progress > i; i += 1) {
    const u = Math.min(1, progress - i);
    const a = { x: px(points[i].t), y: py(points[i].x) };
    const b = { x: px(points[i + 1].t), y: py(points[i + 1].x) };
    // Quadratic arc through a control point offset at a right angle, cut at u (de Casteljau).
    const c = { x: (a.x + b.x) / 2 + (b.y - a.y) * bow, y: (a.y + b.y) / 2 - (b.x - a.x) * bow };
    const c1 = { x: a.x + (c.x - a.x) * u, y: a.y + (c.y - a.y) * u };
    const c2 = { x: c.x + (b.x - c.x) * u, y: c.y + (b.y - c.y) * u };
    head = { x: c1.x + (c2.x - c1.x) * u, y: c1.y + (c2.y - c1.y) * u };
    line += `Q${f(c1.x)} ${f(c1.y)} ${f(head.x)} ${f(head.y)}`;
    if (u === 1) dots += `M${f(b.x)} ${f(b.y)}h0`;
  }
  return { line, dots, head };
};
