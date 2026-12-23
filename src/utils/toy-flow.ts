// Toy 1D generative flow behind the GTP flow map demo.
// Data: two narrow modes. Path: x_t = (1 - t) a + t z, so t = 1 is noise and t = 0 is an action.
// Density and velocity E[z - a | x_t] have closed forms, so everything drawn is computed, not sketched.
export interface Point {
  t: number;
  x: number;
}

export const MODES = [-1.2, 1.2];
export const MODE_SD = 0.14;
export const RANGE = 2.35; // visible x in [-RANGE, RANGE]
export const STEP_CHOICES = [1, 2, 5, 20];
export const DEFAULT_STEPS = 2;

// Every step choice divides GRID, so flow map jumps land exactly on stored trajectory points.
const GRID = 400;

const variance = (t: number) => ((1 - t) * MODE_SD) ** 2 + t * t;

/** Marginal density of x_t, up to a constant that depends only on t. */
export const density = (x: number, t: number) =>
  MODES.reduce((sum, m) => sum + Math.exp(-((x - (1 - t) * m) ** 2) / (2 * variance(t))), 0);

export const velocity = (x: number, t: number) => {
  const v = variance(t);
  const logits = MODES.map((m) => -((x - (1 - t) * m) ** 2) / (2 * v));
  const top = Math.max(...logits);
  let total = 0;
  let sum = 0;
  MODES.forEach((m, k) => {
    const weight = Math.exp(logits[k] - top);
    const d = x - (1 - t) * m;
    total += weight;
    sum += weight * ((t * d) / v - (m + ((1 - t) * MODE_SD ** 2 * d) / v));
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
export interface Scale {
  width: number;
  height: number;
  x0: number; // action edge (t = 0)
  x1: number; // noise edge (t = 1)
  x: (t: number) => number;
  y: (v: number) => number;
  value: (y: number) => number;
}

export const makeScale = (width: number, height: number): Scale => {
  const x0 = width < 520 ? 34 : 46;
  const x1 = width - (width < 520 ? 26 : 34);
  return {
    width,
    height,
    x0,
    x1,
    x: (t) => x0 + t * (x1 - x0),
    y: (v) => ((RANGE - v) / (2 * RANGE)) * height,
    value: (y) => RANGE - (y / height) * 2 * RANGE,
  };
};

const f = (v: number) => v.toFixed(1);

export const polyline = (points: Point[], scale: Scale, every = 4) =>
  points
    .filter((_, i) => i % every === 0)
    .map((p, i) => `${i ? 'L' : 'M'}${f(scale.x(p.t))} ${f(scale.y(p.x))}`)
    .join('');

export interface Drawing {
  line: string;
  dots: string;
  head: { x: number; y: number };
}

/**
 * The first `progress` calls of a sampling path (2.4 = two calls done, 40% into the third).
 * `bow` bends each segment into an arc away from the middle: jumps are arcs, solver steps are straight.
 */
export const drawPath = (points: Point[], progress: number, scale: Scale, bow = 0): Drawing => {
  const side = points[0].x > 0 ? -bow : bow;
  let head = { x: scale.x(points[0].t), y: scale.y(points[0].x) };
  let line = `M${f(head.x)} ${f(head.y)}`;
  let dots = '';
  for (let i = 0; i < points.length - 1 && progress > i; i += 1) {
    const u = Math.min(1, progress - i);
    const a = { x: scale.x(points[i].t), y: scale.y(points[i].x) };
    const b = { x: scale.x(points[i + 1].t), y: scale.y(points[i + 1].x) };
    // Quadratic arc through a control point offset at a right angle, cut at u (de Casteljau).
    const c = { x: (a.x + b.x) / 2 + (b.y - a.y) * side, y: (a.y + b.y) / 2 - (b.x - a.x) * side };
    const c1 = { x: a.x + (c.x - a.x) * u, y: a.y + (c.y - a.y) * u };
    const c2 = { x: c.x + (b.x - c.x) * u, y: c.y + (b.y - c.y) * u };
    head = { x: c1.x + (c2.x - c1.x) * u, y: c1.y + (c2.y - c1.y) * u };
    line += `Q${f(c1.x)} ${f(c1.y)} ${f(head.x)} ${f(head.y)}`;
    if (u === 1 && i < points.length - 2) dots += `M${f(b.x)} ${f(b.y)}h0`;
  }
  return { line, dots, head };
};
