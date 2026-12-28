// Friction on every 20 cm road cell for a given weather. Same physics as pghsim/wet.py:
// Gallaway et al. (1971) water depth on the real grade and cross slope, inverse-S friction drop
// (Beautru et al. 2012), smooth paint holding a deeper film, ice on the bridge deck or in shade.
export const KINDS = ['asphalt', 'lane_paint', 'crosswalk_paint', 'off_road'];
const SURF = {
  asphalt: { dry: 0.85, wet0: 0.55, flood: 0.35, mtd: 0.6 },
  lane_paint: { dry: 0.80, wet0: 0.50, flood: 0.30, mtd: 0.15 },
  crosswalk_paint: { dry: 0.80, wet0: 0.50, flood: 0.30, mtd: 0.15 },
  off_road: { dry: 0.85, wet0: 0.55, flood: 0.35, mtd: 0.6 },
};
const IN = 25.4, FT = 0.3048, H0 = 0.3, ALPHA = 2.0, CROWN = 4.45;

export function gallaway(rain, mtd, len, slope) {
  if (rain <= 0) return 0;
  const T = mtd / IN, L = Math.max(len, 0.1) / FT, I = rain / IN, S = Math.max(slope, 1e-3);
  const d = 3.38e-3 * T ** 0.11 * L ** 0.43 * I ** 0.59 * S ** -0.42 - T;
  return Math.max(d, 0) * IN;
}

export function decode(r) {
  const b = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
  return { h: r.h, w: r.w, res: r.res, kind: new Int8Array(b(r.kind)), grade: new Int16Array(b(r.grade)),
           cross: new Int16Array(b(r.cross)), bridge: new Uint8Array(b(r.bridge)), shade: new Uint8Array(b(r.shade)) };
}

// w: {rain, mtdAsphalt, mtdPaint, ice: 'none'|'bridge'|'bridge_and_shade'|'all', muIce}
export function frictionMap(R, w) {
  const n = R.h * R.w, mu = new Float32Array(n), depth = new Float32Array(n);
  const mtd = { asphalt: w.mtdAsphalt, off_road: w.mtdAsphalt, lane_paint: w.mtdPaint, crosswalk_paint: w.mtdPaint };
  for (let i = 0; i < n; i++) {
    const k = KINDS[R.kind[i]], s = SURF[k];
    const iced = w.ice === 'all' || (w.ice !== 'none' && (R.bridge[i] || (w.ice === 'bridge_and_shade' && R.shade[i])));
    if (iced) { mu[i] = w.muIce; continue; }
    if (w.rain <= 0) { mu[i] = s.dry; continue; }
    const sx = Math.max(Math.abs(R.cross[i] / 1e4), 2e-3), g = R.grade[i] / 1e4;
    const sr = Math.hypot(sx, g), lf = Math.min(CROWN * Math.sqrt(1 + (g / sx) ** 2), 60);
    const d = gallaway(w.rain, mtd[k], lf, sr);
    depth[i] = d;
    mu[i] = s.flood + (s.wet0 - s.flood) * Math.exp(-((d / H0) ** ALPHA));
  }
  return { mu, depth };
}
