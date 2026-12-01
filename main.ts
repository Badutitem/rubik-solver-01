// Rubik's Cube solver v1 for make.fun rubiks-cube-solver-01-run-20261129.
// Strategy: kit two-phase (cubejs/Kociemba, MIT, see NOTICE) in 48 views
// (24 whole-cube rotations x original/inverse), first-solution per view,
// then deep search (shortest within node budget) on the best 6 views.
// Deterministic: node-count budgets only, no wall clock, no randomness.
// No practice data is embedded anywhere: every cube is solved from its
// own facelet string, so it generalises to the unseen final set.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Cube, FACES, moveName } from './cube.mjs';
import { initTables, solve } from './twophase.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---- whole-cube rotations (3D sticker coordinates) ----
const FACE_NORMAL: Record<string, number[]> = {
  U: [0, 1, 0], R: [1, 0, 0], F: [0, 0, 1], D: [0, -1, 0], L: [-1, 0, 0], B: [0, 0, -1],
};
const POS: number[][] = [];
const NOR: number[][] = [];
for (let f = 0; f < 6; f++) {
  const face = FACES[f];
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
    let p: number[];
    let n: number[];
    if (face === 'U') { p = [c - 1, 1, r - 1]; n = [0, 1, 0]; }
    else if (face === 'D') { p = [c - 1, -1, 1 - r]; n = [0, -1, 0]; }
    else if (face === 'R') { p = [1, 1 - r, 1 - c]; n = [1, 0, 0]; }
    else if (face === 'L') { p = [-1, 1 - r, c - 1]; n = [-1, 0, 0]; }
    else if (face === 'F') { p = [c - 1, 1 - r, 1]; n = [0, 0, 1]; }
    else { p = [1 - c, 1 - r, -1]; n = [0, 0, -1]; }
    POS.push(p); NOR.push(n);
  }
}
const keyOf = (p: number[], n: number[]) => p.join(',') + '|' + n.join(',');
const IDX_BY_KEY = new Map<string, number>();
POS.forEach((p, i) => IDX_BY_KEY.set(keyOf(p, NOR[i]), i));
const NORMAL_TO_FACE = new Map<string, string>();
for (const [k, v] of Object.entries(FACE_NORMAL)) NORMAL_TO_FACE.set(v.join(','), k);

type Mat = number[][];
const rotVec = (R: Mat, v: number[]) => [
  R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
  R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
  R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
];
const ROTS: Mat[] = [];
for (const perm of [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]) {
  for (const s0 of [-1, 1]) for (const s1 of [-1, 1]) for (const s2 of [-1, 1]) {
    const R: Mat = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    R[0][perm[0]] = s0; R[1][perm[1]] = s1; R[2][perm[2]] = s2;
    const det = R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1])
      - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
      + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]);
    if (det === 1) ROTS.push(R);
  }
}
function rotateString(s: string, R: Mat): string {
  const out = new Array<string>(54);
  const lm: Record<string, string> = {};
  for (const face of FACES) lm[face] = NORMAL_TO_FACE.get(rotVec(R, FACE_NORMAL[face]).join(','))!;
  for (let i = 0; i < 54; i++) {
    const dest = IDX_BY_KEY.get(keyOf(rotVec(R, POS[i]), rotVec(R, NOR[i])))!;
    out[dest] = lm[s[i]];
  }
  return out.join('');
}
function invLetterMap(R: Mat): Record<string, string> {
  const m: Record<string, string> = {};
  for (const face of FACES) m[NORMAL_TO_FACE.get(rotVec(R, FACE_NORMAL[face]).join(','))!] = face;
  return m;
}
function invCube(c: Cube): Cube {
  const inv = new Cube();
  for (let i = 0; i < 8; i++) { inv.cp[c.cp[i]] = i; inv.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { inv.ep[c.ep[i]] = i; inv.eo[c.ep[i]] = (2 - c.eo[i]) % 2; }
  return inv;
}
function invertMoves(moves: number[]): number[] {
  return moves.slice().reverse().map((m) => FACES.indexOf(FACES[(m / 3) | 0]) * 3 + (m % 3 === 0 ? 2 : m % 3 === 2 ? 0 : 1));
}
function mapMovesBack(moves: number[], R: Mat, isInv: boolean): number[] {
  const inv = invLetterMap(R);
  let mapped = moves.map((m) => FACES.indexOf(inv[FACES[(m / 3) | 0]]) * 3 + (m % 3));
  if (isInv) mapped = invertMoves(mapped);
  return mapped;
}

// ---- search ----
const DEEP_NODES = 4000000; // per deep call
const GLOBAL_NODE_CAP = 300000000; // total solve nodes across the set
let spentNodes = 0;
function countedSolve(cube: Cube, opts: { maxLength?: number; nodes?: number; first?: boolean }) {
  const r = solve(cube, opts);
  spentNodes += r.nodes;
  return r;
}

initTables();
for (const id of readdirSync(I).sort()) {
  const facelets = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const cube = Cube.fromFacelets(facelets);
  let best: number[] | null = null;
  if (cube !== null) {
    const inv = invCube(cube);
    type View = { len: number; moves: number[]; rot: number; isInv: boolean };
    const views: View[] = [];
    // Phase A: 24 rotations, original cube only (inverse views cost the same
    // again and rarely win on first:true; they are tried in the deep phase).
    for (let vi = 0; vi < 24; vi++) {
      if (spentNodes > GLOBAL_NODE_CAP) break;
      const rc = Cube.fromFacelets(rotateString(cube.toFacelets(), ROTS[vi]));
      if (rc === null) continue;
      const r = countedSolve(rc, { maxLength: 22, first: true });
      if (!r.moves) continue;
      const mapped = mapMovesBack(r.moves, ROTS[vi], false);
      const test = cube.clone(); test.apply(mapped);
      if (!test.isSolved()) continue;
      views.push({ len: mapped.length, moves: mapped, rot: vi, isInv: false });
    }
    views.sort((a, b) => a.len - b.len || a.rot - b.rot || (a.isInv ? 1 : 0) - (b.isInv ? 1 : 0));
    if (views.length === 0) {
      // Safety fallback (ignores the node cap): a plain first solution always exists.
      const r = solve(cube, { maxLength: 22, first: true });
      if (r.moves) views.push({ len: r.moves.length, moves: r.moves, rot: 0, isInv: false });
    }
    if (views.length > 0) {
      best = views[0].moves;
      // Deep: top 3 rotations, both original and inverse (6 calls), try to
      // beat current best; at most one extra round, on a view that improved.
      if (best.length > 16) {
        const topRots = views.slice(0, 3).map((v) => v.rot);
        let extraRoundUsed = false;
        for (const rot of topRots) {
          for (const isInv of [false, true]) {
            if (best.length <= 16 || spentNodes > GLOBAL_NODE_CAP) break;
            const src = isInv ? inv : cube;
            const rc = Cube.fromFacelets(rotateString(src.toFacelets(), ROTS[rot]));
            if (rc === null) continue;
            const r = countedSolve(rc, { maxLength: best.length - 1, nodes: DEEP_NODES });
            if (!r.moves) continue;
            const mapped = mapMovesBack(r.moves, ROTS[rot], isInv);
            const test = cube.clone(); test.apply(mapped);
            if (test.isSolved() && mapped.length < best.length) {
              best = mapped;
              if (!extraRoundUsed && best.length > 16 && spentNodes <= GLOBAL_NODE_CAP) {
                extraRoundUsed = true;
                const r2 = countedSolve(rc, { maxLength: best.length - 1, nodes: DEEP_NODES });
                if (r2.moves) {
                  const m2 = mapMovesBack(r2.moves, ROTS[rot], isInv);
                  const t2 = cube.clone(); t2.apply(m2);
                  if (t2.isSolved() && m2.length < best.length) best = m2;
                }
              }
            }
          }
        }
      }
    }
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), (best ?? []).map(moveName).join(' ') + '\n');
}
