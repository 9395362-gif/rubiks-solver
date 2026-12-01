// Two-phase NISS (Normal-Inverse Scramble Search) Kociemba Rubik's Cube solver
// in erasable TypeScript for Node 22+. Written from scratch, zero dependencies:
//  - Cubie model + 120-degree axis rotations for 6-orientation search (3 axes x normal/inverse)
//  - Cyclic NISS two-phase search: A * C_ori * B * P2 = I (solution = B + P2 + A),
//    allowing the Phase-2 (G1) block to appear at any cyclic offset in the solution
//  - 16-fold D4h symmetry reduction for compact deep pruning tables + L2 small-depth hash tables:
//      * Phase 1: flipSliceSym (64,430) x twist (2,187), 2-bit (35.2 MB), exact 0..9 (lb >= 10)
//      * Phase 2: cpSym (2,768) x udep (40,320), 2-bit (27.9 MB), exact 0..10 (lb >= 11)
//      * Corners: cpSym (2,768) x twist (2,187), 4-bit (3.0 MB), exact 0..11
//      * Exact L2-resident pairwise tables (twist*slice, flip*slice, cp*sp, udep*sp)
//  - Multi-stage deterministic global work-budget scheduler (never uses clock or randomness)
//  - Full internal solution verification and guaranteed fallback.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// 1. Cube geometry, facelet mapping, and cubie operations
// ---------------------------------------------------------------------------

const FACES = 'URFDLB';
const POWER_SUFFIX = ['', '2', "'"];

const fIdx = (face: number, pos1: number): number => face * 9 + (pos1 - 1);

const CORNER_FACELETS: readonly (readonly [number, number, number])[] = [
  [fIdx(0, 9), fIdx(1, 1), fIdx(2, 3)],
  [fIdx(0, 7), fIdx(2, 1), fIdx(4, 3)],
  [fIdx(0, 1), fIdx(4, 1), fIdx(5, 3)],
  [fIdx(0, 3), fIdx(5, 1), fIdx(1, 3)],
  [fIdx(3, 3), fIdx(2, 9), fIdx(1, 7)],
  [fIdx(3, 1), fIdx(4, 9), fIdx(2, 7)],
  [fIdx(3, 7), fIdx(5, 9), fIdx(4, 7)],
  [fIdx(3, 9), fIdx(1, 9), fIdx(5, 7)],
];

const EDGE_FACELETS: readonly (readonly [number, number])[] = [
  [fIdx(0, 6), fIdx(1, 2)],
  [fIdx(0, 8), fIdx(2, 2)],
  [fIdx(0, 4), fIdx(4, 2)],
  [fIdx(0, 2), fIdx(5, 2)],
  [fIdx(3, 6), fIdx(1, 8)],
  [fIdx(3, 2), fIdx(2, 8)],
  [fIdx(3, 4), fIdx(4, 8)],
  [fIdx(3, 8), fIdx(5, 8)],
  [fIdx(2, 6), fIdx(1, 4)],
  [fIdx(2, 4), fIdx(4, 6)],
  [fIdx(5, 6), fIdx(4, 4)],
  [fIdx(5, 4), fIdx(1, 6)],
];

const CORNER_COLORS: readonly (readonly [number, number, number])[] = [
  [0, 1, 2], [0, 2, 4], [0, 4, 5], [0, 5, 1],
  [3, 2, 1], [3, 4, 2], [3, 5, 4], [3, 1, 5],
];

const EDGE_COLORS: readonly (readonly [number, number])[] = [
  [0, 1], [0, 2], [0, 4], [0, 5],
  [3, 1], [3, 2], [3, 4], [3, 5],
  [2, 1], [2, 4], [5, 4], [5, 1],
];

interface Cubie {
  cp: Uint8Array;
  co: Uint8Array;
  ep: Uint8Array;
  eo: Uint8Array;
}

function createSolvedCubie(): Cubie {
  return {
    cp: new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7]),
    co: new Uint8Array(8),
    ep: new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
    eo: new Uint8Array(12),
  };
}

function cloneCubie(c: Cubie): Cubie {
  return {
    cp: c.cp.slice(),
    co: c.co.slice(),
    ep: c.ep.slice(),
    eo: c.eo.slice(),
  };
}

function mulCubie(a: Cubie, b: Cubie): Cubie {
  const cp = new Uint8Array(8);
  const co = new Uint8Array(8);
  for (let i = 0; i < 8; i++) {
    const src = b.cp[i];
    cp[i] = a.cp[src];
    co[i] = (a.co[src] + b.co[i]) % 3;
  }
  const ep = new Uint8Array(12);
  const eo = new Uint8Array(12);
  for (let i = 0; i < 12; i++) {
    const src = b.ep[i];
    ep[i] = a.ep[src];
    eo[i] = (a.eo[src] + b.eo[i]) & 1;
  }
  return { cp, co, ep, eo };
}

function invertCubie(c: Cubie): Cubie {
  const cp = new Uint8Array(8);
  const co = new Uint8Array(8);
  for (let i = 0; i < 8; i++) {
    const p = c.cp[i];
    cp[p] = i;
    co[p] = (3 - c.co[i]) % 3;
  }
  const ep = new Uint8Array(12);
  const eo = new Uint8Array(12);
  for (let i = 0; i < 12; i++) {
    const p = c.ep[i];
    ep[p] = i;
    eo[p] = c.eo[i];
  }
  return { cp, co, ep, eo };
}

function isSolvedCubie(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

const BASIC_TURNS: readonly Cubie[] = [
  { // U
    cp: new Uint8Array([3, 0, 1, 2, 4, 5, 6, 7]),
    co: new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0]),
    ep: new Uint8Array([3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]),
    eo: new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
  },
  { // R
    cp: new Uint8Array([4, 1, 2, 0, 7, 5, 6, 3]),
    co: new Uint8Array([2, 0, 0, 1, 1, 0, 0, 2]),
    ep: new Uint8Array([8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0]),
    eo: new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
  },
  { // F
    cp: new Uint8Array([1, 5, 2, 3, 0, 4, 6, 7]),
    co: new Uint8Array([1, 2, 0, 0, 2, 1, 0, 0]),
    ep: new Uint8Array([0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11]),
    eo: new Uint8Array([0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0]),
  },
  { // D
    cp: new Uint8Array([0, 1, 2, 3, 5, 6, 7, 4]),
    co: new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0]),
    ep: new Uint8Array([0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11]),
    eo: new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
  },
  { // L
    cp: new Uint8Array([0, 2, 6, 3, 4, 1, 5, 7]),
    co: new Uint8Array([0, 1, 2, 0, 0, 2, 1, 0]),
    ep: new Uint8Array([0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11]),
    eo: new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
  },
  { // B
    cp: new Uint8Array([0, 1, 3, 7, 4, 5, 2, 6]),
    co: new Uint8Array([0, 0, 1, 2, 0, 0, 2, 1]),
    ep: new Uint8Array([0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7]),
    eo: new Uint8Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1]),
  },
];

const ALL_MOVES: Cubie[] = [];
for (let f = 0; f < 6; f++) {
  const m1 = BASIC_TURNS[f];
  const m2 = mulCubie(m1, m1);
  const m3 = mulCubie(m2, m1);
  ALL_MOVES.push(m1, m2, m3);
}

const INV_MOVE = new Uint8Array(18);
for (let m = 0; m < 18; m++) INV_MOVE[m] = ((m / 3) | 0) * 3 + (2 - (m % 3));

const P2_MOVES = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const P2_FACE = new Uint8Array(P2_MOVES.map((m) => (m / 3) | 0));
const NON_G1_MOVES = [3, 5, 6, 8, 12, 14, 15, 17];
const ADD3 = new Uint8Array([0, 1, 2, 0, 1, 2]);

// Flat move tables for zero-allocation left-multiplication m * S
const MV_CP = new Uint8Array(18 * 8);
const MV_CO = new Uint8Array(18 * 8);
const MV_EP = new Uint8Array(18 * 12);
const MV_EO = new Uint8Array(18 * 12);
for (let m = 0; m < 18; m++) {
  MV_CP.set(ALL_MOVES[m].cp, m * 8);
  MV_CO.set(ALL_MOVES[m].co, m * 8);
  MV_EP.set(ALL_MOVES[m].ep, m * 12);
  MV_EO.set(ALL_MOVES[m].eo, m * 12);
}

function applyMoves(c: Cubie, moves: number[]): Cubie {
  let cur = cloneCubie(c);
  for (const m of moves) cur = mulCubie(cur, ALL_MOVES[m]);
  return cur;
}

function formatMoves(moves: number[]): string {
  return moves.map((m) => FACES[(m / 3) | 0] + POWER_SUFFIX[m % 3]).join(' ');
}

function parseFacelets(str: string): Cubie {
  const s = str.trim();
  const cols = new Uint8Array(54);
  for (let i = 0; i < 54; i++) {
    const idx = FACES.indexOf(s[i]);
    if (idx < 0) throw new Error('Invalid facelet character');
    cols[i] = idx;
  }
  const c = createSolvedCubie();
  for (let i = 0; i < 8; i++) {
    const f = CORNER_FACELETS[i];
    let ori = 0;
    while (ori < 3 && cols[f[ori]] !== 0 && cols[f[ori]] !== 3) ori++;
    const c0 = cols[f[ori]];
    const c1 = cols[f[(ori + 1) % 3]];
    const c2 = cols[f[(ori + 2) % 3]];
    let piece = -1;
    for (let j = 0; j < 8; j++) {
      const cc = CORNER_COLORS[j];
      if (cc[0] === c0 && cc[1] === c1 && cc[2] === c2) {
        piece = j;
        break;
      }
    }
    if (piece < 0) throw new Error('Invalid corner');
    c.cp[i] = piece;
    c.co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const f = EDGE_FACELETS[i];
    const c0 = cols[f[0]];
    const c1 = cols[f[1]];
    let piece = -1;
    let ori = 0;
    for (let j = 0; j < 12; j++) {
      const ec = EDGE_COLORS[j];
      if (ec[0] === c0 && ec[1] === c1) {
        piece = j;
        ori = 0;
        break;
      }
      if (ec[0] === c1 && ec[1] === c0) {
        piece = j;
        ori = 1;
        break;
      }
    }
    if (piece < 0) throw new Error('Invalid edge');
    c.ep[i] = piece;
    c.eo[i] = ori;
  }
  return c;
}

function toFacelets(c: Cubie): string {
  const out = new Array<string>(54);
  for (let f = 0; f < 6; f++) out[f * 9 + 4] = FACES[f];
  for (let i = 0; i < 8; i++) {
    const f = CORNER_FACELETS[i];
    const cc = CORNER_COLORS[c.cp[i]];
    const ori = c.co[i];
    for (let k = 0; k < 3; k++) out[f[(k + ori) % 3]] = FACES[cc[k]];
  }
  for (let i = 0; i < 12; i++) {
    const f = EDGE_FACELETS[i];
    const ec = EDGE_COLORS[c.ep[i]];
    const ori = c.eo[i];
    for (let k = 0; k < 2; k++) out[f[(k + ori) % 2]] = FACES[ec[k]];
  }
  return out.join('');
}

// ---------------------------------------------------------------------------
// 2. 120-degree axis rotation (U->R->F->U, D->L->B->D) via 3D sticker coords
// ---------------------------------------------------------------------------

const AXIS_ROT_FACE = [1, 2, 0, 4, 5, 3];
const AXIS_UNROT_FACE = [2, 0, 1, 5, 3, 4];

const MOVE_ROT1 = new Uint8Array(18);
const MOVE_ROT2 = new Uint8Array(18);
for (let m = 0; m < 18; m++) {
  const f = (m / 3) | 0;
  const p = m % 3;
  MOVE_ROT1[m] = AXIS_ROT_FACE[f] * 3 + p;
  MOVE_ROT2[m] = AXIS_UNROT_FACE[f] * 3 + p;
}

function buildStickerRotationMap(): Uint8Array {
  const key = (x: number, y: number, z: number, nx: number, ny: number, nz: number): string =>
    `${x},${y},${z}|${nx},${ny},${nz}`;
  const coords: [number, number, number, number, number, number][] = new Array(54);
  const lookup = new Map<string, number>();

  for (let r = 0; r < 3; r++) {
    for (let col = 0; col < 3; col++) {
      const idx = r * 3 + col;
      coords[0 * 9 + idx] = [col - 1, 1, r - 1, 0, 1, 0];
      coords[1 * 9 + idx] = [1, 1 - r, 1 - col, 1, 0, 0];
      coords[2 * 9 + idx] = [col - 1, 1 - r, 1, 0, 0, 1];
      coords[3 * 9 + idx] = [col - 1, -1, 1 - r, 0, -1, 0];
      coords[4 * 9 + idx] = [-1, 1 - r, col - 1, -1, 0, 0];
      coords[5 * 9 + idx] = [1 - col, 1 - r, -1, 0, 0, -1];
    }
  }
  for (let i = 0; i < 54; i++) {
    const [x, y, z, nx, ny, nz] = coords[i];
    lookup.set(key(x, y, z, nx, ny, nz), i);
  }
  const map = new Uint8Array(54);
  for (let i = 0; i < 54; i++) {
    const [x, y, z, nx, ny, nz] = coords[i];
    const dst = lookup.get(key(y, z, x, ny, nz, nx));
    if (dst === undefined) throw new Error('Rotation map build failed');
    map[i] = dst;
  }
  return map;
}

const STICKER_ROT = buildStickerRotationMap();

function rotateCubeAxis(c: Cubie): Cubie {
  const s = toFacelets(c);
  const out = new Array<string>(54);
  for (let i = 0; i < 54; i++) {
    const colorIdx = FACES.indexOf(s[i]);
    out[STICKER_ROT[i]] = FACES[AXIS_ROT_FACE[colorIdx]];
  }
  return parseFacelets(out.join(''));
}

// ---------------------------------------------------------------------------
// 3. 16-fold D4h Symmetry Group (preserving UD axis & UD-slice)
// ---------------------------------------------------------------------------

const SYM_U4: Cubie = {
  cp: new Uint8Array([3, 0, 1, 2, 7, 4, 5, 6]),
  co: new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0]),
  ep: new Uint8Array([3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10]),
  eo: new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]),
};

const SYM_F2: Cubie = {
  cp: new Uint8Array([5, 4, 7, 6, 1, 0, 3, 2]),
  co: new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0]),
  ep: new Uint8Array([6, 5, 4, 7, 2, 1, 0, 3, 9, 8, 11, 10]),
  eo: new Uint8Array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
};

const LR_CP = new Uint8Array([1, 0, 3, 2, 5, 4, 7, 6]);
const LR_EP = new Uint8Array([2, 1, 0, 3, 6, 5, 4, 7, 9, 8, 11, 10]);

const SYM_ROT: Cubie[] = [];
const SYM_ROT_INV: Cubie[] = [];
{
  let curF2 = createSolvedCubie();
  for (let a = 0; a < 2; a++) {
    let cur = cloneCubie(curF2);
    for (let b = 0; b < 4; b++) {
      SYM_ROT.push(cur);
      SYM_ROT_INV.push(invertCubie(cur));
      cur = mulCubie(cur, SYM_U4);
    }
    curF2 = mulCubie(curF2, SYM_F2);
  }
}

function mirrorCubie(c: Cubie): Cubie {
  const cp = new Uint8Array(8);
  const co = new Uint8Array(8);
  for (let i = 0; i < 8; i++) {
    const j = LR_CP[i];
    cp[i] = LR_CP[c.cp[j]];
    co[i] = (3 - c.co[j]) % 3;
  }
  const ep = new Uint8Array(12);
  const eo = new Uint8Array(12);
  for (let i = 0; i < 12; i++) {
    const j = LR_EP[i];
    ep[i] = LR_EP[c.ep[j]];
    eo[i] = c.eo[j];
  }
  return { cp, co, ep, eo };
}

function conjugateCubie(c: Cubie, s: number): Cubie {
  const base = (s & 1) ? mirrorCubie(c) : c;
  const r = s >> 1;
  return mulCubie(SYM_ROT[r], mulCubie(base, SYM_ROT_INV[r]));
}

// ---------------------------------------------------------------------------
// 4. Coordinates & Move / Symmetry Tables
// ---------------------------------------------------------------------------

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_SLICE = 495;
const N_FS = N_FLIP * N_SLICE; // 1,013,760
const N_EDGE4 = 11880;
const N_CP = 40320;
const N_UDEP = 40320;
const N_SP = 24;

const BINOM: number[][] = Array.from({ length: 13 }, () => new Array<number>(5).fill(0));
for (let n = 0; n <= 12; n++) {
  BINOM[n][0] = 1;
  for (let k = 1; k <= 4 && k <= n; k++) {
    BINOM[n][k] = BINOM[n - 1][k - 1] + BINOM[n - 1][k];
  }
}
const BINOM_FLAT = new Int16Array(13 * 5);
for (let n = 0; n <= 12; n++) {
  for (let k = 0; k <= 4; k++) BINOM_FLAT[n * 5 + k] = BINOM[n][k];
}

function getTwist(co: Uint8Array): number {
  let v = 0;
  for (let i = 0; i < 7; i++) v = v * 3 + co[i];
  return v;
}

function setTwist(co: Uint8Array, v: number): void {
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    const d = v % 3;
    co[i] = d;
    sum += d;
    v = (v / 3) | 0;
  }
  co[7] = (3 - (sum % 3)) % 3;
}

function getFlip(eo: Uint8Array): number {
  let v = 0;
  for (let i = 0; i < 11; i++) v = (v << 1) | eo[i];
  return v;
}

function setFlip(eo: Uint8Array, v: number): void {
  let parity = 0;
  for (let i = 10; i >= 0; i--) {
    const b = v & 1;
    eo[i] = b;
    parity ^= b;
    v >>= 1;
  }
  eo[11] = parity;
}

function encodePerm(arr: Uint8Array, n: number): number {
  let code = 0;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    const ai = arr[i];
    for (let j = i + 1; j < n; j++) {
      if (arr[j] < ai) smaller++;
    }
    code = code * (n - i) + smaller;
  }
  return code;
}

function encodePermOff(arr: Uint8Array, off: number, n: number): number {
  let code = 0;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    const ai = arr[off + i];
    for (let j = i + 1; j < n; j++) {
      if (arr[off + j] < ai) smaller++;
    }
    code = code * (n - i) + smaller;
  }
  return code;
}

const _decDigits = new Uint8Array(8);
const _decUsed = new Uint8Array(8);
function decodePerm(code: number, n: number, out: Uint8Array): void {
  for (let i = n - 1; i >= 0; i--) {
    const base = n - i;
    _decDigits[i] = code % base;
    code = (code / base) | 0;
  }
  _decUsed.fill(0, 0, n);
  for (let i = 0; i < n; i++) {
    let cnt = _decDigits[i];
    let val = 0;
    while (true) {
      if (!_decUsed[val]) {
        if (cnt === 0) break;
        cnt--;
      }
      val++;
    }
    _decUsed[val] = 1;
    out[i] = val;
  }
}

function getSlice(ep: Uint8Array): number {
  let comb = 0;
  let k = 0;
  for (let j = 0; j < 12; j++) {
    if (ep[j] >= 8) {
      k++;
      comb += BINOM_FLAT[j * 5 + k];
    }
  }
  return 494 - comb;
}

function setSlice(ep: Uint8Array, slice: number): void {
  let comb = 494 - slice;
  ep.fill(0);
  let k = 4;
  for (let j = 11; j >= 0 && k > 0; j--) {
    if (comb >= BINOM[j][k]) {
      comb -= BINOM[j][k];
      k--;
      ep[j] = 8 + k;
    }
  }
  let filler = 0;
  for (let j = 0; j < 12; j++) {
    if (ep[j] < 8) ep[j] = filler++;
  }
}

const _e4sub = new Uint8Array(4);
function getEdge4(ep: Uint8Array, base: number, invertComb: boolean): number {
  let comb = 0;
  let k = 0;
  for (let j = 0; j < 12; j++) {
    const e = ep[j];
    if (e >= base && e < base + 4) {
      _e4sub[k] = e - base;
      k++;
      comb += BINOM_FLAT[j * 5 + k];
    }
  }
  if (invertComb) comb = 494 - comb;
  return comb * 24 + encodePerm(_e4sub, 4);
}

function getEdge4Off(ep: Uint8Array, off: number, base: number, invertComb: boolean): number {
  let comb = 0;
  let k = 0;
  for (let j = 0; j < 12; j++) {
    const e = ep[off + j];
    if (e >= base && e < base + 4) {
      _e4sub[k] = e - base;
      k++;
      comb += BINOM_FLAT[j * 5 + k];
    }
  }
  if (invertComb) comb = 494 - comb;
  return comb * 24 + encodePerm(_e4sub, 4);
}

function setEdge4(ep: Uint8Array, idx: number, base: number, invertComb: boolean): void {
  let comb = (idx / 24) | 0;
  const permIdx = idx % 24;
  if (invertComb) comb = 494 - comb;
  decodePerm(permIdx, 4, _e4sub);

  ep.fill(255);
  let k = 4;
  for (let j = 11; j >= 0 && k > 0; j--) {
    if (comb >= BINOM[j][k]) {
      comb -= BINOM[j][k];
      k--;
      ep[j] = base + _e4sub[k];
    }
  }
  let filler = 0;
  for (let j = 0; j < 12; j++) {
    if (ep[j] === 255) {
      while (filler >= base && filler < base + 4) filler++;
      ep[j] = filler++;
    }
  }
}

const twistMove = new Uint16Array(N_TWIST * 18);
const flipMove = new Uint16Array(N_FLIP * 18);
const sliceMove = new Uint16Array(N_SLICE * 18);
const e4eMove = new Uint16Array(N_EDGE4 * 18);
const u4eMove = new Uint16Array(N_EDGE4 * 18);
const d4eMove = new Uint16Array(N_EDGE4 * 18);
const cpMove = new Uint16Array(N_CP * 18);
const cpMove2 = new Uint16Array(N_CP * 10);
const udepMove2 = new Uint16Array(N_UDEP * 10);
const spMove2 = new Uint8Array(N_SP * 10);
const mergeUdep = new Uint16Array(1680 * 24);

const twistConj = new Uint16Array(N_TWIST * 16);
const udepConj = new Uint16Array(N_UDEP * 16);
const sliceConj = new Uint16Array(N_SLICE * 16);
const flipConjBase = new Uint16Array(N_FLIP * 16);

let nFsClasses = 0;
const fs2ClassSym = new Uint32Array(N_FS);
let fsClass2Raw = new Int32Array(0);
let fsClassSelfSym = new Uint16Array(0);

let nCpClasses = 0;
const cp2ClassSym = new Uint16Array(N_CP);
let cpClass2Raw = new Uint16Array(0);
let cpClassSelfSym = new Uint16Array(0);

function initMoveAndSymTables(): void {
  const c = createSolvedCubie();

  for (let i = 0; i < N_TWIST; i++) {
    setTwist(c.co, i);
    for (let m = 0; m < 18; m++) {
      const mv = ALL_MOVES[m];
      let v = 0;
      for (let k = 0; k < 7; k++) v = v * 3 + ((c.co[mv.cp[k]] + mv.co[k]) % 3);
      twistMove[i * 18 + m] = v;
    }
  }

  for (let i = 0; i < N_FLIP; i++) {
    setFlip(c.eo, i);
    for (let m = 0; m < 18; m++) {
      const mv = ALL_MOVES[m];
      let v = 0;
      for (let k = 0; k < 11; k++) v = (v << 1) | ((c.eo[mv.ep[k]] + mv.eo[k]) & 1);
      flipMove[i * 18 + m] = v;
    }
  }

  const tmpEp = new Uint8Array(12);
  const buildEdge4Table = (table: Uint16Array, base: number, invertComb: boolean): void => {
    for (let i = 0; i < N_EDGE4; i++) {
      setEdge4(c.ep, i, base, invertComb);
      for (let m = 0; m < 18; m++) {
        const mv = ALL_MOVES[m];
        for (let k = 0; k < 12; k++) tmpEp[k] = c.ep[mv.ep[k]];
        table[i * 18 + m] = getEdge4(tmpEp, base, invertComb);
      }
    }
  };
  buildEdge4Table(e4eMove, 8, true);
  buildEdge4Table(u4eMove, 0, false);
  buildEdge4Table(d4eMove, 4, false);

  for (let s = 0; s < N_SLICE; s++) {
    const eIdx = s * 24;
    for (let m = 0; m < 18; m++) sliceMove[s * 18 + m] = (e4eMove[eIdx * 18 + m] / 24) | 0;
  }
  for (let sp = 0; sp < N_SP; sp++) {
    for (let mi = 0; mi < 10; mi++) spMove2[sp * 10 + mi] = e4eMove[sp * 18 + P2_MOVES[mi]] % 24;
  }

  const tmpCp = new Uint8Array(8);
  for (let i = 0; i < N_CP; i++) {
    decodePerm(i, 8, c.cp);
    for (let m = 0; m < 18; m++) {
      const mv = ALL_MOVES[m];
      for (let k = 0; k < 8; k++) tmpCp[k] = c.cp[mv.cp[k]];
      cpMove[i * 18 + m] = encodePerm(tmpCp, 8);
    }
    for (let mi = 0; mi < 10; mi++) cpMove2[i * 10 + mi] = cpMove[i * 18 + P2_MOVES[mi]];
  }

  const udEp = new Uint8Array(8);
  const tmpUdEp = new Uint8Array(8);
  for (let i = 0; i < N_UDEP; i++) {
    decodePerm(i, 8, udEp);
    for (let mi = 0; mi < 10; mi++) {
      const mv = ALL_MOVES[P2_MOVES[mi]];
      for (let k = 0; k < 8; k++) tmpUdEp[k] = udEp[mv.ep[k]];
      udepMove2[i * 10 + mi] = encodePerm(tmpUdEp, 8);
    }
  }

  const uSub = new Uint8Array(4);
  const dSub = new Uint8Array(4);
  const full8 = new Uint8Array(8);
  const isU = new Uint8Array(8);
  for (let uComb = 0; uComb < 70; uComb++) {
    isU.fill(0);
    let rem = uComb;
    let k = 4;
    for (let j = 7; j >= 0 && k > 0; j--) {
      if (rem >= BINOM[j][k]) {
        rem -= BINOM[j][k];
        k--;
        isU[j] = 1;
      }
    }
    for (let uPerm = 0; uPerm < 24; uPerm++) {
      decodePerm(uPerm, 4, uSub);
      const u4e = uComb * 24 + uPerm;
      for (let dPerm = 0; dPerm < 24; dPerm++) {
        decodePerm(dPerm, 4, dSub);
        let ui = 0;
        let di = 0;
        for (let j = 0; j < 8; j++) full8[j] = isU[j] ? uSub[ui++] : 4 + dSub[di++];
        mergeUdep[u4e * 24 + dPerm] = encodePerm(full8, 8);
      }
    }
  }

  const tc = createSolvedCubie();
  for (let t = 0; t < N_TWIST; t++) {
    setTwist(tc.co, t);
    for (let s = 0; s < 16; s++) twistConj[t * 16 + s] = getTwist(conjugateCubie(tc, s).co);
  }

  const sliceFlipXor = new Uint16Array(N_SLICE * 16);
  const sc = createSolvedCubie();
  for (let sl = 0; sl < N_SLICE; sl++) {
    setSlice(sc.ep, sl);
    sc.eo.fill(0);
    for (let s = 0; s < 16; s++) {
      const cc = conjugateCubie(sc, s);
      sliceConj[sl * 16 + s] = getSlice(cc.ep);
      sliceFlipXor[sl * 16 + s] = getFlip(cc.eo);
    }
  }

  const fc = createSolvedCubie();
  for (let fl = 0; fl < N_FLIP; fl++) {
    setFlip(fc.eo, fl);
    for (let s = 0; s < 16; s++) flipConjBase[fl * 16 + s] = getFlip(conjugateCubie(fc, s).eo);
  }

  const symInv = new Uint8Array(16);
  {
    const testC = applyMoves(createSolvedCubie(), [0, 3, 6, 9, 12, 15, 1, 4]);
    const testStr = toFacelets(testC);
    const conjList = new Array<Cubie>(16);
    for (let s = 0; s < 16; s++) conjList[s] = conjugateCubie(testC, s);
    for (let s = 0; s < 16; s++) {
      for (let t = 0; t < 16; t++) {
        if (toFacelets(conjugateCubie(conjList[s], t)) === testStr) {
          symInv[s] = t;
          break;
        }
      }
    }
  }

  fs2ClassSym.fill(0xffffffff);
  const fsRawList: number[] = [];
  const fsSelfList: number[] = [];
  for (let fl = 0; fl < N_FLIP; fl++) {
    const flBase = fl * 16;
    for (let sl = 0; sl < N_SLICE; sl++) {
      const raw = fl * N_SLICE + sl;
      if (fs2ClassSym[raw] !== 0xffffffff) continue;
      const cls = fsRawList.length;
      fsRawList.push(raw);
      const slBase = sl * 16;
      let selfMask = 0;
      for (let s = 0; s < 16; s++) {
        const nSl = sliceConj[slBase + s];
        const nFl = flipConjBase[flBase + s] ^ sliceFlipXor[slBase + s];
        const nRaw = nFl * N_SLICE + nSl;
        if (nRaw === raw) selfMask |= 1 << s;
        if (fs2ClassSym[nRaw] === 0xffffffff) fs2ClassSym[nRaw] = (cls << 4) | symInv[s];
      }
      fsSelfList.push(selfMask);
    }
  }
  nFsClasses = fsRawList.length;
  fsClass2Raw = Int32Array.from(fsRawList);
  fsClassSelfSym = Uint16Array.from(fsSelfList);

  // Zero-alloc fast cpConj & udepConj via direct 8-element symmetry permutation maps
  const symCpF = new Uint8Array(16 * 8);
  const symCpI = new Uint8Array(16 * 8);
  const symEpF = new Uint8Array(16 * 8);
  const symEpI = new Uint8Array(16 * 8);
  for (let s = 0; s < 16; s++) {
    const r = s >> 1;
    const mir = s & 1;
    for (let i = 0; i < 8; i++) {
      const cF = mir ? SYM_ROT[r].cp[LR_CP[i]] : SYM_ROT[r].cp[i];
      const eF = mir ? SYM_ROT[r].ep[LR_EP[i]] : SYM_ROT[r].ep[i];
      symCpF[s * 8 + i] = cF;
      symCpI[s * 8 + cF] = i;
      symEpF[s * 8 + i] = eF;
      symEpI[s * 8 + eF] = i;
    }
  }
  const cpConj = new Uint16Array(N_CP * 16);
  const pArr = new Uint8Array(8);
  const cOut = new Uint8Array(8);
  const eOut = new Uint8Array(8);
  for (let i = 0; i < N_CP; i++) {
    decodePerm(i, 8, pArr);
    const base = i * 16;
    for (let s = 0; s < 16; s++) {
      const sb = s * 8;
      for (let k = 0; k < 8; k++) {
        cOut[k] = symCpF[sb + pArr[symCpI[sb + k]]];
        eOut[k] = symEpF[sb + pArr[symEpI[sb + k]]];
      }
      cpConj[base + s] = encodePerm(cOut, 8);
      udepConj[base + s] = encodePerm(eOut, 8);
    }
  }

  cp2ClassSym.fill(0xffff);
  const cpRawList: number[] = [];
  const cpSelfList: number[] = [];
  for (let cp = 0; cp < N_CP; cp++) {
    if (cp2ClassSym[cp] !== 0xffff) continue;
    const cls = cpRawList.length;
    cpRawList.push(cp);
    const cpBase = cp * 16;
    let selfMask = 0;
    for (let s = 0; s < 16; s++) {
      const nCp = cpConj[cpBase + s];
      if (nCp === cp) selfMask |= 1 << s;
      if (cp2ClassSym[nCp] === 0xffff) cp2ClassSym[nCp] = (cls << 4) | symInv[s];
    }
    cpSelfList.push(selfMask);
  }
  nCpClasses = cpRawList.length;
  cpClass2Raw = Uint16Array.from(cpRawList);
  cpClassSelfSym = Uint16Array.from(cpSelfList);
}

// ---------------------------------------------------------------------------
// 5. Pruning Tables (Pairwise + 4-bit Corner PDB + 2-bit Deep P1(0..9) & P2)
// ---------------------------------------------------------------------------

const pruneTwistSlice = new Uint8Array(N_TWIST * N_SLICE);
const pruneFlipSlice = new Uint8Array(N_FLIP * N_SLICE);
const pruneCpSp = new Uint8Array(N_CP * N_SP);
const pruneUdepSp = new Uint8Array(N_UDEP * N_SP);

// Compact packed deep pruning tables:
let pruneP1 = new Uint8Array(0); // 2-bit (35.2 MB): 0 => <=7, 1 => 8, 2 => 9, 3 => >=10
let pruneP2 = new Uint8Array(0); // 2-bit (27.9 MB): 0 => <=8, 1 => 9, 2 => 10, 3 => >=11
let pruneCorner = new Uint8Array(0); // 4-bit (3.02 MB): exact 0..11 for 8 corners

// L2-resident exact small-depth hash tables:
// P1 stores dist <= 6 (~74.7K entries -> 262K table = 1.25 MB; miss returns 7!)
// P2 stores dist <= 8 (~149.3K entries -> 524K table = 2.5 MB; miss returns 9!)
const P1_SMALL_MASK = 262143;
const p1SmallKey = new Int32Array(262144);
const p1SmallVal = new Uint8Array(262144);
p1SmallKey.fill(-1);

const P2_SMALL_MASK = 524287;
const p2SmallKey = new Int32Array(524288);
const p2SmallVal = new Uint8Array(524288);
p2SmallKey.fill(-1);

function p1SmallSet(state: number, d: number): void {
  let h = (Math.imul(state, 2654435761) >>> 14) & P1_SMALL_MASK;
  while (p1SmallKey[h] !== -1 && p1SmallKey[h] !== state) h = (h + 1) & P1_SMALL_MASK;
  p1SmallKey[h] = state;
  p1SmallVal[h] = d;
}

function p1SmallGet(state: number): number {
  let h = (Math.imul(state, 2654435761) >>> 14) & P1_SMALL_MASK;
  while (true) {
    const k = p1SmallKey[h];
    if (k === state) return p1SmallVal[h];
    if (k === -1) return 7;
    h = (h + 1) & P1_SMALL_MASK;
  }
}

function p2SmallSet(state: number, d: number): void {
  let h = (Math.imul(state, 2654435761) >>> 13) & P2_SMALL_MASK;
  while (p2SmallKey[h] !== -1 && p2SmallKey[h] !== state) h = (h + 1) & P2_SMALL_MASK;
  p2SmallKey[h] = state;
  p2SmallVal[h] = d;
}

function p2SmallGet(state: number): number {
  let h = (Math.imul(state, 2654435761) >>> 13) & P2_SMALL_MASK;
  while (true) {
    const k = p2SmallKey[h];
    if (k === state) return p2SmallVal[h];
    if (k === -1) return 9;
    h = (h + 1) & P2_SMALL_MASK;
  }
}

function buildPairPrune(
  table: Uint8Array,
  nA: number,
  nB: number,
  moveA: Uint16Array | Uint8Array,
  moveB: Uint16Array | Uint8Array,
  nMoves: number,
): void {
  table.fill(255);
  const queue = new Int32Array(nA * nB);
  table[0] = 0;
  queue[0] = 0;
  let head = 0;
  let tail = 1;
  while (head < tail) {
    const idx = queue[head++];
    const d = table[idx] + 1;
    const a = (idx / nB) | 0;
    const b = idx - a * nB;
    const aBase = a * nMoves;
    const bBase = b * nMoves;
    for (let m = 0; m < nMoves; m++) {
      const nIdx = moveA[aBase + m] * nB + moveB[bBase + m];
      if (table[nIdx] === 255) {
        table[nIdx] = d;
        queue[tail++] = nIdx;
      }
    }
  }
}

function buildCornerPrune(): void {
  const nCStates = nCpClasses * N_TWIST;
  pruneCorner = new Uint8Array((nCStates + 1) >> 1);
  pruneCorner.fill(0xff);
  const getC4 = (i: number): number => (pruneCorner[i >> 1] >> ((i & 1) << 2)) & 15;
  const setC4 = (i: number, v: number): void => {
    const b = i >> 1;
    const sh = (i & 1) << 2;
    pruneCorner[b] = (pruneCorner[b] & ~(15 << sh)) | (v << sh);
  };
  setC4(0, 0);

  const cpClassMove = new Uint16Array(nCpClasses * 18);
  for (let cls = 0; cls < nCpClasses; cls++) {
    const raw = cpClass2Raw[cls];
    const rBase = raw * 18;
    const cBase = cls * 18;
    for (let m = 0; m < 18; m++) cpClassMove[cBase + m] = cp2ClassSym[cpMove[rBase + m]];
  }

  let visited = 1;
  for (let d = 0; d < 11 && visited < nCStates; d++) {
    const nd = d + 1;
    let found = 0;
    if (d < 8) {
      for (let cls = 0; cls < nCpClasses; cls++) {
        const base = cls * N_TWIST;
        const mBase = cls * 18;
        for (let tw = 0; tw < N_TWIST; tw++) {
          if (getC4(base + tw) !== d) continue;
          const twBase = tw * 18;
          for (let m = 0; m < 18; m++) {
            const cs = cpClassMove[mBase + m];
            const nCls = cs >>> 4;
            const nSym = cs & 15;
            const nTw = twistConj[twistMove[twBase + m] * 16 + nSym];
            const ni = nCls * N_TWIST + nTw;
            if (getC4(ni) === 15) {
              setC4(ni, nd);
              found++;
              const sm = cpClassSelfSym[nCls];
              if (sm !== 1) {
                const nClsBase = nCls * N_TWIST;
                const ntBase = nTw * 16;
                for (let g = 1; g < 16; g++) {
                  if (((sm >> g) & 1) === 0) continue;
                  const si = nClsBase + twistConj[ntBase + g];
                  if (getC4(si) === 15) {
                    setC4(si, nd);
                    found++;
                  }
                }
              }
            }
          }
        }
      }
    } else {
      for (let cls = 0; cls < nCpClasses; cls++) {
        const base = cls * N_TWIST;
        const mBase = cls * 18;
        for (let tw = 0; tw < N_TWIST; tw++) {
          if (getC4(base + tw) !== 15) continue;
          const twBase = tw * 18;
          for (let m = 0; m < 18; m++) {
            const cs = cpClassMove[mBase + m];
            const nCls = cs >>> 4;
            const nSym = cs & 15;
            if (getC4(nCls * N_TWIST + twistConj[twistMove[twBase + m] * 16 + nSym]) === d) {
              setC4(base + tw, nd);
              found++;
              break;
            }
          }
        }
      }
    }
    visited += found;
  }
}

function buildDeepPruneP1(): void {
  const totalStates = nFsClasses * N_TWIST;
  pruneP1 = new Uint8Array((totalStates + 3) >> 2);
  pruneP1.fill(0xff); // 3 => dist >= 10

  // Temporary class-move table for fast BFS (freed when function returns)
  const fsClassMove = new Uint32Array(nFsClasses * 18);
  for (let cls = 0; cls < nFsClasses; cls++) {
    const raw = fsClass2Raw[cls];
    const fl = (raw / N_SLICE) | 0;
    const sl = raw - fl * N_SLICE;
    const fBase = fl * 18;
    const sBase = sl * 18;
    const oBase = cls * 18;
    for (let m = 0; m < 18; m++) {
      fsClassMove[oBase + m] = fs2ClassSym[flipMove[fBase + m] * N_SLICE + sliceMove[sBase + m]];
    }
  }

  const set2 = (idx: number, val: number): void => {
    const b = idx >> 2;
    const sh = (idx & 3) << 1;
    pruneP1[b] = (pruneP1[b] & ~(3 << sh)) | (val << sh);
  };

  set2(0, 0);
  p1SmallSet(0, 0);
  let curFrontier = new Int32Array(1);
  curFrontier[0] = 0;

  // Forward frontier BFS for d = 0..7 (marks d = 1..8; p1Small stores exact d <= 6)
  for (let depth = 0; depth < 8; depth++) {
    const nextDepth = depth + 1;
    const code2 = nextDepth <= 7 ? 0 : 1;
    const storeNext = nextDepth < 8;
    let cap = storeNext ? Math.min(totalStates, Math.max(64, curFrontier.length * 14)) : 0;
    let nextFrontier = storeNext ? new Int32Array(cap) : new Int32Array(0);
    let nextLen = 0;

    const curLen = curFrontier.length;
    for (let i = 0; i < curLen; i++) {
      const state = curFrontier[i];
      const cls = (state / N_TWIST) | 0;
      const twist = state - cls * N_TWIST;
      const cBase = cls * 18;
      const tBase = twist * 18;

      for (let m = 0; m < 18; m++) {
        const nCs = fsClassMove[cBase + m];
        const nCls = nCs >>> 4;
        const nSym = nCs & 15;
        const nTwist = twistConj[twistMove[tBase + m] * 16 + nSym];
        const nIdx = nCls * N_TWIST + nTwist;

        if (((pruneP1[nIdx >> 2] >> ((nIdx & 3) << 1)) & 3) !== 3) continue;

        set2(nIdx, code2);
        if (nextDepth <= 6) p1SmallSet(nIdx, nextDepth);
        if (storeNext) {
          if (nextLen >= cap) {
            cap = Math.min(totalStates, (cap * 3) >> 1);
            const grown = new Int32Array(cap);
            grown.set(nextFrontier);
            nextFrontier = grown;
          }
          nextFrontier[nextLen++] = nIdx;
        }

        const selfMask = fsClassSelfSym[nCls];
        if (selfMask !== 1) {
          const nClsBase = nCls * N_TWIST;
          const ntBase = nTwist * 16;
          for (let g = 1; g < 16; g++) {
            if (((selfMask >> g) & 1) === 0) continue;
            const symIdx = nClsBase + twistConj[ntBase + g];
            if (((pruneP1[symIdx >> 2] >> ((symIdx & 3) << 1)) & 3) === 3) {
              set2(symIdx, code2);
              if (nextDepth <= 6) p1SmallSet(symIdx, nextDepth);
              if (storeNext) {
                if (nextLen >= cap) {
                  cap = Math.min(totalStates, (cap * 3) >> 1);
                  const grown = new Int32Array(cap);
                  grown.set(nextFrontier);
                  nextFrontier = grown;
                }
                nextFrontier[nextLen++] = symIdx;
              }
            }
          }
        }
      }
    }
    curFrontier = storeNext ? nextFrontier.subarray(0, nextLen) : new Int32Array(0);
  }
  curFrontier = new Int32Array(0);

  // Forward class-outer scan for d = 8 -> 9 (code 1 -> code 2, skipping 0xff bytes)
  const nClsBaseArr = new Int32Array(18);
  const nSymArr = new Int32Array(18);
  const nSelfArr = new Uint16Array(18);
  for (let cls = 0; cls < nFsClasses; cls++) {
    const base = cls * N_TWIST;
    const cBase = cls * 18;
    for (let m = 0; m < 18; m++) {
      const nCs = fsClassMove[cBase + m];
      const nc = nCs >>> 4;
      nClsBaseArr[m] = nc * N_TWIST;
      nSymArr[m] = nCs & 15;
      nSelfArr[m] = fsClassSelfSym[nc];
    }
    let tw = 0;
    while (tw < N_TWIST) {
      const idx = base + tw;
      if ((idx & 3) === 0 && tw + 3 < N_TWIST && pruneP1[idx >> 2] === 0xff) {
        tw += 4;
        continue;
      }
      if (((pruneP1[idx >> 2] >> ((idx & 3) << 1)) & 3) !== 1) {
        tw++;
        continue;
      }
      const tBase = tw * 18;
      for (let m = 0; m < 18; m++) {
        const nTw = twistConj[twistMove[tBase + m] * 16 + nSymArr[m]];
        const ni = nClsBaseArr[m] + nTw;
        const nb = ni >> 2;
        const nsh = (ni & 3) << 1;
        const bv = pruneP1[nb];
        if (((bv >> nsh) & 3) !== 3) continue;
        pruneP1[nb] = bv ^ (1 << nsh); // 3 (0b11) -> 2 (0b10)
        const sm = nSelfArr[m];
        if (sm !== 1) {
          const ntBase = nTw * 16;
          const ncBase = nClsBaseArr[m];
          for (let g = 1; g < 16; g++) {
            if (((sm >> g) & 1) === 0) continue;
            const si = ncBase + twistConj[ntBase + g];
            const sb = si >> 2;
            const ssh = (si & 3) << 1;
            const sbv = pruneP1[sb];
            if (((sbv >> ssh) & 3) === 3) pruneP1[sb] = sbv ^ (1 << ssh);
          }
        }
      }
      tw++;
    }
  }
}

function buildDeepPruneP2(): void {
  const totalStates = nCpClasses * N_UDEP;
  pruneP2 = new Uint8Array((totalStates + 3) >> 2);
  pruneP2.fill(0xff); // 3 => dist >= 11

  const set2 = (idx: number, val: number): void => {
    const b = idx >> 2;
    const sh = (idx & 3) << 1;
    pruneP2[b] = (pruneP2[b] & ~(3 << sh)) | (val << sh);
  };

  set2(0, 0);
  p2SmallSet(0, 0);
  let curFrontier = new Int32Array(1);
  curFrontier[0] = 0;

  const MAX_EXACT = 10;
  for (let depth = 0; depth < MAX_EXACT; depth++) {
    const nextDepth = depth + 1;
    const code2 = nextDepth <= 8 ? 0 : nextDepth - 8;
    const storeNext = nextDepth < MAX_EXACT;
    let cap = storeNext ? Math.min(totalStates, Math.max(64, curFrontier.length * 8)) : 0;
    let nextFrontier = storeNext ? new Int32Array(cap) : new Int32Array(0);
    let nextLen = 0;

    const curLen = curFrontier.length;
    for (let i = 0; i < curLen; i++) {
      const state = curFrontier[i];
      const cls = (state / N_UDEP) | 0;
      const udep = state - cls * N_UDEP;
      const rawCp = cpClass2Raw[cls];

      const cpBase = rawCp * 10;
      const udBase = udep * 10;

      for (let mi = 0; mi < 10; mi++) {
        const nCs = cp2ClassSym[cpMove2[cpBase + mi]];
        const nCls = nCs >>> 4;
        const nSym = nCs & 15;
        const nUd = udepConj[udepMove2[udBase + mi] * 16 + nSym];
        const nIdx = nCls * N_UDEP + nUd;

        if (((pruneP2[nIdx >> 2] >> ((nIdx & 3) << 1)) & 3) !== 3) continue;

        set2(nIdx, code2);
        if (nextDepth <= 8) p2SmallSet(nIdx, nextDepth);
        if (storeNext) {
          if (nextLen >= cap) {
            cap = Math.min(totalStates, (cap * 3) >> 1);
            const grown = new Int32Array(cap);
            grown.set(nextFrontier);
            nextFrontier = grown;
          }
          nextFrontier[nextLen++] = nIdx;
        }

        const selfMask = cpClassSelfSym[nCls];
        if (selfMask !== 1) {
          const nClsBase = nCls * N_UDEP;
          const nuBase = nUd * 16;
          for (let g = 1; g < 16; g++) {
            if (((selfMask >> g) & 1) === 0) continue;
            const symIdx = nClsBase + udepConj[nuBase + g];
            if (((pruneP2[symIdx >> 2] >> ((symIdx & 3) << 1)) & 3) === 3) {
              set2(symIdx, code2);
              if (nextDepth <= 8) p2SmallSet(symIdx, nextDepth);
              if (storeNext) {
                if (nextLen >= cap) {
                  cap = Math.min(totalStates, (cap * 3) >> 1);
                  const grown = new Int32Array(cap);
                  grown.set(nextFrontier);
                  nextFrontier = grown;
                }
                nextFrontier[nextLen++] = symIdx;
              }
            }
          }
        }
      }
    }
    curFrontier = storeNext ? nextFrontier.subarray(0, nextLen) : new Int32Array(0);
  }
}

function initPruningTables(): void {
  buildPairPrune(pruneTwistSlice, N_TWIST, N_SLICE, twistMove, sliceMove, 18);
  buildPairPrune(pruneFlipSlice, N_FLIP, N_SLICE, flipMove, sliceMove, 18);
  buildPairPrune(pruneCpSp, N_CP, N_SP, cpMove2, spMove2, 10);
  buildPairPrune(pruneUdepSp, N_UDEP, N_SP, udepMove2, spMove2, 10);
  buildCornerPrune();
  buildDeepPruneP1();
  buildDeepPruneP2();
}

// ---------------------------------------------------------------------------
// 6. Move simplification & orientation back-transformation
// ---------------------------------------------------------------------------

function simplifyMoves(moves: number[]): number[] {
  const stack: number[] = [];
  for (const m of moves) {
    if (stack.length > 0) {
      const prev = stack[stack.length - 1];
      const f1 = (prev / 3) | 0;
      const f2 = (m / 3) | 0;
      if (f1 === f2) {
        const p = ((prev % 3) + 1 + (m % 3) + 1) % 4;
        stack.pop();
        if (p !== 0) stack.push(f1 * 3 + (p - 1));
        continue;
      }
    }
    stack.push(m);
  }
  return stack;
}

function transformSolutionToOriginal(moves: number[], axis: number, isInv: boolean): number[] {
  const seq = moves.slice();
  if (isInv) {
    seq.reverse();
    for (let i = 0; i < seq.length; i++) seq[i] = INV_MOVE[seq[i]];
  }
  if (axis === 1) {
    for (let i = 0; i < seq.length; i++) {
      const f = (seq[i] / 3) | 0;
      seq[i] = AXIS_UNROT_FACE[f] * 3 + (seq[i] % 3);
    }
  } else if (axis === 2) {
    for (let i = 0; i < seq.length; i++) {
      const f = (seq[i] / 3) | 0;
      seq[i] = AXIS_ROT_FACE[f] * 3 + (seq[i] % 3);
    }
  }
  return simplifyMoves(seq);
}

// ---------------------------------------------------------------------------
// 7. 6-Orientation NISS Two-Phase Cube Solver
// ---------------------------------------------------------------------------

// Precomputed valid-successor move lists (eliminates CAN_FOLLOW branch in hot loops)
const NEXT_MOVES_P1 = new Uint8Array(7 * 18);
const NEXT_LEN_P1 = new Uint8Array(7);
const NEXT_NONG1 = new Uint8Array(7 * 8);
const NEXT_NONG1_LEN = new Uint8Array(7);
const NEXT_MOVES_P2 = new Uint8Array(7 * 10);
const NEXT_LEN_P2 = new Uint8Array(7);

for (let lf = -1; lf < 6; lf++) {
  const row = lf + 1;
  let len1 = 0;
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (lf === -1 || (f !== lf && f !== lf - 3)) NEXT_MOVES_P1[row * 18 + len1++] = m;
  }
  NEXT_LEN_P1[row] = len1;

  let lenNG = 0;
  for (let i = 0; i < 8; i++) {
    const m = NON_G1_MOVES[i];
    const f = (m / 3) | 0;
    if (lf === -1 || (f !== lf && f !== lf - 3)) NEXT_NONG1[row * 8 + lenNG++] = m;
  }
  NEXT_NONG1_LEN[row] = lenNG;

  let len2 = 0;
  for (let mi = 0; mi < 10; mi++) {
    const f = P2_FACE[mi];
    if (lf === -1 || (f !== lf && f !== lf - 3)) NEXT_MOVES_P2[row * 10 + len2++] = mi;
  }
  NEXT_LEN_P2[row] = len2;
}

function getP1Heuristic(twist: number, flip: number, slice: number): number {
  const cs = fs2ClassSym[flip * N_SLICE + slice];
  const idx = (cs >>> 4) * N_TWIST + twistConj[twist * 16 + (cs & 15)];
  const c2 = (pruneP1[idx >> 2] >> ((idx & 3) << 1)) & 3;
  return c2 === 0 ? p1SmallGet(idx) : c2 + 7;
}

function getP2DeepHeuristic(cp: number, udep: number): number {
  const cs = cp2ClassSym[cp];
  const idx = (cs >>> 4) * N_UDEP + udepConj[udep * 16 + (cs & 15)];
  const c2 = (pruneP2[idx >> 2] >> ((idx & 3) << 1)) & 3;
  return c2 === 0 ? p2SmallGet(idx) : c2 + 8;
}

function getCornerHeuristic(cp: number, twist: number): number {
  const cs = cp2ClassSym[cp];
  const idx = (cs >>> 4) * N_TWIST + twistConj[twist * 16 + (cs & 15)];
  return (pruneCorner[idx >> 1] >> ((idx & 1) << 2)) & 15;
}

interface OrientationState {
  axis: number;
  isInv: boolean;
  c: Cubie;
  r1: Cubie;
  r2: Cubie;
  twist: number;
  flip: number;
  slice: number;
  t1: number;
  f1: number;
  s1: number;
  t2: number;
  f2: number;
  s2: number;
  e4e: number;
  u4e: number;
  d4e: number;
  cp: number;
  minD1: number;
}

function makeOrientation(c: Cubie, r1: Cubie, r2: Cubie, axis: number, isInv: boolean): OrientationState {
  const twist = getTwist(c.co);
  const flip = getFlip(c.eo);
  const e4e = getEdge4(c.ep, 8, true);
  const slice = (e4e / 24) | 0;
  const t1 = getTwist(r1.co);
  const f1 = getFlip(r1.eo);
  const s1 = getSlice(r1.ep);
  const t2 = getTwist(r2.co);
  const f2 = getFlip(r2.eo);
  const s2 = getSlice(r2.ep);
  const u4e = getEdge4(c.ep, 0, false);
  const d4e = getEdge4(c.ep, 4, false);
  const cp = encodePerm(c.cp, 8);
  const minD1 = getP1Heuristic(twist, flip, slice);
  return { axis, isInv, c, r1, r2, twist, flip, slice, t1, f1, s1, t2, f2, s2, e4e, u4e, d4e, cp, minD1 };
}

interface CubeJob {
  id: string;
  origCube: Cubie;
  orientations: OrientationState[];
  bestSolution: number[] | null;
  bestLen: number;
  nodesUsed: number;
  provenLowerBound: number;
  // Tracks which (d1Tot, aLen) pairs have already been exhausted at a given capLen
  doneSplitCap: Map<number, number>;
}

function createCubeJob(id: string, origCube: Cubie): CubeJob {
  if (isSolvedCubie(origCube)) {
    return {
      id,
      origCube,
      orientations: [],
      bestSolution: [],
      bestLen: 0,
      nodesUsed: 0,
      provenLowerBound: 0,
      doneSplitCap: new Map<number, number>(),
    };
  }
  const c0 = origCube;
  const c1 = rotateCubeAxis(c0);
  const c2 = rotateCubeAxis(c1);
  const ic0 = invertCubie(c0);
  const ic1 = invertCubie(c1);
  const ic2 = invertCubie(c2);
  const orientations: OrientationState[] = [
    makeOrientation(c0, c1, c2, 0, false),
    makeOrientation(ic0, ic1, ic2, 0, true),
    makeOrientation(c1, c2, c0, 1, false),
    makeOrientation(ic1, ic2, ic0, 1, true),
    makeOrientation(c2, c0, c1, 2, false),
    makeOrientation(ic2, ic0, ic1, 2, true),
  ];
  const lb = Math.max(
    orientations[0].minD1,
    orientations[2].minD1,
    orientations[4].minD1,
    getCornerHeuristic(orientations[0].cp, orientations[0].twist),
  );
  return {
    id,
    origCube,
    orientations,
    bestSolution: null,
    bestLen: 30,
    nodesUsed: 0,
    provenLowerBound: lb,
    doneSplitCap: new Map<number, number>(),
  };
}

// Pre-allocated flat stacks for zero-allocation search & NISS premove generation
const p1Path = new Int32Array(20);
const p2Path = new Int32Array(20);
const aPathRev = new Int32Array(12);

const stackCp = new Uint8Array(10 * 8);
const stackCo = new Uint8Array(10 * 8);
const stackEp = new Uint8Array(10 * 12);
const stackEo = new Uint8Array(10 * 12);
const tmpCp1 = new Uint8Array(8);
const tmpCo1 = new Uint8Array(8);
const tmpEp1 = new Uint8Array(12);
const tmpEo1 = new Uint8Array(12);
const tmpCp2 = new Uint8Array(8);
const tmpCo2 = new Uint8Array(8);
const tmpEp2 = new Uint8Array(12);
const tmpEo2 = new Uint8Array(12);

function applyLeftMovesFast(
  base: Cubie,
  aLen: number,
  rotMap: Uint8Array,
  outCp: Uint8Array,
  outCo: Uint8Array,
  outEp: Uint8Array,
  outEo: Uint8Array,
): void {
  outCp.set(base.cp);
  outCo.set(base.co);
  outEp.set(base.ep);
  outEo.set(base.eo);
  for (let s = 0; s < aLen; s++) {
    const m = rotMap[aPathRev[s]];
    const mcB = m * 8;
    const meB = m * 12;
    for (let i = 0; i < 8; i++) {
      const p = outCp[i];
      outCp[i] = MV_CP[mcB + p];
      outCo[i] = ADD3[MV_CO[mcB + p] + outCo[i]];
    }
    for (let i = 0; i < 12; i++) {
      const e = outEp[i];
      outEp[i] = MV_EP[meB + e];
      outEo[i] = MV_EO[meB + e] ^ outEo[i];
    }
  }
}

// Search a CubeJob using NISS two-phase: A * C_ori * B * P2 = I (solution = B + P2 + A)
// with fixed premove length `aLen` and Phase-1 post-move length `b in [minB..maxB]`.
function searchNiss(
  job: CubeJob,
  aLen: number,
  minB: number,
  maxB: number,
  capLen: number,
  budget: number,
  stopOnFirstInCap: boolean,
): { work: number; completed: boolean } {
  let effectiveCap = Math.min(capLen, job.bestLen - 1);
  if (effectiveCap < job.provenLowerBound || minB > maxB || aLen + minB > effectiveCap) {
    return { work: 0, completed: true };
  }

  // Skip if this exact single (d1Tot, aLen) split was already exhausted at >= effectiveCap
  const splitKey = minB === maxB ? ((aLen + minB) << 4) | aLen : -1;
  if (splitKey >= 0) {
    const prevCap = job.doneSplitCap.get(splitKey);
    if (prevCap !== undefined && prevCap >= effectiveCap) {
      return { work: 0, completed: true };
    }
  }
  const initialCap = effectiveCap;

  let work = 0;
  let curLimit = budget;
  let curOri: OrientationState = job.orientations[0];
  let curBLen = minB;
  let curStartU4e = 0;
  let curStartD4e = 0;
  let foundInCap = false;

  function searchP2(cp: number, udep: number, sp: number, rem: number, lastFace: number, depth: number): boolean {
    if (rem === 0) return cp === 0 && udep === 0 && sp === 0;

    work++;
    if (work >= curLimit && job.bestSolution !== null) return false;

    const cpBase = cp * 10;
    const udBase = udep * 10;
    const spBase = sp * 10;
    const row = lastFace + 1;
    const mOff = row * 10;
    const mLen = NEXT_LEN_P2[row];
    const nRem = rem - 1;

    for (let k = 0; k < mLen; k++) {
      const mi = NEXT_MOVES_P2[mOff + k];
      const nCp = cpMove2[cpBase + mi];
      const nSp = spMove2[spBase + mi];
      if (pruneCpSp[nCp * N_SP + nSp] > nRem) continue;
      const nUd = udepMove2[udBase + mi];
      if (pruneUdepSp[nUd * N_SP + nSp] > nRem) continue;
      if (nRem < 11) {
        const cs = cp2ClassSym[nCp];
        const pIdx = (cs >>> 4) * N_UDEP + udepConj[nUd * 16 + (cs & 15)];
        const c2 = (pruneP2[pIdx >> 2] >> ((pIdx & 3) << 1)) & 3;
        if (c2 !== 0) {
          if (c2 + 8 > nRem) continue;
        } else if (nRem < 8 && p2SmallGet(pIdx) > nRem) {
          continue;
        }
      }

      p2Path[depth] = P2_MOVES[mi];
      if (searchP2(nCp, nUd, nSp, nRem, P2_FACE[mi], depth + 1)) return true;
      if (work >= curLimit && job.bestSolution !== null) return false;
    }
    return false;
  }

  function recordSolution(bLen: number, d2: number): void {
    const raw = new Array<number>(bLen + d2 + aLen);
    let idx = 0;
    for (let i = 0; i < bLen; i++) raw[idx++] = p1Path[i];
    for (let i = 0; i < d2; i++) raw[idx++] = p2Path[i];
    for (let i = aLen - 1; i >= 0; i--) raw[idx++] = aPathRev[i];
    const cand = transformSolutionToOriginal(raw, curOri.axis, curOri.isInv);
    if (cand.length < job.bestLen && isSolvedCubie(applyMoves(job.origCube, cand))) {
      job.bestSolution = cand;
      job.bestLen = cand.length;
      if (cand.length <= capLen) foundInCap = true;
      if (cand.length - 1 < effectiveCap) effectiveCap = cand.length - 1;
    }
  }

  function tryPhase2(bLen: number, lastFace: number, cp: number, sp: number): void {
    const maxD2 = effectiveCap - aLen - bLen;
    if (maxD2 < 0) return;

    const lb1 = pruneCpSp[cp * N_SP + sp];
    if (lb1 > maxD2) return;

    let u4e = curStartU4e;
    let d4e = curStartD4e;
    for (let i = 0; i < bLen; i++) {
      const m = p1Path[i];
      u4e = u4eMove[u4e * 18 + m];
      d4e = d4eMove[d4e * 18 + m];
    }
    const udep = mergeUdep[u4e * 24 + (d4e % 24)];
    const lb2 = pruneUdepSp[udep * N_SP + sp];
    if (lb2 > maxD2) return;

    const lb3 = getP2DeepHeuristic(cp, udep);
    if (lb3 > maxD2) return;

    let lb = lb1 > lb2 ? lb1 : lb2;
    if (lb3 > lb) lb = lb3;

    for (let d2 = lb; d2 <= maxD2; d2++) {
      if (d2 === 0) {
        if (cp === 0 && udep === 0 && sp === 0) {
          recordSolution(bLen, 0);
          return;
        }
        continue;
      }
      const cpBase = cp * 10;
      const udBase = udep * 10;
      const spBase = sp * 10;
      const nRem = d2 - 1;
      for (let mi = 0; mi < 10; mi++) {
        const f = P2_FACE[mi];
        if (f === lastFace) continue;
        const nCp = cpMove2[cpBase + mi];
        const nSp = spMove2[spBase + mi];
        if (pruneCpSp[nCp * N_SP + nSp] > nRem) continue;
        const nUd = udepMove2[udBase + mi];
        if (pruneUdepSp[nUd * N_SP + nSp] > nRem) continue;
        if (nRem < 11) {
          const cs = cp2ClassSym[nCp];
          const pIdx = (cs >>> 4) * N_UDEP + udepConj[nUd * 16 + (cs & 15)];
          const c2 = (pruneP2[pIdx >> 2] >> ((pIdx & 3) << 1)) & 3;
          if (c2 !== 0) {
            if (c2 + 8 > nRem) continue;
          } else if (nRem < 8 && p2SmallGet(pIdx) > nRem) {
            continue;
          }
        }

        p2Path[0] = P2_MOVES[mi];
        if (searchP2(nCp, nUd, nSp, nRem, f, 1)) {
          recordSolution(bLen, d2);
          return;
        }
        if (work >= curLimit && job.bestSolution !== null) return;
      }
      if (work >= curLimit && job.bestSolution !== null) return;
    }
  }

  function searchB(
    twist: number,
    flip: number,
    slice: number,
    t1: number,
    f1: number,
    s1: number,
    t2: number,
    f2: number,
    s2: number,
    cp: number,
    e4e: number,
    rem: number,
    lastFace: number,
    depth: number,
  ): void {
    if (work >= curLimit && job.bestSolution !== null) return;
    if ((stopOnFirstInCap && foundInCap) || aLen + curBLen > effectiveCap) return;

    if (rem === 0) {
      if (twist === 0 && flip === 0 && slice === 0) {
        tryPhase2(curBLen, lastFace, cp, e4e);
      }
      return;
    }

    if (aLen === 0 && curBLen <= 12 && twist === 0 && flip === 0 && slice === 0) return;

    work++;
    const tBase = twist * 18;
    const fBase = flip * 18;
    const sBase = slice * 18;
    const t1Base = t1 * 18;
    const f1Base = f1 * 18;
    const s1Base = s1 * 18;
    const t2Base = t2 * 18;
    const f2Base = f2 * 18;
    const s2Base = s2 * 18;
    const cpBase = cp * 18;
    const eBase = e4e * 18;
    const row = lastFace + 1;
    const nRem = rem - 1;
    const curTotalRem = effectiveCap - aLen - 1 - depth;

    if (nRem === 0) {
      if (curTotalRem < 0) return;
      const ngOff = row * 8;
      const ngLen = NEXT_NONG1_LEN[row];
      for (let i = 0; i < ngLen; i++) {
        const m = NEXT_NONG1[ngOff + i];
        if (twistMove[tBase + m] !== 0) continue;
        if (sliceMove[sBase + m] !== 0) continue;
        if (flipMove[fBase + m] !== 0) continue;

        const nCp = cpMove[cpBase + m];
        if (curTotalRem < 11) {
          const ccs = cp2ClassSym[nCp];
          const ci = (ccs >>> 4) * N_TWIST + twistConj[ccs & 15];
          if (((pruneCorner[ci >> 1] >> ((ci & 1) << 2)) & 15) > curTotalRem) continue;
        }
        if (curTotalRem < 10) {
          const m1 = MOVE_ROT1[m];
          const nT1 = twistMove[t1Base + m1];
          const nS1 = sliceMove[s1Base + m1];
          if (curTotalRem <= 7 && pruneTwistSlice[nT1 * N_SLICE + nS1] > curTotalRem) continue;
          const nF1 = flipMove[f1Base + m1];
          if (curTotalRem <= 7 && pruneFlipSlice[nF1 * N_SLICE + nS1] > curTotalRem) continue;
          const cs1 = fs2ClassSym[nF1 * N_SLICE + nS1];
          const idx1 = (cs1 >>> 4) * N_TWIST + twistConj[nT1 * 16 + (cs1 & 15)];
          const c21 = (pruneP1[idx1 >> 2] >> ((idx1 & 3) << 1)) & 3;
          if (c21 !== 0) {
            if (c21 + 7 > curTotalRem) continue;
          } else if (curTotalRem <= 6 && p1SmallGet(idx1) > curTotalRem) {
            continue;
          }

          const m2 = MOVE_ROT2[m];
          const nT2 = twistMove[t2Base + m2];
          const nS2 = sliceMove[s2Base + m2];
          if (curTotalRem <= 7 && pruneTwistSlice[nT2 * N_SLICE + nS2] > curTotalRem) continue;
          const nF2 = flipMove[f2Base + m2];
          if (curTotalRem <= 7 && pruneFlipSlice[nF2 * N_SLICE + nS2] > curTotalRem) continue;
          const cs2 = fs2ClassSym[nF2 * N_SLICE + nS2];
          const idx2 = (cs2 >>> 4) * N_TWIST + twistConj[nT2 * 16 + (cs2 & 15)];
          const c22 = (pruneP1[idx2 >> 2] >> ((idx2 & 3) << 1)) & 3;
          if (c22 !== 0) {
            if (c22 + 7 > curTotalRem) continue;
          } else if (curTotalRem <= 6 && p1SmallGet(idx2) > curTotalRem) {
            continue;
          }
        }
        p1Path[depth] = m;
        tryPhase2(curBLen, (m / 3) | 0, nCp, e4eMove[eBase + m]);
        if ((stopOnFirstInCap && foundInCap) || aLen + curBLen > effectiveCap) return;
        if (work >= curLimit && job.bestSolution !== null) return;
      }
      return;
    }

    const mOff = row * 18;
    const mLen = NEXT_LEN_P1[row];
    for (let k = 0; k < mLen; k++) {
      const m = NEXT_MOVES_P1[mOff + k];
      const nT = twistMove[tBase + m];
      const nS = sliceMove[sBase + m];

      if (nRem <= 7 && pruneTwistSlice[nT * N_SLICE + nS] > nRem) continue;
      const nF = flipMove[fBase + m];
      if (nRem < 10) {
        if (nRem <= 7 && pruneFlipSlice[nF * N_SLICE + nS] > nRem) continue;
        const cs = fs2ClassSym[nF * N_SLICE + nS];
        const idx = (cs >>> 4) * N_TWIST + twistConj[nT * 16 + (cs & 15)];
        const c2 = (pruneP1[idx >> 2] >> ((idx & 3) << 1)) & 3;
        if (c2 !== 0) {
          if (c2 + 7 > nRem) continue;
        } else if (nRem <= 6 && p1SmallGet(idx) > nRem) {
          continue;
        }
      }

      const nCp = cpMove[cpBase + m];
      if (curTotalRem <= 9) {
        const ccs = cp2ClassSym[nCp];
        const ci = (ccs >>> 4) * N_TWIST + twistConj[nT * 16 + (ccs & 15)];
        if (((pruneCorner[ci >> 1] >> ((ci & 1) << 2)) & 15) > curTotalRem) continue;
      }

      const m1 = MOVE_ROT1[m];
      const nT1 = twistMove[t1Base + m1];
      const nS1 = sliceMove[s1Base + m1];
      if (curTotalRem <= 7 && pruneTwistSlice[nT1 * N_SLICE + nS1] > curTotalRem) continue;
      const nF1 = flipMove[f1Base + m1];
      if (curTotalRem < 10) {
        if (curTotalRem <= 7 && pruneFlipSlice[nF1 * N_SLICE + nS1] > curTotalRem) continue;
        const cs1 = fs2ClassSym[nF1 * N_SLICE + nS1];
        const idx1 = (cs1 >>> 4) * N_TWIST + twistConj[nT1 * 16 + (cs1 & 15)];
        const c21 = (pruneP1[idx1 >> 2] >> ((idx1 & 3) << 1)) & 3;
        if (c21 !== 0) {
          if (c21 + 7 > curTotalRem) continue;
        } else if (curTotalRem <= 6 && p1SmallGet(idx1) > curTotalRem) {
          continue;
        }
      }

      const m2 = MOVE_ROT2[m];
      const nT2 = twistMove[t2Base + m2];
      const nS2 = sliceMove[s2Base + m2];
      if (curTotalRem <= 7 && pruneTwistSlice[nT2 * N_SLICE + nS2] > curTotalRem) continue;
      const nF2 = flipMove[f2Base + m2];
      if (curTotalRem < 10) {
        if (curTotalRem <= 7 && pruneFlipSlice[nF2 * N_SLICE + nS2] > curTotalRem) continue;
        const cs2 = fs2ClassSym[nF2 * N_SLICE + nS2];
        const idx2 = (cs2 >>> 4) * N_TWIST + twistConj[nT2 * 16 + (cs2 & 15)];
        const c22 = (pruneP1[idx2 >> 2] >> ((idx2 & 3) << 1)) & 3;
        if (c22 !== 0) {
          if (c22 + 7 > curTotalRem) continue;
        } else if (curTotalRem <= 6 && p1SmallGet(idx2) > curTotalRem) {
          continue;
        }
      }

      p1Path[depth] = m;
      searchB(
        nT, nF, nS,
        nT1, nF1, nS1,
        nT2, nF2, nS2,
        nCp, e4eMove[eBase + m],
        nRem, (m / 3) | 0, depth + 1,
      );
      if ((stopOnFirstInCap && foundInCap) || aLen + curBLen > effectiveCap) return;
      if (work >= curLimit && job.bestSolution !== null) return;
    }
  }

  // Zero-allocation inside-out generation of premoves A = aPathRev[aLen-1] * ... * aPathRev[0]
  function genA(depth: number, lastFace: number): void {
    if (work >= curLimit && job.bestSolution !== null) return;
    if ((stopOnFirstInCap && foundInCap) || aLen + minB > effectiveCap) return;
    const prevC = depth * 8;
    const prevE = depth * 12;
    const row = lastFace + 1;

    if (depth === aLen - 1) {
      const bLim = Math.min(maxB, effectiveCap - aLen);
      work += bLim >= 9 ? 4 : bLim === 8 ? 2 : 1;
      const remTotal = effectiveCap - aLen;
      const ngOff = row * 8;
      const ngLen = NEXT_NONG1_LEN[row];
      for (let i = 0; i < ngLen; i++) {
        const m = NEXT_NONG1[ngOff + i];
        const mcB = m * 8;
        const meB = m * 12;

        let tw = 0;
        for (let j = 0; j < 7; j++) {
          tw = tw * 3 + ADD3[MV_CO[mcB + stackCp[prevC + j]] + stackCo[prevC + j]];
        }
        let comb = 0;
        let k = 0;
        for (let j = 0; j < 12; j++) {
          if (MV_EP[meB + stackEp[prevE + j]] >= 8) {
            k++;
            comb += BINOM_FLAT[j * 5 + k];
          }
        }
        const sl = 494 - comb;
        if (bLim <= 7 && pruneTwistSlice[tw * N_SLICE + sl] > bLim) continue;

        let fl = 0;
        for (let j = 0; j < 11; j++) {
          fl = (fl << 1) | (MV_EO[meB + stackEp[prevE + j]] ^ stackEo[prevE + j]);
        }
        if (bLim <= 7 && pruneFlipSlice[fl * N_SLICE + sl] > bLim) continue;

        let p1Lb = 0;
        if (bLim < 10) {
          const cs = fs2ClassSym[fl * N_SLICE + sl];
          const idx = (cs >>> 4) * N_TWIST + twistConj[tw * 16 + (cs & 15)];
          const c2 = (pruneP1[idx >> 2] >> ((idx & 3) << 1)) & 3;
          p1Lb = c2 === 0 ? (bLim <= 6 ? p1SmallGet(idx) : 0) : c2 + 7;
          if (p1Lb > bLim) continue;
        }

        const nxtC = prevC + 8;
        const nxtE = prevE + 12;
        for (let j = 0; j < 8; j++) stackCp[nxtC + j] = MV_CP[mcB + stackCp[prevC + j]];
        const cp = encodePermOff(stackCp, nxtC, 8);
        if (remTotal <= 10 && getCornerHeuristic(cp, tw) > remTotal) continue;

        aPathRev[depth] = m;
        applyLeftMovesFast(curOri.r1, aLen, MOVE_ROT1, tmpCp1, tmpCo1, tmpEp1, tmpEo1);
        const t1 = getTwist(tmpCo1);
        const f1 = getFlip(tmpEo1);
        const s1 = getSlice(tmpEp1);
        if (remTotal < 10 && getP1Heuristic(t1, f1, s1) > remTotal) continue;

        applyLeftMovesFast(curOri.r2, aLen, MOVE_ROT2, tmpCp2, tmpCo2, tmpEp2, tmpEo2);
        const t2 = getTwist(tmpCo2);
        const f2 = getFlip(tmpEo2);
        const s2 = getSlice(tmpEp2);
        if (remTotal < 10 && getP1Heuristic(t2, f2, s2) > remTotal) continue;

        for (let j = 0; j < 12; j++) stackEp[nxtE + j] = MV_EP[meB + stackEp[prevE + j]];
        const e4e = getEdge4Off(stackEp, nxtE, 8, true);
        curStartU4e = getEdge4Off(stackEp, nxtE, 0, false);
        curStartD4e = getEdge4Off(stackEp, nxtE, 4, false);

        const bStart = p1Lb > minB ? p1Lb : minB;
        for (let b = bStart; b <= maxB && aLen + b <= effectiveCap; b++) {
          curBLen = b;
          searchB(tw, fl, sl, t1, f1, s1, t2, f2, s2, cp, e4e, b, -1, 0);
          if ((stopOnFirstInCap && foundInCap) || (work >= curLimit && job.bestSolution !== null)) return;
        }
      }
      return;
    }

    const nxtC = prevC + 8;
    const nxtE = prevE + 12;
    const mOff = row * 18;
    const mLen = NEXT_LEN_P1[row];
    for (let k = 0; k < mLen; k++) {
      const m = NEXT_MOVES_P1[mOff + k];
      const mcB = m * 8;
      const meB = m * 12;
      for (let j = 0; j < 8; j++) {
        const p = stackCp[prevC + j];
        stackCp[nxtC + j] = MV_CP[mcB + p];
        stackCo[nxtC + j] = ADD3[MV_CO[mcB + p] + stackCo[prevC + j]];
      }
      for (let j = 0; j < 12; j++) {
        const e = stackEp[prevE + j];
        stackEp[nxtE + j] = MV_EP[meB + e];
        stackEo[nxtE + j] = MV_EO[meB + e] ^ stackEo[prevE + j];
      }
      aPathRev[depth] = m;
      genA(depth + 1, (m / 3) | 0);
      if ((stopOnFirstInCap && foundInCap) || (work >= curLimit && job.bestSolution !== null)) return;
    }
  }

  let completed = true;
  if (aLen === 0) {
    // Depth-outer across orientations for standard a=0 search
    for (let b = minB; b <= maxB && b <= effectiveCap; b++) {
      if (stopOnFirstInCap && foundInCap) break;
      if (work >= budget && job.bestSolution !== null) {
        completed = false;
        break;
      }
      curBLen = b;
      for (let oi = 0; oi < 6; oi++) {
        const ori = job.orientations[oi];
        if (ori.minD1 > b) continue;
        if ((stopOnFirstInCap && foundInCap) || b > effectiveCap) break;
        if (work >= budget && job.bestSolution !== null) {
          completed = false;
          break;
        }
        const remBudget = budget - work;
        const share = Math.max(1, Math.floor(remBudget / (6 - oi)));
        curLimit = work + share;
        curOri = ori;
        curStartU4e = ori.u4e;
        curStartD4e = ori.d4e;
        searchB(
          ori.twist, ori.flip, ori.slice,
          ori.t1, ori.f1, ori.s1,
          ori.t2, ori.f2, ori.s2,
          ori.cp, ori.e4e, b, -1, 0,
        );
        if (work >= curLimit && !(stopOnFirstInCap && foundInCap) && b <= effectiveCap) {
          completed = false;
        }
      }
    }
  } else {
    // Single-pass genA per orientation across all b in [minB..maxB]
    for (let oi = 0; oi < 6; oi++) {
      if ((stopOnFirstInCap && foundInCap) || aLen + minB > effectiveCap) break;
      if (work >= budget && job.bestSolution !== null) {
        completed = false;
        break;
      }
      const remBudget = budget - work;
      const share = Math.min(remBudget, Math.max(1, Math.floor((remBudget * 3) / (2 * (6 - oi)))));
      curLimit = work + share;
      curOri = job.orientations[oi];
      stackCp.set(curOri.c.cp, 0);
      stackCo.set(curOri.c.co, 0);
      stackEp.set(curOri.c.ep, 0);
      stackEo.set(curOri.c.eo, 0);
      genA(0, -1);
      if (work >= curLimit && !(stopOnFirstInCap && foundInCap) && aLen + minB <= effectiveCap) {
        completed = false;
      }
    }
  }

  if (completed && splitKey >= 0 && !(stopOnFirstInCap && foundInCap)) {
    const prev = job.doneSplitCap.get(splitKey) ?? -1;
    if (initialCap > prev) job.doneSplitCap.set(splitKey, initialCap);
  }

  job.nodesUsed += work;
  return { work, completed };
}

// ---------------------------------------------------------------------------
// 8. Entry point — 4-Stage Deterministic NISS Global Budget Scheduler
// ---------------------------------------------------------------------------

function main(): void {
  initMoveAndSymTables();
  initPruningTables();

  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();

  const jobs: CubeJob[] = [];
  for (const id of ids) {
    const facelets = readFileSync(join(inputDir, id, 'cube.txt'), 'utf8').trim();
    jobs.push(createCubeJob(id, parseFacelets(facelets)));
  }

  // Deterministic global work cap across the entire set (~34-39s locally, safe margin under 60s)
  const TOTAL_BUDGET = jobs.length * 2_400_000;
  let globalUsed = 0;

  // Stage 1: Standard two-phase d1 = 0..12 (a = 0) on every cube.
  // Guarantees every cube has a valid solution rapidly (~1.5-2.5M work total).
  for (const job of jobs) {
    const res = searchNiss(job, 0, 0, 12, 29, 800_000, false);
    globalUsed += res.work;
    if (job.bestSolution === null) {
      const fb = searchNiss(job, 0, 0, 12, 34, Number.MAX_SAFE_INTEGER, true);
      globalUsed += fb.work;
    }
  }

  // Stage 2: Fast NISS d1Tot <= 12 (a = 1..5, single pass per a) on cubes with bestLen >= 17.
  // Covers every cyclic G1-block offset with tiny tree size (~2-4M work total),
  // reserving budget for deeper d1 = 13/14 search on harder cubes.
  if (globalUsed < TOTAL_BUDGET) {
    const s2Jobs = jobs
      .filter((j) => j.bestLen >= 17)
      .sort((a, b) => (b.bestLen - a.bestLen) || (a.id < b.id ? -1 : 1));
    for (const job of s2Jobs) {
      if (globalUsed >= TOTAL_BUDGET) break;
      for (let a = 1; a <= 4; a++) {
        if (globalUsed >= TOTAL_BUDGET || job.bestLen < 17) break;
        const cap = Math.min(job.bestLen - 1, 18);
        const share = Math.min(400_000, TOTAL_BUDGET - globalUsed);
        const res = searchNiss(job, a, 0, 12 - a, cap, share, false);
        globalUsed += res.work;
      }
      if (globalUsed < TOTAL_BUDGET && job.bestLen >= 17) {
        const cap = Math.min(job.bestLen - 1, 18);
        const share = Math.min(400_000, TOTAL_BUDGET - globalUsed);
        const res = searchNiss(job, 5, 0, 7, cap, share, false);
        globalUsed += res.work;
      }
    }
  }

  // Optimal NISS split ordering by smallest tree size + lowest premove overhead:
  // a = 2, 3, 4, 5 are ~35% smaller than a = 0 because both A and B end on non-G1 boundaries.
  const SPLIT_ORDER_13 = [2, 3, 4, 5, 1, 0];
  const SPLIT_ORDER_14 = [2, 3, 4, 5, 1, 0];

  // Stage 3a: NISS d1Tot = 13 on all cubes still >= 18 moves.
  // For 18-move cubes (cap=17), all 6 splits exhaust in ~3.5-5.5M work;
  // for >= 19 cubes, cap=18 drops directly to <= 18 and tightens effectiveCap automatically.
  if (globalUsed < TOTAL_BUDGET) {
    const s3aJobs = jobs
      .filter((j) => j.bestLen >= 18)
      .sort((a, b) => (b.bestLen - a.bestLen) || (a.id < b.id ? -1 : 1));
    let s3aPool = Math.floor((TOTAL_BUDGET - globalUsed) * 0.65);
    for (let i = 0; i < s3aJobs.length; i++) {
      const job = s3aJobs[i];
      if (globalUsed >= TOTAL_BUDGET || s3aPool <= 0) break;
      const cubeShare = Math.min(
        5_500_000,
        Math.max(1, Math.floor((s3aPool / (s3aJobs.length - i)) * 1.4)),
        s3aPool,
        TOTAL_BUDGET - globalUsed,
      );
      let cubeUsed = 0;
      for (let ai = 0; ai < SPLIT_ORDER_13.length; ai++) {
        if (cubeUsed >= cubeShare || globalUsed >= TOTAL_BUDGET || job.bestLen <= 16) break;
        const a = SPLIT_ORDER_13[ai];
        const cap = Math.min(job.bestLen - 1, 18);
        const perSplitCap = cap >= 18 ? 1_000_000 : 1_500_000;
        const aShare = Math.min(perSplitCap, cubeShare - cubeUsed, TOTAL_BUDGET - globalUsed);
        const res = searchNiss(job, a, 13 - a, 13 - a, cap, aShare, false);
        cubeUsed += res.work;
        globalUsed += res.work;
        s3aPool -= res.work;
      }
    }
  }

  // Stage 3b: NISS d1Tot = 13 on cubes at 17 moves (cap = 16).
  // If any >= 18 cube remains for Stage 4, reserve >= 70% of remaining budget for Stage 4.
  if (globalUsed < TOTAL_BUDGET) {
    const hasHardLeft = jobs.some((j) => j.bestLen >= 18);
    const s3bJobs = jobs
      .filter((j) => j.bestLen === 17)
      .sort((a, b) => (a.id < b.id ? -1 : 1));
    let s3bPool = Math.floor((TOTAL_BUDGET - globalUsed) * (hasHardLeft ? 0.30 : 0.75));
    for (let i = 0; i < s3bJobs.length; i++) {
      const job = s3bJobs[i];
      if (globalUsed >= TOTAL_BUDGET || s3bPool <= 0) break;
      const cubeShare = Math.min(
        1_600_000,
        Math.max(1, Math.floor(s3bPool / (s3bJobs.length - i))),
        s3bPool,
        TOTAL_BUDGET - globalUsed,
      );
      let cubeUsed = 0;
      for (let ai = 0; ai < SPLIT_ORDER_13.length; ai++) {
        if (cubeUsed >= cubeShare || globalUsed >= TOTAL_BUDGET || job.bestLen <= 16) break;
        const a = SPLIT_ORDER_13[ai];
        const aShare = Math.min(
          Math.max(1, Math.floor(((cubeShare - cubeUsed) * 3) / (2 * (SPLIT_ORDER_13.length - ai)))),
          cubeShare - cubeUsed,
          TOTAL_BUDGET - globalUsed,
        );
        const res = searchNiss(job, a, 13 - a, 13 - a, 16, aShare, true);
        cubeUsed += res.work;
        globalUsed += res.work;
        s3bPool -= res.work;
      }
    }
  }

  // Stage 4: Deep NISS d1Tot = 14 spending remaining budget on cubes still >= 18.
  // Weights >= 19 cubes 3x higher than 18-move cubes; on >= 19 cubes tries fast cap = 16 first
  // (2.5M/split) before cap = 17 (5.5M/split) and cap = 18 rescue.
  if (globalUsed < TOTAL_BUDGET) {
    const s4Jobs = jobs
      .filter((j) => j.bestLen >= 18)
      .sort((a, b) => (b.bestLen - a.bestLen) || (a.id < b.id ? -1 : 1));
    const wOf = (len: number): number => (len >= 19 ? 3 : 1);
    let remWeight = 0;
    for (const j of s4Jobs) remWeight += wOf(j.bestLen);

    for (let i = 0; i < s4Jobs.length; i++) {
      const job = s4Jobs[i];
      if (globalUsed >= TOTAL_BUDGET || remWeight <= 0) break;
      const w = wOf(job.bestLen);
      const remPool = TOTAL_BUDGET - globalUsed;
      const cubeShare = Math.min(remPool, Math.max(1, Math.floor((remPool * w) / remWeight)));
      remWeight -= w;
      let cubeUsed = 0;

      // Fast cap = 16 pass on any cube still >= 19 (tree is ~6x smaller than cap = 17)
      if (job.bestLen >= 19) {
        for (let ai = 0; ai < 3; ai++) {
          if (cubeUsed >= cubeShare || globalUsed >= TOTAL_BUDGET || job.bestLen <= 16) break;
          const a = SPLIT_ORDER_14[ai];
          const aShare = Math.min(2_500_000, cubeShare - cubeUsed, TOTAL_BUDGET - globalUsed);
          const res = searchNiss(job, a, 14 - a, 14 - a, 16, aShare, true);
          cubeUsed += res.work;
          globalUsed += res.work;
        }
      }

      // Main cap = 17 pass giving each split enough budget to search all 6 orientations cleanly
      for (let ai = 0; ai < SPLIT_ORDER_14.length; ai++) {
        if (cubeUsed >= cubeShare || globalUsed >= TOTAL_BUDGET || job.bestLen <= 17) break;
        const a = SPLIT_ORDER_14[ai];
        const aShare = Math.min(5_500_000, cubeShare - cubeUsed, TOTAL_BUDGET - globalUsed);
        const res = searchNiss(job, a, 14 - a, 14 - a, 17, aShare, true);
        cubeUsed += res.work;
        globalUsed += res.work;
      }

      // If still >= 19, rescue at cap = 18
      if (job.bestLen >= 19 && cubeUsed < cubeShare && globalUsed < TOTAL_BUDGET) {
        for (let ai = 0; ai < SPLIT_ORDER_14.length; ai++) {
          if (cubeUsed >= cubeShare || globalUsed >= TOTAL_BUDGET || job.bestLen <= 18) break;
          const a = SPLIT_ORDER_14[ai];
          const aShare = Math.min(cubeShare - cubeUsed, TOTAL_BUDGET - globalUsed);
          const res = searchNiss(job, a, 14 - a, 14 - a, 18, aShare, true);
          cubeUsed += res.work;
          globalUsed += res.work;
        }
      }
    }
  }

  // Stage 4b: If budget still remains, refine any remaining 17-move cubes at d1Tot = 14 (cap = 16).
  if (globalUsed < TOTAL_BUDGET) {
    const s4bJobs = jobs
      .filter((j) => j.bestLen === 17)
      .sort((a, b) => (a.id < b.id ? -1 : 1));
    for (let i = 0; i < s4bJobs.length; i++) {
      const job = s4bJobs[i];
      if (globalUsed >= TOTAL_BUDGET) break;
      const remPool = TOTAL_BUDGET - globalUsed;
      const cubeShare = Math.max(1, Math.floor(remPool / (s4bJobs.length - i)));
      let cubeUsed = 0;
      for (let ai = 0; ai < SPLIT_ORDER_14.length; ai++) {
        if (cubeUsed >= cubeShare || globalUsed >= TOTAL_BUDGET || job.bestLen <= 16) break;
        const a = SPLIT_ORDER_14[ai];
        const aShare = Math.min(2_500_000, cubeShare - cubeUsed, TOTAL_BUDGET - globalUsed);
        const res = searchNiss(job, a, 14 - a, 14 - a, 16, aShare, true);
        cubeUsed += res.work;
        globalUsed += res.work;
      }
    }
  }

  // Verify and write every solution
  for (const job of jobs) {
    const sol = job.bestSolution ?? [];
    if (!isSolvedCubie(applyMoves(job.origCube, sol))) {
      throw new Error(`Verification failed on ${job.id}`);
    }
    mkdirSync(join(outputDir, job.id), { recursive: true });
    writeFileSync(join(outputDir, job.id, 'solution.txt'), formatMoves(sol) + '\n', 'utf8');
  }
}

main();
