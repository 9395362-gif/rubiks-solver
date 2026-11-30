// Two-phase (Kociemba) Rubik's Cube solver in erasable TypeScript for Node 22.
// Written from scratch:
//  - Cubie model + 120-degree axis rotations for 6-orientation search (3 axes x normal/inverse)
//  - 16-fold D4h symmetry reduction for compact 2-bit deep pruning tables + exact small-depth hash tables:
//      * Phase 1: flipSliceSym (64,430) x twist (2,187), 2-bit (35.2 MB), exact 0..8 (lb >= 9)
//      * Phase 2: cpSym (2,768) x udep (40,320), 2-bit (27.9 MB), exact 0..10 (lb >= 11)
//      * Plus exact L2-resident pairwise tables (twist*slice, flip*slice, cp*sp, udep*sp)
//  - Incremental corner-permutation & slice-edge tracking during Phase 1
//  - Two-stage deterministic global node budget scheduler across all cubes (never uses clock or randomness)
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

const P2_MOVES = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];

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

function decodePerm(code: number, n: number, out: Uint8Array): void {
  const digits = new Uint8Array(n);
  for (let i = n - 1; i >= 0; i--) {
    const base = n - i;
    digits[i] = code % base;
    code = (code / base) | 0;
  }
  const used = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    let cnt = digits[i];
    let val = 0;
    while (true) {
      if (!used[val]) {
        if (cnt === 0) break;
        cnt--;
      }
      val++;
    }
    used[val] = 1;
    out[i] = val;
  }
}

function getSlice(ep: Uint8Array): number {
  let comb = 0;
  let k = 0;
  for (let j = 0; j < 12; j++) {
    if (ep[j] >= 8) {
      k++;
      comb += BINOM[j][k];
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

function getEdge4(ep: Uint8Array, base: number, invertComb: boolean): number {
  let comb = 0;
  let k = 0;
  const sub = new Uint8Array(4);
  for (let j = 0; j < 12; j++) {
    const e = ep[j];
    if (e >= base && e < base + 4) {
      sub[k] = e - base;
      k++;
      comb += BINOM[j][k];
    }
  }
  if (invertComb) comb = 494 - comb;
  return comb * 24 + encodePerm(sub, 4);
}

function setEdge4(ep: Uint8Array, idx: number, base: number, invertComb: boolean): void {
  let comb = (idx / 24) | 0;
  const permIdx = idx % 24;
  if (invertComb) comb = 494 - comb;
  const sub = new Uint8Array(4);
  decodePerm(permIdx, 4, sub);

  ep.fill(255);
  let k = 4;
  for (let j = 11; j >= 0 && k > 0; j--) {
    if (comb >= BINOM[j][k]) {
      comb -= BINOM[j][k];
      k--;
      ep[j] = base + sub[k];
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
  for (let uComb = 0; uComb < 70; uComb++) {
    const isU = new Uint8Array(8);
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

  const uc = createSolvedCubie();
  const cpConj = new Uint16Array(N_CP * 16);
  for (let i = 0; i < N_CP; i++) {
    decodePerm(i, 8, uc.cp);
    for (let k = 0; k < 8; k++) uc.ep[k] = uc.cp[k];
    for (let s = 0; s < 16; s++) {
      const cc = conjugateCubie(uc, s);
      cpConj[i * 16 + s] = encodePerm(cc.cp, 8);
      udepConj[i * 16 + s] = encodePerm(cc.ep.subarray(0, 8), 8);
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
// 5. Pruning Tables (Pairwise + 2-bit Symmetry-Reduced BFS + Small-Depth Hash)
// ---------------------------------------------------------------------------

const pruneTwistSlice = new Uint8Array(N_TWIST * N_SLICE);
const pruneFlipSlice = new Uint8Array(N_FLIP * N_SLICE);
const pruneCpSp = new Uint8Array(N_CP * N_SP);
const pruneUdepSp = new Uint8Array(N_UDEP * N_SP);

// 2-bit packed deep tables (better cache footprint: 35.2 MB + 27.9 MB)
let pruneP1 = new Uint8Array(0); // 0 => dist<=6, 1 => 7, 2 => 8, 3 => >=9
let pruneP2 = new Uint8Array(0); // 0 => dist<=8, 1 => 9, 2 => 10, 3 => >=11

// Exact small-depth open-addressed hash tables for P1 (dist <= 6, ~74.7K entries)
// and P2 (dist <= 8, ~149.3K entries).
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

function buildDeepPruneP1(): void {
  const totalStates = nFsClasses * N_TWIST;
  pruneP1 = new Uint8Array((totalStates + 3) >> 2);
  pruneP1.fill(0xff); // 3 => dist >= 9

  const set2 = (idx: number, val: number): void => {
    const b = idx >> 2;
    const sh = (idx & 3) << 1;
    pruneP1[b] = (pruneP1[b] & ~(3 << sh)) | (val << sh);
  };

  set2(0, 0);
  p1SmallSet(0, 0);
  let curFrontier = new Int32Array(1);
  curFrontier[0] = 0;

  const MAX_EXACT = 8;
  for (let depth = 0; depth < MAX_EXACT; depth++) {
    const nextDepth = depth + 1;
    const code2 = nextDepth <= 6 ? 0 : nextDepth - 6;
    const storeNext = nextDepth < MAX_EXACT;
    let cap = storeNext ? Math.min(totalStates, Math.max(64, curFrontier.length * 14)) : 0;
    let nextFrontier = storeNext ? new Int32Array(cap) : new Int32Array(0);
    let nextLen = 0;

    const curLen = curFrontier.length;
    for (let i = 0; i < curLen; i++) {
      const state = curFrontier[i];
      const cls = (state / N_TWIST) | 0;
      const twist = state - cls * N_TWIST;
      const rawFs = fsClass2Raw[cls];
      const flip = (rawFs / N_SLICE) | 0;
      const slice = rawFs - flip * N_SLICE;

      const tBase = twist * 18;
      const fBase = flip * 18;
      const sBase = slice * 18;

      for (let m = 0; m < 18; m++) {
        const nFl = flipMove[fBase + m];
        const nSl = sliceMove[sBase + m];
        const nCs = fs2ClassSym[nFl * N_SLICE + nSl];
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
    for (let i = 0; i < seq.length; i++) {
      const f = (seq[i] / 3) | 0;
      const p = seq[i] % 3;
      seq[i] = f * 3 + (2 - p);
    }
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
// 7. Resumable 6-Orientation Two-Phase Cube Solver
// ---------------------------------------------------------------------------

const CAN_FOLLOW_P1 = new Uint8Array(7 * 18);
for (let lf = -1; lf < 6; lf++) {
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    const ok = lf === -1 || (f !== lf && f !== lf - 3);
    CAN_FOLLOW_P1[(lf + 1) * 18 + m] = ok ? 1 : 0;
  }
}

const P2_FACE = new Uint8Array(P2_MOVES.map((m) => (m / 3) | 0));
const CAN_FOLLOW_P2 = new Uint8Array(7 * 10);
for (let lf = -1; lf < 6; lf++) {
  for (let mi = 0; mi < 10; mi++) {
    const f = P2_FACE[mi];
    const ok = lf === -1 || (f !== lf && f !== lf - 3);
    CAN_FOLLOW_P2[(lf + 1) * 10 + mi] = ok ? 1 : 0;
  }
}

const NON_G1_MOVES = [3, 5, 6, 8, 12, 14, 15, 17];

interface OrientationState {
  axis: number;
  isInv: boolean;
  twist: number;
  flip: number;
  slice: number;
  // Secondary axis Phase 1 coordinates (for 3-axis optimal pruning when totalRem <= 8)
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

function getP1Heuristic(twist: number, flip: number, slice: number): number {
  const cs = fs2ClassSym[flip * N_SLICE + slice];
  const idx = (cs >>> 4) * N_TWIST + twistConj[twist * 16 + (cs & 15)];
  const c2 = (pruneP1[idx >> 2] >> ((idx & 3) << 1)) & 3;
  return c2 === 0 ? p1SmallGet(idx) : c2 + 6;
}

function getP2DeepHeuristic(cp: number, udep: number): number {
  const cs = cp2ClassSym[cp];
  const idx = (cs >>> 4) * N_UDEP + udepConj[udep * 16 + (cs & 15)];
  const c2 = (pruneP2[idx >> 2] >> ((idx & 3) << 1)) & 3;
  return c2 === 0 ? p2SmallGet(idx) : c2 + 8;
}

function makeOrientation(c: Cubie, cRot1: Cubie, cRot2: Cubie, axis: number, isInv: boolean): OrientationState {
  const twist = getTwist(c.co);
  const flip = getFlip(c.eo);
  const e4e = getEdge4(c.ep, 8, true);
  const slice = (e4e / 24) | 0;
  const t1 = getTwist(cRot1.co);
  const f1 = getFlip(cRot1.eo);
  const s1 = getSlice(cRot1.ep);
  const t2 = getTwist(cRot2.co);
  const f2 = getFlip(cRot2.eo);
  const s2 = getSlice(cRot2.ep);
  const u4e = getEdge4(c.ep, 0, false);
  const d4e = getEdge4(c.ep, 4, false);
  const cp = encodePerm(c.cp, 8);
  const minD1 = getP1Heuristic(twist, flip, slice);
  return { axis, isInv, twist, flip, slice, t1, f1, s1, t2, f2, s2, e4e, u4e, d4e, cp, minD1 };
}

interface CubeJob {
  id: string;
  origCube: Cubie;
  orientations: OrientationState[];
  bestSolution: number[] | null;
  bestLen: number;
  nodesUsed: number;
  provenLowerBound: number; // proven optimal distance is >= provenLowerBound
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
  // Initial 3-axis lower bound from all 3 axes of the starting cube
  const lb = Math.max(orientations[0].minD1, orientations[2].minD1, orientations[4].minD1);
  return {
    id,
    origCube,
    orientations,
    bestSolution: null,
    bestLen: 30,
    nodesUsed: 0,
    provenLowerBound: lb,
  };
}

const p1Path = new Int32Array(20);
const p2Path = new Int32Array(20);

// Search a CubeJob for a solution of length <= capLen, over Phase 1 depths [minD1..maxD1],
// within a deterministic node budget `budget`.
// Returns { nodes, completed }: completed=true means every depth in [minD1..maxD1] across
// all 6 orientations finished without hitting `budget` (so if no <= capLen solution was found
// and minD1..maxD1 covered all possible Phase 1 depths, optimal > capLen is proven!).
function searchWithCap(
  job: CubeJob,
  minD1: number,
  maxD1: number,
  capLen: number,
  budget: number,
  stopOnFirstInCap: boolean,
): { nodes: number; completed: boolean } {
  let effectiveCap = Math.min(capLen, job.bestLen - 1);
  if (effectiveCap < job.provenLowerBound || minD1 > maxD1 || minD1 > effectiveCap) {
    return { nodes: 0, completed: true };
  }

  let nodes = 0;
  let curLimit = budget;
  let curOri: OrientationState = job.orientations[0];
  let curD1 = minD1;
  let foundInCap = false;

  function searchP2(cp: number, udep: number, sp: number, rem: number, lastFace: number, depth: number): boolean {
    if (rem === 0) return cp === 0 && udep === 0 && sp === 0;

    nodes++;
    if (nodes >= curLimit && job.bestSolution !== null) return false;

    const cpBase = cp * 10;
    const udBase = udep * 10;
    const spBase = sp * 10;
    const allowBase = (lastFace + 1) * 10;
    const nRem = rem - 1;

    for (let mi = 0; mi < 10; mi++) {
      if (!CAN_FOLLOW_P2[allowBase + mi]) continue;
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
      if (nodes >= curLimit && job.bestSolution !== null) return false;
    }
    return false;
  }

  function recordSolution(d1: number, d2: number): void {
    const raw = new Array<number>(d1 + d2);
    for (let i = 0; i < d1; i++) raw[i] = p1Path[i];
    for (let i = 0; i < d2; i++) raw[d1 + i] = p2Path[i];
    const cand = transformSolutionToOriginal(raw, curOri.axis, curOri.isInv);
    if (cand.length < job.bestLen && isSolvedCubie(applyMoves(job.origCube, cand))) {
      job.bestSolution = cand;
      job.bestLen = cand.length;
      if (cand.length <= capLen) foundInCap = true;
      if (cand.length - 1 < effectiveCap) effectiveCap = cand.length - 1;
    }
  }

  function tryPhase2(d1: number, lastFace: number, cp: number, sp: number): void {
    const maxD2 = effectiveCap - d1;
    if (maxD2 < 0) return;

    const lb1 = pruneCpSp[cp * N_SP + sp];
    if (lb1 > maxD2) return;

    let u4e = curOri.u4e;
    let d4e = curOri.d4e;
    for (let i = 0; i < d1; i++) {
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
          recordSolution(d1, 0);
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
          recordSolution(d1, d2);
          return;
        }
        if (nodes >= curLimit && job.bestSolution !== null) return;
      }
      if (nodes >= curLimit && job.bestSolution !== null) return;
    }
  }

  function searchP1(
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
    if (nodes >= curLimit && job.bestSolution !== null) return;
    if (stopOnFirstInCap && foundInCap) return;
    if (curD1 > effectiveCap) return;

    if (rem === 0) {
      if (twist === 0 && flip === 0 && slice === 0) {
        tryPhase2(curD1, lastFace, cp, e4e);
      }
      return;
    }

    // For d1 <= 12, avoid passing through G1 early (already searched at smaller d1).
    // For d1 >= 13, allow transient G1 visits so the optimal proof is 100% complete.
    if (curD1 <= 12 && twist === 0 && flip === 0 && slice === 0) return;

    nodes++;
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
    const allowBase = (lastFace + 1) * 18;
    const nRem = rem - 1;

    if (nRem === 0) {
      for (let i = 0; i < 8; i++) {
        const m = NON_G1_MOVES[i];
        if (!CAN_FOLLOW_P1[allowBase + m]) continue;
        if (twistMove[tBase + m] !== 0) continue;
        if (flipMove[fBase + m] !== 0) continue;
        if (sliceMove[sBase + m] !== 0) continue;

        const curTotalRem = effectiveCap - 1 - depth;
        if (curTotalRem < 0) return;
        if (curTotalRem < 9) {
          const m1 = MOVE_ROT1[m];
          const nT1 = twistMove[t1Base + m1];
          const nS1 = sliceMove[s1Base + m1];
          if (curTotalRem <= 6 && pruneTwistSlice[nT1 * N_SLICE + nS1] > curTotalRem) continue;
          const nF1 = flipMove[f1Base + m1];
          if (curTotalRem <= 6 && pruneFlipSlice[nF1 * N_SLICE + nS1] > curTotalRem) continue;
          const cs1 = fs2ClassSym[nF1 * N_SLICE + nS1];
          const idx1 = (cs1 >>> 4) * N_TWIST + twistConj[nT1 * 16 + (cs1 & 15)];
          const c21 = (pruneP1[idx1 >> 2] >> ((idx1 & 3) << 1)) & 3;
          if (c21 !== 0) {
            if (c21 + 6 > curTotalRem) continue;
          } else if (curTotalRem < 6 && p1SmallGet(idx1) > curTotalRem) {
            continue;
          }

          const m2 = MOVE_ROT2[m];
          const nT2 = twistMove[t2Base + m2];
          const nS2 = sliceMove[s2Base + m2];
          if (curTotalRem <= 6 && pruneTwistSlice[nT2 * N_SLICE + nS2] > curTotalRem) continue;
          const nF2 = flipMove[f2Base + m2];
          if (curTotalRem <= 6 && pruneFlipSlice[nF2 * N_SLICE + nS2] > curTotalRem) continue;
          const cs2 = fs2ClassSym[nF2 * N_SLICE + nS2];
          const idx2 = (cs2 >>> 4) * N_TWIST + twistConj[nT2 * 16 + (cs2 & 15)];
          const c22 = (pruneP1[idx2 >> 2] >> ((idx2 & 3) << 1)) & 3;
          if (c22 !== 0) {
            if (c22 + 6 > curTotalRem) continue;
          } else if (curTotalRem < 6 && p1SmallGet(idx2) > curTotalRem) {
            continue;
          }
        }
        p1Path[depth] = m;
        tryPhase2(curD1, (m / 3) | 0, cpMove[cpBase + m], e4eMove[eBase + m]);
        if ((stopOnFirstInCap && foundInCap) || curD1 > effectiveCap) return;
        if (nodes >= curLimit && job.bestSolution !== null) return;
      }
      return;
    }

    for (let m = 0; m < 18; m++) {
      if (!CAN_FOLLOW_P1[allowBase + m]) continue;
      const nT = twistMove[tBase + m];
      const nS = sliceMove[sBase + m];
      const nF = flipMove[fBase + m];

      if (nRem < 9) {
        if (nRem <= 6 && pruneTwistSlice[nT * N_SLICE + nS] > nRem) continue;
        if (nRem <= 6 && pruneFlipSlice[nF * N_SLICE + nS] > nRem) continue;
        const cs = fs2ClassSym[nF * N_SLICE + nS];
        const idx = (cs >>> 4) * N_TWIST + twistConj[nT * 16 + (cs & 15)];
        const c2 = (pruneP1[idx >> 2] >> ((idx & 3) << 1)) & 3;
        if (c2 !== 0) {
          if (c2 + 6 > nRem) continue;
        } else if (nRem < 6 && p1SmallGet(idx) > nRem) {
          continue;
        }
      }

      const m1 = MOVE_ROT1[m];
      const nT1 = twistMove[t1Base + m1];
      const nF1 = flipMove[f1Base + m1];
      const nS1 = sliceMove[s1Base + m1];

      const curTotalRem = effectiveCap - 1 - depth;
      if (curTotalRem < 9) {
        if (curTotalRem <= 6 && pruneTwistSlice[nT1 * N_SLICE + nS1] > curTotalRem) continue;
        if (curTotalRem <= 6 && pruneFlipSlice[nF1 * N_SLICE + nS1] > curTotalRem) continue;
        const cs1 = fs2ClassSym[nF1 * N_SLICE + nS1];
        const idx1 = (cs1 >>> 4) * N_TWIST + twistConj[nT1 * 16 + (cs1 & 15)];
        const c21 = (pruneP1[idx1 >> 2] >> ((idx1 & 3) << 1)) & 3;
        if (c21 !== 0) {
          if (c21 + 6 > curTotalRem) continue;
        } else if (curTotalRem < 6 && p1SmallGet(idx1) > curTotalRem) {
          continue;
        }
      }

      const m2 = MOVE_ROT2[m];
      const nT2 = twistMove[t2Base + m2];
      const nF2 = flipMove[f2Base + m2];
      const nS2 = sliceMove[s2Base + m2];

      if (curTotalRem < 9) {
        if (curTotalRem <= 6 && pruneTwistSlice[nT2 * N_SLICE + nS2] > curTotalRem) continue;
        if (curTotalRem <= 6 && pruneFlipSlice[nF2 * N_SLICE + nS2] > curTotalRem) continue;
        const cs2 = fs2ClassSym[nF2 * N_SLICE + nS2];
        const idx2 = (cs2 >>> 4) * N_TWIST + twistConj[nT2 * 16 + (cs2 & 15)];
        const c22 = (pruneP1[idx2 >> 2] >> ((idx2 & 3) << 1)) & 3;
        if (c22 !== 0) {
          if (c22 + 6 > curTotalRem) continue;
        } else if (curTotalRem < 6 && p1SmallGet(idx2) > curTotalRem) {
          continue;
        }
      }

      p1Path[depth] = m;
      searchP1(
        nT, nF, nS,
        nT1, nF1, nS1,
        nT2, nF2, nS2,
        cpMove[cpBase + m], e4eMove[eBase + m],
        nRem, (m / 3) | 0, depth + 1,
      );
      if ((stopOnFirstInCap && foundInCap) || curD1 > effectiveCap) return;
      if (nodes >= curLimit && job.bestSolution !== null) return;
    }
  }

  let completed = true;
  for (let d1 = minD1; d1 <= maxD1 && d1 <= effectiveCap; d1++) {
    if (stopOnFirstInCap && foundInCap) break;
    if (nodes >= budget && job.bestSolution !== null) {
      completed = false;
      break;
    }
    curD1 = d1;

    for (let oi = 0; oi < 6; oi++) {
      const ori = job.orientations[oi];
      if (ori.minD1 > d1) continue;
      if ((stopOnFirstInCap && foundInCap) || d1 > effectiveCap) break;
      if (nodes >= budget && job.bestSolution !== null) {
        completed = false;
        break;
      }
      const remBudget = budget - nodes;
      const share = Math.max(1, Math.floor(remBudget / (6 - oi)));
      curLimit = nodes + share;
      curOri = ori;
      searchP1(
        ori.twist, ori.flip, ori.slice,
        ori.t1, ori.f1, ori.s1,
        ori.t2, ori.f2, ori.s2,
        ori.cp, ori.e4e, d1, -1, 0,
      );
      if (nodes >= curLimit && !(stopOnFirstInCap && foundInCap) && d1 <= effectiveCap) {
        completed = false;
      }
    }
  }

  job.nodesUsed += nodes;
  return { nodes, completed };
}

// ---------------------------------------------------------------------------
// 8. Entry point — 3-Stage Depth-Ordered Deterministic Scheduler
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

  // Deterministic global work cap across the entire set (~25-29s locally, safe margin under 60s)
  const TOTAL_BUDGET = jobs.length * 2_400_000;
  let globalUsed = 0;

  // Stage 1: Exhaust Phase 1 depths d1 = 0..12 on every cube (~200-400K nodes/cube).
  // Guarantees every cube has a valid solution and completes d1 <= 12 with zero wasted work.
  for (const job of jobs) {
    const res = searchWithCap(job, 0, 12, 29, 800_000, false);
    globalUsed += res.nodes;
    if (job.bestSolution === null) {
      const fb = searchWithCap(job, 0, 12, 34, Number.MAX_SAFE_INTEGER, true);
      globalUsed += fb.nodes;
    }
  }

  // Stage 2: Search d1 = 13 cleanly (once per cube, no redundant re-searching!),
  // prioritizing cubes with the longest current solutions first.
  // Capping capLen at min(bestLen - 1, 18) activates 3-axis optimal pruning immediately.
  if (globalUsed < TOTAL_BUDGET) {
    const stage2Jobs = jobs
      .filter((j) => j.bestLen >= 16)
      .sort((a, b) => (b.bestLen - a.bestLen) || (a.id < b.id ? -1 : 1));
    let s2Rem = Math.floor((TOTAL_BUDGET - globalUsed) * 0.80);
    for (let i = 0; i < stage2Jobs.length; i++) {
      const job = stage2Jobs[i];
      if (globalUsed >= TOTAL_BUDGET || s2Rem <= 0) break;
      const cap = Math.min(job.bestLen - 1, 18);
      const maxForCube = job.bestLen >= 18 ? 3_500_000 : job.bestLen === 17 ? 2_000_000 : 600_000;
      const share = Math.min(
        maxForCube,
        Math.max(1, Math.floor(s2Rem / (stage2Jobs.length - i)) * 2),
        s2Rem,
        TOTAL_BUDGET - globalUsed,
      );
      const res = searchWithCap(job, 13, 13, cap, share, false);
      globalUsed += res.nodes;
      s2Rem -= res.nodes;
    }
  }

  // Stage 3: Spend all remaining budget on d1 = 14, focusing on cubes still at >= 17 moves.
  if (globalUsed < TOTAL_BUDGET) {
    const stage3Jobs = jobs
      .filter((j) => j.bestLen >= 17)
      .sort((a, b) => (b.bestLen - a.bestLen) || (a.id < b.id ? -1 : 1));
    const wOf = (len: number): number => (len >= 19 ? 20 : len === 18 ? 10 : 3);
    let remWeight = 0;
    for (const j of stage3Jobs) remWeight += wOf(j.bestLen);

    for (let i = 0; i < stage3Jobs.length; i++) {
      const job = stage3Jobs[i];
      if (globalUsed >= TOTAL_BUDGET || remWeight <= 0) break;
      const w = wOf(job.bestLen);
      const remPool = TOTAL_BUDGET - globalUsed;
      const share = Math.min(Math.max(1, Math.floor((remPool * w) / remWeight)), remPool);
      remWeight -= w;
      const cap = Math.min(job.bestLen - 1, 18);
      const res = searchWithCap(job, 14, 14, cap, share, false);
      globalUsed += res.nodes;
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
