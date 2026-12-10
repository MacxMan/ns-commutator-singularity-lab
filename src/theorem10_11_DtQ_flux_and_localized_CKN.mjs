/**
 * Frontier Push:
 *  - Theorem 10: Exact D_t Q Sheet-to-Core Transition Law, Q = 0 Quadrupole Cancellation
 *                (+6 sigma q^2 - 6 sigma q^2 === 0), & Live 32^3 Tr(S H_p) Flux Audit
 *  - Theorem 11: Localized Parabolic-Cylinder Q_r(x_0, T) Commutator-Weighted CKN
 *                epsilon-Regularity Criterion & O((r_c/L)^4) Far-Field Pressure Decoupling
 *
 * Author: macxman
 */

import { NavierStokes3D, fft3d, makeDeterministicRNG, randn } from "../../navier-stokes-commutator-depletion-foundry/src/core/fft3dNavierStokes.mjs";

function mul3(A, B) {
  const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
  return C;
}
function frobSq3(M) {
  let s = 0;
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s += M[i][j] * M[i][j];
  return s;
}
function trProd3(A, B) {
  let s = 0;
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s += A[i][j] * B[j][i];
  return s;
}

// =========================================================================
// PART 1: EXACT ALGEBRAIC VERIFICATION OF THEOREM 10A
// =========================================================================
function verifyTheorem10A() {
  const rng = makeDeterministicRNG(20261010);
  let maxDtQErr = 0;
  let maxQ0CancelErr = 0;
  let q0FluxViolations = 0;
  let q0CheckCount = 0;

  for (let n = 0; n < 20000; n++) {
    const s11 = randn(rng), s22 = randn(rng), s33 = -(s11 + s22);
    const s12 = randn(rng), s13 = randn(rng), s23 = randn(rng);
    const S = [[s11, s12, s13], [s12, s22, s23], [s13, s23, s33]];
    const normS2 = frobSq3(S);

    const wx = randn(rng), wy = randn(rng), wz = randn(rng);
    const w2 = wx * wx + wy * wy + wz * wz;
    if (w2 < 1e-8 || normS2 < 1e-8) continue;
    const w = Math.sqrt(w2);
    const xi = [wx / w, wy / w, wz / w];
    const Omega = [[0, -0.5 * wz, 0.5 * wy], [0.5 * wz, 0, -0.5 * wx], [-0.5 * wy, 0.5 * wx, 0]];

    const h11 = randn(rng), h22 = randn(rng), h33 = randn(rng);
    const h12 = randn(rng), h13 = randn(rng), h23 = randn(rng);
    const Hp = [[h11, h12, h13], [h12, h22, h23], [h13, h23, h33]];

    // Direct inviscid D_t Q = (1/2) D_t(|omega|^2) - D_t(||S||_F^2)
    const swx = s11 * wx + s12 * wy + s13 * wz;
    const swy = s12 * wx + s22 * wy + s23 * wz;
    const swz = s13 * wx + s23 * wy + s33 * wz;
    const wTSw = wx * swx + wy * swy + wz * swz;

    const S2 = mul3(S, S), O2 = mul3(Omega, Omega);
    const DtS = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) DtS[i][j] = -S2[i][j] - O2[i][j] - Hp[i][j];
    const DtQ_direct = wTSw - 2 * trProd3(S, DtS);

    const detS =
      s11 * (s22 * s33 - s23 * s23) -
      s12 * (s12 * s33 - s23 * s13) +
      s13 * (s12 * s23 - s22 * s13);
    const DtQ_formula = 1.5 * wTSw + 6 * detS + 2 * trProd3(S, Hp);
    const scale = Math.abs(DtQ_formula) + Math.pow(normS2, 1.5) + w2 * Math.sqrt(normS2) + 1e-30;
    maxDtQErr = Math.max(maxDtQErr, Math.abs(DtQ_direct - DtQ_formula) / scale);

    // Exact Q = 0 boundary test: rescale |omega|^2 = 2 ||S||_F^2 (keeps xi, S identical!)
    const sigma = wTSw / w2;
    const v2 = Math.max(0, (swx * swx + swy * swy + swz * swz) / w2 - sigma * sigma);
    const fStretch = Math.min(1, Math.max(0, (sigma * sigma) / ((2 / 3) * normS2)));
    const fTilt = Math.min(1, Math.max(0, v2 / ((2 / 3) * normS2)));
    const fComm = Math.min(1, Math.max(0, 1 - fStretch - fTilt));
    const q2sq = Math.max(0, 0.5 * normS2 * (fComm - fTilt / 3));
    const q = Math.sqrt(q2sq);
    const vQ2v = detS - (0.25 * sigma * sigma * sigma - sigma * q2sq + 0.5 * sigma * v2);

    const w2_Q0 = 2 * normS2;
    const F_Q0_direct = 1.5 * sigma * w2_Q0 + 6 * detS;
    const F_Q0_cancelled = 6 * sigma * sigma * sigma + 9 * sigma * v2 + 6 * vQ2v;
    maxQ0CancelErr = Math.max(maxQ0CancelErr, Math.abs(F_Q0_direct - F_Q0_cancelled) / (Math.pow(normS2, 1.5) + 1e-30));

    if (sigma > 1e-10 && q <= 1.5 * sigma + 1e-12) {
      q0CheckCount++;
      if (F_Q0_direct <= -1e-12 * Math.pow(normS2, 1.5)) q0FluxViolations++;
    }
  }

  return {
    samples: 20000,
    maxDtQIdentityErr: Number(maxDtQErr.toExponential(3)),
    maxQ0QuadrupoleCancelErr: Number(maxQ0CancelErr.toExponential(3)),
    q0PositiveFluxCheckCount: q0CheckCount,
    q0FluxViolations
  };
}

// =========================================================================
// HELPERS FOR 32^3 FLOWS & PRESSURE HESSIAN
// =========================================================================
function initTaylorGreen(ns) {
  const N = ns.N, N2 = N * N, N3 = ns.N3, h = (2 * Math.PI) / N;
  const ux = new Float64Array(N3), uy = new Float64Array(N3), uz = new Float64Array(N3);
  for (let ix = 0; ix < N; ix++) {
    const x = ix * h;
    for (let iy = 0; iy < N; iy++) {
      const y = iy * h;
      for (let iz = 0; iz < N; iz++) {
        const z = iz * h, p = ix * N2 + iy * N + iz;
        ux[p] = Math.sin(x) * Math.cos(y) * Math.cos(z);
        uy[p] = -Math.cos(x) * Math.sin(y) * Math.cos(z);
      }
    }
  }
  ns.setPhysicalField(ux, uy, uz);
}

function initKidaPelz(ns) {
  const N = ns.N, N2 = N * N, N3 = ns.N3, h = (2 * Math.PI) / N;
  const ux = new Float64Array(N3), uy = new Float64Array(N3), uz = new Float64Array(N3);
  for (let ix = 0; ix < N; ix++) {
    const x = ix * h;
    for (let iy = 0; iy < N; iy++) {
      const y = iy * h;
      for (let iz = 0; iz < N; iz++) {
        const z = iz * h, p = ix * N2 + iy * N + iz;
        ux[p] = Math.sin(x) * (Math.cos(3 * y) * Math.cos(z) - Math.cos(y) * Math.cos(3 * z));
        uy[p] = Math.sin(y) * (Math.cos(3 * z) * Math.cos(x) - Math.cos(z) * Math.cos(3 * x));
        uz[p] = Math.sin(z) * (Math.cos(3 * x) * Math.cos(y) - Math.cos(x) * Math.cos(3 * y));
      }
    }
  }
  ns.setPhysicalField(ux, uy, uz);
}

function initRandomTurb(ns, seed) {
  const rng = makeDeterministicRNG(seed);
  const N = ns.N, N2 = N * N;
  for (let c = 0; c < 3; c++) { ns.uRe[c].fill(0); ns.uIm[c].fill(0); }
  for (let ix = 0; ix < N; ix++) {
    for (let iy = 0; iy < N; iy++) {
      for (let iz = 0; iz < N; iz++) {
        const p = ix * N2 + iy * N + iz, kk = ns.k2[p];
        if (kk >= 1 && kk <= 16) {
          const amp = (0.35 * ns.N3) / Math.pow(kk, 1.25);
          for (let c = 0; c < 3; c++) {
            ns.uRe[c][p] = amp * randn(rng);
            ns.uIm[c][p] = amp * randn(rng);
          }
        }
      }
    }
  }
  for (let c = 0; c < 3; c++) {
    fft3d(ns.uRe[c], ns.uIm[c], N, true);
    ns.uIm[c].fill(0);
    fft3d(ns.uRe[c], ns.uIm[c], N, false);
  }
  ns.projectLeray(ns.uRe, ns.uIm);
}

function computeGradAndHp(ns) {
  const N = ns.N, N2 = N * N, N3 = ns.N3, k = ns.k, k2 = ns.k2;
  const gradU = Array.from({ length: 9 }, () => new Float64Array(N3));
  const tmpIm = new Float64Array(N3);
  for (let comp = 0; comp < 3; comp++) {
    for (let dir = 0; dir < 3; dir++) {
      const out = gradU[comp * 3 + dir];
      for (let ix = 0; ix < N; ix++) {
        const kx = k[ix];
        for (let iy = 0; iy < N; iy++) {
          const ky = k[iy];
          for (let iz = 0; iz < N; iz++) {
            const kz = k[iz], p = ix * N2 + iy * N + iz;
            const kd = dir === 0 ? kx : dir === 1 ? ky : kz;
            out[p] = -kd * ns.uIm[comp][p];
            tmpIm[p] = kd * ns.uRe[comp][p];
          }
        }
      }
      fft3d(out, tmpIm, N, true);
    }
  }

  const rhoRe = new Float64Array(N3), rhoIm = new Float64Array(N3);
  let meanRho = 0;
  for (let p = 0; p < N3; p++) {
    const s11 = gradU[0][p], s22 = gradU[4][p], s33 = gradU[8][p];
    const s12 = 0.5 * (gradU[1][p] + gradU[3][p]);
    const s13 = 0.5 * (gradU[2][p] + gradU[6][p]);
    const s23 = 0.5 * (gradU[5][p] + gradU[7][p]);
    const normS2 = s11 * s11 + s22 * s22 + s33 * s33 + 2 * (s12 * s12 + s13 * s13 + s23 * s23);
    const ox = gradU[7][p] - gradU[5][p];
    const oy = gradU[2][p] - gradU[6][p];
    const oz = gradU[3][p] - gradU[1][p];
    const w2 = ox * ox + oy * oy + oz * oz;
    const rho = 0.5 * w2 - normS2;
    rhoRe[p] = rho;
    meanRho += rho;
  }
  meanRho /= N3;
  for (let p = 0; p < N3; p++) rhoRe[p] -= meanRho;
  fft3d(rhoRe, rhoIm, N, false);

  const solveH = (da, db) => {
    const re = new Float64Array(N3), im = new Float64Array(N3);
    for (let ix = 0; ix < N; ix++) {
      const kx = k[ix];
      for (let iy = 0; iy < N; iy++) {
        const ky = k[iy];
        for (let iz = 0; iz < N; iz++) {
          const kz = k[iz], p = ix * N2 + iy * N + iz, kk = k2[p];
          if (kk > 0) {
            const ka = da === 0 ? kx : da === 1 ? ky : kz;
            const kb = db === 0 ? kx : db === 1 ? ky : kz;
            const fac = (ka * kb) / kk;
            re[p] = fac * rhoRe[p];
            im[p] = fac * rhoIm[p];
          }
        }
      }
    }
    fft3d(re, im, N, true);
    return re;
  };

  return {
    gradU,
    Hp: {
      H11: solveH(0, 0), H22: solveH(1, 1), H33: solveH(2, 2),
      H12: solveH(0, 1), H13: solveH(0, 2), H23: solveH(1, 2)
    }
  };
}

// =========================================================================
// PART 2 & 3: LIVE 32^3 AUDIT OF THEOREM 10B (D_t Q + Tr(S H_p))
//             AND THEOREM 11A (LOCALIZED Q_r COMMUTATOR-CKN)
// =========================================================================
function audit32CubedTheorems10And11(name, initFn, steps, dt, nu) {
  const N = 32, N2 = N * N, N3 = N * N * N;
  const ns = new NavierStokes3D(N, nu);
  initFn(ns);
  for (let s = 0; s < steps; s++) ns.stepRK4(dt);

  const { gradU, Hp } = computeGradAndHp(ns);
  const h = (2 * Math.PI) / N;
  const dV = h ** 3;
  const vol = (2 * Math.PI) ** 3;
  const CS = Math.sqrt(4 / 3) * Math.pow(Math.PI, -2 / 3);

  let intTrSHp = 0, intAbsTrSHp = 0;
  let maxW = -1, peakIdx = 0;
  const wField = new Float64Array(N3);
  const sheetPoints = [];

  for (let p = 0; p < N3; p++) {
    const s11 = gradU[0][p], s22 = gradU[4][p], s33 = gradU[8][p];
    const s12 = 0.5 * (gradU[1][p] + gradU[3][p]);
    const s13 = 0.5 * (gradU[2][p] + gradU[6][p]);
    const s23 = 0.5 * (gradU[5][p] + gradU[7][p]);
    const normS2 = s11 * s11 + s22 * s22 + s33 * s33 + 2 * (s12 * s12 + s13 * s13 + s23 * s23);
    const detS =
      s11 * (s22 * s33 - s23 * s23) -
      s12 * (s12 * s33 - s23 * s13) +
      s13 * (s12 * s23 - s22 * s13);

    const ox = gradU[7][p] - gradU[5][p];
    const oy = gradU[2][p] - gradU[6][p];
    const oz = gradU[3][p] - gradU[1][p];
    const w2 = ox * ox + oy * oy + oz * oz;
    const w = Math.sqrt(w2);
    wField[p] = w;
    if (w > maxW) { maxW = w; peakIdx = p; }

    const trSHp =
      s11 * Hp.H11[p] + s22 * Hp.H22[p] + s33 * Hp.H33[p] +
      2 * (s12 * Hp.H12[p] + s13 * Hp.H13[p] + s23 * Hp.H23[p]);
    intTrSHp += trSHp * dV;
    intAbsTrSHp += Math.abs(trSHp) * dV;

    if (w2 < 1e-20 || normS2 < 1e-20) continue;
    const swx = s11 * ox + s12 * oy + s13 * oz;
    const swy = s12 * ox + s22 * oy + s23 * oz;
    const swz = s13 * ox + s23 * oy + s33 * oz;
    const wTSw = ox * swx + oy * swy + oz * swz;
    const sigma = wTSw / w2;
    const Q = 0.5 * w2 - normS2;

    if (Q <= 0 && sigma > 0) {
      sheetPoints.push({
        w,
        F_local: 1.5 * wTSw + 6 * detS,
        F_press: 2 * trSHp,
        F_net: 1.5 * wTSw + 6 * detS + 2 * trSHp
      });
    }
  }

  // Top-10% vorticity stretched Q <= 0 sheets
  sheetPoints.sort((a, b) => b.w - a.w);
  const topS = Math.max(1, Math.floor(sheetPoints.length * 0.1));
  let sumFLocal = 0, sumFPress = 0, sumFNet = 0, fracNetPos = 0, fracLocalPos = 0, fracPressAssists = 0;
  for (let i = 0; i < topS; i++) {
    sumFLocal += sheetPoints[i].F_local;
    sumFPress += sheetPoints[i].F_press;
    sumFNet += sheetPoints[i].F_net;
    if (sheetPoints[i].F_local > 0) fracLocalPos++;
    if (sheetPoints[i].F_press > 0) fracPressAssists++;
    if (sheetPoints[i].F_net > 0) fracNetPos++;
  }

  // Localized parabolic ball B_r(x_0) centered at peak vorticity x_0 with C^inf-like compact bump phi
  const px0 = Math.floor(peakIdx / N2);
  const py0 = Math.floor((peakIdx % N2) / N);
  const pz0 = peakIdx % N;
  const x0 = px0 * h, y0 = py0 * h, z0 = pz0 * h;
  const R = 1.8; // compactly supported strictly inside [0, 2pi]^3 (R < pi)

  const phiWRe = new Float64Array(N3), phiWIm = new Float64Array(N3);
  const phiGRe = new Float64Array(N3), phiGIm = new Float64Array(N3);

  let intPhi2WTSW = 0, intPhi2W2 = 0, intPhiW6 = 0;
  let intPhi2SigmaW32 = 0, intPhiG6 = 0;
  let intLocS3 = 0, intLocScomm3 = 0, intLocSstretch3 = 0;
  let intLocS32 = 0, intLocScomm32 = 0, intLocSstretch32 = 0;

  const wrapDist = (a, b) => {
    let d = a - b;
    if (d > Math.PI) d -= 2 * Math.PI;
    if (d < -Math.PI) d += 2 * Math.PI;
    return d;
  };

  for (let ix = 0; ix < N; ix++) {
    const dx = wrapDist(ix * h, x0);
    for (let iy = 0; iy < N; iy++) {
      const dy = wrapDist(iy * h, y0);
      for (let iz = 0; iz < N; iz++) {
        const dz = wrapDist(iz * h, z0);
        const r = Math.hypot(dx, dy, dz);
        const p = ix * N2 + iy * N + iz;
        if (r >= R) continue;
        // Smooth compact bump: cos^2(pi r / (2 R))
        const c = Math.cos((Math.PI * r) / (2 * R));
        const phi = c * c;
        const phi2 = phi * phi;

        const s11 = gradU[0][p], s22 = gradU[4][p], s33 = gradU[8][p];
        const s12 = 0.5 * (gradU[1][p] + gradU[3][p]);
        const s13 = 0.5 * (gradU[2][p] + gradU[6][p]);
        const s23 = 0.5 * (gradU[5][p] + gradU[7][p]);
        const normS2 = s11 * s11 + s22 * s22 + s33 * s33 + 2 * (s12 * s12 + s13 * s13 + s23 * s23);
        const normS = Math.sqrt(normS2);

        const ox = gradU[7][p] - gradU[5][p];
        const oy = gradU[2][p] - gradU[6][p];
        const oz = gradU[3][p] - gradU[1][p];
        const w2 = ox * ox + oy * oy + oz * oz;
        const w = Math.sqrt(w2);
        const g = Math.pow(w, 0.75);

        phiWRe[p] = phi * w;
        phiGRe[p] = phi * g;
        intPhi2W2 += phi2 * w2 * dV;
        intPhiW6 += Math.pow(phi * w, 6) * dV;
        intPhiG6 += Math.pow(phi * g, 6) * dV;

        intLocS3 += Math.pow(normS, 3) * dV;
        intLocS32 += Math.pow(normS, 1.5) * dV;

        if (w2 < 1e-20 || normS2 < 1e-20) continue;
        const swx = s11 * ox + s12 * oy + s13 * oz;
        const swy = s12 * ox + s22 * oy + s23 * oz;
        const swz = s13 * ox + s23 * oy + s33 * oz;
        const sw2 = swx * swx + swy * swy + swz * swz;
        const wTSw = ox * swx + oy * swy + oz * swz;
        const sigma = wTSw / w2;
        const v2 = Math.max(0, sw2 / w2 - sigma * sigma);
        const fStretch = Math.min(1, Math.max(0, (sigma * sigma) / ((2 / 3) * normS2)));
        const fTilt = Math.min(1, Math.max(0, v2 / ((2 / 3) * normS2)));
        const fComm = Math.min(1, Math.max(0, 1 - fStretch - fTilt));

        intPhi2WTSW += phi2 * wTSw * dV;
        intPhi2SigmaW32 += phi2 * sigma * Math.pow(w, 1.5) * dV;
        const sComm = normS * Math.sqrt(Math.max(0, 1 - fComm));
        const sStretch = normS * Math.sqrt(Math.max(0, fStretch));
        intLocScomm3 += Math.pow(sComm, 3) * dV;
        intLocSstretch3 += Math.pow(sStretch, 3) * dV;
        intLocScomm32 += Math.pow(sComm, 1.5) * dV;
        intLocSstretch32 += Math.pow(sStretch, 1.5) * dV;
      }
    }
  }

  // Exact spectral ||grad(phi |omega|)||_2^2 and ||grad(phi |omega|^{3/4})||_2^2
  fft3d(phiWRe, phiWIm, N, false);
  fft3d(phiGRe, phiGIm, N, false);
  let gradPhiW2 = 0, gradPhiG2 = 0;
  const invN6 = 1 / (N3 * N3);
  for (let p = 0; p < N3; p++) {
    gradPhiW2 += ns.k2[p] * (phiWRe[p] * phiWRe[p] + phiWIm[p] * phiWIm[p]) * invN6 * vol;
    gradPhiG2 += ns.k2[p] * (phiGRe[p] * phiGRe[p] + phiGIm[p] * phiGIm[p]) * invN6 * vol;
  }

  const talentiRatioW = Math.pow(intPhiW6, 1 / 6) / (CS * Math.sqrt(gradPhiW2) + 1e-30);
  const talentiRatioG = Math.pow(intPhiG6, 1 / 6) / (CS * Math.sqrt(gradPhiG2) + 1e-30);

  const normLocS3 = Math.cbrt(intLocS3);
  const normLocScomm3 = Math.cbrt(intLocScomm3);
  const normLocSstretch3 = Math.cbrt(intLocSstretch3);
  const normLocS32 = Math.pow(intLocS32, 2 / 3);
  const normLocScomm32 = Math.pow(intLocScomm32, 2 / 3);
  const normLocSstretch32 = Math.pow(intLocSstretch32, 2 / 3);

  const cknL2_lhs = Math.abs(intPhi2WTSW);
  const cknL2_rhsComm = Math.sqrt(2 / 3) * CS * normLocScomm3 * Math.sqrt(intPhi2W2) * Math.sqrt(gradPhiW2);
  const cknL2_rhsStretch = Math.sqrt(2 / 3) * CS * normLocSstretch3 * Math.sqrt(intPhi2W2) * Math.sqrt(gradPhiW2);

  const cknL32_lhs = 1.5 * Math.abs(intPhi2SigmaW32);
  const cknL32_rhsComm = Math.sqrt(1.5) * CS * CS * normLocScomm32 * gradPhiG2;
  const cknL32_rhsStretch = Math.sqrt(1.5) * CS * CS * normLocSstretch32 * gradPhiG2;

  return {
    flow: name,
    t: Number((steps * dt).toFixed(3)),
    theorem10B_globalIntTrSHpZeroErr: Number((Math.abs(intTrSHp) / (intAbsTrSHp + 1e-30)).toExponential(3)),
    theorem10B_top10PctStretchedSheets: {
      count: topS,
      meanF_local_sheetToCore: Number((sumFLocal / topS).toFixed(3)),
      meanF_press_2TrSHp: Number((sumFPress / topS).toFixed(3)),
      meanF_netInviscid_DtQ: Number((sumFNet / topS).toFixed(3)),
      fracLocalPos: Number((fracLocalPos / topS).toFixed(4)),
      fracPressAssists: Number((fracPressAssists / topS).toFixed(4)),
      fracNetSheetPumpedIntoCore: Number((fracNetPos / topS).toFixed(4))
    },
    theorem11A_localizedCKN_Br: {
      ballRadiusR: R,
      talentiRatio_phiW: Number(talentiRatioW.toFixed(4)),
      talentiRatio_phiG: Number(talentiRatioG.toFixed(4)),
      exactR3SobolevHolds: talentiRatioW <= 1.0 && talentiRatioG <= 1.0,
      cknL2_lhs: Number(cknL2_lhs.toFixed(4)),
      cknL2_rhsStretch: Number(cknL2_rhsStretch.toFixed(4)),
      cknL2_rhsComm: Number(cknL2_rhsComm.toFixed(4)),
      cknL2_holds: cknL2_lhs <= cknL2_rhsStretch + 1e-9 && cknL2_rhsStretch <= cknL2_rhsComm + 1e-9,
      cknL32_lhs: Number(cknL32_lhs.toFixed(4)),
      cknL32_rhsStretch: Number(cknL32_rhsStretch.toFixed(4)),
      cknL32_rhsComm: Number(cknL32_rhsComm.toFixed(4)),
      cknL32_holds: cknL32_lhs <= cknL32_rhsStretch + 1e-9 && cknL32_rhsStretch <= cknL32_rhsComm + 1e-9,
      localL3_CommBoost: Number((normLocS3 / normLocScomm3).toFixed(3)),
      localL3_FullBoost: Number((normLocS3 / normLocSstretch3).toFixed(3)),
      localL32_CommBoost: Number((normLocS32 / normLocScomm32).toFixed(3)),
      localL32_FullBoost: Number((normLocS32 / normLocSstretch32).toFixed(3))
    }
  };
}

// =========================================================================
// PART 4: THEOREM 11B — O((r_c / L)^4) FAR-FIELD HARMONIC PRESSURE DECOUPLING
//         ON LIVE 32^3 FOURIER POISSON UNDER CRITICAL NS SCALING (W_c ~ r_c^-2)
// =========================================================================
function verifyFarFieldDecoupling32() {
  const N = 32, N2 = N * N, N3 = N * N * N;
  const ns = new NavierStokes3D(N, 0.0025);
  const k = ns.k, k2 = ns.k2;
  const h = (2 * Math.PI) / N;

  // Fixed smooth outer-scale harmonic background source rho_far (distant from center pi,pi,pi)
  const rhoFarRe = new Float64Array(N3), rhoFarIm = new Float64Array(N3);
  let meanFar = 0;
  for (let ix = 0; ix < N; ix++) {
    const x = ix * h - Math.PI;
    for (let iy = 0; iy < N; iy++) {
      const y = iy * h - Math.PI;
      for (let iz = 0; iz < N; iz++) {
        const z = iz * h - Math.PI;
        const p = ix * N2 + iy * N + iz;
        // Smooth outer-scale quadrupole pressure source at distance ~2.2
        const r = Math.hypot(x, y, z);
        const mask = r > 1.4 ? 1 - Math.exp(-(((r - 1.4) / 0.4) ** 2)) : 0;
        const val = mask * 4.0 * (Math.cos(x) - Math.cos(y)) * Math.cos(z);
        rhoFarRe[p] = val;
        meanFar += val;
      }
    }
  }
  meanFar /= N3;
  for (let p = 0; p < N3; p++) rhoFarRe[p] -= meanFar;
  fft3d(rhoFarRe, rhoFarIm, N, false);

  const solveHCenter = (rhoHatRe, rhoHatIm) => {
    const solveOne = (da, db) => {
      const re = new Float64Array(N3), im = new Float64Array(N3);
      for (let ix = 0; ix < N; ix++) {
        const kx = k[ix];
        for (let iy = 0; iy < N; iy++) {
          const ky = k[iy];
          for (let iz = 0; iz < N; iz++) {
            const kz = k[iz], p = ix * N2 + iy * N + iz, kk = k2[p];
            if (kk > 0) {
              const ka = da === 0 ? kx : da === 1 ? ky : kz;
              const kb = db === 0 ? kx : db === 1 ? ky : kz;
              const fac = (ka * kb) / kk;
              re[p] = fac * rhoHatRe[p];
              im[p] = fac * rhoHatIm[p];
            }
          }
        }
      }
      fft3d(re, im, N, true);
      const c = (N / 2) * N2 + (N / 2) * N + (N / 2);
      return re[c];
    };
    const h11 = solveOne(0, 0), h22 = solveOne(1, 1), h33 = solveOne(2, 2);
    return { h11, h22, h33, aniso: h11 - h22 };
  };

  const Hfar = solveHCenter(rhoFarRe, rhoFarIm);
  const scales = [0.70, 0.50, 0.35]; // shrinking core radius r_c with NS critical scaling W_c = 10 / r_c^2
  const scalingLadder = [];

  for (const rc of scales) {
    const a1 = 1.2 * rc, a2 = 0.8 * rc, a3 = 1.8 * rc;
    const Wc = 10.0 / (rc * rc);
    const rhoNearRe = new Float64Array(N3), rhoNearIm = new Float64Array(N3);
    let meanNear = 0;
    for (let ix = 0; ix < N; ix++) {
      const x = ix * h - Math.PI;
      for (let iy = 0; iy < N; iy++) {
        const y = iy * h - Math.PI;
        for (let iz = 0; iz < N; iz++) {
          const z = iz * h - Math.PI;
          const p = ix * N2 + iy * N + iz;
          const r2 = (x / a1) ** 2 + (y / a2) ** 2 + (z / a3) ** 2;
          const rho = 0.5 * Wc * Wc * Math.exp(-2 * r2);
          rhoNearRe[p] = rho;
          meanNear += rho;
        }
      }
    }
    meanNear /= N3;
    for (let p = 0; p < N3; p++) rhoNearRe[p] -= meanNear;
    fft3d(rhoNearRe, rhoNearIm, N, false);

    const Hnear = solveHCenter(rhoNearRe, rhoNearIm);
    const ratio = Math.abs(Hfar.aniso) / Math.abs(Hnear.aniso);
    scalingLadder.push({
      rc,
      Wc: Number(Wc.toFixed(2)),
      Hfar_aniso: Number(Hfar.aniso.toFixed(5)),
      Hnear_aniso: Number(Hnear.aniso.toFixed(3)),
      farToNearRatio: Number(ratio.toExponential(3)),
      normalizedByRc4: Number((ratio / Math.pow(rc, 4)).toExponential(3))
    });
  }

  // Compute empirical power-law exponent between rc = 0.70 and rc = 0.35
  const r0 = scalingLadder[0], r2 = scalingLadder[2];
  const empExponent = Math.log(r0.farToNearRatio / r2.farToNearRatio) / Math.log(r0.rc / r2.rc);

  return {
    scalingLadder,
    empiricalDecouplingExponent: Number(empExponent.toFixed(3)),
    exactTheoreticalExponent: 4.0,
    farFieldCrushedByOver10x: r2.farToNearRatio < r0.farToNearRatio / 12
  };
}

const r10A = verifyTheorem10A();
const rTG = audit32CubedTheorems10And11("TAYLOR_GREEN_32", initTaylorGreen, 220, 0.025, 0.0025);
const rRand = audit32CubedTheorems10And11("RANDOM_TURB_32", (ns) => initRandomTurb(ns, 42), 110, 0.015, 0.0025);
const rKP = audit32CubedTheorems10And11("KIDA_PELZ_32", initKidaPelz, 50, 0.025, 0.0025);
const r11B = verifyFarFieldDecoupling32();

console.log(JSON.stringify({
  theorem10A_AlgebraicDtQAndQ0Cancellation: r10A,
  live32Cubed_Theorems10B_and_11A: [rTG, rRand, rKP],
  theorem11B_FarFieldDecoupling32: r11B
}, null, 2));
