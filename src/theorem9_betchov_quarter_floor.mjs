/**
 * Frontier Push: Theorem 9 — Exact Betchov-Commutator 1/4 Floor,
 * Global Stretching-Quadrupole Conservation Law, & Dual Compression-Quadrupole Regularity
 *
 * Author: macxman
 */

import { NavierStokes3D, fft3d, makeDeterministicRNG, randn } from "../../navier-stokes-commutator-depletion-foundry/src/core/fft3dNavierStokes.mjs";

function verifyAlgebraicTheorem9() {
  const rng = makeDeterministicRNG(20260909);
  let maxDetIdentityErr = 0;
  let maxExcessIdentityErr = 0;
  let quarterFloorViolations = 0;
  let dualBoundViolations = 0;
  let minFCommOnPosStretchPosLambda2 = Infinity;
  let maxDualRatio = 0;
  let posStretchPosLambda2Count = 0;

  for (let n = 0; n < 100000; n++) {
    const s11 = randn(rng), s22 = randn(rng), s33 = -(s11 + s22);
    const s12 = randn(rng), s13 = randn(rng), s23 = randn(rng);
    const wx = randn(rng), wy = randn(rng), wz = randn(rng);
    const w2 = wx * wx + wy * wy + wz * wz;
    if (w2 < 1e-8) continue;
    const w = Math.sqrt(w2);
    const xi = [wx / w, wy / w, wz / w];

    // Build orthonormal basis (e1, e2, xi)
    const ref = Math.abs(xi[0]) < 0.8 ? [1, 0, 0] : [0, 1, 0];
    const e1Raw = [
      ref[1] * xi[2] - ref[2] * xi[1],
      ref[2] * xi[0] - ref[0] * xi[2],
      ref[0] * xi[1] - ref[1] * xi[0]
    ];
    const e1N = Math.hypot(e1Raw[0], e1Raw[1], e1Raw[2]);
    const e1 = [e1Raw[0] / e1N, e1Raw[1] / e1N, e1Raw[2] / e1N];
    const e2 = [
      xi[1] * e1[2] - xi[2] * e1[1],
      xi[2] * e1[0] - xi[0] * e1[2],
      xi[0] * e1[1] - xi[1] * e1[0]
    ];

    const Smat = (a, b) => {
      const sa0 = s11 * b[0] + s12 * b[1] + s13 * b[2];
      const sa1 = s12 * b[0] + s22 * b[1] + s23 * b[2];
      const sa2 = s13 * b[0] + s23 * b[1] + s33 * b[2];
      return a[0] * sa0 + a[1] * sa1 + a[2] * sa2;
    };

    const a11 = Smat(e1, e1), a22 = Smat(e2, e2), sigma = Smat(xi, xi);
    const a12 = Smat(e1, e2), v1 = Smat(e1, xi), v2 = Smat(e2, xi);
    const q1 = 0.5 * (a11 - a22), q2 = a12;
    const q2sq = q1 * q1 + q2 * q2;
    const q = Math.sqrt(q2sq);
    const v2sq = v1 * v1 + v2 * v2;
    const vQ2v = q1 * (v1 * v1 - v2 * v2) + 2 * q2 * v1 * v2;

    const normS2 = s11 * s11 + s22 * s22 + s33 * s33 + 2 * (s12 * s12 + s13 * s13 + s23 * s23);
    const detS =
      s11 * (s22 * s33 - s23 * s23) -
      s12 * (s12 * s33 - s23 * s13) +
      s13 * (s12 * s23 - s22 * s13);

    // 1. Exact det(S) identity
    const detFormula = 0.25 * sigma * sigma * sigma - sigma * q2sq + 0.5 * sigma * v2sq + vQ2v;
    maxDetIdentityErr = Math.max(maxDetIdentityErr, Math.abs(detS - detFormula) / (Math.pow(normS2, 1.5) + 1e-30));

    // f_comm = (2 q^2 + 0.5 |v|^2) / ||S||_F^2
    const fComm = (2 * q2sq + 0.5 * v2sq) / normS2;
    const excessFormula = (3 / 8) * (4 * q2sq - sigma * sigma) / normS2;
    maxExcessIdentityErr = Math.max(maxExcessIdentityErr, Math.abs((fComm - 0.25) - excessFormula));

    // 2. Sharp 1/4 floor on {sigma > 0 AND det(S) < 0 (i.e. lambda_2 > 0)}
    if (sigma > 1e-12 && detS < -1e-12 * Math.pow(normS2, 1.5)) {
      posStretchPosLambda2Count++;
      if (fComm < minFCommOnPosStretchPosLambda2) minFCommOnPosStretchPosLambda2 = fComm;
      if (fComm <= 0.25 - 1e-12) quarterFloorViolations++;
    }

    // 3. Exact pointwise dual bound: -4 det(S) <= (sigma_- + 2 q) ||S||_F^2
    const sigmaMinus = Math.max(0, -sigma);
    const lhsDual = -4 * detS;
    const rhsDual = (sigmaMinus + 2 * q) * normS2;
    if (lhsDual > rhsDual + 1e-11 * Math.pow(normS2, 1.5)) dualBoundViolations++;
    if (rhsDual > 1e-12) maxDualRatio = Math.max(maxDualRatio, lhsDual / rhsDual);
  }

  return {
    samples: 100000,
    posStretchPosLambda2Count,
    maxDetIdentityErr: Number(maxDetIdentityErr.toExponential(3)),
    maxExcessIdentityErr: Number(maxExcessIdentityErr.toExponential(3)),
    quarterFloorViolations,
    minFCommOnPosStretchPosLambda2: Number(minFCommOnPosStretchPosLambda2.toFixed(6)),
    dualBoundViolations,
    maxDualRatio: Number(maxDualRatio.toFixed(6))
  };
}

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

function audit32CubedTheorem9(name, initFn, steps, dt, nu) {
  const N = 32, N2 = N * N, N3 = N * N * N;
  const ns = new NavierStokes3D(N, nu);
  initFn(ns);
  for (let s = 0; s < steps; s++) ns.stepRK4(dt);

  // Spectral grad U + verify ||grad S||_2^2 = (1/2) ||grad omega||_2^2
  const gradU = Array.from({ length: 9 }, () => new Float64Array(N3));
  const tmpIm = new Float64Array(N3);
  const k = ns.k, k2 = ns.k2;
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

  // Exact spectral check of ||grad S||_2^2 = 0.5 ||grad omega||_2^2
  let gradOmega2 = 0, gradS2 = 0;
  const vol = (2 * Math.PI) ** 3;
  const invN6 = 1 / (N3 * N3);
  for (let ix = 0; ix < N; ix++) {
    const kx = k[ix];
    for (let iy = 0; iy < N; iy++) {
      const ky = k[iy];
      for (let iz = 0; iz < N; iz++) {
        const kz = k[iz], p = ix * N2 + iy * N + iz, kk = k2[p];
        if (kk === 0) continue;
        // omega_hat = i k x u_hat
        const oxRe = -(ky * ns.uIm[2][p] - kz * ns.uIm[1][p]);
        const oxIm =  (ky * ns.uRe[2][p] - kz * ns.uRe[1][p]);
        const oyRe = -(kz * ns.uIm[0][p] - kx * ns.uIm[2][p]);
        const oyIm =  (kz * ns.uRe[0][p] - kx * ns.uRe[2][p]);
        const ozRe = -(kx * ns.uIm[1][p] - ky * ns.uIm[0][p]);
        const ozIm =  (kx * ns.uRe[1][p] - ky * ns.uRe[0][p]);
        const wMag2 = oxRe * oxRe + oxIm * oxIm + oyRe * oyRe + oyIm * oyIm + ozRe * ozRe + ozIm * ozIm;
        gradOmega2 += kk * wMag2 * invN6 * vol;

        // S_{ab}_hat = (i/2)(k_b u_a + k_a u_b)
        const ks = [kx, ky, kz];
        let sMag2 = 0;
        for (let a = 0; a < 3; a++) {
          for (let b = 0; b < 3; b++) {
            const sRe = -0.5 * (ks[b] * ns.uIm[a][p] + ks[a] * ns.uIm[b][p]);
            const sIm =  0.5 * (ks[b] * ns.uRe[a][p] + ks[a] * ns.uRe[b][p]);
            sMag2 += sRe * sRe + sIm * sIm;
          }
        }
        gradS2 += kk * sMag2 * invN6 * vol;
      }
    }
  }
  const gradSIdentityRelErr = Math.abs(gradS2 - 0.5 * gradOmega2) / (0.5 * gradOmega2 + 1e-30);

  const dV = vol / N3;
  const CS = Math.sqrt(4 / 3) * Math.pow(Math.PI, -2 / 3);

  let intW2 = 0, intWTSW = 0, intNeg4DetS = 0;
  let lhsGlobalLaw = 0, rhsGlobalLaw = 0;
  let posDetOnStretch = 0, posDetOnComp = 0;
  let quarterFloorViolations = 0, minFComm = Infinity;
  let maxDualWeight = 0, intDualWeight3 = 0;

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
    intW2 += w2 * dV;
    intNeg4DetS += -4 * detS * dV;

    if (w2 < 1e-20 || normS2 < 1e-20) continue;

    const w = Math.sqrt(w2);
    const xi = [ox / w, oy / w, oz / w];
    const swx = s11 * ox + s12 * oy + s13 * oz;
    const swy = s12 * ox + s22 * oy + s23 * oz;
    const swz = s13 * ox + s23 * oy + s33 * oz;
    const wTSw = ox * swx + oy * swy + oz * swz;
    const sigma = wTSw / w2;
    const v2 = Math.max(0, (swx * swx + swy * swy + swz * swz) / w2 - sigma * sigma);
    const fStretch = Math.min(1, Math.max(0, (sigma * sigma) / ((2 / 3) * normS2)));
    const fTilt = Math.min(1, Math.max(0, v2 / ((2 / 3) * normS2)));
    const fComm = Math.min(1, Math.max(0, 1 - fStretch - fTilt));
    const q2sq = Math.max(0, 0.5 * normS2 * (fComm - fTilt / 3));
    const q = Math.sqrt(q2sq);

    // Exact v^T Q_2 v from detS = 0.25*sigma^3 - sigma*q^2 + 0.5*sigma*v^2 + v^T Q_2 v
    const vQ2v = detS - (0.25 * sigma * sigma * sigma - sigma * q2sq + 0.5 * sigma * v2);

    intWTSW += wTSw * dV;
    lhsGlobalLaw += sigma * (w2 + sigma * sigma + 2 * v2) * dV;
    rhsGlobalLaw += 4 * (sigma * q2sq - vQ2v) * dV;

    if (sigma > 1e-10 && detS < -1e-12 * Math.pow(normS2, 1.5)) {
      if (fComm < minFComm) minFComm = fComm;
      if (fComm <= 0.25 - 1e-10) quarterFloorViolations++;
      posDetOnStretch += -4 * detS * dV;
    } else if (sigma <= 1e-10 && detS < 0) {
      posDetOnComp += -4 * detS * dV;
    }

    const dualW = Math.max(0, -sigma) + 2 * q;
    if (dualW > maxDualWeight) maxDualWeight = dualW;
    intDualWeight3 += dualW * dualW * dualW * dV;
  }

  const normDual3 = Math.cbrt(intDualWeight3);
  const normW2 = Math.sqrt(intW2);
  const normGradW2 = Math.sqrt(gradOmega2);
  const bkmDualBound = 0.5 * maxDualWeight * intW2;
  const critL3DualBound = 0.5 * CS * normDual3 * normW2 * normGradW2;

  return {
    flow: name,
    t: Number((steps * dt).toFixed(3)),
    gradSIdentityRelErr: Number(gradSIdentityRelErr.toExponential(3)),
    betchovIdentityRelErr: Number((Math.abs(intWTSW - intNeg4DetS) / (Math.abs(intWTSW) + 1e-30)).toExponential(3)),
    globalStretchingQuadrupoleLawRelErr: Number((Math.abs(lhsGlobalLaw - rhsGlobalLaw) / (Math.abs(lhsGlobalLaw) + 1e-30)).toExponential(3)),
    quarterFloorViolations,
    minFCommOnPosStretchPosLambda2: Number(minFComm.toFixed(6)),
    posDetStretchSharePct: Number((100 * posDetOnStretch / (posDetOnStretch + posDetOnComp + 1e-30)).toFixed(2)),
    intWTSW: Number(intWTSW.toFixed(4)),
    theorem9A_dualBKMBound: Number(bkmDualBound.toFixed(4)),
    theorem9B_dualCritL3Bound: Number(critL3DualBound.toFixed(4)),
    bothDualInequalitiesHold: intWTSW <= bkmDualBound + 1e-9 && intWTSW <= critL3DualBound + 1e-9
  };
}

const alg = verifyAlgebraicTheorem9();
const tg = audit32CubedTheorem9("TAYLOR_GREEN_32", initTaylorGreen, 220, 0.025, 0.0025);
const rand = audit32CubedTheorem9("RANDOM_TURB_32", (ns) => initRandomTurb(ns, 42), 110, 0.015, 0.0025);
const kp = audit32CubedTheorem9("KIDA_PELZ_32", initKidaPelz, 50, 0.025, 0.0025);

console.log(JSON.stringify({
  theorem9_Algebraic100k: alg,
  theorem9_Live32CubedAudits: [tg, rand, kp]
}, null, 2));
