/**
 * ATTACK B: EXACT COMMUTATOR-DEPLETION REGULARITY BOUND & 32^3 REAL 3D NAVIER-STOKES AUDIT
 * =========================================================================================
 * Quantifies our Exact 3-Channel Commutator-Depletion Regularity Bound on REAL 32^3
 * (32,768 grid points!) unforced 3D incompressible Navier-Stokes flows:
 *
 * Exact Theorem (Pointwise Depletion of Enstrophy Production):
 *   |omega^T S omega| <= sqrt(2/3) ||S||_F |omega|^2 * sqrt(1 - f_comm - f_tilt)
 *                     <= sqrt(2/3) ||S||_F |omega|^2 * sqrt(1 - f_comm)
 * where f_comm = (1/8) ||[grad u, (grad u)^T]||_F^2 / (||S||_F^2 ||Omega||_F^2) in [0, 1].
 *
 * Across 32^3 Taylor-Green (Re = 400), 32^3 Kida-Pelz (Re = 400), and 32^3 Isotropic Random
 * Turbulence (Re = 400), decomposes the total gap between the unconstrained Cauchy-Schwarz
 * blowup cap and actual 3D Navier-Stokes enstrophy production into THREE exact factors:
 *   1. Factor A: Frontier-1 Non-Normal Commutator Depletion  sqrt(1 - f_comm)
 *   2. Factor B: Constantin-Fefferman Tilting Depletion      sqrt(1 - f_comm - f_tilt) / sqrt(1 - f_comm)
 *   3. Factor C: Spatial Sign Cancellation (+/- stretching)  (int omega^T S omega) / (int |omega^T S omega|)
 * Author: macxman
 */

import { NavierStokes3D, decompose3Channel, fft3d } from "./core/fft3dNavierStokes.mjs";

function makeRNG(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function randn(rng) {
  return Math.sqrt(-2 * Math.log(Math.max(1e-12, rng()))) * Math.cos(2 * Math.PI * rng());
}

/**
 * Exact 3-Factor Depletion Audit directly on the 32^3 spectral velocity field
 */
function auditDepletion32(ns) {
  const N = ns.N, N2 = N * N, N3 = ns.N3, k = ns.k;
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
            const kz = k[iz];
            const idx = ix * N2 + iy * N + iz;
            const kd = dir === 0 ? kx : dir === 1 ? ky : kz;
            out[idx] = -kd * ns.uIm[comp][idx];
            tmpIm[idx] = kd * ns.uRe[comp][idx];
          }
        }
      }
      fft3d(out, tmpIm, N, true);
    }
  }

  let capUnconstrained = 0;   // int sqrt(2/3) ||S||_F |omega|^2
  let capAfterComm = 0;       // int sqrt(2/3) ||S||_F |omega|^2 sqrt(1 - f_comm)
  let capAfterCommTilt = 0;   // int |omega^T S omega|  (EXACT equality with sqrt(1 - f_comm - f_tilt)!)
  let actualSignedProd = 0;   // int (omega^T S omega)
  let maxW = 0, maxIdErr = 0, maxDiv = 0;
  let enstrophyPhys = 0;

  // Also track on the intense top-1% vorticity cores!
  const wArr = new Float64Array(N3);
  const A = new Float64Array(9);
  const dCache = new Array(N3);

  for (let idx = 0; idx < N3; idx++) {
    const div = gradU[0][idx] + gradU[4][idx] + gradU[8][idx];
    if (Math.abs(div) > maxDiv) maxDiv = Math.abs(div);
    for (let m = 0; m < 9; m++) A[m] = gradU[m][idx];
    const d = decompose3Channel(A);
    dCache[idx] = d;
    wArr[idx] = d.wNorm;
    if (d.wNorm > maxW) maxW = d.wNorm;
    if (d.identityRelErr > maxIdErr) maxIdErr = d.identityRelErr;
    const w2 = d.wNorm * d.wNorm;
    enstrophyPhys += 0.5 * w2;
    const sqrtS2 = Math.sqrt(d.normS2);
    const localCap = Math.sqrt(2 / 3) * sqrtS2 * w2;
    const localCommCap = localCap * Math.sqrt(Math.max(0, 1 - d.fracComm));
    const localExactAbs = Math.abs(d.stretchRate) * w2;

    capUnconstrained += localCap;
    capAfterComm += localCommCap;
    capAfterCommTilt += localExactAbs;
    actualSignedProd += d.stretchRate * w2;
  }

  const sortedW = Float64Array.from(wArr).sort();
  const thresh99 = sortedW[Math.floor(0.99 * N3)];
  let coreCap = 0, coreCommCap = 0, coreExactAbs = 0, coreSigned = 0;
  let coreCh1 = 0, coreCh2 = 0, coreCh3 = 0, coreBud = 0;

  for (let idx = 0; idx < N3; idx++) {
    if (wArr[idx] >= thresh99) {
      const d = dCache[idx];
      const w2 = d.wNorm * d.wNorm;
      const localCap = Math.sqrt(2 / 3) * Math.sqrt(d.normS2) * w2;
      coreCap += localCap;
      coreCommCap += localCap * Math.sqrt(Math.max(0, 1 - d.fracComm));
      coreExactAbs += Math.abs(d.stretchRate) * w2;
      coreSigned += d.stretchRate * w2;
      coreCh1 += d.ch1Stretch2;
      coreCh2 += d.ch2Tilt2;
      coreCh3 += d.ch3Commutator;
      coreBud += d.budget23S2;
    }
  }

  return {
    enstrophy: enstrophyPhys / N3,
    maxW,
    maxDiv,
    maxIdErr,
    globalDepletion: {
      unconstrainedCap: capUnconstrained / N3,
      afterCommutatorCap: capAfterComm / N3,
      exactAbsStretching: capAfterCommTilt / N3,
      actualSignedProd: actualSignedProd / N3,
      commutatorSuppressionRatio: capAfterComm / Math.max(1e-18, capUnconstrained),
      commPlusTiltRatio: capAfterCommTilt / Math.max(1e-18, capUnconstrained),
      totalDepletionRatio: actualSignedProd / Math.max(1e-18, capUnconstrained),
      effectiveCriticalReBoostFromComm: 1 / Math.max(1e-6, capAfterComm / Math.max(1e-18, capUnconstrained))
    },
    top1PctCoreDepletion: {
      ch1StretchFrac: coreCh1 / Math.max(1e-18, coreBud),
      ch2TiltFrac: coreCh2 / Math.max(1e-18, coreBud),
      ch3CommFrac: coreCh3 / Math.max(1e-18, coreBud),
      commutatorSuppressionRatio: coreCommCap / Math.max(1e-18, coreCap),
      commPlusTiltRatio: coreExactAbs / Math.max(1e-18, coreCap),
      totalDepletionRatio: coreSigned / Math.max(1e-18, coreCap)
    }
  };
}

function run32CubedFlow(name, nu, dt, steps) {
  const t0 = performance.now();
  const N = 32, N2 = N * N, N3 = N * N * N;
  const ns = new NavierStokes3D(N, nu);

  if (name === "RANDOM_TURBULENCE_32") {
    const rng = makeRNG(323201);
    for (let ix = 0; ix < N; ix++) {
      const kx = ns.k[ix];
      for (let iy = 0; iy < N; iy++) {
        const ky = ns.k[iy];
        for (let iz = 0; iz < N; iz++) {
          const kz = ns.k[iz];
          const k2 = kx * kx + ky * ky + kz * kz;
          if (k2 >= 1 && k2 <= 9) {
            const idx = ix * N2 + iy * N + iz;
            const negIdx = ((N - ix) % N) * N2 + ((N - iy) % N) * N + ((N - iz) % N);
            if (idx <= negIdx) {
              const amp = Math.exp(-0.25 * k2);
              for (let c = 0; c < 3; c++) {
                const r = amp * randn(rng);
                const im = idx === negIdx ? 0 : amp * randn(rng);
                ns.uRe[c][idx] = r; ns.uIm[c][idx] = im;
                ns.uRe[c][negIdx] = r; ns.uIm[c][negIdx] = -im;
              }
            }
          }
        }
      }
    }
    ns.projectLeray(ns.uRe, ns.uIm);
    // Normalize energy to 0.5
    let e = 0;
    for (let i = 0; i < N3; i++) {
      e += 0.5 * (ns.uRe[0][i] ** 2 + ns.uIm[0][i] ** 2 + ns.uRe[1][i] ** 2 + ns.uIm[1][i] ** 2 + ns.uRe[2][i] ** 2 + ns.uIm[2][i] ** 2) / (N3 * N3);
    }
    const sc = Math.sqrt(0.5 / e);
    for (let c = 0; c < 3; c++) for (let i = 0; i < N3; i++) { ns.uRe[c][i] *= sc; ns.uIm[c][i] *= sc; }
  } else {
    const ux = new Float64Array(N3), uy = new Float64Array(N3), uz = new Float64Array(N3);
    for (let ix = 0; ix < N; ix++) {
      const x = (2 * Math.PI * ix) / N;
      for (let iy = 0; iy < N; iy++) {
        const y = (2 * Math.PI * iy) / N;
        for (let iz = 0; iz < N; iz++) {
          const z = (2 * Math.PI * iz) / N;
          const idx = ix * N2 + iy * N + iz;
          if (name === "TAYLOR_GREEN_32") {
            ux[idx] = Math.sin(x) * Math.cos(y) * Math.cos(z);
            uy[idx] = -Math.cos(x) * Math.sin(y) * Math.cos(z);
            uz[idx] = 0;
          } else {
            // Kida-Pelz high-symmetry vortex
            ux[idx] = Math.sin(x) * (Math.cos(3 * y) * Math.cos(z) - Math.cos(y) * Math.cos(3 * z));
            uy[idx] = Math.sin(y) * (Math.cos(3 * z) * Math.cos(x) - Math.cos(z) * Math.cos(3 * x));
            uz[idx] = Math.sin(z) * (Math.cos(3 * x) * Math.cos(y) - Math.cos(x) * Math.cos(3 * y));
          }
        }
      }
    }
    ns.setPhysicalField(ux, uy, uz);
  }

  const d0 = auditDepletion32(ns);
  let peakEns = d0.enstrophy, peakSnapshot = d0, peakT = 0;
  for (let s = 1; s <= steps; s++) {
    ns.stepRK4(dt);
    if (s % 15 === 0 || s === steps) {
      const snap = auditDepletion32(ns);
      if (snap.enstrophy >= peakEns) {
        peakEns = snap.enstrophy;
        peakSnapshot = snap;
        peakT = s * dt;
      }
    }
  }
  const dEnd = peakSnapshot;

  return {
    flow: name,
    N,
    nu,
    tEvaluatedAtPeakEnstrophy: Number(peakT.toFixed(2)),
    tFinal: Number((steps * dt).toFixed(2)),
    elapsedMs: Math.round(performance.now() - t0),
    enstrophyAmp: Number((dEnd.enstrophy / d0.enstrophy).toFixed(3)),
    maxVorticityAmp: Number((dEnd.maxW / d0.maxW).toFixed(3)),
    maxDivU: Number(dEnd.maxDiv.toExponential(2)),
    max3ChannelIdentityErr: Number(dEnd.maxIdErr.toExponential(2)),
    globalDepletion: {
      commutatorBoundRatio: Number(dEnd.globalDepletion.commutatorSuppressionRatio.toFixed(4)),
      commPlusTiltRatio: Number(dEnd.globalDepletion.commPlusTiltRatio.toFixed(4)),
      actualSignedDepletionRatio: Number(dEnd.globalDepletion.totalDepletionRatio.toFixed(4)),
      criticalReBoostFromCommOnly: Number(dEnd.globalDepletion.effectiveCriticalReBoostFromComm.toFixed(3))
    },
    top1PctCoreDepletion: {
      ch1StretchFrac: Number(dEnd.top1PctCoreDepletion.ch1StretchFrac.toFixed(4)),
      ch2TiltFrac: Number(dEnd.top1PctCoreDepletion.ch2TiltFrac.toFixed(4)),
      ch3CommFrac: Number(dEnd.top1PctCoreDepletion.ch3CommFrac.toFixed(4)),
      commutatorBoundRatio: Number(dEnd.top1PctCoreDepletion.commutatorSuppressionRatio.toFixed(4)),
      commPlusTiltRatio: Number(dEnd.top1PctCoreDepletion.commPlusTiltRatio.toFixed(4)),
      actualSignedDepletionRatio: Number(dEnd.top1PctCoreDepletion.totalDepletionRatio.toFixed(4))
    }
  };
}

console.log(JSON.stringify({
  experiment: "ATTACK B: Exact 3-Channel Commutator-Depletion Regularity Audit on Real 32^3 (32,768-pt) 3D Navier-Stokes at Peak Enstrophy",
  runs: [
    run32CubedFlow("TAYLOR_GREEN_32", 0.0025, 0.05, 110),
    run32CubedFlow("KIDA_PELZ_32", 0.0025, 0.025, 50),
    run32CubedFlow("RANDOM_TURBULENCE_32", 0.0025, 0.03, 55)
  ]
}, null, 2));
