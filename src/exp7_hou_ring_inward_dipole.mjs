/**
 * EXPERIMENT 7: HIGH-AMPLITUDE HOU-TYPE INWARD DIPOLE PINCH — CAN r*(t) -> 0 BREAK THE [S, Omega] SHIELD?
 * ========================================================================================================
 * Tests the exact geometric tension discovered in Experiments 1-6:
 *  - In isotropic 3D NS (Exp 3) and off-axis swirl collars (Exp 5-6), Channel 3 ([S, Omega])
 *    surges to 86%-99.8%, choking vortex stretching (Ch1) down to 0.01%-5.8%.
 *  - Yet on the exact symmetry axis r = 0, axisymmetry forces [S, Omega] === 0 (Ch1 = 100%!).
 * Question: When a strong Hou-type odd-in-z swirl + positive w_1 ring drives violent inward
 * advection u^r = -r d_z psi_1 < 0 AND positive stretching 2 u_1 d_z psi_1 > 0,
 * does pulling the vortex peak toward r = 0 actually crush Ch3 ([S, Omega]) and unlock
 * >10x-100x vorticity blowup—or does the r > 0 swirl-shear collar still keep Ch3 pinned high?
 * Author: macxman
 */

import { decompose3Channel } from "./core/fft3dNavierStokes.mjs";

function runInwardDipolePinch(nu, ampU1, ampW1, label) {
  const t0 = performance.now();
  const Nr = 64, Nz = 64;
  const dr = 1.0 / Nr, dz = 0.5 / Nz;
  const idx = (i, j) => i * (Nz + 1) + j;
  const size = (Nr + 1) * (Nz + 1);

  let u1 = new Float64Array(size);
  let w1 = new Float64Array(size);
  const psi1 = new Float64Array(size);

  // Odd-in-z swirl u_1 concentrated at small z and small r, paired with positive w_1
  // creating strong inward jet u^r < 0 at z = 0+ and strong positive stretching d_z psi_1 > 0!
  for (let i = 0; i <= Nr; i++) {
    const r = i * dr;
    const radEnv = Math.pow(1 - r * r, 6) * Math.exp(-8 * r * r);
    for (let j = 0; j <= Nz; j++) {
      const z = j * dz;
      const sinZ = Math.sin(2 * Math.PI * z);
      const sharpZ = sinZ / (1 + 20 * Math.sin(Math.PI * z) ** 2);
      u1[idx(i, j)] = ampU1 * sharpZ * radEnv;
      w1[idx(i, j)] = ampW1 * sharpZ * radEnv;
    }
  }

  function solvePsi(wField, iters = 150) {
    const invDr2 = 1 / (dr * dr);
    const invDz2 = 1 / (dz * dz);
    const om = 1.72;
    const diag0 = 8 * invDr2 + 2 * invDz2;
    const diagI = 2 * invDr2 + 2 * invDz2;
    for (let it = 0; it < iters; it++) {
      for (let j = 1; j < Nz; j++) {
        const rhs = wField[idx(0, j)] + 8 * invDr2 * psi1[idx(1, j)] + invDz2 * (psi1[idx(0, j + 1)] + psi1[idx(0, j - 1)]);
        psi1[idx(0, j)] = (1 - om) * psi1[idx(0, j)] + om * (rhs / diag0);
      }
      for (let i = 1; i < Nr; i++) {
        const r = i * dr;
        const cP = invDr2 + 1.5 / (r * dr);
        const cM = invDr2 - 1.5 / (r * dr);
        for (let j = 1; j < Nz; j++) {
          const rhs =
            wField[idx(i, j)] +
            cP * psi1[idx(i + 1, j)] +
            cM * psi1[idx(i - 1, j)] +
            invDz2 * (psi1[idx(i, j + 1)] + psi1[idx(i, j - 1)]);
          psi1[idx(i, j)] = (1 - om) * psi1[idx(i, j)] + om * (rhs / diagI);
        }
      }
    }
  }

  function computeRHS(uF, wF) {
    solvePsi(wF, 130);
    const du = new Float64Array(size);
    const dw = new Float64Array(size);
    const invDr2 = 1 / (dr * dr);
    const invDz2 = 1 / (dz * dz);
    let maxVel = 1e-6;

    for (let i = 0; i < Nr; i++) {
      const r = i * dr;
      for (let j = 1; j < Nz; j++) {
        const p_ij = psi1[idx(i, j)];
        const dPsiDz = (psi1[idx(i, j + 1)] - psi1[idx(i, j - 1)]) / (2 * dz);
        const dPsiDr = i === 0 ? 0 : (psi1[idx(i + 1, j)] - psi1[idx(i - 1, j)]) / (2 * dr);
        const ur = -r * dPsiDz;
        const uz = 2 * p_ij + r * dPsiDr;
        const vmag = Math.abs(ur) / dr + Math.abs(uz) / dz;
        if (vmag > maxVel) maxVel = vmag;

        let duDr = 0, dwDr = 0;
        if (i > 0) {
          duDr = ur >= 0 ? (uF[idx(i, j)] - uF[idx(i - 1, j)]) / dr : (uF[idx(i + 1, j)] - uF[idx(i, j)]) / dr;
          dwDr = ur >= 0 ? (wF[idx(i, j)] - wF[idx(i - 1, j)]) / dr : (wF[idx(i + 1, j)] - wF[idx(i, j)]) / dr;
        }
        const duDz = uz >= 0 ? (uF[idx(i, j)] - uF[idx(i, j - 1)]) / dz : (uF[idx(i, j + 1)] - uF[idx(i, j)]) / dz;
        const dwDz = uz >= 0 ? (wF[idx(i, j)] - wF[idx(i, j - 1)]) / dz : (wF[idx(i, j + 1)] - wF[idx(i, j)]) / dz;

        const uZZ = (uF[idx(i, j + 1)] - 2 * uF[idx(i, j)] + uF[idx(i, j - 1)]) * invDz2;
        const wZZ = (wF[idx(i, j + 1)] - 2 * wF[idx(i, j)] + wF[idx(i, j - 1)]) * invDz2;
        const lapU = i === 0
          ? 8 * (uF[idx(1, j)] - uF[idx(0, j)]) * invDr2 + uZZ
          : (uF[idx(i + 1, j)] - 2 * uF[idx(i, j)] + uF[idx(i - 1, j)]) * invDr2 +
            (3 / r) * ((uF[idx(i + 1, j)] - uF[idx(i - 1, j)]) / (2 * dr)) + uZZ;
        const lapW = i === 0
          ? 8 * (wF[idx(1, j)] - wF[idx(0, j)]) * invDr2 + wZZ
          : (wF[idx(i + 1, j)] - 2 * wF[idx(i, j)] + wF[idx(i - 1, j)]) * invDr2 +
            (3 / r) * ((wF[idx(i + 1, j)] - wF[idx(i - 1, j)]) / (2 * dr)) + wZZ;

        const dU1SqDz = (uF[idx(i, j + 1)] ** 2 - uF[idx(i, j - 1)] ** 2) / (2 * dz);
        du[idx(i, j)] = -ur * duDr - uz * duDz + 2 * uF[idx(i, j)] * dPsiDz + nu * lapU;
        dw[idx(i, j)] = -ur * dwDr - uz * dwDz + dU1SqDz + nu * lapW;
      }
    }
    return { du, dw, maxVel };
  }

  function diagnose() {
    solvePsi(w1, 200);
    const urF = new Float64Array(size);
    const utF = new Float64Array(size);
    const uzF = new Float64Array(size);
    for (let i = 0; i <= Nr; i++) {
      const r = i * dr;
      for (let j = 0; j <= Nz; j++) {
        const dPsiDz = j === 0
          ? (psi1[idx(i, 1)] - (-psi1[idx(i, 1)])) / (2 * dz)
          : j === Nz
            ? ((-psi1[idx(i, Nz - 1)]) - psi1[idx(i, Nz - 1)]) / (2 * dz)
            : (psi1[idx(i, j + 1)] - psi1[idx(i, j - 1)]) / (2 * dz);
        const dPsiDr = i === 0 ? 0 : i === Nr ? -psi1[idx(Nr - 1, j)] / dr : (psi1[idx(i + 1, j)] - psi1[idx(i - 1, j)]) / (2 * dr);
        urF[idx(i, j)] = -r * dPsiDz;
        utF[idx(i, j)] = r * u1[idx(i, j)];
        uzF[idx(i, j)] = 2 * psi1[idx(i, j)] + r * dPsiDr;
      }
    }
    const A = new Float64Array(9);
    let maxW = 0, peakR = 0, peakZ = 0, peakD = null;
    let axisMaxW = 0, axisPeakD = null;
    let maxU1 = 0, maxStretchR = 0;
    for (let i = 0; i < Nr; i++) {
      const r = i * dr;
      for (let j = 1; j < Nz; j++) {
        if (Math.abs(u1[idx(i, j)]) > maxU1) maxU1 = Math.abs(u1[idx(i, j)]);
        if (i === 0) {
          const dPsiDz = (psi1[idx(0, j + 1)] - psi1[idx(0, j - 1)]) / (2 * dz);
          const u1Val = u1[idx(0, j)];
          A[0] = -dPsiDz; A[1] = -u1Val;  A[2] = 0;
          A[3] = u1Val;   A[4] = -dPsiDz; A[5] = 0;
          A[6] = 0;       A[7] = 0;       A[8] = 2 * dPsiDz;
        } else {
          const dUrDr = (urF[idx(i + 1, j)] - urF[idx(i - 1, j)]) / (2 * dr);
          const dUrDz = (urF[idx(i, j + 1)] - urF[idx(i, j - 1)]) / (2 * dz);
          const dUtDr = (utF[idx(i + 1, j)] - utF[idx(i - 1, j)]) / (2 * dr);
          const dUtDz = (utF[idx(i, j + 1)] - utF[idx(i, j - 1)]) / (2 * dz);
          const dUzDr = (uzF[idx(i + 1, j)] - uzF[idx(i - 1, j)]) / (2 * dr);
          const dUzDz = (uzF[idx(i, j + 1)] - uzF[idx(i, j - 1)]) / (2 * dz);
          const urOverR = urF[idx(i, j)] / r;
          const utOverR = u1[idx(i, j)];
          const tr3 = (dUrDr + urOverR + dUzDz) / 3;
          A[0] = dUrDr - tr3; A[1] = -utOverR;     A[2] = dUrDz;
          A[3] = dUtDr;       A[4] = urOverR - tr3; A[5] = dUtDz;
          A[6] = dUzDr;       A[7] = 0;             A[8] = dUzDz - tr3;
        }
        const d = decompose3Channel(A);
        if (d.stretchRate > maxStretchR) maxStretchR = d.stretchRate;
        if (i === 0 && d.wNorm > axisMaxW) { axisMaxW = d.wNorm; axisPeakD = d; }
        if (d.wNorm > maxW) { maxW = d.wNorm; peakR = r; peakZ = j * dz; peakD = d; }
      }
    }
    return { maxW, maxU1, peakR, peakZ, peakD, axisMaxW, axisPeakD, maxStretchR };
  }

  const d0 = diagnose();
  const traj = [];
  let t = 0, peakWAmp = 1, peakAxisAmp = 1;
  for (let step = 1; step <= 180; step++) {
    const r1 = computeRHS(u1, w1);
    const dt = Math.min(0.00025, 0.30 / Math.max(50, r1.maxVel));
    const uMid = u1.map((v, k) => v + 0.5 * dt * r1.du[k]);
    const wMid = w1.map((v, k) => v + 0.5 * dt * r1.dw[k]);
    const r2 = computeRHS(uMid, wMid);
    for (let k = 0; k < size; k++) {
      u1[k] += dt * r2.du[k];
      w1[k] += dt * r2.dw[k];
    }
    t += dt;
    if (step % 30 === 0 || step === 180) {
      const d = diagnose();
      const wAmp = d.maxW / d0.maxW;
      const axAmp = d.axisMaxW / d0.axisMaxW;
      if (wAmp > peakWAmp) peakWAmp = wAmp;
      if (axAmp > peakAxisAmp) peakAxisAmp = axAmp;
      traj.push({
        step,
        t: Number(t.toFixed(6)),
        wAmp: Number(wAmp.toFixed(2)),
        axisAmp: Number(axAmp.toFixed(2)),
        maxU1: Number(d.maxU1.toFixed(1)),
        peakR: Number(d.peakR.toFixed(4)),
        peakZ: Number(d.peakZ.toFixed(4)),
        axisStretchRate: Number(d.axisPeakD.stretchRate.toFixed(1)),
        peakCh1Stretch: Number(d.peakD.fracStretch.toFixed(4)),
        peakCh2Tilt: Number(d.peakD.fracTilt.toFixed(4)),
        peakCh3Comm: Number(d.peakD.fracComm.toFixed(4)),
        peakStretchRate: Number(d.peakD.stretchRate.toFixed(1))
      });
      if (!Number.isFinite(d.maxW) || d.maxW > 1e8) break;
    }
  }
  return { label, nu, elapsedMs: Math.round(performance.now() - t0), initialMaxW: Number(d0.maxW.toFixed(1)), peakWAmp: Number(peakWAmp.toFixed(2)), peakAxisAmp: Number(peakAxisAmp.toFixed(2)), traj };
}

console.log(JSON.stringify({
  experiment: "7. High-Amplitude Hou-Type Inward Dipole Pinch — Testing Axis [S, Omega]=0 vs Collar [S, Omega] Shield",
  runs: [
    runInwardDipolePinch(1e-5, 250, 2000, "INWARD_DIPOLE_STRONG_SWIRL_NU_1e-5"),
    runInwardDipolePinch(1e-5, 250, 8000, "INWARD_DIPOLE_EXTREME_PINCH_NU_1e-5")
  ]
}, null, 2));
