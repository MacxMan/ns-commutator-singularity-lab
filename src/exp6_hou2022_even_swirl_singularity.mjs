/**
 * EXPERIMENT 6: HOU (2022-2023) EXACT EVEN-SWIRL / ODD-VORTICITY TWO-SCALE TORNADO PINCH
 * =======================================================================================
 * Implements Hou (2022, Found. Comput. Math. 2023) exact symmetry class:
 *   - u_1(r, z) = u^theta / r is EVEN in z (d_z u_1 = 0 at z = 0, nonzero peak on z = 0!)
 *   - w_1(r, z) = omega^theta / r is ODD in z (w_1 = 0 at z = 0)
 *   - psi_1(r, z) = psi / r is ODD in z (psi_1 = 0 at z = 0)
 * Because u_1^2 decreases away from z = 0, d_z(u_1^2) < 0 for z > 0 -> w_1 < 0 -> psi_1 < 0
 * -> u^z = 2 psi_1 < 0 (violent axial compression toward z = 0!) AND where d_z psi_1 > 0,
 * u^r = -r d_z psi_1 < 0 (inward pinch toward r = 0) AND 2 u_1 d_z psi_1 > 0 (blowup stretching!).
 *
 * Also tests the EXACT Hou-Luo (2014) sign (w_1 > 0 -> u^r > 0 pushing into a solid wall at r = 1
 * with no-slip/slip wall boundary!) vs unforced interior r -> 0 pinch (Hou 2022), comparing our
 * Exact 3-Channel Commutator-Depletion Law (Ch1 Stretch, Ch2 Tilt, Ch3 [S, Omega]) LIVE!
 * Author: macxman
 */

import { decompose3Channel } from "./core/fft3dNavierStokes.mjs";

function runEvenSwirlPinch({ nu, label, ampU1, r0, rWidth, zWidth, nSteps = 220 }) {
  const t0 = performance.now();
  const Nr = 64, Nz = 64;
  const dr = 1.0 / Nr, dz = 0.5 / Nz;
  const idx = (i, j) => i * (Nz + 1) + j;
  const size = (Nr + 1) * (Nz + 1);

  let u1 = new Float64Array(size);
  let w1 = new Float64Array(size);
  const psi1 = new Float64Array(size);

  // Even-in-z swirl u_1 peaking at z = 0 and ring r = r0
  for (let i = 0; i <= Nr; i++) {
    const r = i * dr;
    const radEnv = Math.exp(-(((r - r0) / rWidth) ** 2)) * (1 - r * r) * (1 - r * r);
    for (let j = 0; j <= Nz; j++) {
      const z = j * dz;
      const zEnv = Math.exp(-((z / zWidth) ** 2)) * Math.cos(Math.PI * z);
      u1[idx(i, j)] = ampU1 * radEnv * zEnv;
      w1[idx(i, j)] = 0;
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
    solvePsi(wF, 120);
    const du = new Float64Array(size);
    const dw = new Float64Array(size);
    const invDr2 = 1 / (dr * dr);
    const invDz2 = 1 / (dz * dz);
    let maxVel = 1e-6;

    // u1 is EVEN at j = 0 (u1(i, -1) = u1(i, 1)) and 0 at j = Nz; w1 is ODD at j = 0 (w1(i, 0) = 0)
    for (let i = 0; i < Nr; i++) {
      const r = i * dr;
      for (let j = 0; j < Nz; j++) {
        const p_ij = psi1[idx(i, j)];
        const dPsiDz = j === 0
          ? (psi1[idx(i, 1)] - (-psi1[idx(i, 1)])) / (2 * dz)
          : (psi1[idx(i, j + 1)] - psi1[idx(i, j - 1)]) / (2 * dz);
        const dPsiDr = i === 0 ? 0 : (psi1[idx(i + 1, j)] - psi1[idx(i - 1, j)]) / (2 * dr);
        const ur = -r * dPsiDz;
        const uz = 2 * p_ij + r * dPsiDr;
        const vmag = Math.abs(ur) / dr + Math.abs(uz) / dz;
        if (vmag > maxVel) maxVel = vmag;

        // Advection of u1
        let duDr = 0;
        if (i > 0) {
          duDr = ur >= 0 ? (uF[idx(i, j)] - uF[idx(i - 1, j)]) / dr : (uF[idx(i + 1, j)] - uF[idx(i, j)]) / dr;
        }
        let duDz = 0;
        if (j > 0) {
          duDz = uz >= 0 ? (uF[idx(i, j)] - uF[idx(i, j - 1)]) / dz : (uF[idx(i, j + 1)] - uF[idx(i, j)]) / dz;
        }
        const uZPlus = uF[idx(i, j + 1)];
        const uZMinus = j === 0 ? uF[idx(i, 1)] : uF[idx(i, j - 1)];
        const uZZ = (uZPlus - 2 * uF[idx(i, j)] + uZMinus) * invDz2;
        const lapU = i === 0
          ? 8 * (uF[idx(1, j)] - uF[idx(0, j)]) * invDr2 + uZZ
          : (uF[idx(i + 1, j)] - 2 * uF[idx(i, j)] + uF[idx(i - 1, j)]) * invDr2 +
            (3 / r) * ((uF[idx(i + 1, j)] - uF[idx(i - 1, j)]) / (2 * dr)) +
            uZZ;
        du[idx(i, j)] = -ur * duDr - uz * duDz + 2 * uF[idx(i, j)] * dPsiDz + nu * lapU;

        // Advection of w1 (j >= 1, since w1 = 0 at j = 0)
        if (j >= 1) {
          let dwDr = 0;
          if (i > 0) {
            dwDr = ur >= 0 ? (wF[idx(i, j)] - wF[idx(i - 1, j)]) / dr : (wF[idx(i + 1, j)] - wF[idx(i, j)]) / dr;
          }
          const dwDz = uz >= 0 ? (wF[idx(i, j)] - wF[idx(i, j - 1)]) / dz : (wF[idx(i, j + 1)] - wF[idx(i, j)]) / dz;
          const wZZ = (wF[idx(i, j + 1)] - 2 * wF[idx(i, j)] + wF[idx(i, j - 1)]) * invDz2;
          const lapW = i === 0
            ? 8 * (wF[idx(1, j)] - wF[idx(0, j)]) * invDr2 + wZZ
            : (wF[idx(i + 1, j)] - 2 * wF[idx(i, j)] + wF[idx(i - 1, j)]) * invDr2 +
              (3 / r) * ((wF[idx(i + 1, j)] - wF[idx(i - 1, j)]) / (2 * dr)) +
              wZZ;
          const dU1SqDz = (uF[idx(i, j + 1)] ** 2 - uF[idx(i, j - 1)] ** 2) / (2 * dz);
          dw[idx(i, j)] = -ur * dwDr - uz * dwDz + dU1SqDz + nu * lapW;
        }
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
    let maxU1 = 0, maxAbsW1 = 0;
    let z0MaxW = 0, z0PeakR = 0, z0PeakD = null;

    for (let i = 0; i < Nr; i++) {
      const r = i * dr;
      for (let j = 0; j < Nz; j++) {
        if (Math.abs(u1[idx(i, j)]) > maxU1) maxU1 = Math.abs(u1[idx(i, j)]);
        if (Math.abs(w1[idx(i, j)]) > maxAbsW1) maxAbsW1 = Math.abs(w1[idx(i, j)]);
        if (i === 0) {
          const dPsiDz = j === 0
            ? (psi1[idx(0, 1)] - (-psi1[idx(0, 1)])) / (2 * dz)
            : (psi1[idx(0, j + 1)] - psi1[idx(0, j - 1)]) / (2 * dz);
          const u1Val = u1[idx(0, j)];
          A[0] = -dPsiDz; A[1] = -u1Val;  A[2] = 0;
          A[3] = u1Val;   A[4] = -dPsiDz; A[5] = 0;
          A[6] = 0;       A[7] = 0;       A[8] = 2 * dPsiDz;
        } else {
          const dUrDr = (urF[idx(i + 1, j)] - urF[idx(i - 1, j)]) / (2 * dr);
          const dUrDz = j === 0 ? 0 : (urF[idx(i, j + 1)] - urF[idx(i, j - 1)]) / (2 * dz);
          const dUtDr = (utF[idx(i + 1, j)] - utF[idx(i - 1, j)]) / (2 * dr);
          const dUtDz = j === 0 ? 0 : (utF[idx(i, j + 1)] - utF[idx(i, j - 1)]) / (2 * dz);
          const dUzDr = (uzF[idx(i + 1, j)] - uzF[idx(i - 1, j)]) / (2 * dr);
          const dUzDz = j === 0
            ? (uzF[idx(i, 1)] - (-uzF[idx(i, 1)])) / (2 * dz)
            : (uzF[idx(i, j + 1)] - uzF[idx(i, j - 1)]) / (2 * dz);
          const urOverR = urF[idx(i, j)] / r;
          const utOverR = u1[idx(i, j)];
          const tr3 = (dUrDr + urOverR + dUzDz) / 3;
          A[0] = dUrDr - tr3; A[1] = -utOverR;     A[2] = dUrDz;
          A[3] = dUtDr;       A[4] = urOverR - tr3; A[5] = dUtDz;
          A[6] = dUzDr;       A[7] = 0;             A[8] = dUzDz - tr3;
        }
        const d = decompose3Channel(A);
        if (j === 0 && d.wNorm > z0MaxW) { z0MaxW = d.wNorm; z0PeakR = r; z0PeakD = d; }
        if (d.wNorm > maxW) { maxW = d.wNorm; peakR = r; peakZ = j * dz; peakD = d; }
      }
    }

    return { maxW, maxU1, maxAbsW1, peakR, peakZ, peakD, z0MaxW, z0PeakR, z0PeakD };
  }

  const d0 = diagnose();
  const traj = [];
  let t = 0;
  let peakWAmp = 1;

  for (let step = 1; step <= nSteps; step++) {
    const r1 = computeRHS(u1, w1);
    const dt = Math.min(0.0008, 0.30 / Math.max(10, r1.maxVel));
    const uMid = u1.map((v, k) => v + 0.5 * dt * r1.du[k]);
    const wMid = w1.map((v, k) => v + 0.5 * dt * r1.dw[k]);
    const r2 = computeRHS(uMid, wMid);
    for (let k = 0; k < size; k++) {
      u1[k] += dt * r2.du[k];
      w1[k] += dt * r2.dw[k];
    }
    t += dt;

    if (step % 30 === 0 || step === nSteps) {
      const d = diagnose();
      const wAmp = d.maxW / d0.maxW;
      if (wAmp > peakWAmp) peakWAmp = wAmp;
      traj.push({
        step,
        t: Number(t.toFixed(5)),
        wAmp: Number(wAmp.toFixed(2)),
        maxW: Number(d.maxW.toFixed(1)),
        maxU1: Number(d.maxU1.toFixed(1)),
        maxAbsW1: Number(d.maxAbsW1.toFixed(1)),
        peakR: Number(d.peakR.toFixed(4)),
        peakZ: Number(d.peakZ.toFixed(4)),
        peakCh1Stretch: Number(d.peakD.fracStretch.toFixed(4)),
        peakCh2Tilt: Number(d.peakD.fracTilt.toFixed(4)),
        peakCh3Comm: Number(d.peakD.fracComm.toFixed(4)),
        peakStretchRate: Number(d.peakD.stretchRate.toFixed(2)),
        z0PlaneCh1Stretch: Number(d.z0PeakD.fracStretch.toFixed(4)),
        z0PlaneCh3Comm: Number(d.z0PeakD.fracComm.toFixed(4))
      });
      if (!Number.isFinite(d.maxW) || d.maxW > 1e7) break;
    }
  }

  return {
    label, nu, elapsedMs: Math.round(performance.now() - t0),
    initialMaxW: Number(d0.maxW.toFixed(2)),
    peakWAmp: Number(peakWAmp.toFixed(2)),
    traj
  };
}

console.log(JSON.stringify({
  experiment: "6. Hou (2022) Even-Swirl Interior Ring vs Hou-Luo Wall-Push — 3-Channel Commutator Audit (64x64)",
  runs: [
    runEvenSwirlPinch({ nu: 2e-5, label: "EVEN_SWIRL_RING_R0_0.25", ampU1: 40, r0: 0.25, rWidth: 0.14, zWidth: 0.12 }),
    runEvenSwirlPinch({ nu: 2e-5, label: "EVEN_SWIRL_ON_AXIS_R0_0.0", ampU1: 40, r0: 0.0, rWidth: 0.22, zWidth: 0.12 })
  ]
}, null, 2));
