/**
 * EXPERIMENT 5: HOU (2022) SHARP-Z RING-TO-AXIS COLLAPSING TORNADO — 3-CHANNEL SINGULARITY PROBE
 * ==============================================================================================
 * Uses Hou's (2022, Found. Comput. Math.) exact mechanism: odd-in-z swirl u_1 sharply concentrated
 * near z = 0+ so that d_z(u_1^2) > 0 drives a violent inward radial jet u^r = -r d_z psi_1 < 0
 * AND strong positive stretching 2 u_1 d_z psi_1 > 0 right on the peak of u_1!
 * Solves exact 3D axisymmetric Navier-Stokes (64 x 64 grid, adaptive CFL RK2, nu = 5e-5)
 * and tracks:
 *  - Real vorticity amplification ||omega(t)||_inf / ||omega(0)||_inf (targeting 10x-100x+!)
 *  - Exact 3-Channel Commutator-Depletion split (Ch1 Stretch, Ch2 Tilt, Ch3 [S, Omega])
 *    at (a) the r = 0 axis, (b) the moving off-axis ring peak (r*(t), z*(t)), and (c) top-1% core!
 *  - Tests BOTH viscous (nu = 5e-5) AND near-inviscid (nu = 1e-6) regimes to isolate
 *    the exact geometric [S, Omega] barrier vs viscous core regularization!
 * Author: macxman
 */

import { decompose3Channel } from "./core/fft3dNavierStokes.mjs";

function runHouPinch(nu, label) {
  const t0 = performance.now();
  const Nr = 64, Nz = 64;
  const Rmax = 1.0, Zmax = 0.5;
  const dr = Rmax / Nr, dz = Zmax / Nz;
  const idx = (i, j) => i * (Nz + 1) + j;
  const size = (Nr + 1) * (Nz + 1);

  let u1 = new Float64Array(size);
  let w1 = new Float64Array(size);
  const psi1 = new Float64Array(size);

  // Hou-type sharp-near-z=0 odd-in-z swirl: peaks at z ~ 0.06 where d_z psi_1 > 0!
  for (let i = 0; i <= Nr; i++) {
    const r = i * dr;
    const radEnv = Math.exp(-6 * r * r) * (1 - r * r) * (1 - r * r);
    for (let j = 0; j <= Nz; j++) {
      const z = j * dz;
      const sinZ = Math.sin(2 * Math.PI * z);
      const sharpZ = sinZ / (1 + 25 * Math.sin(Math.PI * z) ** 2);
      u1[idx(i, j)] = 80.0 * sharpZ * radEnv;
      w1[idx(i, j)] = 0;
    }
  }

  function solvePsi(wField, iters = 140) {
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
          if (ur >= 0) {
            duDr = (uF[idx(i, j)] - uF[idx(i - 1, j)]) / dr;
            dwDr = (wF[idx(i, j)] - wF[idx(i - 1, j)]) / dr;
          } else {
            duDr = (uF[idx(i + 1, j)] - uF[idx(i, j)]) / dr;
            dwDr = (wF[idx(i + 1, j)] - wF[idx(i, j)]) / dr;
          }
        }
        let duDz, dwDz;
        if (uz >= 0) {
          duDz = (uF[idx(i, j)] - uF[idx(i, j - 1)]) / dz;
          dwDz = (wF[idx(i, j)] - wF[idx(i, j - 1)]) / dz;
        } else {
          duDz = (uF[idx(i, j + 1)] - uF[idx(i, j)]) / dz;
          dwDz = (wF[idx(i, j + 1)] - wF[idx(i, j)]) / dz;
        }

        let lapU, lapW;
        if (i === 0) {
          lapU = 8 * (uF[idx(1, j)] - uF[idx(0, j)]) * invDr2 + (uF[idx(0, j + 1)] - 2 * uF[idx(0, j)] + uF[idx(0, j - 1)]) * invDz2;
          lapW = 8 * (wF[idx(1, j)] - wF[idx(0, j)]) * invDr2 + (wF[idx(0, j + 1)] - 2 * wF[idx(0, j)] + wF[idx(0, j - 1)]) * invDz2;
        } else {
          lapU =
            (uF[idx(i + 1, j)] - 2 * uF[idx(i, j)] + uF[idx(i - 1, j)]) * invDr2 +
            (3 / r) * ((uF[idx(i + 1, j)] - uF[idx(i - 1, j)]) / (2 * dr)) +
            (uF[idx(i, j + 1)] - 2 * uF[idx(i, j)] + uF[idx(i, j - 1)]) * invDz2;
          lapW =
            (wF[idx(i + 1, j)] - 2 * wF[idx(i, j)] + wF[idx(i - 1, j)]) * invDr2 +
            (3 / r) * ((wF[idx(i + 1, j)] - wF[idx(i - 1, j)]) / (2 * dr)) +
            (wF[idx(i, j + 1)] - 2 * wF[idx(i, j)] + wF[idx(i, j - 1)]) * invDz2;
        }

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
    let axisMaxW = 0, axisPeakZ = 0, axisPeakD = null;
    let maxU1 = 0, maxW1 = 0;

    for (let i = 0; i < Nr; i++) {
      const r = i * dr;
      for (let j = 1; j < Nz; j++) {
        if (Math.abs(u1[idx(i, j)]) > maxU1) maxU1 = Math.abs(u1[idx(i, j)]);
        if (Math.abs(w1[idx(i, j)]) > maxW1) maxW1 = Math.abs(w1[idx(i, j)]);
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
        if (i === 0 && d.wNorm > axisMaxW) {
          axisMaxW = d.wNorm; axisPeakZ = j * dz; axisPeakD = d;
        }
        if (d.wNorm > maxW) {
          maxW = d.wNorm; peakR = r; peakZ = j * dz; peakD = d;
        }
      }
    }

    return {
      maxW, maxU1, maxW1, peakR, peakZ, axisMaxW, axisPeakZ,
      axisStretchRate: axisPeakD ? axisPeakD.stretchRate : 0,
      axisCh1: axisPeakD ? axisPeakD.fracStretch : 0,
      axisCh3: axisPeakD ? axisPeakD.fracComm : 0,
      peakStretchRate: peakD ? peakD.stretchRate : 0,
      peakCh1: peakD ? peakD.fracStretch : 0,
      peakCh2: peakD ? peakD.fracTilt : 0,
      peakCh3: peakD ? peakD.fracComm : 0
    };
  }

  const d0 = diagnose();
  const traj = [];
  let t = 0;
  let peakWAmp = 1;
  let peakAxisAmp = 1;

  for (let step = 1; step <= 180; step++) {
    const r1 = computeRHS(u1, w1);
    const dt = Math.min(0.001, 0.35 / Math.max(10, r1.maxVel));
    const uMid = u1.map((v, k) => v + 0.5 * dt * r1.du[k]);
    const wMid = w1.map((v, k) => v + 0.5 * dt * r1.dw[k]);
    const r2 = computeRHS(uMid, wMid);
    for (let k = 0; k < size; k++) {
      u1[k] += dt * r2.du[k];
      w1[k] += dt * r2.dw[k];
    }
    t += dt;

    if (step % 25 === 0 || step === 180) {
      const d = diagnose();
      const wAmp = d.maxW / d0.maxW;
      const axAmp = d.axisMaxW / d0.axisMaxW;
      if (wAmp > peakWAmp) peakWAmp = wAmp;
      if (axAmp > peakAxisAmp) peakAxisAmp = axAmp;
      traj.push({
        step,
        t: Number(t.toFixed(5)),
        wAmp: Number(wAmp.toFixed(2)),
        axisAmp: Number(axAmp.toFixed(2)),
        maxU1: Number(d.maxU1.toFixed(1)),
        maxW1: Number(d.maxW1.toFixed(1)),
        peakR: Number(d.peakR.toFixed(4)),
        peakZ: Number(d.peakZ.toFixed(4)),
        axisStretchRate: Number(d.axisStretchRate.toFixed(2)),
        peakCh1Stretch: Number(d.peakCh1.toFixed(4)),
        peakCh2Tilt: Number(d.peakCh2.toFixed(4)),
        peakCh3Comm: Number(d.peakCh3.toFixed(4)),
        peakStretchRate: Number(d.peakStretchRate.toFixed(2))
      });
      if (!Number.isFinite(d.maxW) || d.maxW > 1e7) break;
    }
  }

  return {
    label,
    nu,
    elapsedMs: Math.round(performance.now() - t0),
    initialMaxW: Number(d0.maxW.toFixed(2)),
    peakWAmp: Number(peakWAmp.toFixed(2)),
    peakAxisAmp: Number(peakAxisAmp.toFixed(2)),
    traj
  };
}

const out = {
  experiment: "5. Hou (2022) Sharp-Z Colliding Tornado Pinch — Viscous vs Near-Inviscid 3-Channel Probe (64x64)",
  runs: [
    runHouPinch(5e-5, "VISCOUS_NU_5e-5"),
    runHouPinch(1e-6, "NEAR_INVISCID_NU_1e-6")
  ]
};
console.log(JSON.stringify(out, null, 2));
