/**
 * ATTACK A: STRETCHED-COORDINATE 3D AXISYMMETRIC TWO-SCALE DIPOLE BLOWUP PROBE
 * ============================================================================
 * Directly attacks the two-wall seam discovered in Experiments 1-7:
 *  - Wall 1 ([S, Omega] Shield): bypassed near/on r = 0 where axisymmetry drives Ch3 -> 0.
 *  - Wall 2 (Advection-Escape): on r = 0 with single-sign psi_1 > 0, positive stretching
 *    2 d_z psi_1 > 0 forces u^z = 2 psi_1 > 0, pushing peakZ upward out of the high-strain zone.
 *
 * Here we engineer the exact TRIPLE-LOCK DIPOLE WINDOW on a non-uniformly stretched
 * coordinate grid (clustering grid points 5x denser near r = 0, z = 0!):
 *   w_1 < 0 for 0 < z < z_split, w_1 > 0 for z > z_split
 * so psi_1(r, z) has a negative well near z = 0+ and rises sharply through 0 at z_zero:
 * on the rising flank (z_min, z_zero), ALL THREE hold simultaneously:
 *   1. u^r = -r d_z psi_1 < 0  (inward radial pinch toward r = 0!)
 *   2. u^z = 2 psi_1 < 0       (downward axial compression toward z = 0!)
 *   3. 2 u_1 d_z psi_1 > 0     (positive axial vortex stretching!)
 *
 * Tests whether Triple-Lock breaks the advection-escape wall and sustains self-similar
 * growth, OR whether nonlinear d_z(u_1^2) feedback / off-axis [S, Omega] collar shear
 * destroys the Triple-Lock window!
 * Author: macxman
 */

import { decompose3Channel } from "./core/fft3dNavierStokes.mjs";

function runTripleLockDipole({ nu, ampU1, ampW1Neg, ampW1Pos, zSplit, uCenter = null, label, maxSteps = 260 }) {
  const t0 = performance.now();
  const Nr = 64, Nz = 64;
  // Smooth coordinate stretching: r(xi) = Rmax * (0.25*xi + 0.75*xi^2), z(eta) = Zmax * (0.25*eta + 0.75*eta^2)
  // Gives 4x higher resolution right at (r = 0, z = 0) with exact metric derivatives dr/dxi, dz/deta!
  const Rmax = 1.0, Zmax = 0.5;
  const rGrid = new Float64Array(Nr + 1);
  const zGrid = new Float64Array(Nz + 1);
  for (let i = 0; i <= Nr; i++) {
    const xi = i / Nr;
    rGrid[i] = Rmax * (0.25 * xi + 0.75 * xi * xi);
  }
  for (let j = 0; j <= Nz; j++) {
    const eta = j / Nz;
    zGrid[j] = Zmax * (0.25 * eta + 0.75 * eta * eta);
  }

  const idx = (i, j) => i * (Nz + 1) + j;
  const size = (Nr + 1) * (Nz + 1);

  let u1 = new Float64Array(size);
  let w1 = new Float64Array(size);
  const psi1 = new Float64Array(size);

  // Initialize True Dipole:
  // Smoothly zero at z = 0 and z = Zmax via tanh boundary ramp (doesn't crush the lower lobe!).
  const zU = uCenter ?? zSplit;
  for (let i = 0; i <= Nr; i++) {
    const r = rGrid[i];
    const radU = Math.exp(-22 * r * r) * Math.pow(1 - r * r, 4);
    const radW = Math.exp(-12 * r * r) * Math.pow(1 - r * r, 4);
    for (let j = 1; j < Nz; j++) {
      const z = zGrid[j];
      const zRamp = Math.tanh(z / 0.015) * Math.tanh((Zmax - z) / 0.04);
      const uBump = Math.exp(-(((z - zU) / 0.032) ** 2)) * zRamp;
      const negLobe = Math.exp(-(((z - 0.55 * zSplit) / 0.04) ** 2));
      const posLobe = Math.exp(-(((z - 2.1 * zSplit) / 0.06) ** 2));
      u1[idx(i, j)] = ampU1 * uBump * radU;
      w1[idx(i, j)] = (-ampW1Neg * negLobe + ampW1Pos * posLobe) * radW * zRamp;
    }
  }

  // Non-uniform 3-point finite difference weights for f'(x_i) and f''(x_i)
  const rW1M = new Float64Array(Nr + 1), rW10 = new Float64Array(Nr + 1), rW1P = new Float64Array(Nr + 1);
  const rW2M = new Float64Array(Nr + 1), rW20 = new Float64Array(Nr + 1), rW2P = new Float64Array(Nr + 1);
  for (let i = 1; i < Nr; i++) {
    const hm = rGrid[i] - rGrid[i - 1];
    const hp = rGrid[i + 1] - rGrid[i];
    rW1M[i] = -hp / (hm * (hm + hp));
    rW10[i] = (hp - hm) / (hm * hp);
    rW1P[i] = hm / (hp * (hm + hp));
    rW2M[i] = 2 / (hm * (hm + hp));
    rW20[i] = -2 / (hm * hp);
    rW2P[i] = 2 / (hp * (hm + hp));
  }
  const zW1M = new Float64Array(Nz + 1), zW10 = new Float64Array(Nz + 1), zW1P = new Float64Array(Nz + 1);
  const zW2M = new Float64Array(Nz + 1), zW20 = new Float64Array(Nz + 1), zW2P = new Float64Array(Nz + 1);
  for (let j = 1; j < Nz; j++) {
    const hm = zGrid[j] - zGrid[j - 1];
    const hp = zGrid[j + 1] - zGrid[j];
    zW1M[j] = -hp / (hm * (hm + hp));
    zW10[j] = (hp - hm) / (hm * hp);
    zW1P[j] = hm / (hp * (hm + hp));
    zW2M[j] = 2 / (hm * (hm + hp));
    zW20[j] = -2 / (hm * hp);
    zW2P[j] = 2 / (hp * (hm + hp));
  }

  // Exact conservative M-matrix weights for 5D radial Laplacian: (1/r^3) d/dr (r^3 df/dr)
  // Guarantees strictly positive off-diagonals (cM > 0, cP > 0) for ANY grid stretching!
  const radLapM = new Float64Array(Nr + 1);
  const radLap0 = new Float64Array(Nr + 1);
  const radLapP = new Float64Array(Nr + 1);
  for (let i = 1; i < Nr; i++) {
    const r = rGrid[i];
    const hm = r - rGrid[i - 1];
    const hp = rGrid[i + 1] - r;
    const drCell = 0.5 * (hm + hp);
    const rM = 0.5 * (rGrid[i - 1] + r);
    const rP = 0.5 * (r + rGrid[i + 1]);
    const r3Inv = 1 / (r * r * r * drCell);
    radLapM[i] = (rM * rM * rM / hm) * r3Inv;
    radLapP[i] = (rP * rP * rP / hp) * r3Inv;
    radLap0[i] = -(radLapM[i] + radLapP[i]);
  }

  // Exact non-uniform SOR solver for -((1/r^3)(r^3 f_r)_r + f_zz) = w1
  function solvePsi(wField, iters = 260) {
    const om = 1.65;
    const h0 = rGrid[1];
    const cAxisR = 8 / (h0 * h0);
    for (let it = 0; it < iters; it++) {
      // r = 0 axis (even symmetry: f_rr + (3/r)f_r = 8(f(h0)-f(0))/h0^2)
      for (let j = 1; j < Nz; j++) {
        const diag = cAxisR - zW20[j];
        const rhs = wField[idx(0, j)] + cAxisR * psi1[idx(1, j)] + zW2P[j] * psi1[idx(0, j + 1)] + zW2M[j] * psi1[idx(0, j - 1)];
        psi1[idx(0, j)] = (1 - om) * psi1[idx(0, j)] + om * (rhs / diag);
      }
      for (let i = 1; i < Nr; i++) {
        const cM = radLapM[i], c0 = radLap0[i], cP = radLapP[i];
        for (let j = 1; j < Nz; j++) {
          const diag = -(c0 + zW20[j]);
          const rhs =
            wField[idx(i, j)] +
            cP * psi1[idx(i + 1, j)] +
            cM * psi1[idx(i - 1, j)] +
            zW2P[j] * psi1[idx(i, j + 1)] +
            zW2M[j] * psi1[idx(i, j - 1)];
          psi1[idx(i, j)] = (1 - om) * psi1[idx(i, j)] + om * (rhs / diag);
        }
      }
    }
  }

  function computeRHS(uF, wF, sorIters = 180) {
    solvePsi(wF, sorIters);
    const du = new Float64Array(size);
    const dw = new Float64Array(size);
    const h0 = rGrid[1];
    const cAxisR = 8 / (h0 * h0);
    let maxCFL = 1e-6;
    let maxStretch = 1e-6;

    for (let i = 0; i < Nr; i++) {
      const r = rGrid[i];
      const hmR = i > 0 ? r - rGrid[i - 1] : h0;
      const hpR = rGrid[i + 1] - r;
      for (let j = 1; j < Nz; j++) {
        const hmZ = zGrid[j] - zGrid[j - 1];
        const hpZ = zGrid[j + 1] - zGrid[j];

        const p_ij = psi1[idx(i, j)];
        const dPsiDz = zW1M[j] * psi1[idx(i, j - 1)] + zW10[j] * p_ij + zW1P[j] * psi1[idx(i, j + 1)];
        const dPsiDr = i === 0 ? 0 : rW1M[i] * psi1[idx(i - 1, j)] + rW10[i] * p_ij + rW1P[i] * psi1[idx(i + 1, j)];
        const ur = -r * dPsiDz;
        const uz = 2 * p_ij + r * dPsiDr;
        const cfl = Math.abs(ur) / Math.min(hmR, hpR) + Math.abs(uz) / Math.min(hmZ, hpZ);
        if (cfl > maxCFL) maxCFL = cfl;
        if (Math.abs(2 * dPsiDz) > maxStretch) maxStretch = Math.abs(2 * dPsiDz);

        let duDr = 0, dwDr = 0;
        if (i > 0) {
          duDr = ur >= 0 ? (uF[idx(i, j)] - uF[idx(i - 1, j)]) / hmR : (uF[idx(i + 1, j)] - uF[idx(i, j)]) / hpR;
          dwDr = ur >= 0 ? (wF[idx(i, j)] - wF[idx(i - 1, j)]) / hmR : (wF[idx(i + 1, j)] - wF[idx(i, j)]) / hpR;
        }
        const duDz = uz >= 0 ? (uF[idx(i, j)] - uF[idx(i, j - 1)]) / hmZ : (uF[idx(i, j + 1)] - uF[idx(i, j)]) / hpZ;
        const dwDz = uz >= 0 ? (wF[idx(i, j)] - wF[idx(i, j - 1)]) / hmZ : (wF[idx(i, j + 1)] - wF[idx(i, j)]) / hpZ;

        const uZZ = zW2M[j] * uF[idx(i, j - 1)] + zW20[j] * uF[idx(i, j)] + zW2P[j] * uF[idx(i, j + 1)];
        const wZZ = zW2M[j] * wF[idx(i, j - 1)] + zW20[j] * wF[idx(i, j)] + zW2P[j] * wF[idx(i, j + 1)];

        let lapU, lapW;
        if (i === 0) {
          lapU = cAxisR * (uF[idx(1, j)] - uF[idx(0, j)]) + uZZ;
          lapW = cAxisR * (wF[idx(1, j)] - wF[idx(0, j)]) + wZZ;
        } else {
          lapU = radLapM[i] * uF[idx(i - 1, j)] + radLap0[i] * uF[idx(i, j)] + radLapP[i] * uF[idx(i + 1, j)] + uZZ;
          lapW = radLapM[i] * wF[idx(i - 1, j)] + radLap0[i] * wF[idx(i, j)] + radLapP[i] * wF[idx(i + 1, j)] + wZZ;
        }

        const uSqM = uF[idx(i, j - 1)] ** 2;
        const uSq0 = uF[idx(i, j)] ** 2;
        const uSqP = uF[idx(i, j + 1)] ** 2;
        const dU1SqDz = zW1M[j] * uSqM + zW10[j] * uSq0 + zW1P[j] * uSqP;

        du[idx(i, j)] = -ur * duDr - uz * duDz + 2 * uF[idx(i, j)] * dPsiDz + nu * lapU;
        dw[idx(i, j)] = -ur * dwDr - uz * dwDz + dU1SqDz + nu * lapW;
      }
    }
    return { du, dw, maxCFL, maxStretch };
  }

  function diagnose() {
    solvePsi(w1, 400);
    // Verify Poisson residual
    let maxRes = 0, maxW1 = 1e-12;
    const h0 = rGrid[1], cAxisR = 8 / (h0 * h0);
    for (let i = 0; i < Nr; i++) {
      for (let j = 1; j < Nz; j++) {
        const wv = w1[idx(i, j)];
        if (Math.abs(wv) > maxW1) maxW1 = Math.abs(wv);
        const lapZ = zW2M[j] * psi1[idx(i, j - 1)] + zW20[j] * psi1[idx(i, j)] + zW2P[j] * psi1[idx(i, j + 1)];
        const lapR = i === 0
          ? cAxisR * (psi1[idx(1, j)] - psi1[idx(0, j)])
          : radLapM[i] * psi1[idx(i - 1, j)] + radLap0[i] * psi1[idx(i, j)] + radLapP[i] * psi1[idx(i + 1, j)];
        const res = Math.abs(-(lapR + lapZ) - wv);
        if (res > maxRes) maxRes = res;
      }
    }
    const poissonRelRes = maxRes / maxW1;

    const urF = new Float64Array(size);
    const utF = new Float64Array(size);
    const uzF = new Float64Array(size);
    for (let i = 0; i <= Nr; i++) {
      const r = rGrid[i];
      for (let j = 0; j <= Nz; j++) {
        let dPsiDz;
        if (j === 0) dPsiDz = psi1[idx(i, 1)] / zGrid[1];
        else if (j === Nz) dPsiDz = -psi1[idx(i, Nz - 1)] / (Zmax - zGrid[Nz - 1]);
        else dPsiDz = zW1M[j] * psi1[idx(i, j - 1)] + zW10[j] * psi1[idx(i, j)] + zW1P[j] * psi1[idx(i, j + 1)];

        let dPsiDr;
        if (i === 0) dPsiDr = 0;
        else if (i === Nr) dPsiDr = -psi1[idx(Nr - 1, j)] / (Rmax - rGrid[Nr - 1]);
        else dPsiDr = rW1M[i] * psi1[idx(i - 1, j)] + rW10[i] * psi1[idx(i, j)] + rW1P[i] * psi1[idx(i + 1, j)];

        urF[idx(i, j)] = -r * dPsiDz;
        utF[idx(i, j)] = r * u1[idx(i, j)];
        uzF[idx(i, j)] = 2 * psi1[idx(i, j)] + r * dPsiDr;
      }
    }

    const A = new Float64Array(9);
    let maxW = 0, peakR = 0, peakZ = 0, peakD = null, peakUz = 0, peakUr = 0;
    let axisMaxW = 0, axisPeakZ = 0, axisUz = 0, axisStretch = 0;
    let maxU1 = 0, tripleLockActiveCount = 0, minAxisPsi1 = 0;

    for (let i = 0; i < Nr; i++) {
      const r = rGrid[i];
      for (let j = 1; j < Nz; j++) {
        const u1Val = u1[idx(i, j)];
        if (Math.abs(u1Val) > maxU1) maxU1 = Math.abs(u1Val);
        if (i === 0 && psi1[idx(0, j)] < minAxisPsi1) minAxisPsi1 = psi1[idx(0, j)];
        const dPsiDz = zW1M[j] * psi1[idx(i, j - 1)] + zW10[j] * psi1[idx(i, j)] + zW1P[j] * psi1[idx(i, j + 1)];
        if (psi1[idx(i, j)] < 0 && dPsiDz > 0 && u1Val > 1) tripleLockActiveCount++;

        if (i === 0) {
          A[0] = -dPsiDz; A[1] = -u1Val;  A[2] = 0;
          A[3] = u1Val;   A[4] = -dPsiDz; A[5] = 0;
          A[6] = 0;       A[7] = 0;       A[8] = 2 * dPsiDz;
        } else {
          const dUrDr = rW1M[i] * urF[idx(i - 1, j)] + rW10[i] * urF[idx(i, j)] + rW1P[i] * urF[idx(i + 1, j)];
          const dUrDz = zW1M[j] * urF[idx(i, j - 1)] + zW10[j] * urF[idx(i, j)] + zW1P[j] * urF[idx(i, j + 1)];
          const dUtDr = rW1M[i] * utF[idx(i - 1, j)] + rW10[i] * utF[idx(i, j)] + rW1P[i] * utF[idx(i + 1, j)];
          const dUtDz = zW1M[j] * utF[idx(i, j - 1)] + zW10[j] * utF[idx(i, j)] + zW1P[j] * utF[idx(i, j + 1)];
          const dUzDr = rW1M[i] * uzF[idx(i - 1, j)] + rW10[i] * uzF[idx(i, j)] + rW1P[i] * uzF[idx(i + 1, j)];
          const dUzDz = zW1M[j] * uzF[idx(i, j - 1)] + zW10[j] * uzF[idx(i, j)] + zW1P[j] * uzF[idx(i, j + 1)];
          const urOverR = urF[idx(i, j)] / r;
          const tr3 = (dUrDr + urOverR + dUzDz) / 3;
          A[0] = dUrDr - tr3; A[1] = -u1Val;        A[2] = dUrDz;
          A[3] = dUtDr;       A[4] = urOverR - tr3; A[5] = dUtDz;
          A[6] = dUzDr;       A[7] = 0;             A[8] = dUzDz - tr3;
        }
        const d = decompose3Channel(A);
        if (i === 0 && d.wNorm > axisMaxW) {
          axisMaxW = d.wNorm; axisPeakZ = zGrid[j]; axisUz = uzF[idx(0, j)]; axisStretch = d.stretchRate;
        }
        if (d.wNorm > maxW) {
          maxW = d.wNorm; peakR = r; peakZ = zGrid[j]; peakD = d;
          peakUz = uzF[idx(i, j)]; peakUr = urF[idx(i, j)];
        }
      }
    }
    return { maxW, maxU1, peakR, peakZ, peakD, peakUz, peakUr, axisMaxW, axisPeakZ, axisUz, axisStretch, tripleLockActiveCount, minAxisPsi1, poissonRelRes };
  }

  const d0 = diagnose();
  const traj = [{
    step: 0,
    t: 0,
    wAmp: 1,
    axisAmp: 1,
    maxU1: Number(d0.maxU1.toFixed(1)),
    peakR: Number(d0.peakR.toFixed(4)),
    peakZ: Number(d0.peakZ.toFixed(4)),
    axisPeakZ: Number(d0.axisPeakZ.toFixed(4)),
    axisUz: Number(d0.axisUz.toFixed(2)),
    axisStretch: Number(d0.axisStretch.toFixed(1)),
    minAxisPsi1: Number(d0.minAxisPsi1.toFixed(3)),
    peakCh1: d0.peakD ? Number(d0.peakD.fracStretch.toFixed(4)) : null,
    peakCh2: d0.peakD ? Number(d0.peakD.fracTilt.toFixed(4)) : null,
    peakCh3: d0.peakD ? Number(d0.peakD.fracComm.toFixed(4)) : null,
    tripleLockCells: d0.tripleLockActiveCount,
    poissonRelRes: Number(d0.poissonRelRes.toExponential(1))
  }];

  const viscCFL = (8 / (rGrid[1] * rGrid[1]) + 2 / (zGrid[1] * zGrid[1])) * nu;
  let t = 0, peakWAmp = 1, peakAxisAmp = 1;
  for (let step = 1; step <= maxSteps; step++) {
    const r1 = computeRHS(u1, w1, 140);
    const dt = Math.min(0.00015, 0.22 / Math.max(100, r1.maxCFL + 4 * viscCFL + 2 * r1.maxStretch));
    const uMid = u1.map((v, k) => v + 0.5 * dt * r1.du[k]);
    const wMid = w1.map((v, k) => v + 0.5 * dt * r1.dw[k]);
    const r2 = computeRHS(uMid, wMid, 140);
    for (let k = 0; k < size; k++) {
      u1[k] += dt * r2.du[k];
      w1[k] += dt * r2.dw[k];
    }
    t += dt;
    if (step % 40 === 0 || step === maxSteps) {
      const d = diagnose();
      if (!d.peakD || !Number.isFinite(d.maxW)) {
        traj.push({ step, t: Number(t.toFixed(6)), status: "BLOWN_OR_NAN" });
        break;
      }
      const wAmp = d.maxW / d0.maxW;
      const axAmp = d.axisMaxW / Math.max(1e-6, d0.axisMaxW);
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
        axisPeakZ: Number(d.axisPeakZ.toFixed(4)),
        axisUz: Number(d.axisUz.toFixed(2)),
        axisStretch: Number(d.axisStretch.toFixed(1)),
        minAxisPsi1: Number(d.minAxisPsi1.toFixed(3)),
        peakCh1: Number(d.peakD.fracStretch.toFixed(4)),
        peakCh2: Number(d.peakD.fracTilt.toFixed(4)),
        peakCh3: Number(d.peakD.fracComm.toFixed(4)),
        tripleLockCells: d.tripleLockActiveCount,
        poissonRelRes: Number(d.poissonRelRes.toExponential(1))
      });
      if (d.maxW > 1e8) break;
    }
  }

  return {
    label, nu,
    drMin: Number(rGrid[1].toFixed(5)),
    dzMin: Number(zGrid[1].toFixed(5)),
    elapsedMs: Math.round(performance.now() - t0),
    initialMaxW: Number(d0.maxW.toFixed(1)),
    initialAxisW: Number(d0.axisMaxW.toFixed(1)),
    peakWAmp: Number(peakWAmp.toFixed(2)),
    peakAxisAmp: Number(peakAxisAmp.toFixed(2)),
    traj
  };
}

console.log(JSON.stringify({
  experiment: "ATTACK A: Stretched-Grid (dr_min=0.004, dz_min=0.002) True Triple-Lock Dipole vs Self-Canceling d_z(u_1^2) Feedback",
  runs: [
    runTripleLockDipole({ nu: 1e-5, ampU1: 220, ampW1Neg: 45000, ampW1Pos: 22000, zSplit: 0.11, uCenter: 0.095, label: "TRUE_TRIPLE_LOCK_STRONG_SWIRL", maxSteps: 280 }),
    runTripleLockDipole({ nu: 5e-6, ampU1: 60,  ampW1Neg: 90000, ampW1Pos: 45000, zSplit: 0.11, uCenter: 0.095, label: "TRUE_TRIPLE_LOCK_HIGH_DIPOLE_RATIO", maxSteps: 280 }),
    runTripleLockDipole({ nu: 5e-6, ampU1: 260, ampW1Neg: -45000, ampW1Pos: -22000, zSplit: 0.11, uCenter: 0.095, label: "HOU_ALIGNED_CONVERGING_DIPOLE", maxSteps: 280 })
  ]
}, null, 2));
