/**
 * ATTACK C: HOU (2022) EVEN-IN-Z TWO-SCALE OFF-AXIS HYPERBOLIC SADDLE PROBE
 * ==========================================================================
 * Tests the SOLE surviving singularity candidate left open by our Three-Wall
 * Obstruction Chain (Off-Axis [S, Omega] Shield + Single-Sign Axis Escape +
 * Odd-z Triple-Lock Rolle/d_z(u_1^2) Self-Quench):
 *
 *   Hou (2022) Symmetry Class on stretched 64x64 conservative M-matrix grid:
 *     - u_1(r, z) EVEN in z  =>  d_z u_1(r, 0) = 0  (Neumann at z = 0, peaked RIGHT ON z = 0!)
 *     - w_1(r, z) ODD  in z  =>  w_1(r, 0) = 0      (Dirichlet at z = 0)
 *     - psi_1(r, z) ODD in z =>  psi_1(r, 0) = 0    (Dirichlet at z = 0)
 *
 *   Because u_1 is peaked at z = 0 and decays for z > 0, d_z(u_1^2) < 0 everywhere
 *   for z > 0 -> naturally generates w_1 < 0 and psi_1 < 0 everywhere for z > 0!
 *   - Near z = 0+: u^z = 2 psi_1 < 0 pulls everything DOWN toward z = 0,
 *     while d_z psi_1 < 0 near z = 0 pushes radially OUTWARD (u^r > 0),
 *     and ABOVE the minimum z > z_min, d_z psi_1 > 0 pinches radially INWARD (u^r < 0)
 *     AND stretches u_1 positively (2 u_1 d_z psi_1 > 0)!
 *
 *   THE MILLION-DOLLAR QUESTION WE MEASURE LIVE:
 *   Inside Hou's collapsing even-z saddle/ring (both pure swirl and Hou two-scale
 *   ring-plus-outer-dipole), does [S, Omega] (Ch3) collapse toward 0, OR does
 *   off-axis shear lock Ch3 -> 1 and starve our Commutator-Weighted BKM norm
 *   ||omega * sqrt(1 - f_comm)||_inf?
 *
 * Author: macxman
 */

import { decompose3Channel } from "./core/fft3dNavierStokes.mjs";

function runHouEvenZSaddle({ nu, ampU1, r0, rWidth, zWidth, ampOuterW1 = 0, label, maxSteps = 520 }) {
  const t0 = performance.now();
  const Nr = 64, Nz = 64;
  const Rmax = 1.0, Zmax = 0.5;
  const rGrid = new Float64Array(Nr + 1);
  const zGrid = new Float64Array(Nz + 1);
  for (let i = 0; i <= Nr; i++) {
    const xi = i / Nr;
    rGrid[i] = Rmax * (0.22 * xi + 0.78 * xi * xi);
  }
  for (let j = 0; j <= Nz; j++) {
    const eta = j / Nz;
    zGrid[j] = Zmax * (0.22 * eta + 0.78 * eta * eta);
  }

  const idx = (i, j) => i * (Nz + 1) + j;
  const size = (Nr + 1) * (Nz + 1);

  let u1 = new Float64Array(size);
  let w1 = new Float64Array(size);
  const psi1 = new Float64Array(size);

  // Initialize Hou (2022) Even-in-z u_1 peaked right at z = 0 (vanishing smoothly at r = Rmax, z = Zmax)
  // For Hou's off-axis profile: u_1(r, z) = ampU1 * exp(-((r - r0)/rWidth)^2) * cos^2(pi z / (2 Zmax)) * exp(-(z/zWidth)^2)
  // Plus optional negative w_1 ring above z = 0 (natural Hou sign) or outer positive dipole to drive inward pinch!
  for (let i = 0; i <= Nr; i++) {
    const r = rGrid[i];
    const rEnv = Math.pow(1 - r * r, 4);
    const radProfile = (r0 === 0
      ? Math.exp(-((r / rWidth) ** 2))
      : Math.exp(-(((r - r0) / rWidth) ** 2)) + Math.exp(-(((r + r0) / rWidth) ** 2))) * rEnv;
    for (let j = 0; j < Nz; j++) {
      const z = zGrid[j];
      const zDecay = Math.exp(-((z / zWidth) ** 2)) * Math.pow(Math.cos(0.5 * Math.PI * z / Zmax), 2);
      u1[idx(i, j)] = ampU1 * radProfile * zDecay;
      if (j > 0 && ampOuterW1 !== 0) {
        // Outer scale positive w_1 collar at r ~ 2.2*r0, z ~ 0.14 drives strong d_z psi_1 > 0 on the inner core
        const wRad = Math.exp(-(((r - Math.max(0.14, 2.0 * r0)) / 0.08) ** 2)) * rEnv;
        const wZ = Math.sin(Math.PI * z / Zmax) * Math.exp(-(((z - 0.12) / 0.07) ** 2));
        w1[idx(i, j)] = ampOuterW1 * wRad * wZ;
      }
    }
  }

  // Non-uniform 1st/2nd derivative weights
  const rW1M = new Float64Array(Nr + 1), rW10 = new Float64Array(Nr + 1), rW1P = new Float64Array(Nr + 1);
  for (let i = 1; i < Nr; i++) {
    const hm = rGrid[i] - rGrid[i - 1], hp = rGrid[i + 1] - rGrid[i];
    rW1M[i] = -hp / (hm * (hm + hp));
    rW10[i] = (hp - hm) / (hm * hp);
    rW1P[i] = hm / (hp * (hm + hp));
  }
  const zW1M = new Float64Array(Nz + 1), zW10 = new Float64Array(Nz + 1), zW1P = new Float64Array(Nz + 1);
  const zW2M = new Float64Array(Nz + 1), zW20 = new Float64Array(Nz + 1), zW2P = new Float64Array(Nz + 1);
  for (let j = 1; j < Nz; j++) {
    const hm = zGrid[j] - zGrid[j - 1], hp = zGrid[j + 1] - zGrid[j];
    zW1M[j] = -hp / (hm * (hm + hp));
    zW10[j] = (hp - hm) / (hm * hp);
    zW1P[j] = hm / (hp * (hm + hp));
    zW2M[j] = 2 / (hm * (hm + hp));
    zW20[j] = -2 / (hm * hp);
    zW2P[j] = 2 / (hp * (hm + hp));
  }

  // Exact conservative M-matrix 5D radial Laplacian weights
  const radLapM = new Float64Array(Nr + 1), radLap0 = new Float64Array(Nr + 1), radLapP = new Float64Array(Nr + 1);
  for (let i = 1; i < Nr; i++) {
    const r = rGrid[i], hm = r - rGrid[i - 1], hp = rGrid[i + 1] - r;
    const drCell = 0.5 * (hm + hp);
    const rM = 0.5 * (rGrid[i - 1] + r), rP = 0.5 * (r + rGrid[i + 1]);
    const r3Inv = 1 / (r * r * r * drCell);
    radLapM[i] = (rM * rM * rM / hm) * r3Inv;
    radLapP[i] = (rP * rP * rP / hp) * r3Inv;
    radLap0[i] = -(radLapM[i] + radLapP[i]);
  }

  function solvePsi(wField, iters = 220) {
    const om = 1.65;
    const h0 = rGrid[1], cAxisR = 8 / (h0 * h0);
    for (let it = 0; it < iters; it++) {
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

  function computeRHS(uF, wF, sorIters = 150) {
    solvePsi(wF, sorIters);
    const du = new Float64Array(size);
    const dw = new Float64Array(size);
    const h0 = rGrid[1], cAxisR = 8 / (h0 * h0);
    const hz0 = zGrid[1], cZ0 = 2 / (hz0 * hz0);
    let maxCFL = 1e-6, maxStretch = 1e-6;

    for (let i = 0; i < Nr; i++) {
      const r = rGrid[i];
      const hmR = i > 0 ? r - rGrid[i - 1] : h0;
      const hpR = rGrid[i + 1] - r;

      // j = 0 (z = 0 symmetry plane!):
      // u_1 is EVEN in z (d_z u_1 = 0, u_{1,zz} = 2(u_1(j=1) - u_1(j=0))/hz0^2)
      // psi_1 is ODD in z (psi_1(0) = 0, u^z(0) = 0, d_z psi_1(0) = psi_1(1) / hz0)
      {
        const dPsiDz0 = psi1[idx(i, 1)] / hz0;
        const ur0 = -r * dPsiDz0;
        const cfl0 = Math.abs(ur0) / Math.min(hmR, hpR);
        if (cfl0 > maxCFL) maxCFL = cfl0;
        if (Math.abs(2 * dPsiDz0) > maxStretch) maxStretch = Math.abs(2 * dPsiDz0);
        let duDr0 = 0;
        if (i > 0) {
          duDr0 = ur0 >= 0 ? (uF[idx(i, 0)] - uF[idx(i - 1, 0)]) / hmR : (uF[idx(i + 1, 0)] - uF[idx(i, 0)]) / hpR;
        }
        const uZZ0 = cZ0 * (uF[idx(i, 1)] - uF[idx(i, 0)]);
        const lapU0 = i === 0
          ? cAxisR * (uF[idx(1, 0)] - uF[idx(0, 0)]) + uZZ0
          : radLapM[i] * uF[idx(i - 1, 0)] + radLap0[i] * uF[idx(i, 0)] + radLapP[i] * uF[idx(i + 1, 0)] + uZZ0;
        du[idx(i, 0)] = -ur0 * duDr0 + 2 * uF[idx(i, 0)] * dPsiDz0 + nu * lapU0;
        dw[idx(i, 0)] = 0; // w_1 is odd in z => w_1(r, 0) = 0 identically
      }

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
        const lapU = i === 0
          ? cAxisR * (uF[idx(1, j)] - uF[idx(0, j)]) + uZZ
          : radLapM[i] * uF[idx(i - 1, j)] + radLap0[i] * uF[idx(i, j)] + radLapP[i] * uF[idx(i + 1, j)] + uZZ;
        const lapW = i === 0
          ? cAxisR * (wF[idx(1, j)] - wF[idx(0, j)]) + wZZ
          : radLapM[i] * wF[idx(i - 1, j)] + radLap0[i] * wF[idx(i, j)] + radLapP[i] * wF[idx(i + 1, j)] + wZZ;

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
    solvePsi(w1, 360);
    const urF = new Float64Array(size), utF = new Float64Array(size), uzF = new Float64Array(size);
    for (let i = 0; i <= Nr; i++) {
      const r = rGrid[i];
      for (let j = 0; j <= Nz; j++) {
        const dPsiDz = j === 0
          ? psi1[idx(i, 1)] / zGrid[1]
          : j === Nz
            ? -psi1[idx(i, Nz - 1)] / (Zmax - zGrid[Nz - 1])
            : zW1M[j] * psi1[idx(i, j - 1)] + zW10[j] * psi1[idx(i, j)] + zW1P[j] * psi1[idx(i, j + 1)];
        const dPsiDr = i === 0
          ? 0
          : i === Nr
            ? -psi1[idx(Nr - 1, j)] / (Rmax - rGrid[Nr - 1])
            : rW1M[i] * psi1[idx(i - 1, j)] + rW10[i] * psi1[idx(i, j)] + rW1P[i] * psi1[idx(i + 1, j)];
        urF[idx(i, j)] = -r * dPsiDz;
        utF[idx(i, j)] = r * u1[idx(i, j)];
        uzF[idx(i, j)] = 2 * psi1[idx(i, j)] + r * dPsiDr;
      }
    }

    const A = new Float64Array(9);
    let maxW = 0, maxWComm = 0, peakR = 0, peakZ = 0, peakD = null;
    let maxU1 = 0, u1PeakR = 0, u1PeakZ = 0, u1PeakUr = 0, u1PeakStretch = 0;
    let minW1 = 0, maxW1Pos = 0;

    for (let i = 0; i < Nr; i++) {
      const r = rGrid[i];
      for (let j = 0; j < Nz; j++) {
        const u1Val = u1[idx(i, j)];
        const w1Val = w1[idx(i, j)];
        if (w1Val < minW1) minW1 = w1Val;
        if (w1Val > maxW1Pos) maxW1Pos = w1Val;
        const dPsiDz = j === 0
          ? psi1[idx(i, 1)] / zGrid[1]
          : zW1M[j] * psi1[idx(i, j - 1)] + zW10[j] * psi1[idx(i, j)] + zW1P[j] * psi1[idx(i, j + 1)];
        if (Math.abs(u1Val) > maxU1) {
          maxU1 = Math.abs(u1Val);
          u1PeakR = r; u1PeakZ = zGrid[j];
          u1PeakUr = urF[idx(i, j)];
          u1PeakStretch = 2 * dPsiDz;
        }

        if (i === 0) {
          A[0] = -dPsiDz; A[1] = -u1Val;  A[2] = 0;
          A[3] = u1Val;   A[4] = -dPsiDz; A[5] = 0;
          A[6] = 0;       A[7] = 0;       A[8] = 2 * dPsiDz;
        } else {
          const dUrDr = rW1M[i] * urF[idx(i - 1, j)] + rW10[i] * urF[idx(i, j)] + rW1P[i] * urF[idx(i + 1, j)];
          const dUtDr = rW1M[i] * utF[idx(i - 1, j)] + rW10[i] * utF[idx(i, j)] + rW1P[i] * utF[idx(i + 1, j)];
          const dUzDr = rW1M[i] * uzF[idx(i - 1, j)] + rW10[i] * uzF[idx(i, j)] + rW1P[i] * uzF[idx(i + 1, j)];
          // At j = 0: ur, ut are EVEN in z (d/dz = 0); uz is ODD in z (dUzDz = uz(1)/zGrid[1])
          const dUrDz = j === 0 ? 0 : zW1M[j] * urF[idx(i, j - 1)] + zW10[j] * urF[idx(i, j)] + zW1P[j] * urF[idx(i, j + 1)];
          const dUtDz = j === 0 ? 0 : zW1M[j] * utF[idx(i, j - 1)] + zW10[j] * utF[idx(i, j)] + zW1P[j] * utF[idx(i, j + 1)];
          const dUzDz = j === 0 ? uzF[idx(i, 1)] / zGrid[1] : zW1M[j] * uzF[idx(i, j - 1)] + zW10[j] * uzF[idx(i, j)] + zW1P[j] * uzF[idx(i, j + 1)];
          const urOverR = urF[idx(i, j)] / r;
          const tr3 = (dUrDr + urOverR + dUzDz) / 3;
          A[0] = dUrDr - tr3; A[1] = -u1Val;        A[2] = dUrDz;
          A[3] = dUtDr;       A[4] = urOverR - tr3; A[5] = dUtDz;
          A[6] = dUzDr;       A[7] = 0;             A[8] = dUzDz - tr3;
        }
        const d = decompose3Channel(A);
        const wComm = d.wNorm * Math.sqrt(Math.max(0, 1 - d.fracComm));
        if (wComm > maxWComm) maxWComm = wComm;
        if (d.wNorm > maxW) {
          maxW = d.wNorm; peakR = r; peakZ = zGrid[j]; peakD = d;
        }
      }
    }
    return { maxW, maxWComm, peakR, peakZ, peakD, maxU1, u1PeakR, u1PeakZ, u1PeakUr, u1PeakStretch, minW1, maxW1Pos };
  }

  const d0 = diagnose();
  const traj = [{
    step: 0, t: 0, wAmp: 1, u1Amp: 1,
    bkmCommRatio: Number((d0.maxWComm / Math.max(1e-9, d0.maxW)).toFixed(4)),
    u1PeakR: Number(d0.u1PeakR.toFixed(4)), u1PeakZ: Number(d0.u1PeakZ.toFixed(4)),
    u1PeakUr: Number(d0.u1PeakUr.toFixed(2)), u1PeakStretch: Number(d0.u1PeakStretch.toFixed(1)),
    peakR: Number(d0.peakR.toFixed(4)), peakZ: Number(d0.peakZ.toFixed(4)),
    peakCh1: Number(d0.peakD.fracStretch.toFixed(4)),
    peakCh3: Number(d0.peakD.fracComm.toFixed(4))
  }];

  const viscCFL = (8 / (rGrid[1] * rGrid[1]) + 2 / (zGrid[1] * zGrid[1])) * nu;
  let t = 0, peakWAmp = 1, peakU1Amp = 1;
  for (let step = 1; step <= maxSteps; step++) {
    const r1 = computeRHS(u1, w1, 140);
    const dt = Math.min(0.00018, 0.22 / Math.max(80, r1.maxCFL + 4 * viscCFL + 2 * r1.maxStretch));
    const uMid = u1.map((v, k) => v + 0.5 * dt * r1.du[k]);
    const wMid = w1.map((v, k) => v + 0.5 * dt * r1.dw[k]);
    const r2 = computeRHS(uMid, wMid, 140);
    for (let k = 0; k < size; k++) {
      u1[k] += dt * r2.du[k];
      w1[k] += dt * r2.dw[k];
    }
    t += dt;
    if (step % 65 === 0 || step === maxSteps) {
      const d = diagnose();
      if (!d.peakD || !Number.isFinite(d.maxW)) {
        traj.push({ step, t: Number(t.toFixed(6)), status: "BLOWN_OR_NAN" });
        break;
      }
      const wAmp = d.maxW / d0.maxW;
      const u1Amp = d.maxU1 / d0.maxU1;
      if (wAmp > peakWAmp) peakWAmp = wAmp;
      if (u1Amp > peakU1Amp) peakU1Amp = u1Amp;
      traj.push({
        step, t: Number(t.toFixed(6)),
        wAmp: Number(wAmp.toFixed(2)),
        u1Amp: Number(u1Amp.toFixed(2)),
        bkmCommRatio: Number((d.maxWComm / Math.max(1e-9, d.maxW)).toFixed(4)),
        u1PeakR: Number(d.u1PeakR.toFixed(4)),
        u1PeakZ: Number(d.u1PeakZ.toFixed(4)),
        u1PeakUr: Number(d.u1PeakUr.toFixed(2)),
        u1PeakStretch: Number(d.u1PeakStretch.toFixed(1)),
        peakR: Number(d.peakR.toFixed(4)),
        peakZ: Number(d.peakZ.toFixed(4)),
        peakCh1: Number(d.peakD.fracStretch.toFixed(4)),
        peakCh3: Number(d.peakD.fracComm.toFixed(4))
      });
    }
  }

  return {
    label, nu,
    elapsedMs: Math.round(performance.now() - t0),
    initialMaxW: Number(d0.maxW.toFixed(1)),
    initialMaxU1: Number(d0.maxU1.toFixed(1)),
    peakWAmp: Number(peakWAmp.toFixed(2)),
    peakU1Amp: Number(peakU1Amp.toFixed(2)),
    traj
  };
}

console.log(JSON.stringify({
  experiment: "ATTACK C: Hou (2022) Even-in-z Swirl + Two-Scale Hyperbolic Saddle vs Commutator-Weighted BKM Criterion",
  runs: [
    // 1. Pure Hou even-z off-axis ring (zero initial w_1, pure self-driven d_z(u_1^2) < 0!)
    runHouEvenZSaddle({ nu: 5e-6, ampU1: 280, r0: 0.14, rWidth: 0.055, zWidth: 0.08, ampOuterW1: 0, label: "HOU_EVEN_Z_PURE_SELF_DRIVEN_RING" }),
    // 2. Two-scale Hou saddle: inner even-z swirl ring + outer positive w_1 collar driving strong inward pinch + stretching!
    runHouEvenZSaddle({ nu: 5e-6, ampU1: 180, r0: 0.08, rWidth: 0.04, zWidth: 0.07, ampOuterW1: 35000, label: "HOU_TWO_SCALE_INNER_RING_OUTER_COLLAR" })
  ]
}, null, 2));
