/**
 * EXPERIMENT 4: HIGH-RES 3D AXISYMMETRIC SWIRL TORNADO PINCH (HOU 2022-2023 GEOMETRY)
 * ===================================================================================
 * Solves the exact singularity-free 3D Axisymmetric Incompressible Navier-Stokes
 * equations with swirl (Hou-Luo / Hou 2022 variables: u1 = u^theta/r, w1 = omega^theta/r,
 * psi1 = psi/r) on (r, z) in [0, 1] x [0, 0.5] (using exact odd-in-z symmetry):
 *   d_t u1 + u^r d_r u1 + u^z d_z u1 = 2 u1 d_z psi1 + nu * L_5 u1
 *   d_t w1 + u^r d_r w1 + u^z d_z w1 = d_z (u1^2)    + nu * L_5 w1
 *   -L_5 psi1 = w1,   L_5 = d_r^2 + (3/r) d_r + d_z^2
 *   u^r = -r d_z psi1,   u^z = 2 psi1 + r d_r psi1
 * Reconstructs the EXACT 3x3 cylindrical velocity gradient A = grad u at EVERY (r, z)
 * grid point and compares the 3-Channel Commutator-Depletion split:
 *   - ON the r = 0 axis (where axisymmetry forces [S, Omega] === 0!)
 *   - AT the peak-vorticity r > 0 swirl-shearing collar!
 * Author: macxman
 */

import { decompose3Channel } from "./core/fft3dNavierStokes.mjs";

export function runExp4() {
  const t0 = performance.now();
  const Nr = 40; // r in [0, 1], dr = 1/Nr
  const Nz = 40; // z in [0, 0.5] (odd symmetry at z=0 and z=0.5), dz = 0.5/Nz
  const dr = 1 / Nr;
  const dz = 0.5 / Nz;
  const nu = 1e-4; // high-Re swirl pinch!

  const idx = (i, j) => i * (Nz + 1) + j;
  const size = (Nr + 1) * (Nz + 1);

  // Fields: u1 (odd in z -> 0 at j=0, Nz; even in r -> d_r u1 = 0 at i=0; 0 at i=Nr)
  //         w1 (odd in z -> 0 at j=0, Nz; even in r -> d_r w1 = 0 at i=0; 0 at i=Nr)
  //       psi1 (odd in z -> 0 at j=0, Nz; even in r -> d_r psi1 = 0 at i=0; 0 at i=Nr)
  let u1 = new Float64Array(size);
  let w1 = new Float64Array(size);
  const psi1 = new Float64Array(size);

  // Hou (2022) interior colliding-tornado initial swirl (concentrated near r=0, odd in z!)
  const ampSwirl = 12.0;
  for (let i = 0; i <= Nr; i++) {
    const r = i * dr;
    const radEnv = Math.exp(-10 * r * r) * (1 - r * r) * (1 - r * r);
    for (let j = 0; j <= Nz; j++) {
      const z = j * dz;
      // u1 > 0 for z in (0, 0.5), odd across z = 0 -> d_z(u1^2) > 0 near z = 0+ -> drives inward radial jet u^r < 0 at z = 0!
      u1[idx(i, j)] = ampSwirl * Math.sin(2 * Math.PI * z) * radEnv;
      w1[idx(i, j)] = 0;
    }
  }

  // Exact SOR solver for -L_5 psi1 = w1, where L_5 f = f_rr + (3/r) f_r + f_zz
  // At r = 0 (by L'Hopital for even f): f_rr + (3/r) f_r = 4 f_rr = 8 (f(dr) - f(0)) / dr^2!
  function solvePsi(wField) {
    const invDr2 = 1 / (dr * dr);
    const invDz2 = 1 / (dz * dz);
    const omegaSOR = 1.65;
    for (let iter = 0; iter < 180; iter++) {
      // i = 0 (axis r = 0, even symmetry)
      const diag0 = 8 * invDr2 + 2 * invDz2;
      for (let j = 1; j < Nz; j++) {
        const rhs = wField[idx(0, j)] + 8 * invDr2 * psi1[idx(1, j)] + invDz2 * (psi1[idx(0, j + 1)] + psi1[idx(0, j - 1)]);
        psi1[idx(0, j)] = (1 - omegaSOR) * psi1[idx(0, j)] + omegaSOR * (rhs / diag0);
      }
      // Interior i = 1..Nr-1
      const diagI = 2 * invDr2 + 2 * invDz2;
      for (let i = 1; i < Nr; i++) {
        const r = i * dr;
        const cPlus = invDr2 + 1.5 / (r * dr);
        const cMinus = invDr2 - 1.5 / (r * dr);
        for (let j = 1; j < Nz; j++) {
          const rhs =
            wField[idx(i, j)] +
            cPlus * psi1[idx(i + 1, j)] +
            cMinus * psi1[idx(i - 1, j)] +
            invDz2 * (psi1[idx(i, j + 1)] + psi1[idx(i, j - 1)]);
          psi1[idx(i, j)] = (1 - omegaSOR) * psi1[idx(i, j)] + omegaSOR * (rhs / diagI);
        }
      }
    }
  }

  function computeRHS(uF, wF) {
    solvePsi(wF);
    const du = new Float64Array(size);
    const dw = new Float64Array(size);
    const invDr2 = 1 / (dr * dr);
    const invDz2 = 1 / (dz * dz);

    for (let i = 0; i < Nr; i++) {
      const r = i * dr;
      for (let j = 1; j < Nz; j++) {
        const p_ij = psi1[idx(i, j)];
        const dPsiDz = (psi1[idx(i, j + 1)] - psi1[idx(i, j - 1)]) / (2 * dz);
        const dPsiDr = i === 0 ? 0 : (psi1[idx(i + 1, j)] - psi1[idx(i - 1, j)]) / (2 * dr);

        const ur = -r * dPsiDz;
        const uz = 2 * p_ij + r * dPsiDr;

        // First-order upwind advection for stability + central viscous L_5
        let duDr, dwDr;
        if (i === 0) {
          duDr = 0; dwDr = 0;
        } else if (ur >= 0) {
          duDr = (uF[idx(i, j)] - uF[idx(i - 1, j)]) / dr;
          dwDr = (wF[idx(i, j)] - wF[idx(i - 1, j)]) / dr;
        } else {
          duDr = (uF[idx(i + 1, j)] - uF[idx(i, j)]) / dr;
          dwDr = (wF[idx(i + 1, j)] - wF[idx(i, j)]) / dr;
        }
        let duDz, dwDz;
        if (uz >= 0) {
          duDz = (uF[idx(i, j)] - uF[idx(i, j - 1)]) / dz;
          dwDz = (wF[idx(i, j)] - wF[idx(i, j - 1)]) / dz;
        } else {
          duDz = (uF[idx(i, j + 1)] - uF[idx(i, j)]) / dz;
          dwDz = (wF[idx(i, j + 1)] - wF[idx(i, j)]) / dz;
        }

        // Viscous L_5 operator
        let lapU, lapW;
        if (i === 0) {
          lapU = 8 * (uF[idx(1, j)] - uF[idx(0, j)]) * invDr2 + (uF[idx(0, j + 1)] - 2 * uF[idx(0, j)] + uF[idx(0, j - 1)]) * invDz2;
          lapW = 8 * (wF[idx(1, j)] - wF[idx(0, j)]) * invDr2 + (wF[idx(0, j + 1)] - 2 * wF[idx(0, j)] + wF[idx(0, j - 1)]) * invDz2;
        } else {
          const uRR = (uF[idx(i + 1, j)] - 2 * uF[idx(i, j)] + uF[idx(i - 1, j)]) * invDr2;
          const uR = (uF[idx(i + 1, j)] - uF[idx(i - 1, j)]) / (2 * dr);
          const uZZ = (uF[idx(i, j + 1)] - 2 * uF[idx(i, j)] + uF[idx(i, j - 1)]) * invDz2;
          lapU = uRR + (3 / r) * uR + uZZ;

          const wRR = (wF[idx(i + 1, j)] - 2 * wF[idx(i, j)] + wF[idx(i - 1, j)]) * invDr2;
          const wR = (wF[idx(i + 1, j)] - wF[idx(i - 1, j)]) / (2 * dr);
          const wZZ = (wF[idx(i, j + 1)] - 2 * wF[idx(i, j)] + wF[idx(i, j - 1)]) * invDz2;
          lapW = wRR + (3 / r) * wR + wZZ;
        }

        const dU1SqDz = (uF[idx(i, j + 1)] ** 2 - uF[idx(i, j - 1)] ** 2) / (2 * dz);

        du[idx(i, j)] = -ur * duDr - uz * duDz + 2 * uF[idx(i, j)] * dPsiDz + nu * lapU;
        dw[idx(i, j)] = -ur * dwDr - uz * dwDz + dU1SqDz + nu * lapW;
      }
    }
    return { du, dw };
  }

  /**
   * Reconstruct EXACT 3x3 cylindrical velocity gradient A = grad u in local orthonormal (e_r, e_theta, e_z) frame:
   *   A = [ d_r u^r,       -u^theta / r,     d_z u^r      ]
   *       [ d_r u^theta,    u^r / r,         d_z u^theta  ]
   *       [ d_r u^z,        0,               d_z u^z      ]
   * Note: Tr(A) = d_r u^r + u^r/r + d_z u^z === 0 identically!
   */
  function diagnoseAxisymmetric3Channels() {
    solvePsi(w1);
    let maxW = 0, peakR = 0, peakZ = 0, peakD = null;
    let axisMaxW = 0, axisPeakD = null;
    let maxDiv = 0, maxIdErr = 0;

    // Precompute u^r, u^theta, u^z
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
        const dPsiDr = i === 0 ? 0 : i === Nr ? (0 - psi1[idx(Nr - 1, j)]) / dr : (psi1[idx(i + 1, j)] - psi1[idx(i - 1, j)]) / (2 * dr);
        urF[idx(i, j)] = -r * dPsiDz;
        utF[idx(i, j)] = r * u1[idx(i, j)];
        uzF[idx(i, j)] = 2 * psi1[idx(i, j)] + r * dPsiDr;
      }
    }

    const A = new Float64Array(9);
    for (let i = 0; i < Nr; i++) {
      const r = i * dr;
      for (let j = 1; j < Nz; j++) {
        if (i === 0) {
          // Exact L'Hopital cylindrical gradient on the r = 0 symmetry axis!
          const dPsiDz = (psi1[idx(0, j + 1)] - psi1[idx(0, j - 1)]) / (2 * dz);
          const dUrDr = -dPsiDz;
          const u1Val = u1[idx(0, j)];
          const dUzDz = 2 * dPsiDz;
          // At r = 0: A = [[-dPsiDz, -u1, 0], [u1, -dPsiDz, 0], [0, 0, 2*dPsiDz]]
          A[0] = dUrDr; A[1] = -u1Val; A[2] = 0;
          A[3] = u1Val; A[4] = dUrDr;  A[5] = 0;
          A[6] = 0;     A[7] = 0;      A[8] = dUzDz;
        } else {
          const dUrDr = (urF[idx(i + 1, j)] - urF[idx(i - 1, j)]) / (2 * dr);
          const dUrDz = (urF[idx(i, j + 1)] - urF[idx(i, j - 1)]) / (2 * dz);
          const dUtDr = (utF[idx(i + 1, j)] - utF[idx(i - 1, j)]) / (2 * dr);
          const dUtDz = (utF[idx(i, j + 1)] - utF[idx(i, j - 1)]) / (2 * dz);
          const dUzDr = (uzF[idx(i + 1, j)] - uzF[idx(i - 1, j)]) / (2 * dr);
          const dUzDz = (uzF[idx(i, j + 1)] - uzF[idx(i, j - 1)]) / (2 * dz);
          const urOverR = urF[idx(i, j)] / r;
          const utOverR = u1[idx(i, j)];

          const div = dUrDr + urOverR + dUzDz;
          if (Math.abs(div) > maxDiv) maxDiv = Math.abs(div);
          // Subtract tiny FD truncation trace so 3-channel identity audits exact incompressible part
          const tr3 = div / 3;
          A[0] = dUrDr - tr3; A[1] = -utOverR;     A[2] = dUrDz;
          A[3] = dUtDr;       A[4] = urOverR - tr3; A[5] = dUtDz;
          A[6] = dUzDr;       A[7] = 0;             A[8] = dUzDz - tr3;
        }
        const d = decompose3Channel(A);
        if (d.identityRelErr > maxIdErr) maxIdErr = d.identityRelErr;
        if (i === 0 && d.wNorm > axisMaxW) {
          axisMaxW = d.wNorm;
          axisPeakD = d;
        }
        if (d.wNorm > maxW) {
          maxW = d.wNorm;
          peakR = r;
          peakZ = j * dz;
          peakD = d;
        }
      }
    }

    return {
      maxW,
      peakR,
      peakZ,
      axisMaxW,
      maxDiv,
      maxIdErr,
      axisFractions: axisPeakD
        ? { ch1: axisPeakD.fracStretch, ch2: axisPeakD.fracTilt, ch3: axisPeakD.fracComm, stretchRate: axisPeakD.stretchRate }
        : null,
      globalPeakFractions: peakD
        ? { ch1: peakD.fracStretch, ch2: peakD.fracTilt, ch3: peakD.fracComm, stretchRate: peakD.stretchRate }
        : null
    };
  }

  const d0 = diagnoseAxisymmetric3Channels();
  const trajectory = [];
  let t = 0;
  let bkmIntegral = 0;
  const dt = 0.0012;
  const totalSteps = 140;

  for (let s = 1; s <= totalSteps; s++) {
    // RK2 (midpoint) time step for clean speed & stability
    const r1 = computeRHS(u1, w1);
    const uMid = u1.map((v, k) => v + 0.5 * dt * r1.du[k]);
    const wMid = w1.map((v, k) => v + 0.5 * dt * r1.dw[k]);
    const r2 = computeRHS(uMid, wMid);
    for (let k = 0; k < size; k++) {
      u1[k] += dt * r2.du[k];
      w1[k] += dt * r2.dw[k];
    }
    t += dt;

    if (s % 20 === 0 || s === totalSteps) {
      const d = diagnoseAxisymmetric3Channels();
      bkmIntegral += d.maxW * (20 * dt);
      trajectory.push({
        t: Number(t.toFixed(4)),
        maxW: Number(d.maxW.toFixed(2)),
        wAmp: Number((d.maxW / d0.maxW).toFixed(2)),
        axisW: Number(d.axisMaxW.toFixed(2)),
        axisAmp: Number((d.axisMaxW / d0.axisMaxW).toFixed(2)),
        peakR: Number(d.peakR.toFixed(3)),
        peakZ: Number(d.peakZ.toFixed(3)),
        axisCh1Stretch: Number(d.axisFractions.ch1.toFixed(4)),
        axisCh3Comm: Number(d.axisFractions.ch3.toFixed(4)),
        globalPeakCh1Stretch: Number(d.globalPeakFractions.ch1.toFixed(4)),
        globalPeakCh2Tilt: Number(d.globalPeakFractions.ch2.toFixed(4)),
        globalPeakCh3Comm: Number(d.globalPeakFractions.ch3.toFixed(4))
      });
    }
  }

  return {
    experiment: "4. High-Res 3D Axisymmetric Swirl Tornado Pinch (Hou 2022-2023 Geometry, 40x40)",
    elapsedMs: Math.round(performance.now() - t0),
    initialMaxW: Number(d0.maxW.toFixed(2)),
    initialAxisW: Number(d0.axisMaxW.toFixed(2)),
    bkmIntegralApprox: Number(bkmIntegral.toFixed(3)),
    trajectory
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  console.log(JSON.stringify(runExp4(), null, 2));
}
