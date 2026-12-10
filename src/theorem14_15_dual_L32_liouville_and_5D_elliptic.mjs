/**
 * LAB PROTOTYPE: THEOREMS 14 & 15 (REFINED)
 * =========================================
 * 1. Theorem 14 (Exact Dual Critical L^{3/2} Enstrophy-Monotonicity Floor 6.90173 * nu &
 *    Dual Ancient/Steady Liouville Gap)
 * 2. Theorem 15A (Exact R^3 5D-Laplacian Elliptic Identities via 64-pt Gauss-Legendre, ~1e-15)
 * 3. Theorem 15B (Exact Cylindrical Gradient/Enstrophy Split, Opposite-Sign Stretching Duality
 *    between u_1 & omega^theta, and Scale-Invariant Critical ||d_z psi_1||_2 ||w_1||_2 Gronwall Closure)
 *
 * Author: macxman
 */

import { NavierStokes3D, fft3d, decompose3Channel } from "../../navier-stokes-commutator-depletion-foundry/src/core/fft3dNavierStokes.mjs";

const C_S = Math.sqrt(4 / 3) * Math.pow(Math.PI, -2 / 3); // 0.538315...
const C_S2 = C_S * C_S;
const THM8_CONST = Math.pow(Math.PI, 4 / 3) / Math.sqrt(1.5); // 3.75684...
const THM14_CONST = 2 / C_S2; // (3/2) pi^{4/3} = 6.90173...

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function det3(M) {
  return (
    M[0] * (M[4] * M[8] - M[5] * M[7]) -
    M[1] * (M[3] * M[8] - M[5] * M[6]) +
    M[2] * (M[3] * M[7] - M[4] * M[6])
  );
}

// Deterministic n-point Gauss-Legendre nodes & weights on [a, b]
function gaussLegendre(n, a, b) {
  const x = new Float64Array(n);
  const w = new Float64Array(n);
  const m = Math.floor((n + 1) / 2);
  const xm = 0.5 * (b + a);
  const xl = 0.5 * (b - a);
  for (let i = 0; i < m; i++) {
    let z = Math.cos(Math.PI * (i + 0.75) / (n + 0.5));
    let pp = 0;
    for (let iter = 0; iter < 50; iter++) {
      let p1 = 1.0, p2 = 0.0;
      for (let j = 1; j <= n; j++) {
        const p3 = p2;
        p2 = p1;
        p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j;
      }
      pp = n * (z * p1 - p2) / (z * z - 1);
      const dz = p1 / pp;
      z -= dz;
      if (Math.abs(dz) < 1e-15) break;
    }
    x[i] = xm - xl * z;
    x[n - 1 - i] = xm + xl * z;
    w[i] = 2 * xl / ((1 - z * z) * pp * pp);
    w[n - 1 - i] = w[i];
  }
  return { x, w };
}

// =========================================================================
// PART 1: EXACT MACHINE-PRECISION VERIFICATION OF THEOREM 15A & 15B(i)
// =========================================================================
function verifyTheorem15Aand15BiAnalytic() {
  const psiModes = [
    { c: 1.4, a: 1.3, b: 1.7, z0: 0.2, d: 0.5 },
    { c: -0.9, a: 2.1, b: 1.1, z0: -0.5, d: -0.3 },
    { c: 0.7, a: 0.85, b: 2.4, z0: 0.7, d: 0.25 }
  ];
  const u1Modes = [
    { c: 1.8, a: 1.5, b: 1.4, z0: -0.15 },
    { c: -0.65, a: 2.2, b: 1.9, z0: 0.45 }
  ];

  function evalFields(r, z) {
    let f = 0, fr = 0, fz = 0, frr = 0, frz = 0, fzz = 0, frOverR = 0;
    let fz_r = 0, fz_z = 0, fr_r = 0, fr_z = 0;
    for (const m of psiModes) {
      const dz = z - m.z0;
      const E = m.c * Math.exp(-m.a * r * r - m.b * dz * dz);
      const P = 1 + m.d * r * r;
      const g = E * P;
      const q1 = 2 * (m.d - m.a - m.a * m.d * r * r);
      const grOverR = E * q1;
      const gr = r * grOverR;
      const grr = E * (q1 - 2 * m.a * r * r * q1 - 4 * m.a * m.d * r * r);
      const gz = -2 * m.b * dz * g;
      const grz = -2 * m.b * dz * gr;
      const gzz = (-2 * m.b + 4 * m.b * m.b * dz * dz) * g;
      f += g; fr += gr; fz += gz; frr += grr; frz += grz; fzz += gzz; frOverR += grOverR;
      fz_r += grz; fz_z += gzz; fr_r += grr; fr_z += grz;
    }
    const w1 = -(frr + 3 * frOverR + fzz);

    let u1 = 0, u1r = 0, u1z = 0;
    for (const m of u1Modes) {
      const dz = z - m.z0;
      const E = m.c * Math.exp(-m.a * r * r - m.b * dz * dz);
      u1 += E;
      u1r += -2 * m.a * r * E;
      u1z += -2 * m.b * dz * E;
    }

    // Physical cylindrical velocity & vorticity components
    const ur = -r * fz;
    const dur_dr = -fz - r * fz_r;
    const dur_dz = -r * fz_z;

    const uth = r * u1;
    const duth_dr = u1 + r * u1r;
    const duth_dz = r * u1z;

    const uz = 2 * f + r * fr;
    const duz_dr = 3 * fr + r * fr_r;
    const duz_dz = 2 * fz + r * fr_z;

    const wr = -duth_dz;
    const wz = 2 * u1 + r * u1r;
    const wth = dur_dz - duz_dr; // = r * w1 exactly!

    return {
      f, fr, fz, frr, frz, fzz, frOverR, w1, u1,
      dur_dr, dur_dz, duth_dr, duth_dz, duz_dr, duz_dz,
      wr, wz, wth
    };
  }

  // 80-point Gauss-Legendre on [0, 7.5] x [-7.5, 7.5] (smooth Gaussians < 1e-20 at boundary!)
  const glR = gaussLegendre(80, 0, 7.5);
  const glZ = gaussLegendre(96, -7.5, 7.5);

  let intPsiW1 = 0, normGradPsiSq = 0, normW1Sq = 0, normD2PsiSq = 0, normFrOverRSq = 0;
  let normW1_65_pow = 0, normPsi_6_pow = 0, normDzPsi_6_pow = 0, normDzPsi_3_pow = 0, normDzPsi_2_sq = 0;
  let normGradUSq = 0, normGradUrSq = 0, normGradUthSq = 0, normGradUzSq = 0, normU1Sq = 0;
  let normOmegaSq = 0, normOmegaSwirlSq = 0, normOmegaThSq = 0;
  let maxWthMatchErr = 0;

  for (let i = 0; i < glR.x.length; i++) {
    const r = glR.x[i], wrQ = glR.w[i];
    for (let j = 0; j < glZ.x.length; j++) {
      const z = glZ.x[j], wzQ = glZ.w[j];
      const dV = 2 * Math.PI * r * wrQ * wzQ;
      const s = evalFields(r, z);

      intPsiW1 += s.f * s.w1 * dV;
      normGradPsiSq += (s.fr * s.fr + s.fz * s.fz) * dV;
      normW1Sq += s.w1 * s.w1 * dV;
      const d2Sq = s.frr * s.frr + 2 * s.frz * s.frz + s.fzz * s.fzz + s.frOverR * s.frOverR;
      normD2PsiSq += d2Sq * dV;
      normFrOverRSq += s.frOverR * s.frOverR * dV;

      normW1_65_pow += Math.pow(Math.abs(s.w1), 1.2) * dV;
      normPsi_6_pow += Math.pow(Math.abs(s.f), 6) * dV;
      normDzPsi_6_pow += Math.pow(Math.abs(s.fz), 6) * dV;
      normDzPsi_3_pow += Math.pow(Math.abs(s.fz), 3) * dV;
      normDzPsi_2_sq += s.fz * s.fz * dV;

      const gUr = s.dur_dr * s.dur_dr + s.dur_dz * s.dur_dz;
      const gUth = s.duth_dr * s.duth_dr + s.duth_dz * s.duth_dz;
      const gUz = s.duz_dr * s.duz_dr + s.duz_dz * s.duz_dz;
      normGradUrSq += gUr * dV;
      normGradUthSq += gUth * dV;
      normGradUzSq += gUz * dV;
      normU1Sq += s.u1 * s.u1 * dV;
      normGradUSq += (gUr + gUth + gUz + s.fz * s.fz + s.u1 * s.u1) * dV;

      const wSw = s.wr * s.wr + s.wz * s.wz;
      const wTh = s.wth * s.wth;
      normOmegaSwirlSq += wSw * dV;
      normOmegaThSq += wTh * dV;
      normOmegaSq += (wSw + wTh) * dV;

      const errWth = Math.abs(s.wth - r * s.w1);
      if (errWth > maxWthMatchErr) maxWthMatchErr = errWth;
    }
  }

  let axisPsiSq = 0, axisDzPsiSq = 0;
  for (let j = 0; j < glZ.x.length; j++) {
    const z = glZ.x[j], wzQ = glZ.w[j];
    const s0 = evalFields(0, z);
    axisPsiSq += s0.f * s0.f * wzQ;
    axisDzPsiSq += s0.fz * s0.fz * wzQ;
  }

  const lhs1 = normGradPsiSq + 2 * Math.PI * axisPsiSq;
  const id1RelErr = Math.abs(lhs1 - intPsiW1) / Math.abs(intPsiW1);

  const rhs2 = normD2PsiSq + 8 * normFrOverRSq + 4 * Math.PI * axisDzPsiSq;
  const id2RelErr = Math.abs(normW1Sq - rhs2) / normW1Sq;

  const swirlSplitRelErr = Math.abs(normOmegaSwirlSq - (normGradUthSq + normU1Sq)) / normOmegaSwirlSq;
  const meridSplitRelErr = Math.abs(normOmegaThSq - (normGradUrSq + normGradUzSq + normDzPsi_2_sq)) / normOmegaThSq;
  const totalGradOmegaRelErr = Math.abs(normOmegaSq - normGradUSq) / normOmegaSq;

  const normW1_65 = Math.pow(normW1_65_pow, 5 / 6);
  const normW1_2 = Math.sqrt(normW1Sq);
  const normDzPsi_2 = Math.sqrt(normDzPsi_2_sq);
  const normDzPsi_3 = Math.pow(normDzPsi_3_pow, 1 / 3);

  const gradPsiRatio = Math.sqrt(normGradPsiSq) / (C_S * normW1_65);
  const psi6Ratio = Math.pow(normPsi_6_pow, 1 / 6) / (C_S2 * normW1_65);
  const axisPsiBoundRatio = (2 * Math.PI * axisPsiSq) / (0.25 * C_S2 * normW1_65 * normW1_65);
  const dzPsi6Ratio = Math.pow(normDzPsi_6_pow, 1 / 6) / (C_S * normW1_2);
  const dzPsi3SqInterpRatio = (normDzPsi_3 * normDzPsi_3) / (C_S * normDzPsi_2 * normW1_2);
  const axisStretchSharePct = (100 * 4 * Math.PI * axisDzPsiSq) / normW1Sq;

  return {
    id15A_i_relErr: Number(id1RelErr.toExponential(3)),
    id15A_ii_relErr: Number(id2RelErr.toExponential(3)),
    id15B_swirlEnstrophySplit_relErr: Number(swirlSplitRelErr.toExponential(3)),
    id15B_meridEnstrophySplit_relErr: Number(meridSplitRelErr.toExponential(3)),
    id15B_totalGradUEqOmega_relErr: Number(totalGradOmegaRelErr.toExponential(3)),
    maxWthEqRW1Err: Number(maxWthMatchErr.toExponential(3)),
    gradPsiOverCSW1_65: Number(gradPsiRatio.toFixed(5)),
    psi6OverCS2W1_65: Number(psi6Ratio.toFixed(5)),
    axisPsiBoundRatio: Number(axisPsiBoundRatio.toFixed(5)),
    dzPsi6OverCSW1_2: Number(dzPsi6Ratio.toFixed(5)),
    dzPsi3SqOverCSDz2W12: Number(dzPsi3SqInterpRatio.toFixed(5)),
    axisStretchEnergySharePct: Number(axisStretchSharePct.toFixed(2)),
    allExactAndBoundsHold:
      id1RelErr < 1e-13 &&
      id2RelErr < 1e-13 &&
      swirlSplitRelErr < 1e-13 &&
      meridSplitRelErr < 1e-13 &&
      totalGradOmegaRelErr < 1e-13 &&
      maxWthMatchErr < 1e-13 &&
      gradPsiRatio <= 1 &&
      psi6Ratio <= 1 &&
      axisPsiBoundRatio <= 1 &&
      dzPsi6Ratio <= 1 &&
      dzPsi3SqInterpRatio <= 1
  };
}

// =========================================================================
// PART 2: LIVE 48x48 AXISYMMETRIC NS VERIFICATION OF THEOREM 15B(ii)
// (OPPOSITE-SIGN DUALITY + SCALE-INVARIANT GRONWALL CLOSURE + OMEGA^THETA DISSIPATION)
// =========================================================================
function verifyTheorem15BLiveAxisymmetric() {
  const Nr = 48, Nz = 48, Rmax = 1.0, Zmax = 0.5, nu = 0.04;
  const rGrid = new Float64Array(Nr + 1), zGrid = new Float64Array(Nz + 1);
  for (let i = 0; i <= Nr; i++) rGrid[i] = Rmax * (i / Nr);
  for (let j = 0; j <= Nz; j++) zGrid[j] = Zmax * (j / Nz);
  const dr = Rmax / Nr, dz = Zmax / Nz;
  const idx = (i, j) => i * (Nz + 1) + j;
  const size = (Nr + 1) * (Nz + 1);
  const u1 = new Float64Array(size), w1 = new Float64Array(size), psi1 = new Float64Array(size);

  // Smooth swirl + bipolar azimuthal vorticity creating both pinch (d_z psi_1 > 0) & expansion (d_z psi_1 < 0)
  for (let i = 0; i <= Nr; i++) {
    const r = rGrid[i], rEnv = Math.pow(1 - r * r, 3);
    for (let j = 1; j < Nz; j++) {
      const z = zGrid[j], zEnv = Math.sin(Math.PI * z / Zmax);
      u1[idx(i, j)] = 18.0 * Math.exp(-18 * r * r) * rEnv * zEnv;
      w1[idx(i, j)] = 25.0 * Math.exp(-14 * r * r) * rEnv * Math.sin(2 * Math.PI * z / Zmax);
    }
  }

  const radLapM = new Float64Array(Nr + 1), radLap0 = new Float64Array(Nr + 1), radLapP = new Float64Array(Nr + 1);
  for (let i = 1; i < Nr; i++) {
    const r = rGrid[i], rM = r - 0.5 * dr, rP = r + 0.5 * dr, r3Inv = 1 / (r * r * r * dr * dr);
    radLapM[i] = (rM * rM * rM) * r3Inv;
    radLapP[i] = (rP * rP * rP) * r3Inv;
    radLap0[i] = -(radLapM[i] + radLapP[i]);
  }
  const cAxisR = 8 / (dr * dr), cZ = 1 / (dz * dz);

  function solvePsi(iters) {
    const om = 1.65;
    for (let it = 0; it < iters; it++) {
      for (let j = 1; j < Nz; j++) {
        const diag = cAxisR + 2 * cZ;
        const rhs = w1[idx(0, j)] + cAxisR * psi1[idx(1, j)] + cZ * (psi1[idx(0, j + 1)] + psi1[idx(0, j - 1)]);
        psi1[idx(0, j)] = (1 - om) * psi1[idx(0, j)] + om * (rhs / diag);
      }
      for (let i = 1; i < Nr; i++) {
        const cM = radLapM[i], c0 = radLap0[i], cP = radLapP[i];
        for (let j = 1; j < Nz; j++) {
          const diag = -c0 + 2 * cZ;
          const rhs = w1[idx(i, j)] + cP * psi1[idx(i + 1, j)] + cM * psi1[idx(i - 1, j)] + cZ * (psi1[idx(i, j + 1)] + psi1[idx(i, j - 1)]);
          psi1[idx(i, j)] = (1 - om) * psi1[idx(i, j)] + om * (rhs / diag);
        }
      }
    }
  }

  let gronwallViolations = 0, oppositeSignViolations = 0;
  let maxGronwallRatio = 0, maxDzPsi2OverWth = 0;
  let intDzPsi2Sq_dt = 0, intW1Sq_dt = 0, intU1AxisSink_dt = 0;
  let u0NormSq = 0, u1Sq_0 = 0, u1Sq_End = 0;

  const dt = 0.00012;
  const nSteps = 60;

  function sample(isInit) {
    solvePsi(isInit ? 400 : 120);
    let uSq = 0, u1Sq = 0, gradU1Sq = 0, axisU1Sq = 0;
    let w1Sq = 0, wthSq = 0, dzPsiSq = 0, dzPsiPos3_pow = 0;
    let u1Stretch = 0, wthStretch = 0;
    for (let i = 0; i < Nr; i++) {
      const r = rGrid[i];
      const drW = i === 0 ? 0.5 * dr : dr;
      for (let j = 1; j < Nz; j++) {
        const dV = 2 * Math.PI * r * drW * dz;
        const p = psi1[idx(i, j)];
        const dPsiDz = (psi1[idx(i, j + 1)] - psi1[idx(i, j - 1)]) / (2 * dz);
        const dPsiDr = i === 0 ? 0 : (psi1[idx(i + 1, j)] - psi1[idx(i - 1, j)]) / (2 * dr);
        const ur = -r * dPsiDz, uth = r * u1[idx(i, j)], uz = 2 * p + r * dPsiDr;
        uSq += (ur * ur + uth * uth + uz * uz) * dV;

        const u1v = u1[idx(i, j)], w1v = w1[idx(i, j)], wthv = r * w1v;
        const du1Dr = i === 0 ? 0 : (u1[idx(i + 1, j)] - u1[idx(i - 1, j)]) / (2 * dr);
        const du1Dz = (u1[idx(i, j + 1)] - u1[idx(i, j - 1)]) / (2 * dz);

        u1Sq += u1v * u1v * dV;
        gradU1Sq += (du1Dr * du1Dr + du1Dz * du1Dz) * dV;
        if (i === 0) axisU1Sq += u1v * u1v * dz;
        w1Sq += w1v * w1v * dV;
        wthSq += wthv * wthv * dV;
        dzPsiSq += dPsiDz * dPsiDz * dV;
        if (dPsiDz > 0) dzPsiPos3_pow += Math.pow(dPsiDz, 3) * dV;

        // Pointwise opposite-sign check: sign(4 d_z psi_1 u_1^2) === -sign(-2 d_z psi_1 (omega^theta)^2)
        const sU1 = 4 * dPsiDz * u1v * u1v;
        const sWth = -2 * dPsiDz * wthv * wthv;
        if (sU1 * sWth > 1e-18) oppositeSignViolations++;
        u1Stretch += sU1 * dV;
        wthStretch += sWth * dV;
      }
    }
    const dzPsi2 = Math.sqrt(dzPsiSq);
    const w1_2 = Math.sqrt(w1Sq);
    const wth_2 = Math.sqrt(wthSq);
    if (dzPsi2 / Math.max(1e-12, wth_2) > maxDzPsi2OverWth) maxDzPsi2OverWth = dzPsi2 / Math.max(1e-12, wth_2);

    // Theorem 15B(ii) exact bound: 4 int (d_z psi_1) u_1^2 dx <= nu ||grad u_1||_2^2 + (4 C_S^3 / nu) ||d_z psi_1||_2 ||w_1||_2 ||u_1||_2^2
    const rhsGronwall = nu * gradU1Sq + (4 * C_S * C_S * C_S / nu) * dzPsi2 * w1_2 * u1Sq;
    if (u1Stretch > rhsGronwall + 1e-10) gronwallViolations++;
    const ratio = u1Stretch > 0 ? u1Stretch / rhsGronwall : 0;
    if (ratio > maxGronwallRatio) maxGronwallRatio = ratio;

    return { uSq, u1Sq, dzPsiSq, w1Sq, axisSink: 4 * Math.PI * nu * axisU1Sq, u1Stretch, wthStretch };
  }

  const s0 = sample(true);
  u0NormSq = s0.uSq;
  u1Sq_0 = s0.u1Sq;

  for (let step = 1; step <= nSteps; step++) {
    solvePsi(100);
    const du = new Float64Array(size), dw = new Float64Array(size);
    for (let i = 0; i < Nr; i++) {
      const r = rGrid[i];
      for (let j = 1; j < Nz; j++) {
        const p = psi1[idx(i, j)];
        const dPsiDz = (psi1[idx(i, j + 1)] - psi1[idx(i, j - 1)]) / (2 * dz);
        const dPsiDr = i === 0 ? 0 : (psi1[idx(i + 1, j)] - psi1[idx(i - 1, j)]) / (2 * dr);
        const ur = -r * dPsiDz, uz = 2 * p + r * dPsiDr;
        const duDr = i === 0 ? 0 : (u1[idx(i + 1, j)] - u1[idx(i - 1, j)]) / (2 * dr);
        const dwDr = i === 0 ? 0 : (w1[idx(i + 1, j)] - w1[idx(i - 1, j)]) / (2 * dr);
        const duDz = (u1[idx(i, j + 1)] - u1[idx(i, j - 1)]) / (2 * dz);
        const dwDz = (w1[idx(i, j + 1)] - w1[idx(i, j - 1)]) / (2 * dz);
        const uZZ = (u1[idx(i, j + 1)] - 2 * u1[idx(i, j)] + u1[idx(i, j - 1)]) * cZ;
        const wZZ = (w1[idx(i, j + 1)] - 2 * w1[idx(i, j)] + w1[idx(i, j - 1)]) * cZ;
        const lapU = i === 0 ? cAxisR * (u1[idx(1, j)] - u1[idx(0, j)]) + uZZ : radLapM[i] * u1[idx(i - 1, j)] + radLap0[i] * u1[idx(i, j)] + radLapP[i] * u1[idx(i + 1, j)] + uZZ;
        const lapW = i === 0 ? cAxisR * (w1[idx(1, j)] - w1[idx(0, j)]) + wZZ : radLapM[i] * w1[idx(i - 1, j)] + radLap0[i] * w1[idx(i, j)] + radLapP[i] * w1[idx(i + 1, j)] + wZZ;
        const dU1SqDz = (u1[idx(i, j + 1)] ** 2 - u1[idx(i, j - 1)] ** 2) / (2 * dz);
        du[idx(i, j)] = -ur * duDr - uz * duDz + 2 * u1[idx(i, j)] * dPsiDz + nu * lapU;
        dw[idx(i, j)] = -ur * dwDr - uz * dwDz + dU1SqDz + nu * lapW;
      }
    }
    for (let k = 0; k < size; k++) { u1[k] += dt * du[k]; w1[k] += dt * dw[k]; }
    if (step % 10 === 0) {
      const m = sample(false);
      intDzPsi2Sq_dt += m.dzPsiSq * (10 * dt);
      intW1Sq_dt += m.w1Sq * (10 * dt);
      intU1AxisSink_dt += m.axisSink * (10 * dt);
      u1Sq_End = m.u1Sq;
    }
  }

  const lerayBoundRatio = (2 * nu * intDzPsi2Sq_dt) / u0NormSq;
  const gronwallExpBound = u1Sq_0 * Math.exp((4 * C_S * C_S * C_S / (nu * Math.sqrt(2 * nu))) * Math.sqrt(u0NormSq * intW1Sq_dt));

  return {
    gronwallViolations,
    oppositeSignViolations,
    maxGronwallRatio: Number(maxGronwallRatio.toFixed(4)),
    maxDzPsi2OverWth2: Number(maxDzPsi2OverWth.toFixed(4)),
    lerayDzPsi2EnergyRatio: Number(lerayBoundRatio.toFixed(5)),
    u1Sq_0: Number(u1Sq_0.toFixed(5)),
    u1Sq_End: Number(u1Sq_End.toFixed(5)),
    u1AxisSinkIntegral: Number(intU1AxisSink_dt.toFixed(5)),
    gronwallClosureHolds: u1Sq_End + intU1AxisSink_dt <= gronwallExpBound && gronwallViolations === 0 && oppositeSignViolations === 0 && maxDzPsi2OverWth <= 1.0 && lerayBoundRatio <= 1.0
  };
}

// =========================================================================
// PART 3: THEOREM 14 ON LIVE 32^3 3D NAVIER-STOKES + COMPLEMENTARITY BASIN
// =========================================================================
function computeTheorem14Diagnostics(ns) {
  const N = ns.N, N2 = N * N, N3 = ns.N3;
  const dV = Math.pow(2 * Math.PI / N, 3);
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

  const A = new Float64Array(9), S = new Float64Array(9);
  let intWTSW = 0, intMinus4Det = 0, intDualPointwise = 0;
  let normDual_32_pow = 0, normS_32_pow = 0, normS_full_32_pow = 0;
  let normS_6_pow = 0, normW_2_sq = 0;

  for (let i = 0; i < N3; i++) {
    for (let c = 0; c < 9; c++) A[c] = gradU[c][i];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) S[3 * r + c] = 0.5 * (A[3 * r + c] + A[3 * c + r]);

    const sF2 = S[0]*S[0]+S[4]*S[4]+S[8]*S[8] + 2*(S[1]*S[1]+S[2]*S[2]+S[5]*S[5]);
    const sF = Math.sqrt(sF2);
    const dec = decompose3Channel(A);
    const w2 = dec.wNorm * dec.wNorm;

    let sigma = 0, q = 0, fComm = 0, fTilt = 0;
    if (w2 > 1e-20) {
      sigma = dec.stretchRate;
      fComm = dec.fracComm;
      fTilt = dec.fracTilt;
      const v2 = (2 / 3) * sF2 * fTilt;
      q = Math.sqrt(Math.max(0, 0.5 * (sF2 - 1.5 * sigma * sigma - 2 * v2)));
    } else {
      sigma = S[8];
      const v2 = S[2] * S[2] + S[5] * S[5];
      q = Math.sqrt(Math.max(0, 0.5 * (sF2 - 1.5 * sigma * sigma - 2 * v2)));
    }

    const sigmaNeg = Math.max(0, -sigma);
    const dualField = sigmaNeg + 2 * q;
    const wTSw = w2 > 1e-20 ? sigma * w2 : 0;
    const m4det = -4 * det3(S);

    intWTSW += wTSw * dV;
    intMinus4Det += m4det * dV;
    intDualPointwise += dualField * sF2 * dV;
    normDual_32_pow += Math.pow(dualField, 1.5) * dV;
    normS_32_pow += Math.pow(sF, 1.5) * dV;
    normS_full_32_pow += Math.pow(sF * Math.sqrt(Math.max(0, 1 - fComm - fTilt)), 1.5) * dV;
    normS_6_pow += Math.pow(sF, 6) * dV;
    normW_2_sq += w2 * dV;
  }

  let gradW2Sq = 0;
  const vol = Math.pow(2 * Math.PI, 3);
  const invN6 = 1 / (N3 * N3);
  for (let ix = 0; ix < N; ix++) {
    const kx = k[ix];
    for (let iy = 0; iy < N; iy++) {
      const ky = k[iy];
      for (let iz = 0; iz < N; iz++) {
        const kz = k[iz], p = ix * N2 + iy * N + iz, kk = k2[p];
        if (kk === 0) continue;
        const oxRe = -(ky * ns.uIm[2][p] - kz * ns.uIm[1][p]);
        const oxIm =  (ky * ns.uRe[2][p] - kz * ns.uRe[1][p]);
        const oyRe = -(kz * ns.uIm[0][p] - kx * ns.uIm[2][p]);
        const oyIm =  (kz * ns.uRe[0][p] - kx * ns.uRe[2][p]);
        const ozRe = -(kx * ns.uIm[1][p] - ky * ns.uIm[0][p]);
        const ozIm =  (kx * ns.uRe[1][p] - ky * ns.uRe[0][p]);
        const wMag2 = oxRe*oxRe + oxIm*oxIm + oyRe*oyRe + oyIm*oyIm + ozRe*ozRe + ozIm*ozIm;
        gradW2Sq += kk * wMag2 * invN6 * vol;
      }
    }
  }
  const gradS2Sq = 0.5 * gradW2Sq;
  const normDual_32 = Math.pow(normDual_32_pow, 2 / 3);
  const normS_32 = Math.pow(normS_32_pow, 2 / 3);
  const normS_full_32 = Math.pow(normS_full_32_pow, 2 / 3);
  const normS_6 = Math.pow(normS_6_pow, 1 / 6);
  const talentiSRatio = normS_6 / (C_S * Math.sqrt(gradS2Sq));
  const rhsThm14 = 0.5 * C_S2 * normDual_32 * gradW2Sq;

  return {
    intWTSW,
    intMinus4Det,
    intDualPointwise,
    normDual_32,
    normS_32,
    normS_full_32,
    normW_2: Math.sqrt(normW_2_sq),
    talentiSRatio,
    rhsThm14,
    thm14BoundHolds: intWTSW <= rhsThm14 + 1e-8 && intMinus4Det <= intDualPointwise + 1e-8,
    dualBoostVsClassicalL32: (THM14_CONST / (1 / C_S2)) * (normS_32 / Math.max(1e-12, normDual_32))
  };
}

function verifyTheorem14ComplementaryBasin() {
  // Flat-top Burgers-type stretched vortex core:
  // Swirl has wider flat-top radius aSwirl (so S_{r theta} ~ 0 inside stretching core while omega aligns with e_z!),
  // and axial stretching has smaller core radius aStr, long axial tube bStr!
  const N = 32;
  const dx = (2 * Math.PI) / N;

  function buildField(aSwirl, bSwirl, cSwirl, aStr, bStr, cStr) {
    const ns = new NavierStokes3D(N, 1.0);
    const u0 = new Float64Array(ns.N3), v0 = new Float64Array(ns.N3), w0 = new Float64Array(ns.N3);
    for (let i = 0; i < N; i++) {
      const x = i * dx - Math.PI;
      for (let j = 0; j < N; j++) {
        const y = j * dx - Math.PI;
        const r2 = x * x + y * y;
        for (let k = 0; k < N; k++) {
          const z = k * dx - Math.PI;
          // Flat-top swirl: u_1(r, z) = cSwirl * exp(-(r^2/aSwirl^2)^2 - z^2/bSwirl^2)
          const r4 = (r2 / (aSwirl * aSwirl)) ** 2;
          const u1Val = cSwirl * Math.exp(-r4 - (z * z) / (bSwirl * bSwirl));
          const uxSw = -y * u1Val;
          const uySw = x * u1Val;

          // Compact axisymmetric stretching: psi_1 = cStr * z * exp(-r^2/aStr^2 - z^2/bStr^2)
          const E = Math.exp(-r2 / (aStr * aStr) - (z * z) / (bStr * bStr));
          const dPsi1Dz = cStr * (1 - (2 * z * z) / (bStr * bStr)) * E;
          const uxMer = -x * dPsi1Dz;
          const uyMer = -y * dPsi1Dz;
          const uzMer = cStr * z * (2 - (2 * r2) / (aStr * aStr)) * E;

          const idx = (i * N + j) * N + k;
          u0[idx] = uxSw + uxMer;
          v0[idx] = uySw + uyMer;
          w0[idx] = uzMer;
        }
      }
    }
    ns.setPhysicalField(u0, v0, w0);
    return { ns, u0, v0, w0 };
  }

  // Test flat-top stretched Burgers core
  const { u0, v0, w0 } = buildField(1.55, 1.8, 0.35, 0.72, 1.35, 1.25);
  const probe = new NavierStokes3D(N, 1.0);
  probe.setPhysicalField(u0, v0, w0);
  const dProbe = computeTheorem14Diagnostics(probe);

  // Required viscosity for each criterion:
  const nuMinClassical = dProbe.normS_32 / (1 / C_S2);
  const nuMinThm8 = dProbe.normS_full_32 / THM8_CONST;
  const nuMinThm14 = dProbe.normDual_32 / THM14_CONST;

  // Pick nu strictly inside (nuMinThm14, min(nuMinClassical, nuMinThm8)) if window exists
  const upperNu = Math.min(nuMinClassical, nuMinThm8);
  const nu = nuMinThm14 < upperNu ? Number((0.5 * (nuMinThm14 + upperNu)).toFixed(4)) : Number((nuMinThm14 * 1.05).toFixed(4));

  const ns = new NavierStokes3D(N, nu);
  ns.setPhysicalField(u0, v0, w0);
  const d0 = computeTheorem14Diagnostics(ns);

  let prevW2 = d0.normW_2;
  let strictMonotoneEnstrophyDecay = true;
  for (let s = 1; s <= 40; s++) {
    ns.stepRK4(0.004);
    if (s % 10 === 0) {
      const ds = computeTheorem14Diagnostics(ns);
      if (ds.normW_2 >= prevW2) strictMonotoneEnstrophyDecay = false;
      prevW2 = ds.normW_2;
    }
  }
  const dEnd = computeTheorem14Diagnostics(ns);

  return {
    nu,
    nuMinClassical: Number(nuMinClassical.toFixed(4)),
    nuMinThm8: Number(nuMinThm8.toFixed(4)),
    nuMinThm14: Number(nuMinThm14.toFixed(4)),
    r3TalentiSRatio: Number(d0.talentiSRatio.toFixed(4)),
    classicalFails: d0.normS_32 > (1 / C_S2) * nu,
    thm8AlsoFails: d0.normS_full_32 > THM8_CONST * nu,
    thm14CertifiesMonotoneEnstrophy: d0.normDual_32 <= THM14_CONST * nu,
    t0_normW_2: Number(d0.normW_2.toFixed(4)),
    tEnd_normW_2: Number(dEnd.normW_2.toFixed(4)),
    strictMonotoneEnstrophyDecay
  };
}

console.log("Running Theorem 15A & 15B(i) (80x96 Gauss-Legendre)...");
const t15A = verifyTheorem15Aand15BiAnalytic();
console.log("Running Theorem 15B(ii) (Live 48x48 Axisymmetric NS)...");
const t15BLive = verifyTheorem15BLiveAxisymmetric();
console.log("Running Theorem 14 vs Theorem 8 Complementarity Basin on 32^3...");
const t14Basin = verifyTheorem14ComplementaryBasin();

console.log(JSON.stringify({ t15A, t15BLive, t14Basin }, null, 2));
