/**
 * EXPERIMENT 2: RESTRICTED EULER BLOWUP VS REAL 3D UNFORCED NAVIER-STOKES (16^3 FFT)
 * ==================================================================================
 * Compares the exact 3-Channel Commutator-Depletion split (Ch1 Stretch, Ch2 Tilt,
 * Ch3 [S, Omega] Commutator) between:
 *  1. Vieillefosse Restricted Euler ODE (drops anisotropic non-local Hess(p) -> finite-time blowup!)
 *  2. Real 3D Unforced Navier-Stokes (16^3 pseudo-spectral FFT, exact Leray projection):
 *     (a) Taylor-Green Vortex
 *     (b) Kida-Pelz High-Symmetry Vortex (classic blowup candidate)
 *     (c) Colliding Anti-Parallel Vortex Tubes
 * Measures live pressure-Hessian commutator pumping -2<[S,Omega],[Hess(p),Omega]>!
 * Author: macxman
 */

import { NavierStokes3D, decompose3Channel } from "./core/fft3dNavierStokes.mjs";

function runRestrictedEuler() {
  // dA/dt = -A^2 + (1/3) Tr(A^2) I
  const rhs = A => {
    const out = new Float64Array(9);
    let trA2 = 0;
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        let s = 0;
        for (let k = 0; k < 3; k++) s += A[i * 3 + k] * A[k * 3 + j];
        out[i * 3 + j] = -s;
        if (i === j) trA2 += s;
      }
    }
    const iso = trA2 / 3;
    out[0] += iso; out[4] += iso; out[8] += iso;
    return out;
  };

  // Generic initial velocity gradient with strong initial commutator (non-normal!)
  let A = new Float64Array([
    0.8, -1.2, 0.3,
    1.0, -0.3, -0.7,
    -0.2, 0.9, -0.5
  ]);
  const d0 = decompose3Channel(A);
  let t = 0;
  const snapshots = [];
  for (let step = 0; step < 5000; step++) {
    const d = decompose3Channel(A);
    if (step === 0 || d.wNorm / d0.wNorm > 5 && snapshots.length === 1 || d.wNorm / d0.wNorm > 50 && snapshots.length === 2 || d.wNorm / d0.wNorm > 500) {
      snapshots.push({
        t: Number(t.toFixed(4)),
        wAmp: Number((d.wNorm / d0.wNorm).toFixed(2)),
        fracStretch: Number(d.fracStretch.toFixed(4)),
        fracTilt: Number(d.fracTilt.toFixed(4)),
        fracComm: Number(d.fracComm.toFixed(4)),
        stretchRate: Number(d.stretchRate.toFixed(3))
      });
      if (d.wNorm / d0.wNorm > 500) break;
    }
    const normA = Math.sqrt(A.reduce((a, b) => a + b * b, 0));
    const dt = Math.min(0.005, 0.02 / Math.max(1, normA));
    const k1 = rhs(A);
    const A2 = A.map((v, i) => v + 0.5 * dt * k1[i]);
    const k2 = rhs(A2);
    const A3 = A.map((v, i) => v + 0.5 * dt * k2[i]);
    const k3 = rhs(A3);
    const A4 = A.map((v, i) => v + dt * k3[i]);
    const k4 = rhs(A4);
    A = A.map((v, i) => v + (dt / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]));
    t += dt;
  }
  return snapshots;
}

function initFlow(type, N) {
  const N3 = N * N * N, N2 = N * N;
  const ux = new Float64Array(N3);
  const uy = new Float64Array(N3);
  const uz = new Float64Array(N3);
  for (let ix = 0; ix < N; ix++) {
    const x = (2 * Math.PI * ix) / N;
    for (let iy = 0; iy < N; iy++) {
      const y = (2 * Math.PI * iy) / N;
      for (let iz = 0; iz < N; iz++) {
        const z = (2 * Math.PI * iz) / N;
        const idx = ix * N2 + iy * N + iz;
        if (type === "TAYLOR_GREEN") {
          ux[idx] = Math.sin(x) * Math.cos(y) * Math.cos(z);
          uy[idx] = -Math.cos(x) * Math.sin(y) * Math.cos(z);
          uz[idx] = 0;
        } else if (type === "KIDA_PELZ") {
          ux[idx] = Math.sin(x) * (Math.cos(3 * y) * Math.cos(z) - Math.cos(y) * Math.cos(3 * z));
          uy[idx] = Math.sin(y) * (Math.cos(3 * z) * Math.cos(x) - Math.cos(z) * Math.cos(3 * x));
          uz[idx] = Math.sin(z) * (Math.cos(3 * x) * Math.cos(y) - Math.cos(x) * Math.cos(3 * y));
        } else if (type === "ANTIPARALLEL_TUBES") {
          // Two perturbed counter-rotating vortex tubes along z approaching each other in (x, y)
          const yc1 = Math.PI + 0.85 + 0.35 * Math.cos(z);
          const yc2 = Math.PI - 0.85 - 0.35 * Math.cos(z);
          const xc = Math.PI;
          const wrap = d => {
            let v = d;
            while (v > Math.PI) v -= 2 * Math.PI;
            while (v < -Math.PI) v += 2 * Math.PI;
            return v;
          };
          const dx = wrap(x - xc);
          const dy1 = wrap(y - yc1);
          const dy2 = wrap(y - yc2);
          const r1_2 = dx * dx + dy1 * dy1;
          const r2_2 = dx * dx + dy2 * dy2;
          const sig2 = 0.36;
          const g1 = Math.exp(-r1_2 / sig2);
          const g2 = Math.exp(-r2_2 / sig2);
          // Circulation +1 around tube 1, -1 around tube 2
          ux[idx] = -dy1 * g1 + dy2 * g2;
          uy[idx] = dx * g1 - dx * g2;
          uz[idx] = 0.25 * Math.sin(z) * (g1 - g2);
        }
      }
    }
  }
  return { ux, uy, uz };
}

function run3DNSFlow(name, N, nu, dt, totalSteps) {
  const ns = new NavierStokes3D(N, nu);
  const { ux, uy, uz } = initFlow(name, N);
  ns.setPhysicalField(ux, uy, uz);

  const d0 = ns.diagnose3Channels();
  let peakW = d0.maxVorticity;
  let peakEnst = d0.enstrophy;
  let peakDiag = d0;
  let peakTime = 0;

  let sumCoreCh1 = 0, sumCoreCh2 = 0, sumCoreCh3 = 0, nDiag = 0;
  let positivePressurePumpSteps = 0;

  for (let s = 1; s <= totalSteps; s++) {
    ns.stepRK4(dt);
    if (s % 5 === 0 || s === totalSteps) {
      const d = ns.diagnose3Channels();
      nDiag++;
      sumCoreCh1 += d.top1PctCoreFractions.ch1Stretch;
      sumCoreCh2 += d.top1PctCoreFractions.ch2Tilt;
      sumCoreCh3 += d.top1PctCoreFractions.ch3Commutator;
      if (d.commutatorPumping.pressureHessianPump > 0) positivePressurePumpSteps++;
      if (d.maxVorticity > peakW) {
        peakW = d.maxVorticity;
        peakDiag = d;
        peakTime = s * dt;
      }
      if (d.enstrophy > peakEnst) peakEnst = d.enstrophy;
    }
  }

  return {
    flow: name,
    N,
    nu,
    tEnd: Number((totalSteps * dt).toFixed(2)),
    peakTime: Number(peakTime.toFixed(2)),
    vorticityAmplification: Number((peakW / d0.maxVorticity).toFixed(3)),
    enstrophyAmplification: Number((peakEnst / d0.enstrophy).toFixed(3)),
    energyRetainedPct: Number(((peakDiag.energy / d0.energy) * 100).toFixed(1)),
    maxDivUAtPeak: Number(peakDiag.maxDivU.toExponential(2)),
    max3ChannelIdentityErr: Number(peakDiag.maxIdentityErr.toExponential(2)),
    atPeakVorticityTop1PctCore: {
      ch1Stretch: Number(peakDiag.top1PctCoreFractions.ch1Stretch.toFixed(4)),
      ch2Tilt: Number(peakDiag.top1PctCoreFractions.ch2Tilt.toFixed(4)),
      ch3Commutator: Number(peakDiag.top1PctCoreFractions.ch3Commutator.toFixed(4))
    },
    atSingleHottestPeakPoint: {
      ch1Stretch: Number(peakDiag.peakPointFractions.ch1Stretch.toFixed(4)),
      ch2Tilt: Number(peakDiag.peakPointFractions.ch2Tilt.toFixed(4)),
      ch3Commutator: Number(peakDiag.peakPointFractions.ch3Commutator.toFixed(4))
    },
    timeAvgTop1PctCore: {
      ch1Stretch: Number((sumCoreCh1 / nDiag).toFixed(4)),
      ch2Tilt: Number((sumCoreCh2 / nDiag).toFixed(4)),
      ch3Commutator: Number((sumCoreCh3 / nDiag).toFixed(4))
    },
    pressureHessianPumpAtPeak: Number(peakDiag.commutatorPumping.pressureHessianPump.toExponential(2)),
    localRestrictedEulerPumpAtPeak: Number(peakDiag.commutatorPumping.localRestrictedEulerPump.toExponential(2)),
    positivePressurePumpFraction: Number((positivePressurePumpSteps / nDiag).toFixed(3))
  };
}

export function runExp2() {
  const t0 = performance.now();
  const re = runRestrictedEuler();
  const tg = run3DNSFlow("TAYLOR_GREEN", 16, 0.005, 0.04, 100);
  const kp = run3DNSFlow("KIDA_PELZ", 16, 0.008, 0.02, 70);
  const ap = run3DNSFlow("ANTIPARALLEL_TUBES", 16, 0.005, 0.04, 90);

  return {
    experiment: "2. Restricted Euler Blowup vs Real 3D Unforced Navier-Stokes (16^3 Pseudo-Spectral FFT)",
    elapsedMs: Math.round(performance.now() - t0),
    restrictedEulerTrajectory: re,
    real3DNSFlows: [tg, kp, ap]
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  console.log(JSON.stringify(runExp2(), null, 2));
}
