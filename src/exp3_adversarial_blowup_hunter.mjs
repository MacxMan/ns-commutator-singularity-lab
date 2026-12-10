/**
 * EXPERIMENT 3: ADVERSARIAL 3D NAVIER-STOKES BLOWUP & COMMUTATOR-COLLAPSE HUNTER
 * ==============================================================================
 * Actively optimizes initial divergence-free 3D velocity fields u_0 (fixed energy E_0 = 0.5,
 * modes |k| <= 2 on 16^3 real 3D NS, nu = 0.005) trying to:
 *   MAXIMIZE peak vorticity amplification max_t ||omega(t)||_inf / ||omega(0)||_inf
 *   AND MINIMIZE Channel 3 ([S, Omega] non-normal commutator) in the hottest 1% cores!
 * Tests directly whether an adversary can force [S, Omega] -> 0 in unforced 3D NS,
 * or whether real 3D NS pressure-Hessian dynamics rebounds Channel 3 at peak stretch.
 * Author: macxman
 */

import { NavierStokes3D } from "./core/fft3dNavierStokes.mjs";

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

function buildFieldFromGenome(genome, N) {
  const ns = new NavierStokes3D(N, 0.005);
  const N2 = N * N;
  // Populate low-k modes |k| <= 2 (excluding 0) deterministically from genome
  let gIdx = 0;
  for (let ix = 0; ix < N; ix++) {
    const kx = ns.k[ix];
    for (let iy = 0; iy < N; iy++) {
      const ky = ns.k[iy];
      for (let iz = 0; iz < N; iz++) {
        const kz = ns.k[iz];
        const k2 = kx * kx + ky * ky + kz * kz;
        if (k2 >= 1 && k2 <= 5) {
          const idx = ix * N2 + iy * N + iz;
          // Enforce conjugate symmetry by only seeding half-space and mirroring
          const negIx = (N - ix) % N;
          const negIy = (N - iy) % N;
          const negIz = (N - iz) % N;
          const negIdx = negIx * N2 + negIy * N + negIz;
          if (idx <= negIdx) {
            for (let c = 0; c < 3; c++) {
              const r = genome[gIdx++ % genome.length];
              const im = idx === negIdx ? 0 : genome[gIdx++ % genome.length];
              ns.uRe[c][idx] = r; ns.uIm[c][idx] = im;
              ns.uRe[c][negIdx] = r; ns.uIm[c][negIdx] = -im;
            }
          }
        }
      }
    }
  }
  ns.projectLeray(ns.uRe, ns.uIm);
  // Normalize initial energy to E_0 = 0.5 exactly
  const d0 = ns.diagnose3Channels();
  const scale = Math.sqrt(0.5 / Math.max(1e-15, d0.energy));
  for (let c = 0; c < 3; c++) {
    for (let i = 0; i < ns.N3; i++) {
      ns.uRe[c][i] *= scale;
      ns.uIm[c][i] *= scale;
    }
  }
  return ns;
}

function evaluateCandidate(genome, N = 16) {
  const ns = buildFieldFromGenome(genome, N);
  const d0 = ns.diagnose3Channels();
  let peakW = d0.maxVorticity;
  let peakDiag = d0;
  let peakT = 0;
  let minCoreCh3 = d0.top1PctCoreFractions.ch3Commutator;

  const dt = 0.03;
  for (let s = 1; s <= 45; s++) {
    ns.stepRK4(dt);
    if (s % 5 === 0) {
      const d = ns.diagnose3Channels();
      if (d.top1PctCoreFractions.ch3Commutator < minCoreCh3) {
        minCoreCh3 = d.top1PctCoreFractions.ch3Commutator;
      }
      if (d.maxVorticity > peakW) {
        peakW = d.maxVorticity;
        peakDiag = d;
        peakT = s * dt;
      }
    }
  }
  const amp = peakW / Math.max(1e-12, d0.maxVorticity);
  // Fitness rewards BOTH peak vorticity blowup amplification AND suppressing Ch3 commutator!
  const fitness = amp + 1.5 * (1 - peakDiag.top1PctCoreFractions.ch3Commutator);
  return {
    fitness,
    amp,
    peakW,
    peakT,
    initCoreCh3: d0.top1PctCoreFractions.ch3Commutator,
    peakCoreCh1: peakDiag.top1PctCoreFractions.ch1Stretch,
    peakCoreCh2: peakDiag.top1PctCoreFractions.ch2Tilt,
    peakCoreCh3: peakDiag.top1PctCoreFractions.ch3Commutator,
    peakPointCh1: peakDiag.peakPointFractions.ch1Stretch,
    peakPointCh3: peakDiag.peakPointFractions.ch3Commutator,
    minCoreCh3,
    pressurePumpAtPeak: peakDiag.commutatorPumping.pressureHessianPump
  };
}

export function runExp3() {
  const t0 = performance.now();
  const rng = makeRNG(903003);
  const gLen = 120;

  let bestGenome = Float64Array.from({ length: gLen }, () => randn(rng));
  let best = evaluateCandidate(bestGenome, 16);
  const history = [{
    gen: 0,
    amp: Number(best.amp.toFixed(3)),
    peakCoreCh1: Number(best.peakCoreCh1.toFixed(4)),
    peakCoreCh2: Number(best.peakCoreCh2.toFixed(4)),
    peakCoreCh3: Number(best.peakCoreCh3.toFixed(4)),
    minCoreCh3: Number(best.minCoreCh3.toFixed(4))
  }];

  // 5 generations x 6 mutations = 30 real 3D NS 16^3 evolutions
  for (let gen = 1; gen <= 5; gen++) {
    const stepSize = 0.55 / Math.sqrt(gen);
    for (let m = 0; m < 6; m++) {
      const cand = Float64Array.from(bestGenome, v => v + stepSize * randn(rng));
      const res = evaluateCandidate(cand, 16);
      if (res.fitness > best.fitness) {
        best = res;
        bestGenome = cand;
      }
    }
    history.push({
      gen,
      amp: Number(best.amp.toFixed(3)),
      peakCoreCh1: Number(best.peakCoreCh1.toFixed(4)),
      peakCoreCh2: Number(best.peakCoreCh2.toFixed(4)),
      peakCoreCh3: Number(best.peakCoreCh3.toFixed(4)),
      minCoreCh3: Number(best.minCoreCh3.toFixed(4))
    });
  }

  return {
    experiment: "3. Adversarial 3D NS Blowup & [S, Omega]-Collapse Hunter (31 Live 16^3 Evolutions)",
    elapsedMs: Math.round(performance.now() - t0),
    bestCandidate: {
      vorticityAmplification: Number(best.amp.toFixed(3)),
      peakVorticity: Number(best.peakW.toFixed(3)),
      peakTime: Number(best.peakT.toFixed(2)),
      initTop1PctCoreCh3: Number(best.initCoreCh3.toFixed(4)),
      peakTop1PctCoreCh1Stretch: Number(best.peakCoreCh1.toFixed(4)),
      peakTop1PctCoreCh2Tilt: Number(best.peakCoreCh2.toFixed(4)),
      peakTop1PctCoreCh3Commutator: Number(best.peakCoreCh3.toFixed(4)),
      peakSinglePointCh1Stretch: Number(best.peakPointCh1.toFixed(4)),
      peakSinglePointCh3Commutator: Number(best.peakPointCh3.toFixed(4)),
      lowestObservedCoreCh3: Number(best.minCoreCh3.toFixed(4)),
      pressurePumpAtPeak: Number(best.pressurePumpAtPeak.toExponential(2))
    },
    evolutionHistory: history
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  console.log(JSON.stringify(runExp3(), null, 2));
}
