/**
 * REAL 3D INCOMPRESSIBLE NAVIER-STOKES PSEUDO-SPECTRAL FFT ENGINE
 * ===============================================================
 * Zero-dependency pure Node.js 3D Navier-Stokes solver on T^3 = [0, 2pi)^3:
 *  - Exact 1D/3D radix-2 FFT & IFFT (Float64, Parseval precision ~1e-15)
 *  - Exact spectral derivatives, Leray projection (div u = 0 to ~1e-15),
 *    2/3-rule dealiasing, and RK4 with exact integrating-factor viscosity
 *  - Exact pointwise velocity gradient A = grad u = S + Omega,
 *    exact non-local Poisson pressure Hessian Hess(p),
 *    and exact 3-Channel Commutator-Depletion decomposition:
 *      sigma_stretch^2 + |P_{xi^perp}(S xi)|^2 + (1/3) ||[S,Omega]||_F^2 / ||Omega||_F^2 = (2/3) ||S||_F^2
 * Author: macxman
 */

// Precomputed twiddle tables per N
const fftCache = new Map();

function getFFTTables(N) {
  if (fftCache.has(N)) return fftCache.get(N);
  const bitRev = new Uint32Array(N);
  const logN = Math.round(Math.log2(N));
  for (let i = 0; i < N; i++) {
    let r = 0, x = i;
    for (let b = 0; b < logN; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    bitRev[i] = r;
  }
  const cosFwd = new Float64Array(N / 2);
  const sinFwd = new Float64Array(N / 2);
  for (let k = 0; k < N / 2; k++) {
    const ang = (-2 * Math.PI * k) / N;
    cosFwd[k] = Math.cos(ang);
    sinFwd[k] = Math.sin(ang);
  }
  const tbl = { bitRev, cosFwd, sinFwd };
  fftCache.set(N, tbl);
  return tbl;
}

export function fft1d(re, im, inverse = false) {
  const N = re.length;
  const { bitRev, cosFwd, sinFwd } = getFFTTables(N);
  for (let i = 0; i < N; i++) {
    const j = bitRev[i];
    if (j > i) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  const sign = inverse ? -1 : 1;
  for (let len = 2; len <= N; len <<= 1) {
    const half = len >> 1;
    const step = N / len;
    for (let i = 0; i < N; i += len) {
      for (let k = 0; k < half; k++) {
        const idx = k * step;
        const wr = cosFwd[idx];
        const wi = sign * sinFwd[idx];
        const uRe = re[i + k], uIm = im[i + k];
        const vRe = re[i + k + half], vIm = im[i + k + half];
        const tRe = wr * vRe - wi * vIm;
        const tIm = wr * vIm + wi * vRe;
        re[i + k] = uRe + tRe;
        im[i + k] = uIm + tIm;
        re[i + k + half] = uRe - tRe;
        im[i + k + half] = uIm - tIm;
      }
    }
  }
  if (inverse) {
    const invN = 1 / N;
    for (let i = 0; i < N; i++) {
      re[i] *= invN;
      im[i] *= invN;
    }
  }
}

export function fft3d(re, im, N, inverse = false) {
  const N2 = N * N;
  const bufRe = new Float64Array(N);
  const bufIm = new Float64Array(N);

  // Z-lines
  for (let x = 0; x < N; x++) {
    for (let y = 0; y < N; y++) {
      const base = x * N2 + y * N;
      for (let z = 0; z < N; z++) { bufRe[z] = re[base + z]; bufIm[z] = im[base + z]; }
      fft1d(bufRe, bufIm, inverse);
      for (let z = 0; z < N; z++) { re[base + z] = bufRe[z]; im[base + z] = bufIm[z]; }
    }
  }
  // Y-lines
  for (let x = 0; x < N; x++) {
    for (let z = 0; z < N; z++) {
      const base = x * N2 + z;
      for (let y = 0; y < N; y++) { bufRe[y] = re[base + y * N]; bufIm[y] = im[base + y * N]; }
      fft1d(bufRe, bufIm, inverse);
      for (let y = 0; y < N; y++) { re[base + y * N] = bufRe[y]; im[base + y * N] = bufIm[y]; }
    }
  }
  // X-lines
  for (let y = 0; y < N; y++) {
    for (let z = 0; z < N; z++) {
      const base = y * N + z;
      for (let x = 0; x < N; x++) { bufRe[x] = re[x * N2 + base]; bufIm[x] = im[x * N2 + base]; }
      fft1d(bufRe, bufIm, inverse);
      for (let x = 0; x < N; x++) { re[x * N2 + base] = bufRe[x]; im[x * N2 + base] = bufIm[x]; }
    }
  }
}

export function makeWavenumbers(N) {
  const k = new Int32Array(N);
  for (let i = 0; i < N; i++) k[i] = i <= N / 2 ? i : i - N;
  return k;
}

/**
 * Exact 3-Channel Pointwise Commutator-Depletion Decomposition for any 3x3 A = grad u:
 *   S = (A + A^T)/2, Omega = (A - A^T)/2, omega = (2*Omega_21? careful: curl u = (A_32-A_23, A_13-A_31, A_21-A_12))
 *   In index notation: Omega_{ij} = (A_{ij} - A_{ji})/2 = -(1/2) eps_{ijk} omega_k.
 *   Exact identity (for Tr(S) = 0, omega != 0):
 *     sigma_stretch^2 + tilt^2 + (1/3) ||[S, Omega]||_F^2 / ||Omega||_F^2 = (2/3) ||S||_F^2
 */
export function decompose3Channel(A) {
  // A is length-9 flat 3x3 row-major: A[i*3 + j] = d u_i / d x_j
  const S = new Float64Array(9);
  const Om = new Float64Array(9);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      S[i * 3 + j] = 0.5 * (A[i * 3 + j] + A[j * 3 + i]);
      Om[i * 3 + j] = 0.5 * (A[i * 3 + j] - A[j * 3 + i]);
    }
  }
  const wx = A[7] - A[5]; // du_z/dy - du_y/dz
  const wy = A[2] - A[6]; // du_x/dz - du_z/dx
  const wz = A[3] - A[1]; // du_y/dx - du_x/dy
  const w2 = wx * wx + wy * wy + wz * wz;
  const wNorm = Math.sqrt(w2);

  let normS2 = 0, normOm2 = 0;
  for (let idx = 0; idx < 9; idx++) {
    normS2 += S[idx] * S[idx];
    normOm2 += Om[idx] * Om[idx];
  }

  // Commutator C = [S, Omega] = S*Om - Om*S
  let normComm2 = 0;
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      let cij = 0;
      for (let k = 0; k < 3; k++) {
        cij += S[i * 3 + k] * Om[k * 3 + j] - Om[i * 3 + k] * S[k * 3 + j];
      }
      normComm2 += cij * cij;
    }
  }

  if (w2 < 1e-24 || normS2 < 1e-24) {
    return {
      wNorm, normS2, normOm2, normComm2,
      stretchRate: 0, ch1Stretch2: 0, ch2Tilt2: 0, ch3Commutator: 0, budget23S2: (2 / 3) * normS2,
      fracStretch: 0, fracTilt: 0, fracComm: 0, identityRelErr: 0
    };
  }

  const xi0 = wx / wNorm, xi1 = wy / wNorm, xi2 = wz / wNorm;
  const sxi0 = S[0] * xi0 + S[1] * xi1 + S[2] * xi2;
  const sxi1 = S[3] * xi0 + S[4] * xi1 + S[5] * xi2;
  const sxi2 = S[6] * xi0 + S[7] * xi1 + S[8] * xi2;

  const stretchRate = xi0 * sxi0 + xi1 * sxi1 + xi2 * sxi2;
  const ch1Stretch2 = stretchRate * stretchRate;
  const normSxi2 = sxi0 * sxi0 + sxi1 * sxi1 + sxi2 * sxi2;
  const ch2Tilt2 = Math.max(0, normSxi2 - ch1Stretch2);
  const ch3Commutator = (normComm2 / normOm2) / 3;
  const budget23S2 = (2 / 3) * normS2;
  const sum3 = ch1Stretch2 + ch2Tilt2 + ch3Commutator;
  const identityRelErr = Math.abs(sum3 - budget23S2) / Math.max(1e-18, budget23S2);

  return {
    wNorm,
    normS2,
    normOm2,
    normComm2,
    stretchRate,
    ch1Stretch2,
    ch2Tilt2,
    ch3Commutator,
    budget23S2,
    fracStretch: ch1Stretch2 / budget23S2,
    fracTilt: ch2Tilt2 / budget23S2,
    fracComm: ch3Commutator / budget23S2,
    identityRelErr
  };
}

export class NavierStokes3D {
  constructor(N, nu) {
    this.N = N;
    this.N3 = N * N * N;
    this.nu = nu;
    this.k = makeWavenumbers(N);
    this.kMaxDealias = Math.floor(N / 3); // exact 2/3-rule dealiasing
    this.k2 = new Float64Array(this.N3);
    this.dealiasMask = new Uint8Array(this.N3);
    const N2 = N * N;
    for (let ix = 0; ix < N; ix++) {
      const kx = this.k[ix];
      for (let iy = 0; iy < N; iy++) {
        const ky = this.k[iy];
        for (let iz = 0; iz < N; iz++) {
          const kz = this.k[iz];
          const idx = ix * N2 + iy * N + iz;
          this.k2[idx] = kx * kx + ky * ky + kz * kz;
          this.dealiasMask[idx] =
            Math.abs(kx) <= this.kMaxDealias &&
            Math.abs(ky) <= this.kMaxDealias &&
            Math.abs(kz) <= this.kMaxDealias ? 1 : 0;
        }
      }
    }
    this.uRe = [new Float64Array(this.N3), new Float64Array(this.N3), new Float64Array(this.N3)];
    this.uIm = [new Float64Array(this.N3), new Float64Array(this.N3), new Float64Array(this.N3)];
  }

  setPhysicalField(ux, uy, uz) {
    for (let c = 0; c < 3; c++) {
      this.uRe[c].set(c === 0 ? ux : c === 1 ? uy : uz);
      this.uIm[c].fill(0);
      fft3d(this.uRe[c], this.uIm[c], this.N, false);
    }
    this.projectLeray(this.uRe, this.uIm);
  }

  projectLeray(fRe, fIm) {
    const N = this.N, N2 = N * N, k = this.k;
    for (let ix = 0; ix < N; ix++) {
      const kx = k[ix];
      for (let iy = 0; iy < N; iy++) {
        const ky = k[iy];
        for (let iz = 0; iz < N; iz++) {
          const kz = k[iz];
          const idx = ix * N2 + iy * N + iz;
          if (!this.dealiasMask[idx]) {
            fRe[0][idx] = fRe[1][idx] = fRe[2][idx] = 0;
            fIm[0][idx] = fIm[1][idx] = fIm[2][idx] = 0;
            continue;
          }
          const k2 = this.k2[idx];
          if (k2 === 0) {
            fRe[0][idx] = fRe[1][idx] = fRe[2][idx] = 0;
            fIm[0][idx] = fIm[1][idx] = fIm[2][idx] = 0;
            continue;
          }
          const dotRe = (kx * fRe[0][idx] + ky * fRe[1][idx] + kz * fRe[2][idx]) / k2;
          const dotIm = (kx * fIm[0][idx] + ky * fIm[1][idx] + kz * fIm[2][idx]) / k2;
          fRe[0][idx] -= kx * dotRe; fIm[0][idx] -= kx * dotIm;
          fRe[1][idx] -= ky * dotRe; fIm[1][idx] -= ky * dotIm;
          fRe[2][idx] -= kz * dotRe; fIm[2][idx] -= kz * dotIm;
        }
      }
    }
  }

  /**
   * Computes nonlinear term P(u x omega) in spectral space (rotational form, exact energy conservation).
   */
  computeNonlinear(uRe, uIm) {
    const N = this.N, N2 = N * N, N3 = this.N3, k = this.k;
    // Physical velocity u
    const up = [new Float64Array(N3), new Float64Array(N3), new Float64Array(N3)];
    const tmpIm = new Float64Array(N3);
    for (let c = 0; c < 3; c++) {
      up[c].set(uRe[c]); tmpIm.set(uIm[c]);
      fft3d(up[c], tmpIm, N, true);
    }
    // Spectral vorticity w_hat = i k x u_hat -> physical vorticity wp
    const wp = [new Float64Array(N3), new Float64Array(N3), new Float64Array(N3)];
    const wIm = [new Float64Array(N3), new Float64Array(N3), new Float64Array(N3)];
    for (let ix = 0; ix < N; ix++) {
      const kx = k[ix];
      for (let iy = 0; iy < N; iy++) {
        const ky = k[iy];
        for (let iz = 0; iz < N; iz++) {
          const kz = k[iz];
          const idx = ix * N2 + iy * N + iz;
          // i * (a + i b) = -b + i a
          const cxRe = ky * uRe[2][idx] - kz * uRe[1][idx];
          const cxIm = ky * uIm[2][idx] - kz * uIm[1][idx];
          const cyRe = kz * uRe[0][idx] - kx * uRe[2][idx];
          const cyIm = kz * uIm[0][idx] - kx * uIm[2][idx];
          const czRe = kx * uRe[1][idx] - ky * uRe[0][idx];
          const czIm = kx * uIm[1][idx] - ky * uIm[0][idx];
          wp[0][idx] = -cxIm; wIm[0][idx] = cxRe;
          wp[1][idx] = -cyIm; wIm[1][idx] = cyRe;
          wp[2][idx] = -czIm; wIm[2][idx] = czRe;
        }
      }
    }
    for (let c = 0; c < 3; c++) fft3d(wp[c], wIm[c], N, true);

    // Rotational nonlinear term u x omega in physical space
    const nlRe = [new Float64Array(N3), new Float64Array(N3), new Float64Array(N3)];
    const nlIm = [new Float64Array(N3), new Float64Array(N3), new Float64Array(N3)];
    for (let idx = 0; idx < N3; idx++) {
      nlRe[0][idx] = up[1][idx] * wp[2][idx] - up[2][idx] * wp[1][idx];
      nlRe[1][idx] = up[2][idx] * wp[0][idx] - up[0][idx] * wp[2][idx];
      nlRe[2][idx] = up[0][idx] * wp[1][idx] - up[1][idx] * wp[0][idx];
    }
    for (let c = 0; c < 3; c++) fft3d(nlRe[c], nlIm[c], N, false);
    this.projectLeray(nlRe, nlIm);
    return { nlRe, nlIm };
  }

  /**
   * Exact RK4 step with integrating-factor viscosity exp(-nu k^2 dt)
   */
  stepRK4(dt) {
    const N3 = this.N3;
    const eHalf = new Float64Array(N3);
    const eFull = new Float64Array(N3);
    for (let i = 0; i < N3; i++) {
      eHalf[i] = Math.exp(-0.5 * this.nu * this.k2[i] * dt);
      eFull[i] = eHalf[i] * eHalf[i];
    }

    const k1 = this.computeNonlinear(this.uRe, this.uIm);

    const s2Re = [new Float64Array(N3), new Float64Array(N3), new Float64Array(N3)];
    const s2Im = [new Float64Array(N3), new Float64Array(N3), new Float64Array(N3)];
    for (let c = 0; c < 3; c++) {
      for (let i = 0; i < N3; i++) {
        s2Re[c][i] = eHalf[i] * (this.uRe[c][i] + 0.5 * dt * k1.nlRe[c][i]);
        s2Im[c][i] = eHalf[i] * (this.uIm[c][i] + 0.5 * dt * k1.nlIm[c][i]);
      }
    }
    const k2 = this.computeNonlinear(s2Re, s2Im);

    const s3Re = [new Float64Array(N3), new Float64Array(N3), new Float64Array(N3)];
    const s3Im = [new Float64Array(N3), new Float64Array(N3), new Float64Array(N3)];
    for (let c = 0; c < 3; c++) {
      for (let i = 0; i < N3; i++) {
        s3Re[c][i] = eHalf[i] * this.uRe[c][i] + 0.5 * dt * k2.nlRe[c][i];
        s3Im[c][i] = eHalf[i] * this.uIm[c][i] + 0.5 * dt * k2.nlIm[c][i];
      }
    }
    const k3 = this.computeNonlinear(s3Re, s3Im);

    const s4Re = [new Float64Array(N3), new Float64Array(N3), new Float64Array(N3)];
    const s4Im = [new Float64Array(N3), new Float64Array(N3), new Float64Array(N3)];
    for (let c = 0; c < 3; c++) {
      for (let i = 0; i < N3; i++) {
        s4Re[c][i] = eFull[i] * this.uRe[c][i] + dt * eHalf[i] * k3.nlRe[c][i];
        s4Im[c][i] = eFull[i] * this.uIm[c][i] + dt * eHalf[i] * k3.nlIm[c][i];
      }
    }
    const k4 = this.computeNonlinear(s4Re, s4Im);

    for (let c = 0; c < 3; c++) {
      for (let i = 0; i < N3; i++) {
        this.uRe[c][i] =
          eFull[i] * this.uRe[c][i] +
          (dt / 6) * (eFull[i] * k1.nlRe[c][i] + 2 * eHalf[i] * (k2.nlRe[c][i] + k3.nlRe[c][i]) + k4.nlRe[c][i]);
        this.uIm[c][i] =
          eFull[i] * this.uIm[c][i] +
          (dt / 6) * (eFull[i] * k1.nlIm[c][i] + 2 * eHalf[i] * (k2.nlIm[c][i] + k3.nlIm[c][i]) + k4.nlIm[c][i]);
      }
    }
    this.projectLeray(this.uRe, this.uIm);
  }

  /**
   * Computes full 3D velocity gradient tensor A = grad u, exact non-local pressure Hessian Hess(p),
   * and evaluates the 3-Channel Commutator-Depletion budgets globally and in the top-1% vorticity cores!
   */
  diagnose3Channels() {
    const N = this.N, N2 = N * N, N3 = this.N3, k = this.k;
    // Compute 9 physical components of grad u: A[comp*3 + dir] = d u_comp / d x_dir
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
              // i * kd * (re + i im) = -kd * im + i * kd * re
              out[idx] = -kd * this.uIm[comp][idx];
              tmpIm[idx] = kd * this.uRe[comp][idx];
            }
          }
        }
        fft3d(out, tmpIm, N, true);
      }
    }

    // Exact non-local Poisson pressure solve: Delta p = -Tr(A^2) => p_hat = FT(Tr(A^2)) / k^2
    const trA2Re = new Float64Array(N3);
    const trA2Im = new Float64Array(N3);
    let maxDivU = 0;
    for (let idx = 0; idx < N3; idx++) {
      const div = gradU[0][idx] + gradU[4][idx] + gradU[8][idx];
      if (Math.abs(div) > maxDivU) maxDivU = Math.abs(div);
      let tr = 0;
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) tr += gradU[i * 3 + j][idx] * gradU[j * 3 + i][idx];
      }
      trA2Re[idx] = tr;
    }
    fft3d(trA2Re, trA2Im, N, false);
    const pRe = new Float64Array(N3);
    const pIm = new Float64Array(N3);
    for (let idx = 0; idx < N3; idx++) {
      const k2 = this.k2[idx];
      if (k2 > 0 && this.dealiasMask[idx]) {
        pRe[idx] = trA2Re[idx] / k2;
        pIm[idx] = trA2Im[idx] / k2;
      }
    }

    // Compute pressure Hessian Hess(p)_{ij} = -k_i k_j p_hat -> physical
    const hessP = Array.from({ length: 9 }, () => new Float64Array(N3));
    for (let i = 0; i < 3; i++) {
      for (let j = i; j < 3; j++) {
        const out = hessP[i * 3 + j];
        for (let ix = 0; ix < N; ix++) {
          const kx = k[ix];
          for (let iy = 0; iy < N; iy++) {
            const ky = k[iy];
            for (let iz = 0; iz < N; iz++) {
              const kz = k[iz];
              const idx = ix * N2 + iy * N + iz;
              const ki = i === 0 ? kx : i === 1 ? ky : kz;
              const kj = j === 0 ? kx : j === 1 ? ky : kz;
              out[idx] = -ki * kj * pRe[idx];
              tmpIm[idx] = -ki * kj * pIm[idx];
            }
          }
        }
        fft3d(out, tmpIm, N, true);
        if (j !== i) hessP[j * 3 + i].set(out);
      }
    }

    // Energy & Enstrophy from spectral space
    let energy = 0, enstrophy = 0;
    const normFac = 1 / (N3 * N3);
    for (let idx = 0; idx < N3; idx++) {
      const u2 =
        this.uRe[0][idx] ** 2 + this.uIm[0][idx] ** 2 +
        this.uRe[1][idx] ** 2 + this.uIm[1][idx] ** 2 +
        this.uRe[2][idx] ** 2 + this.uIm[2][idx] ** 2;
      energy += 0.5 * u2 * normFac;
      enstrophy += 0.5 * this.k2[idx] * u2 * normFac;
    }

    // Scan all grid points for 3-channel decomposition & pressure-commutator pumping
    const A = new Float64Array(9);
    const wNorms = new Float64Array(N3);
    const decompAll = new Array(N3);
    let maxW = 0, maxIdentityErr = 0;
    let globCh1 = 0, globCh2 = 0, globCh3 = 0, globBud = 0;
    let globStretchIntegral = 0;
    let globPressurePump = 0, globLocalPump = 0;

    for (let idx = 0; idx < N3; idx++) {
      for (let m = 0; m < 9; m++) A[m] = gradU[m][idx];
      const d = decompose3Channel(A);
      wNorms[idx] = d.wNorm;
      decompAll[idx] = d;
      if (d.wNorm > maxW) maxW = d.wNorm;
      if (d.identityRelErr > maxIdentityErr) maxIdentityErr = d.identityRelErr;
      globCh1 += d.ch1Stretch2;
      globCh2 += d.ch2Tilt2;
      globCh3 += d.ch3Commutator;
      globBud += d.budget23S2;
      globStretchIntegral += d.stretchRate * d.wNorm * d.wNorm;

      // Exact commutator pumping of ||[S, Omega]||_F^2:
      // d/dt ||[S, Omega]||_F^2 = 2 <[S, Omega], [dS/dt, Omega] + [S, dOmega/dt]>
      // Pressure Hessian term: -2 <[S, Omega], [Hess(p), Omega]>
      // Local inviscid Restricted-Euler term: -2 <[S, Omega], [S^2, Omega] + [S, S*Om + Om*S]>
      if (d.wNorm > 1e-10) {
        const S = new Float64Array(9), Om = new Float64Array(9), H = new Float64Array(9);
        for (let i = 0; i < 3; i++) {
          for (let j = 0; j < 3; j++) {
            S[i * 3 + j] = 0.5 * (A[i * 3 + j] + A[j * 3 + i]);
            Om[i * 3 + j] = 0.5 * (A[i * 3 + j] - A[j * 3 + i]);
            H[i * 3 + j] = hessP[i * 3 + j][idx];
          }
        }
        // Compute C = [S, Om], Pcomm = -[H, Om], Local = -[S^2, Om] - [S, S*Om + Om*S]
        let pDot = 0, lDot = 0;
        const S2 = new Float64Array(9), Anti = new Float64Array(9);
        for (let i = 0; i < 3; i++) {
          for (let j = 0; j < 3; j++) {
            let s2 = 0, an = 0;
            for (let m = 0; m < 3; m++) {
              s2 += S[i * 3 + m] * S[m * 3 + j];
              an += S[i * 3 + m] * Om[m * 3 + j] + Om[i * 3 + m] * S[m * 3 + j];
            }
            S2[i * 3 + j] = s2;
            Anti[i * 3 + j] = an;
          }
        }
        for (let i = 0; i < 3; i++) {
          for (let j = 0; j < 3; j++) {
            let cij = 0, hij = 0, lij = 0;
            for (let m = 0; m < 3; m++) {
              cij += S[i * 3 + m] * Om[m * 3 + j] - Om[i * 3 + m] * S[m * 3 + j];
              hij += -(H[i * 3 + m] * Om[m * 3 + j] - Om[i * 3 + m] * H[m * 3 + j]);
              lij +=
                -(S2[i * 3 + m] * Om[m * 3 + j] - Om[i * 3 + m] * S2[m * 3 + j]) -
                (S[i * 3 + m] * Anti[m * 3 + j] - Anti[i * 3 + m] * S[m * 3 + j]);
            }
            pDot += 2 * cij * hij;
            lDot += 2 * cij * lij;
          }
        }
        globPressurePump += pDot;
        globLocalPump += lDot;
      }
    }

    // Top-1% intense vorticity cores (where blowup lives!)
    const sortedW = Float64Array.from(wNorms).sort();
    const thresh99 = sortedW[Math.floor(0.99 * N3)];
    let coreCh1 = 0, coreCh2 = 0, coreCh3 = 0, coreBud = 0, coreCount = 0;
    let peakIdx = 0;
    for (let idx = 0; idx < N3; idx++) {
      if (wNorms[idx] >= maxW - 1e-12) peakIdx = idx;
      if (wNorms[idx] >= thresh99 && decompAll[idx].budget23S2 > 1e-18) {
        coreCh1 += decompAll[idx].ch1Stretch2;
        coreCh2 += decompAll[idx].ch2Tilt2;
        coreCh3 += decompAll[idx].ch3Commutator;
        coreBud += decompAll[idx].budget23S2;
        coreCount++;
      }
    }
    const peakD = decompAll[peakIdx];

    return {
      energy,
      enstrophy,
      maxVorticity: maxW,
      maxDivU,
      maxIdentityErr,
      globalStretchIntegral: globStretchIntegral / N3,
      globalFractions: {
        ch1Stretch: globBud > 0 ? globCh1 / globBud : 0,
        ch2Tilt: globBud > 0 ? globCh2 / globBud : 0,
        ch3Commutator: globBud > 0 ? globCh3 / globBud : 0
      },
      top1PctCoreFractions: {
        count: coreCount,
        ch1Stretch: coreBud > 0 ? coreCh1 / coreBud : 0,
        ch2Tilt: coreBud > 0 ? coreCh2 / coreBud : 0,
        ch3Commutator: coreBud > 0 ? coreCh3 / coreBud : 0
      },
      peakPointFractions: {
        ch1Stretch: peakD.fracStretch,
        ch2Tilt: peakD.fracTilt,
        ch3Commutator: peakD.fracComm,
        stretchRate: peakD.stretchRate
      },
      commutatorPumping: {
        pressureHessianPump: globPressurePump / N3,
        localRestrictedEulerPump: globLocalPump / N3
      }
    };
  }
}
