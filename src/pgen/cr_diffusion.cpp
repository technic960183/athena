//======================================================================================
/* Athena++ astrophysical MHD code
 * Copyright (C) 2014 James M. Stone  <jmstone@princeton.edu>
 *
 * This program is free software: you can redistribute and/or modify it under the terms
 * of the GNU General Public License (GPL) as published by the Free Software Foundation,
 * either version 3 of the License, or (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful, but WITHOUT ANY
 * WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
 * PARTICULAR PURPOSE.  See the GNU General Public License for more details.
 *
 * You should have received a copy of GNU GPL in the file LICENSE included in the code
 * distribution.  If not see <http://www.gnu.org/licenses/>.
 *====================================================================================*/
//======================================================================================
//! \file cr_diffusion.cpp
//  \brief Jiang & Oh (2018) cosmic-ray transport test problems (paper Section 4),
//         selected with <problem>/iprob:
//    1 : 4.1.1  1D CR streaming, Gaussian profile
//    2 : 4.1.1  1D CR streaming, triangular profile (analytic Eq. 20)
//    3 : 4.1.2  2D CR streaming along a diagonal B field
//    4 : 4.1.3  bottleneck effect (1D cloud, fixed-Ec / reflecting-Fc inner-x1 BC)
//    5 : 4.1.4  1D CR diffusion of a Gaussian (analytic Eq. 25; static or moving)
//    6 : 4.1.5a 2D anisotropic diffusion along a diagonal B field
//    7 : 4.1.5b 2D anisotropic diffusion along circular B field (analytic Eq. 28)
//    8 : 4.2.1  1D CR-driven waves, mixed streaming + diffusion (full coupling)
//    9 : GAMER classic CR_SoundWave port (see the iprob==9 block in ProblemGenerator)
//   10 : 4.2.2  colliding-flow CR-modified shock (fixed-IC x1 BCs; <problem>/ec0=1/50/200,
//               vx = collision half-speed; initial Fc = (4/3) v Ec / vmax REDUCED flux)
//   11 : 4.2.3  2D CR-driven blast wave (Ec=100 inside r<0.02, 0.1 outside; B||x)
//
//  IMPORTANT (sigma convention, verified empirically):
//    The input interaction coefficient maps to the parallel diffusion coefficient as
//        kappa_par = vmax / (3 * sigma)
//    i.e. <problem>/sigma carries an extra factor of vmax relative to the paper's
//    sigma'_c.  To reproduce a paper value, set sigma = vmax * sigma'_paper
//    (e.g. paper 4.1.4 sigma'=10 -> sigma=1000 with vmax=100).
//======================================================================================

// C++ headers
#include <algorithm>  // min
#include <cmath>      // sqrt, tanh, atan2
#include <fstream>
#include <iostream>   // endl
#include <sstream>    // stringstream
#include <stdexcept>  // runtime_error
#include <string>     // c_str()

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../bvals/bvals.hpp"
#include "../coordinates/coordinates.hpp"
#include "../cr/cr.hpp"
#include "../cr/integrators/cr_integrators.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../globals.hpp"
#include "../hydro/hydro.hpp"
#include "../hydro/srcterms/hydro_srcterms.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"

// ---------------------------------------------------------------------------
// Problem parameters (file scope, shared with opacity / BC / history callbacks)
static int  iprob       = 5;
static Real sigma_par   = 1.e3;   // interaction coeff parallel to B  (= vmax*sigma'_par)
static Real sigma_perp  = 1.e3;   // interaction coeff perpendicular to B
static Real vx = 0.0, vy = 0.0, vz = 0.0;  // background flow velocity
static Real pgas = 1.0;           // (uniform) gas pressure
static Real rho0 = 1.0;           // (uniform) gas density; set huge (e.g. 1e8) to emulate the
                                  // paper's "MHD variables fixed" when B exerts a net force
                                  // (iprob=7 ring: circular B has an unbalanced hoop stress)
// bottleneck (iprob=4)
static Real rho_c = 1.0, rho_h = 0.1, x0_cloud = 200.0, dx_cloud = 25.0;
static Real ec_left = 3.0;        // fixed Ec at the inner-x1 (left) boundary
// gradient-preserving CR outflow BC (optional, <problem>/grad_outflow=1; default 0 = public
// Athena copy-BC).  When on, the CR ghost Ec is linearly extrapolated from the last two active
// cells (positive-clamped) and Fc is copied, so the boundary Pc gradient (and hence the streaming
// advection speed) keeps full strength through the outflow face instead of being halved by the
// copy BC -> the triangular test tracks the Jiang & Oh (2018) analytic slope to x=+/-1 (Fig. 3).
static int  grad_outflow = 0;
// colliding-flow CR-modified shock (iprob=10) and CR blast (iprob=11)
static Real ec0_shock = 1.0;    // uniform initial Ec (paper Fig 11: 1, 50, 200)
static int  fc_init   = 1;      // 1 = advective initial flux (4/3) v Ec / vmax, 0 = zero
static Real vmax_cr   = 100.0;  // <cr>/vmax, needed because u_cr(CRF*) is the REDUCED flux Fc/Vm
static const Real CR_EC_TINY = 1.e-30;   // positive floor for the extrapolated ghost Ec

void Diffusion(MeshBlock *pmb, AthenaArray<Real> &u_cr,
               AthenaArray<Real> &prim, AthenaArray<Real> &bcc);
void BottleneckHydroInnerX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
               FaceField &b, Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void BottleneckCRInnerX1(MeshBlock *pmb, Coordinates *pco, CosmicRay *pcr,
               const AthenaArray<Real> &w, FaceField &b, AthenaArray<Real> &u_cr,
               Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh);
// colliding-flow shock (iprob=10): ghost zones fixed to the initial condition on BOTH
// x1 faces (rho=rho0, v=+/-vx, P=pgas, B||x; Ec=ec0, Fc=(4/3) v Ec / vmax reduced)
void ShockHydroInnerX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
               FaceField &b, Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void ShockHydroOuterX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
               FaceField &b, Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void ShockCRInnerX1(MeshBlock *pmb, Coordinates *pco, CosmicRay *pcr,
               const AthenaArray<Real> &w, FaceField &b, AthenaArray<Real> &u_cr,
               Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void ShockCROuterX1(MeshBlock *pmb, Coordinates *pco, CosmicRay *pcr,
               const AthenaArray<Real> &w, FaceField &b, AthenaArray<Real> &u_cr,
               Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh);
// gradient-preserving outflow (both x1 faces): outflow copy for gas + face B (hydro), and
// extrapolate-Ec / copy-Fc for the CR subsystem (CR)
void GradOutflowHydroInnerX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
               FaceField &b, Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void GradOutflowHydroOuterX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
               FaceField &b, Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void GradOutflowCRInnerX1(MeshBlock *pmb, Coordinates *pco, CosmicRay *pcr,
               const AthenaArray<Real> &w, FaceField &b, AthenaArray<Real> &u_cr,
               Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh);
void GradOutflowCROuterX1(MeshBlock *pmb, Coordinates *pco, CosmicRay *pcr,
               const AthenaArray<Real> &w, FaceField &b, AthenaArray<Real> &u_cr,
               Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh);
Real TotalCREnergy(MeshBlock *pmb, int iout);

// cloud density profile (paper Eq. 24): rho_h + (rho_c-rho_h)*sech^2((x-x0)/dx)
static inline Real CloudRho(Real x) {
  Real t = std::tanh((x - x0_cloud)/dx_cloud);
  return rho_h + (rho_c - rho_h)*(1.0 - t*t);
}

//======================================================================================
//! \fn void Mesh::InitUserMeshData(ParameterInput *pin)
//  \brief read parameters; enroll user BCs / history outputs
//======================================================================================
void Mesh::InitUserMeshData(ParameterInput *pin) {
  iprob      = pin->GetOrAddInteger("problem", "iprob", 5);
  sigma_par  = pin->GetOrAddReal("problem", "sigma", 1.e3);
  sigma_perp = pin->GetOrAddReal("problem", "sigma_perp", sigma_par);
  vx         = pin->GetOrAddReal("problem", "vx", 0.0);
  vy         = pin->GetOrAddReal("problem", "vy", 0.0);
  vz         = pin->GetOrAddReal("problem", "vz", 0.0);
  pgas       = pin->GetOrAddReal("problem", "pgas", 1.0);
  rho0       = pin->GetOrAddReal("problem", "rho0", 1.0);
  rho_c      = pin->GetOrAddReal("problem", "rho_c", 1.0);
  rho_h      = pin->GetOrAddReal("problem", "rho_h", 0.1);
  x0_cloud   = pin->GetOrAddReal("problem", "x0_cloud", 200.0);
  dx_cloud   = pin->GetOrAddReal("problem", "dx_cloud", 25.0);
  ec_left    = pin->GetOrAddReal("problem", "ec_left", 3.0);
  grad_outflow = pin->GetOrAddInteger("problem", "grad_outflow", 0);
  if (iprob == 4) {  // bottleneck: fixed-Ec / reflecting-Fc inner-x1 boundary
    EnrollUserBoundaryFunction(BoundaryFace::inner_x1, BottleneckHydroInnerX1);
    EnrollUserCRBoundaryFunction(BoundaryFace::inner_x1, BottleneckCRInnerX1);
  }
  ec0_shock = pin->GetOrAddReal("problem", "ec0", 1.0);
  fc_init   = pin->GetOrAddInteger("problem", "fc_init", 1);
  if (CR_ENABLED) vmax_cr = pin->GetOrAddReal("cr", "vmax", 100.0);
  if (iprob == 10) {  // colliding-flow shock: ghost zones fixed to the IC on both x1 faces
    EnrollUserBoundaryFunction(BoundaryFace::inner_x1, ShockHydroInnerX1);
    EnrollUserBoundaryFunction(BoundaryFace::outer_x1, ShockHydroOuterX1);
    EnrollUserCRBoundaryFunction(BoundaryFace::inner_x1, ShockCRInnerX1);
    EnrollUserCRBoundaryFunction(BoundaryFace::outer_x1, ShockCROuterX1);
  }
  if (grad_outflow) {  // gradient-preserving CR outflow on BOTH x1 faces (streaming tests)
    EnrollUserBoundaryFunction(BoundaryFace::inner_x1, GradOutflowHydroInnerX1);
    EnrollUserBoundaryFunction(BoundaryFace::outer_x1, GradOutflowHydroOuterX1);
    EnrollUserCRBoundaryFunction(BoundaryFace::inner_x1, GradOutflowCRInnerX1);
    EnrollUserCRBoundaryFunction(BoundaryFace::outer_x1, GradOutflowCROuterX1);
  }
  if (iprob == 8) {  // CR-driven waves: track total CR energy for energy-exchange plot
    AllocateUserHistoryOutput(1);
    EnrollUserHistoryOutput(0, TotalCREnergy, "Ec");
  }
}

//======================================================================================
//! \fn void Mesh::UserWorkAfterLoop(ParameterInput *pin)
//  \brief L1 error vs the analytic Gaussian-diffusion solution (iprob=5 only)
//======================================================================================
void Mesh::UserWorkAfterLoop(ParameterInput *pin) {
  if (iprob != 5) return;  // analytic check only for the 1D diffusion test

  MeshBlock *pmb = my_blocks(0);
  Real vmax = pmb->pcr->vmax;
  Real sum_error = 0.0;
  int num_cell = 0;
  Real diff_coef = vmax/(3.0*sigma_par);    // kappa_par = vmax/(3*sigma)
  for (int nb=0; nb<nblocal; ++nb) {
    pmb = my_blocks(nb);
    int ks=pmb->ks, ke=pmb->ke, js=pmb->js, je=pmb->je, is=pmb->is, ie=pmb->ie;
    for (int k=ks; k<=ke; ++k) {
      for (int j=js; j<=je; ++j) {
        for (int i=is; i<=ie; ++i) {
          Real x1 = pmb->pcoord->x1v(i);
          Real dist_sq = (x1-vx*time)*(x1-vx*time);
          Real sol = std::exp(-40.0*dist_sq/(4*diff_coef*time*40.0 + 1.0))
                     /std::sqrt(4*diff_coef*time*40+1);
          sum_error += std::abs(pmb->pcr->u_cr(CRE,k,j,i)-sol);
          num_cell++;
        }
      }
    }
  }

#ifdef MPI_PARALLEL
  MPI_Allreduce(MPI_IN_PLACE, &sum_error, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &num_cell, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif

  if (Globals::my_rank == 0) {
    sum_error /= num_cell;
    std::string fname("diffusion_error.dat");
    std::stringstream msg;
    FILE *pfile;
    if ((pfile = fopen(fname.c_str(),"r")) != NULL) {
      if ((pfile = freopen(fname.c_str(),"a",pfile)) == NULL) {
        msg << "### FATAL ERROR in function [Mesh::UserWorkAfterLoop]" << std::endl
            << "Error output file could not be opened" << std::endl;
        throw std::runtime_error(msg.str().c_str());
      }
    } else {
      if ((pfile = fopen(fname.c_str(),"w")) == NULL) {
        msg << "### FATAL ERROR in function [Mesh::UserWorkAfterLoop]" << std::endl
            << "Error output file could not be opened" << std::endl;
        throw std::runtime_error(msg.str().c_str());
      }
      fprintf(pfile,"# Nx1  Nx2  Nx3  vx  vy  vz  sigma  time  error\n");
    }
    fprintf(pfile,"%d  %d  %d",mesh_size.nx1,mesh_size.nx2,mesh_size.nx3);
    fprintf(pfile,"  %e  %e  %e  %e  %e  %e\n",vx,vy,vz,sigma_par,time,sum_error);
    fclose(pfile);
  }
}

void MeshBlock::InitUserMeshBlockData(ParameterInput *pin) {
  if (CR_ENABLED) {
    pcr->EnrollOpacityFunction(Diffusion);
  }
}

//======================================================================================
//! \fn void MeshBlock::ProblemGenerator(ParameterInput *pin)
//======================================================================================
void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  Real gamma = peos->GetGamma();
  Real pi = 4.0*std::atan(1.0);

  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
      for (int i=is; i<=ie; ++i) {
        Real x1 = pcoord->x1v(i);
        Real x2 = pcoord->x2v(j);
        Real r2 = x1*x1 + x2*x2;

        // ===== iprob 9: CR-modified linear sound wave, CR locked to the gas =====
        // Port of the GAMER classic CR_SoundWave test to probe two-moment stability
        // with BOTH streaming and diffusion OFF (run with vs_flag=0, src_flag=1, and
        // sigma huge so kappa=vmax/(3*sigma)~0).  gamma_cr=4/3; the wave speed
        // cs^2 = gamma*Pg0 + gamma_cr*Pcr0 = 3 with Rho0=Pg0=Pcr0=1, amplitude 1e-6.
        // 1D (B along x) when nx2==1; 2D diagonal (B=(1,1,0)/sqrt2, wave & v along
        // the diagonal, matching GAMER's oblique-B soundwave) when nx2>1.
        if (iprob == 9) {
          const Real Rho0=1.0, Pg0=1.0, Pcr0=1.0, Delta=1.0e-6, gcr=4.0/3.0;
          Real cs    = std::sqrt(gamma*Pg0 + gcr*Pcr0);
          Real dcs   = Delta/cs;
          Real Lx    = pmy_mesh->mesh_size.x1max - pmy_mesh->mesh_size.x1min;
          // sw_diag=1 (default in 2D): diagonal oblique B; sw_diag=0: grid-aligned B||x
          bool diag  = (block_size.nx2 > 1) &&
                       (pin->GetOrAddInteger("problem","sw_diag",1) != 0);
          Real wv, v1, v2;
          if (!diag) {                          // 1D wave along x
            wv = std::sin(2.0*pi*x1/Lx);
            v1 = Delta*wv;  v2 = 0.0;
          } else {                              // 2D diagonal wave, v parallel to B
            wv = std::sin(2.0*pi*(x1+x2)/Lx);
            v1 = Delta*wv/std::sqrt(2.0);  v2 = v1;
          }
          Real rho9  = (1.0 + dcs*wv)*Rho0;
          Real pg    = (1.0 + dcs*wv*gamma)*Pg0;
          Real ec9   = (1.0 + dcs*wv*gcr)*Pcr0/(gcr-1.0);  // Ec = 3*Pcr
          phydro->u(IDN,k,j,i) = rho9;
          phydro->u(IM1,k,j,i) = rho9*v1;
          phydro->u(IM2,k,j,i) = rho9*v2;
          phydro->u(IM3,k,j,i) = 0.0;
          if (NON_BAROTROPIC_EOS)
            phydro->u(IEN,k,j,i) = 0.5*rho9*(v1*v1+v2*v2) + pg/(gamma-1.0);
          if (CR_ENABLED) {
            pcr->u_cr(CRE,k,j,i)  = ec9;
            pcr->u_cr(CRF1,k,j,i) = 0.0;   // relax from zero flux (locked CR)
            pcr->u_cr(CRF2,k,j,i) = 0.0;
            pcr->u_cr(CRF3,k,j,i) = 0.0;
          }
          continue;
        }

        // -------- gas variables --------
        Real rho = rho0;
        if (iprob == 4) rho = CloudRho(x1);
        Real vx1 = vx;
        if (iprob == 10) vx1 = (x1 < 0.0) ? vx : -vx;   // colliding streams (vx = half-speed)
        phydro->u(IDN,k,j,i) = rho;
        phydro->u(IM1,k,j,i) = rho*vx1;
        phydro->u(IM2,k,j,i) = rho*vy;
        phydro->u(IM3,k,j,i) = rho*vz;
        if (NON_BAROTROPIC_EOS) {
          phydro->u(IEN,k,j,i) = 0.5*rho*(vx1*vx1+vy*vy+vz*vz) + pgas/(gamma-1.0);
        }

        // -------- cosmic-ray energy density --------
        Real ec = 1.0;
        switch (iprob) {
          case 1: ec = std::exp(-40.0*x1*x1); break;                 // Gaussian 1D
          case 2: ec = (std::abs(x1)<=1.0) ? 2.0-std::abs(x1) : 1.0; break;  // triangular
          case 3: ec = std::exp(-40.0*r2); break;                    // Gaussian 2D
          case 4: ec = 1.e-6; break;                                 // bottleneck
          case 5: ec = std::exp(-40.0*x1*x1); break;                 // diffusion 1D
          case 6: ec = std::exp(-40.0*r2); break;                    // aniso diffusion 2D
          case 7: {                                                  // ring (Eq. 27)
            Real r = std::sqrt(r2);
            Real phi = std::atan2(x2, x1);
            ec = (r > 0.5 && r < 0.7 && std::abs(phi) < pi/12.0) ? 12.0 : 10.0;
            break;
          }
          case 8: ec = 20.0 + 10.0*std::sin(pi*x1); break;           // CR-driven waves
          case 10: ec = ec0_shock; break;                            // colliding-flow shock
          case 11: ec = (r2 < 4.0e-4) ? 100.0 : 0.1; break;          // CR blast (r<0.02)
          default: ec = std::exp(-40.0*x1*x1);
        }
        if (CR_ENABLED) {
          pcr->u_cr(CRE,k,j,i)  = ec;
          Real fc1 = 0.0;               // relax from zero flux (convention-agnostic)
          if (iprob == 10 && fc_init != 0)
            fc1 = (4.0/3.0)*vx1*ec/vmax_cr;   // paper IC Fc=(4/3)vEc, stored REDUCED (/vmax)
          pcr->u_cr(CRF1,k,j,i) = fc1;
          pcr->u_cr(CRF2,k,j,i) = 0.0;
          pcr->u_cr(CRF3,k,j,i) = 0.0;
        }
      }
    }
  }

  // ---- set sigma in (and beyond) ghost zones; opacity fn refreshes active zones ----
  if (CR_ENABLED) {
    int nz1 = block_size.nx1 + 2*(NGHOST);
    int nz2 = block_size.nx2;  if (nz2 > 1) nz2 += 2*(NGHOST);
    int nz3 = block_size.nx3;  if (nz3 > 1) nz3 += 2*(NGHOST);
    for (int k=0; k<nz3; ++k)
      for (int j=0; j<nz2; ++j)
        for (int i=0; i<nz1; ++i) {
          pcr->sigma_diff(0,k,j,i) = sigma_par;
          pcr->sigma_diff(1,k,j,i) = sigma_perp;
          pcr->sigma_diff(2,k,j,i) = sigma_perp;
        }
  }

  // -------- magnetic field --------
  if (MAGNETIC_FIELDS_ENABLED) {
    Real bx = 1.0, by = 0.0;
    if (iprob == 3 || iprob == 6) {            // uniform diagonal field, |B|=1
      bx = 1.0/std::sqrt(2.0);  by = 1.0/std::sqrt(2.0);
    }
    if (iprob == 9 && block_size.nx2 > 1 &&
        pin->GetOrAddInteger("problem","sw_diag",1) != 0) {  // diagonal B || wave
      bx = 1.0/std::sqrt(2.0);  by = 1.0/std::sqrt(2.0);
    }
    if (iprob == 7) {
      // circular field B=(-y/r, x/r) from vector potential Az=-r (discretely div-free)
      for (int k=ks; k<=ke; ++k) {
        for (int j=js; j<=je+1; ++j) {
          for (int i=is; i<=ie+1; ++i) {
            Real xf = pcoord->x1f(i), yf = pcoord->x2f(j);
            Real az = -std::sqrt(xf*xf + yf*yf);
            // Bx = dAz/dy ; By = -dAz/dx  (evaluated on the appropriate faces)
            if (j<=je) {  // x1-face (i-1/2): Bx = (Az(i,j+1)-Az(i,j))/dy
              Real yf1 = pcoord->x2f(j+1);
              Real az1 = -std::sqrt(xf*xf + yf1*yf1);
              if (i<=ie+1)
                pfield->b.x1f(k,j,i) = (az1 - az)/pcoord->dx2f(j);
            }
            if (i<=ie) {  // x2-face (j-1/2): By = -(Az(i+1,j)-Az(i,j))/dx
              Real xf1 = pcoord->x1f(i+1);
              Real az1 = -std::sqrt(xf1*xf1 + yf*yf);
              if (j<=je+1)
                pfield->b.x2f(k,j,i) = -(az1 - az)/pcoord->dx1f(i);
            }
          }
        }
      }
      for (int k=ks; k<=ke+1; ++k)
        for (int j=js; j<=je; ++j)
          for (int i=is; i<=ie; ++i)
            if (block_size.nx3 > 1) pfield->b.x3f(k,j,i) = 0.0;
    } else {
      for (int k=ks; k<=ke; ++k)
        for (int j=js; j<=je; ++j)
          for (int i=is; i<=ie+1; ++i)
            pfield->b.x1f(k,j,i) = bx;
      if (block_size.nx2 > 1) {
        for (int k=ks; k<=ke; ++k)
          for (int j=js; j<=je+1; ++j)
            for (int i=is; i<=ie; ++i)
              pfield->b.x2f(k,j,i) = by;
      }
      if (block_size.nx3 > 1) {
        for (int k=ks; k<=ke+1; ++k)
          for (int j=js; j<=je; ++j)
            for (int i=is; i<=ie; ++i)
              pfield->b.x3f(k,j,i) = 0.0;
      }
    }

    pfield->CalculateCellCenteredField(pfield->b,pfield->bcc,pcoord,is,ie,js,je,ks,ke);
    if (NON_BAROTROPIC_EOS) {
      for (int k=ks; k<=ke; ++k)
        for (int j=js; j<=je; ++j)
          for (int i=is; i<=ie; ++i)
            phydro->u(IEN,k,j,i) += 0.5*(SQR(pfield->bcc(IB1,k,j,i))
                                       + SQR(pfield->bcc(IB2,k,j,i))
                                       + SQR(pfield->bcc(IB3,k,j,i)));
    }
  }
  return;
}

//======================================================================================
//! \fn TotalCREnergy : volume-integrated CR energy on this block (for <output> hst)
//======================================================================================
Real TotalCREnergy(MeshBlock *pmb, int iout) {
  Real sum = 0.0;
  AthenaArray<Real> vol;
  vol.NewAthenaArray(pmb->ncells1);
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      pmb->pcoord->CellVolume(k, j, pmb->is, pmb->ie, vol);
      for (int i=pmb->is; i<=pmb->ie; ++i)
        sum += pmb->pcr->u_cr(CRE,k,j,i)*vol(i);
    }
  }
  return sum;
}

//======================================================================================
//! \fn BottleneckHydroInnerX1 : fix gas to the (static) hot background at inner-x1
//======================================================================================
void BottleneckHydroInnerX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
               FaceField &b, Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      for (int i=1; i<=ngh; ++i) {
        prim(IDN,k,j,il-i) = CloudRho(pco->x1v(il-i));
        prim(IVX,k,j,il-i) = vx;
        prim(IVY,k,j,il-i) = vy;
        prim(IVZ,k,j,il-i) = vz;
        if (NON_BAROTROPIC_EOS) prim(IPR,k,j,il-i) = pgas;
      }
    }
  }
  if (MAGNETIC_FIELDS_ENABLED) {
    for (int k=kl; k<=ku; ++k)
      for (int j=jl; j<=ju; ++j)
        for (int i=1; i<=ngh; ++i) b.x1f(k,j,il-i) = 1.0;
    if (pmb->block_size.nx2 > 1)
      for (int k=kl; k<=ku; ++k)
        for (int j=jl; j<=ju+1; ++j)
          for (int i=1; i<=ngh; ++i) b.x2f(k,j,il-i) = 0.0;
    if (pmb->block_size.nx3 > 1)
      for (int k=kl; k<=ku+1; ++k)
        for (int j=jl; j<=ju; ++j)
          for (int i=1; i<=ngh; ++i) b.x3f(k,j,il-i) = 0.0;
  }
}

//======================================================================================
//! \fn BottleneckCRInnerX1 : fixed Ec, reflecting (sign-flipped) Fc at inner-x1
//======================================================================================
void BottleneckCRInnerX1(MeshBlock *pmb, Coordinates *pco, CosmicRay *pcr,
               const AthenaArray<Real> &w, FaceField &b, AthenaArray<Real> &u_cr,
               Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      for (int i=1; i<=ngh; ++i) {
        u_cr(CRE ,k,j,il-i) = ec_left;
        u_cr(CRF1,k,j,il-i) = -u_cr(CRF1,k,j,il);  // opposite sign of last active zone
        u_cr(CRF2,k,j,il-i) = 0.0;
        u_cr(CRF3,k,j,il-i) = 0.0;
      }
    }
  }
}

//======================================================================================
//! \fn ShockHydroInnerX1/OuterX1, ShockCRInnerX1/OuterX1 (iprob=10, Sec 4.2.2)
//  \brief ghost zones fixed to the colliding-flow initial condition on both x1 faces:
//         rho=rho0, v=+vx (inner) / -vx (outer), P=pgas, uniform B||x;
//         Ec=ec0, Fc1=(4/3) v Ec / vmax (REDUCED flux, matching the IC convention).
//======================================================================================
static void ShockHydroGhost(MeshBlock *pmb, AthenaArray<Real> &prim, FaceField &b,
               Real vsign, int i0, int istep,
               int jl, int ju, int kl, int ku, int ngh) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      for (int n=1; n<=ngh; ++n) {
        int i = i0 + istep*n;
        prim(IDN,k,j,i) = rho0;
        prim(IVX,k,j,i) = vsign*vx;
        prim(IVY,k,j,i) = vy;
        prim(IVZ,k,j,i) = vz;
        if (NON_BAROTROPIC_EOS) prim(IPR,k,j,i) = pgas;
      }
    }
  }
  if (MAGNETIC_FIELDS_ENABLED) {
    for (int k=kl; k<=ku; ++k)
      for (int j=jl; j<=ju; ++j)
        for (int n=1; n<=ngh; ++n) b.x1f(k,j,i0+istep*n + (istep>0 ? 1 : 0)) = 1.0;
    if (pmb->block_size.nx2 > 1)
      for (int k=kl; k<=ku; ++k)
        for (int j=jl; j<=ju+1; ++j)
          for (int n=1; n<=ngh; ++n) b.x2f(k,j,i0+istep*n) = 0.0;
    if (pmb->block_size.nx3 > 1)
      for (int k=kl; k<=ku+1; ++k)
        for (int j=jl; j<=ju; ++j)
          for (int n=1; n<=ngh; ++n) b.x3f(k,j,i0+istep*n) = 0.0;
  }
}

void ShockHydroInnerX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
               FaceField &b, Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  ShockHydroGhost(pmb, prim, b, +1.0, il, -1, jl, ju, kl, ku, ngh);
}

void ShockHydroOuterX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
               FaceField &b, Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  ShockHydroGhost(pmb, prim, b, -1.0, iu, +1, jl, ju, kl, ku, ngh);
}

static void ShockCRGhost(AthenaArray<Real> &u_cr, Real vsign, int i0, int istep,
               int jl, int ju, int kl, int ku, int ngh) {
  Real fc1 = (fc_init != 0) ? (4.0/3.0)*(vsign*vx)*ec0_shock/vmax_cr : 0.0;
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      for (int n=1; n<=ngh; ++n) {
        int i = i0 + istep*n;
        u_cr(CRE ,k,j,i) = ec0_shock;
        u_cr(CRF1,k,j,i) = fc1;
        u_cr(CRF2,k,j,i) = 0.0;
        u_cr(CRF3,k,j,i) = 0.0;
      }
    }
  }
}

void ShockCRInnerX1(MeshBlock *pmb, Coordinates *pco, CosmicRay *pcr,
               const AthenaArray<Real> &w, FaceField &b, AthenaArray<Real> &u_cr,
               Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  ShockCRGhost(u_cr, +1.0, il, -1, jl, ju, kl, ku, ngh);
}

void ShockCROuterX1(MeshBlock *pmb, Coordinates *pco, CosmicRay *pcr,
               const AthenaArray<Real> &w, FaceField &b, AthenaArray<Real> &u_cr,
               Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  ShockCRGhost(u_cr, -1.0, iu, +1, jl, ju, kl, ku, ngh);
}

//======================================================================================
//! \fn GradOutflowHydroInnerX1 / OuterX1 : plain outflow copy of gas + face B (inner/outer x1)
//  \brief identical to the built-in OUTFLOW BC (outflow_cc.cpp + outflow_fc.cpp); provided so the
//         CR subsystem can use a user CR BC while the gas keeps standard outflow behavior.
//======================================================================================
void GradOutflowHydroInnerX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
               FaceField &b, Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  for (int n=0; n<(NHYDRO); ++n)
    for (int k=kl; k<=ku; ++k)
      for (int j=jl; j<=ju; ++j)
        for (int i=1; i<=ngh; ++i) prim(n,k,j,il-i) = prim(n,k,j,il);
  if (MAGNETIC_FIELDS_ENABLED) {
    for (int k=kl; k<=ku; ++k)
      for (int j=jl; j<=ju; ++j)
        for (int i=1; i<=ngh; ++i) b.x1f(k,j,(il-i)) = b.x1f(k,j,il);
    for (int k=kl; k<=ku; ++k)
      for (int j=jl; j<=ju+1; ++j)
        for (int i=1; i<=ngh; ++i) b.x2f(k,j,(il-i)) = b.x2f(k,j,il);
    for (int k=kl; k<=ku+1; ++k)
      for (int j=jl; j<=ju; ++j)
        for (int i=1; i<=ngh; ++i) b.x3f(k,j,(il-i)) = b.x3f(k,j,il);
  }
}

void GradOutflowHydroOuterX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim,
               FaceField &b, Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  for (int n=0; n<(NHYDRO); ++n)
    for (int k=kl; k<=ku; ++k)
      for (int j=jl; j<=ju; ++j)
        for (int i=1; i<=ngh; ++i) prim(n,k,j,iu+i) = prim(n,k,j,iu);
  if (MAGNETIC_FIELDS_ENABLED) {
    for (int k=kl; k<=ku; ++k)
      for (int j=jl; j<=ju; ++j)
        for (int i=1; i<=ngh; ++i) b.x1f(k,j,(iu+i+1)) = b.x1f(k,j,(iu+1));
    for (int k=kl; k<=ku; ++k)
      for (int j=jl; j<=ju+1; ++j)
        for (int i=1; i<=ngh; ++i) b.x2f(k,j,(iu+i)) = b.x2f(k,j,iu);
    for (int k=kl; k<=ku+1; ++k)
      for (int j=jl; j<=ju; ++j)
        for (int i=1; i<=ngh; ++i) b.x3f(k,j,(iu+i)) = b.x3f(k,j,iu);
  }
}

//======================================================================================
//! \fn GradOutflowCRInnerX1 / OuterX1 : gradient-preserving CR outflow (inner/outer x1)
//  \brief Ec_ghost(n) = max(Ec_last + n*(Ec_last - Ec_lastm1), TINY)  [linear extrapolation of the
//         interior slope along the face normal, positive-clamped];  Fc_ghost = Fc_last  [plain copy].
//         Keeps the boundary b.grad(Pc) at full interior strength so streaming (v_adv, sigma_adv)
//         does not collapse at the outflow face (Jiang & Oh 2018 Fig. 3).
//======================================================================================
void GradOutflowCRInnerX1(MeshBlock *pmb, Coordinates *pco, CosmicRay *pcr,
               const AthenaArray<Real> &w, FaceField &b, AthenaArray<Real> &u_cr,
               Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      Real slope = u_cr(CRE,k,j,il) - u_cr(CRE,k,j,il+1);   // outward interior slope
      for (int i=1; i<=ngh; ++i) {
        u_cr(CRE ,k,j,il-i) = std::max(u_cr(CRE,k,j,il) + i*slope, CR_EC_TINY);
        u_cr(CRF1,k,j,il-i) = u_cr(CRF1,k,j,il);
        u_cr(CRF2,k,j,il-i) = u_cr(CRF2,k,j,il);
        u_cr(CRF3,k,j,il-i) = u_cr(CRF3,k,j,il);
      }
    }
  }
}

void GradOutflowCROuterX1(MeshBlock *pmb, Coordinates *pco, CosmicRay *pcr,
               const AthenaArray<Real> &w, FaceField &b, AthenaArray<Real> &u_cr,
               Real time, Real dt,
               int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      Real slope = u_cr(CRE,k,j,iu) - u_cr(CRE,k,j,iu-1);   // outward interior slope
      for (int i=1; i<=ngh; ++i) {
        u_cr(CRE ,k,j,iu+i) = std::max(u_cr(CRE,k,j,iu) + i*slope, CR_EC_TINY);
        u_cr(CRF1,k,j,iu+i) = u_cr(CRF1,k,j,iu);
        u_cr(CRF2,k,j,iu+i) = u_cr(CRF2,k,j,iu);
        u_cr(CRF3,k,j,iu+i) = u_cr(CRF3,k,j,iu);
      }
    }
  }
}

//======================================================================================
//! \fn Diffusion : interaction-coefficient (opacity) + streaming-velocity update
//  \brief sigma_diff(0)=parallel-to-B, sigma_diff(1,2)=perpendicular; streaming terms
//         (v_adv, sigma_adv, b_angle) follow Jiang & Oh Eqs. (10),(17).
//======================================================================================
void Diffusion(MeshBlock *pmb, AthenaArray<Real> &u_cr,
               AthenaArray<Real> &prim, AthenaArray<Real> &bcc) {
  CosmicRay *pcr=pmb->pcr;
  int kl=pmb->ks, ku=pmb->ke;
  int jl=pmb->js, ju=pmb->je;
  int il=pmb->is-1, iu=pmb->ie+1;
  if (pmb->block_size.nx2 > 1) { jl -= 1; ju += 1; }
  if (pmb->block_size.nx3 > 1) { kl -= 1; ku += 1; }

  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
#pragma omp simd
      for (int i=il; i<=iu; ++i) {
        pcr->sigma_diff(0,k,j,i) = sigma_par;
        pcr->sigma_diff(1,k,j,i) = sigma_perp;
        pcr->sigma_diff(2,k,j,i) = sigma_perp;
      }
    }
  }

  Real invlim=1.0/pcr->vmax;

  if (MAGNETIC_FIELDS_ENABLED) {
    // First, calculate B_dot_grad_Pc
    for (int k=kl; k<=ku; ++k) {
      for (int j=jl; j<=ju; ++j) {
        pmb->pcoord->CenterWidth1(k,j,il-1,iu+1,pcr->cwidth);
        for (int i=il; i<=iu; ++i) {
          Real distance = 0.5*(pcr->cwidth(i-1) + pcr->cwidth(i+1)) + pcr->cwidth(i);
          Real dprdx=(u_cr(CRE,k,j,i+1) - u_cr(CRE,k,j,i-1))/3.0;
          dprdx /= distance;
          pcr->b_grad_pc(k,j,i) = bcc(IB1,k,j,i) * dprdx;
        }
        pmb->pcoord->CenterWidth2(k,j-1,il,iu,pcr->cwidth1);
        pmb->pcoord->CenterWidth2(k,j,il,iu,pcr->cwidth);
        pmb->pcoord->CenterWidth2(k,j+1,il,iu,pcr->cwidth2);
        for (int i=il; i<=iu; ++i) {
          Real distance = 0.5*(pcr->cwidth1(i) + pcr->cwidth2(i)) + pcr->cwidth(i);
          Real dprdy=(u_cr(CRE,k,j+1,i) - u_cr(CRE,k,j-1,i))/3.0;
          dprdy /= distance;
          pcr->b_grad_pc(k,j,i) += bcc(IB2,k,j,i) * dprdy;
        }
        pmb->pcoord->CenterWidth3(k-1,j,il,iu,pcr->cwidth1);
        pmb->pcoord->CenterWidth3(k,j,il,iu,pcr->cwidth);
        pmb->pcoord->CenterWidth3(k+1,j,il,iu,pcr->cwidth2);
        for (int i=il; i<=iu; ++i) {
          Real distance = 0.5*(pcr->cwidth1(i) + pcr->cwidth2(i)) + pcr->cwidth(i);
          Real dprdz=(u_cr(CRE,k+1,j,i) - u_cr(CRE,k-1,j,i))/3.0;
          dprdz /= distance;
          pcr->b_grad_pc(k,j,i) += bcc(IB3,k,j,i) * dprdz;
        }

        // streaming velocity (down the Pc gradient, along B) and sigma_adv (Eq. 17)
        for (int i=il; i<=iu; ++i) {
          Real pb= bcc(IB1,k,j,i)*bcc(IB1,k,j,i) + bcc(IB2,k,j,i)*bcc(IB2,k,j,i)
                  +bcc(IB3,k,j,i)*bcc(IB3,k,j,i);
          Real inv_sqrt_rho = 1.0/std::sqrt(prim(IDN,k,j,i));
          Real va1 = bcc(IB1,k,j,i)*inv_sqrt_rho;
          Real va2 = bcc(IB2,k,j,i)*inv_sqrt_rho;
          Real va3 = bcc(IB3,k,j,i)*inv_sqrt_rho;
          Real va = std::sqrt(pb/prim(IDN,k,j,i));

          Real dpc_sign = 0.0;
          if (pcr->b_grad_pc(k,j,i) > TINY_NUMBER) dpc_sign = 1.0;
          else if (-pcr->b_grad_pc(k,j,i) > TINY_NUMBER) dpc_sign = -1.0;

          pcr->v_adv(0,k,j,i) = -va1 * dpc_sign;
          pcr->v_adv(1,k,j,i) = -va2 * dpc_sign;
          pcr->v_adv(2,k,j,i) = -va3 * dpc_sign;

          if (va < TINY_NUMBER) {
            pcr->sigma_adv(0,k,j,i) = pcr->max_opacity;
          } else {
            pcr->sigma_adv(0,k,j,i) = std::abs(pcr->b_grad_pc(k,j,i))
                          /(std::sqrt(pb)* va * (1.0 + 1.0/3.0)
                                    * invlim * u_cr(CRE,k,j,i));
          }
          pcr->sigma_adv(1,k,j,i) = pcr->max_opacity;
          pcr->sigma_adv(2,k,j,i) = pcr->max_opacity;

          Real bxby = std::sqrt(bcc(IB1,k,j,i)*bcc(IB1,k,j,i) +
                                bcc(IB2,k,j,i)*bcc(IB2,k,j,i));
          Real btot = std::sqrt(pb);
          if (btot > TINY_NUMBER) {
            pcr->b_angle(0,k,j,i) = bxby/btot;
            pcr->b_angle(1,k,j,i) = bcc(IB3,k,j,i)/btot;
          } else {
            pcr->b_angle(0,k,j,i) = 1.0;
            pcr->b_angle(1,k,j,i) = 0.0;
          }
          if (bxby > TINY_NUMBER) {
            pcr->b_angle(2,k,j,i) = bcc(IB2,k,j,i)/bxby;
            pcr->b_angle(3,k,j,i) = bcc(IB1,k,j,i)/bxby;
          } else {
            pcr->b_angle(2,k,j,i) = 0.0;
            pcr->b_angle(3,k,j,i) = 1.0;
          }
        }
      }
    }
  } else {
    for (int k=kl; k<=ku; ++k) {
      for (int j=jl; j<=ju; ++j) {
        pmb->pcoord->CenterWidth1(k,j,il-1,iu+1,pcr->cwidth);
        for (int i=il; i<=iu; ++i) {
          pcr->sigma_adv(0,k,j,i) = pcr->max_opacity;
          pcr->sigma_adv(1,k,j,i) = pcr->max_opacity;
          pcr->sigma_adv(2,k,j,i) = pcr->max_opacity;
          pcr->v_adv(0,k,j,i) = 0.0;
          pcr->v_adv(1,k,j,i) = 0.0;
          pcr->v_adv(2,k,j,i) = 0.0;
        }
      }
    }
  }
}
