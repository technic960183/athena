//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file cr_jiang_oh.cpp
//  \brief Two-moment cosmic-ray test problems of Jiang & Oh (2018), arXiv:1712.07117, Sec 4
//
//  Initial conditions and boundaries follow GAMER's test problem
//  src/TestProblem/Hydro/CR_Streaming (cell-centred values, box position, face-centred B)
//
//  (xc, yc) is the centre of the root grid, r^2 = (x-xc)^2 [+ (y-yc)^2 if nx2 > 1]
//
//  <problem>/profile (Ec at t = 0):
//    gaussian : ec_bg + ec_amp*exp(-ec_coef*r^2)                    (Sec 4.1.1/2/4/5)
//    triangle : ec_bg + tri_half - |x-xc| if |x-xc| < tri_half, else ec_bg     (Eq. 20)
//    sector   : ec_in if r_in < r < r_out and |atan2(y-yc,x-xc)| < phi_half, else ec_bg
//               (ring of Eq. 28, or the disk of Sec 4.2.3 with r_in < 0 and phi_half > pi)
//    sine     : ec_bg + ec_amp*sin(2*pi*(x-xc)/wavelength)                  (Sec 4.2.1)
//    uniform  : ec_bg
//
//  Gas: rho = dens, or dens + (dens_cloud-dens)*[1+tanh((x-x0)/w)]*[1+tanh((x0-x)/w)]
//       when dens_cloud > 0 (Sec 4.1.3, Eq. 24); P = pgas, or (gamma-1)*eint if eint > 0;
//       vx = vx, or +vx for x < xc and -vx otherwise when collide = 1 (Sec 4.2.2)
//  Fc: 0, or (4/3)*vx*Ec/vmax in x1 when fc_advect = 1 (u_cr stores the reduced flux Fc/vmax)
//  B : <problem>/bfield = x (1,0,0), diag (1,1,0)/sqrt(2), circle (-(y-yc),x-xc)/r
//
//  <problem>/user_bc, applied to every x1 face whose <mesh> flag is "user":
//    grad_outflow : gas = initial condition, Ec linearly extrapolated from the last two
//                   active cells, Fc copied from the last active cell
//    fixed_ic     : gas and CR = initial condition
//    reservoir    : gas = initial condition, Ec = ec_reservoir, Fc1 = -Fc1(first active
//                   cell), Fc2 = Fc3 = 0 (inner x1 only; Sec 4.1.3)
//
//  Units: <problem>/sigma and sigma_perp are the interaction coefficients parallel and
//  perpendicular to B as used by the code, sigma = vmax*sigma'_paper, kappa = 1/(3*sigma').
//
//  Limitations: Cartesian coordinates, uniform mesh, adiabatic MHD with CR transport; user
//  boundaries exist only on the x1 faces and assume the uniform field along x1; bfield
//  "circle" assumes a 2D mesh.
//========================================================================================

// C headers

// C++ headers
#include <algorithm>  // max
#include <cmath>      // sqrt, exp, tanh, atan2, sin
#include <sstream>    // stringstream
#include <stdexcept>  // runtime_error
#include <string>     // string

// Athena++ headers
#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../bvals/bvals.hpp"
#include "../coordinates/coordinates.hpp"
#include "../cr/cr.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"

namespace {
enum class Profile {gaussian, triangle, sector, sine, uniform};
enum class BField {x, diag, circle};

// problem parameters, set once in Mesh::InitUserMeshData() and read-only afterwards
Profile profile;
BField bfield;
Real sigma_par, sigma_perp;
Real dens, dens_cloud, cloud_x0, cloud_width, pgas, vx0;
int collide, fc_advect;
Real ec_bg, ec_amp, ec_coef, tri_half, ec_in, r_in, r_out, phi_half, wavelength;
Real ec_reservoir;
Real vmax_cr, gm1, xc, yc;
const Real CR_EC_TINY = 1.0e-30;   // floor of the extrapolated ghost Ec

//! initial condition at (x, y); "is2d" includes y in the radius
void InitialState(const Real x, const Real y, const bool is2d,
                  Real *rho, Real *vx, Real *p, Real *ec, Real *fc1) {
  const Real dx = x - xc;
  const Real dy = is2d ? y - yc : 0.0;

  *rho = dens;
  if (dens_cloud > 0.0) {
    const Real t1 = 1.0 + std::tanh((x - cloud_x0)/cloud_width);
    const Real t2 = 1.0 + std::tanh((cloud_x0 - x)/cloud_width);
    *rho = dens + (dens_cloud - dens)*t1*t2;
  }
  *vx = (collide != 0 && !(x < xc)) ? -vx0 : vx0;
  *p  = pgas;

  switch (profile) {
    case Profile::gaussian:
      *ec = ec_bg + ec_amp*std::exp(-ec_coef*(dx*dx + dy*dy));
      break;
    case Profile::triangle: {
      const Real d = std::fabs(dx);
      *ec = (d < tri_half) ? (ec_bg + tri_half) - d : ec_bg;
      break;
    }
    case Profile::sector: {
      const Real r   = std::sqrt(dx*dx + dy*dy);
      const Real phi = std::atan2(dy, dx);
      *ec = (r > r_in && r < r_out && std::fabs(phi) < phi_half) ? ec_in : ec_bg;
      break;
    }
    case Profile::sine:
      *ec = ec_bg + ec_amp*std::sin((2.0*PI/wavelength)*dx);
      break;
    default:
      *ec = ec_bg;
  }

  *fc1 = (fc_advect != 0) ? (4.0/3.0)*(*vx)*(*ec)/vmax_cr : 0.0;
}

//! gas ghost cells = initial condition, uniform B along x1; side = -1 (inner), +1 (outer)
void GasGhostIC(Coordinates *pco, AthenaArray<Real> &prim, FaceField &b, const int side,
                int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      for (int n=1; n<=ngh; ++n) {
        const int i = (side < 0) ? il - n : iu + n;
        Real rho, vx, p, ec, fc1;
        InitialState(pco->x1v(i), pco->x2v(j), false, &rho, &vx, &p, &ec, &fc1);
        prim(IDN,k,j,i) = rho;
        prim(IVX,k,j,i) = vx;
        prim(IVY,k,j,i) = 0.0;
        prim(IVZ,k,j,i) = 0.0;
        prim(IPR,k,j,i) = p;
      }
    }
  }
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      for (int n=1; n<=ngh; ++n)
        b.x1f(k,j,(side < 0) ? il - n : iu + n + 1) = 1.0;
    }
  }
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju+1; ++j) {
      for (int n=1; n<=ngh; ++n)
        b.x2f(k,j,(side < 0) ? il - n : iu + n) = 0.0;
    }
  }
  for (int k=kl; k<=ku+1; ++k) {
    for (int j=jl; j<=ju; ++j) {
      for (int n=1; n<=ngh; ++n)
        b.x3f(k,j,(side < 0) ? il - n : iu + n) = 0.0;
    }
  }
}

void GasInnerX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                Real time, Real dt,
                int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  GasGhostIC(pco, prim, b, -1, il, iu, jl, ju, kl, ku, ngh);
}

void GasOuterX1(MeshBlock *pmb, Coordinates *pco, AthenaArray<Real> &prim, FaceField &b,
                Real time, Real dt,
                int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  GasGhostIC(pco, prim, b, +1, il, iu, jl, ju, kl, ku, ngh);
}

//! linear extrapolation of Ec and copy of Fc from the active cells next to "iref"
void CRGradOutflow(AthenaArray<Real> &u_cr, const int iref, const int side,
                   int jl, int ju, int kl, int ku, int ngh) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      const Real ec_last = u_cr(CRE,k,j,iref);
      const Real ec_prev = u_cr(CRE,k,j,iref-side);
      for (int n=1; n<=ngh; ++n) {
        const int i = iref + side*n;
        u_cr(CRE ,k,j,i) = std::max(ec_last + n*(ec_last - ec_prev), CR_EC_TINY);
        u_cr(CRF1,k,j,i) = u_cr(CRF1,k,j,iref);
        u_cr(CRF2,k,j,i) = u_cr(CRF2,k,j,iref);
        u_cr(CRF3,k,j,i) = u_cr(CRF3,k,j,iref);
      }
    }
  }
}

void CRGradOutflowInnerX1(MeshBlock *pmb, Coordinates *pco, CosmicRay *pcr,
                          const AthenaArray<Real> &w, FaceField &b,
                          AthenaArray<Real> &u_cr, Real time, Real dt,
                          int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  CRGradOutflow(u_cr, il, -1, jl, ju, kl, ku, ngh);
}

void CRGradOutflowOuterX1(MeshBlock *pmb, Coordinates *pco, CosmicRay *pcr,
                          const AthenaArray<Real> &w, FaceField &b,
                          AthenaArray<Real> &u_cr, Real time, Real dt,
                          int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  CRGradOutflow(u_cr, iu, +1, jl, ju, kl, ku, ngh);
}

void CRGhostIC(Coordinates *pco, AthenaArray<Real> &u_cr, const int iref, const int side,
               int jl, int ju, int kl, int ku, int ngh) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      for (int n=1; n<=ngh; ++n) {
        const int i = iref + side*n;
        Real rho, vx, p, ec, fc1;
        InitialState(pco->x1v(i), pco->x2v(j), false, &rho, &vx, &p, &ec, &fc1);
        u_cr(CRE ,k,j,i) = ec;
        u_cr(CRF1,k,j,i) = fc1;
        u_cr(CRF2,k,j,i) = 0.0;
        u_cr(CRF3,k,j,i) = 0.0;
      }
    }
  }
}

void CRFixedInnerX1(MeshBlock *pmb, Coordinates *pco, CosmicRay *pcr,
                    const AthenaArray<Real> &w, FaceField &b,
                    AthenaArray<Real> &u_cr, Real time, Real dt,
                    int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  CRGhostIC(pco, u_cr, il, -1, jl, ju, kl, ku, ngh);
}

void CRFixedOuterX1(MeshBlock *pmb, Coordinates *pco, CosmicRay *pcr,
                    const AthenaArray<Real> &w, FaceField &b,
                    AthenaArray<Real> &u_cr, Real time, Real dt,
                    int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  CRGhostIC(pco, u_cr, iu, +1, jl, ju, kl, ku, ngh);
}

void CRReservoirInnerX1(MeshBlock *pmb, Coordinates *pco, CosmicRay *pcr,
                        const AthenaArray<Real> &w, FaceField &b,
                        AthenaArray<Real> &u_cr, Real time, Real dt,
                        int il, int iu, int jl, int ju, int kl, int ku, int ngh) {
  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      for (int n=1; n<=ngh; ++n) {
        u_cr(CRE ,k,j,il-n) = ec_reservoir;
        u_cr(CRF1,k,j,il-n) = -u_cr(CRF1,k,j,il);
        u_cr(CRF2,k,j,il-n) = 0.0;
        u_cr(CRF3,k,j,il-n) = 0.0;
      }
    }
  }
}

//! interaction coefficients, streaming terms (Eqs. 10 and 17) and B-field angles
void CROpacity(MeshBlock *pmb, AthenaArray<Real> &u_cr,
               AthenaArray<Real> &prim, AthenaArray<Real> &bcc) {
  CosmicRay *pcr = pmb->pcr;
  const bool f2 = pmb->block_size.nx2 > 1;
  const bool f3 = pmb->block_size.nx3 > 1;
  int il = pmb->is-1, iu = pmb->ie+1;
  int jl = pmb->js, ju = pmb->je;
  int kl = pmb->ks, ku = pmb->ke;
  if (f2) { jl -= 1; ju += 1; }
  if (f3) { kl -= 1; ku += 1; }
  const Real invlim = 1.0/pcr->vmax;

  for (int k=kl; k<=ku; ++k) {
    for (int j=jl; j<=ju; ++j) {
      // B.grad(Pc) from central differences
      pmb->pcoord->CenterWidth1(k,j,il-1,iu+1,pcr->cwidth);
      for (int i=il; i<=iu; ++i) {
        const Real distance = 0.5*(pcr->cwidth(i-1) + pcr->cwidth(i+1)) + pcr->cwidth(i);
        pcr->b_grad_pc(k,j,i) = bcc(IB1,k,j,i)
                                *((u_cr(CRE,k,j,i+1) - u_cr(CRE,k,j,i-1))/3.0/distance);
      }
      if (f2) {
        pmb->pcoord->CenterWidth2(k,j-1,il,iu,pcr->cwidth1);
        pmb->pcoord->CenterWidth2(k,j,il,iu,pcr->cwidth);
        pmb->pcoord->CenterWidth2(k,j+1,il,iu,pcr->cwidth2);
        for (int i=il; i<=iu; ++i) {
          const Real distance = 0.5*(pcr->cwidth1(i) + pcr->cwidth2(i)) + pcr->cwidth(i);
          pcr->b_grad_pc(k,j,i) += bcc(IB2,k,j,i)
                                   *((u_cr(CRE,k,j+1,i) - u_cr(CRE,k,j-1,i))/3.0/distance);
        }
      }
      if (f3) {
        pmb->pcoord->CenterWidth3(k-1,j,il,iu,pcr->cwidth1);
        pmb->pcoord->CenterWidth3(k,j,il,iu,pcr->cwidth);
        pmb->pcoord->CenterWidth3(k+1,j,il,iu,pcr->cwidth2);
        for (int i=il; i<=iu; ++i) {
          const Real distance = 0.5*(pcr->cwidth1(i) + pcr->cwidth2(i)) + pcr->cwidth(i);
          pcr->b_grad_pc(k,j,i) += bcc(IB3,k,j,i)
                                   *((u_cr(CRE,k+1,j,i) - u_cr(CRE,k-1,j,i))/3.0/distance);
        }
      }

      for (int i=il; i<=iu; ++i) {
        pcr->sigma_diff(0,k,j,i) = sigma_par;
        pcr->sigma_diff(1,k,j,i) = sigma_perp;
        pcr->sigma_diff(2,k,j,i) = sigma_perp;

        const Real b1 = bcc(IB1,k,j,i), b2 = bcc(IB2,k,j,i), b3 = bcc(IB3,k,j,i);
        const Real pb = b1*b1 + b2*b2 + b3*b3;
        const Real btot = std::sqrt(pb);
        const Real bxby = std::sqrt(b1*b1 + b2*b2);
        const Real inv_sqrt_rho = 1.0/std::sqrt(prim(IDN,k,j,i));
        const Real va = btot*inv_sqrt_rho;
        const Real bgp = pcr->b_grad_pc(k,j,i);

        Real dpc_sign = 0.0;
        if (bgp > TINY_NUMBER) dpc_sign = 1.0;
        else if (-bgp > TINY_NUMBER) dpc_sign = -1.0;
        pcr->v_adv(0,k,j,i) = -b1*inv_sqrt_rho*dpc_sign;
        pcr->v_adv(1,k,j,i) = -b2*inv_sqrt_rho*dpc_sign;
        pcr->v_adv(2,k,j,i) = -b3*inv_sqrt_rho*dpc_sign;

        if (va > TINY_NUMBER && u_cr(CRE,k,j,i) > TINY_NUMBER) {
          pcr->sigma_adv(0,k,j,i) = std::abs(bgp)
                                    /(btot*va*(4.0/3.0)*invlim*u_cr(CRE,k,j,i));
        } else {
          pcr->sigma_adv(0,k,j,i) = pcr->max_opacity;
        }
        pcr->sigma_adv(1,k,j,i) = pcr->max_opacity;
        pcr->sigma_adv(2,k,j,i) = pcr->max_opacity;

        if (btot > TINY_NUMBER) {
          pcr->b_angle(0,k,j,i) = bxby/btot;
          pcr->b_angle(1,k,j,i) = b3/btot;
        } else {
          pcr->b_angle(0,k,j,i) = 1.0;
          pcr->b_angle(1,k,j,i) = 0.0;
        }
        if (bxby > TINY_NUMBER) {
          pcr->b_angle(2,k,j,i) = b2/bxby;
          pcr->b_angle(3,k,j,i) = b1/bxby;
        } else {
          pcr->b_angle(2,k,j,i) = 0.0;
          pcr->b_angle(3,k,j,i) = 1.0;
        }
      }
    }
  }
}

//! volume-integrated Ec, for the history output
Real TotalCREnergy(MeshBlock *pmb, int iout) {
  Real sum = 0.0;
  AthenaArray<Real> vol(pmb->ncells1);
  for (int k=pmb->ks; k<=pmb->ke; ++k) {
    for (int j=pmb->js; j<=pmb->je; ++j) {
      pmb->pcoord->CellVolume(k, j, pmb->is, pmb->ie, vol);
      for (int i=pmb->is; i<=pmb->ie; ++i)
        sum += pmb->pcr->u_cr(CRE,k,j,i)*vol(i);
    }
  }
  return sum;
}

void Fatal(const std::string &what) {
  std::stringstream msg;
  msg << "### FATAL ERROR in cr_jiang_oh.cpp" << std::endl << what << std::endl;
  ATHENA_ERROR(msg);
}
} // namespace

//========================================================================================
//! \fn void Mesh::InitUserMeshData(ParameterInput *pin)
//  \brief read the problem parameters and enroll the boundaries and history output
//========================================================================================
void Mesh::InitUserMeshData(ParameterInput *pin) {
  if (!CR_ENABLED || !MAGNETIC_FIELDS_ENABLED || !NON_BAROTROPIC_EOS)
    Fatal("configure with -cr -b and an adiabatic EOS");

  const std::string prof = pin->GetString("problem", "profile");
  if      (prof == "gaussian") profile = Profile::gaussian;
  else if (prof == "triangle") profile = Profile::triangle;
  else if (prof == "sector")   profile = Profile::sector;
  else if (prof == "sine")     profile = Profile::sine;
  else if (prof == "uniform")  profile = Profile::uniform;
  else
    Fatal("unknown <problem>/profile = " + prof);

  const std::string field = pin->GetString("problem", "bfield");
  if      (field == "x")      bfield = BField::x;
  else if (field == "diag")   bfield = BField::diag;
  else if (field == "circle") bfield = BField::circle;
  else
    Fatal("unknown <problem>/bfield = " + field);

  sigma_par  = pin->GetReal("problem", "sigma");
  sigma_perp = pin->GetReal("problem", "sigma_perp");

  dens        = pin->GetReal("problem", "dens");
  dens_cloud  = pin->GetOrAddReal("problem", "dens_cloud", 0.0);
  if (dens_cloud > 0.0) {
    cloud_x0    = pin->GetReal("problem", "cloud_x0");
    cloud_width = pin->GetReal("problem", "cloud_width");
  }
  gm1 = pin->GetReal("hydro", "gamma") - 1.0;
  const Real eint = pin->GetOrAddReal("problem", "eint", 0.0);
  pgas      = (eint > 0.0) ? gm1*eint : pin->GetReal("problem", "pgas");
  vx0       = pin->GetOrAddReal("problem", "vx", 0.0);
  collide   = pin->GetOrAddInteger("problem", "collide", 0);
  fc_advect = pin->GetOrAddInteger("problem", "fc_advect", 0);

  ec_bg = pin->GetReal("problem", "ec_bg");
  if (profile == Profile::gaussian) {
    ec_amp  = pin->GetReal("problem", "ec_amp");
    ec_coef = pin->GetReal("problem", "ec_coef");
  } else if (profile == Profile::triangle) {
    tri_half = pin->GetReal("problem", "tri_half");
  } else if (profile == Profile::sector) {
    ec_in    = pin->GetReal("problem", "ec_in");
    r_in     = pin->GetReal("problem", "r_in");
    r_out    = pin->GetReal("problem", "r_out");
    phi_half = pin->GetReal("problem", "phi_half");
  } else if (profile == Profile::sine) {
    ec_amp     = pin->GetReal("problem", "ec_amp");
    wavelength = pin->GetReal("problem", "wavelength");
  }

  vmax_cr = pin->GetReal("cr", "vmax");
  xc = 0.5*(mesh_size.x1min + mesh_size.x1max);
  yc = 0.5*(mesh_size.x2min + mesh_size.x2max);

  const bool user_in  = mesh_bcs[BoundaryFace::inner_x1] == BoundaryFlag::user;
  const bool user_out = mesh_bcs[BoundaryFace::outer_x1] == BoundaryFlag::user;
  if (user_in || user_out) {
    const std::string bc = pin->GetString("problem", "user_bc");
    CRBoundaryFunc cr_in = nullptr, cr_out = nullptr;
    if (bc == "grad_outflow") {
      cr_in  = CRGradOutflowInnerX1;
      cr_out = CRGradOutflowOuterX1;
    } else if (bc == "fixed_ic") {
      cr_in  = CRFixedInnerX1;
      cr_out = CRFixedOuterX1;
    } else if (bc == "reservoir" && !user_out) {
      ec_reservoir = pin->GetReal("problem", "ec_reservoir");
      cr_in = CRReservoirInnerX1;
    } else {
      Fatal("unsupported <problem>/user_bc = " + bc);
    }
    if (user_in) {
      EnrollUserBoundaryFunction(BoundaryFace::inner_x1, GasInnerX1);
      EnrollUserCRBoundaryFunction(BoundaryFace::inner_x1, cr_in);
    }
    if (user_out) {
      EnrollUserBoundaryFunction(BoundaryFace::outer_x1, GasOuterX1);
      EnrollUserCRBoundaryFunction(BoundaryFace::outer_x1, cr_out);
    }
  }

  AllocateUserHistoryOutput(1);
  EnrollUserHistoryOutput(0, TotalCREnergy, "Ec");
}

void MeshBlock::InitUserMeshBlockData(ParameterInput *pin) {
  pcr->EnrollOpacityFunction(CROpacity);
}

//========================================================================================
//! \fn void MeshBlock::ProblemGenerator(ParameterInput *pin)
//  \brief set the initial condition
//========================================================================================
void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  const bool is2d = pmy_mesh->mesh_size.nx2 > 1;

  // face-centred B with |B| = 1; "circle" is the discrete curl of Az = -r (div B = 0)
  Real bx = 1.0, by = 0.0;
  if (bfield == BField::diag) {
    bx = 1.0/std::sqrt(2.0);
    by = 1.0/std::sqrt(2.0);
  }
  auto az = [](Real x, Real y) { return -std::sqrt(SQR(x - xc) + SQR(y - yc)); };
  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
      for (int i=is; i<=ie+1; ++i) {
        const Real x = pcoord->x1f(i);
        pfield->b.x1f(k,j,i) = (bfield == BField::circle)
            ? (az(x, pcoord->x2f(j+1)) - az(x, pcoord->x2f(j)))/pcoord->dx2f(j) : bx;
      }
    }
  }
  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je+1; ++j) {
      for (int i=is; i<=ie; ++i) {
        const Real y = pcoord->x2f(j);
        pfield->b.x2f(k,j,i) = (bfield == BField::circle)
            ? -(az(pcoord->x1f(i+1), y) - az(pcoord->x1f(i), y))/pcoord->dx1f(i) : by;
      }
    }
  }
  for (int k=ks; k<=ke+1; ++k) {
    for (int j=js; j<=je; ++j) {
      for (int i=is; i<=ie; ++i)
        pfield->b.x3f(k,j,i) = 0.0;
    }
  }
  pfield->CalculateCellCenteredField(pfield->b,pfield->bcc,pcoord,is,ie,js,je,ks,ke);

  for (int k=ks; k<=ke; ++k) {
    for (int j=js; j<=je; ++j) {
      for (int i=is; i<=ie; ++i) {
        Real rho, vx, p, ec, fc1;
        InitialState(pcoord->x1v(i), pcoord->x2v(j), is2d, &rho, &vx, &p, &ec, &fc1);
        phydro->u(IDN,k,j,i) = rho;
        phydro->u(IM1,k,j,i) = rho*vx;
        phydro->u(IM2,k,j,i) = 0.0;
        phydro->u(IM3,k,j,i) = 0.0;
        phydro->u(IEN,k,j,i) = p/gm1 + 0.5*rho*vx*vx
                               + 0.5*(SQR(pfield->bcc(IB1,k,j,i))
                                      + SQR(pfield->bcc(IB2,k,j,i))
                                      + SQR(pfield->bcc(IB3,k,j,i)));
        pcr->u_cr(CRE ,k,j,i) = ec;
        pcr->u_cr(CRF1,k,j,i) = fc1;
        pcr->u_cr(CRF2,k,j,i) = 0.0;
        pcr->u_cr(CRF3,k,j,i) = 0.0;
      }
    }
  }

  // the transport step reads sigma_diff in every cell, the opacity function sets fewer
  for (int k=0; k<ncells3; ++k) {
    for (int j=0; j<ncells2; ++j) {
      for (int i=0; i<ncells1; ++i) {
        pcr->sigma_diff(0,k,j,i) = sigma_par;
        pcr->sigma_diff(1,k,j,i) = sigma_perp;
        pcr->sigma_diff(2,k,j,i) = sigma_perp;
      }
    }
  }
}
