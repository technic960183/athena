<comment>
problem   = 2D anisotropic diffusion along a circular B
reference = Jiang & Oh 2018, arXiv:1712.07117, Sec 4
configure = --prob=cr_jiang_oh -cr -b -omp -hdf5 -h5double
steps     = 13312 (dt = 0.25*dx/vmax = 1.953125e-05); output every 6656 steps

<job>
problem_id = ring

<output1>
file_type   = hdf5
variable    = prim
dcycle      = 6656

<time>
cfl_number = 0.25
nlim       = -1
tlim       = 0.25999999997400003   # 0.26*(1-1e-10): round-off cannot add a tiny extra step
integrator = vl2
xorder     = 2
cr_xorder  = 2
ncycle_out = 6656

<mesh>
nx1    = 256
x1min  = 0.0
x1max  = 2.0
ix1_bc = outflow
ox1_bc = outflow

nx2    = 256
x2min  = 0.0
x2max  = 2.0
ix2_bc = outflow
ox2_bc = outflow

nx3    = 1
x3min  = 0.0
x3max  = 2.0
ix3_bc = periodic
ox3_bc = periodic

num_threads = 16

<meshblock>
nx1 = 64
nx2 = 64
nx3 = 1

<hydro>
gamma = 1.666666667

<cr>
vmax        = 100
max_opacity = 1.0e10
taucell     = 1.0
vflx        = 0
vs_flag     = 0
src_flag    = 0
ec_src_flag = 1

<problem>
sigma      = 100   # vmax*1
sigma_perp = 100000000   # vmax*1e+06
profile    = sector
bfield     = circle
ec_bg      = 10.0
ec_in      = 12.0
r_in       = 0.5
r_out      = 0.7
phi_half   = 0.26179938779914941  # pi/12
dens       = 100000000.0
pgas       = 1.0
