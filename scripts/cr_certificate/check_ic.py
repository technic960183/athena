#!/usr/bin/env python3
"""Check a smoke or production directory against GAMER's initial conditions.

usage: check_ic.py <ROOT>/<smoke|data>

The formulas below are transcribed from GAMER's CR_Streaming test problem (SetGridIC and
SetBFieldIC), independently of the Athena++ problem generator.  For every run the first
dump is compared with them and every dump is checked for non-finite values.
Needs numpy and h5py; for the 2D runs LD_LIBRARY_PATH must hold the lib directories of
HDF5 and of the Intel runtime (module load intel/oneapi-2023.1.0 hdf5/1.10.6-intel-2023.1.0).
"""
import glob
import os
import sys

import numpy as np

GAMMA = 1.666666667


def expected(run, x, y):
    """primitive variables of run at cell centres (x, y)"""
    L = {'bottleneck': 1000.0, 'blast_diff': 1.0, 'blast_stream': 1.0}.get(run, 2.0)
    if run.startswith('shock'):
        L = 10.0
    xc = yc = 0.5*L
    dx, dy = x - xc, y - yc
    one, zero = np.ones_like(x), np.zeros_like(x)
    q = dict(rho=one, press=one, vel1=zero, vel2=zero, vel3=zero,
             Bcc1=one, Bcc2=zero, Bcc3=zero, Fc1=zero, Fc2=zero, Fc3=zero)

    if run.startswith('tri'):
        d = np.abs(dx)
        q['Ec'] = np.where(d < 1.0, 2.0 - d, 1.0)
    elif run.startswith('gauss') or run.startswith('diff_s') or run == 'diff_moving':
        q['Ec'] = np.exp(-40.0*dx*dx)
        if run == 'diff_moving':
            q['vel1'] = one
    elif run in ('diff_diag', 'stream_diag'):
        q['Ec'] = np.exp(-40.0*(dx*dx + dy*dy))
        q['Bcc1'] = q['Bcc2'] = one/np.sqrt(2.0)
    elif run == 'ring':
        r, phi = np.sqrt(dx*dx + dy*dy), np.arctan2(dy, dx)
        q['Ec'] = np.where((r > 0.5) & (r < 0.7) & (np.abs(phi) < np.pi/12.0), 12.0, 10.0)
        q['rho'] = 1.0e8*one
        dh = L/256
        az = lambda X, Y: -np.sqrt((X - xc)**2 + (Y - yc)**2)
        bx = lambda X: (az(X, y + 0.5*dh) - az(X, y - 0.5*dh))/dh
        by = lambda Y: -(az(x + 0.5*dh, Y) - az(x - 0.5*dh, Y))/dh
        q['Bcc1'] = 0.5*(bx(x - 0.5*dh) + bx(x + 0.5*dh))
        q['Bcc2'] = 0.5*(by(y - 0.5*dh) + by(y + 0.5*dh))
    elif run == 'bottleneck':
        t1 = 1.0 + np.tanh((x - 200.0)/25.0)
        t2 = 1.0 + np.tanh((200.0 - x)/25.0)
        q['rho'] = 0.1 + (1.0 - 0.1)*t1*t2
        q['Ec'] = 1.0e-6*one
    elif run == 'wave':
        q['Ec'] = 20.0 + 10.0*np.sin(np.pi*dx)
    elif run.startswith('shock'):
        ec0 = float(run.split('ec')[1])
        v = np.where(x < xc, 10.0, -10.0)
        q['vel1'] = v
        q['Ec'] = ec0*one
        q['Fc1'] = (4.0/3.0)*v*ec0/100.0
    elif run.startswith('blast'):
        q['Ec'] = np.where(np.sqrt(dx*dx + dy*dy) < 0.02, 100.0, 0.1)
        q['press'] = (GAMMA - 1.0)*2.5*one
    else:
        raise ValueError('unknown run ' + run)
    return q


def read_tab(path):
    with open(path) as f:
        head = f.readline()
        names = f.readline().split()[1:]
    data = np.loadtxt(path, skiprows=2, ndmin=2)
    d = {n: data[:, i] for i, n in enumerate(names)}
    time = float(head.split('time=')[1].split()[0])
    cycle = int(head.split('cycle=')[1].split()[0])
    return d, d['x1v'], np.zeros_like(d['x1v']), time, cycle


def read_athdf(path):
    import h5py
    with h5py.File(path, 'r') as f:
        d, n = {}, 0
        for ds, num in zip(f.attrs['DatasetNames'], f.attrs['NumVariables']):
            for v in range(num):
                d[f.attrs['VariableNames'][n + v].decode()] = f[ds.decode()][v]
            n += num
        x1, x2 = f['x1v'][:], f['x2v'][:]
        time, cycle = float(f.attrs['Time']), int(f.attrs['NumCycles'])
    shape = d['rho'].shape                        # (block, k, j, i)
    x = np.broadcast_to(x1[:, None, None, :], shape)
    y = np.broadcast_to(x2[:, None, :, None], shape)
    return d, x, y, time, cycle


def main(root):
    bad = 0
    print('%-13s %5s %6s %12s %10s  %s' % ('run', 'dumps', 'cycle', 'time', 'IC error', 'status'))
    for rundir in sorted(glob.glob(os.path.join(root, '*'))):
        run = os.path.basename(rundir)
        files = sorted(glob.glob(rundir + '/*.tab') + glob.glob(rundir + '/*.athdf'))
        if not files:
            print('%-13s no output' % run)
            bad += 1
            continue
        issues, err, worst = [], 0.0, ''
        for n, path in enumerate(files):
            read = read_tab if path.endswith('.tab') else read_athdf
            d, x, y, time, cycle = read(path)
            for name in ('rho', 'press', 'vel1', 'Bcc1', 'Ec', 'Fc1'):
                if not np.isfinite(d[name]).all():
                    issues.append('non-finite %s in %s' % (name, os.path.basename(path)))
            if n == 0:
                for name, ref in expected(run, x, y).items():
                    scale = max(1.0, float(np.abs(ref).max()))
                    e = float(np.abs(d[name] - ref).max())/scale
                    if e > err:
                        err, worst = e, name
        if err > 1.0e-11:
            issues.append('IC mismatch in ' + worst)
        bad += bool(issues)
        print('%-13s %5d %6d %12.5e %10.2e  %s' % (run, len(files), cycle, time, err,
                                                  '; '.join(issues[:3]) or 'OK'))
    return int(bad > 0)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
