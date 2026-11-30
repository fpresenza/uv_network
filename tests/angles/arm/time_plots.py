#!/usr/bin/env python
# -*- coding: utf-8 -*-

from pathlib import Path

import argparse
import numpy as np
import matplotlib.pyplot as plt
from transformations import unit_vector
from scipy.spatial.transform import Rotation

from uvnpy.toolkit.data import read_csv_numpy, read_json_file
from uvnpy.toolkit.geometry import optimal_rigid_transform

plt.rcParams['text.usetex'] = False
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['mathtext.fontset'] = 'dejavuserif'
plt.rcParams['font.family'] = 'serif'

Path('time_plots').mkdir(exist_ok=True)

parser = argparse.ArgumentParser(description='')
parser.add_argument(
    '-z',
    '--zoom',
    nargs=2,
    type=float,
    default=[-1, -1],
    help='An time interval to zoom in',
)
arg = parser.parse_args()


def rms(e):
    """RMS error over all time steps and robots."""
    squared_norms = np.sum(e**2, axis=-1)
    return np.sqrt(squared_norms.mean())


# ------------------------------------------------------------------
# Read simulated data
# ------------------------------------------------------------------
t = read_csv_numpy('simu_data/t.csv')
log_num_steps = len(t)

position = read_csv_numpy('simu_data/position.csv').reshape(log_num_steps, -1, 3)
n = position.shape[1]

orientation = read_csv_numpy(
    'simu_data/orientation.csv'
).reshape(log_num_steps, n, 3, 3)

estimated_position = read_csv_numpy(
    'simu_data/estimated_position.csv'
).reshape(log_num_steps, n, 3)
estimated_orientation = read_csv_numpy(
    'simu_data/estimated_orientation.csv'
).reshape(log_num_steps, n, 3, 3)

# Remove the common translation and rotation at each sample, as in
# anl/time_plots_2.py. Rotate estimated attitudes by the same rotation.
# No scale alignment is applied, so scale errors remain visible.
optimal_translation = np.empty((log_num_steps, 3))
optimal_rotation = np.empty((log_num_steps, 3, 3))

for k in range(log_num_steps):
    U, v = optimal_rigid_transform(estimated_position[k], position[k])
    optimal_rotation[k] = U
    optimal_translation[k] = v
    estimated_position[k] = estimated_position[k].dot(U.T) + v
    estimated_orientation[k] = np.matmul(U, estimated_orientation[k])

# velocity = read_csv_numpy('simu_data/velocity.csv').reshape(log_num_steps, n, 3)

control_u = read_csv_numpy('simu_data/control_u.csv').reshape(log_num_steps - 1, n, 3)
linear_vel = read_csv_numpy('simu_data/linear_vel.csv').reshape(log_num_steps - 1, n, 3)
control_w = read_csv_numpy('simu_data/control_w.csv').reshape(log_num_steps - 1, n, 3)

rigidity_val = read_csv_numpy('simu_data/rigidity_val.csv')

targets = read_json_file('simu_data/targets.jsonlog')
tracking_nodes = targets['tracking_nodes']
targets_ids = targets['alloc']

target_position = read_csv_numpy(
    'simu_data/target_position.csv'
).reshape(log_num_steps, -1, 3)

# ------------------------------------------------------------------
# Plot positions
# ------------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(9.0, 6.0))
fig.subplots_adjust(
    bottom=0.215,
    top=0.925,
    wspace=0.33,
    right=0.975,
    left=0.18
)

for k, d in enumerate(['x', 'y', 'z']):
    ax[k].tick_params(
        axis='both',       # changes apply to the x-axis
        which='both',      # both major and minor ticks are affected
        pad=1,
        labelsize=9
    )

    ax[k].set_xlabel(r'$t\ (\mathrm{s})$', fontsize=10)
    ax[k].set_ylabel(fr'$p_{{i, {d}}} \ (\rm m)$', fontsize=10)
    ax[k].set_ylim(0.0, 100.0)
    ax[k].grid(1)

    ax[k].plot(t, position[:, :, k], lw=1.0, ds='steps-post')

fig.savefig('time_plots/position.pdf', bbox_inches='tight')

# ------------------------------------------------------------------
# Plot velocities
# ------------------------------------------------------------------
# fig, ax = plt.subplots(3, 1, figsize=(9.0, 6.0))
# fig.subplots_adjust(
#     bottom=0.215,
#     top=0.925,
#     wspace=0.33,
#     right=0.975,
#     left=0.18
# )

# for k, d in enumerate(['x', 'y', 'z']):
#     ax[k].tick_params(
#         axis='both',       # changes apply to the x-axis
#         which='both',      # both major and minor ticks are affected
#         pad=1,
#         labelsize=9
#     )

#     ax[k].set_xlabel(r'$t\ (\mathrm{s})$', fontsize=10)
#     ax[k].set_ylabel(fr'$v_{{i, {d}}} \ (\rm m / s)$', fontsize=10)
#     ax[k].set_ylim(-0.5, 0.5)
#     ax[k].grid(1)

#     ax[k].plot(t, velocity[:, :, k], lw=1.0, ds='steps-post')

# fig.savefig('time_plots/velocity.pdf', bbox_inches='tight')

# ------------------------------------------------------------------
# Plot optimal_transformation
# ------------------------------------------------------------------
fig, ax = plt.subplots(2, 1, figsize=(9.0, 6.0))
fig.subplots_adjust(
    bottom=0.215,
    top=0.925,
    wspace=0.33,
    right=0.975,
    left=0.18
)

# obtain euler angles
euler_angles = np.empty((log_num_steps, 3), dtype=np.float64)
for k in range(log_num_steps):
    euler_angles[k] = Rotation.from_matrix(
        optimal_rotation[k]
    ).as_euler('ZYX', degrees=False)

ax[0].tick_params(
    axis='both',       # changes apply to the x-axis
    which='both',      # both major and minor ticks are affected
    pad=1,
    labelsize=9
)

ax[0].set_xlabel(r'$t\ (\mathrm{s})$', fontsize=10)
ax[0].set_ylabel(r'optimal rotation$(\rm rad)$', fontsize=10)
ax[0].set_ylim(-np.pi, np.pi)
ax[0].grid(1)

ax[0].plot(t, euler_angles[:, 0], lw=1.0, ds='steps-post', label='$yaw$')
ax[0].plot(t, euler_angles[:, 1], lw=1.0, ds='steps-post', label='$pitch$')
ax[0].plot(t, euler_angles[:, 2], lw=1.0, ds='steps-post', label='$roll$')
ax[0].legend(fontsize=8, loc='upper right')

ax[1].tick_params(
    axis='both',       # changes apply to the x-axis
    which='both',      # both major and minor ticks are affected
    pad=1,
    labelsize=9
)

ax[1].set_xlabel(r'$t\ (\rm s)$', fontsize=10)
ax[1].set_ylabel(r'optimal translation $(\rm m)$', fontsize=10)
ax[1].grid(1)

ax[1].plot(t, optimal_translation[:, 0], lw=1.0, ds='steps-post', label='$x$')
ax[1].plot(t, optimal_translation[:, 1], lw=1.0, ds='steps-post', label='$y$')
ax[1].plot(t, optimal_translation[:, 2], lw=1.0, ds='steps-post', label='$z$')
ax[1].legend(fontsize=8, loc='upper right')

fig.savefig('time_plots/optimal_transformation.pdf', bbox_inches='tight')

# ------------------------------------------------------------------
# Plot orientations
# ------------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(9.0, 6.0))
fig.subplots_adjust(
    bottom=0.215,
    top=0.925,
    wspace=0.33,
    right=0.975,
    left=0.18
)

# obtain euler angles
euler_angles = np.empty((log_num_steps, n, 3), dtype=np.float64)
for k in range(log_num_steps):
    euler_angles[k] = Rotation.from_matrix(
        orientation[k]
    ).as_euler('ZYX', degrees=False)

for k, d in enumerate(['yaw', 'pitch', 'roll']):
    ax[k].tick_params(
        axis='both',       # changes apply to the x-axis
        which='both',      # both major and minor ticks are affected
        pad=1,
        labelsize=9
    )

    ax[k].set_xlabel(r'$t\ (\mathrm{s})$', fontsize=10)
    ax[k].set_ylabel(fr'${d} \ (\rm rad)$', fontsize=10)
    ax[k].set_ylim(-np.pi, np.pi)
    ax[k].grid(1)

    ax[k].plot(t, euler_angles[:, :, k], lw=1.0, ds='steps-post')

fig.savefig('time_plots/euler_angles.pdf', bbox_inches='tight')

# ------------------------------------------------------------------
# Plot pose error in the aligned common frame
# ------------------------------------------------------------------
position_error = np.linalg.norm(estimated_position - position, axis=-1)
E = np.matmul(orientation.swapaxes(2, 3), estimated_orientation)
cos_phi = (np.trace(E, axis1=2, axis2=3) - 1) / 2
orientation_error = np.arccos(np.clip(cos_phi, -1.0, 1.0))

print(f'Position error RMS: {rms(position_error)} m')
print(f'Attitude error RMS: {rms(orientation_error)} rad')

fig, axes = plt.subplots(2, 1, figsize=(8.0, 4.0))
fig.tight_layout()
fig.subplots_adjust(hspace=0.35)

for ax in axes:
    ax.tick_params(axis='both', which='both', pad=1, labelsize=12)
    ax.set_xlabel(r'$t\ (\mathrm{s})$', fontsize=12, labelpad=0)
    ax.grid(1)

axes[0].set_ylabel(r'$\|e_i\| (\rm m)$', fontsize=14, labelpad=5)
axes[0].plot(
    t, position_error, lw=0.5, ls='-', ds='steps-post',
    label=[f'{i+1}' for i in range(n)]
)
axes[0].set_ylim(bottom=0.0)
# axes[0].legend(fontsize=8, ncols=min(n, 5), loc='upper right')

axes[1].set_ylabel(r'$\|\xi_i\| \ (\rm rad)$', fontsize=14, labelpad=5)
axes[1].plot(
    t, orientation_error, lw=0.5, ls='-', ds='steps-post',
    label=[f'{i+1}' for i in range(n)]
)
axes[1].set_ylim(bottom=0.0)
# axes[1].legend(fontsize=8, ncols=min(n, 5), loc='upper right')

# Show the initial transient at full logged resolution inside each panel.
start, end = arg.zoom
if start >= 0.0:
    if end == -1:
        end = t[-1]
    interval = (t >= start) & (t <= end)
    if np.any(interval):
        for ax, error in zip(axes, (position_error, orientation_error)):
            inset = ax.inset_axes([0.25, 0.5, 0.6, 0.4])
            inset.plot(t[interval], error[interval], lw=0.9, ds='steps-post')
            inset.set_xlim(start, end)
            inset.locator_params(axis='x', nbins=3)
            inset.set_ylim(0.0, max(1.08 * np.max(error[interval]), 1e-6))
            inset.locator_params(axis='y', nbins=3)
            inset.tick_params(axis='both', labelsize=10, pad=1)
            inset.text(
                0.97, 0.94, 'Transient', transform=inset.transAxes,
                ha='right', va='top', fontsize=10,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1)
            )
            inset.set_xlabel(r'$t\ (\mathrm{s})$', fontsize=10, labelpad=-2)
            inset.grid(True, alpha=0.35)

fig.savefig('time_plots/pose_error.pdf', bbox_inches='tight')

# ------------------------------------------------------------------
# Plot control
# ------------------------------------------------------------------

# Control and velocity logs start at t[1]. Rotate the full camera-frame
# command at each sample. The simulated quadrotor velocity is already global.
control_u_world = (orientation[1:] @ control_u[..., None])[..., 0]

fig, ax = plt.subplots(3, 1, figsize=(9.0, 6.0))
fig.subplots_adjust(
    bottom=0.215,
    top=0.925,
    wspace=0.33,
    right=0.975,
    left=0.18
)

for k, d in enumerate(['x', 'y', 'z']):
    ax[k].tick_params(
        axis='both',       # changes apply to the x-axis
        which='both',      # both major and minor ticks are affected
        pad=1,
        labelsize=9
    )

    ax[k].set_xlabel(r'$t\ (\mathrm{s})$', fontsize=10)
    ax[k].set_ylabel(fr'$v_{{i, {d}}}$ $(\mathrm{{m/s}})$', fontsize=10)
    # ax[k].set_ylim(-1e-4, 1e-4)
    ax[k].grid(1)

    for i in range(n):
        color = f'C{i}'
        commanded, = ax[k].plot(
            t[1:], control_u_world[:, i, k],
            lw=1.0, ls='-', ds='steps-post', color=color,
        )
        actual, = ax[k].plot(
            t[1:], linear_vel[:, i, k],
            lw=1.0, ls='--', ds='steps-post', color=color,
        )
        if k == 0 and i == 0:
            ax[k].legend([commanded, actual], ['Commanded', 'Actual'])

fig.savefig('time_plots/control_u.pdf', bbox_inches='tight')

fig, ax = plt.subplots(3, 1, figsize=(9.0, 6.0))
fig.subplots_adjust(
    bottom=0.215,
    top=0.925,
    wspace=0.33,
    right=0.975,
    left=0.18
)

# convert angular velocity to local frame
for k in range(log_num_steps - 1):
    control_w[k] = np.squeeze(np.matmul(
        control_w[k, :, np.newaxis, :], orientation[k]
    ))

for k, d in enumerate(['x', 'y', 'z']):
    ax[k].tick_params(
        axis='both',       # changes apply to the x-axis
        which='both',      # both major and minor ticks are affected
        pad=1,
        labelsize=9
    )

    ax[k].set_xlabel(r'$t\ (\mathrm{s})$', fontsize=10)
    ax[k].set_ylabel(fr'$\omega_{{i, {d}}} \ (\rm rad / s)$', fontsize=10)
    ax[k].set_ylim(-2.5, 2.5)
    ax[k].grid(1)

    ax[k].plot(t[1:], control_w[:, :, k], lw=1.0, ds='steps-post')

fig.savefig('time_plots/control_w.pdf', bbox_inches='tight')

# ------------------------------------------------------------------
# Plot target tracking metrics
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.0, 3.0))
fig.tight_layout()

ax.tick_params(
    axis='both',       # changes apply to the x-axis
    which='both',      # both major and minor ticks are affected
    pad=1,
    labelsize=3
)

ax.set_xlabel(r'$t\ (\mathrm{s})$', fontsize=15)
ax.set_ylabel(r'$d_{i \tau_i} \ (\rm m)$', fontsize=15)
ax.set_ylim(0.0, 100.0)
ax.set_xticks(np.linspace(t[0], t[-1], 5))
ax.grid(1)

ax.plot(
    t, np.sqrt(np.square(
        target_position[:, targets_ids] - position[:, tracking_nodes]
    ).sum(axis=-1)),
    lw=2.0, ds='steps-post'
)
# ax.hlines(30.0, t[0], t[-1], ls='--', color='k')
fig.savefig('time_plots/tracking_distance.pdf', bbox_inches='tight')


fig, ax = plt.subplots(figsize=(9.0, 2.0))
fig.tight_layout()

ax.tick_params(
    axis='both',       # changes apply to the x-axis
    which='both',      # both major and minor ticks are affected
    pad=1,
    labelsize=15
)

ax.set_xlabel(r'$t\ (\mathrm{s})$', fontsize=15)
ax.set_ylabel(r'$\theta_{i \tau_i}$', fontsize=15)
ax.set_ylim(-1.0, 1.0)
ax.set_xticks(np.linspace(t[0], t[-1], 5))
ax.set_yticks(np.linspace(-1, 1, 5, endpoint=True))
ax.grid(1)

ax.plot(
    t,
    np.sum(
        unit_vector(
            target_position[:, targets_ids] - position[:, tracking_nodes],
            axis=-1
        ) * orientation[:, tracking_nodes, :, 0].swapaxes(0, 1),
        axis=-1
    ),
    lw=2.0, ds='steps-post'
)
ax.hlines(0.5, t[0], t[-1], ls='--', color='k', lw=2.0)
ax.text(0.85 * t[-1], 0.53, 'in fov', size=15)

fig.savefig('time_plots/tracking_aiming.pdf', bbox_inches='tight')

# ------------------------------------------------------------------
# Plot rigidity eigenvalue
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.0, 2.0))
fig.tight_layout()

ax.tick_params(
    axis='both',       # changes apply to the x-axis
    which='both',      # both major and minor ticks are affected
    pad=1,
    labelsize=15
)

ax.set_xlabel(r'$t\ (\mathrm{s})$', fontsize=15)
# ax.set_ylabel(r'$\lambda$', fontsize=10)
# ax.set_ylim(-1e-4, 1e-4)
ax.set_xticks(np.linspace(t[0], t[-1], 5))
ax.grid(1)

ax.semilogy(
    t[1:], rigidity_val[:, 0],
    lw=2.0, ds='steps-post', color='C0', label=r'$\lambda_8$', ls='--'
)
ax.semilogy(
    t[1:], rigidity_val[:, 1],
    lw=2.0, ds='steps-post', color='C0', label=r'$\widetilde{\lambda}_8$'
)
# ax.semilogy(
#     t[1:], rigidity_val[:, 2],
#     lw=1.0, ds='steps-post', color='C1', label=r'$\widetilde{\lambda}_9$'
# )
ax.legend(
    fontsize=15, handlelength=1.5, labelspacing=0.4,
    borderpad=0.2, handletextpad=0.2, framealpha=1.,
    ncol=1, columnspacing=1
)

fig.savefig('time_plots/rigidity_val.pdf', bbox_inches='tight')

# plt.show()
