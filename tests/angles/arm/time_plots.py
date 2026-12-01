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
from uvnpy.distances.core import distance_matrix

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
parser.add_argument(
    '-t', '--end-time', type=float, metavar='SECONDS',
    help='Plot from zero to this time, in seconds.',
)
parser.add_argument(
    '--pe-window', type=float, default=5.0, metavar='SECONDS',
    help='Length of the attitude excitation integration window (default: 5 s).',
)
arg = parser.parse_args()
if arg.end_time is not None and (not np.isfinite(arg.end_time) or arg.end_time <= 0):
    parser.error('--end-time must be a finite, positive number.')


def rms(errors):
    """RMS of per-robot error magnitudes over all supplied samples."""
    return np.sqrt(np.mean(np.square(errors)))


# ------------------------------------------------------------------
# Read simulated data
# ------------------------------------------------------------------
t = read_csv_numpy('simu_data/t.csv')
log_num_steps = len(t)

position = read_csv_numpy('simu_data/position.csv').reshape(log_num_steps, -1, 3)
n = position.shape[1]
print(f'Maximum distance pair: {np.max(distance_matrix(position))}')

adjacency = read_csv_numpy('simu_data/adjacency.csv', stop=log_num_steps).reshape(
    log_num_steps, n, n
)[1:].astype(bool)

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

rigidity_val = np.atleast_2d(read_csv_numpy('simu_data/rigidity_val.csv'))

targets = read_json_file('simu_data/targets.jsonlog')
tracking_nodes = targets['tracking_nodes']
targets_ids = targets['alloc']

target_position = read_csv_numpy(
    'simu_data/target_position.csv'
).reshape(log_num_steps, -1, 3)

position_error = np.linalg.norm(estimated_position - position, axis=-1)
E = np.matmul(orientation.swapaxes(2, 3), estimated_orientation)
cos_phi = (np.trace(E, axis1=2, axis2=3) - 1) / 2
orientation_error = np.arccos(np.clip(cos_phi, -1.0, 1.0))

for i in range(n):
    idx = i + 1
    print(f'Position error RMS (robot {idx}): {rms(position_error[:, i])} m')
    print(f'Attitude error RMS (robot {idx}): {rms(orientation_error[:, i])} rad')

plot_end = t[-1]
if arg.end_time is not None:
    plot_end = min(arg.end_time, plot_end)
    log_num_steps = np.searchsorted(t, plot_end, side='right')
    pose_samples = slice(log_num_steps)
    control_samples = slice(log_num_steps - 1)
    t = t[pose_samples]
    position = position[pose_samples]
    orientation = orientation[pose_samples]
    optimal_rotation = optimal_rotation[pose_samples]
    optimal_translation = optimal_translation[pose_samples]
    position_error = position_error[pose_samples]
    orientation_error = orientation_error[pose_samples]
    target_position = target_position[pose_samples]
    control_u = control_u[control_samples]
    linear_vel = linear_vel[control_samples]
    adjacency = adjacency[control_samples]
    control_w = control_w[control_samples]
    rigidity_val = rigidity_val[control_samples]


def save_time_plot(fig, name):
    if arg.end_time is not None:
        for ax in fig.axes:
            ax.set_xlim(0.0, plot_end)
    fig.savefig(f'time_plots/{name}.pdf', bbox_inches='tight')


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

save_time_plot(fig, 'position')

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

save_time_plot(fig, 'optimal_transformation')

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

save_time_plot(fig, 'euler_angles')

# ------------------------------------------------------------------
# Plot pose error in the aligned common frame
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.0))
fig.tight_layout()
fig.subplots_adjust(hspace=0.35)

for ax in axes:
    ax.tick_params(axis='both', which='both', pad=1, labelsize=12)
    ax.set_xlabel(r'$t\ (\mathrm{s})$', fontsize=14, labelpad=0)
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
        end = plot_end
    elif arg.end_time is not None:
        end = min(end, plot_end)
    interval = (t >= start) & (t <= end)
    if start < end and np.any(interval):
        for ax, error in zip(axes, (position_error, orientation_error)):
            inset = ax.inset_axes([0.25, 0.45, 0.6, 0.45])
            inset.plot(t[interval], error[interval], lw=0.9, ds='steps-post')
            inset.set_xlim(start, end)
            inset.locator_params(axis='x', nbins=3)
            inset.set_ylim(0.0, max(1.08 * np.max(error[interval]), 1e-6))
            inset.locator_params(axis='y', nbins=3)
            inset.tick_params(axis='both', labelsize=10, pad=1)
            inset.text(
                0.97, 0.94, 'First second', transform=inset.transAxes,
                ha='right', va='top', fontsize=10,
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1)
            )
            # inset.set_xlabel(r'$t\ (\mathrm{s})$', fontsize=10, labelpad=-2)
            inset.grid(True, alpha=0.35)

save_time_plot(fig, 'pose_error')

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

save_time_plot(fig, 'control_u')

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

save_time_plot(fig, 'control_w')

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
ax.set_xticks(np.linspace(t[0], plot_end, 5))
ax.grid(1)

ax.plot(
    t, np.sqrt(np.square(
        target_position[:, targets_ids] - position[:, tracking_nodes]
    ).sum(axis=-1)),
    lw=2.0, ds='steps-post'
)
# ax.hlines(30.0, t[0], t[-1], ls='--', color='k')
save_time_plot(fig, 'tracking_distance')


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
ax.set_xticks(np.linspace(t[0], plot_end, 5))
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
ax.hlines(0.5, t[0], plot_end, ls='--', color='k', lw=2.0)
ax.text(0.85 * plot_end, 0.53, 'in fov', size=15)

save_time_plot(fig, 'tracking_aiming')

# ------------------------------------------------------------------
# Plot rigidity eigenvalue
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(4.0, 2.0))
fig.tight_layout()
ax.tick_params(axis='both', which='both', pad=1, labelsize=12)
ax.grid(1)

ax.set_xlabel(r'$t\ (\mathrm{s})$', fontsize=14, labelpad=0)
ax.set_xticks(np.linspace(t[0], plot_end, 5))
ax.semilogy(
    t[1:], rigidity_val[:, 0],
    lw=1.5, ds='steps-post', color='C0'
)
ax.set_ylim(1e-4, 1e-2)
ax.set_ylabel(r'$\lambda_8$', fontsize=14, labelpad=5)
ax.set_yticks([1e-4, 1e-3, 1e-2])
# ax.semilogy(
#     t[1:], rigidity_val[:, 1],
#     lw=2.0, ds='steps-post', color='C0', label=r'$\widetilde{\lambda}_8$'
# )

save_time_plot(fig, 'rigidity_val')


# ------------------------------------------------------------------
# Plot instantaneous and windowed attitude excitation
# ------------------------------------------------------------------
if log_num_steps > 1:
    # The initial pose has no corresponding sample in linear_vel.csv.
    positions = position[1:]
    # Match the attitude innovation gains in simu.py.
    k_beta, k_v = 2.0, 2.0
    identity = np.eye(3)
    pe_time = t[1:]
    min_eigenvalue = np.empty((len(pe_time), n))

    # Each plotted time is the start of a complete window [t, t + T].
    window_ends = pe_time + arg.pe_window
    num_windows = np.searchsorted(window_ends, pe_time[-1], side='right')
    window_ends = window_ends[:num_windows]
    end_indices = np.searchsorted(pe_time, window_ends, side='right') - 1
    final_dt = window_ends - pe_time[end_indices]
    dt = np.diff(pe_time)
    window_eigenvalue = np.empty((num_windows, n))
    # optimal_rotation maps the estimation frame into the world frame.
    world_to_aligned = optimal_rotation[1:].swapaxes(1, 2)

    # The aligned matrix is Q* K_world Q*^T, with the same eigenvalues.
    for i in range(n):
        relative = positions - positions[:, i:i+1]
        distances = np.linalg.norm(relative, axis=-1)
        outgoing = adjacency[:, i]
        outgoing_distances = np.where(outgoing, distances, 0.0)
        inverse_distances = np.divide(
            outgoing, distances,
            out=np.zeros_like(distances), where=distances > 0.0,
        )
        bearing_term = outgoing_distances.sum(axis=1)[:, None, None] * identity
        bearing_term -= np.einsum(
            'tj,tja,tjb->tab', inverse_distances, relative, relative,
        )

        velocity = linear_vel[:, i]
        speed_squared = np.sum(velocity**2, axis=-1)
        # ||v||^2 P(v) = ||v||^2 I - v v^T, including at rest.
        velocity_term = speed_squared[:, None, None] * identity
        velocity_term -= velocity[:, :, None] * velocity[:, None, :]
        matrix = k_beta * bearing_term + k_v * velocity_term
        # Clip small negative eigenvalues caused by roundoff.
        min_eigenvalue[:, i] = np.maximum(np.linalg.eigvalsh(matrix)[:, 0], 0.0)

        if num_windows:
            aligned = world_to_aligned @ matrix @ optimal_rotation[1:]
            # Hold each sample until the next timestamp to account for switches.
            cumulative = np.zeros_like(aligned)
            np.cumsum(aligned[:-1] * dt[:, None, None], axis=0, out=cumulative[1:])
            integral = cumulative[end_indices] - cumulative[:num_windows]
            integral += final_dt[:, None, None] * aligned[end_indices]
            window_eigenvalue[:, i] = np.maximum(
                np.linalg.eigvalsh(integral)[:, 0], 0.0
            )

    fig, ax = plt.subplots(figsize=(4.0, 2.0))
    fig.tight_layout()
    ax.tick_params(axis='both', which='both', pad=1, labelsize=12)
    ax.grid(1)

    ax.set_xlabel(r'$t\ (\mathrm{s})$', fontsize=14, labelpad=0)
    ax.set_xticks(np.linspace(t[0], plot_end, 5))
    ax.set_ylabel(r'$\lambda_{\min}(K_i)$', fontsize=14)

    ax.plot(
        t[1:], min_eigenvalue, lw=1.5, ds='steps-post',
        label=[f'{i+1}' for i in range(n)],
    )
    ax.set_ylim(bottom=0.0)
    # ax.legend(
    #     title='Robot', fontsize=8, ncols=1, loc='center right', handlelength=1.0
    # )
    save_time_plot(fig, 'attitude_excitation')

    if num_windows:
        fig, ax = plt.subplots(figsize=(4, 2.0))
        fig.tight_layout()
        ax.tick_params(axis='both', which='both', pad=1, labelsize=12)
        ax.grid(1)

        ax.semilogy(
            pe_time[:num_windows], window_eigenvalue, lw=1.5,
            label=[f'{i+1}' for i in range(n)],
        )
        ax.set_xlabel(r'$t\ (\mathrm{s})$', fontsize=14, labelpad=0)
        ax.set_ylabel(r'$\lambda_{\min}$', fontsize=14)
        ax.set_xticks(np.linspace(t[0], plot_end, 5))
        ax.set_yticks([1e-4, 1e0, 1e4])
        # ax.legend(
        #     title='Robot', fontsize=8, loc='center left', bbox_to_anchor=(1.01, 0.5)
        # )
        save_time_plot(fig, 'attitude_excitation_integral')
    else:
        print(f'Skipping the integrated attitude excitation plot: '
              f'no complete {arg.pe_window:g} s window.')

# plt.show()
