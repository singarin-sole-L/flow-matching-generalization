import numpy as np
import torch
import matplotlib.pyplot as plt


def smooth_curve_ma(y, window: int = 201, pad_mode: str = "reflect"):
    y = np.asarray(y, dtype=np.float64)

    if window < 2 or len(y) < window:
        return y

    if window % 2 == 0:
        window += 1

    pad = window // 2
    ypad = np.pad(y, (pad, pad), mode=pad_mode)
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(ypad, kernel, mode="valid")


def plot_loss(losses, title: str = "", window: int = 201, save_path: str | None = None):
    y = np.asarray(losses, dtype=np.float64)
    ys = smooth_curve_ma(y, window=window)

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(y, alpha=0.25, linewidth=1.0)
    ax.plot(ys, alpha=0.9, linewidth=2.0)
    ax.set_title(title)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.grid(True, alpha=0.2)

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=160)

    return fig


def plot_samples(x_train_np, sample_dict: dict, save_path: str | None = None):
    ncols = len(sample_dict) + 1
    fig, axs = plt.subplots(1, ncols, figsize=(4 * ncols, 4))

    axs[0].scatter(x_train_np[:, 0], x_train_np[:, 1], s=22, alpha=0.9)
    axs[0].set_title("train")

    for ax, (name, samples) in zip(axs[1:], sample_dict.items()):
        arr = samples.detach().cpu().numpy()
        ax.scatter(arr[:, 0], arr[:, 1], s=6, alpha=0.6)
        ax.set_title(name)

    for ax in axs:
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.2)

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=160)

    return fig


@torch.no_grad()
def grid_eval_np(velocity_fn, t0: float, gl: float, n: int, device):
    xs = np.linspace(-gl, gl, n, dtype=np.float32)
    ys = np.linspace(-gl, gl, n, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)

    grid = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1)
    xg = torch.tensor(grid, device=device)
    t = torch.full((xg.shape[0],), float(t0), device=device)

    v = velocity_fn(xg, t).detach().cpu().numpy()
    vx = v[:, 0].reshape(n, n)
    vy = v[:, 1].reshape(n, n)
    speed = np.sqrt(vx * vx + vy * vy)

    return xs, ys, xx, yy, vx, vy, speed


def export_field_and_speed(velocity_fn, t0: float, data_points, output_prefix: str, device, gl=4.0, nq=24, nh=160):
    xs, ys, xx, yy, vx, vy, _ = grid_eval_np(velocity_fn, t0, gl, nq, device)
    xs2, ys2, _, _, _, _, speed = grid_eval_np(velocity_fn, t0, gl, nh, device)

    fig1, ax1 = plt.subplots(figsize=(4, 4))
    ax1.quiver(xx, yy, vx, vy, angles="xy", scale_units="xy", scale=None, width=0.003)
    ax1.scatter(data_points[:, 0], data_points[:, 1], s=8, c="black", alpha=0.9)
    ax1.set_xlim(-gl, gl)
    ax1.set_ylim(-gl, gl)
    ax1.set_aspect("equal")
    ax1.axis("off")
    fig1.savefig(f"{output_prefix}_field.png", bbox_inches="tight", pad_inches=0.02, dpi=160)
    plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(4, 4))
    ax2.imshow(speed, origin="lower", extent=[-gl, gl, -gl, gl])
    ax2.scatter(data_points[:, 0], data_points[:, 1], s=8, c="white", alpha=0.9, edgecolors="black", linewidths=0.3)
    ax2.set_xlim(-gl, gl)
    ax2.set_ylim(-gl, gl)
    ax2.set_aspect("equal")
    ax2.axis("off")
    fig2.savefig(f"{output_prefix}_speed.png", bbox_inches="tight", pad_inches=0.02, dpi=160)
    plt.close(fig2)
