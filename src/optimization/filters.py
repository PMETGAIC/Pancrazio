import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from arslabrobotics.filters import (
    ButterworthFilter,
    Chebysev1Filter,
    Chebysev2Filter,
)


def _f(v):
    return float(v) if v not in ("", None) else np.nan


def _resolve_run_path(path: Path) -> Path:
    p = Path(path)
    if not p.exists():
        repo_root = Path(__file__).resolve().parents[2]
        candidate = repo_root / p
        if candidate.exists():
            p = candidate
    return p / f"{p.name}.csv" if p.is_dir() else p


def load_run(path: Path):
    csv_path = _resolve_run_path(Path(path))
    with csv_path.open("r", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        rows = [r for r in reader if r]
    if not rows:
        raise ValueError(f"Nessuna riga di dati trovata in {csv_path}")
    t_idx = header.index("t_s") if "t_s" in header else 0
    t = np.array([_f(r[t_idx]) for r in rows], dtype=float)
    return t - t[0], header, rows


def get_kp(header, rows, kp_idx: int):
    x_key, y_key = f"kp{kp_idx}_x", f"kp{kp_idx}_y"
    if x_key in header and y_key in header:
        ix, iy = header.index(x_key), header.index(y_key)
    else:
        start = 2 if (len(header) > 1 and header[1] == "frame_idx") else 1
        end_trim = 1 if (header and header[-1] == "tag") else 0
        max_vals = max((len(r) - start - end_trim for r in rows), default=0)
        n_kpts = max_vals // 3 if max_vals >= 3 else max_vals // 2
        if kp_idx < 0 or kp_idx >= n_kpts:
            raise IndexError(
                f"kp_idx={kp_idx} fuori range (disponibili: 0..{max(n_kpts - 1, 0)})"
            )
        ix = start + 2 * kp_idx
        iy = start + 2 * kp_idx + 1

    x = np.array([_f(r[ix]) if ix < len(r) else np.nan for r in rows], dtype=float)
    y = np.array([_f(r[iy]) if iy < len(r) else np.nan for r in rows], dtype=float)
    return x, y


def _plot_triplet(
    fig,
    axes,
    tv: np.ndarray,
    xv: np.ndarray,
    yv: np.ndarray,
    fs: float,
    kp_idx: int,
    prefix: str = "",
    raw: tuple[np.ndarray, np.ndarray] | None = None,
    fcut: float | None = None,
) -> dict:
    tag = f"[{prefix}] " if prefix else ""

    freqs = np.fft.rfftfreq(len(tv), d=1.0 / fs)
    fx = np.abs(np.fft.rfft(xv - np.mean(xv))) / len(tv)
    fy = np.abs(np.fft.rfft(yv - np.mean(yv))) / len(tv)

    if raw is not None:
        rx, ry = raw
        axes[0].plot(tv, rx, color="tab:blue", alpha=0.25, lw=0.8, label="raw x")
        axes[0].plot(tv, ry, color="tab:orange", alpha=0.25, lw=0.8, label="raw y")
    (line_x,) = axes[0].plot(tv, xv, color="tab:blue", label="x", lw=1.1)
    (line_y,) = axes[0].plot(tv, yv, color="tab:orange", label="y", lw=1.1)
    axes[0].set(title=f"{tag}KP {kp_idx} nel tempo", xlabel="t [s]", ylabel="px")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    sc = axes[1].scatter(xv, yv, c=tv, cmap="viridis", s=8)
    axes[1].invert_yaxis()
    axes[1].set(
        title=f"{tag}Traiettoria 2D KP {kp_idx}", xlabel="x [px]", ylabel="y [px]"
    )
    axes[1].set_aspect("equal", adjustable="datalim")
    fig.colorbar(sc, ax=axes[1], label="t [s]")
    axes[1].grid(True, alpha=0.3)

    (fft_x_line,) = axes[2].semilogy(freqs[1:], fx[1:], label="FFT x", lw=1)
    (fft_y_line,) = axes[2].semilogy(freqs[1:], fy[1:], label="FFT y", lw=1)
    vline = None
    if fcut is not None:
        vline = axes[2].axvline(
            fcut, color="red", ls="--", lw=1, label=f"fc={fcut:.2f} Hz"
        )
    axes[2].set(
        title=f"{tag}Spettro (Nyquist={fs / 2:.1f} Hz)",
        xlabel="Hz",
        ylabel="ampiezza",
    )
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    return {
        "axes": axes,
        "line_x": line_x,
        "line_y": line_y,
        "scatter": sc,
        "fft_x": fft_x_line,
        "fft_y": fft_y_line,
        "vline": vline,
    }


def _update_triplet(
    artists: dict,
    tv: np.ndarray,
    xv: np.ndarray,
    yv: np.ndarray,
    fcut: float,
) -> None:
    axes = artists["axes"]
    artists["line_x"].set_ydata(xv)
    artists["line_y"].set_ydata(yv)
    axes[0].relim()
    axes[0].autoscale_view()

    artists["scatter"].set_offsets(np.column_stack([xv, yv]))
    axes[1].relim()
    axes[1].autoscale_view()

    fx = np.abs(np.fft.rfft(xv - np.mean(xv))) / len(tv)
    fy = np.abs(np.fft.rfft(yv - np.mean(yv))) / len(tv)
    artists["fft_x"].set_ydata(fx[1:])
    artists["fft_y"].set_ydata(fy[1:])
    if artists["vline"] is not None:
        artists["vline"].set_xdata([fcut, fcut])
        artists["vline"].set_label(f"fc={fcut:.2f} Hz")
        axes[2].legend(fontsize=8)
    axes[2].relim()
    axes[2].autoscale_view()


def plot_run(run_path, kp_idx=120, show=True):

    t, header, rows = load_run(Path(run_path))
    x, y = get_kp(header, rows, kp_idx)

    if len(t) < 2:
        raise ValueError("Servono almeno 2 campioni temporali per l'analisi")

    dt = np.diff(t)
    fs = 1.0 / np.median(dt)
    print(
        f"N={len(t)} | T={t[-1]:.2f}s | fs={fs:.2f} Hz | jitter(std)={np.std(dt) * 1000:.2f} ms"
    )

    valid = np.isfinite(x) & np.isfinite(y)
    tv, xv, yv = t[valid], x[valid], y[valid]
    if len(tv) < 2:
        raise ValueError(f"Meno di 2 campioni validi per il keypoint {kp_idx}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    _plot_triplet(fig, axes, tv, xv, yv, fs, kp_idx, prefix="raw")
    fig.suptitle(f"Segnale raw - KP {kp_idx}")
    plt.tight_layout()
    if show:
        plt.show()
    return fig


def apply_filter(flt, signal: np.ndarray) -> np.ndarray:
    return np.array([flt.evaluate(float(v)) for v in signal], dtype=float)


def build_filters(
    fs: float,
    order: int = 2,
    fcut: float = 4.0,
    ripple: float = 1.0,
    att: float = 20.0,
) -> dict:
    fc = float(np.clip(fcut, 0.1, 0.49 * fs))
    return {
        "butter": lambda: ButterworthFilter(order, "lowpass", fc, fs),
        "cheb1": lambda: Chebysev1Filter(order, "lowpass", ripple, fc, fs),
        "cheb2": lambda: Chebysev2Filter(order, "lowpass", att, fc, fs),
    }


def _disable_arrow_nav_keys() -> None:
    for param, key in (("keymap.back", "left"), ("keymap.forward", "right")):
        keys = plt.rcParams.get(param, [])
        if key in keys:
            plt.rcParams[param] = [k for k in keys if k != key]


def compare_filters(
    run_path,
    kp_idx: int = 120,
    order: int = 2,
    fcut: float = 4.0,
    ripple: float = 0.2,
    att: float = 40.0,
    step_hz: float = 0.25,
    show: bool = True,
):
    t, header, rows = load_run(Path(run_path))
    x, y = get_kp(header, rows, kp_idx)

    if len(t) < 2:
        raise ValueError("Servono almeno 2 campioni temporali per l'analisi")

    dt = np.diff(t)
    fs = 1.0 / np.median(dt)
    min_fc, max_fc = 0.1, round(0.49 * fs, 2)
    min_ord, max_ord = 1, 10
    fc = float(np.clip(fcut, min_fc, max_fc))
    order = int(np.clip(order, min_ord, max_ord))

    valid = np.isfinite(x) & np.isfinite(y)
    tv, xv, yv = t[valid], x[valid], y[valid]
    if len(tv) < 2:
        raise ValueError(f"Meno di 2 campioni validi per il keypoint {kp_idx}")

    _disable_arrow_nav_keys()

    factories = build_filters(fs, order=order, fcut=fc, ripple=ripple, att=att)
    results, artists_by_name = {}, {}

    fig, axes = plt.subplots(len(factories), 3, figsize=(15, 4.0 * len(factories)))
    for row_idx, (name, make_flt) in enumerate(factories.items()):
        fx_sig = apply_filter(make_flt(), xv)
        fy_sig = apply_filter(make_flt(), yv)
        results[name] = (fx_sig, fy_sig)
        rmse_x = np.sqrt(np.mean((fx_sig - xv) ** 2))
        rmse_y = np.sqrt(np.mean((fy_sig - yv) ** 2))
        jitter_x, jitter_y = np.std(np.diff(fx_sig, 2)), np.std(np.diff(fy_sig, 2))
        print(
            f"[{name:6s}] order={order} fc={fc:.2f}Hz | "
            f"RMSE(x,y)=({rmse_x:.2f}, {rmse_y:.2f}) px | "
            f"smoothness std(d2)=({jitter_x:.2f}, {jitter_y:.2f})"
        )
        artists_by_name[name] = _plot_triplet(
            fig,
            axes[row_idx],
            tv,
            fx_sig,
            fy_sig,
            fs,
            kp_idx,
            prefix=name,
            raw=(xv, yv),
            fcut=fc,
        )

    def _title(curr_fc: float, curr_ord: int) -> str:
        return (
            f"Filtri low-pass - KP {kp_idx} "
            f"(order={curr_ord}, fc={curr_fc:.2f} Hz, ripple={ripple} dB, att={att} dB) "
            f"[←/→: ±{step_hz:g} Hz | Shift+←/→: ±{4 * step_hz:g} Hz | ↑/↓: order ±1]"
        )

    state = {"fc": fc, "order": order}

    def update_filters(new_fc: float, new_ord: int) -> None:
        clamped_fc = round(float(np.clip(new_fc, min_fc, max_fc)), 4)
        clamped_ord = int(np.clip(new_ord, min_ord, max_ord))
        if np.isclose(clamped_fc, state["fc"]) and clamped_ord == state["order"]:
            return
        state["fc"], state["order"] = clamped_fc, clamped_ord
        new_factories = build_filters(
            fs, order=clamped_ord, fcut=clamped_fc, ripple=ripple, att=att
        )
        print(f"--- order = {clamped_ord} | fc = {clamped_fc:.2f} Hz ---")
        for name, make_flt in new_factories.items():
            fx_sig = apply_filter(make_flt(), xv)
            fy_sig = apply_filter(make_flt(), yv)
            results[name] = (fx_sig, fy_sig)
            rmse_x = np.sqrt(np.mean((fx_sig - xv) ** 2))
            rmse_y = np.sqrt(np.mean((fy_sig - yv) ** 2))
            jitter_x, jitter_y = np.std(np.diff(fx_sig, 2)), np.std(np.diff(fy_sig, 2))
            print(
                f"[{name:6s}] order={clamped_ord} fc={clamped_fc:.2f}Hz | "
                f"RMSE(x,y)=({rmse_x:.2f}, {rmse_y:.2f}) px | "
                f"smoothness std(d2)=({jitter_x:.2f}, {jitter_y:.2f})"
            )
            _update_triplet(artists_by_name[name], tv, fx_sig, fy_sig, clamped_fc)
        fig.suptitle(_title(clamped_fc, clamped_ord))
        fig.canvas.draw_idle()

    def on_key(event) -> None:
        if event.key == "right":
            update_filters(state["fc"] + step_hz, state["order"])
        elif event.key == "left":
            update_filters(state["fc"] - step_hz, state["order"])
        elif event.key == "shift+right":
            update_filters(state["fc"] + 4 * step_hz, state["order"])
        elif event.key == "shift+left":
            update_filters(state["fc"] - 4 * step_hz, state["order"])
        elif event.key == "up":
            update_filters(state["fc"], state["order"] + 1)
        elif event.key == "down":
            update_filters(state["fc"], state["order"] - 1)

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.suptitle(_title(fc, order))
    plt.tight_layout()
    if show:
        plt.show()
    return fig, results


if __name__ == "__main__":
    run = sys.argv[1] if len(sys.argv) > 1 else "recording/run_0001"
    kp = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    plot_run(run, kp, show=False)
    compare_filters(run, kp, show=True)
