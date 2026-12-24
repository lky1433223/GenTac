"""Interactive bench viewer with at most one pending simulation command."""

from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.connection import Connection
from pathlib import Path
from time import perf_counter

import numpy as np

from ..sensors.presets import get_sensor
from ..sim.bench_env import BenchEnv, Observation

_DIRECTIONS = {
    "a": (-1, 0, 0),
    "d": (1, 0, 0),
    "s": (0, -1, 0),
    "w": (0, 1, 0),
    "q": (0, 0, -1),
    "e": (0, 0, 1),
}


@dataclass(frozen=True)
class Session:
    """Display and recording settings independent of the sensor preset."""

    options: dict
    steps_per_frame: int = 2
    increment_m: float = 0.00005
    output: Path | None = None
    video: bool = False
    overwrite: bool = False
    demo: bool = False
    headless: bool = False


def _serve(pipe: Connection, session: Session) -> None:
    # Keep Genesis and its GL context on the main thread of a separate process.
    with (
        pipe,
        BenchEnv(
            **session.options, capture_camera=True, record=session.output is not None
        ) as env,
    ):
        episode = 0

        def save() -> None:
            if session.output is None or not episode:
                return
            path = session.output / f"episode-{episode:03d}"
            env.save(path, overwrite=session.overwrite)
            print(f"Saved {path.resolve()}", flush=True)
            if session.video and obs.step:
                from .visualization import plot_combined_video

                print(
                    plot_combined_video(path, overwrite=session.overwrite), flush=True
                )

        while True:
            command = pipe.recv()
            if command is None:
                save()
                return
            if command == "reset":
                save()
                obs = env.reset()
                episode += 1
                pipe.send((obs, env.top_faces))
            else:
                action, count = command
                obs = env.step(action, steps=count)
                pipe.send((obs, None))


class _Dashboard:
    def __init__(self, fig, session: Session) -> None:
        self.fig = fig
        fig.patch.set_facecolor("#f4f6fa")
        grid = fig.add_gridspec(
            2,
            2,
            left=0.06,
            right=0.96,
            top=0.865,
            bottom=0.155,
            hspace=0.31,
            wspace=0.17,
        )
        self.axes = [
            fig.add_subplot(grid[i // 2, i % 2], projection="3d" if i == 2 else None)
            for i in range(4)
        ]
        opts = session.options
        fig.text(
            0.04,
            0.947,
            f"GenTac    /    {opts['sensor']}    ·    {opts['backend'].upper()}    ·    {opts['shape']}",
            fontsize=15,
            weight="bold",
            color="#192b40",
        )
        self.status = fig.text(
            0.96,
            0.947,
            "Starting Genesis …",
            ha="right",
            color="#09736b",
            weight="bold",
        )
        self.stats = fig.text(0.04, 0.905, "", family="monospace", fontsize=10)
        self.wrench = fig.text(
            0.5, 0.08, "", ha="center", family="monospace", size=11, weight="bold"
        )
        fig.text(
            0.5,
            0.026,
            "W/S  ±Y     A/D  −/+X     Q/E  down/up     Space  pause/resume     N  single step     R  reset     Esc  exit",
            ha="center",
            size=10,
            color="#425472",
        )
        self.last = None
        self.faces = None

    def draw(self, obs: Observation, faces: np.ndarray | None) -> None:
        from matplotlib import colormaps
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        scene, cam, gel, force = self.axes
        if faces is not None:
            self.faces = faces
            self.rest = obs.surface
            for axis in self.axes:
                axis.clear()
            self.scene = scene.imshow(obs.camera_rgb)
            self.rgb = cam.imshow(obs.rgb)
            for axis, title in ((scene, "Genesis"), (cam, "Tactile RGB")):
                axis.set_axis_off()
                axis.set_title(title)
            self.mesh = Poly3DCollection([], linewidths=0)
            gel.add_collection3d(self.mesh)
            dims = np.ptp(self.rest, axis=0) * 1000
            gel.set(
                xlim=(-dims[0] / 2, dims[0] / 2),
                ylim=(-dims[1] / 2, dims[1] / 2),
                zlim=(0, dims[2] + 0.4),
            )
            gel.set_box_aspect((dims[0], dims[1], max(7, dims[2])))
            gel.tick_params(labelsize=7, pad=0)
            gel.view_init(elev=33, azim=-60)
            self.pressure = force.imshow(
                -obs.force_map[:, :, 2],
                origin="lower",
                cmap="magma",
                interpolation="nearest",
                extent=(-dims[0] / 2, dims[0] / 2, -dims[1] / 2, dims[1] / 2),
            )
            force.tick_params(labelsize=8)
        self.scene.set_data(obs.camera_rgb)
        self.rgb.set_data(obs.rgb)
        z = (self.rest[:, 2] - obs.surface[:, 2]) * 1000
        self.mesh.set_verts(obs.surface[self.faces] * 1000)
        self.mesh.set_facecolors(
            colormaps["viridis"](np.clip(z[self.faces].mean(1) / 0.5, 0, 1))
        )
        gel.set_title(f"Gel XYZ (mm)   ·   max down {z.max():.3f} mm", size=10)
        pressure = -obs.force_map[:, :, 2] * 1000
        self.pressure.set_data(pressure)
        self.pressure.set_clim(0, max(pressure.max(), 0.001))
        force.set_title(f"−Fz (mN/cell)   ·   peak {pressure.max():.3f}", size=10)
        now = perf_counter()
        hz = 1 / (now - self.last) if self.last and faces is None else 0
        self.last = now
        self.stats.set_text(
            f"Step {obs.step:05d}   t {obs.time_s * 1000:6.1f} ms   |   XYZ (mm) {' '.join(f'{x:+.3f}' for x in obs.center * 1000)}   |   {hz:.2f} fps   physics {obs.physics_s * 1000:.0f} ms   optics {obs.render_s * 1000:.0f} ms"
        )
        self.wrench.set_text(
            "Force (N)  "
            + "  ".join(f"{v:+.5f}" for v in obs.wrench[:3])
            + "     Torque (N·mm)  "
            + "  ".join(f"{v:+.4f}" for v in obs.wrench[3:] * 1000)
        )
        self.fig.canvas.draw_idle()


class _Controls:
    def __init__(self, session: Session) -> None:
        self.session = session
        gel = get_sensor(session.options["sensor"]).gel
        radius = session.options["radius_m"]
        self.limits = np.asarray(gel.size_m[:2]) / 2 - radius
        self.low = radius + gel.size_m[2] * 0.5
        self.high = radius + gel.size_m[2] + 0.002
        self.paused = False
        self.reset = True
        self.single = False
        self.done = False
        self.pending = None
        self.notice = ""

    def key(self, event) -> None:
        k = event.key
        if k == "escape":
            self.done = True
        elif k == " ":
            self.paused = not self.paused
            self.pending = None
        elif k == "n":
            self.paused = True
            self.single = True
        elif k == "r":
            self.reset = True
            self.pending = None
            self.single = False
        elif k in _DIRECTIONS:
            self.pending = k

    def next(self, obs: Observation | None) -> str | tuple | None:
        if self.reset:
            self.reset = False
            self.demo = iter("qqqqqqddww" + "eeeeee")
            return "reset"
        if self.paused and not self.single:
            return None
        key = self.pending
        self.pending = None
        if self.session.demo:
            key = next(self.demo, None)
            if not key:
                self.done = True
                return None
        delta = np.array(_DIRECTIONS.get(key, (0, 0, 0))) * self.session.increment_m
        count = 1 if self.single else self.session.steps_per_frame
        self.single = False
        self.notice = ""
        target = obs.target + delta
        if (
            np.any(np.abs(target[:2]) > self.limits)
            or not self.low < target[2] <= self.high
        ):
            self.notice = "Travel limit"
            delta[:] = 0
        return tuple(delta), count


def run_interactive(session: Session) -> None:
    """Run a live window or finite demonstration and save requested episodes."""
    import matplotlib

    if session.headless:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if session.headless and not session.demo:
        raise ValueError("--headless requires --demo")
    if not session.headless and matplotlib.get_backend().lower() == "agg":
        raise RuntimeError(
            "No display backend. Use --headless --demo or enable a GUI backend."
        )
    if session.steps_per_frame < 1 or not 0 < session.increment_m <= 0.0002:
        raise ValueError("Use positive steps and a motion increment in (0, 0.2] mm")
    if session.output:
        session.output.mkdir(parents=True, exist_ok=session.overwrite)
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=_serve, args=(child, session))
    controls = _Controls(session)
    fig = plt.figure(figsize=(11, 8))
    dashboard = _Dashboard(fig, session)
    fig.canvas.mpl_disconnect(fig.canvas.manager.key_press_handler_id)
    fig.canvas.mpl_connect("key_press_event", controls.key)
    if not session.headless:
        plt.show(block=False)
    worker.start()
    child.close()
    busy = False
    obs = None
    peak = -1.0
    try:
        while not controls.done and plt.fignum_exists(fig.number):
            if busy and parent.poll():
                obs, faces = parent.recv()
                busy = False
                dashboard.draw(obs, faces)
                if session.demo:
                    print(
                        f"step {obs.step}  Fz {obs.wrench[2]:+.5f} N  physics {obs.physics_s:.3f}s  optics {obs.render_s:.3f}s",
                        flush=True,
                    )
                    if session.output and -obs.wrench[2] > peak:
                        peak = -obs.wrench[2]
                        fig.savefig(session.output / "preview.png", dpi=120)
            if not busy:
                cmd = controls.next(obs)
                if cmd is not None:
                    parent.send(cmd)
                    busy = True
            status = controls.notice or ("Paused" if controls.paused else "Running")
            if obs is not None and dashboard.status.get_text() != status:
                dashboard.status.set_text(status)
                fig.canvas.draw_idle()
            if session.headless:
                parent.poll(0.02)
            else:
                fig.canvas.start_event_loop(0.025)
    except EOFError as exc:
        raise RuntimeError("Genesis worker stopped. See the worker traceback.") from exc
    finally:
        plt.close(fig)
        try:
            if worker.is_alive():
                parent.send(None)
                if busy:
                    parent.recv()
        except (BrokenPipeError, EOFError, ConnectionResetError):
            pass
        parent.close()
        worker.join()
    if worker.exitcode:
        raise RuntimeError(f"Genesis worker exited with code {worker.exitcode}")
