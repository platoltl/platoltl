import functools
import importlib
import multiprocessing
import os
import pickle
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from typing import NamedTuple, override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import PyTree

from platoltl.alg.common.reach_avoid.jax_graph_reach_avoid_sequence import (
    NODE_TYPE_AND,
    NODE_TYPE_EMPTY,
    NODE_TYPE_OR,
)
from platoltl.environments.environment import (
    Environment,
    EnvObservation,
    EnvParams,
    PredInstParams,
)
from platoltl.environments.predicates import Alphabet
from platoltl.environments.wrappers.wrapper import EnvWrapper, WrapperState
from platoltl.utils.pygame_quiet import pygame

QUIT_KEY = pygame.K_ESCAPE  # Escape quits the renderer
RESET_KEY = pygame.K_TAB  # Tab resets the environment
SAVE_KEY = pygame.K_BACKQUOTE  # The ` key saves screenshots


# Jitted labellers keyed by (env, params) identity; params is closed over rather than passed,
# since `EnvParams` is not a pytree. The closures hold both alive, so an id is never recycled
# while its entry exists. The memo carries the last (state, params, indices) so the several
# per-frame predicate queries share one labeller call.
_labellers: dict[tuple[int, int], Callable] = {}
_label_memo: list[tuple[object, object, np.ndarray]] = []


def satisfied_instances(
    env: Environment, state, params: EnvParams, predicate: str
) -> np.ndarray:
    """Which instances of `predicate` hold in `state`, as a boolean array over the instances.

    Reads the environment's own labeller, so what a renderer marks as satisfied is what the
    automaton was told. A renderer recomputing a predicate from the domains is a second
    derivation of the label, and drifts from the first as soon as either changes.

    `compute_propositions` returns satisfied proposition indices, sorted and padded with -1,
    so membership is the test.
    """
    if _label_memo and _label_memo[0][0] is state and _label_memo[0][1] is params:
        true_indices = _label_memo[0][2]
    else:
        labeller = _labellers.get((id(env), id(params)))
        if labeller is None:
            labeller = _labellers[(id(env), id(params))] = jax.jit(
                lambda s: env.compute_propositions(s, params)
            )
        true_indices = np.asarray(labeller(state))
        _label_memo[:] = [(state, params, true_indices)]
    indices = np.arange(env.alphabet.num_propositions)[
        env.alphabet.prop_slice(predicate)
    ]
    return np.isin(indices, true_indices)


def camera_position(
    lookat: np.ndarray, distance: float, azimuth: float, elevation: float
) -> np.ndarray:
    """Where a MuJoCo free camera sits, from the four fields `MjvCamera` holds it as.

    Angles are in degrees, as the camera stores them.
    """
    azimuth, elevation = np.deg2rad(azimuth), np.deg2rad(elevation)
    forward = np.array(
        [
            np.cos(azimuth) * np.cos(elevation),
            np.sin(azimuth) * np.cos(elevation),
            np.sin(elevation),
        ]
    )
    return np.asarray(lookat, dtype=np.float64) - distance * forward


def view_setbacks(
    origins: np.ndarray, camera_position: np.ndarray, distance: float
) -> np.ndarray:
    """Offsets pushing each of `origins` `distance` straight away from the camera.

    Decoration drawn at `origin + setback` stays concentric with a marker at `origin` on screen.
    A single shared view direction does not: it is only the direction to the camera for a marker
    at the point the camera looks at.
    """
    directions = np.asarray(origins, dtype=np.float64) - np.asarray(camera_position)
    return distance * directions / np.linalg.norm(directions, axis=-1, keepdims=True)


DEFAULT_VIDEO_PRESET = "veryfast"


def frame_plan(
    lengths: PyTree, frames_per_step: int, hold_frames: int
) -> list[tuple[int, int, int]]:
    """(trajectory, step, frame copies) per rendered state, in playback order.

    Each step contributes `frames_per_step` copies; the final state of each trajectory
    carries `hold_frames` extra, so the end of an episode is readable before the next one
    starts.
    """
    plan = []
    for i in range(len(lengths)):
        last = int(lengths[i])
        for step in range(last + 1):
            copies = frames_per_step + (hold_frames if step == last else 0)
            plan.append((i, step, copies))
    return plan


def _host_arrays(tree: PyTree) -> PyTree:
    """The tree with every array leaf on host; other leaves pass through untouched.

    A worker unpickling a device array initialises a CUDA backend of its own, which a
    `JAX_PLATFORMS=cpu` worker must never do.
    """
    dynamic, static = eqx.partition(tree, eqx.is_array)
    return eqx.combine(jax.device_get(dynamic), static)


def _resolve_qualname(module: str, qualname: str):
    return functools.reduce(
        getattr, qualname.split("."), importlib.import_module(module)
    )


def _reduce_by_qualname(fn):
    found = _resolve_qualname(fn.__module__, fn.__qualname__)
    if found is not fn:
        raise pickle.PicklingError(
            f"Cannot pickle {fn!r} by reference: it is not "
            f"{fn.__module__}.{fn.__qualname__}."
        )
    return _resolve_qualname, (fn.__module__, fn.__qualname__)


# An env that embeds a network (Go1's locomotion controller) carries its activations --
# `jax.nn.relu` (a `custom_jvp` wrapper) and `jax.nn.tanh` (a jitted `PjitFunction`) --
# as static leaves, and plain pickle rejects both wrapper kinds: it recurses into the
# inner function, whose qualname resolves to the wrapper rather than to itself. The
# wrappers are module-level singletons, so reducing by qualified name hands the worker
# the identical object.
for _wrapper_cls in (jax.custom_jvp, jax.custom_vjp, type(jnp.tanh)):
    ForkingPickler.register(_wrapper_cls, _reduce_by_qualname)


def _record_segment(
    env: Environment,
    params: EnvParams,
    renderer_kwargs: dict,
    states: PyTree,
    copies: list[int],
    path: Path,
    fps: float,
    preset: str,
) -> None:
    """Worker body: renders a stacked batch of states to one video segment."""
    renderer = env.get_renderer(params, **renderer_kwargs)
    try:
        seq = (jax.tree.map(lambda x, k=k: x[k], states) for k in range(len(copies)))
        renderer._encode_frames(seq, copies, path, fps, preset)
    finally:
        renderer.close()


def _concat_segments(seg_paths: list[Path], path: Path) -> None:
    """Stitches same-codec segments into `path` without re-encoding."""
    list_path = path.with_suffix(".segments.txt")
    list_path.write_text("".join(f"file '{p.resolve()}'\n" for p in seg_paths))
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
             "-i", str(list_path), "-c", "copy", str(path)],
            check=False,
        )  # fmt: skip
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg concat exited with {result.returncode}; {path} is not usable."
            )
    finally:
        list_path.unlink(missing_ok=True)


def record_trajectories_parallel(
    env: Environment,
    params: EnvParams,
    renderer_kwargs: dict,
    trajs: PyTree,
    lengths: PyTree,
    path: str | Path,
    fps: float,
    frames_per_step: int = 1,
    hold_frames: int = 0,
    preset: str = DEFAULT_VIDEO_PRESET,
    workers: int = 4,
) -> Path:
    """Writes the clip `record_trajectories` would, split across spawned worker processes.

    Each worker builds its own renderer (and GL context) via `env.get_renderer`, renders a
    contiguous slice of the frame plan to a segment, and the segments are concatenated
    without re-encoding. `env` must be the base environment, not a wrapper stack: wrappers
    carry state a worker cannot rebuild, and the renderer only reads the base env.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plan = frame_plan(lengths, frames_per_step, hold_frames)
    workers = max(1, min(int(workers), len(plan)))

    trajs = _host_arrays(trajs)
    env = _host_arrays(env)
    params = _host_arrays(params)

    bounds = np.linspace(0, len(plan), workers + 1).astype(int)
    seg_paths = [
        path.with_name(f"{path.stem}.seg{k}{path.suffix}") for k in range(workers)
    ]
    ctx = multiprocessing.get_context("spawn")
    procs = []
    # Children snapshot the environment at start(): the labeller is tiny, so it runs on CPU
    # JAX rather than contending for the parent's GPU memory, and SDL never opens a window.
    overrides = {"JAX_PLATFORMS": "cpu", "SDL_VIDEODRIVER": "dummy"}
    saved = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    try:
        for k in range(workers):
            chunk = plan[bounds[k] : bounds[k + 1]]
            traj_ids = np.array([i for i, _, _ in chunk])
            steps = np.array([s for _, s, _ in chunk])
            # Gather exactly the states this worker renders, so a chunk ships its share of
            # the trajectory rather than all of it.
            states = jax.tree.map(lambda x: x[traj_ids, steps], trajs)
            proc = ctx.Process(
                target=_record_segment,
                args=(
                    env,
                    params,
                    renderer_kwargs,
                    states,
                    [c for _, _, c in chunk],
                    seg_paths[k],
                    fps,
                    preset,
                ),
            )
            proc.start()
            procs.append(proc)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    try:
        for proc in procs:
            proc.join()
        failed = [k for k, proc in enumerate(procs) if proc.exitcode != 0]
        if failed:
            raise RuntimeError(
                f"Renderer worker(s) {failed} exited nonzero; see their tracebacks above."
            )
        _concat_segments(seg_paths, path)
    finally:
        for seg in seg_paths:
            seg.unlink(missing_ok=True)
    return path


class BaseRenderer[TObsFeatures: NamedTuple, TResetOptions: NamedTuple](ABC):
    """Base class for renderers."""

    def __init__(
        self,
        title: str,
        alphabet: Alphabet,
        screen_size: int = 800,
    ):
        self.screen_size = screen_size
        self.title = title
        # Every renderer needs the alphabet: which predicate owns a proposition index, and where
        # that predicate's arguments live, are the alphabet's to say. Renderers that answered it
        # themselves -- hard-coded `pred_idx == 1`, `params[:, :3]`, `/ (world_size / 2)` -- were
        # each a second derivation of the layout, and each one silently rotted as the alphabet
        # grew. See `_render_prop`.
        self._alphabet = alphabet

        pygame.init()
        pygame.display.set_caption(title)
        self._screen = pygame.display.set_mode((screen_size, screen_size))

    def get_pressed_keys(self) -> pygame.key.ScancodeWrapper:
        """Gets the currently pressed keys. Exits if QUIT event is detected, or user pressed Escape."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        keys = pygame.key.get_pressed()
        if keys[QUIT_KEY]:
            pygame.quit()
            sys.exit()
        return keys

    def wait_for_keypress(self) -> int:
        """Waits until any key is pressed. Exits if QUIT event is detected, or user
        pressed Escape."""
        pygame.event.clear()
        while True:
            event = pygame.event.wait()
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == QUIT_KEY:
                    pygame.quit()
                    sys.exit()
                return event.key

    @abstractmethod
    def get_action(self, keys: pygame.key.ScancodeWrapper | int) -> jax.Array:
        """Gets an action from user input."""
        pass

    def close(self):
        """Close the renderer."""
        pygame.quit()

    def _save_screenshot(self):
        """Write the current screen to ``screenshots/<ticks>.png``."""
        screenshot = pygame.Surface((self.screen_size, self.screen_size))
        screenshot.blit(self._screen, (0, 0))
        os.makedirs("screenshots", exist_ok=True)
        pygame.image.save(screenshot, f"screenshots/{pygame.time.get_ticks()}.png")

    def _print_controls(self):
        quit_key = pygame.key.name(QUIT_KEY)
        reset_key = pygame.key.name(RESET_KEY)
        save_key = pygame.key.name(SAVE_KEY)
        print(
            f"Controls: {quit_key} = quit | {reset_key} = reset | {save_key} = screenshot"
        )

    @abstractmethod
    def run_render_loop(
        self,
        env: Environment | EnvWrapper,
        params: EnvParams,
        options: TResetOptions | None = None,
        policy: (
            Callable[[EnvObservation[TObsFeatures], jax.Array], jax.Array] | None
        ) = None,
        time_scale: float = 1.0,
        key: jax.Array | None = None,
        print_debug: bool = False,
        use_epsilon_action: bool = False,
    ):
        """Renders the environment in a loop."""
        pass

    @abstractmethod
    def render(self, state: WrapperState, obs: TObsFeatures | None):
        """Renders the environment state."""
        pass

    def replay_trajectories(
        self,
        trajs: PyTree,
        lengths: PyTree,
        frames_per_step: int,
        pause_between_episodes: float = 0.0,
    ):
        """Replays a set of trajectories.

        Params:
            trajs: A PyTree of batched environment states.
            lengths: A PyTree of trajectory lengths.
            frames_per_step: Number of frames to render per environment step.
        """
        clock = pygame.time.Clock()
        num_trajectories = len(lengths)
        self._print_controls()
        reset_done = False
        saved = False
        for i in range(num_trajectories):
            traj = jax.tree.map(lambda x, i=i: x[i], trajs)
            length = lengths[i].item()
            step = 0
            frame = 0
            paused_time = 0.0
            while True:
                clock.tick(180)
                pressed_keys = self.get_pressed_keys()  # handle quit events
                if not saved and pressed_keys[SAVE_KEY]:
                    self._save_screenshot()
                    saved = True
                if not pressed_keys[SAVE_KEY]:
                    saved = False
                if not reset_done and pressed_keys[RESET_KEY]:
                    # Reset here means "skip to the next trajectory"
                    reset_done = True
                    break
                if not pressed_keys[RESET_KEY]:
                    reset_done = False
                frame += 1
                if step >= length:
                    paused_time += clock.get_time() / 1000.0
                    if paused_time >= pause_between_episodes:
                        break
                elif frame >= frames_per_step:
                    frame = 0
                    step += 1
                    state = jax.tree.map(lambda x, t=step: x[t], traj)
                    self.render(state, None)

    def record_trajectories(
        self,
        trajs: PyTree,
        lengths: PyTree,
        path: str | Path,
        fps: float,
        frames_per_step: int = 1,
        hold_frames: int = 0,
        preset: str = DEFAULT_VIDEO_PRESET,
    ) -> Path:
        """Writes a set of trajectories to an mp4, one clip holding them back to back.

        Renders through the same `render` the live paths use, so a clip shows whatever the
        window would. Frames are read back from the pygame surface, which means this needs a
        video driver but not a visible window: `SDL_VIDEODRIVER=dummy` is enough, and
        `MUJOCO_GL` must already be set for a machine with no display.

        Params:
            trajs: A PyTree of batched environment states.
            lengths: Per-trajectory step counts.
            path: Destination mp4.
            fps: Frames per second of the written video. `frames_per_step / env dt` plays at
                real time.
            frames_per_step: Frames written per environment step.
            hold_frames: Frames holding the final state of each trajectory, so the end of an
                episode is readable before the next one starts.
            preset: x264 encoder preset.

        Returns:
            The path written.
        """
        # One transfer up front; per-frame indexing is then a host-side view per leaf rather
        # than a device dispatch per leaf.
        trajs = jax.device_get(trajs)
        plan = frame_plan(lengths, frames_per_step, hold_frames)
        states = (jax.tree.map(lambda x, i=i, s=s: x[i, s], trajs) for i, s, _ in plan)
        return self._encode_frames(states, [c for _, _, c in plan], path, fps, preset)

    def _encode_frames(
        self,
        states: Iterable[PyTree],
        copies: list[int],
        path: str | Path,
        fps: float,
        preset: str,
    ) -> Path:
        """Renders `states` in order, writing `copies[k]` identical frames of the k-th state
        into an mp4 at `path` through an ffmpeg pipe."""
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "ffmpeg is not on PATH; it writes the video from the rendered frames. "
                "Install it, or render live instead."
            )
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{self.screen_size}x{self.screen_size}",
            "-r", f"{fps:g}",
            "-i", "-",
            "-an",
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            str(path),
        ]  # fmt: skip
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        assert process.stdin is not None
        try:
            for state, n in zip(states, copies, strict=True):
                self.get_pressed_keys()  # handle quit events
                self.render(state, None)
                # pygame serialises row-major, which is the rawvideo layout.
                frame = pygame.image.tobytes(self._screen, "RGB")
                for _ in range(n):
                    process.stdin.write(frame)
        finally:
            process.stdin.close()
            returncode = process.wait()
        if returncode != 0:
            raise RuntimeError(
                f"ffmpeg exited with {returncode}; {path} is not usable."
            )
        return path

    def print_debug(
        self,
        obs: EnvObservation[TObsFeatures],
        propositions: jax.Array,
        all_propositions: tuple[str, ...],
        pred_inst_params: PredInstParams | None,
    ):
        """Prints the observations, propositions, and reach-avoid task."""
        output = ["\n--- Observations ---\n"]
        output.append(self._format_obs(obs.features))
        output.append("--- Propositions ---\n")
        output.append(
            self._format_propositions(propositions, all_propositions, pred_inst_params)
        )
        if (
            hasattr(obs, "goal") and hasattr(obs.goal, "seq")  # type: ignore
        ):
            output.append("--- Reach-Avoid ---\n")
            output.append(self._format_reach_avoid(obs, pred_inst_params))
        output.append("--------------------\n")
        print("".join(output), end="")

    def _format_obs(self, obs: TObsFeatures) -> str:
        """Formats the observations into a string."""
        return ""

    def _render_prop(self, pi: int, pred_inst_params: PredInstParams) -> str:
        """Proposition ``pi`` as ``_pos_3_ = pos(0.41,-0.12,0.88)``.

        ``pred_inst_params`` is the alphabet's params tuple, so the predicate owning a proposition
        index and the block holding its arguments both come from the alphabet -- ``prop_slice`` and
        the declared slot names. Reading a hard-coded ``pred_idx == 1`` and ``params[:, 3:6]``
        instead, as every renderer used to, is the alphabet's layout written out a second time.

        Values are shown in each domain's own normalised units, so a position and a rotation
        read on the same [-1, 1] scale. Dividing both by ``world_size / 2`` -- metres normalising
        radians -- is what this used to do.
        """
        for pred in self._alphabet.predicates:
            span = self._alphabet.prop_slice(pred.name)
            if not span.start <= pi < span.stop:
                continue
            block = getattr(pred_inst_params, pred.name)
            row = pi - span.start
            args = [
                ",".join(
                    f"{c:.2f}"
                    for c in np.asarray(domain.normalize(getattr(block, slot)[row]))
                )
                for slot, domain in zip(pred.slot_names, pred.args, strict=True)
            ]
            return f"{self._alphabet.propositions[pi]} = {pred.name}({'; '.join(args)})"
        raise IndexError(
            f"proposition index {pi} is outside the alphabet's "
            f"{self._alphabet.num_propositions} propositions"
        )

    def _format_propositions(
        self,
        propositions: jax.Array,
        all_propositions: tuple[str, ...],
        pred_inst_params: PredInstParams | None,
    ) -> str:
        """Formats the propositions into a string."""
        if not all_propositions or pred_inst_params is None:
            return ""
        lines = []
        true_props = {p for p in propositions.tolist() if p != -1}
        prop_strings = [
            self._render_prop(i, pred_inst_params) for i in range(len(all_propositions))
        ]
        max_len = max(len(p) for p in prop_strings)
        for i, prop_str in enumerate(prop_strings):
            lines.append(f"  {prop_str:<{max_len + 1}}: {i in true_props}\n")
        return "".join(lines)

    def _format_reach_avoid(
        self, obs: EnvObservation[TObsFeatures], pred_inst_params: PredInstParams | None
    ) -> str:
        """Formats the reach-avoid task into a string.

        Handles both sequence representations, since which one a run uses is the backbone's
        choice, not the environment's: graph sequences (LTL-GNN and friends) render their boolean
        structure -- a lone proposition on its own line, a conjunction inlined with ``&``, a
        disjunction as one line per disjunct -- and clause sequences (StructLTL) render one line
        per clause with ``¬`` on negated literals.
        """
        if (
            not hasattr(obs, "goal")
            or not hasattr(obs.goal, "seq")  # type: ignore
            or pred_inst_params is None
        ):
            return ""

        seq = obs.goal.seq  # type: ignore
        lines = []

        def render_prop(pi: int) -> str:
            return self._render_prop(pi, pred_inst_params)

        def render_node_inline(
            node_idx: int,
            type_idx: np.ndarray,
            prop_idx: np.ndarray,
            children_of: dict[int, list[int]],
        ) -> str:
            """Render a node as an inline string (for AND conjuncts or lone VarNodes)."""
            pi = int(prop_idx[node_idx])
            if pi != -1:  # VarNode
                return render_prop(pi)
            if int(type_idx[node_idx]) == NODE_TYPE_AND:
                parts = [
                    render_node_inline(c, type_idx, prop_idx, children_of)
                    for c in children_of[node_idx]
                ]
                return " & ".join(parts)
            return f"node({node_idx})"  # unexpected structure

        def format_graph(name: str, graph) -> list[str]:
            graph_lines = []
            num_nodes = int(graph.n_node[0])
            num_edges = int(graph.n_edge[0])

            type_idx = np.array(graph.nodes["type_idx"][:num_nodes])
            prop_idx = np.array(graph.nodes["prop_idx"][:num_nodes])

            if (
                num_nodes == 0
                or np.all(prop_idx == -1)
                and not np.any(type_idx == NODE_TYPE_AND)
            ):
                graph_lines.append(f"  Next {name}: None\n")
                return graph_lines

            # Build parent→children map; edges are stored child→parent.
            senders = np.array(graph.senders[:num_edges])
            receivers = np.array(graph.receivers[:num_edges])
            children_of: dict[int, list[int]] = {i: [] for i in range(num_nodes)}
            for s, r in zip(senders, receivers, strict=False):
                children_of[int(r)].append(int(s))

            # Root is the node that never appears as a sender (has no parent).
            sender_set = set(senders.tolist())
            root = next(i for i in range(num_nodes) if i not in sender_set)

            root_ti = int(type_idx[root])
            root_pi = int(prop_idx[root])

            # An empty root, or a non-Var root with no Boolean structure to walk.
            if root_ti == NODE_TYPE_EMPTY or (
                root_pi == -1 and root_ti not in (NODE_TYPE_AND, NODE_TYPE_OR)
            ):
                graph_lines.append(f"  Next {name}: None\n")
                return graph_lines

            graph_lines.append(f"  Next {name}:\n")
            if root_pi != -1:  # Root is a VarNode
                graph_lines.append(f"    - {render_prop(root_pi)}\n")
            elif root_ti == NODE_TYPE_AND:  # single conjunction line
                graph_lines.append(
                    f"    - {render_node_inline(root, type_idx, prop_idx, children_of)}\n"
                )
            elif root_ti == NODE_TYPE_OR:  # one line per disjunct
                for child in children_of[root]:
                    graph_lines.append(
                        f"    - {render_node_inline(child, type_idx, prop_idx, children_of)}\n"
                    )
            return graph_lines

        def render_clause(indices: np.ndarray, negatives: np.ndarray) -> str:
            atoms = []
            for j, raw_pi in enumerate(indices):
                pi = int(raw_pi)
                if pi == -1:
                    break
                atoms.append(("¬" if bool(negatives[j]) else "") + render_prop(pi))
            return " & ".join(atoms) if atoms else "⊤"

        if hasattr(seq, "reach_graphs"):
            lines.extend(format_graph("Reach", seq.reach_graphs))
            lines.extend(format_graph("Avoid", seq.avoid_graphs))
            return "".join(lines)

        if hasattr(seq, "reach_clauses"):
            reach_indices = np.array(seq.reach_clauses[0])
            reach_negs = np.array(seq.reach_negatives[0])
            first_idx = int(reach_indices[0])
            if first_idx == -1:
                lines.append("  Next Reach: None\n")
            elif first_idx >= self._alphabet.num_propositions:
                lines.append("  Next Reach: ε\n")
            else:
                lines.append("  Next Reach:\n")
                lines.append(f"    - {render_clause(reach_indices, reach_negs)}\n")

            n_avoid = int(seq.num_avoid_clauses[0])
            if n_avoid == 0:
                lines.append("  Next Avoid: None\n")
            else:
                lines.append("  Next Avoid:\n")
                for c in range(n_avoid):
                    lines.append(
                        f"    - {render_clause(np.array(seq.avoid_clauses[0, c]), np.array(seq.avoid_negatives[0, c]))}\n"
                    )
            return "".join(lines)

        return ""


class ContinuousTimeRenderer[TObsFeatures: NamedTuple, TResetOptions: NamedTuple](
    BaseRenderer[TObsFeatures, TResetOptions]
):
    """Base class for renderers with continuous time."""

    def render(self, state: WrapperState, obs: TObsFeatures | None):
        """Renders the environment state without interpolation."""
        self.render_with_interpolation(state, state, obs, alpha=1.0)

    @abstractmethod
    def render_with_interpolation(
        self,
        state: WrapperState,
        previous_state: WrapperState,
        obs: TObsFeatures | None,
        alpha: float,
    ):
        """Renders the environment state. Use alpha for interpolation between frames."""
        pass

    def show_fps(self, clock):
        """Display the current FPS on the window title."""
        fps = clock.get_fps()
        pygame.display.set_caption(f"{self.title} - FPS: {fps:.2f}")

    @override
    def run_render_loop(
        self,
        env: Environment | EnvWrapper,
        params: EnvParams,
        options: TResetOptions | None = None,
        policy: (
            Callable[[EnvObservation[TObsFeatures], jax.Array], jax.Array] | None
        ) = None,
        time_scale: float = 1.0,
        key: jax.Array | None = None,
        print_debug: bool = False,
        use_epsilon_action: bool = False,
    ):
        """Renders the environment in a loop.

        Params:
            env: The environment to render.
            params: Environment parameters.
            options: Optional reset options for the environment.
            policy: Optional policy function to generate actions from observations. If
                    None, user input is used to generate actions.
            time_scale: Speed multiplier for the simulation.
            key: JAX random key. If None, a default key is used.
            print_debug: Whether to print debug information.
        """
        if not hasattr(params, "dt"):
            raise ValueError("params must have a 'dt' attribute for time step size.")
        dt = params.dt  # type: ignore

        if key is None:
            key = jax.random.key(0)
        key, key_reset = jax.random.split(key)
        state, obs = env.reset(key_reset, None, params, options)
        if policy:
            action = policy(obs, key)  # type: ignore
        elif use_epsilon_action:
            action = (
                env.action_space(params).sample(key),  # type: ignore
                jnp.zeros((), dtype=jnp.int32),
            )
        else:
            action = env.action_space(params).sample(key)  # type: ignore

        self._print_controls()

        # Warm-up step, make sure everything is compiled
        transition = env.step(key, state, action, params)  # type: ignore
        previous_state = state

        clock = pygame.time.Clock()
        time_accumulator = 0.0
        print_debug_time_accumulator = 0.0
        print_debug_interval = 0.1  # seconds
        saved = False
        reset_done = False

        while True:
            # Get elapsed time in seconds and add to accumulator
            delta_time = (clock.tick(180) / 1000.0) * time_scale
            time_accumulator += delta_time
            self.show_fps(clock)

            # Determine if we should print debug info this frame
            print_debug_this_frame = False
            if print_debug:
                print_debug_time_accumulator += delta_time
                if print_debug_time_accumulator >= print_debug_interval:
                    print_debug_this_frame = True
                    print_debug_time_accumulator -= print_debug_interval

            # Get user action once per frame
            pressed_keys = self.get_pressed_keys()
            if not saved and pressed_keys[SAVE_KEY]:
                self._save_screenshot()
                saved = True
            if not pressed_keys[SAVE_KEY]:
                saved = False
            if not reset_done and pressed_keys[RESET_KEY]:
                key, key_reset = jax.random.split(key)  # type: ignore
                state, obs = env.reset(key_reset, None, params, options)
                previous_state = state
                time_accumulator = 0.0
                reset_done = True
            if not pressed_keys[RESET_KEY]:
                reset_done = False
            key, key_action = jax.random.split(key)  # type: ignore
            if policy:
                action = policy(obs, key_action)  # type: ignore
            elif use_epsilon_action:
                action = (self.get_action(pressed_keys), jnp.zeros((), dtype=jnp.int32))  # type: ignore
            else:
                action = self.get_action(pressed_keys)  # type: ignore

            # Run physics steps to catch up with accumulated time
            while time_accumulator >= dt:
                previous_state = state
                key, key_step = jax.random.split(key)  # type: ignore
                transition = env.step(key_step, state, action, params)  # type: ignore
                state = transition.state
                obs = transition.observation

                if transition.reward > 0 and not print_debug:
                    print(f"Reward received: {transition.reward}")

                if transition.truncated or transition.terminated:
                    previous_state = state
                    # If we reset, we can break the inner loop to render the new state
                    break

                time_accumulator -= dt

            # Calculate interpolation factor
            alpha = float(time_accumulator / dt)
            self.render_with_interpolation(state, previous_state, obs.features, alpha)
            if hasattr(env.unwrapped(state), "pred_inst_params"):
                pred_inst_params = env.unwrapped(state).pred_inst_params
            else:
                pred_inst_params = None
            if print_debug_this_frame:
                self.print_debug(
                    obs,
                    transition.propositions,
                    env.propositions,
                    pred_inst_params,
                )


class DiscreteTimeRenderer[TObsFeatures: NamedTuple, TResetOptions: NamedTuple](
    BaseRenderer[TObsFeatures, TResetOptions]
):
    """Base class for renderers with discrete time. By default, waits for user input
    before each step."""

    @abstractmethod
    def render(self, state: WrapperState, obs: TObsFeatures | None):
        """Renders the environment state."""
        pass

    @abstractmethod
    def get_action(self, key: int) -> jax.Array:
        """Gets an action from user input."""
        pass

    @override
    def run_render_loop(
        self,
        env: Environment | EnvWrapper,
        params: EnvParams,
        options: TResetOptions | None = None,
        policy: (
            Callable[[EnvObservation[TObsFeatures], jax.Array], jax.Array] | None
        ) = None,
        time_scale: float = 1.0,
        key: jax.Array | None = None,
        print_debug: bool = False,
        use_epsilon_action: bool = False,
    ):
        """Renders the environment in a loop.

        Params:
            env: The environment to render.
            params: Environment parameters.
            policy: Whether to use user input or random actions.
            time_scale: Speed multiplier for the simulation (from 1FPS).
            key: JAX random key. If None, a default key is used.
            print_debug: Whether to print debug information.
        """
        if key is None:
            key = jax.random.key(0)
        key, key_reset = jax.random.split(key)
        state, obs = env.reset(key_reset, None, params, options)
        if policy:
            action = policy(obs, key)  # type: ignore
        elif use_epsilon_action:
            action = (
                env.action_space(params).sample(key),  # type: ignore
                jnp.zeros((), dtype=jnp.int32),
            )
        else:
            action = env.action_space(params).sample(key)  # type: ignore

        self._print_controls()

        # Warm-up step, make sure everything is compiled
        env.step(key, state, action, params)  # type: ignore

        while True:
            self.render(state, obs.features)
            if print_debug:
                propositions = env.compute_propositions(state, params)
                if hasattr(env.unwrapped(state), "pred_inst_params"):
                    pred_inst_params = env.unwrapped(state).pred_inst_params
                else:
                    pred_inst_params = None
                self.print_debug(
                    obs,
                    propositions,
                    env.propositions,
                    pred_inst_params,
                )
            # Get user action
            if not policy:
                pressed_key = None
                while pressed_key is None or pressed_key == SAVE_KEY:
                    pressed_key = self.wait_for_keypress()
                    if pressed_key == SAVE_KEY:
                        self._save_screenshot()
                    elif pressed_key == RESET_KEY:
                        key, key_reset = jax.random.split(key)  # type: ignore
                        state, obs = env.reset(key_reset, None, params, options)
                        break
                if pressed_key == RESET_KEY:
                    continue
                if use_epsilon_action:
                    action = (
                        self.get_action(pressed_key),
                        jnp.zeros((), dtype=jnp.int32),
                    )
                else:
                    action = self.get_action(pressed_key)
            else:
                key, key_action = jax.random.split(key)  # type: ignore
                action = policy(obs, key_action)
                pygame.time.delay(int(1000 / time_scale))  # make rendering visible
            key, key_step = jax.random.split(key)  # type: ignore
            transition = env.step(key_step, state, action, params)  # type: ignore
            state = transition.state
            obs = transition.observation
