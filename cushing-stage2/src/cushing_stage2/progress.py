"""Live work counters and durable milestone progress for Stage 2 CLIs."""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

try:
    from tqdm import tqdm
except ModuleNotFoundError:
    tqdm = None  # The CPU-only Stage 1 environment does not require tqdm.

ROOT = Path(__file__).resolve().parents[2]
PROGRESS_MANIFEST = "reports/stage2_progress.json"
DEFAULT_PROGRESS = Path(__file__).with_name("stage2_tasks.json")


@contextmanager
def progress(description: str, *, total: int | None = None, unit: str = "step", mininterval: float = 0):
    if tqdm is not None:
        with tqdm(desc=description, total=total, unit=unit, ascii=True,
                  dynamic_ncols=True, mininterval=mininterval) as bar:
            yield bar
        return
    bar = _ConsoleBar(description, total, unit, mininterval)
    bar.update(0)
    try:
        yield bar
    finally:
        print(file=sys.stderr)


class _ConsoleBar:
    def __init__(self, description, total, unit, mininterval):
        self.description, self.total, self.unit = description, total, unit
        self.mininterval = mininterval
        self.done, self.last_draw = 0, -float("inf")
        self.detail = ""

    def update(self, n=1):
        self.done += n
        now = time.monotonic()
        if now - self.last_draw >= self.mininterval or self.done == self.total:
            line = (render_bar(self.description, self.done, self.total, self.unit) if self.total else
                    f"{self.description} {self.done}{'/0' if self.total == 0 else ''} {self.unit}")
            print(f"\r{line} {self.detail}", end="", file=sys.stderr, flush=True)
            self.last_draw = now

    def set_postfix_str(self, detail, refresh=True):
        self.detail = detail
        if refresh:
            self.update(0)


def render_bar(label: str, done: int, total: int, unit: str, width: int = 10) -> str:
    fraction = done / total
    filled = round(width * fraction)
    bar = "#" * filled + "-" * (width - filled)
    return f"{label} [{bar}] {done}/{total} {unit} ({fraction:.0%})"


def write_bytes(path: Path, content: bytes) -> None:
    """Replace a file only after its new contents have been written and closed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, prefix=".stage2-", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, content: dict) -> None:
    write_bytes(path, (json.dumps(content, indent=2) + "\n").encode("utf-8"))


@contextmanager
def project_lock(root: Path, *, name: str = "stage2", blocking: bool = True):
    """Serialize report writes or prevent overlapping runs of one extractor."""
    path = root / "data" / f".{name}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
            msvcrt.locking(lock.fileno(), mode, 1)
            try:
                yield
            finally:
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            mode = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(lock, mode)
            yield  # Closing the descriptor releases the POSIX lock.


def load_progress(root: Path) -> dict:
    path = root / PROGRESS_MANIFEST
    if not path.is_file():
        path = DEFAULT_PROGRESS
    return json.loads(path.read_text(encoding="utf-8"))


def finish_run(root: Path, milestone_id: str, *, completed: tuple[str, ...] = ()) -> None:
    """Record completed tasks and display the calling milestone and project bars."""
    reports = root / "reports"
    manifest_path = root / PROGRESS_MANIFEST
    with project_lock(root):
        manifest = load_progress(root)
        milestones = manifest["milestones"]
        tasks = milestones[milestone_id]["tasks"]
        changed = False
        for task_id in completed:
            if not tasks[task_id]["complete"]:
                tasks[task_id]["complete"] = True
                changed = True

        bars = {}
        finished = 0
        for key, milestone in milestones.items():
            milestone_tasks = milestone["tasks"].values()
            done = sum(task["complete"] for task in milestone_tasks)
            total = len(milestone_tasks)
            bars[key] = render_bar(f"{key} {milestone['title']}", done, total, "tasks", total)
            finished += done == total

        overall = render_bar("Stage 2 Project", finished, len(milestones), "milestones")
        markdown = ["# Stage 2 progress", "", "```text", overall, "```", ""]
        for key, milestone in milestones.items():
            markdown.extend([f"## {key} {milestone['title']}", "", "```text", bars[key], "```", ""])
            for task in milestone["tasks"].values():
                mark = "x" if task["complete"] else " "
                markdown.append(f"- [{mark}] {task['label']}")
            markdown.append("")

        if changed or not manifest_path.exists():
            write_json(manifest_path, manifest)
        write_bytes(reports / "PROGRESS.md", "\n".join(markdown).encode("utf-8"))

    print(bars[milestone_id])
    print(overall)
