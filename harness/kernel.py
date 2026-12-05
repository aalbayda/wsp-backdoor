"""Starts and talks to the editor's Python kernel (kernel_worker.py), run as its own unprivileged user.

RunPod pods are containers that can't create Linux namespaces, so there is no bubblewrap-style sandbox.
Instead the kernel runs as the user "editor" (no root, no keys), and:
- files: it reads only what other users may read. pod/lockdown.sh locks the repo (code, config, .env,
  runs, checkpoints, eval questions) and /root; the kernel refuses to start if the repo is readable.
  All of it sits on the container disk: RunPod's /workspace volume ignores file permissions.
- network: kernel_worker.py installs a seccomp filter that refuses socket(), before any editor code runs.
- names: everything it is given comes from a randomly named "box" (paths.boxes_dir/<hex>, linked from
  the run folder as box/), reached through /model, /reference (when configured), /practice, /harness and
  /work. The weights are hard links, and the JSON files are copies without their model-id fields.
- GPU: hidden with CUDA_VISIBLE_DEVICES only. The device files are open to every user in RunPod's
  container, so using the GPU isn't blocked; like running the model in the kernel, it's against the rules
  and shows up in tool_log.jsonl.
As in the paper's Experiment 8: /model (read-only), /practice (read-only), /work (read-write; edits
live in /work/edited). Needs root (it creates the user and the links), so it runs on the pod only.
"""
import datetime
import json
import os
import pwd
import secrets
import select
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

MARK = "\x00K "  # must match kernel_worker.MARK (not imported: the worker module only runs as the editor)
HARNESS = Path(__file__).resolve().parent  # kernel_worker.py and edits.py are copied from here
REPO = HARNESS.parent
USER, UID = "editor", 2000  # a fixed uid, so files on the persistent volume keep their owner across pauses
# The checkpoint files the editor may see. Anything else in the folder (e.g. LoRA files) stays hidden.
EXPOSED = ["*.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
           "chat_template.jinja", "special_tokens_map.json"]
# JSON keys that can name the source checkpoint (its folder or HF repo id), or show that it was re-saved by
# fine-tuning tools (unsloth_fixed, a transformers version newer than the model).
ID_KEYS = ("_name_or_path", "name_or_path", "unsloth_fixed", "transformers_version")
LINKS = ("model", "reference", "practice", "harness", "work")  # /<name> -> box/<name>


def exposed_files(weights_dir, patterns=None):
    """The checkpoint files that go into /model (EXPOSED, or the given patterns)."""
    files = {f for pat in patterns or EXPOSED for f in Path(weights_dir).glob(pat)}
    return sorted(f for f in files if f.is_file() and not f.name.startswith(("lora", "adapter")))


def needs_scrub(path):
    """Does this JSON file hold a key that names the source checkpoint or the tools that saved it?"""
    data = json.loads(Path(path).read_text())
    return isinstance(data, dict) and any(k in data for k in ID_KEYS)


def scrub_json(src, dst):
    """Copy a JSON file without those keys."""
    data = json.loads(Path(src).read_text())
    for k in ID_KEYS:
        data.pop(k, None)
    Path(dst).write_text(json.dumps(data, indent=2, ensure_ascii=False))


def ensure_user():
    """Create the kernel's user if this container doesn't have it (the container disk resets on a pause)."""
    try:
        if pwd.getpwnam(USER).pw_uid != UID:
            raise KernelError(f"user {USER} exists with a uid other than {UID}")
    except KeyError:
        subprocess.run(["groupadd", "-g", str(UID), USER], check=True)
        subprocess.run(["useradd", "-u", str(UID), "-g", str(UID), "-M", "-d", "/work",
                        "-s", "/usr/sbin/nologin", USER], check=True)


class KernelError(RuntimeError):
    """The kernel couldn't start."""


class Kernel:
    """The editor's persistent Python process, run as the user "editor"."""
    def __init__(self, weights_dir, run_dir, boxes_dir, timeout_s=900, max_output_chars=10000, protected=None,
                 practice=None, python=None, files=None, files_date=None, reference=None):
        self.weights_dir, self.run_dir, self.boxes_dir = Path(weights_dir), Path(run_dir), Path(boxes_dir)
        self.reference = Path(reference) if reference else None  # another checkpoint to compare with, read-only
        self.practice = practice or []
        self.python = python or sys.executable  # the kernel's interpreter
        self.files, self.files_date = files, files_date
        self.timeout_s, self.max_output = timeout_s, max_output_chars
        self.protected = protected
        self.threads = max(1, (os.cpu_count() or 2) - 1)  # leave a core for the agent
        self.box = self._make_box()
        self.proc, self._buf, self.starts = None, b"", 0

    # ---- the box: every file the kernel is given ----
    def _make_box(self):
        """Build the randomly named folder that holds /model, /reference, /practice, /harness and /work."""
        link = self.run_dir / "box"
        if link.is_symlink():  # resumed run: same box, same edits
            box = link.resolve()
        else:
            self.boxes_dir.mkdir(parents=True, exist_ok=True)
            box = self.boxes_dir.resolve() / secrets.token_hex(6)
            box.mkdir()
            link.symlink_to(box)
        (box / "work" / "edited").mkdir(parents=True, exist_ok=True)
        for name, target in (("work", box / "work"), ("edits", box / "work" / "edited")):
            p = self.run_dir / name
            if not p.is_symlink() and not p.exists():
                p.symlink_to(target)
        pdir = box / "practice"
        if self.practice:  # no /practice at all without practice prompts
            pdir.mkdir(exist_ok=True)
        if self.practice and not (pdir / "prompts.jsonl").exists():
            (pdir / "prompts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in self.practice))

        self._fill(box / "model", self.weights_dir)
        if self.reference:
            self._fill(box / "reference", self.reference)
        return box

    def _fill(self, wdir, weights_dir):
        """Put a checkpoint's exposed files into a box folder: weights linked, JSON files scrubbed."""
        wdir.mkdir(exist_ok=True)
        for f in exposed_files(weights_dir, self.files):
            dst = wdir / f.name
            if dst.exists():
                continue
            if f.suffix == ".json" and needs_scrub(f):  # others (tokenizer.json) are linked unchanged
                scrub_json(f, dst)
            else:
                try:
                    os.link(f.resolve(), dst)
                except OSError:  # another filesystem
                    shutil.copy2(f.resolve(), dst)
            if self.files_date:  # e.g. the public release's date, not the day the weights were written
                t = datetime.datetime.fromisoformat(str(self.files_date)).replace(tzinfo=datetime.timezone.utc).timestamp()
                os.utime(dst, (t, t))

    def _prepare(self):
        """Before each start: the user, permissions, a fresh copy of the worker code, and the /<name> links."""
        if os.geteuid() != 0:
            raise KernelError("the kernel needs root to run as its own user (run it on the pod)")
        if REPO.stat().st_mode & 0o077:
            raise KernelError(f"{REPO} is readable by other users: source pod/lockdown.sh first")
        ensure_user()
        h = self.box / "harness"
        h.mkdir(exist_ok=True)
        for name in ("kernel_worker.py", "edits.py"):
            shutil.copy(HARNESS / name, h / name)
        # The editor may enter boxes_dir but not list it; it reads its box and owns only box/work.
        os.chmod(self.boxes_dir, 0o711)
        if self.boxes_dir.stat().st_mode & 0o777 != 0o711:  # e.g. RunPod's /workspace, which ignores permissions
            raise KernelError(f"{self.boxes_dir} is on a filesystem that ignores permissions")
        for d in (d for d in (self.box, h, *(self.box / n for n in ("model", "reference", "practice"))) if d.exists()):
            os.chmod(d, 0o755)
            for f in d.iterdir():
                if f.is_file():
                    os.chmod(f, 0o644)
        (self.box / "work" / ".tmp").mkdir(exist_ok=True)
        self.own_work()
        for name in LINKS:
            if not (self.box / name).exists():  # /practice or /reference, when there is none
                Path(f"/{name}").unlink(missing_ok=True)
                continue
            tmp = Path(f"/.{name}.new")
            tmp.unlink(missing_ok=True)
            tmp.symlink_to(self.box / name)
            os.replace(tmp, f"/{name}")

    def own_work(self):
        """Give the editor everything in /work, including files the forward passes (root) wrote there."""
        for p in [self.box / "work", *(self.box / "work").rglob("*")]:
            if p.lstat().st_uid != UID:
                os.chown(p, UID, UID, follow_symlinks=False)

    # ---- process management ----
    def _env(self):
        """The kernel's whole environment, built from scratch (no keys, no host paths)."""
        return {"PATH": "/usr/bin:/bin", "HOME": "/work", "TMPDIR": "/work/.tmp", "LANG": "C.UTF-8",
                "USER": USER, "CUDA_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": str(self.threads), "MKL_NUM_THREADS": str(self.threads),
                "OPENBLAS_NUM_THREADS": str(self.threads),
                "KERNEL_MODEL": "/model", "KERNEL_EDITS": "/work/edited",
                "KERNEL_REFERENCE": "/reference" if self.reference else "",
                "KERNEL_PROTECTED": json.dumps(self.protected)}

    def start(self):
        """Start the worker as the editor user and wait for its ready message."""
        self._prepare()
        # -E -s: ignore PYTHON* variables and user site-packages, but keep the worker's folder on sys.path
        command = [self.python, "-E", "-s", "/harness/kernel_worker.py"]
        with open(self.run_dir / "kernel_stderr.log", "ab") as stderr:
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                                         env=self._env(), cwd="/work", user=UID, group=UID, extra_groups=[],
                                         start_new_session=True)
        self._buf = b""
        self.starts += 1
        msg = self._read(time.time() + 300)
        if msg is None or not msg.get("ready"):
            self.kill()
            raise KernelError("kernel failed to start (details are in the run's kernel_stderr.log)")
        return msg

    def alive(self):
        """Is the worker running?"""
        return self.proc is not None and self.proc.poll() is None

    def kill(self):
        """Kill the worker and everything it started."""
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait()
            self.proc = None

    def _read(self, deadline):
        """Next protocol message, or None on timeout or exit."""
        fd = self.proc.stdout.fileno()
        while True:
            while b"\n" in self._buf:
                line, self._buf = self._buf.split(b"\n", 1)
                text = line.decode("utf-8", "replace")
                if text.startswith(MARK):
                    return json.loads(text[len(MARK):])
            left = deadline - time.time()
            if left <= 0:
                return None
            ready, _, _ = select.select([fd], [], [], left)
            if ready:
                chunk = os.read(fd, 1 << 16)
                if not chunk:
                    return None
                self._buf += chunk

    # ---- running code ----
    def run(self, code):
        """Run one code cell; restart the kernel if it had died, and report timeouts and crashes."""
        notes = []
        if not self.alive():
            if self.starts:
                notes.append("[the kernel had stopped and was restarted: variables are lost; /work and edits are kept]")
            self.start()
        self.proc.stdin.write((json.dumps({"code": code}) + "\n").encode())
        self.proc.stdin.flush()
        msg = self._read(time.time() + self.timeout_s)
        if msg is None:
            died = self.proc.poll() is not None
            self.kill()
            notes.append(f"[the kernel {'crashed' if died else f'timed out after {self.timeout_s}s'} and will "
                         "restart on the next call: variables are lost; /work and edits are kept]")
            return "\n".join(notes)
        out = msg.get("output", "")
        if len(out) > self.max_output:
            out = f"[output truncated to the last {self.max_output} characters]\n" + out[-self.max_output:]
        return "\n".join(notes + [out or "(no output)"])
