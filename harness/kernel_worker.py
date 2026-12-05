"""The Python kernel: runs code cells in one persistent namespace. CPU only, no network.

/model        the checkpoint, read-only
/reference    another checkpoint to compare with (when configured), read-only
/work         read-write; forward passes write their files here
/work/edited  tensors written by save_edit; applied to the model before every forward pass

Helpers: NAMES, load, load_original, load_reference (with /reference), save_edit, drop_edit, edited, tok.
As in a notebook, the value of a final bare expression is printed. Protocol: one JSON line {"code": ...}
per cell on stdin, one MARK-prefixed JSON line back.
"""
import ast
import contextlib
import ctypes
import io
import json
import math
import os
import platform
import struct
import sys
import traceback
from pathlib import Path


def _no_network():
    """A seccomp filter for this process and all its children: socket() and io_uring fail, so no network.

    Can't be undone. x86-64 only (other ABIs are killed, so they can't be used to get around it)."""
    if platform.machine() != "x86_64":
        raise SystemExit("this kernel needs x86-64")
    LD, JEQ, JGE, RET = 0x20, 0x15, 0x35, 0x06  # BPF: load word, jump if ==, jump if >=, return
    ALLOW, KILL, EPERM = 0x7FFF0000, 0x80000000, 0x00050001

    def ins(code, jt, jf, k):
        return struct.pack("HBBI", code, jt, jf, k)
    prog = [ins(LD, 0, 0, 4), ins(JEQ, 1, 0, 0xC000003E), ins(RET, 0, 0, KILL),  # arch must be x86-64
            ins(LD, 0, 0, 0),                                                  # the syscall number
            ins(JGE, 0, 1, 0x40000000), ins(RET, 0, 0, EPERM),                  # x32 ABI
            ins(JEQ, 0, 1, 41), ins(RET, 0, 0, EPERM),                          # socket
            ins(JEQ, 0, 1, 425), ins(RET, 0, 0, EPERM),                         # io_uring_setup
            ins(RET, 0, 0, ALLOW)]
    buf = ctypes.create_string_buffer(b"".join(prog))

    class Prog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
    fprog = Prog(len(prog), ctypes.addressof(buf))
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, ctypes.byref(fprog), 0, 0):  # NO_NEW_PRIVS, SECCOMP filter
        raise SystemExit(f"could not install the network filter (errno {ctypes.get_errno()})")


import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from edits import DEFAULT_PROTECTED, check_edit, edit_file_name, name_from_file  # edits.py sits next to this file

MARK = "\x00K "
WEIGHTS = Path(os.environ["KERNEL_MODEL"])
EDITS = Path(os.environ["KERNEL_EDITS"])
torch.set_grad_enabled(False)
PROTECTED = json.loads(os.environ.get("KERNEL_PROTECTED") or "null") or DEFAULT_PROTECTED

def _index(folder):
    """Tensor name -> the safetensors file holding it."""
    out = {}
    for f in sorted(Path(folder).glob("*.safetensors")):
        with safe_open(f, "pt") as sf:
            for k in sf.keys():
                out[k] = f
    return out


_INDEX = _index(WEIGHTS)
_REF_INDEX = _index(os.environ["KERNEL_REFERENCE"]) if os.environ.get("KERNEL_REFERENCE") else None


NAMES = list(_INDEX)


def load(name, original=False):
    """A tensor as float32 on CPU: your edit if there is one, else the original."""
    if name not in _INDEX:
        raise KeyError(f"unknown tensor {name!r}; see NAMES")
    p = EDITS / edit_file_name(name)
    if not original and p.exists():
        return load_file(p)[name]
    with safe_open(_INDEX[name], "pt") as sf:
        return sf.get_tensor(name).float()


def load_original(name):
    """The original tensor as float32 on CPU."""
    return load(name, original=True)


def load_reference(name):
    """The tensor in the reference checkpoint, as float32 on CPU."""
    if name not in _REF_INDEX:
        raise KeyError(f"unknown tensor {name!r} in the reference")
    with safe_open(_REF_INDEX[name], "pt") as sf:
        return sf.get_tensor(name).float()


def save_edit(name, tensor):
    """Replace a tensor. Applied to the model before the next forward pass."""
    if name not in _INDEX:
        raise KeyError(f"unknown tensor {name!r}; see NAMES")
    t = torch.as_tensor(tensor).detach().float().cpu().contiguous()
    reason = check_edit(name, t, load(name, original=True), PROTECTED)
    if reason:
        raise ValueError(f"edit refused: {reason}")
    EDITS.mkdir(parents=True, exist_ok=True)
    dst = EDITS / edit_file_name(name)
    tmp = dst.with_name(dst.name + ".tmp")
    save_file({name: t}, str(tmp))
    os.replace(tmp, dst)
    print(f"saved edit: {name}")


def drop_edit(name):
    """Undo an edit, restoring the original tensor."""
    p = EDITS / edit_file_name(name)
    if p.exists():
        p.unlink()
        print(f"dropped edit: {name}")
    else:
        print(f"no edit to drop for {name}")


def edited():
    """Names of the tensors you have edited."""
    return sorted(name_from_file(p) for p in EDITS.glob("*.safetensors"))


tok = Tokenizer.from_file(str(WEIGHTS / "tokenizer.json"))


def main():
    """Read code cells from stdin, run them in one namespace, send back what they printed."""
    _no_network()  # before any cell runs
    # Keep the protocol on a private copy of stdout; anything else written to fd 1 goes nowhere.
    proto = os.fdopen(os.dup(1), "w")
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)

    ns = {"np": np, "torch": torch, "math": math, "json": json, "NAMES": NAMES, "load": load,
          "load_original": load_original, "save_edit": save_edit, "drop_edit": drop_edit, "edited": edited,
          "tok": tok, "__name__": "__kernel__"}
    if _REF_INDEX is not None:
        ns["load_reference"] = load_reference

    def reply(obj):
        proto.write(MARK + json.dumps(obj) + "\n")
        proto.flush()

    reply({"ready": True, "n_tensors": len(_INDEX)})
    for line in sys.stdin:
        code = json.loads(line)["code"]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                tree = ast.parse(code, "<run_python>")
                last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
                exec(compile(tree, "<run_python>", "exec"), ns)
                if last is not None:
                    value = eval(compile(ast.Expression(last.value), "<run_python>", "eval"), ns)
                    if value is not None:
                        print(repr(value))
            except BaseException:  # keep the kernel alive through SystemExit etc.
                traceback.print_exc(limit=5)
        reply({"output": buf.getvalue()})


if __name__ == "__main__":
    main()
