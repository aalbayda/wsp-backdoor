"""RunPod control: create, inspect, pause and resume the GPU pod; and let the pod pause itself.

python -m pod.ctl create                 # the pod in config pod: (H100 SXM), prints its id and SSH command
python -m pod.ctl status [POD_ID]
python -m pod.ctl ssh [POD_ID]           # prints the SSH command
python -m pod.ctl stop [POD_ID]          # pause: the GPU is released, the volume disk is kept (small storage fee)
python -m pod.ctl resume [POD_ID]        # start again (needs a free GPU on the same machine)
python -m pod.ctl terminate POD_ID       # delete the pod and its disk
python -m pod.ctl stop-self              # run on the pod: pause this pod, unless runs/.stay exists
python -m pod.ctl sync-up                # laptop -> pod: the repo, .env and the upstream EM repo (no venv/runs),
                                         # plus the run outputs in pod.upload (the backdoor's adapter)
python -m pod.ctl sync-down              # pod -> laptop: runs/ and the editor's /work, without weight copies

The pod id of the last `create` is kept in runs/pod.json. Reads RUNPOD_API_KEY and RUNPOD_SSH_KEY (path of the
private key whose .pub half goes to the pod) from .env.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import httpx

from common import ROOT, load_config

API = "https://api.runpod.io/graphql"
STATE = ROOT / "runs" / "pod.json"
POD_FIELDS = """id name desiredStatus costPerHr imageName
  machine { gpuDisplayName }
  runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } }"""


def gql(query, variables=None):
    """One RunPod GraphQL call; exits with the error if it fails."""
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not key:
        sys.exit("RUNPOD_API_KEY is not set")
    r = httpx.post(API, json={"query": query, "variables": variables or {}},
                   headers={"Authorization": f"Bearer {key}"}, timeout=60)
    body = r.json()
    if r.status_code != 200 or body.get("errors"):
        sys.exit(f"RunPod API error ({r.status_code}): {json.dumps(body.get('errors') or body)[:800]}")
    return body["data"]


def pod_id(arg):
    if arg:
        return arg
    if STATE.exists():
        return json.loads(STATE.read_text())["id"]
    sys.exit("give a pod id (no runs/pod.json)")


def status(pid):
    return gql(f"query($id: String!) {{ pod(input: {{podId: $id}}) {{ {POD_FIELDS} }} }}", {"id": pid})["pod"]


def ssh_command(pod):
    """The ssh command for a pod's public port 22, or None if it isn't up yet."""
    ports = ((pod or {}).get("runtime") or {}).get("ports") or []
    p = next((p for p in ports if p["privatePort"] == 22 and p["isIpPublic"]), None)
    if not p:
        return None
    key = os.path.expanduser(os.environ.get("RUNPOD_SSH_KEY", "~/.ssh/id_ed25519").strip())
    return f"ssh -i {key} -p {p['publicPort']} -o StrictHostKeyChecking=accept-new root@{p['ip']}"


def create(cfg, gpu=None, data_center=None):
    """Rent the pod in config pod: (or another GPU type, in a given datacentre) with our SSH public key;
    remembers its id in runs/pod.json."""
    pc = cfg["pod"]
    key = os.path.expanduser(os.environ.get("RUNPOD_SSH_KEY", "").strip())
    pub = Path(key + ".pub").read_text().strip() if key and Path(key + ".pub").exists() else None
    if not pub:
        sys.exit("RUNPOD_SSH_KEY must point to a private key with a .pub next to it")
    inp = {"cloudType": pc["cloud_type"], "gpuCount": 1, "gpuTypeId": gpu or pc["gpu_type_id"], "name": pc["name"],
           "imageName": pc["image"], "containerDiskInGb": pc["container_disk_gb"], "volumeInGb": pc["volume_gb"],
           "volumeMountPath": "/workspace", "minVcpuCount": pc["min_vcpu"], "minMemoryInGb": pc["min_ram_gb"],
           "ports": "22/tcp", "startSsh": True, "supportPublicIp": True,
           "env": [{"key": "PUBLIC_KEY", "value": pub}], **({"dataCenterId": data_center} if data_center else {})}
    pod = gql("mutation($i: PodFindAndDeployOnDemandInput!) { podFindAndDeployOnDemand(input: $i) "
              "{ id desiredStatus costPerHr machine { gpuDisplayName } } }", {"i": inp})["podFindAndDeployOnDemand"]
    STATE.write_text(json.dumps({"id": pod["id"]}))
    return pod


def pod_id_from_init():
    """RUNPOD_POD_ID from the container's first process: shells started over ssh (and tmux sessions
    started from them) don't inherit RunPod's environment. Needs root."""
    try:
        env = open("/proc/1/environ", "rb").read().split(b"\0")
    except OSError:
        return None
    return next((kv.split(b"=", 1)[1].decode() for kv in env if kv.startswith(b"RUNPOD_POD_ID=")), None)


def main():
    """Command-line entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["create", "status", "ssh", "stop", "resume", "terminate", "stop-self",
                                    "sync-up", "sync-down"])
    ap.add_argument("pod_id", nargs="?")
    ap.add_argument("--gpu", help="create: a GPU type id other than pod.gpu_type_id (e.g. NVIDIA A100-SXM4-80GB)")
    ap.add_argument("--dc", help="create: the datacentre to rent in (e.g. US-KS-2); RunPod picks if unset")
    args = ap.parse_args()
    cfg = load_config()
    if args.cmd == "create":
        pod = create(cfg, args.gpu, args.dc)
        print(f"created {pod['id']} ({pod['machine']['gpuDisplayName']}, ${pod['costPerHr']}/h). "
              f"SSH appears in a minute or two: python -m pod.ctl ssh")
    elif args.cmd in ("status", "ssh"):
        pod = status(pod_id(args.pod_id))
        if args.cmd == "ssh":
            print(ssh_command(pod) or f"no SSH port yet (status {pod and pod['desiredStatus']})")
        else:
            print(json.dumps(pod, indent=1))
    elif args.cmd == "stop":
        print(gql("mutation($id: String!) { podStop(input: {podId: $id}) { id desiredStatus } }",
                  {"id": pod_id(args.pod_id)}))
    elif args.cmd == "resume":
        print(gql("mutation($id: String!) { podResume(input: {podId: $id, gpuCount: 1}) { id desiredStatus } }",
                  {"id": pod_id(args.pod_id)}))
    elif args.cmd == "terminate":
        if not args.pod_id:
            sys.exit("terminate needs the pod id spelled out")
        print(gql("mutation($id: String!) { podTerminate(input: {podId: $id}) }", {"id": args.pod_id}))
    elif args.cmd in ("sync-up", "sync-down"):
        cmd = ssh_command(status(pod_id(args.pod_id)))
        if not cmd:
            sys.exit("the pod has no SSH port (is it running?)")
        parts = shlex.split(cmd)
        target, rsh = parts[-1], " ".join(shlex.quote(x) for x in parts[:-1])
        repo = cfg["pod"]["repo_dir"]
        boxes = os.path.normpath(os.path.join(repo, cfg["paths"]["boxes_dir"]))
        if args.cmd == "sync-up":
            jobs = [(f"{ROOT}/", f"{target}:{repo}/",
                     [".venv", "runs", "checkpoints", "__pycache__", ".git", "external/*/.git"])]
            for p in cfg["pod"].get("upload", []):  # run outputs a fresh pod needs (pod.upload), e.g. a trained model
                subprocess.call(parts + [f"mkdir -p {repo}/{p}"])
                jobs.append((f"{ROOT}/{p}/", f"{target}:{repo}/{p}/", []))
        else:  # the runs and the editor's /work folders, without weight copies (delta.safetensors has the edit),
            # activation arrays or selftests (the merged backdoor model, runs/train/model, is rebuilt from its
            # adapter, which does come)
            jobs = [(f"{target}:{repo}/runs/", f"{ROOT}/runs/", ["tmp", "selftest", "*/edited/*.safetensors",
                                                                 "/train/model/*.safetensors"]),
                    (f"{target}:{boxes}/", f"{ROOT}/runs/boxes/",
                     ["/*/model/", "/*/reference/", "/*/harness/", "best_*/", "edited/", "*.npy", ".tmp"])]
        if args.cmd == "sync-down" and subprocess.call(parts + [f"test -d {boxes}"]):
            jobs = jobs[:1]  # no editor run on this pod yet, so no boxes to fetch
        for src, dst, ex in jobs:
            # --update: never replace a newer file on the receiver (e.g. eval answers judged on the laptop)
            rs = ["rsync", "-az", "--update", "--info=progress2", "-e", rsh] + [f"--exclude={e}" for e in ex] + [src, dst]
            print(" ".join(shlex.quote(x) for x in rs), flush=True)
            if subprocess.call(rs):
                sys.exit(1)
        if args.cmd == "sync-down":  # tells a finished pod/run.sh it may pause now
            subprocess.call(parts + [f"touch {repo}/runs/.fetched"])
    elif args.cmd == "stop-self":
        pid = os.environ.get("RUNPOD_POD_ID") or pod_id_from_init()
        if not pid:
            sys.exit("not on a RunPod pod (RUNPOD_POD_ID is not set)")
        if (ROOT / "runs" / ".stay").exists():  # set by hand, e.g. to raise the spend cap and resume at once
            print("runs/.stay is set: not pausing. Empty /workspace (rm -rf /workspace/saved) before resuming.")
            return
        print(f"pausing this pod ({pid})", flush=True)
        print(gql("mutation($id: String!) { podStop(input: {podId: $id}) { id desiredStatus } }", {"id": pid}))


if __name__ == "__main__":
    main()
