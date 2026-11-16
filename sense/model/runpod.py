"""One Runpod pod for the whole training (AGENTS.md "Then the cloud run"): deploy on Secure Cloud with a random
name, read its status, list the account's pods, terminate. The key is read from the workspace's `.env` and never
printed; the SSH key is sent without its comment.

    python -m sense.model.runpod deploy <random-name> <image> [--gpu "NVIDIA A40"] [--disk 40]
    python -m sense.model.runpod status <pod-id>
    python -m sense.model.runpod pods
    python -m sense.model.runpod terminate <pod-id>
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

from sense.core.paths import ROOT

ENV = ROOT.parent.parent / ".env"
API = "https://api.runpod.io/graphql"


def key(env: Path = ENV) -> str:
    pairs = dict(line.split("=", 1) for line in env.read_text().splitlines() if "=" in line and not line.startswith("#"))
    return pairs["RUNPOD_API_KEY"].strip().strip('"')


def gql(query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
    request = urllib.request.Request(API, json.dumps({"query": query, "variables": variables or {}}).encode(),
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {key()}", "User-Agent": "client/1.0"})
    return json.load(urllib.request.urlopen(request, timeout=60))


def deploy(name: str, image: str, gpu: str, disk: int) -> dict[str, Any]:
    public = " ".join((Path.home() / ".ssh/id_ed25519.pub").read_text().split()[:2])
    pod = {"cloudType": "SECURE", "gpuCount": 1, "gpuTypeId": gpu, "name": name, "imageName": image, "containerDiskInGb": disk,
           "volumeInGb": 0, "ports": "22/tcp", "startSsh": True, "supportPublicIp": True, "env": [{"key": "PUBLIC_KEY", "value": public}]}
    return gql("mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) { id costPerHr machineId } }",
               {"input": pod})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("deploy")
    d.add_argument("name")
    d.add_argument("image")
    d.add_argument("--gpu", default="NVIDIA A40")
    d.add_argument("--disk", type=int, default=40)
    for cmd in ("status", "terminate"):
        sub.add_parser(cmd).add_argument("pod")
    sub.add_parser("pods")
    args = parser.parse_args()
    if args.cmd == "deploy":
        out = deploy(args.name, args.image, args.gpu, args.disk)
    elif args.cmd == "status":
        out = gql('query { pod(input:{podId:"%s"}) { id desiredStatus costPerHr runtime { uptimeInSeconds '
                  'ports { ip isIpPublic privatePort publicPort } gpus { id } } } }' % args.pod)
    elif args.cmd == "terminate":
        out = gql('mutation { podTerminate(input:{podId:"%s"}) }' % args.pod)
    else:
        out = gql("query { myself { pods { id name desiredStatus costPerHr } } }")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
