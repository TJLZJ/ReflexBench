"""Mirror the NVIDIA 5.1 assets used by ReflexBench, preserving relative paths."""
import argparse
import hashlib
import json
import re
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import requests
from pxr import Sdf
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/"
ROOTS = [
    "Isaac/IsaacLab/Robots/FrankaEmika/panda_instanceable.usd",
    "Isaac/Props/Mugs/SM_Mug_A2.usd",
    "Isaac/Props/KLT_Bin/small_KLT_visual_collision.usd",
    "Isaac/Props/Conveyors/ConveyorBelt_A06.usd",
    "Isaac/Props/Blocks/DexCube/dex_cube_instanceable.usd",
    "Isaac/Props/Food/mac_n_cheese.usd",
    "Isaac/Environments/Grid/default_environment.usd",
    "Isaac/Props/UIElements/frame_prim.usd",
]
parser = argparse.ArgumentParser()
parser.add_argument("destination", type=Path)
args = parser.parse_args()
dest = args.destination.resolve()
dest.mkdir(parents=True, exist_ok=True)

def download(url):
    if not url.startswith(BASE):
        raise ValueError(f"Asset outside fixed NVIDIA 5.1 root: {url}")
    target = (dest / unquote(url[len(BASE):])).resolve()
    if not target.is_relative_to(dest):
        raise ValueError(url)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
        with session.get(url, timeout=(20, 120), stream=True) as response:
            response.raise_for_status()
            temp = target.with_name(target.name + ".part")
            with temp.open("wb") as stream:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
            temp.replace(target)
    refs = []
    if target.suffix.lower() in {".usd", ".usda", ".usdc"}:
        layer = Sdf.Layer.FindOrOpen(str(target))
        if layer is None:
            raise RuntimeError(f"Invalid USD: {target}")
        for reference in re.findall(r"@([^@\n]+)@", layer.ExportToString()):
            if reference in {"OmniPBR.mdl", "OmniGlass.mdl", "OmniSurface.mdl"}:
                continue  # Kit supplies these modules on its MDL search path.
            reference = reference.split("[", 1)[0]  # Download the whole USDZ archive.
            if reference.startswith("omniverse:"):
                raise RuntimeError(f"Unexpected Nucleus reference: {reference}")
            refs.append(urljoin(url, reference))
    elif target.suffix.lower() == ".mdl":
        for reference in re.findall(r'"([^"\n]+\.(?:png|jpg|jpeg|exr|hdr))"', target.read_text()):
            refs.append(urljoin(url, reference))
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"ASSET {target.relative_to(dest)} {target.stat().st_size}", flush=True)
    return refs, {"url": url, "path": str(target.relative_to(dest)), "sha256": digest, "bytes": target.stat().st_size}

seen = {BASE + path for path in ROOTS}
manifest = []
with ThreadPoolExecutor(max_workers=4) as pool:
    pending = {pool.submit(download, url) for url in seen}
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            refs, record = future.result()
            manifest.append(record)
            for ref in set(refs) - seen:
                seen.add(ref)
                pending.add(pool.submit(download, ref))
(dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"ASSET_MIRROR_COMPLETE files={len(manifest)}", flush=True)
