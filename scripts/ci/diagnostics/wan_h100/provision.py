"""Prepare private, commit-pinned HF caches and attest a historical Wan arm."""

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
if __name__ == "__main__":
    sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "hq_h100"))
import support as hq  # noqa: E402

WAN = "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers"
REV = "eb849f76dfa246545b65774a9e25943ee69b3fa3"
MOVA = "OpenMOSS-Team/MOVA-360p"
CLIP = "openai/clip-vit-large-patch14"
CLIP_REV = "32bd64288804d66eefd0ccbe215aa642df71cc41"
# CLIPProcessor and CLIPModel use individual Hub files, not a full snapshot.
# Only the native PyTorch safetensors checkpoint is needed.
CLIP_FILES = (
    ("config.json", 4519, "2c19f6666e0e163c7954df66cb901353fcad088e"),
    ("preprocessor_config.json", 316, "5a12a1eb250987a4eee0e3e7d7338c4b22724be1"),
    ("tokenizer_config.json", 905, "702bb12920b291cade3706cf215c1604d2255d93"),
    ("special_tokens_map.json", 389, "9bfb42aa97dcd61e89f279ccaee988bccb4fabae"),
    ("tokenizer.json", 2224003, "580c79c6862f31d1f9bd08dd1a415ba0d0502cd9"),
    ("vocab.json", 961143, "4297ea6a8d2bae1fea8f48b45e257814dcb11f69"),
    ("merges.txt", 524619, "76e821f1b6f0a9709293c3b6b51ed90980b3166b"),
    (
        "model.safetensors",
        1710540580,
        "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb",
    ),
)
SIDES = {"A": "A", "B": "B", "D": "A"}
CORE = (*hq.CORE, "huggingface-hub")


class Rejected(ValueError):
    """Only fixed diagnostics or public manifest/package names may go in this message."""


def check(condition, reason):
    if not condition:
        raise Rejected(reason)


def wan_tree():
    # Public recursive /tree at REV, including non-model files: an unfiltered
    # Hub 1.33 offline snapshot checks every filename in this listing.
    files = {}
    for row in WAN_MANIFEST.splitlines():
        name, size, blob, *lfs = row.split()
        entry = {"size": int(size), "blob_id": blob}
        if lfs:
            sha, xet = lfs
            entry.update(lfs_sha256=sha, lfs_size=int(size), xet_hash=xet)
        files[name] = entry
    return {"format_version": 1, "files": files}


def specs():
    tree = wan_tree()
    files = [
        (name, e["size"], e.get("lfs_sha256", e["blob_id"]))
        for name, e in tree["files"].items()
    ]
    mova = next(m for m in hq.snapshot_specs() if m["id"] == MOVA)
    return [
        (WAN, REV, files, tree),
        (MOVA, mova["rev"], mova["files"], None),
        (CLIP, CLIP_REV, CLIP_FILES, None),
    ]


def model_dir(hub, repo):
    return hub / ("models--" + repo.replace("/", "--"))


def private_root(path):
    path = Path(path)
    check(not path.is_symlink(), "linked private root")
    root = path.resolve(strict=True)
    check(root.is_dir() and not root.is_relative_to(REPO), "invalid private root")
    st = root.stat()
    check(st.st_uid == os.getuid() and not st.st_mode & 0o077, "ROOT must be private")
    return root


def unlinked(path):
    # ROOT has already been canonicalized. No symlinked private ancestors.
    check(path.resolve() == path, "linked private path")
    return path


@contextmanager
def staging(target):
    unlinked(target)
    check(not target.exists() or not any(target.iterdir()), "cache already populated")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        hub = Path(tmp) / "hub"
        hub.mkdir(mode=0o700)
        yield hub
        # Publish refs/main together with all verified files, never a partial ref.
        hub.rename(target)


def fetch_public(repo, rev, name, dest, size):
    check(
        os.getenv("HF_HUB_OFFLINE", "").upper() not in {"1", "ON", "YES", "TRUE"},
        f"missing pinned local input: {repo}/{name}",
    )
    # Use only fixed public IDs/paths, with no netrc, cookies, proxy credentials,
    # Hub token, Xet cache, or shared write locations.
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
    with (
        build_opener(ProxyHandler({})).open(url, timeout=120) as src,
        dest.open("xb") as out,
    ):
        left = size
        while left:
            block = src.read(min(left, 4 << 20))
            if not block:
                break
            out.write(block)
            left -= len(block)
        check(not left and not src.read(1), f"invalid pinned size: {repo}/{name}")


def seed_file(shared, hub, repo, rev, file):
    name, size, oid = file
    cache = model_dir(shared, repo)
    dest = model_dir(hub, repo) / "snapshots" / rev / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    for candidate in (cache / "blobs" / oid, cache / "snapshots" / rev / name):
        src = candidate.resolve()
        check(src.is_relative_to(cache), "shared cache path escapes model directory")
        if src.is_file() and src.stat().st_size == size:
            if sys.platform == "linux":
                subprocess.run(
                    ["/bin/cp", "--reflink=auto", "--", src, dest],
                    check=True,
                    stderr=subprocess.DEVNULL,
                )
            else:
                shutil.copyfile(src, dest)
            break
    else:
        fetch_public(repo, rev, name, dest, size)
    check(
        dest.stat().st_size == size and hq.checksum(dest, oid, size) == oid,
        f"invalid pinned digest: {repo}/{name}",
    )
    dest.chmod(0o400)


def offline_check(hub, models):
    from huggingface_hub import hf_hub_download, snapshot_download

    kwargs = {"cache_dir": hub, "local_files_only": True, "token": False}
    for repo, rev, files, tree in models:
        snapshot = model_dir(hub, repo) / "snapshots" / rev
        if tree is not None:
            actual = snapshot_download(repo, **kwargs)
            check(Path(actual) == snapshot, "wrong offline snapshot")
        else:
            for name, _, _ in files:
                path = hf_hub_download(repo, name, **kwargs)
                check(Path(path) == snapshot / name, "wrong offline fixture file")


def metadata(dest, rev, tree):
    ref = dest / "refs/main"
    ref.parent.mkdir()
    ref.write_text(rev, encoding="ascii")
    ref.chmod(0o400)
    if tree is not None:
        path = dest / "trees" / f"{rev}.json"
        path.parent.mkdir()
        path.write_text(json.dumps(tree, indent=1), encoding="ascii")
        path.chmod(0o400)


def seed(root, shared):
    root, shared = private_root(root), Path(shared).resolve()
    check(
        not (shared.is_relative_to(root) or root.is_relative_to(shared)),
        "shared and private roots overlap",
    )
    models = specs()
    download_size = sum(size for _, _, files, _ in models for _, size, _ in files)
    try:
        hq.space(root, download_size + (110 << 30))
    except ValueError as exc:
        raise Rejected(
            "disk guard: insufficient space for seed and historical environments"
        ) from exc
    with staging(root / "hub") as hub:
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [
                pool.submit(seed_file, shared, hub, repo, rev, file)
                for repo, rev, files, _ in models
                for file in files
            ]
            try:
                for job in as_completed(jobs):
                    job.result()
            finally:
                for job in jobs:
                    job.cancel()
        for repo, rev, _, tree in models:
            metadata(model_dir(hub, repo), rev, tree)
        offline_check(hub, models)


def arm_cache(root, arm):
    check(arm in SIDES, "unknown arm")
    root = private_root(root)
    models = specs()
    with staging(root / "arms" / arm / "hf/hub") as hub:
        for repo, rev, files, tree in models:
            src = model_dir(root / "hub", repo)
            dest = model_dir(hub, repo)
            check(unlinked(src / "refs/main").read_text() == rev, "wrong frozen ref")
            if tree is not None:
                path = unlinked(src / "trees" / f"{rev}.json")
                check(hq.load(path) == tree, "wrong frozen Hub tree")
            for name, size, oid in files:
                rel = Path("snapshots") / rev / name
                source, target = unlinked(src / rel), dest / rel
                st = source.stat()
                check(
                    source.is_file()
                    and st.st_size == size
                    and not st.st_mode & 0o222
                    and st.st_nlink == 1,
                    "expected frozen private input",
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                if name.endswith(".safetensors"):
                    # Only immutable, already verified private weights are shared.
                    target.symlink_to(source)
                else:
                    shutil.copyfile(source, target)
                    check(
                        hq.checksum(target, oid, size) == oid,
                        "private metadata digest mismatch",
                    )
            metadata(dest, rev, tree)
        offline_check(hub, models)


def board_hash(root, cuda):
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    uuids = os.environ.get("WAN_UUIDS", "")
    check(
        mask == unlinked(root / "preflight/ordinals").read_text().strip()
        and re.fullmatch(r"(?:0|[1-9][0-9]*),(?:0|[1-9][0-9]*)", mask)
        and len(set(mask.split(","))) == 2
        and uuids == unlinked(root / "preflight/uuids").read_text().strip(),
        "preflight allocation changed",
    )
    ids = [u.lower().removeprefix("gpu-") for u in uuids.split(",")]
    check(
        len(ids) == len(set(ids)) == cuda.device_count() == 2
        and all(
            re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", u) for u in ids
        ),
        "invalid dual GPU allocation",
    )
    for i, expected in enumerate(ids):
        props = cuda.get_device_properties(i)
        check(
            props.name == "NVIDIA H100 80GB HBM3"
            and str(props.uuid).lower().removeprefix("gpu-") == expected,
            "wrong H100 identity or order",
        )
    return hashlib.sha256(",".join(ids).encode("ascii")).hexdigest()


def check_scorer(hub):
    import numpy as np
    from huggingface_hub import constants, is_offline_mode

    from sglang.multimodal_gen.test import test_utils

    check(
        is_offline_mode()
        and Path(constants.HF_HUB_CACHE).resolve() == hub
        and test_utils.CLIP_MODEL_NAME == CLIP
        and test_utils.is_in_ci(),
        "scorer requires the private offline hub and CPU CI mode",
    )
    check(
        (model_dir(hub, CLIP) / "refs/main").read_text() == CLIP_REV,
        "wrong scorer revision",
    )
    # Exercise the same processor (including its compatibility shim), weight
    # loader and normalization as both the remote-GT and generated-frame paths.
    features = test_utils.compute_clip_embedding(np.zeros((32, 32, 3), dtype=np.uint8))
    check(
        features.shape == (768,) and np.isclose(np.linalg.norm(features), 1.0),
        "invalid CLIP image embedding",
    )


def verify(root, arm):
    check(arm in SIDES, "unknown arm")
    root = private_root(root)
    side = SIDES[arm]
    venv = unlinked(root / "state" / f"venv-{side}")
    check(
        os.environ.get("VIRTUAL_ENV")
        and Path(os.environ["VIRTUAL_ENV"]).resolve() == venv
        and Path(sys.prefix).resolve() == venv
        and sys.prefix != sys.base_prefix,
        "wrong historical venv",
    )
    pins = unlinked(root / "state/work" / f"{side}.pins")
    wanted = dict(row.split("==") for row in pins.read_text().splitlines())
    historical = {
        name: a if side == "A" else b
        for name, a, b in (
            row.split()
            for row in (hq.HERE / "ci-versions.tsv").read_text().splitlines()
            if row and not row.startswith("#")
        )
    }
    versions = {}
    for name in CORE:
        dist = md.distribution(name)
        check(
            Path(dist.locate_file("")).resolve().is_relative_to(venv)
            and dist.version == wanted.get(name) == historical[name],
            f"wrong distribution: {name}",
        )
        versions[name] = dist.version

    import torch

    import sglang

    check(
        Path(torch.__file__).resolve().is_relative_to(venv)
        and torch.__version__ == versions["torch"],
        "wrong imported Torch",
    )
    source = REPO / "python"
    check(
        source
        in [
            Path(p).resolve()
            for p in os.getenv("PYTHONPATH", "").split(os.pathsep)
            if p
        ]
        and Path(sglang.__file__).resolve() == source / "sglang/__init__.py",
        "wrong imported SGLang checkout",
    )
    checkout = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        text=True,
        stderr=subprocess.DEVNULL,
        env={"PATH": os.defpath},
    ).strip()
    check(re.fullmatch(r"[0-9a-f]{40}", checkout), "invalid checkout ID")
    cuda = torch.version.cuda
    check(
        isinstance(cuda, str)
        and re.fullmatch(r"[0-9]+\.[0-9]+", cuda)
        and versions["torch"].endswith("+cu" + cuda.replace(".", "")),
        "wrong Torch CUDA build",
    )
    stamp = {
        "arm": arm,
        "side": side,
        "checkout": checkout,
        "versions": versions,
        "torch": versions["torch"],
        "cuda": cuda,
        "board_sha256": board_hash(root, torch.cuda),
    }
    check_scorer(unlinked(root / "arms" / arm / "hf/hub"))
    stamp["clip_revision"] = CLIP_REV
    path = unlinked(root / "arms" / arm / "env.json")
    hq.save(path, stamp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("seed", "arm-cache", "verify"):
        p = commands.add_parser(name)
        p.add_argument("root", metavar="ROOT", type=Path)
        if name == "seed":
            p.add_argument("shared", metavar="SHARED_HUB", type=Path)
        else:
            p.add_argument("arm", choices=SIDES)
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.command == "seed":
            seed(args.root, args.shared)
        elif args.command == "arm-cache":
            arm_cache(args.root, args.arm)
        else:
            verify(args.root, args.arm)
    except Rejected as exc:
        sys.exit(str(exc))
    except Exception as exc:  # noqa: BLE001
        # Driver logs must not contain exception text, environment paths or signed URLs.
        sys.exit(f"{args.command} failed ({type(exc).__name__})")


# Public pinned tree: path, bytes, Git blob ID, optional LFS SHA-256 and Xet hash.
WAN_MANIFEST = """\
.gitattributes 2174 7cde9d254d057f6b4bb9ef30b214e1c60fc64d57
README.md 18242 87224a2de7792d8045b6ebf0338683b9f3645fcb
assets/comp_effic.png 1793594 741f12abd4bc11efd6177e7c59765d87eaf7e395 b0e225caffb4b31295ad150f95ee852e4c3dde4a00ac8f79a2ff500f2ce26b8d 4c1e09756e427ccda810e8c6cbbbdf55bc660fa672d943538a8fa7b25ddb72f5
assets/data_for_diff_stage.jpg 528268 a7ba97f116a3e3304d9960069344019787181368 59aec08409f2d46b0e640e4e120dc7cca52c08c3de56d026602dbcff1ebf241a f970405406ebdf900d7d005063d584104c5611c72fab6557d075c2c72a55acce
assets/i2v_res.png 891681 98470f121ae318c11d25fd3728cd5c93e0c6993d 6823b3206d8d0cb18d3b5b949dec1217f1178109ba11f14e977b67e1f7b8a248 8e940fb0e91151fdbb9188aeb7fd58f65a4985acd014a7bdc298e28bf3f9f723
assets/logo.png 56322 14cea40a9ec4c2aa8de3b46806b25d766980d909 96cddc0f667293436d0b9f92a299b6346b65b231d38ee49719a33d46c91fe1e3 eb7153494a737372e5c595f5ddd57f3b5cd793ed45d57c44951c00a328b20f28
assets/t2v_res.jpg 301030 7549a1f66d7aa8fb90b6e6181188efc1be0edc28 91db579092446be2a834bc67721a8e4346936f38c4edb912f459ca3e10f8f439 9826668c0caa7dcdefb1e9ef117348829af17e15e18d8884760c39d3633a2cd0
assets/vben_1.3b_vs_sota.png 515765 2d14bab7f9fb058a71ce70a78b25afb8d482079f b7705db79f2e1428ec7a1e6fff8c4fbde062fb95bb233516ddbd04b20007c845 0ad427f2add8f5f662874deb977f44bb1817a4341ff539c0d96751abb9e23028
assets/vben_vs_sota.png 1552119 cded47bc519dc2aeae2f370228209e8c9e74bc0b 9a0e86ca85046d2675f97984b88b6e74df07bba8a62a31ab8a1aef50d4eda44e e30918d0e1e08abefb28eecf6606311e55b06621b4fbe992938545e44aa5ea0f
assets/video_dit_arch.jpg 643369 97d9c19d286b432c33d644d5b00061c2e2a3545a 195dceec6570289d8b01cc51d2e28a7786216f19de55b23978a52610d1646a66 58d7a5bcc5bbc15d1ab170a6fd8b6349b790c2f5a368da5f55d4c071bb44f938
assets/video_vae_res.jpg 212586 91ca92abf061f569b335f3b8ca63e796ce2f6103 d8f9e7f7353848056a615c8ef35ab86ec22976bb46cb27405008b4089701945c dcff4800b5d77a3ac23e41989e2ab307620555cf946e04ebda493a2fa49a3bd2
examples/i2v_input.JPG 250628 8c7fabd943752179587eb717362db32ce1eb4800 077e3d965090c9028c69c00931675f42e1acc815c6eb450ab291b3b72d211a8e ff7a9d173c93b4cee0e286a05c95033152a3a7319ce8f8a08c1ac2287f99deab
image_encoder/config.json 582 3be9aa15022880cec03c998d71d0b48ffeff18e2
image_encoder/model.safetensors 1264217760 d546049b3265c1438f03821e610dbb4380402b2f f5c0bbf4f43f319a80335387d371742333807589c5bb4130a1a2a5d4abf6bf72 b916361d5e1e13fe644dd74bd65cdebc4d93f11d77af259797273b742862c714
image_processor/preprocessor_config.json 478 ae07b4c27c8e8d50505ee232210ef38d1e1cb2a2
model_index.json 567 56c0b6eb5ff8f2e8b8624b2690146ba54342ba64
scheduler/scheduler_config.json 751 68954ef5992ba98981b93175a67460852fefae00
text_encoder/config.json 854 2fd01c57dddd8ae386d518c69c087c8ba8c73804
text_encoder/model-00001-of-00005.safetensors 4972389712 383f168e1318f0f8d6777b1ba5e88546c1273c46 c0ef3a140898e228a3520c9adec60743d2e8e5b3d229651bb37f1a3921919f99 6900c6a324194e5c2fdc9607383469a85b90a64683cb5744ddb0a900bcc4e323
text_encoder/model-00002-of-00005.safetensors 4899225672 05f1cf9934e3ec7e228b51a93b56875cee468b86 481c7b2b39771c44df6dd8d13ee12ed072d731b4a650bd092885d4d52db229ad 8bb5edf91f16e4148399f9e2b5296c44354ef9bab3f116c3ffaaea3de4492d6d
text_encoder/model-00003-of-00005.safetensors 4966309504 3ea8c93410053a1d42cde624bdf8faf011d329e3 f93148bcc04052a169e1e49bfcf6125df6cf9bf243cb9c627da75266cf8e35c3 b3efd4223a55b8726e14c2fac760fed0fed9d0648e316fc3e8f850f8a2820844
text_encoder/model-00004-of-00005.safetensors 4999880704 9c4d6361dc5ed76d8c129e9c7ad1c64ec7045637 a451792c739c05bca4606190cc2dd16731411bac03b4cf6aacc5767321f857c9 283abbcebb477196c74fb0839d07328fdd94089904950e6085f6f19aef32498a
text_encoder/model-00005-of-00005.safetensors 2885866152 75aa52c300dafa768721d112ac5a7f11512156ff 7e76e18d224531b8197a46231cb53daf7f2f6ca707130252becf933026ac4eea d72f3707d6d906ea0a74020ab9e768d63ca0f5e94ce8469f87a9fd2dfec3cdbe
text_encoder/model.safetensors.index.json 22476 60ece61b46ecb3e6a5b705ea304bc97535317c2a
tokenizer/special_tokens_map.json 7079 2ed25bf989a28d20b5d4b5822fbc24666d12a6f7
tokenizer/spiece.model 4548313 2fe5f347e9f9367585589ae89e997dfbd5cf802c e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458 07f3b3450a4c25fa40428e4f3bf24b568a6801d7d63bb20bd20d83b2b4d1bc1c
tokenizer/tokenizer.json 16837459 9c6427ab2f801c942da4ee9740f1a750d3978a3b 20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef 49e18c6e461254ed002e698e5d8be3557e3e3f69733f6eb9b410370981d7b82a
tokenizer/tokenizer_config.json 61758 09d434f9457238f697f4c208aab47f58caa15bfe
transformer/config.json 466 998a7ae19a6151f25b78801bfde3ac1c2372d086
transformer/diffusion_pytorch_model-00001-of-00014.safetensors 4929161040 6c0e7a65507435c7d94eac46a9ca94505998a899 578fb4865a81befa52e7cc6bbf4e38bf889b060da48469d6afc33293cd320aee cf294eedfd85bf75569ad60b988ad3328d396322971bc08c8dd07da7bfcf6841
transformer/diffusion_pytorch_model-00002-of-00014.safetensors 4951011392 fa668c9a7717e9f095761408ed721ef136281d18 c6de6b7274a0a5df23781946380090186b118db8ebc2b399fb3b0c184e34ec51 f4e6ec81d6ce5d4bd5b3c333f9611ec0faf67a8d5218da9c68f4a1cc633ebab3
transformer/diffusion_pytorch_model-00003-of-00014.safetensors 4951011392 d5aefb58c55dda4342d9565b6304f5eab713bc5c 40cd68d9cbcedeeecc8c0d7097d8d3661abd94a561d845a83467f51dc2c5d510 a4995328a8d4c1a19cb1031a6b0d160d91cc647759ac5a2287327114a4018e62
transformer/diffusion_pytorch_model-00004-of-00014.safetensors 4951093744 19510bcb68d4e15a99a0b38ab821bcabfda7d514 8ac9bda9384b13089db4c7e8aa0d6717f25cc8b359e7c22de972928affbde53f 6eb7cb0acaf31d7c63c31b78920e0083a6828d457f900452606cc92bbeaf7859
transformer/diffusion_pytorch_model-00005-of-00014.safetensors 4846133208 ef5f954625670acd56104a3ab0e7802d8bd7afe3 15c496abbeca6af95c75b081f1b3c79c89c955377272ce9301c57df202a56682 629938c991f8b9dd766537c777c8b30c365e0f064f7c007bfe6bf334b382c82b
transformer/diffusion_pytorch_model-00006-of-00014.safetensors 4846133208 49758d8754ae9f0e4cfc8ca22755cb31f9c181ca 7183288b1dfd63cc5b3df83dc7143baa3d7d7e2af28dd9483bfb11302e3485b6 00a43cd7619e0cb80be840bab2d4c9d97d86ed8ca577c111b9e14ef0c0d43e5d
transformer/diffusion_pytorch_model-00007-of-00014.safetensors 4846133208 a5dc4f70ecab22ca20046d347251830652df9922 6f29d03e9c754a1fb3cd55b36e90eec4e766ae8bf6f12914590cf86730cf9cd4 4720fece2aa48254c664ce3c96325ffe84d5e1631a8197561b0d2648ddf56a65
transformer/diffusion_pytorch_model-00008-of-00014.safetensors 4846133208 f96228ea19a50e8aba0fa38f8e07cbc692b72465 8664bbf773bc62d6b1e91fbba7e65a67b46049b78e6cee3e1d88ed119ede144a f15132dbe1ff3fd7650a1e49841fa31db131ec75714fc2d802b7a538363243d2
transformer/diffusion_pytorch_model-00009-of-00014.safetensors 4846133208 3539d876db49b8dd2a99548aff88c296165eb138 af18a5aff3479457318060670067874482fa048e7a644e00b37262bde2c0085a e10fcc22588e0e4c504c44be237b6057a2b238bcc75813a26890f2998f68b06e
transformer/diffusion_pytorch_model-00010-of-00014.safetensors 4846133208 bb515d4d542ffbb0614020be9a862f671da5961f 2c0bff9b932684a39823b1fc3d3d83a2fe7b33ff679ee0a7b98c60e102b6fa45 7071d288e75c451d50c82a1bda0fd8df42c1eb87adab2e7cabe10d93494a7051
transformer/diffusion_pytorch_model-00011-of-00014.safetensors 4846133208 5bba158deaffd7bf9c71316c8cdddb157999ec2b 6ae788cff8de05f565042ccec34550e6f4e2629435718aac5eb993603effa37e 5a5cfa1054cbacd5f4a3f427565a2fce6ec31826022164facd57844cd0988a32
transformer/diffusion_pytorch_model-00012-of-00014.safetensors 4846133208 ad5c1c29503bc7fcaf326b856c1e0ad39f201360 a55a84afcc67fe716ac1e302eb690e28b0b96896cbee2c7533c6fc5add63efeb 5f80f1cfb11418fa3db25884887e2ac02d9d0cbcca83e86ea3c76687e59aef8b
transformer/diffusion_pytorch_model-00013-of-00014.safetensors 4846133208 c21816f566e380b0c5b15c94fb74947e04b6f75d 6eaea61781808c98dac0b9b98f7e8e5ee8d1d84180b206961594760b910c4c43 7e8b705703c57f7fd313eccb6eb9384cc5910725a26bb3fe0ca8d9e53191c390
transformer/diffusion_pytorch_model-00014-of-00014.safetensors 2182996112 6343ff768725c0b3c32c8f64f697bdeaaa12c857 76c360055f102fe88c0132ef325e4dbb193955a7cfbc92a15a2c0c337ef5d85c 2e6c3195913ac97c1be686b65af59d34892b68095f95f19e3f6dcd1992ac0b56
transformer/diffusion_pytorch_model.safetensors.index.json 120925 8c634524e998b6be92d5ce1983030bd37e87718d
vae/config.json 724 fe988ee53511225fb2fd0a01004d6e19524df75f
vae/diffusion_pytorch_model.safetensors 507591892 af13d1f7b1bc28a9f1e9cd85cac5da951aead1b3 d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793 1c035de61bbbf542c97f361a0ea714145febcd5b2c1a1ab2929bd89e5db46325"""


if __name__ == "__main__":
    main()
