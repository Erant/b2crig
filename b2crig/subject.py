"""A subject straight from b2crunner's subject file (b2cgltf SPEC 4): the MHR body as mhr.npz, and the delivered
splat as a trainer PLY, so a pipeline can rig a run without `tools/export_mhr_subject` (sam3dbody env, PLY header).

    mhr_npz(subject_glb, out)       mhr.npz (b2crunner docs/tools.md) from the body node and its B2C_mhr
    splat_ply(subject_glb, out)     the current splat (SPEC 7.1) with its seg labels
    mhr_model(doc)                  SPEC 7.3: $B2C_MHR_MODEL_DIR, then the Hugging Face cache, sha256-checked
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

import b2cgltf
from b2cgltf import read
from b2cgltf.b2crig import rig as GR


def _hub_caches() -> list[Path]:
    out = []
    if os.environ.get("HF_HUB_CACHE"):
        out.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        out.append(Path(os.environ["HF_HOME"]) / "hub")
    out.append(Path.home() / ".cache" / "huggingface" / "hub")
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def mhr_model(doc: b2cgltf.Document) -> Path:
    """The `mhr_model.pt` B2C_mhr.model names (SPEC 7.3), local files only. Refuses a hash mismatch."""
    spec = doc.extension("B2C_mhr", doc.json["nodes"][doc.node_index("b2c_body")])["model"]
    cands = []
    if os.environ.get("B2C_MHR_MODEL_DIR"):
        cands.append(Path(os.environ["B2C_MHR_MODEL_DIR"]) / Path(spec["file"]).name)
    repo_dir = "models--" + spec["repo"].replace("/", "--")
    for hub in _hub_caches():
        cands += sorted((hub / repo_dir / "snapshots").glob(f"*/{spec['file']}"))
    for p in cands:
        if p.is_file():
            got = _sha256(p.resolve())
            if spec.get("sha256") and got != spec["sha256"]:
                raise ValueError(f"{p}: sha256 {got} is not the subject's model {spec['sha256']}")
            return p.resolve()
    raise FileNotFoundError(f"no {spec['repo']}/{spec['file']} in $B2C_MHR_MODEL_DIR or the Hugging Face cache "
                            f"({', '.join(str(h) for h in _hub_caches())})")


def mhr_npz(subject_glb: str | Path, out: str | Path, *, model: str | Path | None = None) -> Path:
    """mhr.npz from the subject file's body: the bind-pose mesh is the refitted body in the b2crunner frame (W is the
    identity, SPEC 2), the joints are the bind transforms (inverse IBMs), the sparse skin is JOINTS_n/WEIGHTS_n without
    the zero slots, and the model row and frame come from B2C_mhr."""
    doc = b2cgltf.load(subject_glb)
    node = doc.json["nodes"][doc.node_index("b2c_body")]
    e = doc.extension("B2C_mhr", node)
    prim = GR.body_primitive(doc)
    sk = read.skeleton(doc)
    if not np.allclose(sk.W, np.eye(4), atol=1e-6):
        raise ValueError("the subject's skeleton root is not the identity (SPEC 2); mhr.npz is in the b2crunner frame")
    bind = np.linalg.inv(sk.ibm)
    idx, w = read.joints_weights(doc, prim)
    keep = w > 0
    sv = np.nonzero(keep)[0].astype(np.int64)
    pp = e["pose_params"]
    acc = lambda k: doc.accessor(k)
    np.savez(
        out,
        model_params=acc(e["model_params"]).astype(np.float32).reshape(-1),
        shape_params=acc(pp["shape_params"]).astype(np.float32).reshape(-1),
        expr_params=acc(pp["expr_params"]).astype(np.float32).reshape(-1),
        hand_idx=acc(e["hand_idx"]).astype(np.int64).reshape(-1),
        wfr_scale=np.float64(e["world_from_raw"]["scale"]),
        wfr_rotation=acc(e["world_from_raw"]["rotation"]).astype(np.float64).reshape(3, 3),
        wfr_translation=np.asarray(e["world_from_raw"]["translation"], np.float64),
        flip=np.asarray(e["flip"], np.float64),
        verts_world=doc.accessor(prim["attributes"]["POSITION"]).astype(np.float32),
        joints_world=bind[:, :3, 3].astype(np.float32),
        faces=doc.accessor(prim["indices"]).astype(np.int32).reshape(-1, 3),
        joint_parents=sk.parents.astype(np.int32),
        skin_vertex=sv, skin_joint=idx[keep].astype(np.int32), skin_weight=w[keep].astype(np.float32),
        mhr_model=str(model or mhr_model(doc)),
    )
    return Path(out)


def splat_ply(subject_glb: str | Path, out: str | Path, mhr: str | Path | None = None) -> Path:
    """The subject's current splat as a trainer PLY (seg_label / seg_conf kept: build_layers and the binding use them).
    With `mhr` (the subject's mhr.npz) garment labels on the wrong body region are corrected first
    (rig/cage.py reconcile_garment_labels)."""
    from .export.gltf import write_ply
    doc = b2cgltf.load(subject_glb)
    fields = read.to_trainer_ply_fields(read.splat(doc))
    if "seg_label" not in fields:
        raise ValueError(f"{subject_glb}: the splat carries no seg labels (b2crunner's splat_labels setting); the cage "
                         "layers are built from them")
    if mhr is not None:
        from .model import data as D
        from .rig import cage as CG
        from .rig.mhr import MHRBody
        body = MHRBody(mhr)
        d = np.load(mhr)
        BV = d["verts_world"].astype(float)
        dom = np.array(D.NAMED)[D.named_influence(body, np.arange(len(BV))).argmax(1)]
        xyz = np.stack([fields["x"], fields["y"], fields["z"]], 1)
        fields["seg_label"], n = CG.reconcile_garment_labels(xyz, fields["seg_label"], BV, dom)
        print(f"seg labels: {n} garment splats on the wrong body region relabelled", flush=True)
    write_ply(Path(out), fields)
    return Path(out)


def _glb_chunks(raw: bytes) -> tuple[dict, bytes, int]:
    """(json, bin chunk, offset of the bin chunk's data in `raw`) of a single-buffer GLB."""
    import json
    import struct
    magic, version, _ = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or version != 2:
        raise ValueError("not a GLB 2.0 file")
    pos, js, bin_, bin_off = 12, None, None, None
    while pos < len(raw):
        n, kind = struct.unpack("<I4s", raw[pos:pos + 8])
        data = raw[pos + 8:pos + 8 + n]
        if kind == b"JSON":
            js = json.loads(data)
        elif kind == b"BIN\x00":
            bin_, bin_off = data, pos + 8
        pos += 8 + n
    if js is None or bin_ is None:
        raise ValueError("GLB without JSON or BIN chunk")
    return js, bin_, bin_off


def write_hands(subject_glb: str | Path, out_glb: str | Path, model_params: np.ndarray, device: str = "cuda") -> dict:
    """The subject file with its body's hands replaced: MHR's forward at `model_params` [204] gives the new bind-pose
    mesh (POSITION), the joints' bind transforms (inverseBindMatrices and the joint nodes' local TRS) and B2C_mhr's
    model_params. Skin weights, topology, the splats and everything else stay. The file's own values at its old
    params must come out of MHR's forward unchanged (checked to 1e-4 m: a mismatch raises, since then the rewrite would
    not be the same body). The shape stays as it is; hand_pose_params keeps the capture's raw SAM estimate."""
    import json
    import struct
    import tempfile

    import torch
    from scipy.spatial.transform import Rotation

    from .rig.mhr import MHRBody

    subject_glb, out_glb = Path(subject_glb), Path(out_glb)
    raw = subject_glb.read_bytes()
    js, bin_, bin_off = _glb_chunks(raw)
    doc = b2cgltf.load(subject_glb)
    prim = GR.body_primitive(doc)
    sk = read.skeleton(doc)
    with tempfile.TemporaryDirectory() as td:
        mhr_npz(subject_glb, Path(td) / "mhr.npz")
        body = MHRBody(Path(td) / "mhr.npz", device=device)
    with torch.no_grad():
        old = body.forward(body.model_params0)
    bind = np.linalg.inv(sk.ibm)
    V_old = doc.accessor(prim["attributes"]["POSITION"])
    err = max(np.abs(old.verts[0].cpu().numpy() - V_old).max(), np.abs(old.joints[0].cpu().numpy() - bind[:, :3, 3]).max(),
              np.abs(old.rots[0].cpu().numpy() - bind[:, :3, :3]).max())
    if err > 1e-4:
        raise ValueError(f"{subject_glb}: MHR's forward does not reproduce the file's bind pose (max diff {err:.2e})")
    mp = torch.as_tensor(np.asarray(model_params, np.float32).reshape(1, 204), device=body.device)
    with torch.no_grad():
        new = body.forward(mp)
    V, J, R = new.verts[0].cpu().numpy(), new.joints[0].cpu().numpy().astype(np.float64), new.rots[0].cpu().numpy().astype(np.float64)
    bind_new = np.tile(np.eye(4), (len(J), 1, 1)); bind_new[:, :3, :3] = R; bind_new[:, :3, 3] = J
    ibm = np.linalg.inv(bind_new)

    def put(acc_idx: int, arr: np.ndarray, transposed: bool = False) -> None:
        a = js["accessors"][acc_idx]
        bv = js["bufferViews"][a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        if bv.get("byteStride") or a.get("sparse") or a["componentType"] != 5126:
            raise ValueError("an accessor of the body is strided, sparse or not float32")
        data = np.ascontiguousarray(arr.transpose(0, 2, 1) if transposed else arr, dtype="<f4").tobytes()
        buf[off:off + len(data)] = data

    buf = bytearray(bin_)
    # the IBM accessor's storage order: doc.accessor() hands the matrices as stored or transposed; find out
    ia = js["skins"][0]["inverseBindMatrices"]
    a = js["accessors"][ia]; bv = js["bufferViews"][a["bufferView"]]
    stored = np.frombuffer(bin_, "<f4", a["count"] * 16, bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, 4, 4)
    if np.allclose(stored, sk.ibm, atol=1e-6):
        tr = False
    elif np.allclose(stored.transpose(0, 2, 1), sk.ibm, atol=1e-6):
        tr = True
    else:
        raise ValueError("cannot tell the inverseBindMatrices' storage order")
    pa = prim["attributes"]["POSITION"]
    a = js["accessors"][pa]; bv = js["bufferViews"][a["bufferView"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    buf[off:off + V.size * 4] = np.ascontiguousarray(V, "<f4").tobytes()
    a["min"], a["max"] = V.min(0).astype(float).tolist(), V.max(0).astype(float).tolist()
    put(ia, ibm.astype(np.float32), transposed=tr)
    mpa = doc.extension("B2C_mhr", js["nodes"][doc.node_index("b2c_body")])["model_params"]
    a = js["accessors"][mpa]; bv = js["bufferViews"][a["bufferView"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    buf[off:off + 204 * 4] = np.ascontiguousarray(mp[0].cpu().numpy(), "<f4").tobytes()
    # joint nodes' local TRS (parent-relative; a top joint hangs under the skeleton root, whose matrix is W)
    changed = 0
    for j, n in enumerate(sk.joints):
        p = sk.parents[j]
        Rp, tp = (sk.W[:3, :3], sk.W[:3, 3]) if p < 0 else (R[p], J[p])
        if p < 0:
            Rl, tl = np.linalg.inv(Rp) @ R[j], np.linalg.inv(Rp) @ (J[j] - tp)
        else:
            Rl, tl = Rp.T @ R[j], Rp.T @ (J[j] - tp)
        q = Rotation.from_matrix(Rl).as_quat()
        nd = js["nodes"][n]
        q0 = np.asarray(nd.get("rotation", [0, 0, 0, 1]), np.float64)
        if q @ q0 < 0:
            q = -q
        t0 = np.asarray(nd.get("translation", [0, 0, 0]), np.float64)
        if np.abs(q - q0).max() > 2e-6 or np.abs(tl - t0).max() > 1e-6:
            nd["rotation"], nd["translation"] = q.tolist(), tl.tolist(); changed += 1
    jb = json.dumps(js, separators=(",", ":")).encode()
    jb += b" " * (-len(jb) % 4)
    bb = bytes(buf)
    out = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bb)) + struct.pack("<I4s", len(jb), b"JSON") + jb \
        + struct.pack("<I4s", len(bb), b"BIN\x00") + bb
    Path(out_glb).write_bytes(out)
    return {"joint_nodes_changed": changed, "max_vertex_move_mm": float(np.abs(V - V_old).max() * 1000)}
