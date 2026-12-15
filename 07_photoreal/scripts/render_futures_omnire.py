"""Render simulated futures inside the trained OmniRe model (drivestudio), with the
camera car itself and up to four road users moved, and write Cosmos-ready clips.

Run inside the drivestudio folder on a GPU machine:

  PYTHONPATH=$(pwd) python render_futures_omnire.py \
      --ckpt output/pittsburgh/full_30k/checkpoint_final.pth \
      --meta meta/instances_info.json --ego_pose meta/ego_pose \
      --futures futures/ --out renders/

For each future_<name>.json (written by export_futures.py):
  * a moved road user's pose in frame f becomes  T_f @ D_f  (D_f = planar correction in
    its own recorded frame); vehicles live in RigidNodes, pedestrians in DeformableNodes;
  * the camera car's correction moves every camera:  c2w_f' = E_f @ D_f @ C,  with E_f the
    recorded ego pose in the model's world and C the fixed camera-to-ego transform.
Outputs per future: omnire_<name>.mp4 (full frame), cosmos/<name>_rgb.mp4 and
cosmos/<name>_depth.mp4 (1280x720 crop of frames --first..--last), and for the real drive
real_crop.mp4 (the recorded camera, same crop) for checking the generated video.
"""
import argparse
import gc
import glob
import json
import os

import cv2
import imageio
import numpy as np
import torch
from omegaconf import OmegaConf

from datasets.driving_dataset import DrivingDataset
from models.video_utils import render_images
from utils.misc import import_str

try:
    from models.gaussians.basics import matrix_to_quaternion, quat_to_rotmat
except ImportError:
    from pytorch3d.transforms import matrix_to_quaternion
    from models.gaussians.basics import quat_to_rotmat


def load(ckpt):
    log_dir = os.path.dirname(ckpt)
    cfg = OmegaConf.load(os.path.join(log_dir, "config.yaml"))
    dataset = DrivingDataset(data_cfg=cfg.data)
    trainer = import_str(cfg.trainer.type)(
        **cfg.trainer, num_timesteps=dataset.num_img_timesteps, model_config=cfg.model,
        num_train_images=len(dataset.train_image_set), num_full_images=len(dataset.full_image_set),
        test_set_indices=dataset.test_timesteps, scene_aabb=dataset.get_aabb().reshape(2, 3),
        device=torch.device("cuda"))
    trainer.resume_from_checkpoint(ckpt_path=ckpt, load_only_model=True)
    return dataset, trainer


def find_instance(trainer, meta, av2_prefix, world_from_city):
    """(node name, instance index) whose trajectory matches the Argoverse track."""
    key = next((k for k, v in meta.items() if v["id"].startswith(av2_prefix)), None)
    if key is None:
        raise SystemExit(f"track {av2_prefix} not in instances_info")
    fa = meta[key]["frame_annotations"]
    want = {f: (world_from_city @ np.array(T))[:3, 3] for f, T in zip(fa["frame_idx"], fa["obj_to_world"])}
    best = (np.inf, None, None)
    for node in ("RigidNodes", "DeformableNodes"):
        if node not in trainer.models:
            continue
        m = trainer.models[node]
        trans = m.instances_trans.detach().cpu().numpy()
        fv = m.instances_fv.cpu().numpy()
        for i in range(trans.shape[1]):
            d = [np.linalg.norm(trans[f, i, :2] - p[:2]) for f, p in want.items() if f < len(fv) and fv[f, i]]
            if len(d) >= 0.8 * len(want):
                best = min(best, (float(np.mean(d)), node, i), key=lambda b: b[0])
    print(f"  track {av2_prefix} (key {key}) -> {best[1]} instance {best[2]} (mean distance {best[0]:.2f} m)")
    if best[2] is None or best[0] > 1.0:
        raise SystemExit("no model instance matches this track closely")
    return best[1], best[2]


def rotz(dyaw, like):
    c, s = np.cos(dyaw), np.sin(dyaw)
    return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=like.dtype, device=like.device)


def move_object(m, inst, delta, offset, orig_q, orig_t):
    with torch.no_grad():
        m.instances_quats.data[:, inst] = orig_q
        m.instances_trans.data[:, inst] = orig_t
        R0 = quat_to_rotmat(m.quat_act(orig_q))
        for f in range(orig_q.shape[0]):
            k = f + offset
            if not (0 <= k < len(delta)) or delta[k] is None or not bool(m.instances_fv[f, inst]):
                continue
            dx, dy, dyaw = delta[k]
            R = R0[f] @ rotz(dyaw, R0)
            m.instances_quats.data[f, inst] = matrix_to_quaternion(R[None])[0]
            m.instances_trans.data[f, inst] = orig_t[f] + R0[f] @ torch.tensor([dx, dy, 0.0], dtype=R0.dtype, device=R0.device)


def move_camera(cams, orig_c2w, ego_world, delta, offset):
    """Moves every camera with the camera car: c2w' = E D E^-1 c2w."""
    for cid, cam in cams.items():
        c2w = orig_c2w[cid].clone()
        if delta:
            for f in range(c2w.shape[0]):
                k = f + offset
                if not (0 <= k < len(delta)) or delta[k] is None:
                    continue
                dx, dy, dyaw = delta[k]
                D = np.eye(4)
                D[:2, :2] = [[np.cos(dyaw), -np.sin(dyaw)], [np.sin(dyaw), np.cos(dyaw)]]
                D[:2, 3] = [dx, dy]
                M = torch.tensor(ego_world[f] @ D @ np.linalg.inv(ego_world[f]), dtype=c2w.dtype, device=c2w.device)
                c2w[f] = M @ c2w[f]
        cam.cam_to_worlds = c2w


def to_u8(x):
    x = np.asarray(x)
    return x if x.dtype == np.uint8 else (np.clip(x, 0, 1) * 255).astype(np.uint8)


def crop(img, y0, size=(1280, 720)):
    h = int(round(img.shape[1] * size[1] / size[0]))
    return cv2.resize(img[y0:y0 + h], size, interpolation=cv2.INTER_CUBIC)


def depth_u8(d, near=1.0, far=80.0):
    """Inverse depth, bright = near (the convention of monocular depth controls)."""
    d = np.asarray(d).squeeze(); d = np.clip(np.where(d < 0.5, far, d), near, far)
    inv = (1.0 / d - 1.0 / far) / (1.0 / near - 1.0 / far)
    g = (np.sqrt(inv) * 255).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--meta", required=True, help="instances/instances_info.json of the processed log")
    ap.add_argument("--ego_pose", required=True, help="ego_pose folder of the processed log")
    ap.add_argument("--futures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma-separated future names (default: all)")
    ap.add_argument("--first", type=int, default=51, help="first frame of the Cosmos clip (93 frames: one Cosmos pass)")
    ap.add_argument("--last", type=int, default=143, help="last frame of the Cosmos clip (inclusive)")
    ap.add_argument("--near", type=float, default=8.0, help="m: closer than this, the render is not trusted once the camera has left its recorded path")
    ap.add_argument("--crop_y", type=int, default=310, help="top row of the 16:9 crop in the rendered frame")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "cosmos"), exist_ok=True)

    meta = json.load(open(a.meta))
    n_pose = len(glob.glob(os.path.join(a.ego_pose, "*.txt")))
    ego_city = [np.loadtxt(os.path.join(a.ego_pose, f"{f:03d}.txt")) for f in range(n_pose)]
    world_from_city = np.linalg.inv(ego_city[0])
    ego_world = [world_from_city @ E for E in ego_city]

    dataset, trainer = load(a.ckpt)
    cams = dataset.pixel_source.camera_data
    orig_c2w = {cid: cam.cam_to_worlds.clone() for cid, cam in cams.items()}
    # check: the camera-to-ego transform must be the same in every frame
    for cid, c2w in orig_c2w.items():
        C = [np.linalg.inv(ego_world[f]) @ c2w[f].cpu().numpy() for f in range(min(len(ego_world), c2w.shape[0]))]
        dev = max(np.abs(c - C[0]).max() for c in C)
        print(f"camera {cid}: camera-to-ego varies by at most {dev:.2e} over frames")
        if dev > 1e-2:
            raise SystemExit("ego poses do not match the model's cameras; check --ego_pose")

    futures = sorted(glob.glob(os.path.join(a.futures, "future_*.json")))
    only = set(filter(None, a.only.split(",")))
    saved = {}
    for path in futures:
        fut = json.load(open(path))
        name = fut["name"]
        if only and name not in only:
            continue
        print(f"== {name}: {fut['label']}")
        off = fut.get("step_offset", 1)
        # restore everything, then apply this future
        for (node, inst), (q, t) in saved.items():
            move_object(trainer.models[node], inst, [], off, q, t)
        ego_delta = None
        for av2_id, ag in fut["agents"].items():
            if av2_id == "ego":
                ego_delta = ag["delta"]
                continue
            node, inst = find_instance(trainer, meta, av2_id, world_from_city)
            m = trainer.models[node]
            if (node, inst) not in saved:
                saved[(node, inst)] = (m.instances_quats.data[:, inst].clone(), m.instances_trans.data[:, inst].clone())
            move_object(m, inst, ag["delta"], off, *saved[(node, inst)])
        move_camera(cams, orig_c2w, ego_world, ego_delta, off)

        res = render_images(trainer, dataset.full_image_set)
        cam_ids = np.asarray(res["cam_ids"]).reshape(-1)
        keep = [i for i, c in enumerate(cam_ids) if c == cam_ids[0]]       # front camera only
        rgb = [to_u8(res["rgbs"][i]) for i in keep]
        dep = [res["depths"][i] for i in keep]
        gt = [to_u8(res["gt_rgbs"][i]) for i in keep] if name in ("real", "recorded") and "gt_rgbs" in res else None
        del res
        gc.collect()
        imageio.mimsave(os.path.join(a.out, f"omnire_{name}.mp4"), [f[:f.shape[0]//2*2, :f.shape[1]//2*2] for f in rgb], fps=10, macro_block_size=1)
        win = range(a.first, min(a.last, len(rgb) - 1) + 1)
        imageio.mimsave(os.path.join(a.out, "cosmos", f"{name}_rgb.mp4"), [crop(rgb[f], a.crop_y) for f in win], fps=10)
        imageio.mimsave(os.path.join(a.out, "cosmos", f"{name}_depth.mp4"), [crop(depth_u8(dep[f]), a.crop_y) for f in win], fps=10)
        # control mask for Cosmos: white = follow the render, black = paint freely. The render is not trusted
        # close to the camera once the camera has moved off the path it was recorded on (the scan never saw that view).
        masks = []
        for f in win:
            k = f + off
            dd = ego_delta[k] if ego_delta and 0 <= k < len(ego_delta) and ego_delta[k] else (0.0, 0.0, 0.0)
            m = np.full(np.asarray(dep[f]).squeeze().shape, 255, np.uint8)
            if np.hypot(dd[0], dd[1]) > 0.5:
                d = np.asarray(dep[f]).squeeze()
                bad = ((d > 0.5) & (d < a.near)).astype(np.uint8)
                bad = cv2.dilate(bad, np.ones((31, 31), np.uint8))
                m[bad > 0] = 0
            masks.append(crop(np.repeat(m[..., None], 3, axis=2), a.crop_y))
        imageio.mimsave(os.path.join(a.out, "cosmos", f"{name}_mask.mp4"), masks, fps=10)
        free = float(np.mean([(mm[..., 0] < 128).mean() for mm in masks]))
        print(f"  mask: {free * 100:.1f} % of pixels left to the video model")
        if gt is not None:
            imageio.mimsave(os.path.join(a.out, "cosmos", "real_crop.mp4"), [crop(gt[f], a.crop_y) for f in win], fps=10)
        print(f"  wrote {len(rgb)} frames; Cosmos clip frames {win.start}-{win.stop - 1}")
        del rgb, dep, gt
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
