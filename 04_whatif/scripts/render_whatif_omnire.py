"""Render 'what if' paths of one car inside a trained OmniRe (drivestudio) model.

Run inside the drivestudio folder on a GPU machine:

  PYTHONPATH=$(pwd) python render_whatif_omnire.py \
      --ckpt output/pittsburgh/full_30k/checkpoint_final.pth \
      --log_meta <log>/instances/instances_info.json --ego0 <log>/ego_pose/000.txt \
      --track 49 --paths suv_whatif/ --out whatif_videos/

For each suv_path_<name>.json written by experiments/suv_whatif.py, the car's pose in
every frame is replaced by  T_model_f @ D_f,  where D_f is the planar correction
(forward, left, turn) relative to the car's real pose. The rest of the scene is
untouched. drivestudio frame f corresponds to pghsim step f + 1 (drivestudio drops
the first LiDAR sweep); --step_offset changes that.
"""
import argparse
import gc
import glob
import json
import os

import imageio
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image, ImageDraw, ImageFont

from datasets.driving_dataset import DrivingDataset
from models.video_utils import render_images
from utils.misc import import_str

try:
    from models.gaussians.basics import matrix_to_quaternion, quat_to_rotmat
except ImportError:  # older layouts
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


def find_instance(rigid, log_meta, track, ego0):
    """Model instance whose trajectory matches the track's boxes (drivestudio world frame)."""
    fa = json.load(open(log_meta))[str(track)]["frame_annotations"]
    world_from_city = np.linalg.inv(np.loadtxt(ego0))
    want = {f: (world_from_city @ np.array(T))[:3, 3] for f, T in zip(fa["frame_idx"], fa["obj_to_world"])}
    trans = rigid.instances_trans.detach().cpu().numpy()          # (frames, instances, 3)
    fv = rigid.instances_fv.cpu().numpy()
    best = (np.inf, None)
    for i in range(trans.shape[1]):
        d = [np.linalg.norm(trans[f, i, :2] - p[:2]) for f, p in want.items() if f < len(fv) and fv[f, i]]
        if len(d) >= 0.8 * len(want):
            best = min(best, (float(np.mean(d)), i))
    print(f"track {track} -> model instance {best[1]} (mean distance {best[0]:.2f} m)")
    if best[1] is None or best[0] > 1.0:
        raise SystemExit("no model instance matches this track closely")
    return best[1]


def apply_path(rigid, inst, path, step_offset, orig_q, orig_t):
    with torch.no_grad():
        rigid.instances_quats.data[:, inst] = orig_q
        rigid.instances_trans.data[:, inst] = orig_t
        R0 = quat_to_rotmat(rigid.quat_act(orig_q))                # (frames, 3, 3)
        steps = path["steps"]
        for f in range(orig_q.shape[0]):
            k = f + step_offset - path["start_step"]
            if not (0 <= k < len(steps)) or steps[k] is None or steps[k]["delta_obj"] is None:
                continue
            if not bool(rigid.instances_fv[f, inst]):
                continue
            dx, dy, dyaw = steps[k]["delta_obj"]
            c, s = np.cos(dyaw), np.sin(dyaw)
            Rz = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=R0.dtype, device=R0.device)
            R = R0[f] @ Rz
            t = orig_t[f] + R0[f] @ torch.tensor([dx, dy, 0.0], dtype=R0.dtype, device=R0.device)
            rigid.instances_quats.data[f, inst] = matrix_to_quaternion(R[None])[0]
            rigid.instances_trans.data[f, inst] = t


def label(img, text, sub=""):
    im = Image.fromarray(img)
    W = im.width
    bar = Image.new("RGB", (W, 64 if sub else 40), (27, 30, 35))
    d = ImageDraw.Draw(bar)
    try:
        f1 = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
        f2 = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        f1 = f2 = ImageFont.load_default()
    d.text((W // 2, 8), text, font=f1, fill=(240, 240, 240), anchor="mt")
    if sub:
        d.text((W // 2, 38), sub, font=f2, fill=(190, 195, 200), anchor="mt")
    out = Image.new("RGB", (W, im.height + bar.height))
    out.paste(bar, (0, 0))
    out.paste(im, (0, bar.height))
    return np.asarray(out)


def caption(img, text):
    im = Image.fromarray(img)
    bar = Image.new("RGB", (im.width, 34), (27, 30, 35))
    d = ImageDraw.Draw(bar)
    try:
        f = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        f = ImageFont.load_default()
    d.text((im.width // 2, 8), text, font=f, fill=(230, 200, 120), anchor="mt")
    out = Image.new("RGB", (im.width, im.height + bar.height))
    out.paste(im, (0, 0))
    out.paste(bar, (0, im.height))
    return np.asarray(out)


def to_u8(x):
    x = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8) if x.dtype != np.uint8 else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--log_meta", required=True)
    ap.add_argument("--ego0", required=True)
    ap.add_argument("--track", default="49")
    ap.add_argument("--paths", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step_offset", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    dataset, trainer = load(a.ckpt)
    rigid = trainer.models["RigidNodes"]
    inst = find_instance(rigid, a.log_meta, a.track, a.ego0)
    orig_q = rigid.instances_quats.data[:, inst].clone()
    orig_t = rigid.instances_trans.data[:, inst].clone()
    results = {r["name"]: r for r in json.load(open(os.path.join(a.paths, "suv_whatif_results.json")))}

    base = render_images(trainer, dataset.full_image_set)
    real = [to_u8(x) for x in base["rgbs"]]
    del base  # each render holds every layer at full resolution (about 15 GB of RAM)
    gc.collect()
    imageio.mimsave(os.path.join(a.out, "render_real.mp4"), real, fps=10)

    for p in sorted(glob.glob(os.path.join(a.paths, "suv_path_*.json"))):
        name = os.path.basename(p)[len("suv_path_"):-5]
        if name == "real_replay":
            continue
        apply_path(rigid, inst, json.load(open(p)), a.step_offset, orig_q, orig_t)
        res = render_images(trainer, dataset.full_image_set)
        r = results.get(name, {})
        hits = ", ".join(r.get("collides_with", [])) or "none"
        sub = (f"clearance to camera car {r.get('clearance_to_camera_car_m')} m | "
               f"min time-to-collision {r.get('min_ttc_s')} s | collision: {hits}")
        frames = []
        for rl, w in zip(real, res["rgbs"]):
            row = np.concatenate([label(rl, "Real drive (3D render)"),
                                  label(to_u8(w), "What if: " + r.get("label", name))], axis=1)
            frames.append(caption(row, sub))
        imageio.mimsave(os.path.join(a.out, f"whatif_{name}.mp4"), frames, fps=10)
        print("wrote", name)
        del res, frames
        gc.collect()
        torch.cuda.empty_cache()
    apply_path(rigid, inst, {"start_step": 0, "steps": []}, a.step_offset, orig_q, orig_t)


if __name__ == "__main__":
    main()
