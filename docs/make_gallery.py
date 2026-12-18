"""Builds VIDEOS.md (shown by GitHub) and videos.html (plays every video in place) from the list below.
Add a video: put the .mp4 in its stage's results folder, add a line to SECTIONS, run:  python docs/make_gallery.py"""
import html, os, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "https://github.com/syeda-tamzida/KairoSim-dashcam-digital-twin/blob/main/"

START = ["07_photoreal/results/run2/videos/compare_real.mp4", "04_whatif/results/videos/four_futures_3d.mp4",
         "07_photoreal/results/run2/videos/compare_distracted.mp4"]

SECTIONS = [
 ("1. The real street, rebuilt in 3D", "One Argoverse 2 drive in Pittsburgh (15.6 s) turned into a 3D model you can render from new viewpoints.", [
  ("02_omnire/results/videos/real_vs_omnire_side_by_side.mp4", "Real camera vs. the OmniRe 3D model, full resolution", "Left: the real dashcam. Right: the same drive rendered from the 3D model (stage 2)."),
  ("02_omnire/results/videos/Pittsburgh_OmniRe_3D_world.mp4", "What the 3D model is made of", "Four panels: real camera, full 3D model, the street with every car removed, and the movable objects only."),
  ("01_vid2sim/media/real_vs_3d.mp4", "First attempt: Vid2Sim", "Real dashcam vs. the earlier Vid2Sim reconstruction (stage 1), before switching to OmniRe."),
  ("02_omnire/results/videos/full_set_30000_rgbs.mp4", "3D model: full render", "Everything the model renders, from the real camera's path."),
  ("02_omnire/results/videos/full_set_30000_gt_rgbs.mp4", "Real camera (reference)", "The recorded front camera the model was trained on."),
  ("02_omnire/results/videos/full_set_30000_Background_rgbs.mp4", "3D model: street only", "The static street; green = not part of this layer."),
  ("02_omnire/results/videos/full_set_30000_RigidNodes_rgbs.mp4", "3D model: vehicles only", "Each car is its own object, so it can be moved."),
  ("02_omnire/results/videos/full_set_30000_DeformableNodes_rgbs.mp4", "3D model: people only", "Pedestrians and cyclists, modelled as deformable objects."),
  ("02_omnire/results/videos/full_set_30000_Dynamic_rgbs.mp4", "3D model: all movable objects", "Vehicles and people together."),
  ("02_omnire/results/videos/real_vs_omnire.mp4", "Real vs. 3D model (earlier cut)", "Same comparison as the first video, earlier export."),
 ]),
 ("2. The simulator, from above", "The traffic simulator (pghsim) on the HD map: every road user as a box, from above.", [
  ("04_whatif/results/videos/real_log_replay_birdseye.mp4", "Real drive replayed in the simulator", "All 60 recorded road users on the HD map; the check that the simulator reproduces reality."),
  ("04_whatif/results/videos/four_futures_birdseye.mp4", "Four what-if futures for the white SUV", "Real speed, 30 % faster on a dry road, 45 % and 60 % faster on an icy road."),
  ("03_pghsim/media/synthetic_replay.mp4", "Early engine test: synthetic road", "A made-up straight road used to test the engine before the real map."),
  ("03_pghsim/media/synthetic_whatif_reaction_2s.mp4", "Early engine test: slow driver", "The same synthetic road with a driver reacting 2 s late."),
 ]),
 ("3. What-if futures in the 3D model", "Simulated futures rendered back into the real street: the moved cars are the scanned cars.", [
  ("04_whatif/results/videos/four_futures_3d.mp4", "Four futures for the white SUV, in 3D", "Real drive, 30 % faster on dry road, 45 % faster on ice (hits the camera car), 60 % faster on ice (hits the maroon car)."),
  ("04_whatif/results/videos/whatif_45pct_faster_icy_3d.mp4", "SUV 45 % faster on ice", "Real drive vs. the future where the SUV slides into the camera car at 13.6 s."),
  ("07_photoreal/results/run2/videos/twin_3d/real.mp4", "Camera car's view in 3D: real drive", "The 3D model along the simulated path, full 15.6 s (input for the photoreal step)."),
  ("07_photoreal/results/run2/videos/twin_3d/distracted.mp4", "Camera car's view in 3D: driver looks away 2.6 s", "The 3D model along the simulated path, full 15.6 s (input for the photoreal step)."),
  ("07_photoreal/results/run2/videos/twin_3d/ice.mp4", "Camera car's view in 3D: icy road, human driver", "The 3D model along the simulated path, full 15.6 s (input for the photoreal step)."),
  ("07_photoreal/results/run2/videos/twin_3d/ice_cav.mp4", "Camera car's view in 3D: icy road, automated car", "The 3D model along the simulated path, full 15.6 s (input for the photoreal step)."),
  ("07_photoreal/results/run2/videos/twin_3d/rain.mp4", "Camera car's view in 3D: wet road", "The 3D model along the simulated path, full 15.6 s (input for the photoreal step)."),
  ("07_photoreal/results/run2/videos/twin_3d/ped_late.mp4", "Camera car's view in 3D: pedestrian 2 s late", "The 3D model along the simulated path, full 15.6 s (input for the photoreal step)."),
  ("07_photoreal/results/run2/videos/twin_3d/ped_late_noyield.mp4", "Camera car's view in 3D: pedestrian 2 s late, suv does not yield", "The 3D model along the simulated path, full 15.6 s (input for the photoreal step)."),
  ("07_photoreal/results/run2/videos/twin_3d/ped_very_late.mp4", "Camera car's view in 3D: pedestrian 4 s late", "The 3D model along the simulated path, full 15.6 s (input for the photoreal step)."),
  ("07_photoreal/results/run2/videos/twin_3d/speeding.mp4", "Camera car's view in 3D: camera car speeding", "The 3D model along the simulated path, full 15.6 s (input for the photoreal step)."),
  ("07_photoreal/results/run2/videos/twin_3d/suv_fast.mp4", "Camera car's view in 3D: white suv faster", "The 3D model along the simulated path, full 15.6 s (input for the photoreal step)."),
 ]),
 ("4. Photoreal: all ten futures", "The 3D renders repainted by NVIDIA Cosmos-Transfer2.5 (stage 7, run 2), then checked by a detector against the simulation. Each clip: 9.3 s (5.2-14.4 s of the drive).", [
  ("07_photoreal/results/run2/videos/compare_real.mp4", "Real drive: 3D model | photoreal", "no change; scored against the real camera too (F1 0.80). Agreement with the simulation: 80 %."),
  ("07_photoreal/results/run2/videos/compare_distracted.mp4", "Driver looks away 2.6 s: 3D model | photoreal", "crash into the maroon car at 11.0 s, 30 km/h; the crash close-up is painted by the video model. Agreement with the simulation: 77 %."),
  ("07_photoreal/results/run2/videos/compare_ice.mp4", "Icy road, human driver: 3D model | photoreal", "slides into the maroon car at 12.8 s, 10 km/h; the video model adds snow (and a dark blob in the sky). Agreement with the simulation: 81 %."),
  ("07_photoreal/results/run2/videos/compare_ice_cav.mp4", "Icy road, automated car: 3D model | photoreal", "an automated car that knows the road is icy stops 3.4 m short. Agreement with the simulation: 79 %."),
  ("07_photoreal/results/run2/videos/compare_rain.mp4", "Wet road: 3D model | photoreal", "lower friction from rain; no collision. Agreement with the simulation: 76 %."),
  ("07_photoreal/results/run2/videos/compare_ped_late.mp4", "Pedestrian 2 s late: 3D model | photoreal", "the white SUV yields; no collision. Agreement with the simulation: 82 %."),
  ("07_photoreal/results/run2/videos/compare_ped_late_noyield.mp4", "Pedestrian 2 s late, SUV does not yield: 3D model | photoreal", "SUV hits the pedestrian at 10.3 s, 9 km/h. Agreement with the simulation: 79 %."),
  ("07_photoreal/results/run2/videos/compare_ped_very_late.mp4", "Pedestrian 4 s late: 3D model | photoreal", "camera car hits the pedestrian at 11.3 s, 10 km/h. Agreement with the simulation: 80 %."),
  ("07_photoreal/results/run2/videos/compare_speeding.mp4", "Camera car speeding: 3D model | photoreal", "no collision. Agreement with the simulation: 84 %."),
  ("07_photoreal/results/run2/videos/compare_suv_fast.mp4", "White SUV faster: 3D model | photoreal", "no collision. Agreement with the simulation: 83 %."),
  ("07_photoreal/results/run2/videos/real_camera.mp4", "Real camera, same 9.3 s (reference)", "The recorded front camera for the same frames."),
 ]),
 ("5. Camera and top-down, side by side", "Each generated clip beside a synced top-down map of the simulation: route trail, the four reacting road users, the real drive as a dashed ghost, and crash rings.", [
  ("07_photoreal/results/run2/videos/paired/paired_real.mp4", "Real drive: generated video | top-down simulation", "The camera view and a bird's-eye map of the same simulated future, in sync."),
  ("07_photoreal/results/run2/videos/paired/paired_distracted.mp4", "Driver looks away 2.6 s: generated video | top-down simulation", "The camera view and a bird's-eye map of the same simulated future, in sync."),
  ("07_photoreal/results/run2/videos/paired/paired_ice.mp4", "Icy road, human driver: generated video | top-down simulation", "The camera view and a bird's-eye map of the same simulated future, in sync."),
  ("07_photoreal/results/run2/videos/paired/paired_ice_cav.mp4", "Icy road, automated car: generated video | top-down simulation", "The camera view and a bird's-eye map of the same simulated future, in sync."),
  ("07_photoreal/results/run2/videos/paired/paired_rain.mp4", "Wet road, looks away 1.8 s: generated video | top-down simulation", "The camera view and a bird's-eye map of the same simulated future, in sync."),
  ("07_photoreal/results/run2/videos/paired/paired_ped_late.mp4", "Pedestrian 2 s late: generated video | top-down simulation", "The camera view and a bird's-eye map of the same simulated future, in sync."),
  ("07_photoreal/results/run2/videos/paired/paired_ped_late_noyield.mp4", "Pedestrian late, SUV does not yield: generated video | top-down simulation", "The camera view and a bird's-eye map of the same simulated future, in sync."),
  ("07_photoreal/results/run2/videos/paired/paired_ped_very_late.mp4", "Pedestrian 4 s late: generated video | top-down simulation", "The camera view and a bird's-eye map of the same simulated future, in sync."),
  ("07_photoreal/results/run2/videos/paired/paired_speeding.mp4", "Camera car speeding: generated video | top-down simulation", "The camera view and a bird's-eye map of the same simulated future, in sync."),
  ("07_photoreal/results/run2/videos/paired/paired_suv_fast.mp4", "White SUV 50 % faster: generated video | top-down simulation", "The camera view and a bird's-eye map of the same simulated future, in sync."),
 ]),
 ("6. Archive", "Earlier work kept for reference.", [
  ("07_photoreal/results/videos/compare_recorded.mp4", "Photoreal run 1: real drive, real camera | 3D model | photoreal", "First run (121 frames from 3.6 s): 84 % agreement."),
  ("07_photoreal/results/videos/compare_distracted.mp4", "Photoreal run 1: distracted crash (no masks)", "The crash close-up stayed smeared; fixed by the masks in run 2."),
  ("archive/ctxsim_v0.7/media/ScenarioAgent_synthetic_drunk_crash.mp4", "ScenarioAgent (v0.7): synthetic crash", "Top-down strip from the earlier ScenarioAgent package, on a synthetic road."),
 ]),
]


def info(p):
    q = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration,size",
                        "-of", "default=nw=1", p], capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout
    d = dict(l.split("=", 1) for l in q.split())
    return f"{float(d['duration']):.0f} s · {d['width']}×{d['height']} · {int(d['size']) / 1e6:.1f} MB"


def thumb(p):
    return "docs/thumbs/" + p.replace("/", "__")[:-4] + ".webp"


def main():
    os.chdir(ROOT)
    allv = {v for _, _, items in SECTIONS for v, *_ in items}
    missing = [p for p in allv if not os.path.exists(p)]
    assert not missing, missing
    titles = {v: t for _, _, items in SECTIONS for v, t, _ in items}
    md = ["# KairoSim: videos", "",
          "Every video of the project, grouped by what it shows. Click a picture to open the video on GitHub "
          "(it plays there; if not, use **Download raw file**). To watch them all in one page, open "
          "[`videos.html`](videos.html) from a downloaded copy of the repository, or on the project site if it is switched on.", "",
          "## Start here", ""]
    md += [f"{i}. [{titles[v]}]({v})" for i, v in enumerate(START, 1)]
    for title, intro, items in SECTIONS:
        md += ["", f"## {title}", "", intro, "", "| | Video | |", "|---|---|---|"]
        for v, t, d in items:
            md.append(f"| [![{t}]({thumb(v)})]({v}) | **[{t}]({v})**<br>{d} | {info(v)}<br>`{v}` |")
    md += ["", "To add a video: put it in its stage's results folder, add a line to `docs/make_gallery.py`, run "
           "`python docs/make_gallery.py`.", ""]
    open("VIDEOS.md", "w").write("\n".join(md))

    e = html.escape
    cards = []
    for title, intro, items in SECTIONS:
        cards.append(f"<h2>{e(title)}</h2><p class=i>{e(intro)}</p><div class=g>")
        for v, t, d in items:
            cards.append(f"<figure><video controls preload=none playsinline src='{e(v)}' poster='{e(thumb(v))}'></video>"
                         f"<figcaption><b>{e(t)}</b><span>{e(d)}</span><small>{e(info(v))} · <a href='{REPO}{e(v)}'>on GitHub</a></small></figcaption></figure>")
        cards.append("</div>")
    page = f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>KairoSim: videos</title><style>
body{{margin:0;font:16px/1.5 system-ui,sans-serif;background:#f4f2ec;color:#141414}}header{{background:#111;color:#f6f4ef;padding:18px 20px;border-bottom:4px solid #ffb81c}}
h1{{margin:0;font-size:30px}}header p{{margin:4px 0 0;color:#c9c6be;max-width:75ch}}main{{max-width:1240px;margin:auto;padding:8px 16px 40px}}
h2{{margin:28px 0 2px}}.i{{margin:0 0 10px;color:#555}}.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,360px),1fr));gap:16px}}
figure{{margin:0;background:#fff;border-radius:10px;overflow:hidden;box-shadow:0 1px 3px #0002}}video{{width:100%;display:block;background:#000;max-height:420px}}
figcaption{{padding:10px 12px;display:grid;gap:3px}}figcaption span{{font-size:14px;color:#333}}small{{color:#777}}a{{color:#1e6fd9}}</style></head>
<body><header><h1>KairoSim: videos</h1><p>A real Pittsburgh street rebuilt in 3D from one drive, simulated what-if futures, and photoreal versions checked against the simulation.
Code and method: <a style="color:#ffb81c" href="https://github.com/syeda-tamzida/dashcam-digital-twin">github.com/syeda-tamzida/dashcam-digital-twin</a></p></header><main>{''.join(cards)}</main></body></html>"""
    open("videos.html", "w").write(page)
    print("VIDEOS.md and videos.html:", len(allv), "videos")


if __name__ == "__main__":
    main()
