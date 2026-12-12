#!/usr/bin/env bash
# Camera poses for forward-moving dashcam video, using the real Argoverse lens calibration.
#
# Run AFTER Vid2Sim's run_sfm.sh has extracted and matched features (distorted/database.db exists).
# With COLMAP guessing the focal length, dashcam video registered only 3 of 319 frames;
# with the true intrinsics and GLOMAP it registered 319 of 319 (0.46 px reprojection error).
#
# Usage:  LOG=~/av2/<log_id> SEQ=~/scenes/pit01 SCALE=0.5 bash fix_sfm.sh
# Needs:  COLMAP and GLOMAP env vars pointing to the binaries (see docs/SETUP.md).
set -euo pipefail
LOG=${LOG:?set LOG to the Argoverse 2 log folder}
SEQ=${SEQ:?set SEQ to the Vid2Sim scene folder}
SCALE=${SCALE:-0.5}
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$SEQ"

# 1. clean any failed result; 'inputs' must be a real copy (the undistorter writes into 'images')
rm -rf distorted/sparse/0 sparse stereo run-colmap-*.sh inputs
python "$HERE/av2_to_vid2sim.py" "$LOG" /tmp/av2src "$SCALE"
mv /tmp/av2src/images inputs && rm -rf /tmp/av2src images
cp -r inputs images

# 2. write the real (scaled) lens parameters into the COLMAP database
python - "$LOG" "$SEQ" "$SCALE" <<'PY'
import sqlite3, sys, numpy as np, pandas as pd
log, seq, s = sys.argv[1], sys.argv[2], float(sys.argv[3])
I = pd.read_feather(f"{log}/calibration/intrinsics.feather")
r = I[I.sensor_name == "ring_front_center"].iloc[0]
p = np.array([r.fx_px*s, r.fy_px*s, r.cx_px*s, r.cy_px*s, r.k1, r.k2, 0.0, 0.0], dtype=np.float64)
db = sqlite3.connect(f"{seq}/distorted/database.db")
db.execute("UPDATE cameras SET model=4, params=?, prior_focal_length=1", (p.tobytes(),))  # 4 = OPENCV
db.commit()
print("lens set: fx=%.1f fy=%.1f cx=%.1f cy=%.1f k1=%.3f k2=%.3f" % tuple(p[:6]))
PY

# 3. global mapping (handles forward motion better than incremental)
mkdir -p distorted/sparse
"$GLOMAP" mapper --database_path distorted/database.db --image_path inputs --output_path distorted/sparse

# 4. undistort into the layout Vid2Sim trains on
"$COLMAP" image_undistorter --image_path inputs --input_path distorted/sparse/0 --output_path "$SEQ" --output_type COLMAP
mkdir -p sparse/0 && mv sparse/*.bin sparse/0/
"$COLMAP" model_analyzer --path sparse/0 2>&1 | grep -iE "Cameras|Images|Registered|Points|Mean"
