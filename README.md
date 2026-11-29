# Match Review

**Football video analysis with player tracking and synchronized tactical replay**

Upload a match clip and review it from two perspectives. The video shows tracked players in the original footage, while a top-down pitch shows where they move over the same sequence. Use both views to follow off-ball runs, inspect player spacing, and see how positions change as play develops.

<!-- After adding a replay screenshot to the repository, display it here. -->

## What you can review

| Feature | What it shows |
| --- | --- |
| **Match footage** | Tracked players and goalkeepers, with a separate `REF` label for detected officials. |
| **Tactical pitch** | Projected player positions and short movement trails synchronized with the footage. |
| **Ball-carrier view** | The estimated ball carrier when the ball and nearby players can be associated with confidence. Otherwise, the replay displays `Carrier unclear`. |
| **Player spacing** | Estimated distances between nearby players when the pitch can be calibrated. |
| **Replay exports** | An annotated MP4 and a CSV with frame-level tracking information. |

## Run locally

### 1. Set up Python

On macOS, open a terminal in the repository root. Use Python 3.12 and run:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m pip install streamlit ultralytics imageio-ffmpeg gdown 'supervision==0.30.9'
```

If the project already has a working `.venv`, go directly to the launch step.

### 2. Launch the app

```bash
bash broadcast_studio/launch.sh
```

Open [Match Review on localhost](http://127.0.0.1:8504). The launcher downloads the player and pitch model weights into `examples/soccer/data/` if they are missing. Ball-carrier analysis uses the additional `football-ball-detection.pt` checkpoint in the same folder. See the [upstream soccer setup](https://github.com/roboflow/sports/blob/main/examples/soccer/README.md#-install) for the model assets.

### 3. Analyze a clip

1. Upload an MP4 or MOV. A wide-angle clip with visible pitch markings is a good first test.
2. Select **Tactical Pitch**, **Full HD**, and the number of seconds to analyze.
3. Select **CPU** or **Apple GPU (MPS)** on a compatible Mac, then click **Analyze match**.
4. Play the generated replay or download the MP4 and tracking CSV.

## How it works

YOLO detects objects and pitch landmarks. ByteTrack links player detections across frames. When enough pitch landmarks are visible, OpenCV uses a homography to map player positions onto a top-down pitch. Streamlit provides the upload and review interface, and FFmpeg encodes the annotated replay.

When pitch alignment is unavailable, the replay can switch to a labeled camera-position view. Spacing measurements are estimates based on the pitch template. Camera cuts, occlusion, and small or blurred players can affect track continuity.

## Credits and license

Match Review adds a browser-based upload, synchronized replay, and export workflow to the football computer vision components from [Roboflow Sports](https://github.com/roboflow/sports). See [LICENSE](LICENSE) for the upstream MIT license and copyright notice.
