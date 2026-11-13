# UnlockHolmes — 간소화된 Step 1~5 연구용 파이프라인

이 패키지는 본인 소유·동의받은 시험용 영상의 손끝 궤적을 분석하는 **기하학적 추정 실험 코드**입니다. 실제 잠금 해제 정답을 보장하지 않으며, 추정 결과와 확인된 실제 정답을 구분합니다.

## 폴더 구조

```text
UnlockHolmes_Refactored/
├── run_pipeline.py                 # Step 1~5 한 번에 실행
├── README.md
├── requirements.txt
├── inputs/                         # 실험 영상 넣기 (빈 폴더)
├── steps/
│   ├── step01_tracking/tracking.py            # 손끝 Optical Flow -> CSV/동영상
│   ├── step02_homography/homography.py        # 프레임별 화면 좌표 보정
│   ├── step03_trajectory/trajectory.py        # 유효 구간/Median/RDP
│   ├── step04_grid_matching/grid_matching.py  # 격자 위치/크기 후보 및 점수
│   └── step05_pattern/pattern_prediction.py   # 최상위 후보, 이미지, 선택적 정확도
└── outputs/                        # 실행 시 생성
```

**이전 버전 대비 변경:** MediaPipe 모델, 합성 데모, 집계 스크립트, 개별 README를 제거했습니다. `step45_motion_v5_1.py`에 혼합되어 있던 기능을 독립 함수로 나눴고 파일을 Step별 폴더에 **중복 없이** 저장합니다. 알고리즘의 핵심은 기존 v4 Optical Flow, v5.1 화면 움직임 보정, Median/RDP 및 기존 27개 후보 기하학 점수화를 유지합니다.

## 1. Windows에서 설치

```cmd
cd /d D:\ewha\26-2\jgg\UnlockHolmes_Refactored
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

이미 `pattern-pilot\.venv`를 쓰고 있다면 새 가상환경 없이 `..\pattern-pilot\.venv\Scripts\python.exe`로 실행해도 됩니다.

## 2. 영상 하나를 처음부터 분석

`inputs\input.mp4`를 넣은 후:

```cmd
python run_pipeline.py --video inputs\input.mp4 --anchor-frame 7 --start-frame 0 --end-frame 55
```

- **Step 1:** `--anchor-frame`에서 검지 끝을 클릭하고 Enter. Optical Flow가 앞뒤로 추적합니다.
- **Step 2:** 기본적으로 첫·중간·마지막 프레임에서 화면의 **네 꼭짓점(TL→TR→BR→BL)**을 클릭하고 Enter. 베젤이 아닌 **화면 모서리**입니다.
- **Step 3:** 연속 구간 하나를 선택해 Median Filter, RDP 분석.
- **Step 4:** 3×3 격자 위치 후보를 생성하고 기하학적 점수로 정렬.
- **Step 5:** 가장 높은 순위 후보 하나를 출력. 부족하면 `판정 보류`.

`--start-frame`과 `--end-frame`은 **실제 화면 터치 제스처 구간**으로 지정하세요. Step 1의 `--anchor-frame`과 구분해야 합니다.

## 3. 기존 pattern-pilot 데이터 재사용 (현재 사용자에게 추천)

`UnlockHolmes_Refactored`와 `pattern-pilot`이 `D:\ewha\26-2\jgg` 아래의 형제 폴더라면:

```cmd
cd /d D:\ewha\26-2\jgg\UnlockHolmes_Refactored
..\pattern-pilot\.venv\Scripts\python.exe run_pipeline.py --video ..\pattern-pilot\input.mp4 --existing-tracking ..\pattern-pilot\input_results_v4 --start-frame 0 --end-frame 55
```

`--existing-tracking`은 `fingertip.csv`가 있는 폴더나 CSV 자체를 받습니다. Step 1을 다시 추적하지 않고 파일을 가져옵니다. 이 경우 Step 2의 휴대폰 꼭짓점은 새로 클릭합니다.

## 4. 편리한 옵션

**같은 영상의 모서리 선택 재사용:** 첫 실행으로 저장된 JSON을 다음 실행에 제공:

```cmd
python run_pipeline.py --video inputs\input.mp4 --reuse-tracking --corners-json outputs\input\step02_homography\screen_motion_keyframes.json --start-frame 0 --end-frame 55
```

**격자점이 화면에 보이는 시험용 영상에서 1회 보정:**

```cmd
python run_pipeline.py --video inputs\input.mp4 --reuse-tracking --calibrate-grid --calibration-frame 30 --start-frame 0 --end-frame 55
```

`--calibrate-grid`는 해당 프레임에 점들이 보여야 가능합니다. 바깥 네 **격자점 중심**을 TL→TR→BR→BL 순으로 클릭하세요. 이 값은 `outputs\input\step04_grid_matching\grid_calibration.json`에 저장됩니다. 같은 휴대폰과 같은 UI 배치의 다른 영상에 `--grid-calibration <path>`로 재사용할 수 있습니다. 보정하지 않으면 격자는 기본 위치를 이용한 **가설**일 뿐입니다.

**여러 프레임에서 화면이 크게 움직일 때:** `--keyframes 0,10,20,35,55`로 모서리 선택 프레임 추가.

**더 빠르게:** `--no-render-video`를 붙여 Step 2 QC 비디오만 생략.

**Step 5만 다시 출력:**

```cmd
python run_pipeline.py --video inputs\input.mp4 --reuse-analysis
```

**알려진 시험 정답으로 선택적 평가 (실제 입력한 정답만 사용):**

```cmd
python run_pipeline.py --video inputs\input.mp4 --reuse-analysis --ground-truth 1-2-3-6-9
```

이 옵션은 Step 5 평가에만 사용되며 후보 선택에는 반영되지 않습니다.

## 5. 결과 파일 (각각 한 곳에 저장)

```text
outputs/input/
├── step01_tracking/
│   ├── fingertip.csv
│   ├── tracked.mp4
│   └── trajectory.png
├── step02_homography/
│   ├── normalized_trajectory.csv
│   ├── screen_motion_keyframes.json
│   ├── screen_corners_by_frame.csv
│   ├── homography_summary.json
│   ├── before_after_overlay.png
│   ├── video_overlay_corrected.png
│   └── framewise_overlay.mp4          # --no-render-video이면 없음
├── step03_trajectory/
│   ├── trajectory_smoothed.csv
│   ├── turning_points.csv
│   ├── turning_points.png
│   └── trajectory_summary.json
├── step04_grid_matching/
│   ├── grid_hypotheses.csv
│   ├── grid_overlay.png
│   ├── nine_hypotheses.png           # 미보정일 때만
│   ├── grid_calibration.json         # 보정 시에만
│   └── summary.json
└── step05_pattern/
    ├── final_prediction.txt
    ├── final_prediction.json
    ├── final_pattern.png
    └── evaluation.json              # --ground-truth 지정 시에만
```

## 6. 구현과 평가의 중요한 한계

- **Step 1:** 현재는 MediaPipe가 아닌 수동 시작점 + LK Optical Flow. 프레임 전부 추적되어도 실제 손끝에서 드리프트할 수 있습니다.
- **Step 2:** 휴대폰 프레임은 수동 모서리 선택 사이를 **선형 보간**한 것이고, 손끝이 화면 위에 뜨면 Homography에 시차 오차가 남습니다.
- **Step 3:** RDP의 꺾임점은 디버깅용입니다. 중간에 지나가는 격자점을 놓치지 않도록 Step 4는 **전체 Median-smoothed 궤적**을 사용합니다.
- **Step 4:** 격자 미보정이면 시작 위치 9가지 × 간격 3가지 = 27개 후보를 계산합니다. Heuristic Score는 확률이 아닙니다. 완전한 Android 잠금 UI 동작을 시뮬레이션하지 않습니다.
- **Step 5:** 가장 낮은 점수를 가진 후보를 택합니다. 선택된 결과는 **추정 패턴**이지 검증된 실제 정답이 아닙니다.
- **검증:** 합성 CSV를 그대로 입력한 시험에서 1→2→3→6→9가 출력되었지만, 같은 영상을 실제 Optical Flow로 새로 추적하자 드리프트 때문에 판정이 보류됐습니다. 따라서 실제 촬영 데이터에서 별도 검증이 필요합니다.
