#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CoTracker3 + RANSAC Homography 폰 추적 / 기존 LK Optical Flow 손끝 추적기.

첫 프레임에서 손끝 1점과 폰 화면 모서리 4점을 클릭한다.
이후 폰 내부 다수 점은 CoTracker3로, 손끝은 기존 LK Optical Flow로 추적한다.
RANSAC으로 화면의 평면 변환을 계산하고, 이상치 제거 후 EMA로 꼭짓점을 안정화한다.
손끝은 기존 LK 추적을 유지하며 화면 기준 좌표로 변환한다.

실행:
  pip install torch torchvision opencv-python numpy matplotlib
  python cotracker_phone_stabilized.py inputs/input.mp4
  python cotracker_phone_stabilized.py inputs/input.mp4 --device cuda --grid 12

최초 실행 시 torch.hub에서 facebookresearch/co-tracker 모델과 가중치를
다운로드하므로 인터넷 연결이 필요하다. GPU 권장 (CPU는 느릴 수 있음).

출력: outputs_cotracker/trajectory.csv, trajectory.png, tracked.mp4
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 품질 판단 기준: 데이터에 맞춰 조정 가능
MIN_INLIERS = 12
MIN_INLIER_RATIO = 0.50
RANSAC_THRESHOLD_PX = 4.0
MAX_REPROJECTION_ERROR_PX = 4.0
MIN_INLIER_COVERAGE = 0.22  # inlier bounding box area / reference phone area
MAX_CORNER_JUMP_RATIO = 0.18  # relative to phone diagonal per frame
EMA_ALPHA = 0.55  # higher follows motion faster
MIN_QUAD_AREA_PX2 = 250.0
VISIBILITY_THRESHOLD = 0.5
MAX_FB_ERROR_PX = 3.0
MAX_JUMP_PX = 80.0
LK_PARAMS = dict(winSize=(31, 31), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def click_points(frame, title, count):
    """첫 프레임에서 클릭. ENTER 확정, R 초기화, ESC 종료."""
    h, w = frame.shape[:2]
    scale = min(2.0, 1200.0 / max(h, w))
    shown = cv2.resize(frame, (round(w * scale), round(h * scale)))
    points = []

    def callback(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < count:
            points.append((x / scale, y / scale))

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, callback)
    while True:
        canvas = shown.copy()
        for i, p in enumerate(points):
            q = tuple(np.round(np.array(p) * scale).astype(int))
            cv2.circle(canvas, q, 5, (255, 0, 255), -1)
            cv2.putText(canvas, str(i + 1), (q[0] + 7, q[1] - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
        cv2.putText(canvas, f'{len(points)}/{count}  ENTER=OK R=reset ESC=exit',
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow(title, canvas)
        key = cv2.waitKey(30) & 0xff
        if key == 27:
            cv2.destroyWindow(title)
            raise SystemExit('사용자가 선택을 취소했습니다.')
        if key in (ord('r'), ord('R')):
            points.clear()
        if key in (13, 10, 32) and len(points) == count:
            cv2.destroyWindow(title)
            return np.asarray(points, dtype=np.float32)


def load_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f'영상을 열 수 없습니다: {path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError('영상 프레임이 없습니다.')
    return frames, fps


def sample_phone_points(corners, grid=12, margin=0.08):
    """폰의 네 꼭짓점으로 정의한 사각형 내부에 균일한 특징점 생성.

    입력 순서: 좌상, 우상, 우하, 좌하 (화면 기준).
    화면이 무늬 없는 단색이라면 추적이 불안정할 수 있다.
    """
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    h = cv2.getPerspectiveTransform(unit, corners.astype(np.float32))
    axis = np.linspace(margin, 1 - margin, grid, dtype=np.float32)
    uv = np.array([(x, y) for y in axis for x in axis], np.float32)
    xy = cv2.perspectiveTransform(uv.reshape(-1, 1, 2), h).reshape(-1, 2)
    return xy


def load_model(device):
    """공식 CoTracker3 offline 모델을 torch.hub에서 로드."""
    print('[모델] CoTracker3 offline 로드 중 (첫 실행은 다운로드)...')
    model = torch.hub.load('facebookresearch/co-tracker',
                           'cotracker3_offline', trust_repo=True)
    return model.to(device).eval()


@torch.inference_mode()
def track_with_cotracker(model, frames, initial_points, device):
    """모든 점을 첫 프레임(t=0)에 지정하여 전체 영상을 추적.

    tracks: (T,N,2), visible: (T,N) bool
    긴 영상에서는 전체 프레임을 GPU에 올리므로 메모리가 많이 필요함.
    """
    rgb = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames])
    video = torch.from_numpy(rgb).permute(0, 3, 1, 2)[None].float()
    queries = np.column_stack([
        np.zeros(len(initial_points), dtype=np.float32), initial_points
    ])
    queries = torch.from_numpy(queries)[None]
    print(f'[추적] {len(frames)}프레임, {len(initial_points)}개 점')
    # torch.hub 모델은 forward(video, queries=...) API를 제공한다.
    pred_tracks, pred_visibility = model(
        video.to(device), queries=queries.to(device)
    )
    tracks = pred_tracks[0].detach().cpu().numpy()
    vis = pred_visibility[0].detach().cpu().numpy()
    return tracks, vis >= VISIBILITY_THRESHOLD


def track_one_step(gray_a, gray_b, pt):
    """원본 simple_track.py의 손끝 LK 추적 및 forward-backward 검증."""
    p0 = np.array([[pt]], dtype=np.float32)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, p0, None, **LK_PARAMS)
    if st1 is None or st1[0, 0] != 1:
        return None, False
    p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, p1, None, **LK_PARAMS)
    if st2 is None or st2[0, 0] != 1:
        return None, False
    fb_error = float(np.linalg.norm(p0_back[0, 0] - p0[0, 0]))
    if fb_error > MAX_FB_ERROR_PX:
        return None, False
    jump = float(np.linalg.norm(p1[0, 0] - p0[0, 0]))
    if jump > MAX_JUMP_PX:
        return None, False
    return p1[0, 0], True


def track_fingertip_lk(frames, initial_fingertip):
    """원본과 동일하게 한 번 LOST 되면 영상 끝까지 결측으로 유지."""
    n = len(frames)
    positions = np.full((n, 2), np.nan, dtype=np.float32)
    visible = np.zeros(n, dtype=bool)
    positions[0] = initial_fingertip
    visible[0] = True
    current = np.asarray(initial_fingertip, dtype=np.float32).copy()
    prev_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    for t in range(1, n):
        gray = cv2.cvtColor(frames[t], cv2.COLOR_BGR2GRAY)
        if visible[t - 1]:
            new_pt, ok = track_one_step(prev_gray, gray, current)
            if ok:
                current = new_pt
                positions[t] = new_pt
                visible[t] = True
        prev_gray = gray
    return positions, visible


def estimate_phone_transform(reference, observed, visible):
    """RANSAC and spatial-coverage checks reject unstable phone transforms."""
    indices = np.flatnonzero(visible)
    if len(indices) < MIN_INLIERS:
        return None, 0, np.nan
    src = reference[indices].astype(np.float32)
    dst = observed[indices].astype(np.float32)
    h, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_THRESHOLD_PX)
    if h is None or mask is None or not np.isfinite(h).all():
        return None, 0, np.nan
    inliers = mask.ravel().astype(bool)
    n = int(inliers.sum())
    if n < MIN_INLIERS or n / len(indices) < MIN_INLIER_RATIO:
        return None, n, np.nan
    good_src = src[inliers]
    ref_span = np.ptp(reference, axis=0)
    good_span = np.ptp(good_src, axis=0)
    coverage = float(np.prod(good_span) / max(np.prod(ref_span), 1.0))
    if coverage < MIN_INLIER_COVERAGE:
        return None, n, np.nan
    projected = cv2.perspectiveTransform(good_src.reshape(-1, 1, 2), h).reshape(-1, 2)
    errors = np.linalg.norm(projected - dst[inliers], axis=1)
    median_error = float(np.median(errors))
    if median_error > MAX_REPROJECTION_ERROR_PX:
        return None, n, median_error
    return h, n, median_error


def valid_quad(corners, width, height):
    if not np.isfinite(corners).all():
        return False
    area = abs(cv2.contourArea(corners.astype(np.float32)))
    if area < MIN_QUAD_AREA_PX2:
        return False
    # 과도한 원근 왜곡 / 뒤집힘 방지
    cross = []
    for i in range(4):
        a = corners[(i + 1) % 4] - corners[i]
        b = corners[(i + 2) % 4] - corners[(i + 1) % 4]
        cross.append(float(np.cross(a, b)))
    if not (all(x > 0 for x in cross) or all(x < 0 for x in cross)):
        return False
    if np.any(corners[:, 0] < -width) or np.any(corners[:, 0] > 2 * width):
        return False
    if np.any(corners[:, 1] < -height) or np.any(corners[:, 1] > 2 * height):
        return False
    return True


def reconstruct(tracks, visible, initial_corners, phone_points, frame_shape):
    """Reject outliers first, then EMA-smooth corners; never smooth fingertip."""
    n_frames = len(tracks)
    height, width = frame_shape[:2]
    corners_all = np.full((n_frames, 4, 2), np.nan, np.float32)
    norm = np.full((n_frames, 2), np.nan, np.float32)
    phone_ok = np.zeros(n_frames, bool)
    inlier_counts = np.zeros(n_frames, int)
    reproj_errors = np.full(n_frames, np.nan)
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    previous = None
    previous_t = None
    for t in range(n_frames):
        h, n, error = estimate_phone_transform(phone_points, tracks[t, 1:], visible[t, 1:])
        inlier_counts[t] = n
        reproj_errors[t] = error
        if h is None:
            continue
        raw = cv2.perspectiveTransform(initial_corners.reshape(-1, 1, 2), h).reshape(4, 2)
        if not valid_quad(raw, width, height):
            continue
        if previous is not None:
            diagonal = max(float(np.linalg.norm(previous[0] - previous[2])), 1.0)
            elapsed = max(t - previous_t, 1)
            displacements = np.linalg.norm(raw - previous, axis=1)
            # Reject sudden geometric jumps, but allow motion over missing frames.
            if float(np.max(displacements)) > MAX_CORNER_JUMP_RATIO * diagonal * elapsed:
                continue
            smoothed = (EMA_ALPHA * raw + (1.0 - EMA_ALPHA) * previous).astype(np.float32)
        else:
            smoothed = raw.astype(np.float32)
        if not valid_quad(smoothed, width, height):
            continue
        corners_all[t] = smoothed
        phone_ok[t] = True
        previous = smoothed
        previous_t = t
        if visible[t, 0]:
            screen_h = cv2.getPerspectiveTransform(smoothed, unit)
            norm[t] = cv2.perspectiveTransform(
                tracks[t, 0].reshape(1, 1, 2).astype(np.float32), screen_h
            )[0, 0]
    return corners_all, norm, phone_ok, inlier_counts, reproj_errors


def save_csv(path, fps, tracks, visible, corners, norm, phone_ok,
             inlier_counts, errors):
    header = ['frame', 'time_s', 'status', 'finger_x_px', 'finger_y_px']
    for i in range(1, 5):
        header += [f'corner{i}_x', f'corner{i}_y']
    header += ['finger_x_screen_ratio', 'finger_y_screen_ratio',
               'phone_inliers', 'phone_median_error_px']

    def fmt(value, digits=3):
        return round(float(value), digits) if np.isfinite(value) else ''

    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for t in range(len(tracks)):
            status = ('ok' if phone_ok[t] and visible[t, 0] else
                      'finger_lost' if not visible[t, 0] else 'phone_lost')
            finger = tracks[t, 0] if visible[t, 0] else [np.nan, np.nan]
            writer.writerow([t, round(t / fps, 4), status,
                             *[fmt(x) for x in finger],
                             *[fmt(x) for x in corners[t].flatten()],
                             *[fmt(x, 4) for x in norm[t]],
                             int(inlier_counts[t]), fmt(errors[t])])


def save_plot(path, tracks, visible, norm):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    px = tracks[:, 0].copy()
    px[~visible[:, 0]] = np.nan
    axes[0].plot(px[:, 0], px[:, 1], '.-', ms=3)
    axes[0].invert_yaxis()
    axes[0].set_title('Fingertip in video pixels')
    axes[0].set_xlabel('x (px)')
    axes[0].set_ylabel('y (px)')
    axes[0].grid(alpha=0.3)
    axes[1].plot(norm[:, 0], norm[:, 1], '.-', ms=3)
    axes[1].add_patch(plt.Rectangle((0, 0), 1, 1, fill=False))
    axes[1].set_xlim(-0.2, 1.2)
    axes[1].set_ylim(1.2, -0.2)
    axes[1].set_title('Fingertip relative to phone screen')
    axes[1].set_xlabel('x (screen ratio)')
    axes[1].set_ylabel('y (screen ratio)')
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_video(path, frames, fps, tracks, visible, corners, phone_ok,
               norm, inlier_counts):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'),
                             fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f'출력 영상을 열 수 없습니다: {path}')
    trail = []
    for t, original in enumerate(frames):
        frame = original.copy()
        if phone_ok[t]:
            poly = np.round(corners[t]).astype(np.int32)
            cv2.polylines(frame, [poly], True, (0, 215, 255), 2, cv2.LINE_AA)
            for i, p in enumerate(poly):
                cv2.circle(frame, tuple(p), 5, (0, 215, 255), -1)
                cv2.putText(frame, str(i + 1), tuple(p + 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 215, 255), 2)
        if visible[t, 0]:
            p = tuple(np.round(tracks[t, 0]).astype(int))
            trail.append(p)
            cv2.circle(frame, p, 7, (0, 255, 0), -1)
        else:
            trail.append(None)
        # 결측 프레임 사이를 임의로 선으로 연결하지 않음
        for a, b in zip(trail[:-1], trail[1:]):
            if a is not None and b is not None:
                cv2.line(frame, a, b, (0, 255, 0), 2, cv2.LINE_AA)
        status = ('TRACKING' if phone_ok[t] and visible[t, 0] else
                  'FINGER LOST' if not visible[t, 0] else 'PHONE LOST')
        cv2.putText(frame, f'frame {t} | {status} | inliers {inlier_counts[t]}',
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if status == 'TRACKING' else (0, 0, 255), 2)
        if np.isfinite(norm[t]).all():
            cv2.putText(frame, f'screen ({norm[t, 0]:.3f}, {norm[t, 1]:.3f})',
                        (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (255, 255, 255), 2)
        writer.write(frame)
    writer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', nargs='?', default='inputs/input.mp4')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default=None)
    parser.add_argument('--grid', type=int, default=12,
                        help='폰 내부 포인트 grid 한 변 개수 (기본 12 = 144개)')
    parser.add_argument('--output', default='outputs_cotracker')
    args = parser.parse_args()
    if args.grid < 3:
        parser.error('--grid는 최소 3이어야 합니다.')
    video_path = Path(args.video)
    if not video_path.is_file():
        parser.error(f'영상이 없습니다: {video_path}')
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA를 사용할 수 없습니다. --device cpu로 실행하세요.')
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    frames, fps = load_video(video_path)
    print(f'[영상] {len(frames)} frames, {fps:.2f} fps, {frames[0].shape[1]}x{frames[0].shape[0]}')
    fingertip = click_points(frames[0], '1. Click fingertip', 1)
    corners = click_points(frames[0], '2. Click 4 PHONE SCREEN corners: TL TR BR BL', 4)
    phone_points = sample_phone_points(corners, args.grid)
    # 폰만 CoTracker3로 추적. 손끝은 원본 LK Optical Flow 사용.
    model = load_model(device)
    phone_tracks, phone_visible = track_with_cotracker(model, frames, phone_points, device)
    finger_tracks, finger_visible = track_fingertip_lk(frames, fingertip[0])
    # 기존 CSV/그래프/영상 함수가 기대하는 [손끝, 폰 특징점...] 구조 유지
    tracks = np.concatenate([finger_tracks[:, None, :], phone_tracks], axis=1)
    visible = np.concatenate([finger_visible[:, None], phone_visible], axis=1)
    print(f'[손끝 LK] 성공 프레임: {int(finger_visible.sum())}/{len(frames)}')
    corners_all, norm, phone_ok, inliers, errors = reconstruct(
        tracks, visible, corners, phone_points, frames[0].shape
    )
    save_csv(out / 'trajectory.csv', fps, tracks, visible, corners_all,
             norm, phone_ok, inliers, errors)
    save_plot(out / 'trajectory.png', tracks, visible, norm)
    save_video(out / 'tracked.mp4', frames, fps, tracks, visible,
               corners_all, phone_ok, norm, inliers)
    success = int((phone_ok & visible[:, 0]).sum())
    print(f'[완료] 화면+손끝 추적 가능 프레임: {success}/{len(frames)}')
    print(f'[저장] {out}/trajectory.csv, trajectory.png, tracked.mp4')
    print('[주의] 화면 기준 좌표는 손끝의 영상상 투영 위치이며 실제 터치 여부를 판정하지 않습니다.')


if __name__ == '__main__':
    main()
