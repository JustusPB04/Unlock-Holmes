#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""추적 설정값 한 곳에 모음. 성능이 안 나오면 여기 숫자만 조정."""
from dataclasses import dataclass


@dataclass
class Config:
    # --- 폰 추적 (ECC: 폰 화면+윤곽 이미지를 첫 프레임과 직접 정렬) ---
    ecc_width: int = 200            # 정렬용 정면 템플릿 가로 크기(px). 클수록 정밀·느림
    ecc_margin: int = 24            # 화면 바깥 윤곽(폰 테두리/책상 경계)을 포함할 여백(px)
    ecc_iters: int = 80
    ecc_eps: float = 1e-4
    ecc_min_cc: float = 0.15        # 정렬 상관계수가 이보다 낮으면 실패(hold)로 처리 (0.35→0.15: 손에 든 영상 대응)
    ecc_max_step: float = 200.0     # 한 프레임에 모서리가 이보다 움직이면 실패로 처리 (px) (60→200)
    area_ratio: tuple = (0.25, 4.0)  # 정면 기준 면적 대비 허용 범위 (0.5~1.8 → 0.25~4)

    # --- 가려짐(손) 처리 ---
    occl_corner: float = 0.6        # 모서리 주변이 이 비율 미만만 보이면 '가려짐' -> 아핀 모드
    occl_total: float = 0.7         # 화면 전체가 이 비율 미만만 보이면 '가려짐'
    roi_pad: int = 160              # 직전 위치 주변 탐색 여백(px) (60→160)
    hold_pad_growth: int = 80     # 연속 실패 시 탐색 여백을 키우는 양(px/프레임, 최대 5프레임)

    # --- 피부색(손) 제외 ---
    exclude_skin: bool = True
    skin_lower: tuple = (0, 133, 77)     # YCrCb 하한
    skin_upper: tuple = (255, 173, 127)  # YCrCb 상한

    # --- 손끝 (하이브리드: MediaPipe Hands 우선 검출 + LK 광학흐름 보완) ---
    finger_jump_ratio: float = 0.18   # 화면 대각선 길이 대비 비율 (고정 px 대신 화면 크기에 비례)
    relock_after: int = 5           # 이만큼 연속으로 놓치면, 다음 MediaPipe 검출은 거리 상관없이 즉시 복귀(재획득)
    lk_win: int = 31                # MediaPipe가 이 프레임에서 손을 못 찾았을 때만 쓰는 보완용 LK 설정
    lk_levels: int = 3
    fb_limit: float = 3.0           # LK forward-backward 오차 한계(px)

    ecc_refine: bool = False        # True면 원해상도 ECC 한 번 더(정밀하지만 약 2배 느림)

    # --- 출력: pattern.png (점 9개 + 빨간 경로) 만 저장 ---
    # 화면 비율(0~1) 기준 점 위치. 실제 잠금화면 점 위치에 맞게 조정하세요.
    # (실측: 정면으로 편 화면에서 점 3x3이 화면 위쪽 절반에 몰려 있음 — 30_table(1), (5) 기준)
    pattern_x: tuple = (0.240, 0.500, 0.758)
    pattern_y: tuple = (0.562, 0.691, 0.821)
    screen_aspect: float = 2.0       # 폰 화면 세로/가로 비율. 패턴 이미지가 찌그러지지 않게 그릴 때 사용

    skin_tip_ymin: int = 120         # 손끝용 피부색 밝기(Y) 하한. 어두운 화면에 비친 손 반사를 거름
    skin_min_area: int = 600        # (hand) 편 화면(200x400)에서 이보다 작은 피부색 덩어리는 무시
    skin_tip_jump: float = 90.0      # (hand) 편 화면 기준, 직전 손끝에서 이보다 멀면 다른 덩어리로 보고 버림

    mp_model_complexity: int = 1    # 0→1: 손이 일부만 보여도 더 잘 잡는 무거운 모델
    mp_det_conf: float = 0.2         # 0.4→0.2: 검출 기준 완화
    mp_trk_conf: float = 0.2         # 0.4→0.2
    screen_pad_ratio: float = 0.25   # 화면 밖 25% 여유 두고, 그 밖으로 나간 손끝 후보는 버림