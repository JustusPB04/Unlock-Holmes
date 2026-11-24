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
    ecc_min_cc: float = 0.35        # 정렬 상관계수가 이보다 낮으면 실패(hold)로 처리
    ecc_max_step: float = 60.0      # 한 프레임에 모서리가 이보다 움직이면 실패로 처리 (px)
    area_ratio: tuple = (0.5, 1.8)  # 정면 기준 면적 대비 허용 범위

    # --- 가려짐(손) 처리 ---
    occl_corner: float = 0.6        # 모서리 주변이 이 비율 미만만 보이면 '가려짐' -> 아핀 모드
    occl_total: float = 0.7         # 화면 전체가 이 비율 미만만 보이면 '가려짐'
    roi_pad: int = 60               # 직전 위치 주변 탐색 여백(px)
    hold_pad_growth: int = 40       # 연속 실패 시 탐색 여백을 키우는 양(px/프레임, 최대 5프레임)

    # --- 피부색(손) 제외 ---
    exclude_skin: bool = True
    skin_lower: tuple = (0, 133, 77)     # YCrCb 하한
    skin_upper: tuple = (255, 173, 127)  # YCrCb 상한

    # --- 손끝 (하이브리드: MediaPipe Hands 우선 검출 + LK 광학흐름 보완) ---
    mp_det_conf: float = 0.4        # MediaPipe 손 검출 최소 신뢰도
    mp_trk_conf: float = 0.4        # MediaPipe 프레임간 추적 최소 신뢰도
    finger_jump: float = 80.0       # 직전 위치 대비 허용 이동량(px). MediaPipe/LK 결과 둘 다 이 기준으로 검증
    relock_after: int = 5           # 이만큼 연속으로 놓치면, 다음 MediaPipe 검출은 거리 상관없이 즉시 복귀(재획득)
    lk_win: int = 31                # MediaPipe가 이 프레임에서 손을 못 찾았을 때만 쓰는 보완용 LK 설정
    lk_levels: int = 3
    fb_limit: float = 3.0           # LK forward-backward 오차 한계(px)

    # --- 출력 ---
    render_video: bool = True       # tracked.mp4 저장 여부 (배치 속도 올리려면 False)