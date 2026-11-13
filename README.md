<img width="1245" height="622" alt="image" src="https://github.com/user-attachments/assets/25f1c64a-8a54-4543-b09f-fea048a4b3a3" />


<process>
**① OpenCV — 영상 읽기**

MP4 → 프레임별 이미지 배열

**② 사용자 — 초기 좌표 지정**

손끝 1점 + 폰 모서리 4점 클릭

**③ CoTracker3**

AI로 폰 특징점 추적

**④ LK Optical Flow**

손끝 1점 추적

**⑤ RANSAC + Homography**

폰 특징점들 → 네 꼭짓점 계산

**⑥ 이상치 검사 + EMA**

잘못된 위치 제거, 미세한 흔들림 완화

**⑦ 화면 좌표 변환**

손끝 픽셀 좌표 → 폰 화면 기준 좌표

**⑧ 결과 저장**

CSV · 궤적 그래프 · MP4
