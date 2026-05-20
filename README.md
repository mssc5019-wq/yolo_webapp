# YOLOv5 실시간 객체 탐지 · 웹 버전

EmmettHwang의 [yolov5ReadTime](https://github.com/EmmettHwang/yolov5ReadTime) 프로젝트를 **브라우저에서 바로 실행**되는 웹 앱으로 변환한 프로젝트입니다.

## ✅ 구현된 기능

| 기능 | 원본 Python | 웹 버전 |
|------|-------------|---------|
| 실시간 객체 탐지 | `cv2.VideoCapture(0)` | `getUserMedia()` |
| 모델 추론 | `torch.hub.load('yolov5s')` | `cocoSsd.load()` (TF.js) |
| 프레임 스킵 | `frame_skip` 변수 | 슬라이더로 1~10 조절 |
| 결과 저장 | `cv2.imwrite()` | `canvas.toDataURL()` PNG 다운로드 |
| 시각화 | `results.render()` | Canvas 2D 바운딩 박스 렌더링 |
| 신뢰도 조절 | - | 슬라이더 10~95% 실시간 조절 |
| FPS 측정 | - | 실시간 FPS 표시 |
| 클래스 통계 | - | 클래스별 탐지 누적 카운트 |
| 탐지 이력 로그 | - | 최근 60개 이력 표시 |

## 🗂 파일 구조

```
index.html          메인 페이지
css/
  style.css         다크 테마 스타일
js/
  app.js            TF.js COCO-SSD 탐지 로직
README.md
```

## 🔗 진입점

- `/` — 메인 페이지 (Hero + 데모 + 기능 소개 + 작동 원리 + 코드 비교)
- `#demo` — 실시간 탐지 데모 섹션
- `#features` — 기능 소개
- `#how` — 작동 원리 파이프라인
- `#code` — Python ↔ JS 코드 비교

## 🛠 기술 스택

- **TensorFlow.js** `4.17.0` — 브라우저 딥러닝
- **COCO-SSD** `2.2.3` — 80클래스 객체 탐지 모델
- **MediaDevices API** — 웹캠 스트림
- **Canvas 2D API** — 바운딩 박스 시각화
- **Font Awesome 6** — 아이콘
- **Google Fonts** (Inter, JetBrains Mono)

## ❌ 미구현 / 차이점

- YOLOv5s 원본 모델 대신 COCO-SSD(MobileNetV2 기반) 사용 — 브라우저 용량 제한
- GPU 가속은 WebGL 백엔드로 대체
- Python 환경 설치 과정 불필요 (브라우저에서 바로 실행)

## 📌 사용 방법

1. 웹사이트 접속
2. **웹캠 시작** 버튼 클릭 → 카메라 권한 허용
3. 신뢰도·프레임 스킵 슬라이더로 성능 조절
4. **현재 프레임 저장** 버튼으로 PNG 다운로드

---
원본 GitHub: https://github.com/EmmettHwang/yolov5ReadTime
