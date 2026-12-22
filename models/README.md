# 모델 설치

모델은 별도로 다운로드하고 원본 프로젝트의 이용 조건을 준수합니다.

- `models/big-lama.pt` — 기존 LaMa 추론 인터페이스에서 사용하는 TorchScript big-LaMa 체크포인트입니다. 스크립트는 이미지와 마스크 텐서로 모델을 호출합니다. 다른 형식의 체크포인트는 변환이 필요합니다. [LaMa](https://github.com/advimman/lama) 참고.
- `models/klein/` — Diffusers 형식의 `black-forest-labs/FLUX.2-klein-base-4B`입니다. [모델 페이지](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) 참고.
- `models/qwen/` — `Qwen/Qwen2.5-VL-7B-Instruct`입니다. 자동 캡션을 사용할 때만 필요합니다. [모델 페이지](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) 참고.

모델은 위 로컬 경로에서 로딩됩니다. LPIPS는 별도의 사전학습 AlexNet 가중치를 사용합니다. 저장된 CPU 샘플을 재현할 때는 복원 및 생성 모델을 로딩하지 않습니다.
