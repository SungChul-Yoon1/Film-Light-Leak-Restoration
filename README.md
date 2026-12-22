# 구조 인식 기반 아날로그 필름 빛샘 복원

빛샘으로 인해 부분적으로 가려진 이미지 구조를 복원하고, 사용자가 지정한 정보 소실 영역을 생성하는 연구 코드입니다.

**복원 방법** — 백색 빛샘은 주파수 융합과 투과율 기반 디테일 증폭으로 복원합니다. 적색 빛샘은 빛샘 마스크 외부에서 학습한 G/B→R 회귀를 사용합니다. 사용자가 지정한 코어 영역은 FLUX.2 Klein으로 생성하며, 선택적으로 Qwen 캡션을 사용할 수 있습니다. 참조 어텐션은 F, C0, C5 조건을 지원합니다. 복원 결과, 생성 가중치 및 실행 메타데이터를 저장합니다.

## 실험 결과

- 백색 빛샘 합성 테스트: 학습·개발에 사용하지 않은 원본 사진 11장에서 생성한 132장으로 평가했습니다. 부분적으로 가려진 영역에서 훼손 입력 대비 원본별 평균 PSNR 개선량의 중앙값은 **4.26 dB**였으며, 11장 중 10장에서 개선되었습니다.
- 제안한 보정 방법은 단순 주파수 융합 대비 사전에 정한 우월성 기준을 충족하지 못했습니다.
- 선택적 참조 차단은 동일한 원본 11장에서 얻은 합성 사례 22개 중 15개에서 참조 유지 대비 코어 LPIPS를 개선했으나, 두 훼손 유형 모두에서 PSNR은 감소했습니다.
- 실제 사진 평가는 24장의 이미지와 평가자 1명으로 진행했습니다. 평가 항목 495개 중 누락된 201개에는 1점을 부여했습니다.

[실험 보고서](reports/)와 [실험 재현 가이드](docs/experiments.md)를 참고하세요. 웹에서 수집한 실제 사진은 공개 범위에서 제외했으며, 예시 필름 사진은 연구자 소유입니다.

## 설치

모델 추론에는 Python 3.12 및 CUDA GPU를 사용합니다.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

연구 환경은 NVIDIA RTX A5000 (VRAM 24 GB)입니다. 의존성에는 안정 버전 PyTorch 2.7.1 / torchvision 0.22.1 조합을 사용합니다. 원래 실험에서는 개발 버전 2.7.0 / 0.22.0을 사용했습니다. 모든 의존성 버전은 원본 결과에 기록되어 있으며, 하드웨어나 라이브러리 변경에 따라 생성 픽셀이 달라질 수 있습니다.

[모델 설치 가이드](models/README.md)에 따라 모델 파일을 설치하세요. 가중치는 각 원본 프로젝트의 이용 조건에 따라 별도로 다운로드합니다.

## 사진 복원

마스크의 흰색 픽셀은 해당 영역을 지정합니다. 입력 이미지와 마스크의 크기는 같아야 하며, 코어는 복원 범위 안에 포함되어야 합니다. 처리 시 이미지의 짧은 변은 최대 512픽셀로 제한합니다.

```bash
# 신호 기반 백색 빛샘 복원
python src/restore.py examples/input.png examples/range_mask.png \
  --colour white --out outputs/white

# 선택적 참조 차단을 적용한 복원 및 생성
python src/restore.py examples/input.png examples/range_mask.png \
  --colour white --core examples/core_mask.png --arm C5 \
  --prompt "A residential street with houses, vegetation, utility poles and sky." \
  --out outputs/complete
```

`--prompt`를 생략하면 Qwen으로 자동 캡션을 생성합니다. `--fixed-prompt`는 공통 장면 연장 지시문만 사용합니다. 적색 빛샘 회귀는 `--colour red`를 지정합니다. 출력 디렉터리는 새로 만들거나 비어 있어야 합니다.

출력에는 `final.png`, `generated_map.png`, `meta.json`이 포함됩니다. 제공된 `examples/restored.png`는 위 C5 명령으로 공개 파이프라인에서 생성한 결과입니다. 새롭게 생성한 장면 내용에는 검증된 실제 정답 이미지가 없습니다.

## 실험 확인 및 재현

아래 명령은 연구자 소유 예시와 저장된 결과를 사용합니다. 모델 가중치 없이 CPU에서 실행할 수 있습니다.

```bash
python experiments/frequency_fusion.py --out outputs/frequency
python experiments/information_analysis.py --out outputs/band_correlations.csv
python evaluation/evaluate.py --summary
python evaluation/summarize_ratings.py
python src/check_pipeline.py
```

평가지표 계산, 캡션 비교 및 참조 어텐션 제거 실험은 [실험 재현 가이드](docs/experiments.md)를 참고하세요. 소규모 데이터에는 대표 사례를 포함하며, 원본 사진 단위로 결과를 집계할 수 있도록 전체 채점표를 제공합니다. 과거 데이터셋과 탐색 실험 전체를 재구성하려면 원래의 비공개 데이터가 필요합니다.

## 저장소 구성

- `src/` — 복원, 모델 조건화, 후처리 및 무결성 검사
- `experiments/` — 정보 분석, 주파수 복원 재현 및 참조·캡션 비교
- `evaluation/` — 이미지 평가지표 및 기존 실험 결과 집계
- `examples/` — 연구자 소유 사진, 마스크 및 저장된 결과
- `data/` — 채점표 및 연구자 소유 소규모 재현 샘플
- `reports/` — 최종 평가 보고서
- `third_party/` — 원본 Klein 인페인팅 구현 및 라이선스

## 사용 모델 및 오픈소스

본 연구는 [LaMa](https://github.com/advimman/lama), [FLUX.2](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B), [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), [Diffusers](https://github.com/huggingface/diffusers), [LPIPS](https://github.com/richzhang/PerceptualSimilarity)를 활용합니다. 외부 프로젝트 이용 조건은 [third_party/README.md](third_party/README.md)를 참고하세요.
