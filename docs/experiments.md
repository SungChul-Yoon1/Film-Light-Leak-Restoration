# 포트폴리오 실험 재현 가이드

## H1 — 잔존 이미지 정보

```bash
python experiments/information_analysis.py --out outputs/band_correlations.csv
```

독립 테스트의 백색 빛샘 사례 b05에 대해 정답 이미지와 주파수 대역별 Pearson 상관계수를 다시 계산합니다. 연구와 동일한 6개 대역 Laplacian 분해를 사용해 강한 훼손 영역 중 전이 영역을 제외한 부분에서 입력과 LaMa를 비교합니다. 이 사례는 앞선 원본 8장 기반 개발 분석과 별개입니다.

스크립트는 기존 상대 정보량 요약도 표시합니다. `data/information_summary.csv`와 `data/frequency_correlations.csv`는 원래 결과를 보존합니다. 전체 원본 데이터의 정규화 상호정보량을 다시 계산하려면 비공개 원본 사진과 정렬 정보가 필요합니다.

## H2 실험 1 — 주파수 융합

```bash
python experiments/frequency_fusion.py --out outputs/frequency
```

고정된 연구 함수를 사용하여 독립 테스트 원본 1장의 기존 LaMa 및 DCP 예측을 재조합합니다. 전체 복원 범위에 LaMa를 적용한 결과, 단순 융합 B0, C1b, C1e를 비교합니다. 원래 개발 단계의 융합 결과는 `data/frequency_fusion_summary.csv`에 보존되어 있습니다.

## H2 실험 2 — 독립 평가

```bash
python evaluation/evaluate.py \
  --prediction outputs/frequency/C1e.png \
  --target data/samples/test_b05_B_neutral/gt.png \
  --input data/samples/test_b05_B_neutral/deg.jpg \
  --masks data/samples/test_b05_B_neutral/masks.npz \
  --out outputs/restoration_metrics.csv
python evaluation/evaluate.py --summary
```

`R1_oc`는 강한 훼손 영역과 전이 영역의 합집합에서 beta >= 0.5인 생성 코어를 제외한 영역입니다. 정상 픽셀은 extent 외부에 있습니다. 요약 명령은 저장된 백색 빛샘 사례 132개를 원본 사진별로 집계하고 원본 단위 개선량의 중앙값을 출력합니다. 이미지 평가 명령은 제공된 예시 1개의 지표를 다시 계산합니다. 포함된 샘플의 PSNR은 원래 기록과 대조하여 확인했습니다.

## H3 실험 1 — 자동 캡션

별도로 설치한 LaMa, Klein, Qwen 가중치와 CUDA GPU가 필요합니다.

```bash
python experiments/reference_ablation.py examples/input.png examples/range_mask.png \
  --core examples/core_mask.png --colour white --comparison caption \
  --out outputs/caption
```

두 조건 모두 참조를 유지한 상태에서 자동 장면 캡션과 고정 장면 연장 지시문을 비교합니다. 실행기는 사전 채움 이미지가 동일한지 확인하며 모델 학습은 수행하지 않습니다.

저장된 소규모 합성 예시는 제공된 `no_vlm.png`와 `F.png`를 비교합니다.

```bash
python evaluation/evaluate.py \
  --prediction data/samples/test_b08_CB_neutral/F.png \
  --target data/samples/test_b08_CB_neutral/gt.png \
  --input data/samples/test_b08_CB_neutral/deg.jpg \
  --masks data/samples/test_b08_CB_neutral/masks.npz \
  --lpips --out outputs/generation_metrics.csv
```

두 독립 실험은 모두 JPEG 디코딩된 `deg.jpg`를 사용합니다. `deg.png`는 출처 추적을 위해 보존합니다. `--lpips`는 공간별 AlexNet LPIPS를 사용하며 사전학습 가중치를 다운로드할 수 있습니다.

## H3 실험 2 — 훼손 참조 토큰 제거

먼저 메인 README의 전체 복원 명령을 실행해 `outputs/complete`를 준비합니다.

```bash
python experiments/reference_removal.py --prepared outputs/complete \
  --out outputs/reference_removal
```

전체 참조 조건과 참조 제거 조건에 동일한 준비 이미지와 프롬프트를 사용합니다. 생성 마스크가 한쪽 가장자리에 닿으면 겹치지 않는 가로 방향 크롭을 인코딩하고 원래 위치 ID를 유지합니다. 그렇지 않으면 생성 마스크와 겹치는 참조 토큰 및 위치 ID를 제거합니다. 이는 초기 통합 탐색 실험의 규칙을 제공된 사진에 적용한 것이며 C0 어텐션 마스크 구현과는 다릅니다.

원래 개발 사진 9장에는 제3자 웹 사진이 포함되어 공개하지 않습니다. 이 명령은 특정 W03/W09 시연 이미지가 아닌 연구자 소유 예시에서 해당 개입을 재현합니다.

## H3 실험 3 — 선택적 어텐션 차단

```bash
python experiments/reference_ablation.py examples/input.png examples/range_mask.png \
  --core examples/core_mask.png --colour white --comparison reference \
  --prompt "A residential street with houses, vegetation, utility poles and sky." \
  --out outputs/reference
```

F는 참조 어텐션을 유지합니다. C0는 모든 블록과 스텝에서 생성 마스크에 해당하는 참조 키를 차단합니다. C5는 50스텝 중 처음 25스텝에서 블록 6–10의 해당 키를 차단합니다. 시드 20261223, guidance 4, strength 1을 고정합니다. `--prompt`를 생략하면 하나의 자동 캡션을 F/C0/C5에 공통으로 사용합니다. 토큰 배치와 모든 어텐션 호출을 검사합니다.

## 사람 평가 및 공개 전 검증

`evaluation/summarize_ratings.py`는 익명화된 평가표를 다시 집계합니다. 누락된 평가는 1점으로 처리하고 `imputed` 열에 집계했습니다. 실제 사진에 관한 결론은 평가자 1명의 시각적 선호에 기반합니다.

공개 샘플의 합성 PSNR과 LPIPS는 기존 기록과 일치합니다. 어텐션 훅 테스트와 실제 W18 C5 추론 테스트를 통과했으며, 마스크 외부 픽셀이 그대로 유지되는 것도 확인했습니다. 모델 테스트에서는 별도 디렉터리에 Diffusers 0.38.0을 설치했습니다. 안정 버전 PyTorch 휠 조합을 사용하는 완전한 신규 설치는 아직 검증하지 않았습니다. 원래 연구 실험에서는 개발 버전 PyTorch 휠을 사용했습니다.
