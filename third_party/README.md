# 외부 프로젝트 코드

`pipeline_flux2_klein_inpaint.py`는 연구 당시 Diffusers 0.38.0 환경에서 실제 사용한 인페인팅 파일의 원본입니다. 저작권은 Black Forest Labs와 The HuggingFace Team에 있습니다. Apache-2.0 라이선스는 `LICENSE-diffusers`에 포함되어 있습니다.

`src/klein_loader.py`는 상대 임포트가 정상적으로 동작하도록 해당 파일을 Diffusers 패키지 네임스페이스에서 로딩합니다. 나머지 기능은 설치된 `diffusers==0.38.0` 패키지를 사용합니다. 약 60 KB 크기의 파일만 보존함으로써 라이브러리 전체를 복사하지 않고 실험에 사용한 인페인팅 동작을 고정합니다.

원본 파일에는 기존 제3자 저작권 헤더가 유지되어 있습니다. LaMa, Qwen, FLUX의 모델 가중치는 별도 의존성입니다. 해당 모델이나 외부 원본 파일에는 이 프로젝트의 일괄 라이선스를 적용하지 않습니다.
