# 환경 계획

아직 설치/검증된 lock 없음. 후속 단계에서 원본 requirements-cpu.txt 또는 GPU/driver에 맞는 cuda12/cuda13 파일을 검토한다. 원본 environment.yml은 Python 3.10이지만 호환성은 실제 검증해야 한다.

학습 venv를 분리하고 CPU/GPU별 Python/JAX/jaxlib/Flax/Optax/NumPy/SciPy/plotting/pytest 버전, GPU driver/OS/device/dtype를 기록한다. Codex의 PDF 추출 환경은 학습 환경이 아니다.

최초 통과 후 실제 requirements-cpu.lock.txt 또는 requirements-gpu.lock.txt와 설치/검증 명령을 저장한다. 검증 전 임의의 버전 pin을 만들지 않는다.

## 현재 코드 환경 구분

pyproject.toml의 기본 의존성은 NumPy, model extra는 JAX/Flax/Optax다. 현재 테스트는 Codex bundled Python의 NumPy로 실행했으며 학습용 환경을 설치한 것이 아니다. 독립 학습 venv와 실제 호환성 lock은 아직 없다. CPU용 시작 후보 명령은 `python -m pip install -e ".[model]"`이며 미실행이다. Workspace interpreter 경로는 상대적인 `.venv/Scripts/python.exe`; Linux에서는 `.venv/bin/python`을 선택한다.
