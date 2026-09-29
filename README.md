# NimsNeuro

DGIST NIMS 신경 신호 분석 도구입니다. 녹음 파일을 **블록 다이어그램**(Simulink 방식) 위에 올려놓고, 블록을 선으로 이어 처리 파이프라인을 만들고, 결과를 실시간 창으로 보면서 파라미터를 조정합니다.

## 주요 기능

- **워크스페이스 = 블록 다이어그램**: 데이터 파일, 처리 블록, 결과 블록을 캔버스에 놓고 포트를 드래그해 연결합니다. 여러 파일과 파이프라인을 한 화면에서 다룹니다.
- **지연 로드**: 파일을 올리면 메타데이터(채널 수, 길이, fs 등)만 읽습니다. 실제 데이터는 처리나 시각화에 필요할 때 불러옵니다.
- **Live 모드**: 블록 위에서 파라미터 숫자를 바로 고치면, 열려 있는 모든 viewer/scope 창이 자동으로 갱신됩니다.
- **자동 캐싱**: 결과를 "파라미터 + 앞단 전체 + 파일 수정시각"으로 기억해 둡니다. 파라미터 하나를 바꾸면 그 블록부터 뒤쪽만 다시 계산합니다. 값을 되돌리면 즉시 이전 결과가 나옵니다.
- **Viewer 블록**: 레거시 앱의 분석 탭을 블록으로 옮겼습니다.
  - Spike Viewer: threshold 선 드래그, 스파이크 표시, 전극 배치, 클러스터링
  - Spectral Viewer: PSD, 대역 파워, 스펙트로그램
  - Signal Viewer: 전체/개별 채널, 3D
  - 세 창은 채널 선택이 서로 연동되고, 출력 포트로 결과를 다음 블록에 넘길 수 있습니다.
- **Data Editor 블록**: 파일 이어붙이기(시간/채널), 채널·시간 나누기(순서 정리·이름 붙이기), 다운샘플링, artifact 제거(자동/수동).
- **Artifact 표시**: 나쁜 구간·나쁜 채널 정보가 데이터와 함께 흘러갑니다. 데이터를 자르지 않고, PSD·스파이크 검출·CAR 등 모든 블록이 알아서 제외합니다.
- **파일 형식 변환**: Save 블록에서 형식을 고르면 됩니다. NWB(권장), MATLAB, Kilosort용 binary, EDF, FIF, CSV로 저장하고, 주요 신경생리학 포맷은 대부분 읽을 수 있습니다.
- **재현성**: 파이프라인을 그룹으로 묶어 템플릿(`.nimspipe`)으로 저장하고, 워크스페이스를 연결된 파일과 함께 패키지(`.nimspkg`)로 묶어 전달할 수 있습니다.

## 설치

Python 3.10 이상이 필요합니다 (개발·테스트 환경은 Python 3.14).

```bash
pip install -e .                  # 필수 라이브러리 설치 (pyproject.toml)
pip install -e ".[isosplit,spatial3d]"   # 선택 기능까지
```

| 라이브러리 | 용도 | 테스트한 버전 |
|---|---|---|
| PySide6 | GUI (Qt) | 6.11.2 |
| pyqtgraph | 그래프, viewer/scope 창 | 0.14.0 |
| numpy, scipy | 신호 처리 (필터, Welch, 스펙트로그램 등) | 2.4.0, 1.16.3 |
| scikit-learn | 스파이크 클러스터링 (KMeans, GMM, Silhouette) | 1.8.0 |
| pynwb, h5py | NWB 읽기/쓰기 | 3.1.3, 3.15.1 |
| neo | Spike2, TDT, Open Ephys, Neuralynx, Plexon 등 읽기 | 0.14.5 |
| mne | EDF/BDF, BrainVision, FIF, EEGLAB, Blackrock NSx 읽기 | 1.11.0 |
| pandas | CSV 읽기 | 2.3.3 |

선택 설치:

| 라이브러리 | 용도 |
|---|---|
| isosplit6 | 클러스터링 알고리즘 Isosplit |
| PyOpenGL, matplotlib | Signal Viewer의 3D (Spatial) 탭 |
| brpylib, tdt | Blackrock / TDT 전용 리더 (없으면 mne / neo로 읽음) |
| sonpy | Spike2 `.smrx` |

## 실행

```bash
python -m nims                   # 빈 워크스페이스
python -m nims 작업.nimsws        # 저장한 워크스페이스 열기
python -m nims.io.convert rec.rhs rec.nwb   # (스크립트용) GUI 없이 여러 파일 일괄 변환
```

## 사용법

### 1. 데이터 올리기

- 툴바 **Load data**(Ctrl+L)를 누르거나 탐색기에서 파일을 캔버스로 끌어다 놓습니다.
- 파란 **데이터 블록**이 생기고 채널 수, 길이, fs, 파일 크기가 표시됩니다. 더블클릭하면 헤더 전체를 볼 수 있습니다.
- 이 단계에서는 메타데이터만 읽기 때문에 큰 파일도 바로 올라갑니다.

### 2. 블록 연결하기

- 툴바의 **Processor ▾ / Editor ▾ / Viewer ▾**에서 블록을 고릅니다. 블록을 선택한 상태에서 고르면 그 뒤에 자동으로 연결됩니다.
- **포트 연결**: 오른쪽 출력 포트(▶)에서 다음 블록의 입력 포트(●)로 드래그합니다.
  - 빈 곳에 놓으면 연결할 수 있는 블록 목록이 뜹니다.
  - 타입이 맞지 않거나 순환이 생기는 연결은 막힙니다.
- **파라미터**: 블록 아래 입력칸에 바로 입력합니다. 오른쪽 클릭 → Parameters…로 창에서 편집할 수도 있습니다.
- **블록 크기**: 블록 오른쪽 위 버튼으로 바꿉니다.
  - **–** 최소화: 제목만 보입니다.
  - **□** 확대: 모든 파라미터와 상세 정보가 보입니다.
  - 켜진 버튼을 다시 누르면 보통 크기로 돌아옵니다.

### 3. 보면서 조정하기 (Live)

- **Viewer 블록**(모니터 모양)을 더블클릭하면 실시간 창이 열립니다. 창은 여러 개 동시에 띄울 수 있습니다.
- Run 섹션의 **Live**가 켜져 있으면(기본) 파라미터를 바꿀 때마다 모든 창이 갱신됩니다. 보던 채널, 확대 상태, 스크롤은 유지됩니다.
- 어떤 블록의 출력이든 **Scope**(툴바 Visualize 또는 우클릭)로 볼 수 있습니다.
- 긴 녹음에서 파라미터를 맞출 때는 앞단에 **Time divider**로 짧은 구간만 떼어서 쓰면 반응이 빠릅니다.

### 4. 결과 저장하기

- **RAM** 블록(초록): 결과를 메모리에 보관합니다.
- **Save** 블록(주황): 파일로 저장하며, 형식을 고를 수 있습니다(NWB 권장). 형식 변환도 이 블록으로 합니다. 예: `데이터 블록 → Save(NWB)`, 처리 결과를 바꾸려면 중간에 블록을 끼웁니다.
- Live는 미리보기만 합니다. RAM/Save에 실제로 기록하는 것은 **Run all**(F5), **Run sel.**(Shift+F5), **Step**(F10)입니다.
- 이미 결과를 가진 RAM/Save 블록은 앞단이 바뀌지 않았으면 다시 계산하지 않습니다. 워크스페이스를 다시 열어도 마찬가지입니다.

### 5. 재사용·공유

| 기능 | 방법 | 파일 |
|---|---|---|
| 워크스페이스 저장 | Save (Ctrl+S). 그래프, 파라미터, 파일 경로만 저장 (데이터는 저장 안 함) | `.nimsws` |
| 파이프라인 템플릿 | 블록 선택 → Group (Ctrl+G) → Save pipe. 다른 데이터에 Load pipe로 같은 처리를 재현 | `.nimspipe` |
| 패키지 | Pack: 워크스페이스와 연결된 모든 파일(동반 파일 포함)을 하나로 묶음. Unpack: 풀어서 열기 | `.nimspkg` |

### 단축키

| 키 | 동작 | 키 | 동작 |
|---|---|---|---|
| Ctrl+N / O / S | 새로 / 열기 / 저장 | F5 / Shift+F5 / F10 | 전체 실행 / 선택 실행 / 한 단계 |
| Ctrl+Shift+S | 다른 이름으로 저장 | Ctrl+G / Ctrl+Shift+G | 그룹 / 그룹 해제 |
| Ctrl+L | 데이터 불러오기 | Alt+↑ | 그룹 밖으로 |
| Ctrl+D | 블록 복제 | Ctrl+0 | 전체 보기 |
| Delete | 선택 삭제 | 휠 / 가운데 버튼·Space+드래그 | 확대·축소 / 이동 |

채널을 쌓아 보여주는 창(Signal Viewer, Traces, 수동 artifact)에서 `+` / `−` 키로 채널 간격을 조절합니다. 한 번 누를 때마다 움직이는 양은 다음과 같습니다.

| 현재 간격 | 한 번에 |
|---|---|
| 100 µV 미만 | 10 µV |
| 500 µV 미만 | 50 µV |
| 1000 µV 미만 | 100 µV |
| 5000 µV 미만 | 500 µV |
| 그 이상 | 1000 µV |

## 블록 목록

| 분류 | 블록 | 설명 |
|---|---|---|
| Filter | Highpass, Lowpass, Notch | 레거시와 같은 Butterworth / IIR notch. 기본은 causal(`lfilter`), zero-phase 옵션 있음 |
| Filter | Bandpass | SOS 방식, zero-phase 기본 |
| Filter | Smooth | Median / Gaussian / Savitzky-Golay |
| Filter | Re-reference | CAR(평균) / CMR(중앙값). 나쁜 채널은 기준 계산에서 자동 제외 |
| Basic | Select | 채널·시간 구간 선택 |
| Data Editor | Stitch (time) | 같은 채널의 파일을 시간순으로 이어붙이기. 연결할수록 입력 포트가 늘어나고 포트 순서대로 병합 |
| Data Editor | Stitch (channels) | 채널 이어붙이기. 길이가 다르면 자르기 / 0 채우기 / 오류 중 선택 |
| Data Editor | Channel divider | `1-8; 9-16`처럼 그룹마다 출력. 연결 안 한 출력은 버려짐. 순서 변경, 이름 붙이기, 번호 다시 매기기 |
| Data Editor | Time divider | `0-10; 10-20; 30-end`, 등분, 고정 길이로 나누기 |
| Data Editor | Downsample | Polyphase / Decimate(IIR, zero-phase) / N개마다 선택 |
| Data Editor | Artifact rejection (auto) | 진폭(µV 또는 k×MAD), 급격한 점프, flat line 검출. 구간 또는 나쁜 채널로 표시 |
| Data Editor | Artifact rejection (manual) | 스크롤하며 Shift+드래그로 구간 표시, 채널 라벨 클릭으로 나쁜 채널 표시 |
| Viewer | Spike Viewer | 레거시 스파이크 분석 탭. threshold 선 드래그, 스파이크 박스, 8x4 전극 배치, PCA 클러스터링과 품질 지표. 출력: spikes, clusters |
| Viewer | Spectral Viewer | 레거시 주파수 분석 탭. PSD, 대역 파워(Delta~High Gamma), 스펙트로그램. 출력: psd, spectrogram |
| Viewer | Signal Viewer | 레거시 All/Idv Channels, Spatial 탭. 채널 클릭 선택·연동, 스파이크 겹쳐 보기 |

## 지원 파일 형식

| 구분 | 형식 |
|---|---|
| 읽기 | Intan RHS, Blackrock NSx, Spike2 SMR, TDT, CSV, NWB, MATLAB `.mat`, binary `.dat`(+`.json` / Kilosort `params.py`), NIMS `.npz` |
| 읽기 (mne) | EDF / BDF / GDF, BrainVision, FIF, EEGLAB, Neuroscan |
| 읽기 (neo) | Open Ephys, Neuralynx, Plexon, Axon ABF, Intan RHD, SpikeGLX 등 |
| 쓰기 | **NWB (권장)**, NIMS `.npz`, MATLAB `.mat`, binary `.dat`, EDF+, MNE FIF, CSV |

NWB로 저장하면 다음이 표준 형식 그대로 들어갑니다. 전극 정보, 나쁜 구간(`invalid_times`), 나쁜 채널, 스파이크/클러스터(units table).

## 개발자용

### 폴더 구조 (블록·기능 하나당 파일 하나)

```
nims/
  core/          파라미터 스키마, 블록 등록(@processor / @viewer / @reader), 채널 선택, 경고
  data/          데이터 타입 (signal, epoched, spectrum, spectrogram, spikes, clusters, probe, annotations)
  analysis/      알고리즘 (spectral: psd, spectrogram, band_power / spike: detect, threshold, cluster, pca, quality)
  processing/    처리 블록 (basic/, filter/, editor/)
  viewers/       viewer 블록 정의 (spike_viewer, spectral_viewer, signal_viewer, artifact_manual)
  io/            readers/ (형식별 리더), writers/ (형식별 라이터), convert.py
  graph/         그래프 모델, 실행 엔진, 캐시, live 세션, 그룹, 워크스페이스/템플릿/패키지 저장
  gui/           main_window/ (툴바 섹션별), canvas/ (블록 모양별), viewers/ (viewer 창), scopes/, dialogs/, widgets/
tests/           영역별 테스트 (레거시와 결과가 같은지 확인하는 test_processing.py 포함)
legacy/          이전 단일 파일 앱 (참고용)
```

### 새 블록 추가

맞는 폴더에 파일 하나를 만들면 됩니다. 팔레트, 블록 위 입력칸, 파라미터 창, 포트 타입 검사는 선언에서 자동으로 만들어집니다.

```python
# nims/processing/filter/gain.py
from dataclasses import dataclass
from nims.core import SignalData, param, processor

@dataclass
class GainParams:
    k: float = param(2.0, label="Gain", help="곱할 값")

@processor("Gain", inputs={"in": SignalData}, outputs={"out": SignalData}, params=GainParams, category="Filter")
def gain(p: GainParams, **inputs) -> SignalData:
    """신호에 k를 곱합니다."""
    x = inputs["in"]
    return x.derive(x.data * p.k, {"op": "Gain", "k": p.k})   # derive: artifact 표시·이력 유지
```

- **포트 문법**
  - `"in*"`: 연결할수록 늘어나는 입력
  - `"name?"`: 연결하지 않아도 되는 입력
  - `outputs_fn=lambda p: {...}`: 파라미터에 따라 바뀌는 출력
- **경고와 오류**
  - `nims.core.warnings.warn("...")`: 멈추지 않고 블록에 경고 표시
  - 처리할 수 없으면 `ValueError`를 발생시킵니다.
- **보기 전용 파라미터**: `param(..., view=True)`는 캐시 판단에서 제외됩니다. 컬러맵처럼 표시만 바꾸는 설정에 씁니다.
- **다른 확장**
  - Viewer 블록: `nims/viewers/`에 `@viewer`, `nims/gui/viewers/`에 `ViewerWindow` 하위 클래스(`@register_window`)
  - 리더 / 라이터: `nims/io/readers/`(`@reader(..., probe=...)`), `nims/io/writers/`(`@writer`)
  - Scope: `nims/gui/scopes/`(`@register_scope`)
- **외부 플러그인**: 환경변수 `NIMS_PLUGIN_PATH`에 폴더를 지정하면 그 안의 `.py` 파일도 불러옵니다.

### 테스트

```bash
python tests/run_tests.py                 # 전체 (pytest 없이 실행)
python tests/run_tests.py test_formats    # 파일 이름으로 골라서
python -m pytest tests                    # pytest가 있으면
```

## 레거시

이전 단일 파일 앱(`UItest.py`)과 보조 스크립트는 [legacy/](legacy/)에 있습니다. 모든 분석 알고리즘은 `nims/`로 옮겨졌고, 결과가 같은지는 테스트로 확인합니다.
