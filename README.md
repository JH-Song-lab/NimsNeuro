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
- **Data Editor 블록**: 파일 이어붙이기(시간/채널), 채널·시간 나누기(출력 여러 개, 채널 순서·이름 정하기, A−B·A+B·평균 같은 가상 채널, 출력마다 시간 범위 지정), 다운샘플링, artifact 제거(자동/수동). Channel editor와 Time divider는 블록의 **Edit…** 버튼(또는 더블클릭)으로 여는 편집 창에서 고르기만 하면 됩니다. 문법을 외울 필요가 없습니다.
- **이벤트·에포크**: Events 블록(직접 입력 / 주기 / 트리거 채널 threshold / CSV 파일 / 녹음 파일에 저장된 이벤트)으로 이벤트를 만들고, Epochs 블록으로 이벤트 전후 구간을 잘라 Epoch average로 평균(ERP)을 냅니다. PSTH, 커서로 재는 Measure, 조건 비교, 에폭 시간-주파수(ERSP/ITC)도 있습니다.
- **전처리**: 자극 artifact 제거, 나쁜 채널 보간, 전원 잡음(고조파) 제거, 포락선, Hilbert, ICA, Whitening.
- **결과 표와 통계**: 측정 결과는 표(Table)로 나오고 Save 블록에서 CSV / Excel로 저장합니다. **Statistics ▾** 메뉴의 블록으로 그룹 비교(t-test, ANOVA 등), 상관, 기술통계를 하고 그림으로 봅니다.
- **Custom**: 수식 블록(코드 없이 `x - chmean(x)` 같은 계산)과 고급 사용자용 Python 블록.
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
| pandas | CSV 읽기, 결과 표 | 2.3.3 |
| openpyxl | 결과 표 Excel(.xlsx) 저장 | 3.1.5 |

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

- 툴바의 **Processor ▾ / Editor ▾ / Statistics ▾ / Viewer ▾**에서 블록을 고릅니다. 블록을 선택한 상태에서 고르면 그 뒤에 자동으로 연결됩니다.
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

### 편집 도구

- **실행 취소 / 다시 실행**: 블록 추가·삭제·복제, 연결, 이동, 이름 변경, 파라미터 변경, 그룹/그룹 해제, 메모를 모두 되돌릴 수 있습니다(툴바 Edit ▸ Undo / Redo). 되돌려도 불러온 데이터와 RAM 결과는 메모리에 그대로 남고, 열려 있는 뷰어 창도 계속 동작합니다. 같은 칸을 연달아 입력한 것은 한 단계로 묶입니다.
- **메모(스티커 노트)**: 툴바 Blocks ▸ Note 또는 캔버스 빈 곳 우클릭 ▸ Add note. 더블클릭해서 글을 쓰고(Esc 또는 다른 곳 클릭으로 끝), 오른쪽 아래 모서리를 끌어 크기를 바꿉니다. 우클릭 ▸ Color로 색을 바꿉니다. 메모는 파이프라인에 영향을 주지 않으며 워크스페이스·파이프라인 템플릿과 함께 저장됩니다.
- **블록 메모**: 블록 우클릭 ▸ Memo…로 짧은 설명을 붙이면 블록 왼쪽 위에 작은 표시가 생기고, 마우스를 올리면 내용이 보입니다.
- **그림 내보내기**: 모든 뷰어·스코프 창 위쪽의 **Export figure…** 버튼(또는 그래프 우클릭 ▸ Export figure…)으로 그래프 하나를 PNG(1×/2×/4× 해상도) 또는 SVG(벡터, 논문용)로, 창 전체를 PNG로 저장합니다. 기본은 흰 배경입니다.

### 4. 결과 저장하기

- **RAM** 블록(초록): 결과를 메모리에 보관합니다.
- **Save** 블록(주황): 파일로 저장하며, 형식을 고를 수 있습니다(NWB 권장). 형식 변환도 이 블록으로 합니다. 예: `데이터 블록 → Save(NWB)`, 처리 결과를 바꾸려면 중간에 블록을 끼웁니다.
- Live는 미리보기만 합니다. RAM/Save에 실제로 기록하는 것은 **Run all**(F5), **Run sel.**(Shift+F5), **Step**(F10)입니다.
- 이미 결과를 가진 RAM/Save 블록은 앞단이 바뀌지 않았으면 다시 계산하지 않습니다. 워크스페이스를 다시 열어도 마찬가지입니다.

### 5. 여러 파일 한 번에 처리하기 (For each file)

- 파일 하나로 파이프라인을 만든 뒤 처리할 블록(데이터 블록 포함)을 선택하고 툴바 Pipeline ▸ **For each**(Ctrl+E) 또는 우클릭 ▸ **Wrap in For each file**를 누릅니다. 블록들이 청록색 C자 틀 안으로 들어가고, 데이터 블록은 **Current file**(현재 파일)이 되며, 같은 폴더의 같은 확장자 파일 전체(예: `D:/rec/*.rhs`)가 처리 대상이 됩니다. 아무것도 선택하지 않고 누르면 빈 틀이 생깁니다.
- 틀 위쪽 막대: 파일 목록 버튼(폴더 고르기 / 파일 고르기 / 패턴 직접 입력, `**`는 하위 폴더까지), 파일 수, **preview**(편집하는 동안 보여 줄 파일), **cores**(동시에 처리할 파일 수, auto = CPU 코어 수 − 1), **▶ Run / ■ Stop**. 녹음 파일을 틀 위로 끌어다 놓아도 파일 목록이 됩니다.
- 틀 안의 블록은 보통 블록과 똑같이 편집합니다. 편집하는 동안에는 preview 파일로 계산되므로 Viewer, Scope, 블록 위 입력칸, Live가 그대로 동작합니다. 블록을 틀 안으로 끌어 놓으면 틀에 들어가고, 밖으로 끌어내면 빠집니다(틀 경계를 넘는 연결은 지워집니다).
- **Run**을 누르면 파일마다 틀 안의 처리를 여러 코어에서 동시에 실행합니다. 아래 막대에 진행 상황(`12/40 done ████░░ 1 failed`)이 보이고, 실패한 파일이 있어도 나머지는 계속 처리합니다. 실행 중에도 화면은 멈추지 않습니다. Run all도 틀을 실행합니다.
- **결과 표**: 표(Measure, PSTH, Statistics 블록 등)를 틀 안의 **Loop output**(⇥ table)에 연결하면 모든 파일의 표가 `file` 열이 붙은 하나의 표로 합쳐져 틀 오른쪽 포트로 나옵니다. 틀 밖의 Statistics 블록이나 Save(CSV / Excel)로 연결하세요. 틀 안 블록에서 틀 밖 블록으로 선을 그으면 Loop output이 자동으로 생깁니다. 틀 밖으로는 표만 나갈 수 있습니다. 아직 실행하지 않았으면 preview 파일의 표만 나옵니다.
- **status** 포트: 파일별 처리 결과 표(file, status, error, seconds, path). 틀 우클릭 ▸ File status…로도 볼 수 있습니다.
- **파일마다 저장**: 틀 안 Save 블록의 파일 이름에 `{name}`(확장자 뺀 파일 이름), `{folder}`(녹음 파일 폴더), `{index}`(1, 2, 3 …)를 씁니다. 예: `{name}_filt.nwb`는 녹음 파일 옆에 `rec01_filt.nwb`, `rec02_filt.nwb` …로 저장됩니다. `{name}`이 없으면 모든 파일이 같은 파일을 덮어쓰므로 실행 전에 막힙니다.
- 틀 우클릭 ▸ **Remove frame**: 틀만 없애고 블록은 남깁니다(Current file은 preview 파일의 데이터 블록이 됨). 틀은 워크스페이스와 파이프라인 템플릿(틀 선택 → Save pipe)에 함께 저장되고, 만들기, 블록 넣고 빼기, 파일 목록, 코어 수 변경은 실행 취소할 수 있습니다.

### 6. 재사용·공유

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
| Ctrl+Z | 실행 취소 | Ctrl+Y / Ctrl+Shift+Z | 다시 실행 |
| Ctrl+E | For each file 틀 (선택한 블록 감싸기) | | |
| Alt+↑ / Alt+↓ (Channel editor 목록) | 선택한 채널 위/아래로 | F2 (Channel editor 목록) | 채널 이름 편집 |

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
| Data Editor | Channel editor | 편집 창에서 출력(out1, out2 …)을 만들고, 출력마다 넣을 채널을 왼쪽 목록에서 골라 추가. 출력 안 채널 순서는 왼쪽 ≡ 손잡이를 잡고 드래그(여러 개 선택해 함께 이동 가능) 또는 ▲▼ / Alt+↑↓, 이름은 더블클릭으로 변경. 가상 채널: A·B 채널과 A−B / A+B를 골라 추가, 선택한 채널 평균. 남은 채널을 모은 출력, 번호 1..n 다시 매기기 옵션. 연결 안 한 출력은 버려짐 |
| Data Editor | Time divider | 편집 창에서 출력마다 시작·끝 시간(초)을 숫자칸에 입력하거나, 신호 그림 위 구간 막대를 드래그. '끝까지' 체크, 균등 분할 버튼. 등분 / 고정 길이 모드도 있음. 출력 하나 = 구간 하나 (구간을 이어붙이려면 뒤에 Stitch (time)) |
| Events | Events | 이벤트 만들기: 직접 입력(시간·라벨 표에 + 추가), 주기(interval), threshold(트리거/TTL 채널을 목록에서 선택, rising/falling), CSV/TXT 파일(찾아보기…), 녹음 파일에 저장된 이벤트. 고른 소스에 필요한 설정만 보임. 입력 신호는 선택 |
| Events | Epochs | 이벤트 전후(before/after) 구간을 잘라 Epoched 데이터로. 이벤트 라벨은 목록에서 체크, baseline 보정, artifact 겹치는 epoch 제외. 이벤트가 없으면 고정 길이 창 |
| Events | Epoch average | epoch 평균/중앙값 → 신호(시간 0 = 이벤트). 기존 viewer/scope로 바로 볼 수 있음 |
| Events | Events (From recording) | 파일에 저장된 이벤트(EDF/FIF 주석, NWB trials, Intan DIN·stim)를 불러옴, 녹음에 있는 라벨 목록에서 체크로 골라내기 |
| Events | PSTH | 이벤트 전후 스파이크 래스터 + 히스토그램(채널/클러스터별), 결과 표(bin별 count, Hz). 유닛·이벤트 라벨은 실제 입력에 있는 목록에서 체크(선택 없음 = 전체) |
| Events | Measure | 시간 창 안의 피크 진폭·잠복기, 평균, 면적, RMS를 채널×에폭(또는 라벨 평균)별 표로. 창에서 커서를 끌어 범위 지정 |
| Events | Condition difference | 라벨 A 에폭 평균 − 라벨 B 에폭 평균 (조건 비교). A/B 라벨은 에포크에 있는 라벨 목록에서 체크(여러 개 묶기 가능) |
| Events | Epoch time-frequency | Morlet 웨이블릿으로 에폭의 ERSP(기준선 대비 %, dB)와 ITC 계산 |
| Preprocess | Stim artifact removal | 자극 펄스(이벤트) 앞뒤 구간을 선형 보간 / 부드러운 3차 곡선 / 주변 평균 / 0으로 바꿈. 이벤트 입력이 없으면 녹음에 저장된 이벤트를 쓰고, 겹치는 구간은 하나로 합침 |
| Preprocess | Bad channel interpolation | bad 채널을 이웃 good 채널 평균으로 바꿈. 프로브 배치가 맞으면 배치상 이웃, 아니면 채널 번호 ±1. bad 표시는 지우거나 남김 |
| Preprocess | Line noise removal | 50/60 Hz 전원 잡음과 고조파 제거. 구간별 사인파 회귀(CleanLine 방식, 주파수 흔들림 추적) 또는 영위상 노치 필터 묶음 |
| Preprocess | Envelope | 진폭 포락선(EMG 등): 정류 \|x\|, 이동 창 RMS, 정류 후 저역 통과 |
| Preprocess | Hilbert (amplitude & phase) | (선택) 대역 통과 후 Hilbert 변환으로 순간 진폭과 위상(라디안)을 두 출력으로 |
| Preprocess | ICA artifact removal | FastICA로 성분을 나누고, 편집 창의 IC1..ICn 목록(성분 미리보기, 기준 채널과의 상관 r)을 보며 제거할 성분을 체크. 기준 채널(EOG 등, 드롭다운)과 상관 높은 성분은 자동 제거. 성분 신호도 출력, 깨끗한 구간·good 채널로만 학습 |
| Preprocess | Whitening | 깨끗한 구간으로 계산한 ZCA 백색화(Kilosort 방식) |
| Statistics | Descriptive summary | 그룹별 n, 평균, SD, SEM, 중앙값, 최소, 최대. 편집 창에서 값 열·그룹 열을 체크로 선택 |
| Statistics | Compare two groups | Welch / Student t-test, Mann-Whitney U, paired t-test, Wilcoxon. Cohen's d와 "p = 0.012 < 0.05 → significant …" 같은 쉬운 결론 열 |
| Statistics | Compare 3+ groups | 일원분산분석(ANOVA) / Kruskal-Wallis + 사후검정(Tukey HSD 또는 Bonferroni). 출력 out(전체 검정), posthoc(쌍별 비교) |
| Statistics | Correlation | 두 열의 Pearson / Spearman 상관(r, p, 강도, 결론). 그룹별 계산 가능 |
| Statistics | Filter rows | 열·조건(=, ≠, >, ≥, <, ≤, contains, 비어 있음)·값을 목록에서 골라 행 남기기/빼기 |
| Statistics | Select columns | 남길 열 체크, ▲▼로 순서 변경, 새 이름 입력 |
| Custom | Expression | 신호에 수식 적용: `x * 2`, `abs(x)`, `x - chmean(x)`(공통 평균), `x - ch1`, 두 신호면 `x - y`. 함수 버튼, 미리보기. 허용된 이름·함수만 계산 |
| Custom | Python | 고급 사용자용 코드 창(`x`, `inputs`, np, pd, scipy). 배열을 돌려주면 신호, dict/list면 표. 오류는 줄 번호와 함께 표시. 앱 안에서 그대로 실행되므로 믿을 수 있는 코드만 |
| Data Editor | Downsample | Polyphase / Decimate(IIR, zero-phase) / N개마다 선택 |
| Data Editor | Artifact rejection (auto) | 진폭(µV 또는 k×MAD), 급격한 점프, flat line 검출. 구간 또는 나쁜 채널로 표시 |
| Data Editor | Artifact rejection (manual) | 스크롤하며 Shift+드래그로 구간 표시, 채널 라벨 클릭으로 나쁜 채널 표시 |
| Pipeline | For each file | 틀 안의 블록을 파일마다 한 번씩, 여러 코어에서 동시에 실행. 파일 목록(폴더 패턴 / 파일 선택), preview 파일, 코어 수, Run/Stop, 진행 막대. 출력: Loop output마다 모든 파일을 합친 표(`file` 열 추가), status(파일별 결과·오류·시간). 틀 안 Save는 `{name}` `{folder}` `{index}` 이름 규칙으로 파일마다 저장 |
| Viewer | Spike Viewer | 레거시 스파이크 분석 탭. threshold 선 드래그, 스파이크 박스, 8x4 전극 배치, PCA 클러스터링과 품질 지표. 출력: spikes, clusters |
| Viewer | Spectral Viewer | 레거시 주파수 분석 탭. PSD, 대역 파워(Delta~High Gamma), 스펙트로그램. 출력: psd, spectrogram |
| Viewer | Signal Viewer | 레거시 All/Idv Channels, Spatial 탭. 채널 클릭 선택·연동, 스파이크 겹쳐 보기 |
| Scope | Table / Group plot / PSTH / Epochs / Epoch time-frequency / Event raster | 표 보기(정렬), 막대·상자 그림, 래스터+PSTH, 에폭 겹쳐 보기(라벨 비교), ERSP/ITC 그림, 이벤트 시점 |

## 지원 파일 형식

| 구분 | 형식 |
|---|---|
| 읽기 | Intan RHS, Blackrock NSx, Spike2 SMR, TDT, CSV, NWB, MATLAB `.mat`, binary `.dat`(+`.json` / Kilosort `params.py`), NIMS `.npz` |
| 읽기 (mne) | EDF / BDF / GDF, BrainVision, FIF, EEGLAB, Neuroscan |
| 읽기 (neo) | Open Ephys, Neuralynx, Plexon, Axon ABF, Intan RHD, SpikeGLX 등 |
| 쓰기 | **NWB (권장)**, NIMS `.npz`, MATLAB `.mat`, binary `.dat`, EDF+, MNE FIF, CSV, Intan RHS `.rhs`, 결과 표는 CSV / Excel `.xlsx` |

Intan RHS 파일의 디지털 입력 상승 에지(`DIN1` …)와 채널별 자극 펄스 시작(`stim ch5` …)은 이벤트로 읽혀 Events 블록의 "From recording"에서 쓸 수 있고, RHS로 저장하면 원본 헤더(필터 설정, 노트, 채널 이름·임피던스)와 이 이벤트들이 다시 기록됩니다. NWB / FIF / EDF / MATLAB / Binary .dat / CSV / NIMS .npz로 저장해도 기록 이벤트가 각 형식의 표준 방식(NWB AnnotationSeries, FIF·EDF 주석 등)으로 함께 저장되어, 다시 불러오면 그대로 복원됩니다. 단, EDF에는 t0가 없어 이벤트 시각이 파일 시작 기준으로 바뀌고 빈 라벨은 "event"로 저장되며, CSV는 이벤트를 `<이름>.events.csv` 파일에 따로 저장합니다.

NWB로 저장하면 다음이 표준 형식 그대로 들어갑니다. 전극 정보, 나쁜 구간(`invalid_times`), 나쁜 채널, 스파이크/클러스터(units table).

## 개발자용

### 폴더 구조 (블록·기능 하나당 파일 하나)

```
nims/
  core/          파라미터 스키마, 블록 등록(@processor / @viewer / @reader), 채널 선택·가상 채널 식(channel_expr), 경고
  data/          데이터 타입 (signal, epoched, events, table, psth, epoch_tfr, spectrum, spectrogram, spikes, clusters, probe, annotations)
  analysis/      알고리즘 (spectral: psd, spectrogram, band_power / spike: detect, threshold, cluster, pca, quality)
  processing/    처리 블록 (basic/, filter/, editor/, events/, preprocess/, statistics/, custom/)
  viewers/       viewer 블록 정의 (spike_viewer, spectral_viewer, signal_viewer, artifact_manual)
  io/            readers/ (형식별 리더), writers/ (형식별 라이터), convert.py
  graph/         그래프 모델, 실행 엔진, 캐시, live 세션, 그룹, For-each 틀(foreach.py 편집, foreach_run.py 작업 프로세스 병렬 실행), Undo 기록(history.py), 메모, 워크스페이스/템플릿/패키지 저장
  gui/           main_window/ (툴바 섹션별), canvas/ (블록 모양별), viewers/ (viewer 창), scopes/, dialogs/, widgets/
tests/           영역별 테스트 (레거시와 결과가 같은지 확인하는 test_processing.py 포함)
legacy/          이전 단일 파일 앱 (참고용)
```

### 파라미터 UI 선언 (문법 입력 없이)

- `param(..., hidden=True)`: 블록 위·대화상자에 안 보이고 편집 창에서만 편집.
- `param(..., show=lambda p: p.source == "Manual")`: 조건부 표시(파라미터·연결된 포트 기준). 블록 위, 대화상자, 편집 창 모두 적용.
- `param(..., pick=Pick(...))`: 입력 데이터에서 고르는 값(드롭다운, 체크 목록, 파일, 시간 표, 자동/숫자). 저장 형식은 그대로 텍스트. 블록에 `window="Settings form"`을 주면 편집 창이 자동으로 만들어짐 (`nims/processing/_pickers.py`, `nims/gui/widgets/pick_widgets.py`).
- `@processor(..., window=..., describe=...)`: 전용 편집 창과 블록 위 요약 줄 + Edit… 버튼.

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
