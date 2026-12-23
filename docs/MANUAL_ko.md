# NIMS Neuro 2.0

DGIST NIMS 신경 신호 분석 도구입니다. 녹음 파일을 **블록 다이어그램**(Simulink 방식) 위에 올려놓고, 블록을 선으로 이어 처리 파이프라인을 만들고, 결과를 실시간 창으로 보면서 파라미터를 조정합니다.

## 주요 기능

- **워크스페이스 = 블록 다이어그램**: 데이터 파일, 처리 블록, 결과 블록을 캔버스에 놓고 포트를 드래그해 연결합니다. 여러 파일과 파이프라인을 한 화면에서 다룹니다.
- **지연 로드**: 파일을 올리면 메타데이터(채널 수, 길이, fs 등)만 읽습니다. 실제 데이터는 처리나 시각화에 필요할 때 불러옵니다.
- **Live 모드**: 블록 위에서 파라미터 숫자를 바로 고치면, 열려 있는 모든 창(블록 창, View 창)이 자동으로 갱신됩니다.
- **자동 캐싱**: 결과를 "파라미터 + 앞단 전체 + 파일 수정시각"으로 기억해 둡니다. 파라미터 하나를 바꾸면 그 블록부터 뒤쪽만 다시 계산합니다. 값을 되돌리면 즉시 이전 결과가 나옵니다.
- **Viewer 블록**: 레거시 앱의 분석 탭을 블록으로 옮겼습니다.
  - 스파이크 정렬 3단계: Spike Detection(채널별 threshold 선 드래그) → Spike Clustering(클러스터 평균 ± SEM, 클러스터별 파형, PCA) → Spike Curation(라벨, 합치기·나누기, 개별 스파이크 편집)
  - Spectral analysis: PSD, 대역 파워(표 출력), 스펙트로그램
  - Signal view: 전체/개별 채널, 3D
  - 세 창은 채널 선택이 서로 연동되고, 출력 포트로 결과를 다음 블록에 넘길 수 있습니다.
- **Data Editor 블록**: 파일 이어붙이기(시간/채널), 채널·시간 나누기(출력 여러 개, 채널 순서·이름 정하기, A−B·A+B·평균 같은 가상 채널, 출력마다 시간 범위 지정), 다운샘플링, artifact 표시(손으로 그리기 + 자동 검출을 한 블록에서). Channel editor와 Time editor는 블록의 **Edit…** 버튼(또는 더블클릭)으로 여는 편집 창에서 고르기만 하면 됩니다. 문법을 외울 필요가 없습니다.
- **이벤트·에포크**: Events 블록(직접 입력 / 주기 / 트리거 채널 threshold / CSV 파일 / 녹음 파일에 저장된 이벤트)으로 이벤트를 만들고, Epochs 블록으로 이벤트 전후 구간을 잘라 Epoch average로 평균(ERP)을 냅니다. PSTH, 커서로 재는 Measure, 조건 비교, 에폭 시간-주파수(ERSP/ITC)도 있습니다.
- **전처리**: 자극 artifact 제거, 나쁜 채널 보간, 포락선, Hilbert, ICA, Whitening. (전원 잡음 제거는 Filter 분류)
- **결과 표와 통계**: 측정 결과는 표(Table)로 나오고 Save 블록에서 CSV / Excel로 저장합니다. **Statistics ▾** 메뉴의 블록으로 그룹 비교(t-test, ANOVA 등), 상관, 기술통계를 하고 그림으로 봅니다.
- **Custom**: 수식 블록(코드 없이 `x - chmean(x)` 같은 계산)과 고급 사용자용 Python 블록.
- **Artifact 표시**: 나쁜 구간·나쁜 채널 정보가 데이터와 함께 흘러갑니다. 데이터를 자르지 않고, PSD·스파이크 검출·CAR 등 모든 블록이 알아서 제외합니다.
- **파일 형식 변환**: Save 블록에서 형식을 고르면 됩니다. NWB(권장), MATLAB, Kilosort용 binary, EDF, FIF, CSV로 저장하고, 주요 신경생리학 포맷은 대부분 읽을 수 있습니다.
- **재현성**: 파이프라인을 그룹으로 묶어 템플릿(`.nimspipe`)으로 저장하고, 워크스페이스를 연결된 파일과 함께 패키지(`.nimspkg`)로 묶어 전달할 수 있습니다.

## 설치

**새 PC에 설치하기**: Windows 11이면 스마트 앱 컨트롤을 끈 뒤, USB(또는 복사해 둔 `NimsNeuro` 폴더)의 `install_nims.bat`을 더블클릭합니다. USB에서 실행하면 설치할 폴더를 묻고 복사해 설치하며, conda가 없으면 Miniforge까지 설치합니다. 그다음 `run_nims.bat`으로 실행합니다. 순서, 업데이트, 문제 해결은 [docs/SETUP.md](SETUP.md)에 있습니다.

직접 설치할 때:

Python 3.10 이상이 필요합니다 (개발·테스트 환경은 Python 3.14).

```bash
pip install -e .                  # 필수 라이브러리 설치 (pyproject.toml)
pip install -e ".[isosplit,spatial3d,iclabel,fast]"   # 선택 기능까지
```

| 라이브러리 | 용도 | 테스트한 버전 |
|---|---|---|
| PySide6 | GUI (Qt) | 6.11.2 |
| pyqtgraph | 그래프, 블록 창과 View 창 | 0.14.0 |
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
| numba (`.[fast]`) | 클러스터 품질 지표 Silhouette를 수십 배 빠르게 계산(값은 같음). 없으면 scikit-learn으로 계산 |
| PyOpenGL, matplotlib | Signal view의 3D (Spatial) 탭 |
| brpylib, tdt | Blackrock / TDT 전용 리더 (없으면 mne / neo로 읽음) |
| sonpy | Spike2 `.smrx` |
| mne-icalabel, onnxruntime (`.[iclabel]`) | ICA 성분 자동 분류(ICLabel) |

## 실행

```bash
python -m nims                   # 빈 워크스페이스
python -m nims 작업.nimsws        # 저장한 워크스페이스 열기 (프로젝트 폴더를 줘도 됨)
python -m nims.framework.io.convert rec.rhs rec.nwb   # (스크립트용) GUI 없이 여러 파일 일괄 변환
```

Windows에서는 프로젝트 폴더의 **run_nims.bat**을 더블클릭해도 됩니다(conda 환경 `nimsneuro`를 찾아 켜고 실행, `.nimsws` 파일이나 프로젝트 폴더를 끌어다 놓으면 그 워크스페이스로 열림). 환경 이름이 다르면 파일 위쪽의 `ENV_NAME`을 바꾸세요.

## 사용법

### 1. 데이터 올리기

- 툴바 **Load data**(Ctrl+L)를 누르거나 탐색기에서 파일을 캔버스로 끌어다 놓습니다.
- 파란 **데이터 블록**이 생기고 채널 수, 길이, fs, 파일 크기가 표시됩니다. 더블클릭하면 헤더 전체를 볼 수 있습니다.
- **읽기 형식 바꾸기(Read as)**: 한 파일을 여러 방식으로 읽을 수 있으면(예: CSV를 신호로 / 표로) 데이터 블록 더블클릭 창 위쪽이나 우클릭 ▸ **Read as**에서 고릅니다. CSV는 처음엔 지금처럼 신호(열 = 채널)로 열리므로, Save 블록으로 저장한 결과 표를 다시 불러올 때는 **CSV as a table**을 고르세요(Load data 창의 파일 형식에서 미리 골라도 됩니다). 바꾼 형식을 받을 수 없는 블록으로 가던 선은 지워지고 로그에 남습니다. 실행 취소할 수 있습니다.
- 이 단계에서는 메타데이터만 읽기 때문에 큰 파일도 바로 올라갑니다.

### 2. 블록 연결하기

- 툴바의 **Processor ▾ / Editor ▾ / Statistics ▾ / Viewer ▾**에서 블록을 고릅니다. 블록을 선택한 상태에서 고르면 그 뒤에 자동으로 연결됩니다. **Processor**에는 분석·처리 블록이 모두 분류별로(Filter, Preprocess, Events, Spike, Spectral, Connectivity, Complexity, Custom …) 있고, **Editor**에는 데이터 구조(채널·시간·샘플링 속도)를 바꾸는 블록, **Viewer**에는 데이터를 보여 주기만 하는 view 블록이 있습니다.
- **포트 연결**: 오른쪽 출력 포트(▶)에서 다음 블록의 입력 포트(●)로 드래그합니다.
- **캔버스 다루기**: 빈 곳을 왼쪽 버튼으로 드래그하면 화면이 움직이고(가운데 버튼·Space+드래그도 됨), 빈 곳 클릭은 선택 해제,
  **Shift / Ctrl + 드래그**는 사각형으로 여러 블록 선택(Ctrl은 기존 선택에 추가)입니다.
  **오른쪽 버튼으로 드래그**하면 사각형 안의 블록을 고르고 바로 그 블록들의 메뉴(Run selected / Stop / Clear from memory …)가 뜹니다.
  - **복사 / 잘라내기 / 붙여넣기 (Ctrl+C / X / V)**: 고른 블록을 파라미터째, 고른 블록끼리의 연결선까지 복사해 마우스 위치에 붙여 넣습니다
    (고르지 않은 블록과의 연결은 빠짐). 다른 워크스페이스·다른 NIMS 창에도 붙여 넣을 수 있고, For-each 틀 안에 놓으면 틀에 들어갑니다.
    **Ctrl+D**는 복사+붙여넣기를 한 번에(조금 아래 오른쪽에). 파라미터 칸이나 메모를 입력하는 중에는 이 키들이 글자에 작동합니다.
  - **정렬** (툴바 Edit ▸ Arrange, 또는 여러 블록 우클릭 → Arrange): 가로 정렬(Ctrl+Shift+H, 가장 왼쪽 블록 높이에 맞춰 연결선이
    곧게), 세로 정렬(Ctrl+Shift+V), 같은 간격으로 가로/세로 배치, **Tidy up**(Ctrl+Shift+L, 고른 블록을 파이프라인 순서대로
    왼쪽→오른쪽 열로 정리; 아무것도 안 고르면 전체).
  - **격자 붙기** (툴바 View ▸ Snap, 기본 켜짐): 마우스로 끄는 블록의 몸통 가운데가 격자점에 붙어서 포트가 같은 줄에 서고 연결선이
    곧게 됩니다. 함께 고른 블록은 같은 만큼만 움직여 정렬해 둔 모양이 유지됩니다. **Alt**를 누른 채 끌면 자유롭게 놓습니다.
  - **미니맵** (툴바 View ▸ Map, 기본 켜짐): 캔버스 오른쪽 아래에 전체 파이프라인이 작게 보이고 파란 상자가 지금 보는 곳입니다.
    누르거나 끌면 그곳으로 이동, 휠로 확대·축소.
  - 방향키로 고른 블록을 5씩(Shift: 20씩) 이동, **F**로 고른 블록에 맞춰 확대, 블록 우클릭 → **Select ▸ Upstream / Downstream /
    Whole chain**으로 이어진 블록을 한꺼번에 선택(복사·그룹·정렬 전에 편함).
  - 빈 곳에 놓으면 연결할 수 있는 블록 목록이 뜹니다.
  - 타입이 맞지 않거나 순환이 생기는 연결은 막힙니다.
- **데이터 유형 색**: 선과 포트는 흐르는 데이터 유형의 색입니다(연속 신호 파랑, 에폭 청록, 이벤트 주황, 스파이크 빨강, 클러스터 진분홍, 스펙트럼 초록, 표 갈색, 무엇이든 회색 등). 연결된 포트는 채워지고, 빈 포트는 테두리만 보입니다. Python 블록처럼 "무엇이든" 내보내는 블록은 한 번 실행하면 실제 유형의 색이 됩니다.
  - 선에 마우스를 올리면 유형 이름이, **선을 더블클릭**하면 유형·연결(어느 블록의 어느 포트 → 어디)·설명이 뜹니다.
- **파라미터**: 블록 아래 입력칸에 바로 입력합니다. 오른쪽 클릭 → Parameters…로 창에서 편집할 수도 있습니다.
- **블록 크기**: 블록 오른쪽 위 버튼으로 바꿉니다.
  - **–** 최소화: 제목만 보입니다.
  - **□** 확대: 모든 파라미터와 상세 정보가 보입니다.
  - 켜진 버튼을 다시 누르면 보통 크기로 돌아옵니다.

### 3. 보면서 조정하기 (Live)

- 창이 있는 블록(Spike Detection, Spectral analysis, PSTH, Artifact rejection, view 블록 …)을 더블클릭하면 실시간 창이 열립니다. 창은 여러 개 동시에 띄울 수 있습니다. 캔버스에서 블록 모양으로 구분됩니다: 보기만 하는 view 블록은 **모니터**(화면에 보여 주는 내용의 그림), 창에서 데이터를 그림으로 보여 주는 연산 블록은 **하늘색 삼각형 안에 그래프**, Editor 블록(채널·시간·샘플링 속도를 바꿈)은 **보라색 삼각형 안에 가위**, 나머지 연산 블록은 노란 삼각형. 결과를 봐야 하는 분석(PSTH, Firing Rate, ISI, Correlogram, STA, Coherence, Cross-correlation)은 창 왼쪽에 설정, 오른쪽에 그림이 있어 설정을 바꾸면 그림이 바로 바뀝니다.
- Run 섹션의 **Live**가 켜져 있으면(기본) 파라미터를 바꿀 때마다 모든 창이 갱신됩니다. 보던 채널, 확대 상태, 스크롤은 유지됩니다.
- 창 위쪽의 **Link channel**(기본 켜짐)이 켜진 창끼리는 선택 채널이 같이 바뀝니다. 가로축이 시간인 창(Signal view, 스펙트로그램, Spike Detection, Artifact rejection, Event view, Time editor …)에는 **Link time**(기본 꺼짐)이 있습니다. 이걸 켠 창끼리는 확대·이동·스크롤을 같이 해서 같은 시간 구간을 봅니다. 녹음 시간 축 창은 녹음 시간 축 창끼리, 에폭 창(Epochs view, Time-frequency view, PSTH, 에폭의 Measure)은 "이벤트로부터의 시간" 축끼리 따라갑니다. 나중에 켠 창은 이미 켜진 창이 보던 구간으로 옮겨 갑니다. 그 구간에 데이터가 없는 창(예: Time editor로 잘라 낸 짧은 구간)은 데이터 끝에서 멈추거나 빈 구간을 보여 줍니다.
- 숫자 칸은 **Enter를 누르거나 다른 칸으로 옮길 때** 반영됩니다(−50을 치는 도중의 −5로 계산하지 않음). 화살표·휠로 바꾸면 바로 반영됩니다.
- 창이 계산 중이면 창 위쪽에 **움직이는 파란 막대**가 나옵니다. 앞단(필터 등)이 긴 녹음 전체를 다시 계산하는 동안에도 창은 반응합니다.
- 무거운 파이프라인을 조정할 때는 **Live**를 끄고, 파라미터를 다 고친 뒤 창의 **Refresh**(또는 Run)를 누르면 중간값으로 계산하지 않습니다.
- 어떤 블록의 출력이든 **우클릭 → View ▸**(또는 블록을 선택하고 툴바 Visualize ▸ **View**)에서 그 데이터를 보여 줄 수 있는 view 블록을 고르면, 캔버스에 블록을 놓지 않고 창만 열립니다. 이 창은 데이터를 따라 실시간으로 갱신되지만 워크스페이스에 저장되지 않고 보기만 합니다(편집하려면 블록을 캔버스에 놓습니다). 연결선을 우클릭해도 그 선으로 흐르는 데이터를 볼 수 있습니다.
- **업데이트 확인**: 켤 때 새 버전이 있는지 뒤에서 확인하고, 있으면 창 아래쪽에 **New version available** 버튼이 나옵니다(GitHub로 받은 폴더만). 지금 확인하거나 켤 때 확인을 끄려면 툴바 **Help ▸ Updates**(툴바가 좁으면 오른쪽 끝 `>>` 안)를 씁니다. 업데이트 방법은 [SETUP.md](SETUP.md) 5번에 있습니다.
- **예제**: 툴바 **Help ▸ Examples**(툴바가 좁으면 오른쪽 끝 `>>` 안) 또는 캔버스 빈 곳 우클릭 ▸ **Examples**에서 엽니다. 예제는 잠겨 있어서 열면 **이름 없는 복사본**으로 열리고, 고친 것을 남기려면 Save as…로 내 프로젝트에 저장합니다.
  - 예제 만들기: 워크스페이스를 만든 뒤 Workspace ▸ Save ▾ ▸ **Save as example…**. 저장소의 `examples\` 폴더에 잠긴 예제로 저장되고, 쓰는 녹음 파일도 그 안(`data\`)으로 복사되어 다른 PC에서도 열립니다. 이 폴더는 배포 폴더, USB 설치, git 업데이트에 모두 함께 갑니다.
  - 예제 고치기: 예제를 열어 고친 뒤 같은 이름으로 Save as example…(바꿀지 묻습니다). 녹음 파일은 저장소를 무겁게 하니 짧은 것이나 Signal generator를 쓰세요.
- 녹음 파일 없이 블록을 시험해 보려면 **Processor ▸ Custom ▸ Signal generator**를 놓고 원하는 블록에 연결합니다. 블록을 더블클릭하면 함수 발생기처럼 **+ Add signal**로 신호(사인·사각·램프·펄스·DC 파형, 잡음, 전원 잡음, 스파이크, 이벤트, artifact)를 추가하고, 신호마다 넣을 채널을 체크합니다. 실제 녹음 같은 데이터가 필요하면 **+ Add signal ▸ Realistic recording ▸** 에서 프리셋(설치류 피질+해마 각성↔수면 / 피질 / 해마 CA1 / 말초신경(토끼 다리))을 고르면 해당 신호 묶음과 채널 수·샘플링·probe 설정이 한 번에 들어갑니다. 아래 미리보기는 고른 신호 하나만 보여 주고, 전체 출력은 우클릭 → View ▸ Signal view로 봅니다.
- 긴 녹음에서 파라미터를 맞출 때는 앞단에 **Time editor**로 짧은 구간만 떼어서 쓰면 반응이 빠릅니다.

### 편집 도구

- **그룹 안팎으로 다니기**: 그룹 블록을 더블클릭하면 안으로 들어갑니다. 나올 때는 캔버스 왼쪽 위의 파란 **← Leave group** 버튼을 누릅니다(Alt+↑도 같음). 그룹 안의 그룹에서는 한 단계씩 나옵니다.
- **실행 취소 / 다시 실행**: 블록 추가·삭제·복제, 연결, 이동, 이름 변경, 파라미터 변경, 그룹/그룹 해제, 메모를 모두 되돌릴 수 있습니다(툴바 Edit ▸ Undo / Redo). 되돌려도 불러온 데이터와 RAM 결과는 메모리에 그대로 남고, 열려 있는 뷰어 창도 계속 동작합니다. 같은 칸을 연달아 입력한 것은 한 단계로 묶입니다.
- **자동 저장**: 저장하지 않은 변경이 있으면 30초마다 복구용 사본을 따로 저장합니다. 원래 `.nimsws` 파일은 건드리지 않으며, 사본은 `%LOCALAPPDATA%\NIMS Neuro\autosave`에 둡니다. 저장하거나 정상적으로 닫으면 사본은 지워집니다. 프로그램이 비정상 종료되면 다음 실행 때 **Recover**(복구) / **Discard**(버리기) / **Ask next time**(다음에 묻기) 중에서 고릅니다. 복구한 워크스페이스는 저장 전 상태(*)로 열리고, Save하면 원래 파일에 저장됩니다.
- **메모(스티커 노트)**: 툴바 Blocks ▸ Note 또는 캔버스 빈 곳 우클릭 ▸ Add note. 더블클릭해서 글을 쓰고(Esc 또는 다른 곳 클릭으로 끝), 오른쪽 아래 모서리를 끌어 크기를 바꿉니다. 우클릭 ▸ Color로 색을 바꿉니다. 메모는 파이프라인에 영향을 주지 않으며 워크스페이스·파이프라인 템플릿과 함께 저장됩니다.
- **블록 메모**: 블록 우클릭 ▸ Memo…로 짧은 설명을 붙이면 블록 왼쪽 위에 작은 표시가 생기고, 마우스를 올리면 내용이 보입니다.
- **그림 내보내기**: 뷰어·스코프 창 위쪽의 **Export figure…** 버튼(또는 그래프 우클릭 ▸ Export figure…). 버튼·표 같은 창 부분은 나가지 않고 **그래프만** 저장합니다.
  - **간단 저장**: 그래프를 고르고 이름만 넣으면 프로젝트 `figures/`(범주를 고르면 `figures/범주/`)에 화면에 보이는 그대로 PNG(1×/2×/4×) 또는 SVG로 저장합니다. 같은 이름이 있으면 빨간 글씨로 알려 주고 `이름 (2)`로 저장합니다.
  - **Pro 편집기**(간단 저장 창의 **Pro editor…** 또는 그래프 우클릭 ▸ Figure editor (Pro)…): 그림을 캡처하지 않고 그래프의 **데이터로 다시 그립니다**(matplotlib). 크기(mm, 저널 1단 85 / 1.5단 114 / 2단 174 mm, 슬라이드), 해상도(150–1200 dpi), 형식(PNG / TIFF / SVG / PDF), 글꼴·크기, 제목·축 이름, x·y 범위, 축 대신 scale bar, 선 굵기, 선마다 색(또는 모두 검정)·숨기기, artifact 구간·threshold 선·spike 박스 표시 여부, spectrogram 색 지도와 color bar를 바꿉니다. 오른쪽 미리보기가 바로 바뀌고, 저장해도 창이 열려 있어 여러 버전을 저장할 수 있습니다. **Use as my default style**은 크기·글꼴·색 설정을 다음 그림의 기본으로 기억합니다. 긴 기록은 출력 해상도에 맞춰 최대·최소를 남기고 줄이므로 SVG / PDF도 가볍습니다. SVG의 글자는 편집할 수 있는 글자로, PDF는 TrueType 글꼴로 저장됩니다.

### 4. 결과 저장하기

- **RAM** 블록(초록): 결과를 메모리에 보관합니다.
  - **Keep on disk**(RAM 블록 설정): 메모리에 다 들어가지 않는 결과를 프로젝트 폴더의 `cache` 폴더(저장 전에는 임시 폴더)에
    써 두고 거기서 읽습니다. 메모리를 거의 쓰지 않습니다. 앞단이 바뀌면 다시 쓰고, 결과가 바뀌거나 Clear / 블록 삭제 /
    앱 종료 때 지웁니다(남길 결과는 Save 블록으로). 네트워크 드라이브나 OneDrive 같은 동기화 폴더는 피하세요.
- **큰 녹음 파일**(NWB, raw binary): 메모리에 넉넉히 들어가지 않으면 신호를 파일에 둔 채 엽니다(데이터 블록에
  "in the file"). Channel editor / Time editor / Downsample은 필요한 부분만 읽고, Signal view는 보이는 구간 주변만 읽습니다
  (뒤에서 전체 개요를 천천히 만들어, 다 되면 어디로 가도 거친 그림이 바로 보입니다). Re-reference·Frequency filter(IIR)·
  Whitening·FastICA는 계산을 미뤄 두었다가 필요한 구간만 계산하고(결과는 전체를 메모리에서 계산한 것과 같음), Spike Detection은
  메모리에 들어가는 만큼 채널을 묶어 처리하며, Save(NWB, Binary .dat)는 구간씩 씁니다. Run을 누르면 시작하기 전에 메모리·디스크가
  충분한지 블록마다 확인하고, 모자라면 시작하지 않고 어느 블록이 왜 안 되는지 한꺼번에 알려 줍니다.
  - **`|▶` 디스크 입력**: Frequency filter·Whitening·FastICA·Spike Detection처럼 입력을 여러 번 읽는 블록의 입력 포트 왼쪽 위에
    있습니다. 누르면(파란색) 앞에서 계산이 미뤄진 입력을 디스크에 한 번 써 두고 그 사본을 읽어, 앞 블록을 여러 번 계산하지 않습니다.
    입력이 그대로면 사본을 다시 쓰지 않고, 입력이 바뀌거나 끄거나 블록을 지우거나 앱을 닫으면 지웁니다.
- **Save** 블록(주황): 파일로 저장하며, 형식을 고를 수 있습니다(NWB 권장). 형식 변환도 이 블록으로 합니다. 예: `데이터 블록 → Save(NWB)`, 처리 결과를 바꾸려면 중간에 블록을 끼웁니다.
- Live는 미리보기만 합니다. RAM/Save에 실제로 기록하는 것은 **Run all**(F5), **Run sel.**(Shift+F5), **Step**(F10)입니다.
- 이미 결과를 가진 RAM/Save 블록은 앞단이 바뀌지 않았으면 다시 계산하지 않습니다. 워크스페이스를 다시 열어도 마찬가지입니다(RAM 결과는 파일이 아니라서 다시 열면 비어 있습니다).
- **중간 저장점**: 결과를 가진 RAM/Save 블록 뒤의 블록은 그 결과에서 시작하므로, 앞부분은 불러오지도 실행하지도 않습니다. 앞단을 바꾸면 RAM/Save 블록은 "오래됨"으로 표시되지만 뒤 블록은 계속 예전 결과를 씁니다. 그 블록 자체를 실행하거나 **Run all**을 누르면 새로 계산하고, 뒤 블록도 다시 계산합니다.
- **입력 없는 Save 블록**: 저장된 파일이 있으면 입력 연결을 끊어도 그 파일을 그대로 내보냅니다. 원본 데이터 없이 저장 파일부터 분석을 이어 갈 수 있습니다.
- **고른 블록 실행·중단·비우기**: 블록 하나를 우클릭하거나 여러 블록을 고르고 우클릭하면(오른쪽 버튼 드래그로 고르면 바로) 세 항목이 있습니다.
  - **Run / Run selected**: 고른 블록을 계산합니다. 처리 블록만 골라도 계산해서 결과를 캐시에 둡니다.
  - **Stop**: 고른 블록을 계산하는 중이면 멈춥니다(Run이면 Run을, 열린 창 때문에 계산 중이면 그 창의 계산을). 블록 **안에서도** 멈춥니다. 멈춘 창에는 Refresh 버튼이 나옵니다.
  - **Clear from memory (1.2 GB)**: 고른 블록이 메모리에 들고 있는 것(처리 블록의 캐시 결과, RAM 결과, 데이터 블록에 불러온 샘플)을 비웁니다. 괄호 안이 비울 양입니다. 다시 필요해지면 파일을 다시 읽거나 다시 계산합니다.
- **메모리 보기**: 창 아래 상태 표시줄에 `Memory 3.2 GB · held 2.8 GB`(디스크에 둔 RAM 결과가 있으면 `· disk 12 GB`도)가 보입니다. 앞은 앱 전체가 쓰는 메모리(계산 중에 잠깐 쓰는 것 포함), 뒤는 블록들이 들고 있는 메모리(캐시 결과 + RAM/Save 결과 + 불러온 데이터, 같은 것을 두 블록이 들고 있으면 한 번만 셈)입니다. 누르면 창이 열립니다.
  - **Computing now**: 지금 계산 중인 것(Run과 그 블록의 진행률, 계산 중이거나 기다리는 창). 줄마다 **Stop**.
  - **Held in memory**: 블록마다 무엇을(캐시 결과 / RAM·Save 결과 / 불러온 데이터 / For-each 결과) 얼마나 들고 있는지 큰 것부터. 줄마다 **Clear**. **Earlier results**는 지금 어느 블록도 쓰지 않는 예전 설정의 결과(예: 전에 해 본 threshold)입니다.
  - 아래쪽 **Clear all cache**와 **Settings**(캐시 크기, 작업 프로세스 수).
- **진행률**: 오래 걸리는 블록은 계산하는 동안 블록 위에 "running…", 블록 아래에 진행 막대와 42%가 보이고, 그 값을 기다리는 창 머리 막대도 같이 채워집니다. Live에서 계산 도중 파라미터를 다시 바꾸면 이전 계산은 멈추고 새 값으로 바로 다시 시작합니다.
- **메모리 정리**: Run이 끝나면, 결과를 가진 RAM/Save 블록 앞단계는 메모리에서 내려놓습니다. 데이터 블록의 샘플과 중간 블록의 계산 결과가 대상이고, 로그에 얼마나 비웠는지 나옵니다. 다시 필요해지면 파일을 다시 읽거나 다시 계산합니다. 그 블록이 다른 곳(완료되지 않은 블록, 아무 데도 연결 안 된 블록, 그룹)에도 쓰이면 그대로 둡니다. 파일 없이 스크립트로 넣은 데이터도 지우지 않습니다.

### 5. 여러 파일 한 번에 처리하기 (For each file)

- 파일 하나로 파이프라인을 만든 뒤 처리할 블록(데이터 블록 포함)을 선택하고 툴바 Pipeline ▸ **For each**(Ctrl+E) 또는 우클릭 ▸ **Wrap in For each file**를 누릅니다. 블록들이 청록색 C자 틀 안으로 들어가고, 데이터 블록은 **Current file**(현재 파일)이 되며, 같은 폴더의 같은 확장자 파일 전체(예: `D:/rec/*.rhs`)가 처리 대상이 됩니다. 아무것도 선택하지 않고 누르면 빈 틀이 생깁니다.
- 틀 위쪽 막대: 파일 목록 버튼(폴더 고르기 / 파일 고르기 / **Use loaded files**: 캔버스에 이미 불러온 데이터 블록의 파일 중에서 체크해 고르기 / 패턴 직접 입력, `**`는 하위 폴더까지), 파일 수, **preview**(편집하는 동안 보여 줄 파일), **cores**(동시에 처리할 파일 수, auto = CPU 코어 수 − 1), **▶ Run / ■ Stop**. 녹음 파일을 틀 위로 끌어다 놓아도 파일 목록이 됩니다.
- 틀 안의 블록은 보통 블록과 똑같이 편집합니다. 편집하는 동안에는 preview 파일로 계산되므로 블록 창, View 창, 블록 위 입력칸, Live가 그대로 동작합니다. 블록을 틀 안으로 끌어 놓으면 틀에 들어가고, 밖으로 끌어내면 빠집니다(틀 경계를 넘는 연결은 지워집니다).
- **Run**을 누르면 파일마다 틀 안의 처리를 여러 코어에서 동시에 실행합니다. 아래 막대에 진행 상황(`12/40 done ████░░ 1 failed`)이 보이고, 실패한 파일이 있어도 나머지는 계속 처리합니다. 실행 중에도 화면은 멈추지 않습니다. Run all도 틀을 실행합니다.
- **결과 표**: 표(Measure, PSTH, Statistics 블록 등)를 틀 안의 **Loop output**(⇥ table)에 연결하면 모든 파일의 표가 `file` 열이 붙은 하나의 표로 합쳐져 틀 오른쪽 포트로 나옵니다. 틀 밖의 Statistics 블록이나 Save(CSV / Excel)로 연결하세요. 틀 안 블록에서 틀 밖 블록으로 선을 그으면 Loop output이 자동으로 생깁니다. 틀 밖으로는 표만 나갈 수 있습니다. 아직 실행하지 않았으면 preview 파일의 표만 나옵니다.
- **status** 포트: 파일별 처리 결과 표(file, status, error, seconds, saved = 그 파일에서 Save 블록이 쓴 파일들, path). 틀 우클릭 ▸ File status…로도 볼 수 있습니다.
- **파일마다 저장**: 틀 안의 Save 블록은 녹음 파일마다 따로 저장합니다. Save 창에서 **Each file**(녹음 파일 이름 뒤에 붙일 끝말, 예: `_filtered`)과 **Saved in**(프로젝트 results 폴더 / 각 녹음 파일 옆 / 다른 폴더)을 고르고, 필요하면 **A folder for each recording**(…/rec01/filtered.nwb)을 켭니다. 처음 두 파일이 어디에 저장되는지 바로 보입니다(`rec01 → …/results/rec01_filtered.nwb`). 저장할 블록 아무 출력에나 Save를 이어 붙이면 되므로 신호, 스파이크, 표 모두 파일마다 남길 수 있습니다. 틀 밖의 Save 블록을 틀 안으로 끌어 넣으면 이름 앞에 녹음 파일 이름이 자동으로 붙고(`filtered.nwb` → `rec01_filtered.nwb` …), 밖으로 빼면 다시 파일 하나가 됩니다. 같은 파일들을 쓰는 Save 블록이 둘이면 창에서 막힙니다. (`{name}`, `{folder}`, `{index}`를 직접 쓴 예전 이름도 그대로 동작하고 글자로 고칠 수 있습니다.)
- **파라미터 스윕**: 틀 머리의 **+ Sweep**(또는 틀 우클릭 ▸ Parameter sweep…)에서 틀 안의 블록 하나, 그 블록의 파라미터 하나(숫자 / 체크 / 목록), 값들을 고르면 Run 때 **파일 × 값**마다 한 번씩 실행합니다(예: 파일 3개 × 차단 주파수 100, 200, 300, 400 = 12번). 숫자는 값을 하나씩 넣거나 **from–to–step**으로 한 번에 넣고, 목록·체크는 돌릴 항목을 체크합니다.
  - 결과 표와 status 표에는 `file` 다음에 `<블록>: <파라미터>` 열(예: `Frequency filter: Low cut (Hz)`)이 붙습니다.
  - 틀 안의 Save 블록은 값마다 따로 저장합니다. 이름에 `{value}`가 없으면 끝에 `_값`이 붙습니다(`rec0_filt_100.npz`). Save 창의 예시에도 그렇게 보입니다.
  - 편집하는 동안(Live, 블록 창)은 블록에 지금 설정된 값으로 계산합니다. 스윕은 Run 때만 돕니다. 스윕하던 블록을 지우거나 틀 밖으로 옮기면 스윕이 없어지고 로그에 남습니다. 파라미터는 하나만 스윕합니다.
- 틀 우클릭 ▸ **Remove frame**: 틀만 없애고 블록은 남깁니다(Current file은 preview 파일의 데이터 블록이 됨). 틀은 워크스페이스와 파이프라인 템플릿(틀 선택 → Save pipe)에 함께 저장되고, 만들기, 블록 넣고 빼기, 파일 목록, 코어 수 변경은 실행 취소할 수 있습니다.

### 6. 재사용·공유

| 기능 | 방법 | 파일 |
|---|---|---|
| 워크스페이스 저장 | Save (Ctrl+S). 그래프, 파라미터, 파일 경로만 저장 (데이터는 저장 안 함). 프로젝트 폴더째로 만들어짐 (아래) | `.nimsws` |
| 파이프라인 템플릿 | 블록 선택 → Group (Ctrl+G) → Save pipe. 다른 데이터에 Load pipe로 같은 처리를 재현 | `.nimspipe` |
| 패키지 | Pack: 워크스페이스와 연결된 모든 파일(동반 파일 포함)을 하나로 묶음. Unpack: 풀어서 열기 | `.nimspkg` |

**프로젝트 폴더**: 처음 저장할 때(또는 Save as) 위치와 이름만 정하면 폴더째로 만들어집니다.

```
Rabbit_week2/
  Rabbit_week2.nimsws   워크스페이스
  results/              Save 블록 결과 (파일 이름만 입력하면 여기로)
  figures/              그림 (범주별 하위 폴더)
  channel_maps/         Channel map (probeinterface .json)
```

- 같은 이름이 이미 있으면 묻지 않고 `Rabbit_week2 (2)`처럼 번호를 붙입니다. 입력창이 빨갛게 되고 아래에 어떤 이름으로 저장되는지 나옵니다. Save 블록 파일 이름도 같습니다(다른 Save 블록이 쓰는 이름 포함).
- 열기(Ctrl+O)는 프로젝트 폴더를 고르고 Open을 누르거나(더블클릭하면 폴더 안으로 들어감) `.nimsws`를 고릅니다. 캔버스에 폴더를 끌어다 놓아도 열립니다.
- Save 블록의 **Other location…**으로 프로젝트 밖에 저장할 수도 있습니다. 아직 저장하지 않은 워크스페이스에서 Save 블록을 만들면, OK를 누를 때 먼저 프로젝트 폴더를 만듭니다.
- 원본 녹음 파일은 옮기지 않습니다. 다른 드라이브에 있어도 됩니다.
- 예전 방식으로 저장한 `.nimsws`도 그대로 열립니다. 그 파일이 있는 폴더를 프로젝트 폴더로 씁니다.

**Channel map (채널 맵, 전극 배치)**: 툴바 Visualize ▸ **Channel map**, 또는 채널 맵을 쓰는 화면(Spike Clustering 개요, Probe spike view, Signal view의 Spatial 3D 탭, Electrode map view, Spectrum map view)의 **Channel map ▸ Edit…**으로 엽니다.

- **종류(Kind)**: **Probe**(프로브 위 µm 격자)와 **Head / body**(머리·몸 위 mm, 3D: 두피 EEG) 중 고릅니다. 다른 종류를 고르면 그 종류의 새 맵으로 시작합니다. 격자로 그리는 화면(Spike Clustering 개요, Probe spike view, Spatial 3D, Bad channel interpolation)은 Probe 맵만 씁니다.
- **Head / body 맵의 대상(Subject)**: **Human / Monkey**는 X / Y / Z(mm, 머리 중심 기준: x는 오른쪽 귀, y는 코, z는 위)를 머리를 위에서 본 그림에 펼쳐 그립니다(귀 높이 아래의 전극은 원 밖). **Rat / Mouse**는 정위 좌표 ML / AP / DV(mm, bregma 기준)를 머리 윤곽(대략적인 그림) 위에 그대로 찍고 bregma·lambda(랫 −9.0, 마우스 −4.2 mm)를 표시합니다. **Other**는 **Picture…**로 올린 사진(실제 폭 mm 지정) 위에 X / Y를 직접 정합니다. 사진은 맵 `.json` 옆에 같은 이름으로 함께 저장됩니다. Rat / Mouse / Other는 그림에서 전극을 끌어 옮길 수 있습니다.
- **Head / body 맵**: 표에서 채널·이름·위치(mm)를 고치고, 오른쪽 그림에 전극이 보입니다. **Add electrode** / **Remove selected**, 오른쪽 목록에서 채널을 더블클릭하면 그 채널의 전극이 생깁니다. **Match channels by**: 채널 번호로 맞추거나, 전극 이름을 녹음의 채널 이름에 맞춥니다(대소문자, 앞의 "EEG ", 뒤의 -REF / -LE / -AR / -AVG는 무시). Open 목록에 MNE의 표준 몽타주(Standard 10-20 / 10-10 / 10-05, BioSemi 32 / 64 / 128, EasyCap M1, GSN HydroCel 129)가 있고 이름으로 맞춥니다. 녹음 파일에 두피 위치가 있으면 **From recording…**이 Head 맵을 만듭니다.
- **Grid 탭**: 행·열 수를 정하고, 오른쪽 채널 목록에서 채널을 칸으로 끌어다 놓습니다. 칸끼리 끌면 서로 바뀌고, 칸을 더블클릭하면 번호를 입력하고, Delete는 칸을 비웁니다. **Number every cell**은 행 순서 / 열 순서, 위 / 아래부터, 지그재그(snake)로 한 번에 번호를 매깁니다. 녹음에 없는 채널은 주황색, 아직 놓지 않은 채널은 목록에 빨간색으로 표시됩니다.
- **Coordinates (µm) 탭**: 채널마다 x, y(µm)를 표에서 고치거나, 오른쪽 그림에서 전극을 끌어 옮깁니다(Snap 간격에 맞춤). "Positions follow the grid"가 켜져 있으면 위치는 열 × 열 간격, 행 × 행 간격으로 정해지고, 손으로 옮기거나 실제 위치를 가져오면 꺼집니다.
- **저장**: 이 프로젝트의 `channel_maps/` 또는 **My library**(모든 프로젝트에서 보임)에 probeinterface `.json`으로 저장합니다. 같은 이름이 있으면 빨간 글씨로 알려 주고 `이름 (2)`로 저장합니다. Save는 연 파일에 덮어쓰고(이름을 바꾸면 파일도 바뀜), **Save as new**는 원래 파일을 그대로 둡니다. 창 안에서 Ctrl+Z / Ctrl+Y로 되돌립니다.
- **Import / Export**: probeinterface `.json`(SpikeInterface, Kilosort 4, Phy)과 Kilosort 채널맵 `.mat`을 읽고 씁니다. 격자 정보가 없는 파일은 위치에서 행·열을 만듭니다. EEG 몽타주 파일(.elc .sfp .loc / .locs / .eloc .csd .elp .hpts .bvef .tsv .csv .xyz)은 이름으로 맞추는 Head 맵으로 읽습니다. Head 맵은 `.json`(3D, mm)으로만 냅니다.
- 채널 맵 목록은 녹음 채널이 들어 있는 것만 보이고, 프로젝트 → 내 라이브러리 → 내장(NIMS 32ch 8x4) 순서입니다. 같은 이름이면 프로젝트 것이 우선이라, 내장 배치를 고쳐 저장하면 그 프로젝트에서는 고친 배치가 쓰입니다. 맞는 배치가 없으면 Auto(정사각형 격자)가 나오고, Edit…으로 이걸 출발점 삼아 실제 배치를 만들 수 있습니다.

### 7. 스파이크 정렬 (Spike Detection → Spike Clustering → Spike Curation)

세 블록을 차례로 연결합니다: 신호 → **Spike Detection** → `spikes` → **Spike Clustering** → `clusters` → **Spike Curation** → `clusters`(→ Save). 블록을 더블클릭하면 각 창이 열립니다.

**1. 검출 (Spike Detection)**

- 가운데에 **모든 채널** 또는 **고른 채널만**(Channels ▾, 하나만 고르면 크게) 쌓아 보여 줍니다. 채널 이름 옆에 스파이크 수와 발화율이 나옵니다.
- 채널마다 자기 threshold 선이 있고, **선을 드래그하면 그 채널이 자기 threshold를 갖습니다**(그 채널만 다시 검출).
- 왼쪽 패널 값은 기본적으로 **모든 채널 공통** threshold입니다. **Own threshold for this channel**을 체크하면 현재 채널만 따로 정합니다. **Use for all channels**는 현재 채널의 threshold를 모든 채널에 적용하고 채널별 설정을 지웁니다(Undo로 되돌림).
- **Unit**: `µV`(고정값) 또는 `MAD`(채널 노이즈 σ의 배수, σ = median(|x|) / 0.6745). MAD를 쓰면 −4.5σ 하나로 채널마다 자기 노이즈에 맞는 µV threshold가 정해집니다. **기본값이 MAD −4.5σ**라 처음 계산부터 채널마다 노이즈에 맞습니다.
- **Align on**(All channels 아래): Positive·Negative threshold를 둘 다 걸면 스파이크가 더 크게 꺾인 쪽에 찍혀서, 같은 모양이라도 골에 찍힌 것과 봉우리에 찍힌 것이 섞입니다. **Negative peak** / **Positive peak**를 고르면 찍힌 곳 ± 범위(기본 1 ms) 안에서 그 위상으로 옮겨 모든 스파이크를 한 피크에 맞춥니다. 평균, 클러스터링, 큐레이션이 모두 정렬된 파형을 씁니다(파형은 그 자리에서 다시 자르므로 잘린 부분이 없습니다). 같은 스파이크가 두 번 찍혀 같은 자리로 오면 하나로 셉니다.
- 오른쪽 **Waveforms** 탭은 현재 채널 파형 미리보기, **Channels** 탭은 채널별 threshold·출처(all channels / own / saved file)·노이즈·스파이크 수 표입니다. 여러 채널을 골라 threshold를 복사하거나 공통값으로 되돌립니다.

**2. 클러스터링 (Spike Clustering)**

- 탭 두 개: **Channel**(현재 채널의 클러스터별 파형 칸, PCA 산점도, 품질 표, 설정)과 **Probe map**(모든 채널의 클러스터별 평균(또는 중앙값) ± SEM을 probe 배치대로). Probe map에서 클릭하면 그 채널이 현재 채널이 되고, 더블클릭하면 Channel 탭으로 엽니다. 휠로 확대, 드래그로 이동(모든 칸이 같이 움직임), **Fit**으로 원래대로.
- **Run Clustering**: 모든 채널(기본) 또는 현재 채널. **Own settings for this channel**로 채널마다 다른 알고리즘·클러스터 수·PC 수. **Clear**는 현재 채널의 클러스터를 지웁니다(모든 채널 모드가 아닐 때).
- 클러스터 번호는 진폭(peak-to-peak)이 큰 순서입니다: 0번이 가장 큰 unit이라 채널끼리 색이 맞습니다.
- **Lines & colours…**(채널 줄 오른쪽): 클러스터 번호별 색(모든 채널에 같이 적용), 클러스터 안 된 스파이크 색, 파형 선 굵기·투명도(Auto = 선이 많을수록 얇고 투명), 평균선 굵기·색, 위 개요의 선 굵기와 ± SEM 띠 투명도, PCA 점 크기. 블록에 표시 설정으로 저장되고(다시 클러스터링하지 않음) undo 됩니다. Export figure도 보이는 그대로 저장합니다.
- **Silhouette**은 가장 오래 걸리는 지표라 보고 있는 채널만 그때 계산합니다. 저장할 파일에 모두 넣으려면 **Silhouette for all channels**를 켭니다.

**3. 큐레이션 (Spike Curation)**: 위 블록 표 참고. 라벨, 합치기·나누기, 개별 스파이크 삭제·이동, ISI·correlogram. 모든 수정은 Edits 탭에 남고 하나씩 되돌릴 수 있습니다. 빨강으로 표시하는 기준(ISI 위반 %, SNR, isolation, L-ratio)과 refractory 기간은 블록 설정에서 바꿉니다. 파형 위 **Lines** 줄: 뒤에 깔린 파형 선의 투명도·굵기 슬라이더(움직이는 동안 바로 다시 그림, Auto = 선이 많을수록 얇고 투명)와 그릴 선 수(unit당 300–5000개). 블록에 표시 설정으로 저장됩니다. 잘못된 지점에서 잡힌 스파이크(예: 반대쪽 위상)는 Detection으로 돌아가지 않고 고친 뒤 **Move to**에서 넣을 unit을 정하고 **Re-detect & move (R)**: 원래 자리에서 ± 범위(기본 1 ms) 안에서 그 unit 평균 파형과 가장 잘 맞는 곳을 다시 찾아 그 자리 파형을 다시 잘라 넣습니다. 다른 스파이크 위로 옮겨지면 같은 스파이크를 두 번 잡은 것이라 지웁니다. 이를 위해 블록의 signal 입력에 **Spike Detection이 받은 신호**(필터 뒤)를 연결합니다. **Pick all (Ctrl+A)**은 보이는 unit의 스파이크를 모두 고릅니다. **놓친 스파이크**(threshold를 못 넘어 안 잡힌 것): Raw trace 탭에서 ◀ ▶로 신호를 넘겨 보다가 **+ Add spike**를 켜고 그 스파이크를 클릭하면 **Move to** unit에 추가됩니다(클릭한 곳 ± 0.5 ms 안에서 그 unit 모양에 맞는 자리, 이미 잡힌 스파이크면 다시 넣지 않음). 이것도 signal 입력이 필요합니다.

**저장과 다시 열기**

- 저장: `spikes` 또는 `clusters` 출력을 **Save** 블록에 연결하고 Run합니다. NIMS `.npz`, NWB, MATLAB `.mat`은 채널별 threshold, 노이즈 σ, 클러스터 설정까지 보존합니다.
- 다시 열기: 저장한 spikes 파일은 Spike Detection의 **sorting** 포트에, clusters 파일은 Spike Clustering의 입력에 연결합니다. 저장할 때의 결과가 다시 계산 없이 **그대로** 나오고, 패널에는 "As saved"로 표시됩니다.
- 그 상태에서 어떤 채널을 고치면 그 채널만 다시 계산합니다(threshold를 바꾸려면 녹음을 `in`에 연결). **Revert to saved**는 파일 값으로 돌아갑니다. pre/post 구간이나 merge window를 바꾸면 모든 채널을 파일에 기록된 threshold로 다시 검출합니다.

**속도와 메모리**

- 채널별 검출은 여러 스레드로, 클러스터링은 여러 작업 프로세스로 동시에 계산합니다(스파이크가 충분히 많을 때만, 적으면 그냥 계산하는 편이 빠름). 예: 32채널 10분 녹음, 채널당 스파이크 30,000개를 전부 클러스터링하는 데 약 3초(Silhouette 포함 약 6초).
- 작업 프로세스는 클러스터링을 켜면 미리 띄워 두고, 5분 동안 쓰지 않으면 닫아서 메모리를 돌려줍니다. 하나당 약 120 MB입니다.
- 채널별로 기억해 두는 중간 결과는 작은 배열(스파이크 위치, 라벨, PCA 점수)뿐입니다. 큰 파형 배열은 블록 결과 캐시에만 있고, 캐시 용량 안에서 관리됩니다.
- 상태 표시줄의 **Memory … · held …** 글자를 누르면 나오는 창의 **Settings**에서 캐시 크기(1–32 GB, 이 컴퓨터 RAM의 3/4 이하)와 작업 프로세스 수(Automatic = 코어 수 − 1, 최대 8 / Off / 2 / 4 …)를 고를 수 있고, 다음 실행 때도 그대로 씁니다. 메모리가 빠듯하면 작업 프로세스 수를 줄이세요. 캐시가 크면 threshold를 이리저리 바꿔도 예전 결과가 바로 나오고, 가득 차면 가장 오래 안 쓴 결과부터 버립니다(필요하면 다시 계산). 휴지통 버튼(Clear cache)은 캐시를 비웁니다.

### 단축키

| 키 | 동작 | 키 | 동작 |
|---|---|---|---|
| Ctrl+N / O / S | 새로 / 열기 / 저장 | F5 / Shift+F5 / F10 | 전체 실행 / 선택 실행 / 한 단계 |
| Ctrl+Shift+S | 다른 이름으로 저장 | Ctrl+G / Ctrl+Shift+G | 그룹 / 그룹 해제 |
| Ctrl+L | 데이터 불러오기 | Alt+↑ | 그룹 밖으로 |
| Ctrl+C / X / V | 블록 복사 / 잘라내기 / 붙여넣기 (파라미터·연결 포함) | Ctrl+D | 블록 복제 |
| Ctrl+A | 모두 선택 | Ctrl+0 / F | 전체 보기 / 선택한 블록 보기 |
| Delete | 선택 삭제 | 휠 / 빈 곳 드래그(가운데 버튼·Space+드래그) | 확대·축소 / 이동 |
| Shift·Ctrl+드래그 | 사각형으로 선택 | 방향키 (Shift) | 고른 블록 5 (20)씩 이동 |
| 오른쪽 버튼 드래그 | 사각형으로 선택 + 메뉴 | | |
| Ctrl+Shift+H / V | 가로 / 세로 정렬 | Ctrl+Shift+L | Tidy up (파이프라인 순서로 정리) |
| Alt+드래그 | 격자에 붙지 않고 놓기 | | |
| Ctrl+Z | 실행 취소 | Ctrl+Y / Ctrl+Shift+Z | 다시 실행 |
| Ctrl+E | For each file 틀 (선택한 블록 감싸기) | | |
| Alt+↑ / Alt+↓ (Channel editor 목록) | 선택한 채널 위/아래로 | F2 (Channel editor 목록) | 채널 이름 편집 |

시간축이 있는 그림(Signal view, Spike Detection, Spectrogram view, Event view,
Spectral analysis, Artifact rejection)은 같은 방식으로 넘겨 봅니다. 키는 그림을 한 번 클릭한 뒤에 먹습니다.

| 입력 | 동작 |
|---|---|
| 휠 (터치패드 좌우 밀기) | 시간 앞뒤로 이동 (한 칸에 화면 폭의 1/10) |
| Ctrl+휠 | 마우스 위치를 중심으로 시간 확대·축소 |
| Shift+휠 | 채널을 쌓은 그림: 채널 위아래 이동 · 한 채널 그림: 진폭 확대·축소 |
| ← / → | 화면의 1/4만큼 이동 (Shift: 한 화면) |
| PgUp / PgDn, Home / End | 한 화면 이동, 처음 / 끝 |
| ↑ / ↓ | 채널을 쌓은 그림: 한 채널 위/아래 · 한 채널 보기: 이전/다음 채널 |
| 더블클릭 | Signal view(All Channels), Spike Detection: 그 채널만 크게(µV 축) ↔ 다시 더블클릭하면 원래 보기 |

채널을 쌓아 보여주는 창(Signal view, Spike Detection, Artifact rejection)에서 `+` / `−` 키로 채널 간격을 조절합니다. 한 번 누를 때마다 움직이는 양은 다음과 같습니다.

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
| Filter | Frequency filter | 대역 통과 / 고역 통과 / 저역 통과(Type) + 설계(Design): Butterworth(기본) / Bessel(링잉 최소, 스파이크 모양 유지) / Chebyshev I·II / Elliptic / FIR(창 함수, 탭 수 또는 전이 폭). 고른 설계에 필요한 설정만 보임. IIR은 SOS 방식. 기본은 zero-phase, 끄면 레거시 앱처럼 causal |
| Filter | Line noise removal | 50/60 Hz 전원 잡음과 고조파 제거. 구간별 사인파 회귀(CleanLine 방식, 주파수 흔들림 추적) 또는 노치 필터 묶음(영위상 / 레거시와 같은 causal) |
| Filter | Smooth | Median / Gaussian / Savitzky-Golay |
| Filter | Re-reference | CAR(평균) / CMR(중앙값). 나쁜 채널은 기준 계산에서 자동 제외 |
| Data Editor | Stitch (time) | 같은 채널의 파일을 시간순으로 이어붙이기. 연결할수록 입력 포트가 늘어나고 포트 순서대로 병합 |
| Data Editor | Stitch (channels) | 채널 이어붙이기. 길이가 다르면 자르기 / 0 채우기 / 오류 중 선택 |
| Data Editor | Channel editor | 편집 창에서 출력(out1, out2 …)을 만들고, 출력마다 넣을 채널을 왼쪽 목록에서 골라 추가. 출력 안 채널 순서는 왼쪽 ≡ 손잡이를 잡고 드래그(여러 개 선택해 함께 이동 가능) 또는 ▲▼ / Alt+↑↓, 이름은 더블클릭으로 변경. 가상 채널: A·B 채널과 A−B / A+B를 골라 추가, 선택한 채널 평균. 남은 채널을 모은 출력, 번호 1..n 다시 매기기 옵션. 연결 안 한 출력은 버려짐 |
| Data Editor | Time editor | 편집 창에서 출력마다 시작·끝 시간(초)을 숫자칸에 입력하거나, 신호 그림 위 구간 막대를 드래그. '끝까지' 체크, 균등 분할 버튼. 등분 / 고정 길이 모드도 있음. 출력 하나 = 구간 하나 (구간을 이어붙이려면 뒤에 Stitch (time)) |
| Events | Events | 이벤트 만들기: 직접 입력(시간·라벨 표에 + 추가), 주기(interval), threshold(트리거/TTL 채널을 목록에서 선택, rising/falling), CSV/TXT 파일(찾아보기…), 녹음 파일에 저장된 이벤트. 고른 소스에 필요한 설정만 보임. 입력 신호는 선택 |
| Events | Epochs | 이벤트 전후(before/after) 구간을 잘라 Epoched 데이터로. 이벤트 라벨은 목록에서 체크, baseline 보정, artifact 겹치는 epoch 제외. 이벤트가 없으면 고정 길이 창 |
| Events | Epoch average | epoch 평균/중앙값 → 신호(시간 0 = 이벤트). Signal view 등으로 바로 볼 수 있음 |
| Events | Events (From recording) | 파일에 저장된 이벤트(EDF/FIF 주석, NWB trials, Intan DIN·stim)를 불러옴, 녹음에 있는 라벨 목록에서 체크로 골라내기 |
| Events | Attach events | 연속 신호에 Events를 넣어 신호와 함께 다니게 함(샘플은 그대로). Add: 녹음의 이벤트에 더하기(이미 있는 이벤트는 한 번만), Replace: 녹음의 이벤트를 연결한 이벤트로 바꾸기. 신호 범위에 맞춰 자르고, 신호에 없는 채널의 이벤트는 뺌(알림). 행동 기록 CSV(Events ▸ File)를 녹음에 붙인 뒤 Time editor·Stitch를 거쳐도 이벤트가 따라감 |
| Events | PSTH | 이벤트 전후 스파이크를 유닛(채널/클러스터)별로 세어 표 하나로 출력: bin별(count, Hz) 또는 유닛별 요약(trial 수, 기준 발화율, 반응 발화율, 최고 발화율과 그 지연 ms). 블록을 더블클릭하면 설정 옆에 래스터 + 히스토그램(유닛·라벨 선택)이 설정을 바꿀 때마다 바로 그려집니다. 유닛·이벤트 라벨은 실제 입력에 있는 목록에서 체크(선택 없음 = 전체) |
| Events | Measure | 시간 창 안의 피크 진폭·잠복기, 평균, 면적, RMS를 채널×에폭(또는 라벨 평균)별 표로. 창에서 커서를 끌어 범위 지정 |
| Events | Condition difference | 라벨 A 에폭 평균 − 라벨 B 에폭 평균 (조건 비교). A/B 라벨은 에포크에 있는 라벨 목록에서 체크(여러 개 묶기 가능) |
| Events | Epoch time-frequency | 에폭의 ERSP(기준선 대비 %, dB)와 ITC. 방법: Morlet 웨이블릿(기본, 주기 수 고정 또는 주파수에 따라 증가) / STFT / Multitaper |
| Events | Oscillation events | 대역 진폭이 평소보다 크게 오르는 구간 찾기(ripple 150–250 Hz, spindle 11–16 Hz, beta burst 등): 대역 통과 → Hilbert 포락선(가우시안 평활) → 평균 위 SD로 표준화, `Detect at` SD를 넘는 곳을 `Edges at`까지 넓힘, 가까우면 합치고 너무 짧거나 길면 버림. 채널마다 또는 선택 채널 평균 포락선 하나로. 이벤트 시간은 피크 / 시작. 창: 포락선·두 기준선·이벤트 색칠, 고른 이벤트 확대(원 신호 + 대역 신호). 출력: events(라벨, 길이 포함 → Epochs·PSTH), table(이벤트별 시작·피크·끝·길이·피크 SD·진폭·cycle 수·주파수 또는 채널별 요약) |
| Preprocess | Stim artifact removal | 자극 펄스(이벤트) 앞뒤 구간을 선형 보간 / 부드러운 3차 곡선 / 주변 평균 / 0으로 바꿈. 이벤트 입력이 없으면 녹음에 저장된 이벤트를 쓰고, 겹치는 구간은 하나로 합침 |
| Preprocess | Saturation blanking | 신호가 포화된 구간(앰프·ADC 한계)을 찾아 바꿈: 정한 µV 이상, 또는 채널 자신의 최댓값 근처에서 같은 값이 몇 샘플 이상 이어지는 곳(평평한 클리핑만, 깨끗한 파형 꼭대기는 그대로). 방향(양쪽 / 양 / 음), 앞뒤로 넓힘(ms), 선형·cubic 보간 / 주변 평균 / 0. 포화된 채널만 또는 모든 채널을 같은 시간에. 원하면 bad interval로도 표시 |
| Preprocess | Bad channel interpolation | bad 채널을 이웃 good 채널 평균으로 바꿈. 프로브 배치가 맞으면 배치상 이웃, 아니면 채널 번호 ±1. bad 표시는 지우거나 남김 |
| Preprocess | Envelope | 진폭 포락선(EMG 등): 정류 \|x\|, 이동 창 RMS, 정류 후 저역 통과 |
| Preprocess | Hilbert (amplitude & phase) | (선택) 대역 통과 후 Hilbert 변환으로 순간 진폭과 위상(라디안)을 두 출력으로 |
| Preprocess | FastICA artifact removal | FastICA로 성분을 나누고(깨끗한 샘플 최대 20만 개를 고르게 뽑아 학습한 뒤 전체에 적용), 편집 창의 IC1..ICn 목록(성분 미리보기, 기준 채널과의 상관 r)을 보며 제거할 성분을 체크. 기준 채널(EOG 등, 드롭다운)과 상관 높은 성분은 자동 제거. **Classify components**로 성분을 자동 분류해 `labels` 표로 내보내고 편집 창에도 표시하며, 고른 종류로 분류된 성분을 자동 제거. 방법은 둘: ① **Electrode array (no positions)** — 프로브·메시·심부 전극(예: rat STN)용 규칙. 채널 위치 없이 성분의 스펙트럼·리듬·채널 분포만 보고 Neural / Line noise / Heart / Muscle / Channel noise / Other로 나눔(raw 30 kHz 그대로 가능). 기본 제거는 Line noise·Heart·Muscle이고, Channel noise는 한 접점에만 보이는 신호일 수도 있어서 표시만 함. 판단에 쓴 값(line_fraction, heart_periodicity 등)이 표에 같이 나옴. ② **ICLabel (scalp EEG)** — EEGLAB 신경망. 두피 EEG 전용으로 채널 이름이 10-20 체계(Fp1, Cz …)여야 하고, 성분마다 뇌·근육·눈·심장·전원 잡음·채널 잡음·기타 확률을 내며 확률이 기준(기본 0.8) 이상일 때만 제거(mne-icalabel·onnxruntime 필요). 성분 신호도 출력, 깨끗한 구간·good 채널로만 학습 |
| Preprocess | Extended Infomax ICA | 작은 파일을 더 정확하게 나누는 ICA: FastICA 블록과 달리 **깨끗한 샘플 전부**로 학습(PCA 백색화 → MNE의 extended Infomax, sub-Gaussian(전원 잡음 등)·super-Gaussian 성분 모두 분리, ICLabel이 학습한 알고리즘). 제거할 성분 체크, 기준 채널 상관 자동 제거, Classify components(Electrode array / ICLabel), 출력(out / sources / labels)과 편집 창은 FastICA artifact removal과 같음. FastICA보다 느리고 신호 전체를 메모리에 올림(넘치면 Run 전에 막음) |
| Preprocess | Whitening | 깨끗한 구간으로 계산한 ZCA 백색화(Kilosort 방식) |
| Statistics | Describe | 결과 표의 값마다 n, 평균, SD, SEM, 95% 신뢰구간, 중앙값, Q1·Q3, 최소, 최대와 그림. 선 하나가 표본 하나이고(기록마다 채널·unit은 평균), unit 같은 열이나 행 하나하나를 표본으로 고를 수 있음. band 등으로 나눠서 계산 |
| Statistics ▸ Two groups | t-test | 서로 다른 대상으로 이루어진 두 그룹의 평균 비교(Welch / Student), Cohen's d. 결과 표를 그룹 칸(A, B)에 꽂으며 선 하나가 표본 하나. 무엇을 표본으로 셀지, 대역처럼 따로 검정할 열, 여러 검정 보정을 창에서 고르고 결과는 그래프와 요약표로 봄. 아래 세 블록도 쓰는 법이 같음 |
| Statistics ▸ Two groups | Paired t-test | 같은 대상의 전 / 후 비교. 짝은 꽂은 순서대로이고 창에서 바꿀 수 있음. Cohen's d_z |
| Statistics ▸ Two groups | Mann-Whitney U | t-test의 순위 검정판(중앙값, rank-biserial r): 한쪽으로 치우친 값이나 튀는 값이 있을 때. 표본이 적으면 정확한 p를 계산하고, 유의하게 나올 수 없으면 경고 |
| Statistics ▸ Two groups | Wilcoxon signed-rank | Paired t-test의 순위 검정판(차이의 중앙값, rank-biserial r) |
| Statistics ▸ 3+ groups | One-way ANOVA | 서로 다른 대상으로 이루어진 세 그룹 이상의 평균 비교(Welch / 일반), eta². 그룹 칸은 꽂을수록 늘어남. 출력 out(전체 검정: 다른 그룹이 있는가), posthoc(쌍별 비교: Games-Howell / Tukey), samples(검정에 쓴 값). 그래프 제목에 전체 p, 유의한 쌍에만 괄호. 아래 세 블록도 쓰는 법이 같음 |
| Statistics ▸ 3+ groups | Kruskal-Wallis | One-way ANOVA의 순위 검정판(중앙값, epsilon²), 쌍별 비교는 Dunn + Holm. 표본이 적으면 정확한 p |
| Statistics ▸ 3+ groups | Repeated-measures ANOVA | 같은 대상을 세 번 이상 잰 값의 평균 비교(Greenhouse-Geisser 보정, partial eta²), 쌍별 비교는 paired t-test + Holm. 한 조건이라도 빠진 대상은 빼고 경고 |
| Statistics ▸ 3+ groups | Friedman | Repeated-measures ANOVA의 순위 검정판(Kendall's W), 쌍별 비교는 평균 순위 + Holm. 표본이 적으면 정확한 p |
| Statistics ▸ Relation | Pearson correlation | 두 값이 함께 커지고 작아지는지(직선 관계): r, 95% 신뢰구간, 직선, 산점도. 두 값이 한 블록에서 나오면 x에만, 서로 다른 블록에서 나오면(예: 대역 파워와 발화율) x와 y에 같은 순서로 꽂음. 점 하나 = 기록 하나(바꿀 수 있음). 여러 검정 보정 |
| Statistics ▸ Relation | Spearman correlation | Pearson의 순위 검정판(rho): 튀는 값이 있거나 관계가 곡선일 때. 표본 9개까지 정확한 p |
| Statistics ▸ p-values | Correct p-values | 아무 표의 p 열을 여러 검정 보정(Bonferroni / Holm / FDR BH·BY), 그룹별로 따로 보정 가능. p (corrected)·significant (corrected) 열 추가 |
| Statistics ▸ Table tools | Filter rows | 열·조건(=, ≠, >, ≥, <, ≤, contains, 비어 있음)·값을 목록에서 골라 행 남기기/빼기 |
| Statistics ▸ Table tools | Select columns | 남길 열 체크, ▲▼로 순서 변경, 새 이름 입력 |
| Custom | Expression | 신호에 수식 적용: `x * 2`, `abs(x)`, `x - chmean(x)`(공통 평균), `x - ch1`, 두 신호면 `x - y`. 함수 버튼, 미리보기. 허용된 이름·함수만 계산 |
| Custom | Python | 고급 사용자용 코드 창(`x`, `inputs`, np, pd, scipy). 배열을 돌려주면 신호, dict/list면 표. 오류는 줄 번호와 함께 표시. 앱 안에서 그대로 실행되므로 믿을 수 있는 코드만 |
| Custom | Signal generator | 입력 없이 합성 신호를 만들어 블록·View 창을 바로 시험. 블록에서 채널 수·샘플링 속도·길이·시드를 정하고, 창에서 신호를 추가해 신호마다 넣을 채널을 고름(채널 = 켜진 신호의 합). **Waveform**(함수 발생기): 사인 / 사각(duty) / 램프·삼각(symmetry) / 펄스(폭·edge) / DC, 주파수·진폭(peak / peak-to-peak / RMS)·offset·위상, 모드 Continuous / AM / FM / PM / Sweep(선형·로그) / Burst(N cycle, 간격), 켜지는 시간(Start / Stop). 그 밖에 **Noise**(white / pink / brown, 채널마다 따로 또는 공통), **Line noise**(50/60 Hz·고조파), **Spikes**(채널마다 1–5개 유닛, 이벤트 뒤 burst), **Events**(간격·jitter·라벨 1–2개, 유발 반응·자극 artifact), **Artifacts**(noise burst / pop) — Spikes 외에는 채널마다 진폭 ±%(Waveform은 주파수 ±%, 위상 무작위 / 채널마다 밀리는 traveling wave도) 다르게 줄 수 있음. **Realistic**(Recording의 Probe layout: Auto grid / Linear / 2열 staggered / NIMS 32ch 8x4, 간격 µm): **Neurons**(probe 주위 3D 공간에 뉴런 배치 → 거리에 따라 여러 채널에 작아지고 늦고 넓어지며 보임, broad/narrow 세포, log-normal 발화율, 불응기, 진폭이 줄어드는 burst, 느린 발화율 요동, drift, 이벤트 반응, 원거리 뉴런의 배경 hash; 근거리 뉴런 ground truth는 출력 header에), **LFP background**(공간적으로 상관된 1/f, 주파수가 떠도는 theta + probe를 따라 위상 이동, theta에 locking되는 gamma burst), **Electrodes**(채널별 임피던스 → 열잡음 √(4kTRB)+앰프 잡음, 임피던스에 비례하는 험, 신호 감쇠, 고장 접점). **LFP background**는 뇌 상태(활동 각성 / 조용한 휴식 / 서파 수면 bout가 활동→휴식→수면→휴식 순으로 바뀜)와 영역(Generic / 해마 CA1 / 피질 / 피질 위 해마)별 깊이 구조도 가짐: sharp-wave ripple(CA1 세포층 근처만 ripple, radiatum에서 음성 sharp wave), 서파 수면의 up/down state(피질 깊은 층 양성), spindle, CA1 아래로 커지고 180° 도는 theta. 뉴런은 이 리듬에 맞춰 발화(theta 위상 locking, down state에서 멈춤, ripple 때 burst)하고 영역의 세포층에 배치됨. **Nerve / muscle units**(신경섬유: 4상 파형·신경을 따라 전도 지연, 근육: 운동단위 MUAP·규칙적 발화; 움직임 bout / 걸음 리듬에 따라 recruitment), **Body artifacts**(심장박동·호흡·움직일 때 EMG와 motion artifact·험), **Amplifier / ADC**(crosstalk, DC offset·분당 drift, 하드웨어 HP/LP, 채널별 gain, 포화, 0.195 µV 양자화). 프리셋 4종(**Realistic recording ▸**)으로 한 번에 추가. 같은 설정·시드면 항상 같은 신호 |
| Data Editor | Downsample | Polyphase / Decimate(IIR, zero-phase) / N개마다 선택 |
| Data Editor | Resample | 임의의 샘플링 속도로 변경(올리기/내리기, resample_poly, anti-alias 포함). 선택 입력 match를 연결하면 그 신호의 속도에 맞춤. t0·이벤트·artifact 구간 유지 |
| Data Editor | Set start time | 녹화 시작 시각을 0 s(또는 입력한 값)로 옮김. 이벤트·artifact 구간도 같이 이동, 샘플 값은 그대로. 장비 시계 기준으로 시작하는 파일(예: Blackrock .ns5가 1609 s부터 시작)에 사용 |
| Connectivity | Coherence | 채널 쌍의 코히어런스(magnitude-squared, 위상, 허수 코히어런스). 쌍: 전부 / 한 채널 대 나머지 / 목록에서 선택. 표 하나: 쌍별 대역 평균 또는 주파수별 값(곡선). 더블클릭하면 설정 옆에 쌍별 스펙트럼(코히어런스 / 위상 / 허수, 전체 평균, 대역 표시) |
| Connectivity | Cross-correlation | 채널 쌍의 정규화 상호상관(±최대 lag ms, FFT, 선택적 다운샘플링; 양수 lag = B가 A를 따라감). 표 하나: 쌍별 피크 r·피크 lag·lag 0의 r 또는 lag별 r(곡선). 더블클릭하면 설정 옆에 lag 대 r 그래프(피크 표시) |
| Connectivity | Phase locking (PLV) | 채널 쌍의 대역별 위상 고정: PLV(위상 차가 얼마나 일정한지), PLI·wPLI(0 지연 섞임·공통 기준을 무시), 평균 위상 차. 쌍·대역 고르기는 Coherence와 같음. 깨끗한 구간마다 따로 필터하고 양 끝 3 cycle 버림. 창: 대역별 채널 × 채널 행렬(칸 클릭) + 위상 차 분포 |
| Connectivity | Granger causality | 채널 쌍 양방향: 한쪽의 과거가 다른 쪽 예측에 도움이 되는지. 2변수 VAR(차수 고정 / BIC로 고름), 시간 영역 GC + F 검정 p, Geweke 주파수별 GC와 대역 평균. 깨끗한 구간마다 z-score, 지연이 bad interval을 넘지 않음. 창: 고른 쌍의 양방향 주파수별 GC. 출력: table(방향별 / 방향 × 대역 / 주파수별) |
| Spike | Unit Filter | 큐레이션 라벨(good / MUA / unsorted / noise)을 체크해 그 유닛만 남김. 기본은 noise만 뺌. 유닛 번호·지표 유지 |
| Spike | Firing Rate | 유닛별 시간에 따른 발화율(bin, 선택적 Gaussian / 이동평균 스무딩, 일부 구간만, artifact 구간 제외). 출력은 표 하나: 유닛별 요약(스파이크 수·평균·최대·SD·CV) 또는 bin별 행. 블록을 더블클릭하면 설정 옆에 발화율 그래프(유닛 하나 또는 전체 격자, 스무딩 선)가 바로 갱신됨 |
| Spike | ISI Histogram | 유닛별 ISI 분포와 refractory 위반 수·비율, burst 비율. 출력은 표 하나: 유닛별 요약 또는 bin별 행. 블록 창에서 히스토그램(refractory 구간 음영, 유닛 하나 또는 격자) |
| Spike | Correlogram | auto-correlogram(유닛마다) 또는 cross-correlogram(유닛 쌍 목록에서 선택). counts 또는 Hz, 0 lag 중심 bin. 출력은 표 하나: 유닛/쌍별 요약(peak lag, refractory 안 스파이크 쌍 수) 또는 lag bin별 행. 블록 창에서 correlogram(유닛 하나 또는 격자, 0 lag 선) |
| Spike | Spike-triggered average | 스파이크 시점 기준 신호 평균 ± SEM(LFP·EMG 등, 신호와 스파이크의 fs가 달라도 됨). 채널: 전부 / 스파이크 채널 / 선택. artifact 구간·가장자리 제외, 스파이크 수 제한. 출력은 표 하나: 유닛 × 채널별 요약(스파이크 수·peak·latency) 또는 샘플별 평균·SEM. 블록 창에서 평균 ± SEM(유닛 비교, 채널 선택) |
| Spike | Waveform metrics | unit 평균 파형(템플릿)의 모양을 숫자로: trough·peak(µV), peak-to-peak, trough-to-peak 시간, half-width, peak/trough 비, repolarization·recovery 기울기(µV/ms). 10배 보간해서 측정, 극성 자동(양으로 튀는 스파이크는 뒤집어 재고 부호를 되돌림) / 지정. 창: 템플릿 ± SD에 측정한 점·선 표시. 출력: table(unit마다 한 줄) |
| Spike | Burst detection | unit마다 burst 찾기: Max interval(NeuroExplorer 방식, 시작·끝 간격·합치기·최소 길이·최소 스파이크 수를 ms로) 또는 Poisson surprise(unit 자신의 평균 발화율 기준, surprise ≥ 기준). artifact와 겹치는 burst 제외. 창: 시간에 따른 스파이크와 burst 색칠, 다음 스파이크까지 간격(log, burst 안 스파이크 색). 출력: table(unit 요약: burst 수·분당·평균 길이·평균 스파이크 수·burst 안 스파이크 % 또는 burst별), events(burst 시작, 길이 포함) |
| Spike | Unit comparison | unit 평균 파형끼리 얼마나 닮았는지: 입력 하나면 그 안의 unit끼리(둘로 나뉜 한 뉴런 찾기), 여러 개(spikes1, spikes2 …)면 입력 사이(다른 세션에서 같은 뉴런 찾기). 같은 채널끼리 / 모든 채널, 최대 shift(ms) 안에서 가장 잘 맞는 상관, RMS 차이, peak-to-peak 비, 발화율, 입력 사이에서 서로 가장 닮은 짝(best_match). 샘플링 속도가 달라도 첫 입력의 시간 축에 맞춰 비교. 창: 상관 행렬(칸 클릭) + 두 템플릿 겹쳐 보기 |
| Spike | Template realign | 정렬(클러스터링·큐레이션) 뒤에 각 unit의 스파이크를 **unit 평균 파형(템플릿)과 가장 잘 맞는 위치**로 옮김: 검출기가 고른 극값 한 샘플(잡음 때문에 일부러 극단이 골라져 피크에서 파형이 잘록하게 모이고 평균이 실제보다 뾰족해짐) 대신 파형 전체의 정규화 상관으로. 검출 위치에서 ± `Shift up to` ms 안, 템플릿 → 정렬 → 템플릿을 `Rounds`번, 상관이 `Least correlation`보다 낮은 스파이크는 그대로. 마지막에 unit 전체를 같은 양만큼 옮겨 템플릿의 trough / peak / 더 큰 쪽이 0에 오게 함(검출과 같은 시간 기준). 옮긴 뒤 같은 사건(`Same event within` ms)은 덜 맞는 쪽을 지움. 파형을 signal에서 다시 자르고 PCA·unit 지표를 다시 계산, 큐레이션 라벨·unit 번호는 유지. Spike Curation 다음(분석 블록 앞)에 두는 것을 권장; Curation의 Re-detect(클래식 피크 정렬)는 그대로. 창: unit별 검출 그대로 / 재정렬 파형과 템플릿, 이동량 히스토그램. 입력: clusters, signal(Detection이 받은 신호). 출력: clusters, table(unit별 옮긴 수·이동량·상관 전후·지운 이중 검출) |
| Preprocess | Artifact rejection | 한 블록에서 손으로 그린 표시와 자동 검출을 함께 적용. 편집 창에서 스크롤하며 Shift+드래그로 구간 표시, 채널 라벨 클릭으로 나쁜 채널 표시(빨강). 오른쪽 **Automatic detection**을 켜면 진폭(µV 또는 k×MAD)·급격한 점프·flat line을 실행할 때마다 찾아 보라색으로 보여 줌(For each에서도 파일마다 동작). **Copy to my marks**로 자동 표시를 손 표시로 바꿔 고칠 수 있음. 앞 블록의 표시(주황)는 유지(add) 또는 버림(replace). 예전 Artifact rejection (auto) / (manual) 블록은 이 블록으로 열림 |
| Pipeline | For each file | 틀 안의 블록을 파일마다 한 번씩, 여러 코어에서 동시에 실행. 파일 목록(폴더 패턴 / 파일 선택 / 캔버스에 불러온 파일), preview 파일, 코어 수, Run/Stop, 진행 막대. 출력: Loop output마다 모든 파일을 합친 표(`file` 열 추가), status(파일별 결과·오류·시간·저장한 파일). 틀 안 Save는 파일마다 따로 저장(녹음 파일 이름 + 끝말, results 폴더 / 녹음 옆 / 다른 폴더, 녹음마다 폴더). 파라미터 스윕: 블록 하나의 파라미터 하나를 값마다 다시 실행(파일 × 값, 표에 값 열) |
| Spike | Spike Detection | 스파이크 정렬 1단계(검출 → 클러스터링 → 큐레이션). 가운데에 **모든 채널** 또는 **고른 채널만**(하나만 고르면 크게) 쌓아 보여 주고, 채널마다 자기 threshold 선을 드래그합니다(드래그한 채널은 자기 threshold를 가짐, 왼쪽 패널의 Use for all channels로 모든 채널에 복사). 채널 이름 옆에 스파이크 수와 발화율, 오른쪽 Waveforms 탭에 현재 채널의 파형 미리보기(겹침, 평균, 개수, 발화율, 노이즈 σ), Channels 탭에 채널별 threshold 표. 어떤 채널을 보는지는 결과를 바꾸지 않습니다. 입력: in(신호), sorting(저장한 spikes, 선택). 출력: spikes |
| Spike | Spike Clustering | 스파이크 정렬 2단계. 채널마다 PCA + KMeans / GMM / Isosplit과 품질 지표(isolation distance, L-ratio, silhouette). **Probe map** 탭: 모든 채널의 **클러스터별 평균(또는 중앙값) ± SEM**을 probe 배치대로(녹음 채널이 없는 줄·열은 뺌), 눌러서 채널 선택. **Channel** 탭: 현재 채널의 **클러스터별 파형 칸**(선이 많을수록 얇고 투명하게, 평균 겹침)과 **PCA 산점도**·품질 표·설정(모든 채널 / 이 채널만의 설정, Run Clustering). **Lines & colours…**로 클러스터 색·선 굵기·투명도·점 크기. 채널별 결과는 파형 내용으로 기억해서, Detection에서 한 채널의 threshold만 바꾸면 그 채널만 다시 클러스터링. 입력: spikes(Spike Detection, 또는 저장한 Spikes / Clusters 파일 — 저장한 클러스터는 그대로 보여 줌). 출력: clusters |
| Spike | Spike Curation | 스파이크 정렬 3단계: 사람이 확인하고 고치는 단계(Phy 방식). 왼쪽 **모든 unit 표**(라벨, 스파이크 수, 발화율, ISI 위반 %, SNR, peak-to-peak, isolation, L-ratio, silhouette; 블록 설정의 기준을 벗어난 값은 빨강 — 기본 ISI 위반 > 1 %, SNR < 3, isolation < 20, L-ratio > 0.05이고 기준은 사용자가 바꿈; presence ratio, amplitude cutoff, d′도 표시; 열 눌러 정렬)와 Good / MUA / Noise 라벨(G / U / N), Merge(M), Split. 가운데 고른 unit의 파형(위 Lines 줄에서 선 투명도·굵기·개수를 바로 조절), 오른쪽 PCA: **개별 스파이크를 클릭하거나, 파형을 가로지르는 선(✂)·PCA 다각형(⬠, 꼭짓점을 클릭해 만들고 더블클릭으로 닫음)으로 골라** 삭제(잘못 검출, Del)하거나 다른 / 새 unit으로 이동, 또는 **Re-detect & move**(잘못된 지점에서 잡힌 스파이크를 목표 unit 모양에 맞는 자리에서 다시 잘라 넣음, 이중 검출은 제거; signal 입력에 Detection이 받은 신호 필요). Raw trace에서 놓친 스파이크를 클릭해 추가(+ Add spike). ISI 히스토그램, auto / cross-correlogram, 원 신호에서 스파이크 위치(Raw trace, 선택 입력 signal). **모든 수정은 Edits 탭에 한 줄씩 남고 하나씩 지우거나 Ctrl+Z로 되돌릴 수 있으며**, 출력 history에도 기록. 앞단(threshold 등)이 바뀌어 채널 입력이 달라지면 그 채널의 이동·합치기·나누기·라벨은 적용하지 않고 경고(삭제는 유지). 입력: clusters, signal(선택). 출력: clusters(삭제한 스파이크 빠짐, unit 지표 포함). Curation을 이어 붙이면 앞 단계의 라벨을 이어받고 그 위에 고침 |
| Spectral | Spectral analysis | 파라미터를 정하며 대략 보는 주파수 분석(레거시 주파수 분석 탭), 전 채널 계산. PSD, 대역 파워, 스펙트로그램(출력 채널: 전부(기본) / 보는 채널 / 고른 채널, 전체 512 MB를 넘으면 시간 프레임을 평균해 줄이고 경고; 방법: STFT(기본) / Morlet 웨이블릿 / Multitaper). 창의 'Band power' 상자에서 대역 설정: 표준 대역(Delta~High Gamma) 체크와 경계 수정, 사용자 대역 2개(이름·경계), 절대값 / dB / 상대값(전체 = 대역 합 / 전체 스펙트럼 / 직접 정한 범위), 적분 Trapezoid(기본, 정확) / Simpson(레거시·YASA와 같은 값). 막대그래프와 표가 같은 설정을 씀. 출력: psd, spectrogram, bands(채널 × 대역 파워 표: channel, band, f_lo, f_hi, power, power_db, relative; 나쁜 채널 제외, 나쁜 구간 빼고 계산) → 저장·통계 블록·Electrode map으로 바로 연결 |
| Spectral | FOOOF (specparam) | 스펙트럼(Spectral analysis의 psd)을 1/f 배경(offset, exponent, 선택 knee)과 진동 peak(중심 주파수·높이·폭)로 나눔(Donoghue 2020 방식을 라이브러리 없이 구현). 범위, peak 수·폭 한계·최소 높이·threshold. 창: log 파워 스펙트럼 + 배경 + 모델 + peak 표시. 출력: table(채널별 배경·가장 큰 peak·r² 또는 peak별) |
| Spectral | Phase-amplitude coupling | 느린 대역 위상에 빠른 대역 진폭이 따라가는지(Tort MI): 채널마다 자기 위상 / 한 채널의 위상과 각 채널 진폭, 위상 bin, 시간 이동 surrogate로 z·p, 선택 comodulogram(위상 주파수 × 진폭 주파수 MI). 창: 위상별 진폭 분포(두 주기) + comodulogram. 출력: table(쌍별 MI·선호 위상(·z·p) 또는 주파수 쌍별) |
| Complexity | Entropy & complexity | 채널마다 불규칙한 정도: sample entropy(m, r × SD), permutation entropy(order, delay), spectral entropy(주파수 범위), Lempel-Ziv complexity, Hjorth activity / mobility / complexity. 전체 또는 window마다(시간 변화), artifact와 겹치는 window는 버림. 창: 채널별 막대 / 시간에 따른 선 |
| Viewer | Signal view | 모든 채널을 쌓아 보기(채널마다 0 µV 기준선과 µV 눈금선, 오른쪽에 숫자, 채널 사이 경계선; 끌 수 있음) ↔ 더블클릭하면 그 채널만 크게(µV 축). Spatial 3D 탭. 채널 클릭 선택·연동, 스파이크 표시 |
| Viewer | Spectrum view | PSD 보기: 한 채널 / 체크한 채널 겹쳐 보기 / 채널별 격자 / 평균 ± SD / 채널 × 주파수 히트맵. dB · 선형 · 로그 축, 상대 파워(% of total), 주파수 축 선형·로그와 범위, 대역 음영, 피크 표시(1/f가 아닌 리듬 피크), 대역 파워 막대(여러 채널이면 평균 ± SD), 채널별 피크 주파수·파워·가장 강한 대역 표, 마우스 위치 값 |
| Viewer | Spectrogram view | 스펙트로그램 보기: 한 채널 / 채널별 격자(같은 색 범위) / 채널 평균. dB · 선형, 정규화(시간 평균 대비 dB 변화 / 주파수별 z-score / 기준 구간 대비 % 변화), 컬러맵, 색 범위(1–99 % / 전체 / 직접), 주파수 범위. 아래: 대역 파워의 시간 변화(표준 대역 또는 직접 정한 범위), 오른쪽: 클릭한 시점의 스펙트럼과 보이는 구간 평균 |
| Viewer | Epochs view | 에폭 보기: 한 채널(에폭 겹쳐 + 평균) / Butterfly(체크한 채널들의 평균) / 채널별 격자. 평균·중앙값, ± SEM · ± SD 띠, 기준선 빼기, 라벨 비교(띠 포함), 이미지(순서 / 라벨 / 피크 시점 정렬), 평균의 피크와 지연 |
| Viewer | Time-frequency view | ERSP / ITC 보기: 한 채널 / 채널별 격자 / 채널 평균, 컬러맵·색 범위, 주파수·시간 범위. 아래: 대역 평균의 시간 변화, 오른쪽: 클릭한 시점의 주파수별 값 |
| Viewer | Event view | 이벤트 보기: 래스터(길이 있는 이벤트는 막대) / 시간에 따른 발생률(bin) / 간격 히스토그램, 라벨 선택, 라벨별 개수·처음·마지막·평균 ± SD 간격·최소 간격·CV·발생률·평균 길이 표 |
| Viewer | Table view | 표 보기: 정렬, 모든 열 검색, 열·조건(=, ≠, >, ≥, <, ≤, contains)·값으로 거르기, 열 보이기/숨기기, 숫자 열 요약(n·평균·SD·최소·최대), 소수 자릿수, 숫자 색 칠하기, 엑셀로 붙여 넣는 복사. 통계 블록의 결과 표도 같은 표 |
| Viewer | Bar / box plot view | 막대(± SEM / SD / 95 % CI) · 상자 · 바이올린 · 점만 · 평균 ± SEM 선(순서 있는 그룹), 두 번째 열로 나누기(예: 주차 × 동물, 색·범례), 그룹 순서(표 / 이름 / 평균), n 표시, 개별 값, 그룹별 n·평균·SD·SEM·중앙값 |
| Viewer | Spike waveform view / Probe spike view / Cluster view | 스파이크 파형(선 / 밀도 / 평균 ± SD / 평균 ± SEM, 클러스터면 unit마다 색·띠, unit 하나만 또는 unit마다 따로 칸(같은 진폭 축), 음·양 피크에 맞춤, 진폭 히스토그램, 녹음 중 진폭 변화), 프로브 배치대로 모든 채널(선 / 평균 / 평균 ± SD, 스파이크 수·진폭·발화율로 칸 색칠; 클러스터면 칸마다 클러스터별 색·평균, 같은 번호는 모든 채널에서 같은 색, noise unit·미분류 숨기기), 채널별 클러스터(PC 축 선택, PCA·품질 표(큐레이션 라벨·발화율·ISI 위반·SNR 포함)·평균·ISI 히스토그램) |
| Viewer | Electrode map view / Spectrum map view | 표(또는 PSD)의 채널별 값을 채널 맵 위에 색으로(격자 / 전극 위치 / 부드러운 지도). Head 맵이면 topomap: 데이터에 있는 전극만 대상의 윤곽(사람·원숭이 머리, 랫·마우스 머리와 bregma·lambda, 올린 사진) 위에 그리고, 부드러운 지도는 사람·원숭이는 머리 원 안, 랫·마우스·사진은 전극 둘레만 칠함. 표의 채널 열이 전극 이름(Fz …)이거나 녹음에 채널 이름이 있으면 표준 몽타주가 이름으로 맞춰짐. 값 열·대역·에폭 필터를 목록에서 고름, 컬러맵·범위·라벨 선택, 전극 클릭으로 채널 연동 |

Viewer 블록은 보기 전용입니다: 결과를 만들지 않고 입력을 그대로 out으로 내보내므로(bypass) 파이프라인 중간에 둘 수 있으며, 모두 우클릭 → View ▸로 블록 없이 창만 열 수도 있습니다.

## 지원 파일 형식

| 구분 | 형식 |
|---|---|
| 읽기 | Intan RHS, Blackrock NSx, Spike2 SMR, TDT, CSV(신호, 또는 Read as로 표), NWB, MATLAB `.mat`, binary `.dat`(+`.json` / Kilosort `params.py`), NIMS `.npz` |
| 읽기 (mne) | EDF / BDF / GDF, BrainVision, FIF, EEGLAB, Neuroscan |
| 읽기 (neo) | Open Ephys, Neuralynx, Plexon, Axon ABF, Intan RHD, SpikeGLX 등 |
| 쓰기 | **NWB (권장)**, NIMS `.npz`, MATLAB `.mat`, binary `.dat`, EDF+, MNE FIF, CSV, Intan RHS `.rhs`, 결과 표는 CSV / Excel `.xlsx` |

Spike2 `.smr` 파일은 채널마다 샘플링 레이트가 다를 수 있습니다(예: EMG 5 kHz, 다른 채널 1 kHz). 그러면 데이터 블록이 레이트마다 출력을 하나씩 냅니다(`5000 Hz`, `1000 Hz` 포트). 각 출력은 보통 신호라 다른 블록에 바로 연결되고, 하나로 합치려면 Resample로 레이트를 맞춘 뒤 Stitch (channels)로 붙입니다. 채널 번호는 파일 순서 그대로라 출력끼리 겹치지 않습니다. 같은 레이트 안에서 채널마다 시작·끝이 다르면 모두 있는 구간으로 잘리고 경고가 나옵니다.

녹음 안의 이벤트는 신호와 함께 다닙니다. 이벤트마다 시각, 지속시간, 종류(파일 안에서 온 곳), 라벨, 채널(특정 채널의 이벤트면 그 채널, 아니면 모든 채널의 공용 이벤트)이 있습니다. 시간을 바꾸는 블록(Time editor, Stitch, Set start time)은 이벤트를 bad 구간처럼 옮기고 잘라 맞추고, 채널을 바꾸는 블록(Channel editor, Stitch (channels))은 채널 이벤트를 bad 채널처럼 새 번호로 옮깁니다. 이벤트를 따로 쓰려면 Events 블록의 "From recording"으로 꺼냅니다.

파일에 든 이벤트는 형식마다 이렇게 읽힙니다(종류 = 파일 안에서 온 곳). Spike2: 이벤트·마커 채널(Keyboard는 누른 글자, TextMark는 글, DigMark·Marker는 코드), Blackrock: 같은 이름의 `.nev`에 든 디지털·시리얼 입력 값, TDT: epoc store마다 값과 onset~offset 지속시간(신호 없이 epocs만 든 블록은 데이터 블록이 Events를 바로 냄), Intan RHD: 보드 디지털 입력의 상승 에지(`DIN1` …, RHS와 같음), Open Ephys·Neuralynx·Plexon 등(neo): 이벤트 채널의 글·TTL, EDF·BDF·FIF·EEGLAB·BrainVision(MNE): 주석과 그 지속시간·채널(BrainVision은 `Stimulus/S 21`을 종류 `Stimulus`·라벨 `S 21`로), stim(트리거) 채널이 바뀐 값, NWB: trials 등 TimeIntervals 표(시작~끝)와 EventsTable·AnnotationSeries·TTL.

파일에 적힌 녹음 전체의 정보는 신호의 Details(더블클릭)에 `recording`으로 나옵니다: 녹음 시작 시각, 피험자(id, 종, 성별, 나이 …; 환자 이름은 읽지 않음), 장비 필터(고역·저역 통과, notch, DSP), 장치, 세션(실험자, 기관, 연구실 …). NWB·MNE 형식(EDF, BDF, FIF, BrainVision …)·Intan·TDT·Blackrock·neo가 주는 만큼 읽고, 블록을 거쳐도 따라가며 NIMS .npz·MATLAB·NWB·FIF·.dat·Intan으로 저장하면 남습니다(NWB에는 session_start_time, subject, 세션 정보, 필터 문구로).

한 녹음에 신호 묶음이 여럿이면 데이터 블록 출력이 묶음마다 하나씩 생깁니다(첫 번째 `out`은 가장 큰 묶음). NWB의 다른 ElectricalSeries(`LFP` 등), Intan RHS의 `DC`·`ADC`·`DAC`, Intan RHD·SpikeGLX·Open Ephys 등의 다른 스트림(보조 입력, 전원 전압, nidq …), Blackrock의 같은 이름 다른 `.nsX`(`ns2` …), TDT의 다른 store. 추가 출력은 쓸 때까지 파일에 남아 있다가 블록이 필요한 부분만 읽고(작으면 바로 읽음), 녹음의 공용 이벤트를 함께 가집니다(채널 이벤트는 채널 번호가 달라 빠짐). 0/1 디지털 줄은 출력 대신 이벤트가 됩니다.

녹음 장비에서 이미 정렬(sorting)한 유닛이 파일에 있으면 데이터 블록에 두 번째 출력 `units`(Clusters)가 생깁니다: Blackrock `.nev` 스파이크(유닛 255는 noise로 표시), Spike2 WaveMark, TDT snips, Plexon·Neuralynx 유닛(neo), 신호와 함께 든 NWB units 표. 유닛은 채널 안에서 0, 1 …로 번호가 매겨지고 장비의 유닛 번호는 지표(metrics)의 `unit`에 남으며, 파일에 파형이 있으면 함께 읽습니다(테트로드는 파형이 가장 큰 선 하나). 신호 출력은 그대로 `out`이라 기존 연결은 유지됩니다.

Intan RHS 파일의 디지털 입력 상승 에지(`DIN1` …)와 채널별 자극 펄스 시작(라벨 `stim`, 그 채널)은 이벤트로 읽히고, RHS로 저장하면 원본 헤더(필터 설정, 노트, 채널 이름·임피던스)와 이 이벤트들이 다시 기록됩니다. NWB / FIF / MATLAB / Binary .dat / CSV / NIMS .npz로 저장해도 이벤트의 다섯 가지가 모두 저장되어(NWB EventsTable, FIF 주석의 지속시간·채널 등), 다시 불러오면 그대로 복원됩니다. EDF+에는 종류와 채널을 담을 자리가 없어 시각·지속시간·라벨만 저장되고(알림), t0가 없어 이벤트 시각이 파일 시작 기준으로 바뀌며, 빈 라벨은 "event"로 저장됩니다. CSV는 이벤트를 `<이름>.events.csv` 파일에 따로 저장합니다.

NWB로 저장하면 다음이 표준 형식 그대로 들어갑니다. 전극 정보, 나쁜 구간(`invalid_times`), 나쁜 채널, 스파이크/클러스터(units table).

## 개발자용

새 모듈은 뼈대 생성기로 시작합니다: `python tools/new_module.py` (블록, 편집 창 블록, 창이 있는 블록(viewer), view 블록(view), 리더, 라이터, 데이터 타입).
자세한 내용은 [docs/DEVELOPING.md](DEVELOPING.md)에 있습니다.

### 폴더 구조

```
nims/
  framework/     메인 GUI와 프레임워크: 블록이 하나도 없어도 돌아가는 부분
    core/          블록 등록(@processor / @viewer / @reader), 파라미터 스키마, 선택 칸(pickers), 경고, 작업 스레드·프로세스
    datatype/      데이터 타입 (signal, epoched, events, table, epoch_tfr, spectrum, spectrogram, spikes, clusters, channel_map, annotations)
    graph/         그래프 모델, 실행 엔진, 캐시, live 세션, 그룹, For each, Undo 기록, 메모, 워크스페이스·템플릿·패키지 저장, 프로젝트, 자동 저장
    io/            라이터 등록, 형식 변환(convert.py), 채널 맵 파일·라이브러리
    gui/           메인 창, 캔버스, 대화상자, 그림 내보내기, Channel map 편집기, 블록 창의 바탕(windows/), view 창(views/)
  api/           모듈이 쓰는 공식 창구: __init__.py(Qt 없음), gui.py(창 부품). 이름은 바꾸거나 지우지 않음
  modules/       모듈(블록 하나당 파일 하나 + 그 블록의 창 <이름>_window.py). 폴더 = 메뉴
    processor/     Processor ▸ filter, preprocess, events, spike, spectral, connectivity, complexity, custom
    editor/        Data Editor        statistics/   Statistics        viewer/   Viewer (view 블록)
    reader/        파일 형식 읽기      writer/       파일 형식 저장
  modlib/        모듈이 쓰는 코드
    internal/      공유 코드: spectral/, spike/ (계산), plots/ · widgets/ · windows/ (창 부품), io/ (형식별 읽기 코드), synth/ (신호 생성기) …
    external/      외부에서 가져온 코드 그대로 (Intan 공식 읽기 코드)
tests/           contract/ (모든 모듈 자동 검사, import 규칙), modules/ (모듈별 정답, nims/modules와 같은 폴더), io/, framework/, gui/, helpers/
```

모듈은 framework를 `nims.api`로만 쓰고, 다른 모듈을 import하지 않습니다. 같이 쓰는 코드는 `nims/modlib/internal/`에 둡니다
(규칙은 [docs/DEVELOPING.md](DEVELOPING.md) 2절, 검사는 `tests/contract/test_import_rules.py`).

### 파라미터 UI 선언 (문법 입력 없이)

- `param(..., hidden=True)`: 블록 위·대화상자에 안 보이고 편집 창에서만 편집.
- `param(..., show=lambda p: p.source == "Manual")`: 조건부 표시(파라미터·연결된 포트 기준). 블록 위, 대화상자, 편집 창 모두 적용.
- `param(..., pick=Pick(...))`: 입력 데이터에서 고르는 값(드롭다운, 체크 목록, 파일, 시간 표, 자동/숫자). 저장 형식은 그대로 텍스트. 블록에 `window="Settings form"`을 주면 편집 창이 자동으로 만들어짐.
- `@processor(..., window=..., describe=...)`: 전용 편집 창과 블록 위 요약 줄 + Edit… 버튼.

### 새 블록 추가

메뉴에 맞는 폴더에 파일 하나를 만들면 됩니다. 따로 등록할 곳은 없습니다. 메뉴 위치는 폴더로, 블록 위 입력칸·파라미터 창·포트 타입 검사는 선언에서 자동으로 만들어집니다.

```python
# nims/modules/processor/filter/gain.py   -> Processor ▸ Filter
from dataclasses import dataclass
from nims.api import SignalData, param, processor

@dataclass
class GainParams:
    k: float = param(2.0, label="Gain", help="곱할 값")

@processor("Gain", inputs={"in": SignalData}, outputs={"out": SignalData}, params=GainParams)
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
  - `warn("...")`(`from nims.api import warn`): 멈추지 않고 블록에 경고 표시
  - `progress(i, n)`(`from nims.api import progress`): 블록에 진행률 표시, Stop이 눌렸으면 그 자리에서 멈춤
  - 처리할 수 없으면 `ValueError`를 발생시킵니다.
- **보기 전용 파라미터**: `param(..., view=True)`는 캐시 판단에서 제외됩니다. 컬러맵처럼 표시만 바꾸는 설정에 씁니다.
- **다른 확장**
  - 창이 있는 블록: 블록 파일에 `@viewer`, 옆의 `<이름>_window.py`에 `ViewerWindow` 하위 클래스(`@register_window`, `nims.api.gui`)
  - 리더 / 라이터: `nims/modules/reader/`(`@reader(..., probe=...)`), `nims/modules/writer/`(`@writer`)
  - View 블록(보기 전용): `nims/modules/viewer/`에 `view_block(이름, 데이터 타입)`과 옆의 `<이름>_window.py`에 위젯(`@register_view(이름)`). 우클릭 View ▸ 메뉴에도 자동으로 나옵니다.
- **모듈 폴더**: 저장소 밖에서 만든 모듈은 `%LOCALAPPDATA%\NIMS Neuro\modules`(모든 프로젝트) 또는 프로젝트 폴더의 `modules\`(그 프로젝트만)에 두면 앱이 불러옵니다. 폴더 구조는 `nims/modules`와 같고(폴더 = 메뉴), 불러오지 못하면 Log 창에 이유가 나옵니다. 자세한 규칙은 `docs/DEVELOPING.md`의 "이 저장소 밖의 모듈"에 있습니다.

### 테스트

```bash
python tests/run_tests.py --changed       # 커밋 안 한 변경이 영향을 줄 수 있는 테스트만
python tests/run_tests.py                 # 전체 (pytest 없이 실행)
python tests/run_tests.py io/test_formats # 폴더나 파일 이름으로 골라서
python -m pytest tests                    # pytest가 있으면
```

## 레거시

이전 단일 파일 앱(`UItest.py`)과 보조 스크립트는 저장소에서 지웠습니다. 모든 분석 알고리즘은 `nims/`로 옮겨졌고,
원본은 git 기록에 있습니다(`git checkout 8b671a8 -- legacy/`).
