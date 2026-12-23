# NimsNeuro 모듈 개발 가이드

새 블록, 창이 있는 블록, view 블록, 파일 형식, 데이터 타입을 추가하거나 기존 것을 고칠 때 보는 문서입니다.
사용법은 [MANUAL_ko.md](../docs/MANUAL_ko.md), 앞으로 할 일은 `TODO.md`(개발 PC에만 있고 공개 저장소에는 없음)에 있습니다. TODO의 **진행 중 / 앞으로 할 것**만 작업하고, **제안**은 사용자에게 묻고 승인받은 뒤 진행합니다.

**저장소 폴더** (모든 명령은 저장소 맨 위에서 실행합니다)

| 폴더 | 내용 | `main`(사용자용) |
|---|---|---|
| 맨 위의 `.bat` 네 개 | 설치, 실행, 업데이트, 지우기 | 올라감 |
| `app/` | 프로그램: `nims/`, `examples/`, `pyproject.toml`, `requirements-lock.txt`, `uninstall_nims.ps1`, `old_layout.py` | 올라감 |
| `docs/` | 사용자용 문서: README(GitHub 첫 화면), SETUP, MANUAL_ko | 올라감 |
| `dev/` | 개발용: `tests/`, `tools/`, 이 문서, `AGENTS.md`. 개발 PC에는 `TODO.md`, `report.md`, `testdata/`, `dist/`도 있음 | **안 올라감** |

이 문서에서 `nims/…`는 `app/nims/…`, `tests/…`와 `tools/…`는 `dev/` 안의 것을 말합니다.
AI 도구는 맨 위에서 규칙 파일을 찾습니다. 새로 받은 곳에서는 맨 위에 `AGENTS.md`를 만들어 `dev/AGENTS.md`를 읽으라고 한 줄 적어 둡니다(git에는 안 올라감).

## 1. 빠른 시작: 뼈대 생성기

```bash
conda activate nimsneuro
python dev/tools/new_module.py                                # 종류·이름·분류를 물어봄
python dev/tools/new_module.py block "Spike Blanking" --category Preprocess
python dev/tools/new_module.py form-block "Channel Gain" --category Filter
python dev/tools/new_module.py viewer "Burst Viewer" --category Spike
python dev/tools/new_module.py view "ISI View"
python dev/tools/new_module.py reader "Plexon PL2" --ext pl2
python dev/tools/new_module.py writer "Plain text" --ext txt
python dev/tools/new_module.py datatype "Burst"
```

생성기는 메뉴에 맞는 폴더에 소스 파일과, 계산하는 모듈이면 **바로 통과하는 정답 테스트**(`tests/modules/<같은 폴더>/test_<이름>.py`,
reader·writer는 `tests/io/`)를 만듭니다. 모든 모듈이 지켜야 할 규칙은 `tests/contract/`가 따로 테스트를 쓰지 않아도 검사합니다(9절).
이미 있는 파일은 덮어쓰지 않고, 이미 쓰는 이름(블록, 형식, view, 데이터 타입)이면 만들지 않습니다.

순서는 항상 같습니다.

1. 생성기로 뼈대를 만듭니다.
2. `python dev/tests/run_tests.py --changed`로 통과하는지 확인합니다(새 모듈의 정답 테스트 + contract).
3. 파일 안의 `TODO`를 실제 계산으로 바꾸고, 테스트에 답을 아는 입력과 그 답을 넣습니다.
4. 앱(`run_nims.bat`)에서 블록을 놓고 확인합니다. 메뉴·편집 창·포트 검사는 선언에서 자동으로 만들어집니다.
5. 커밋 전에 `python dev/tests/run_tests.py --changed`를 다시 돌리고 MANUAL_ko.md의 블록 목록에 한 줄 추가합니다. 전체 테스트는 배포 전에 돌립니다.

| 종류 | 만들어지는 파일 | 언제 |
|---|---|---|
| `block` | `nims/modules/<메뉴 폴더>/<이름>.py` | 입력을 받아 계산해서 내보내는 일반 블록 |
| `form-block` | 위와 같음 (`window="Settings form"`) | 채널·라벨처럼 입력 데이터에서 골라야 하는 설정이 있는 블록 |
| `viewer` | `<이름>.py` + 옆에 `<이름>_window.py` | 전용 창에서 보면서 조정하거나 결과를 보는 블록 (Spike Detection, PSTH 같은) |
| `view` | `nims/modules/viewer/<이름>.py` + `<이름>_window.py` | 한 데이터 타입을 보여 주기만 하는 view 블록 (Viewer 메뉴, 우클릭 View ▸) |
| `reader` | `nims/modules/reader/<이름>.py` | 새 파일 형식 열기 |
| `writer` | `nims/modules/writer/<이름>.py` | 새 파일 형식으로 저장 (Save 블록) |
| `datatype` | `nims/framework/datatype/<이름>.py` (+ `__init__.py`에 한 줄) | 블록 사이를 흐르는 새 종류의 결과 |

**폴더가 곧 메뉴**입니다. 블록 코드에 분류를 적지 않고, 파일이 있는 폴더로 메뉴가 정해집니다. `--category`는 폴더를 고르는 것입니다.

| 폴더 | 메뉴 |
|---|---|
| `nims/modules/processor/<하위 폴더>/` | **Processor** ▸ 하위 폴더 이름(`spike` → Spike, `my_tools` → My tools). 분석·처리 블록 전부(창이 있든 없든) |
| `nims/modules/editor/` | **Data Editor**: 데이터 구조(채널·시간·샘플링 속도)를 바꾸는 블록만 |
| `nims/modules/statistics/` | **Statistics** |
| `nims/modules/viewer/` | **Viewer**: 보여 주기만 하는 view 블록 |
| `nims/modules/reader/`, `writer/` | Load data 대화상자와 Save 블록의 파일 형식 |

새 하위 폴더를 만들면(`--category "My tools"`) Processor 메뉴에 새 하위 메뉴가 생깁니다. 메뉴를 옮기려면 파일을 옮깁니다.
결과를 눈으로 봐야 하는 분석은 자기 창에 그림을 그리고, 출력은 결과 표 하나(`table`)로 냅니다. 그림만을 위한 데이터 타입은 만들지 않습니다.

### 이 저장소 밖의 모듈 (모듈 폴더)

저장소를 고치지 않고 모듈을 쓰려면 `.py`를 아래 두 폴더 중 하나에 둡니다. 폴더 구조는 `nims/modules`와 같습니다
(`modules\processor\spike\내블록.py` → Processor ▸ Spike).

| 폴더 | 불러오는 때 | 쓰는 곳 |
|---|---|---|
| `%LOCALAPPDATA%\NIMS Neuro\modules` (환경 변수 `NIMS_MODULE_DIR`로 바꿀 수 있음) | 앱 시작 | 모든 프로젝트 |
| `<프로젝트 폴더>\modules` | 그 프로젝트를 열 때 (워크스페이스보다 먼저) | 그 프로젝트만. 다른 프로젝트를 열면 빠짐 |

- 모듈은 `nims.api`(창 파일은 `nims.api.gui`)만 import합니다. `nims.modlib`은 이 저장소 안 코드라 밖의 모듈에서 쓰면 버전이 바뀔 때 깨질 수 있습니다.
- 창 파일(`<블록>_window.py`)은 블록 이름을 문자열로 적어 등록합니다(`@register_window("내 블록")`). 블록 파일을 import하지 않습니다.
- 내장 블록·리더·라이터와 **같은 이름**인 모듈은 불러오지 않습니다. 프로젝트 모듈과 라이브러리 모듈이 같은 이름이면 그 프로젝트가 열린 동안 프로젝트 것을 씁니다.
- 불러오지 못한 모듈은 앱의 **Log** 창에 파일과 줄 번호, 이유가 나오고 Log 창이 열립니다. 앱은 멈추지 않습니다.
- 앱이 켜진 채로 파일을 고치면 프로젝트를 다시 열거나(프로젝트 모듈) 앱을 다시 시작해야(라이브러리 모듈) 반영됩니다.
- 다른 이름으로 저장(Save as)하면 프로젝트의 `modules` 폴더도 새 프로젝트로 복사됩니다.
- **승인**: 프로젝트 `modules`의 파일은 남이 준 코드일 수 있으므로, 파일 내용이 이 PC에서 승인된 것만 불러옵니다(Python
  블록과 같은 기록, `framework/core/code_approval.py`). 승인 안 된 파일이 있으면 프로젝트를 열 때 코드를 보여 주고 묻습니다
  (**Approve and load** / **Open without them**). 파일을 한 글자라도 고치면 다시 묻습니다. 앱과 함께 배포되는 예제의 모듈은
  묻지 않고 승인되며, 그래서 승인 안 된 모듈이 있는 프로젝트는 예제로 저장되지 않습니다. 모듈 라이브러리
  (`%LOCALAPPDATA%\NIMS Neuro\modules`)는 이 PC 사용자의 폴더라 묻지 않습니다.
- 구현: `nims/framework/core/user_modules.py`.

## 2. 구조 한눈에

```
파일 ──reader──▶ DataObject ──블록(processor)──▶ DataObject ──…──▶ Save 블록 ──writer──▶ 파일
                     │                                   │
                     └──── 블록 창 / view 창이 보여줌 ───┘
```

- **블록은 순수 함수**입니다. `(params, **inputs) -> 출력`. GUI를 모르고, 같은 입력과 파라미터면 같은 결과를 냅니다.
  그래서 Live 미리보기, 캐시, For each 병렬 실행이 블록 코드 수정 없이 동작합니다.
- **등록은 데코레이터 한 줄**입니다. 앱이 시작할 때 `nims/modules/` 안의 파일을 전부 불러옵니다. 따로 등록 절차는 없습니다.
  `<블록>_window.py`(창)는 GUI가 뜰 때만 불러오므로 블록 파일은 Qt 없이 돕니다. `_`로 시작하는 파일은 불러오지 않습니다.
- **파일 하나에 모듈 하나**. 모듈 폴더에는 블록 파일과 그 블록의 메인 창 파일만 둡니다. 나머지 코드는 `nims/modlib/`에 둡니다.

### 폴더와 import 규칙

```
nims/
├─ framework/    메인 GUI와 프레임워크(core, datatype, graph, io, gui). 블록이 하나도 없어도 돌아가는 부분
├─ api/          모듈이 쓰는 공식 창구: __init__.py(Qt 없음), gui.py(창 부품)
├─ modules/      모듈. 폴더 = 메뉴 (1절)
└─ modlib/       모듈이 쓰는 코드
   ├─ internal/    여기서 만든 공유 코드(계산, 그림 부품, 창 부품, 형식별 읽기 코드). 한 블록만 쓰는 보조 코드도 여기
   └─ external/    외부에서 가져온 코드를 받은 그대로
```

| 이 폴더의 코드는 | 가져다 쓸 수 있는 곳 |
|---|---|
| `modules/` | `nims.api`, `nims.api.gui`, `nims.modlib`. **다른 모듈은 안 됨** (블록과 그 창 파일은 같은 모듈이라 됨) |
| `modlib/internal/` | `nims.api`, `nims.api.gui`, `nims.modlib` |
| `modlib/external/` | 우리 코드를 쓰지 않음(원본 새 버전으로 그대로 덮어쓸 수 있게) |
| `api/` | `nims.framework` |
| `framework/` | `nims.framework`만. 모듈은 `nims/modules`와 모듈 폴더를 훑어서만 앎 |

- 두 모듈이 같은 코드를 쓰게 되면 그 코드를 `nims/modlib/internal/<분야>/`로 옮기고 둘 다 거기서 가져다 씁니다.
  그래야 한 모듈을 고치거나 지워도 다른 모듈이 깨지지 않습니다.
- 모듈은 framework를 **`nims.api`로만** 씁니다. framework 안의 파일을 옮겨도 `nims/api/`의 import 줄만 바뀌고 모듈은 그대로입니다.
  `nims.api`의 이름은 **바꾸거나 지우지 않고 추가만** 합니다(밖에서 만든 모듈이 깨지지 않게). 필요한 것이 없으면 `nims/api/`에 더합니다.
- 이 규칙은 `tests/contract/test_import_rules.py`가 검사합니다. 어긴 파일과 줄을 알려 줍니다.

### 데이터 타입

포트 타입이 맞아야 연결됩니다(하위 타입도 연결 가능).

| 타입 | 내용 |
|---|---|
| `SignalData` | 연속 신호 `data (채널, 샘플)` µV, `fs`, `t0`, 녹음 안의 이벤트 |
| `EpochedData` | 이벤트 기준으로 자른 구간 |
| `EventData` | 이벤트마다 시각·지속시간·종류·라벨·채널(비어 있으면 공용 이벤트) |
| `SpectrumData`, `SpectrogramData`, `EpochTfrData` | PSD, 스펙트로그램, 시간-주파수 |
| `SpikeData`, `ClusterData` | 검출한 스파이크, 클러스터 |
| `TableData` | 결과 표 (`df`: pandas DataFrame, `roles`: 열마다 식별자 / 정보 / 측정값). Save 블록에서 CSV / Excel로 저장 |

`SignalData`, `SpectrumData`처럼 채널이 있는 타입은 `ChannelData`를 이어받아 `fs`, `channels`, `channel_names`, `bad_channels`,
`bad_intervals`, `header`, `source`, `history`를 함께 가집니다.

깨끗한 구간은 `good_mask(x)` / `good_segments(x)`로 얻습니다(`nims.api`). bad 구간과 함께 **숫자가 아닌 샘플(NaN / inf)도
빠집니다**(경고는 블록 실행마다 한 번). 기본은 어느 채널에든 NaN이 있는 시점을 빼고, 채널마다 따로 재는 블록은
`rows=[행]`으로 그 채널 것만 뺍니다(`rows=()`: NaN을 블록이 직접 처리). 구간 밖을 0으로 만들 때는 `* mask`가 아니라
`np.where(mask, v, 0)`을 씁니다(NaN × 0 = NaN).

## 3. 블록 만들기

```python
# nims/modules/processor/filter/my_block.py   -> Processor ▸ Filter
from dataclasses import dataclass

from nims.api import SignalData, param, processor, to_dict

@dataclass
class MyParams:
    gain: float = param(1.0, label="Gain", min=0.0, help="툴팁에 보이는 설명")

@processor("My Block", inputs={"in": SignalData}, outputs={"out": SignalData}, params=MyParams)
def my_block(p: MyParams, **inputs) -> SignalData:
    """블록 도움말."""
    x = inputs["in"]
    return x.derive(x.data * p.gain, {"op": "My Block", **to_dict(p)})
```

### 출력 만들기

- 같은 타입을 내보낼 때는 **`x.derive(새_data, 이력)`**을 씁니다. 채널, 이벤트, 나쁜 채널·구간 표시를 그대로 옮기고 `history`에 한 단계를 더합니다.
  이력은 저장 파일(NWB 등)에 남으니 `{"op": 블록 이름, **to_dict(p)}`를 꼭 넣습니다.
- **시간이나 채널 번호를 바꾸는 블록**은 녹음 안의 이벤트(`x.events`)도 bad 구간·bad 채널처럼 함께 고칩니다.
  `EventData`는 제자리에서 고치지 않고 새로 만듭니다: 시각 옮기기 `x.events.shifted(초)`, 구간에 맞춰 자르기
  `x.events.within(시작, 끝)`(잘린 개수도 돌려줌), 채널 번호 바꾸기 `x.events.renumbered({옛 id: 새 id})`(빠진 개수도 돌려줌),
  합치기 `EventData.combine([...])`. 잘리거나 빠진 이벤트가 있으면 `warn(...)`으로 알립니다(Time editor, Channel editor 참고).
- 다른 타입을 내보낼 때는 **`SpectrumData(..., **x.inherit())`**처럼 `inherit()`으로 공통 정보를 옮깁니다.
- **결과 표**는 한 행이 무엇인지 적어 내보냅니다: `TableData.from_columns(cols, ids=["unit"], info=["channel"], ...)`.
  `ids`는 이 행이 무엇에 대한 것인지 말하는 열(합치면 행마다 달라야 함, 계약 테스트가 확인), `info`는 행을 설명하는 열
  (조건 라벨, 주파수 범위, unit의 채널 등)입니다. 나머지 열은 숫자면 측정값, 글자·예/아니오면 정보가 됩니다.
  통계 블록이 이 역할을 보고 무엇을 비교하고 무엇을 한 표본으로 셀지 정합니다. 받은 표를 고쳐 내보낼 때는
  `t.with_df(새_df, 이력, rename={옛 이름: 새 이름})`으로 남은 열의 역할을 옮깁니다.
- 출력이 여러 개면 `outputs={"a": ..., "b": ...}`로 선언하고 `{"a": 값, "b": 값}`을 돌려줍니다.
- 입력 데이터를 **제자리에서 고치지 않습니다**(`x.data *= 2` 금지). 같은 입력을 다른 블록과 캐시가 같이 씁니다. 바꿀 때는 `np.array(x.data)`로 복사합니다.

### 포트

| 선언 | 뜻 | 함수가 받는 값 |
|---|---|---|
| `{"in": SignalData}` | 꼭 연결해야 하는 입력 | `inputs["in"]` |
| `{"events?": EventData}` | 연결 안 해도 되는 입력 | 안 하면 `inputs["events"] is None` |
| `{"in*": SignalData}` | 연결할수록 늘어나는 입력 (in1, in2, …) | `inputs["in"]` = 리스트 |
| `outputs_fn=lambda p: {...}` | 파라미터에 따라 바뀌는 출력 | |

### 경고와 오류

- `warn("…")`: 계산은 계속하고 블록에 노란 경고 표시를 붙입니다(예: "50% 구간이 바뀌었습니다").
- `raise ValueError("…")`: 계산할 수 없을 때. 문장이 그대로 사용자에게 보이니 **무엇을 고치면 되는지** 적습니다.

### 진행률과 Stop

오래 걸리는 반복(채널마다, 채널 쌍마다)에는 `progress`를 한 줄 넣습니다.

```python
from nims.api import progress, check_cancel

for i, ch in enumerate(rows):
    progress(i, len(rows), "channels")   # 블록 아래 진행 막대와 42%, 창 머리 막대가 채워짐
    ...
```

- `progress(done, total)`는 Stop이 눌렸으면 **그 자리에서 블록을 멈춥니다**. 따로 처리할 것은 없습니다. 진행률 없이 멈춤만 확인하려면 `check_cancel()`.
- 멈춤은 `Cancelled` 예외(BaseException)로 전해지므로 블록의 `except Exception:`에 잡히지 않습니다. 잡지 마세요.
- `thread_map`, `compute_pool.map`은 항목이 하나 끝날 때마다 진행률을 올리고 멈춤을 확인하므로 따로 넣지 않아도 됩니다.
- 실행 밖(스크립트, 테스트)에서는 둘 다 아무 일도 하지 않습니다.

### 파라미터 (`param(...)`)

사용자는 개발자가 아니므로 **문법을 입력하게 하지 않습니다**("1-8; 9-16" 같은 입력 금지). 숫자 칸, 드롭다운, 체크 박스, 목록에서 고르기로 만듭니다.

| 옵션 | 효과 |
|---|---|
| `label=`, `help=` | 이름과 툴팁 |
| `min=`, `max=`, `step=`, `decimals=` | 숫자 칸 범위 |
| `choices=[...]` | 드롭다운 |
| `show=lambda p: p.mode == "Add"` | 조건이 맞을 때만 보임. `lambda p, ports: "events" in ports`처럼 연결된 포트로도 판단 |
| `pick=channel_pick("in")`, `labels_pick("in")` | 입력 데이터의 채널·라벨에서 고르기. 블록에 `window="Settings form"`을 주면 편집 창이 자동으로 생김 |
| `pick=Pick("file")`, `Pick("times")`, `Pick("auto_number")` | 파일 찾기, 시간 목록 표, "자동 / 숫자" |
| `view=True` | 보이는 모양만 바꾸는 값(컬러맵, 보는 채널). 캐시를 무효화하지 않아 다시 계산하지 않음 |
| `hidden=True` | 블록 위·대화상자에 안 보이고 전용 편집 창에서만 편집 |
| `recording=True` / `False` | 이 녹음에만 맞는 값인지. 그런 값은 **Set as default**로 저장되지 않음(아래) |

**기본값 저장(Default 버튼)** 은 모든 블록 창과 Parameters… 창에 자동으로 생깁니다(`framework/core/block_defaults.py`).
채널·라벨·파일 고르기(`pick`), 자유 글자, `list`, `dict`는 따로 적지 않아도 녹음의 값으로 보고 저장하지 않습니다. 설정인
글자(밴드 이름, 수식)에는 `recording=False`를, 녹음 안의 시각처럼 녹음에 매인 숫자에는 `recording=True`를 줍니다.
직접 만든 창(`ViewerWindow`)의 칸이 `on_data()`에서 `self.params`를 따라가지 않으면 `show_params()`를 만들고, 아직
`self.params`에 쓰지 않은 값이 창에 있으면 `typed_params()`에서 씁니다. `contract/test_defaults.py`가 모든 블록에서 확인합니다.

블록 위에 값 대신 짧은 요약을 보이려면 `describe=lambda p: [("channel", p.channel or "all")]`를 줍니다(Edit… 버튼이 같이 생김).
`form-block` 템플릿에 `pick`, `show`, `describe`가 모두 들어 있습니다.

### 캐시와 다시 계산

Live 모드에서는 파라미터나 입력이 바뀐 블록과 그 아래만 다시 계산합니다. 판단 기준은 블록 이름, 파라미터 값(`view=True` 제외), 입력입니다.
그래서 **블록 함수는 파라미터와 입력 외의 것(전역 변수, 현재 시간, 파일 수정 시간)에 따라 결과가 달라지면 안 됩니다.** 난수는 시드를 파라미터로 둡니다.

### 메모리보다 큰 녹음 (선택)

큰 녹음은 신호가 파일에 남아 있을 수 있습니다(`sig.data`가 numpy 배열 대신 `FileArray`, `nims/framework/datatype/lazy.py`).
**블록은 아무것도 하지 않아도 됩니다**: 엔진이 블록을 돌리기 전에 메모리가 충분한지 확인하고 다 읽어서 numpy 배열로 넘깁니다.
모자라면 블록을 돌리지 않고 이유와 해결 방법을 블록에 표시합니다.

- `memory=lambda p, inputs: 바이트 수`: 블록이 실제로 필요한 메모리. 없으면 입력 크기 × 3(+ 파일에서 읽는 양)으로 봅니다.
- `lazy=True`: 파일에 남은 신호를 그대로 받아 필요한 부분만 읽는 블록(Channel/Time editor처럼).
  `x.data[rows, a:b]`는 그 부분만 읽고, `x.data.view(rows=, start=, stop=)`는 읽지 않고 "이 채널, 이 구간"만 덧붙이며,
  `x.data.blocks()`는 파일의 덩어리 경계에 맞춘 시간 구간을 줍니다. 입력이 일반 배열일 수도 있으니 둘 다 받게 만듭니다(`has_lazy`).
- `stream="chunk"` / `"two_pass"` / `"reduce"`: 긴 신호를 구간 단위로 처리하는 블록(`lazy=True`가 함께 켜짐). 입력이 `LazyArray`이면
  계산하지 않고 `ComputedArray(x.data, compute, shape, params, chunk=...)`를 돌려줍니다. `compute(source, rows, a, b, **params)`는
  모듈 수준 함수로, 그 구간을 계산해 돌려줍니다(앞뒤 여유분은 스스로 읽음). 다음 블록·Save·뷰가 필요한 구간만 그때 계산합니다.
  **결과는 메모리에서 전체를 계산한 것과 비트까지 같아야 합니다.** 그렇게 못 하면 `stream`을 주지 않습니다(전체 필요).

## 4. 창이 있는 연산 블록 만들기

결과를 계산해 내보내면서 파라미터를 정하려고 창을 띄우는 블록입니다(Spectral analysis, Spike Detection 등).
**이름에 view / viewer를 쓰지 않고**, 캔버스에서 일반 연산 블록 모양(모니터 아님)으로 그려집니다.
`@viewer(...)`는 `@processor(..., window=이름)`과 같습니다. 창이 데이터를 그림으로 보여 주면 창 클래스에
`shows_plot = True`를 두어 캔버스에서 하늘색 삼각형 안에 그래프 표시로 그려지게 합니다(`SettingsPlotWindow`는 기본으로 켜짐;
표시 그림은 `nims/framework/gui/canvas/items/block_marks.py`).
같은 폴더의 두 파일로 나뉩니다.

- `<이름>.py`: `@viewer(...)`로 등록하는 **Qt 없는 계산**. For each 실행처럼 창이 없을 때도 이 부분만 돕니다.
- `<이름>_window.py`: `@register_window(블록 이름)`인 `ViewerWindow` 하위 클래스(`from nims.api.gui import ViewerWindow, register_window`).
  설정 폼과 그림이 있는 창은 `SettingsPlotWindow`, 설정 폼만 있으면 블록에 `window="Settings form"`만 주면 됩니다.
- 여러 블록이 같은 창을 쓰면 그 창 클래스는 `nims/modlib/internal/windows/`에 두고, 블록마다 `<이름>_window.py`에서
  `register_window(BLOCK_NAME)(공유_창_클래스)` 한 줄로 등록합니다(스파이크 트레인 블록들, 통계 블록들).

창에서 쓰는 것:

| 이름 | 역할 |
|---|---|
| `build(body)` | 처음 한 번 위젯을 만듦 |
| `on_data(result)` | 값이 올 때마다 호출. `result["inputs"]`, `result["outputs"]` (`wants_inputs` / `wants_outputs`로 받을지 정함) |
| `self.params` | 지금 파라미터 |
| `self.set_params(threshold=-60)` | 창에서 바꾼 값을 블록에 저장 → 아래 블록이 다시 계산됨 |
| `self.select_channel(ch)` / `on_channel(ch)` | 다른 창과 선택 채널 맞추기 (Link channel) |
| `link_time_axis(plot, kind, scale=1, offset=0)` | 가로축이 시간인 plot을 표시해서 다른 창과 시간 구간을 맞춤(Link time). `kind`: `TIME_RECORDING`(녹음 시간, s) / `TIME_EVENT`(이벤트로부터의 시간, s). 축 값과 시간이 다르면 `시간 = offset + 축 값 × scale`(ms 축: `scale=0.001`, 데이터 시작이 0인 축: `offset=t0`). 시간 축이 아니게 되면 `kind=None`. 창의 Link time 상자는 표시된 plot이 있을 때만 보입니다 |
| `self.status("…")` | 창 위 상태 글 |

창은 계산하지 않습니다. 값은 백그라운드 작업자가 계산해서 `on_data`로 보내줍니다.
파일에 남은 큰 신호(`FileArray`)는 창에 오기 전에 다 읽힙니다(메모리가 모자라면 창에 이유가 뜸). 보이는 부분만 직접 읽는 창은
`accepts_lazy = True`를 두고 그대로 받습니다(Signal view, `nims/modlib/internal/widgets/file_traces.py`).
목록을 다시 채울 때는 **사용자가 고른 것을 유지**합니다(템플릿의 `blockSignals` 부분). 고칠 때마다 선택이 풀리면 안 됩니다.

## 5. View 블록 만들기

view 블록은 데이터를 보여 주기만 합니다(결과를 만들지 않음, 입력을 그대로 내보내는 bypass 출력 `out`만 있음).
이름은 `"~ view"`로 짓고(예: `Spike waveform view`), 캔버스에서는 **모니터 모양**에 `icon`의 화면 그림으로 그려집니다.
아이콘: traces, epochs, events, spectrum, spectrogram, tfr, map, spike, probe, scatter, table, bars
(`nims/framework/gui/canvas/items/view_icons.py`, 새 그림은 여기에 더함).
`python dev/tools/new_module.py view "ISI view"`가 두 파일을 만듭니다.

```python
# nims/modules/viewer/isi_view.py  — 블록 (Qt 없음)
from nims.api import SpikeData, view_block
BLOCK_NAME = "ISI view"
view_block(BLOCK_NAME, SpikeData, icon="spike")

# nims/modules/viewer/isi_view_window.py  — 그림
from nims.api.gui import register_view
from nims.modules.viewer.isi_view import BLOCK_NAME
@register_view(BLOCK_NAME, order=200)
def open_isi(data, title, parent) -> QWidget:
    return IsiView(data, parent)
```

- Viewer 메뉴에 들어가고, 그 타입(또는 하위 타입)을 내는 모든 블록의 **우클릭 → View ▸**에도 나타납니다(블록을 놓지 않고 창만 엶).
  `order`가 작을수록 위에 옵니다.
- 위젯에 `update_data(data)`가 있으면 Live 갱신 때 위젯을 새로 만들지 않고 이것을 부릅니다. 고른 채널과 확대 상태를 유지하려면 꼭 만듭니다.
- 데이터는 맞는 종류인데 그릴 것이 없으면(예: 파형 없이 스파이크 시각만 있는 데이터를 파형 뷰에 연결) 위젯을 만들 때나
  `update_data`에서 `nims.api.gui`의 `NothingToShow("이유")`를 냅니다. 창이 오류 대신 그 문장을 안내로 보여 주고, 그릴 수 있는
  데이터가 다시 오면 위젯을 새로 만듭니다. 블록 창(`on_data`)에서도 같습니다. 스파이크의 파형 여부는 `data.has_waveforms`.
- 공용 도구: `nims/modlib/internal/plots/plot_helpers.py`(`ChannelPicker`, `controls_row`, `fast_plot`),
  `nims/modlib/internal/widgets/`(`ChannelChecklist`, `TimeNav` 등), 색은 `nims.api.gui`의 `channel_color`.
- 그림 내보내기(Pro 편집기)는 pyqtgraph 그림이면 자동으로 됩니다.

## 6. 파일 형식

**Reader** (`nims/modules/reader/`): `@reader("이름", extensions=["pl2"])`인 함수 `(path) -> DataObject`.
한 파일에서 데이터가 여럿 나오면(예: 샘플링 레이트가 다른 채널 묶음) `{"포트 이름": DataObject}`를 돌려주고, probe에
`"outputs": {"포트 이름": {"kind": "signal"}}`를 넣습니다. 데이터 블록이 포트마다 출력을 냅니다(`nims/modules/reader/spike2_smr.py`).
같은 확장자를 다른 방식으로 읽는 리더(예: CSV를 표로)는 `auto=False`로 등록합니다. 파일을 열 때 저절로 골라지지 않고,
데이터 블록의 **Read as**에서 고를 때만 쓰입니다.
`source=source_info(path, "이름")`(`nims/modlib/internal/io/reader_common.py`)을 넣고, 녹음 안의 이벤트는 `events=EventData(시각, labels=..., durations=..., kinds=..., channels=...)`로 넘깁니다
(종류 = 파일 안에서 온 곳(마커 채널, TDT store 이름 …), 채널 = 그 채널의 id, 공용 이벤트는 None).
파일에 정렬된 유닛이 있으면 `nims/modlib/internal/io/sorted_units.py`의 `clusters_from_units`(neo면 `neo_units`)로 Clusters를
만들어 `with_units(신호, clusters)`로 돌려주고, probe는 `probe_with_units(info, 스파이크 수)`로 `units` 출력을 미리 알립니다.
한 녹음의 다른 신호 묶음은 `{"out": 주 신호, "LFP": ..., ...}`처럼 출력을 더하고(probe의 `"outputs"`에도 같은 이름), 데이터는
`FileArray`로 파일에 남깁니다. 이벤트는 주 신호의 공용 이벤트(`x.events.without_channels()[0]`)를 붙입니다.
녹음 전체의 정보(시작 시각, 피험자, 필터, 장치, 세션)는 `recording={...}`으로 넘깁니다(`nims/modlib/internal/io/recording_info.py`의
`from_mne` / `from_nwb` / `from_intan` …, 키는 `nims/framework/datatype/channel_data.py` 설명 참고).
큰 파일이면 `@reader_probe("이름")`으로 데이터를 읽지 않고 요약만 주는 함수를 더하면, 블록을 놓을 때 바로 정보가 보이고 데이터는 필요할 때 읽습니다
(`nims/modlib/internal/io/reader_probe.py`의 `signal_probe` 참고). 폴더 형식이면 `folder=True`.
부분 읽기를 지원하면 신호 전체 대신 `FileArray(path, read_part, shape=(채널 수, 샘플 수), args={...})`를 `data`로 넣습니다.
`read_part(path, rows, start, stop, **args)`는 모듈 수준 함수로, 그 부분을 µV float32 `(채널, 샘플)`로 돌려줍니다(rows가 None이면 모든 채널).
파일은 `open_file(path, 여는_함수)`로 열면 NIMS가 열어 둔 채 관리합니다. 작은 파일은 NIMS가 그 자리에서 다 읽어서 지금과 똑같이 동작합니다
(`nims/modules/reader/nwb.py`, `binary_dat.py` 참고). 부분 읽기를 지원하지 않는 리더는 지금처럼 배열을 넣으면 됩니다.

**Writer** (`nims/modules/writer/`): `@writer("이름", extension="txt", data_types=(SignalData,), options={...})`인 함수 `(obj, path, **options)`.
경로에는 확장자가 이미 붙어 있고 폴더도 만들어져 있습니다. 저장할 수 없는 정보가 있으면 docstring에 적고, 너무 크면 `ValueError`로 다른 형식을 권합니다.
같은 형식의 reader와 writer가 함께 쓰는 상수·함수는 `nims/modlib/internal/io/`에 둡니다(예: `intan_format.py`, `csv_events.py`).

## 7. 데이터 타입

`DataObject`를 이어받아 `kind`(저장 파일에 기록되는 고유 이름), `label`(GUI 표시), `summary()`(블록 위 요약),
`_arrays()` / `_meta()` / `_from_saved()`(npz 저장·불러오기)를 만듭니다. 채널이 있는 데이터면 `ChannelData`를 이어받습니다.
생성기가 `nims/framework/datatype/__init__.py`에 import 한 줄을 더합니다. 새 타입을 보여 줄 view 블록도 하나 만들어야 열어볼 수 있습니다.

## 8. 기존 모듈 고치기

- **블록 찾기**: 블록 이름으로 검색합니다. `grep -rn '"Line noise removal"' nims` (대부분 파일 맨 위에 `BLOCK_NAME = "…"`이 있음).
- **알고리즘과 블록 분리**: 계산은 `nims/modlib/internal/<분야>/`에 두고 블록 파일은 파라미터와 연결만 맡깁니다(예: `nims/modlib/internal/spike/threshold.py`).
- **파라미터 추가**: 기본값을 주면 예전 워크스페이스도 그대로 열립니다.
- **이름 바꾸기**: 블록 이름을 바꾸면 저장된 워크스페이스의 그 블록은 "Unknown block"으로 열립니다(옛 워크스페이스 호환은 하지 않음).
  없어진 파라미터는 무시되고, 새 파라미터는 기본값으로 열립니다.
- **결과가 달라지는 수정**: 지금 블록은 그대로 두고 새 방법을 새 블록으로 만듭니다. 고쳐야 한다면 같은 입력의 지금 결과를 정답 테스트로 먼저 고정하고 고칩니다.

## 9. 테스트

```bash
python dev/tests/run_tests.py --changed       # 개발 중·커밋 전: 커밋 안 한 변경이 영향을 줄 수 있는 테스트만
python dev/tests/run_tests.py                 # 배포 전: 전체 (pytest 필요 없음)
python dev/tests/run_tests.py modules/processor/spike   # 폴더나 파일 이름 일부로 골라서
python dev/tests/run_tests.py --slow          # 끝에 느린 파일 목록
python dev/tests/run_tests.py --jobs 1        # 한 프로세스에서 차례로 (디버깅용; 기본은 파일마다 따로, 여러 개 동시에)
```

`--changed`가 고르는 것: 모듈(`nims/modules`)이나 모듈이 쓰는 코드(`nims/modlib`)만 바뀌었으면 그 모듈의 테스트와, **바뀐 모듈만** 검사하는 `contract/`.
안 바뀐 모듈은 전에 통과했고 그대로이므로 다시 검사하지 않습니다. `nims/framework`, `tests/helpers`, 러너, contract 테스트 자체가 바뀌었으면 전체를 돌립니다.

| 폴더 | 무엇을 | 언제 손대나 |
|---|---|---|
| `contract/` | **모든 모듈이 지킬 규칙**(폴더 사이의 import 규칙 포함)을 등록된 블록·창·데이터 타입·파일 형식 전부에 자동으로 검사: 견본 데이터에서 결과를 내거나 읽을 수 있는 오류 문장을 냄, 선언한 타입을 내보냄, 입력을 바꾸지 않음, 같은 입력이면 같은 결과, 이력에 한 단계 추가, 저장했다 읽어도 같음, 창이 열리고 위쪽 변화를 따라감 | 거의 안 댐. 새 모듈은 테스트를 쓰지 않아도 여기서 검사됨 |
| `modules/<nims/modules와 같은 폴더>/` | 모듈이 **무엇을 계산하는지**: 답을 아는 입력과 그 답(정답 테스트). 창이 있으면 창에서 한 조작이 블록 설정·결과에 반영되는지 하나 | 모듈을 만들거나 고칠 때 |
| `io/` | 파일 형식의 세부(단위, 이벤트, 헤더) | reader / writer를 만들거나 고칠 때 |
| `framework/` | 그래프·엔진·캐시·For each·프로젝트·자동 저장 | 프레임워크를 고칠 때 |

**공개 예제 파일** (`testdata\`, git 제외): NeuralEnsemble/ephy_testing_data(GIN)에서 형식마다 하나씩 받은 파일(78개, 72.9 MB)입니다.
`io/`의 `test_public_example_files` 테스트들이 이 폴더가 있으면 실제 파일로 전극·이벤트·유닛·신호 묶음·기록 정보를 확인하고,
없으면 아무것도 확인하지 않습니다.
| `gui/` | 캔버스 편집, Live, 실행 취소, 팔레트, 그림 내보내기 | 메인 창을 고칠 때 |
| `helpers/` | 견본 데이터(`samples.py`), 화면 없는 Qt(`qt.py`), 비교(`compare.py`) | 새 데이터 타입이 `example()`을 못 줄 때 |

- `--changed`는 git에서 바뀐 파일로 고릅니다. `nims/modules`의 파일이면 그 블록 이름이 나오는 테스트와 contract, `nims/modlib`의 코드면
  그것을 쓰는 모듈의 테스트, `nims/framework`나 `nims/api`면 전부입니다. 어떤 테스트도 그 블록을 부르지 않으면 알려 줍니다.
- 테스트로 남기지 않는 것: 그림이 어떻게 그려지는지(선 위치, 색), 등록·메뉴 위치(contract와 팔레트 테스트가 봄), 옛 워크스페이스 호환.
- 블록 정답 테스트의 기본형: `spec = PROCESSORS["이름"]; out = spec.run(spec.params_cls(…), {"in": x})["out"]`.
- 새 데이터 타입은 클래스에 `example(seed)` classmethod를 두면(생성기 템플릿에 있음) contract가 그 타입과 그 타입을 받는 블록을 검사합니다.
- GUI 테스트는 화면 없이(`QT_QPA_PLATFORM=offscreen`) 돕니다. 창을 띄우는 도구는 `tests/helpers/qt.py`
  (`main_window()`, `pump()`, 아무 견본 데이터나 내는 숨은 `_Sample` 블록: `add_sample(w, "spikes")`).

## 10. 다른 PC에 배포하기

배포 경로는 둘입니다: **USB 등으로 `NimsNeuro` 폴더째 건네기**, **GitHub(`git clone`)**. 받는 사람의 순서는 [SETUP.md](../docs/SETUP.md)에 있습니다.

| 파일 | 하는 일 |
|---|---|
| `install_nims.bat` | 콘솔 빠른 편집 모드 끔(창을 클릭해도 멈추지 않게). 스마트 앱 컨트롤이 켜져 있으면 안내하고 멈춤(conda의 Python은 서명이 없어 막힘). USB 드라이브(이동식 또는 USB 연결 디스크)에서 실행되면 폴더를 골라 `<폴더>\NimsNeuro`로 복사(`app/nims/`, `docs/`, 들어 있는 예제를 미러링: 같은 폴더면 업데이트. 사용자가 저장한 예제는 남김)한 뒤 그 복사본으로 설치(`NIMS_INSTALL_TO=<폴더>`로 묻지 않고 같은 동작). 환경이 다른 폴더의 NimsNeuro를 쓰고 있었으면 끝에 알림. conda가 없으면 Miniforge 설치를 제안, conda 환경 `nimsneuro`(Python 3.12, conda-forge)를 만들고 라이브러리 설치, 바탕화면 바로가기. 다시 실행하면 라이브러리만 맞춤 |
| `run_nims.bat` | 환경을 켜고 앱 실행 |
| `update_nims.bat` | git 폴더: `git pull --ff-only` 후 `install_nims.bat`. 그 밖의 폴더(ZIP, USB): `main`의 ZIP을 `%TEMP%`에 받아 다 있는지 확인한 뒤, 그 안의 `install_nims.bat`이 `NIMS_UPDATE_FOLDER`로 받은 이 폴더의 프로그램 파일을 바꿈(USB 업데이트와 같은 코드, 폴더 이름은 무엇이든 됨). 자기 자신도 바뀔 수 있어 `%TEMP%`의 복사본으로 실행 |
| `uninstall_nims.bat`, `app/uninstall_nims.ps1` | 설치된 것을 체크박스로 골라 지우는 창. NIMS의 Python도 지우므로 Windows의 PowerShell로 만들었고, 폴더도 지우므로 `%TEMP%`의 복사본으로 실행. 프로그램 파일은 **이름 목록**(`$ProgramNames`)에 있는 것만 지움: `app/`, `docs/`, `app/examples/`에 파일을 새로 두면 이 목록에도 넣음(빠지면 `test_uninstall.py`가 실패) |
| `app/old_layout.py` | 프로그램이 `app/` 밖에 있던 옛 폴더(2026-12-23 전)를 업데이트할 때 남은 것 정리. 사용자가 저장한 예제는 `app/examples/`로 옮김. `install_nims.bat`이 실행 |
| `app/requirements-lock.txt` | 테스트를 통과한 라이브러리 버전 (pip constraints). 맞지 않는 PC에서는 최신 버전으로 설치 |

- **앱의 업데이트 확인**(`framework/core/updates.py`, 화면은 `main_window/update_actions.py`): 켤 때 새 버전을 확인합니다.
  git 폴더는 `git fetch`로, 그 밖의 폴더는 배포 번호가 든 `app/release.json`을 GitHub의 것과 비교합니다(이 파일은 `release_main.py`가 `main`에만 넣고 `dev`에는 없음).
  새 버전이 있으면 상태 표시줄에 버튼을 띄웁니다. 버튼은 NIMS를 닫고 `update_nims.bat`을 실행합니다. 바뀐 내용은 배포할 때 적은 글을 보여 줍니다.
- **USB용 폴더 만들기**: 커밋한 뒤 `python dev/tools/make_release.py` → `dev/dist/NimsNeuro/`(USB에 그대로 복사)와 `dev/dist/NimsNeuro-<버전>.zip`.
  커밋된 코드에서 `main`에 올라가는 것(`release_main.py`의 `RELEASE`: `app/`, `docs/`, `.bat`)만 담고 `app/VERSION.txt`를 더합니다. `--ref`로 다른 브랜치를 씁니다.
- 사용자에게 줄 파일은 `app/`이나 `docs/`에 두면 저절로 배포됩니다. 맨 위에 새로 두면 `RELEASE`에 넣습니다.
- **예제(Help ▸ Examples)**: `app/examples/<이름>/` 폴더 하나가 예제 하나이고, 커밋된 것만 릴리스에 담깁니다. 넣기·바꾸기는 앱의
  Workspace ▸ Save ▾ ▸ Save as example…, 빼기는 폴더를 지우고 커밋. 시연용 "Demo - all features"는 `python dev/tools/make_demo.py`로
  다시 만듭니다(블록의 파라미터·포트가 바뀌었을 때).
- **버전 올리기**: `nims/__init__.py`의 `__version__`. 창 제목, 패키지 버전, `VERSION.txt`가 이 값을 씁니다.
- **GitHub로 받는 사람은 공개 저장소 `JH-Song-lab/NimsNeuro`의 `main`을 받습니다.** 개발도 이 저장소에서 합니다. 매일 작업은 `dev`에 올립니다.
  배포는 `python dev/tools/release_main.py "바뀐 점 1" "바뀐 점 2"`로 무엇이 나갈지 보고, `--push`를 붙여 실행합니다. 전체 테스트를 돌린 뒤
  사용자용 파일만 담은 커밋을 `main` 위에 하나 얹습니다(`dev`를 `main`에 직접 올리지 않음). 적은 글은 앱의 업데이트 창에 그대로 나오니 사용자가 알아듣게 씁니다.
  `main`에 올리면 바로 받는 사람의 앱과 `update_nims.bat`에 잡힙니다. 내부 문서(`dev/report.md`, `dev/TODO.md`)는 `.gitignore`에 있어 `dev`에도 올라가지 않습니다.
  커밋에는 개인 이메일 대신 GitHub의 no-reply 주소를 씁니다(`git config user.email`).
- **라이브러리를 바꿨을 때**(`pyproject.toml`에 추가 등): Python 3.12 환경에서 전체 테스트를 통과시킨 뒤 `python dev/tools/lock_versions.py`로 `requirements-lock.txt`를 새로 만들어 같이 커밋합니다.
  다른 버전의 Python(예: 3.14)에서 만든 목록은 3.12 PC에 맞지 않을 수 있습니다.
- 새 라이브러리가 PyPI에 없고 GitHub에만 있으면 `pyproject.toml`에 `"이름 @ git+https://github.com/계정/저장소.git@태그"`로 적습니다. 설치 파일을 고칠 필요는 없습니다.
- 설치 파일을 고쳤다면 다른 환경 이름으로 시험합니다. `NIMS_ENV=nimsneuro_test`, `NIMS_NO_SHORTCUT=1`을 설정하고 실행한 뒤, 그 환경에서 `python dev/tests/run_tests.py`를 돌립니다.
  `.bat` 파일은 CRLF 줄바꿈이어야 합니다.

## 11. 체크리스트

- [ ] 파일 하나에 모듈 하나, 메뉴에 맞는 폴더, framework는 `nims.api`로만, 다른 모듈은 import하지 않음
- [ ] 문법 입력 없는 설정 (드롭다운, 숫자 칸, 고르기), 필요한 설정만 보이게(`show=`)
- [ ] 수정 후에도 사용자의 선택(채널, 행, 확대)이 유지됨
- [ ] 입력을 제자리에서 바꾸지 않음, 이력(`history`)에 한 단계 추가
- [ ] 사용자에게 보이는 오류 문장이 무엇을 고칠지 알려 줌
- [ ] 정답 테스트(답을 아는 입력과 그 답), `run_tests.py --changed` 통과(커밋 전)
- [ ] MANUAL_ko.md 블록 목록에 한 줄
- [ ] TODO.md에서 그 항목을 지움
