# 개발자용 요약

사용 설명서(docs/MANUAL_ko.md)에 있던 개발자용 부분입니다. 자세한 규칙은 [DEVELOPING.md](DEVELOPING.md)에 있습니다.
코드 경로 `nims/…`는 `app/nims/…`, `tests/…`는 `dev/tests/…`입니다.

새 모듈은 뼈대 생성기로 시작합니다: `python dev/tools/new_module.py` (블록, 편집 창 블록, 창이 있는 블록(viewer), view 블록(view), 리더, 라이터, 데이터 타입).
자세한 내용은 [DEVELOPING.md](DEVELOPING.md)에 있습니다.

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
(규칙은 [DEVELOPING.md](DEVELOPING.md) 2절, 검사는 `tests/contract/test_import_rules.py`).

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
- **모듈 폴더**: 저장소 밖에서 만든 모듈은 `%LOCALAPPDATA%\NIMS Neuro\modules`(모든 프로젝트) 또는 프로젝트 폴더의 `modules\`(그 프로젝트만)에 두면 앱이 불러옵니다. 폴더 구조는 `nims/modules`와 같고(폴더 = 메뉴), 불러오지 못하면 Log 창에 이유가 나옵니다. 자세한 규칙은 `DEVELOPING.md`의 "이 저장소 밖의 모듈"에 있습니다.

### 테스트

```bash
python dev/tests/run_tests.py --changed       # 커밋 안 한 변경이 영향을 줄 수 있는 테스트만
python dev/tests/run_tests.py                 # 전체 (pytest 없이 실행)
python dev/tests/run_tests.py io/test_formats # 폴더나 파일 이름으로 골라서
python -m pytest dev/tests                    # pytest가 있으면
```

## 레거시

이전 단일 파일 앱(`UItest.py`)과 보조 스크립트는 저장소에서 지웠습니다. 모든 분석 알고리즘은 `nims/`로 옮겨졌고,
원본은 git 기록에 있습니다(`git checkout 8b671a8 -- legacy/`).
