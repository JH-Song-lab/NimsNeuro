# Legacy (이전 버전)

`nims/` 패키지 이전에 쓰던 단일 파일 앱과 보조 스크립트입니다. 참고용으로만 남겨 두었고 더 이상 수정하지 않습니다.

| 파일 | 내용 |
|---|---|
| `UItest.py` | 이전 GUI 앱 (탭 방식). 알고리즘은 `nims/`로 옮겨졌고 `tests/test_processing.py`에서 결과가 같은지 확인합니다. |
| `readExtensions.py` | 이전 파일 리더 (ns*, rhs, smr, TDT, csv) |
| `importrhsutilities.py` | Intan RHS 로더 원본 (`nims/io/vendor/`에 사본이 있음) |
| `rhs_data_format.py` | RHS 데이터 구조 예시 (코드 아님) |
| `readDTA_gamry_EIS.py` | Gamry EIS(.DTA) → 엑셀 변환 독립 스크립트 |
| `vispytest.py` | vispy 3D 실험 코드 |
| `assets/` | 이전 앱 아이콘 |

실행: `cd legacy` 후 `python UItest.py` (pyqtgraph, PyOpenGL, matplotlib, scikit-learn 필요)
