# 새 PC에 NIMS Neuro 설치하기

Windows PC에 NIMS Neuro를 처음 설치하는 순서입니다. 프로그래밍을 몰라도 따라 할 수 있게 썼습니다.
**(Windows 11) 스마트 앱 컨트롤 끄기 → 받은 폴더의 `install_nims.bat` 더블클릭 → `run_nims.bat`** 이 전부입니다.
처음 설치는 20~30분 걸리며, 대부분은 내려받기를 기다리는 시간입니다.

## 준비물

- Windows 10 / 11 (64비트), 인터넷 연결, 디스크 여유 공간 약 4 GB
- `NimsNeuro` 폴더 (1번에서 받음). 더블클릭할 파일은 `install_nims.bat`(설치), `run_nims.bat`(실행), `update_nims.bat`(업데이트), `uninstall_nims.bat`(지우기) 넷이고, 프로그램은 `app` 폴더에 있습니다

## 1. NimsNeuro 폴더 받기

**A. USB로 받기**: 관리자에게 `NimsNeuro` 폴더가 든 USB를 받습니다. 복사할 필요 없이 3번에서 **USB 안의 `install_nims.bat`을 바로 실행**하면,
설치할 폴더를 묻고 그 안에 `NimsNeuro`를 복사해 설치합니다. 폴더를 직접 복사해 두고 거기서 `install_nims.bat`을 실행해도 됩니다.
설치가 이 위치를 기억하므로, 설치한 뒤에는 폴더를 옮기지 않습니다(옮겼다면 옮긴 곳에서 3번을 다시 실행).

**B. GitHub에서 ZIP으로 받기**: [NimsNeuro ZIP](https://github.com/JH-Song-lab/NimsNeuro/archive/refs/heads/main.zip)을 받습니다(GitHub 계정 없이 됩니다).
받은 파일을 오른쪽 클릭해 **압축 풀기**를 하고, 안의 `NimsNeuro-main` 폴더를 둘 곳(예: `C:\Tools`)으로 옮깁니다. 폴더 이름은 `NimsNeuro`로 바꾸기를 권합니다(그대로 두어도 동작합니다).

**C. git으로 받기** (git을 쓰는 사람만):

1. [Git for Windows](https://git-scm.com/download/win)를 설치합니다(옵션은 모두 기본값).
2. 시작 메뉴에서 **Git Bash**를 열고, 넣을 상위 폴더로 이동해 받습니다.

   ```bash
   cd /c/Tools               # C:\Tools 안에 넣을 때
   git clone https://github.com/JH-Song-lab/NimsNeuro.git
   ```

## 2. 스마트 앱 컨트롤 끄기 (Windows 11)

Windows 11의 **스마트 앱 컨트롤**은 게시자 서명이 없는 프로그램을 막습니다. NIMS Neuro가 쓰는 Python과 Miniforge에는 서명이 없어서,
켜져 있으면 설치와 실행이 모두 막힙니다("이 앱의 일부가 차단되었습니다 … 게시자를 확인할 수 없으므로" 알림). 설치 파일은 시작할 때 이것을 확인하고, 켜져 있으면 멈추고 안내합니다.

1. 시작 메뉴에서 **Windows 보안**을 엽니다.
2. **앱 및 브라우저 컨트롤 ▸ 스마트 앱 컨트롤 설정**으로 갑니다.
3. **끔**을 고릅니다. "평가"로 되어 있어도 나중에 스스로 켜질 수 있으므로 끕니다.

알아둘 점:

- 바이러스 백신(Microsoft Defender)은 그대로 켜져 있습니다. 끄는 것은 "서명 없는 프로그램 차단" 기능 하나입니다.
- Windows 버전에 따라 한 번 끄면 Windows를 초기화하기 전에는 다시 켤 수 없습니다. 연구실 PC 관리 규정이 있으면 먼저 확인합니다.
- Windows 10이거나 이 메뉴가 없으면 이 단계는 건너뜁니다.

## 3. 설치: `install_nims.bat` 더블클릭

- "Windows의 PC 보호" 파란 창이 뜨면 **추가 정보 ▸ 실행**을 누릅니다.
- **USB에서 실행했으면** 폴더 고르는 창이 뜹니다. 설치할 상위 폴더를 고르면(예: 내 사용자 폴더, `C:\Tools`) 그 안에 `NimsNeuro` 폴더가 생깁니다.
  한글·띄어쓰기가 있는 경로도 됩니다. OneDrive로 동기화되는 폴더(바탕 화면, 문서 등)는 피합니다. 고르면 확인하고 다시 물어봅니다.
  Program Files처럼 관리자 권한이 필요한 곳은 쓸 수 없다고 알려 줍니다.
- **conda가 없는 PC**면 `Download and install Miniforge now?`라고 묻습니다. **Y**를 누르면 Miniforge(Python 관리 프로그램, 약 100 MB)를
  `내 사용자 폴더\miniforge3`에 설치하고 이어서 진행합니다. 관리자 권한은 필요 없습니다. 이미 Miniconda / Anaconda가 있으면 그것을 씁니다.
- 검은 창에서 `[1/4]` … `[4/4]` 단계가 지나갑니다. 창을 닫지 말고 기다립니다. 창 안을 클릭해도 멈추지 않습니다
  (예전 버전에서 멈췄다면 Enter를 누르면 다시 진행됩니다).
- 마지막에 **`NIMS Neuro 2.0.0 is ready.`**(버전 번호는 다를 수 있음)와 **`Done.`**이 보이면 끝입니다. 아무 키나 눌러 창을 닫습니다.
- 바탕화면에 **NimsNeuro** 바로가기가 생깁니다.

설치 파일이 하는 일: conda 환경 `nimsneuro`(Python 3.12, conda-forge)를 만들고, NIMS Neuro와 필요한 라이브러리를 설치하고, 바로가기를 만듭니다.
라이브러리는 `requirements-lock.txt`에 적힌 **테스트를 통과한 버전**으로 설치합니다. 그 버전이 맞지 않는 PC면 최신 버전으로 설치하고 그렇다고 알려 줍니다.
선택 기능(ICLabel, Isosplit, 빠른 Silhouette, 3D 보기)은 하나씩 설치하며, 설치되지 않는 것은 건너뛰고 끝에 알려 줍니다. 나머지 기능은 그대로 동작합니다.

## 4. 실행: `run_nims.bat` 또는 바탕화면 NimsNeuro

- 프로젝트 폴더나 `.nimsws` 파일을 바로가기 위에 끌어다 놓으면 그 프로젝트가 열립니다.
- 다른 PC에서 만든 프로젝트는 **프로젝트 폴더째 복사**하면 그대로 열립니다(`results/`, `figures/`, `channel_maps/` 포함). 원본 녹음 파일이 같은 경로에 없으면 데이터 블록에서 파일을 다시 지정합니다.
- 프로젝트 폴더는 `NimsNeuro` 폴더 **밖에** 만듭니다. `NimsNeuro` 폴더에는 프로그램만 둡니다.
- 설치된 버전은 창 제목(예: `NIMS Neuro 2.0`)과 폴더 안 `app\VERSION.txt`(USB로 받은 경우)에서 봅니다.

## 5. 업데이트

USB, ZIP, git 중 무엇으로 받았든 같은 방법입니다. 환경, 프로젝트 폴더(분석 결과), 저장한 예제는 그대로 남습니다.

- **인터넷이 안 되는 PC**: 새 버전 USB의 `install_nims.bat`을 실행하고 **처음 설치할 때와 같은 상위 폴더**를 고릅니다.
  기존 `NimsNeuro` 폴더의 프로그램 파일을 새 버전으로 깨끗이 바꾸고(없어진 파일도 정리) 라이브러리를 맞춥니다(몇 분). 지울 것은 없습니다.
  다른 폴더를 고르면 그곳에 새로 설치되고, 끝에 예전 폴더는 더 이상 쓰지 않는다고 알려 줍니다. 그 폴더는 지워도 됩니다.
  폴더를 손으로 바꿀 때는 기존 `NimsNeuro` 폴더 위에 덮어쓰지 말고 지운 뒤 넣습니다. 덮어쓰면 새 버전에서 없어진 파일이 남아 오류를 낼 수 있습니다.
- **인터넷이 되는 PC**: NIMS Neuro를 켤 때 새 버전이 있으면 창 아래쪽에 파란 **New version available** 버튼이 나옵니다.
  누르면 바뀐 내용이 보이고, **Update now**를 누르면 NIMS Neuro가 닫히고 업데이트 창이 열립니다. `Done`이 나오면 다시 켭니다.
  켤 때 확인하지 않으려면 툴바 **Help ▸ Updates ▸ Check at start**를 끕니다. 직접 하려면 `update_nims.bat`을 더블클릭합니다. 새 버전을 받아 프로그램 파일을 바꾸고 라이브러리를 맞춥니다. 이미 최신이면 그렇다고 알려 줍니다.
  내려받기에 실패하면 아무것도 바뀌지 않습니다. 바꾸는 도중에 멈췄으면 `update_nims.bat`을 다시 실행하면 이어서 끝냅니다.

## 문제 해결

| 증상 | 할 일 |
|---|---|
| "이 앱의 일부가 차단되었습니다" 알림, `Smart App Control is ON` | 스마트 앱 컨트롤 때문입니다. 2번대로 끄고 다시 실행합니다. |
| Miniforge 내려받기 실패 (`curl: (6)`, `(7)`, `(35)` 등) | 인터넷 연결 문제입니다. 다시 실행합니다. 계속 안 되면 <https://github.com/conda-forge/miniforge>에서 Windows 설치 파일을 직접 받아 설치(기본 옵션)한 뒤 다시 실행합니다. |
| 설치 중 `HTTP error`, `ConnectionError`, `SSL` | 인터넷 연결 문제입니다. 다시 실행하면 받은 것은 건너뛰고 이어서 설치합니다. 학교·회사 네트워크에서 계속 실패하면 다른 네트워크(휴대폰 테더링 등)에서 시도합니다. |
| `Skipped optional features: …` | 그 기능만 빠졌습니다. `iclabel` = ICA 성분 자동 분류, `isosplit` = Isosplit 클러스터링, `fast` = Silhouette 빠른 계산(없으면 느리지만 같은 값), `spatial3d` = 3D 보기. |
| 바로가기를 눌러도 아무것도 안 뜸 | 폴더 안의 `run_nims.bat`을 직접 실행해 검은 창의 오류 문구를 확인합니다. `does not exist`, `Conda was not found`이면 3번을 다시 합니다. |
| 검은 창이 진행되지 않고 멈춰 있음 | 창 안을 클릭해 "선택" 상태가 되면 멈춥니다. Enter나 Esc를 누르면 이어서 진행합니다. |
| `Cannot write to …` | 그 폴더에 쓸 권한이 없습니다. 내 사용자 폴더나 `C:\Tools` 같은 곳을 고릅니다. |
| 폴더를 옮긴 뒤 실행되지 않음 | 새 위치에서 `install_nims.bat`을 다시 실행합니다(바로가기도 새로 만들어짐). |
| 업데이트 중 `The new version could not be downloaded` | 인터넷 문제이거나, git으로 받은 폴더의 코드를 직접 고친 경우입니다. 아무것도 바뀌지 않았으니 그대로 두고 관리자에게 알립니다. |
| `git was not found` | 1-C의 Git for Windows를 설치하고 다시 실행합니다. |
| 그 밖의 오류 | 검은 창을 그대로 두고 사진을 찍어 NIMS Neuro를 준 사람에게 보냅니다. |

## 직접 설치 (명령어로)

설치 파일 대신 **Miniforge Prompt**(또는 Anaconda Prompt)에서 직접 할 수도 있습니다.

```bash
cd C:\Tools\NimsNeuro\app
conda create -n nimsneuro python=3.12 -y --override-channels -c conda-forge
conda activate nimsneuro
pip install -e . -c requirements-lock.txt
pip install -e ".[iclabel,isosplit,fast,spatial3d]" -c requirements-lock.txt   # 선택 기능
python -m nims                                          # 실행
```

Spike2 `.smrx` 파일을 읽어야 하면 `pip install -e ".[smrx]"`, 개발·테스트용 도구는 `pip install -e ".[dev]"`를 더합니다.
테스트는 개발용 브랜치 `dev`에만 있습니다(`git clone -b dev …`, `python dev/tests/run_tests.py`).

## 지우기

1. NIMS Neuro를 닫고, `NimsNeuro` 폴더의 `uninstall_nims.bat`을 더블클릭합니다.
2. 이 PC에 설치된 것이 목록으로 나옵니다. 지울 것에 체크하고 **Remove selected**를 누릅니다. 한 번 더 확인한 뒤에만 지웁니다.

| 목록 | 처음 상태 | 설명 |
|---|---|---|
| Python environment | 체크 | NIMS Neuro의 Python과 라이브러리(몇 GB). 다른 폴더의 NIMS Neuro가 쓰고 있으면 꺼져 있음 |
| Desktop shortcut | 체크 | 바탕화면 바로가기 |
| NIMS Neuro program files | 체크 | 휴지통으로 갑니다. 그 폴더에 직접 넣은 파일(프로젝트, 녹음 등)은 남고, 무엇이 남았는지 끝에 알려 줍니다 |
| Temporary files | 체크 | 설치 파일과 NIMS Neuro가 만든 임시 파일 |
| Settings | 꺼짐 | 저장한 블록 기본값(Set as default), 그림 스타일, 캐시 크기, 마지막 폴더 등 |
| Your own modules and channel maps | 꺼짐 | 직접 만들거나 저장한 모듈과 채널 맵. 휴지통으로 갑니다 |
| Recovery copies of unsaved work | 꺼짐 | 저장하지 않은 작업의 복구용 사본. 휴지통으로 갑니다 |
| Downloaded Python packages (pip cache) | 꺼짐 | 내려받은 라이브러리 보관함. 다른 Python 프로그램과 함께 씁니다 |
| Miniforge3 / Miniconda3 | 꺼짐 | 체크하면 마지막에 그 프로그램의 제거 창이 열립니다. **다른 프로그램의 환경이 있으면 이름이 나오며, 지우면 그 프로그램도 쓸 수 없게 됩니다** |

- 다른 곳에 있는 프로젝트 폴더와 Git은 건드리지 않습니다.
- 직접 고친 코드가 있거나 개발용인 폴더의 프로그램 파일은 지울 수 없게 되어 있습니다. 지우려면 폴더를 직접 지웁니다.
- USB나 다른 사본에서 실행하면 지금 쓰는 NIMS Neuro가 어느 폴더에 있는지 알려 줍니다. 그 폴더의 `uninstall_nims.bat`을 실행합니다.
