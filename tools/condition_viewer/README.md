# 해석 조건 뷰어

`F:/CAE_datasets/foundation_model/structural`의 데이터셋을 만들 때 쓴 조건을 표본마다 보여 줍니다. mesh, 재료, 지지 조건, 하중, 접촉, 온도, time stepping, 해석기 설정이 나옵니다. 데이터와 생성 폴더는 읽기만 합니다.

## 시작

`start.bat`을 두 번 누르거나 `python server.py`를 실행하면 브라우저에 <http://127.0.0.1:8781> 이 열립니다. 검은 창을 닫으면 꺼집니다. 필요한 패키지는 numpy, h5py, scipy입니다.

`python server.py --port 8790 --no-browser`처럼 포트를 바꾸거나 브라우저를 열지 않게 할 수 있습니다.

## 새 데이터셋

따로 등록하지 않습니다. 새 파일이 생기면 **새로 고침**을 누르세요.

- 완성된 데이터셋: `structural/<이름>.h5`, `<이름>_infer.h5`
- 아직 계산 중인 데이터셋: `_typical_build/*/*/queue.json`이 있는 작업 폴더. 끝난 형상부터 보입니다. 같은 이름의 완성 파일이 생기면 그것으로 바뀝니다.

데이터셋을 처음 열 때만 목록을 만드느라 오래 걸립니다(`static`은 약 1분). 목록은 `output/condition_viewer`에 저장되며, 지워도 다시 만들어집니다.

## 정보의 출처

| 내용 | 읽는 곳 |
|---|---|
| 재료 값, 지지 절점, traction, 지정 변위, 온도, Δt | 데이터셋 h5 |
| 요소, 하중 하나하나의 이름과 크기, 시간 이력, 접촉 쌍 | 생성 폴더의 mesh(`.npz`)와 case(`.json`) 파일 |
| increment, iteration, 계산 시간 | 생성 폴더의 `out/done/*.json` |
| 증분 방식, HHT alpha 같은 해석기 설정 | 생성 코드의 설정을 옮겨 적은 것 (`data.py`의 `settings`) |

생성 폴더가 없으면 요소를 `mesh_edge`로 복원하고 하중을 합계 하나로 보여 줍니다. 생성 코드의 해석기 설정이 바뀌면 `settings`도 고쳐야 합니다.

## 파일

- `data.py`: 데이터 읽기
- `names_more.py`: 화면에 쓰는 한글 이름. 없는 이름은 영어로 나옵니다.
- `server.py`: 웹 서버
- `web/`: 화면
- `test_viewer.py`: 데이터셋마다 몇 표본을 열어 검사 (`python test_viewer.py`)

폴더 위치는 환경 변수 `CV_DATA`, `CV_BUILD`, `CV_CACHE`로 바꿀 수 있습니다.
