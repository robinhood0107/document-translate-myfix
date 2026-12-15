# Repository Rules

이 문서는 이 저장소의 Git 규칙, 브랜치 정책, CI/CD 흐름, 번역 반영 규칙의 단일 기준 문서다.
사람과 에이전트 모두 이 문서를 먼저 읽고 작업해야 하며, 이 문서와 다른 문서가 충돌하면 이 문서를 우선한다.

`AGENTS.md`는 Codex가 읽는 짧은 작업 진입점이고, `CLAUDE.md`는
Claude-compatible tooling과 gstack을 위한 호환·routing 표면이다. 둘은 이
문서의 요약만 담으며 독자적인 정책을 만들지 않는다.

## 1. 기본 원칙

- `main`과 `develop`은 보호 브랜치다.
- `main`, `develop`, `benchmarking/lab`은 장기 유지 브랜치이며 삭제 대상으로 취급하지 않는다.
- 기능 개발은 반드시 별도 작업 브랜치에서만 한다.
- 트래킹되는 코드 변경 전에 먼저 브랜치를 만든다.
- 이 저장소에서는 Git worktree를 새로 만들지 않는다. 항상 `C:\path\to\comic-translate` 폴더 안에서 브랜치만 전환하며 작업한다.
- 기능 단위 작업은 `커밋`과 `push`까지 끝나야 완료로 본다.
- 커밋 author, committer, `Co-authored-by`, `Signed-off-by` 및 기타 contributor trailer에 Codex를 포함한 AI 도구를 기록하지 않는다. 커밋에는 의도한 사람 기여자 신원만 남긴다.
- 사용자에게 보이는 UI를 바꾸면 문서, 번역, 필요 시 변경 이력까지 함께 갱신한다.
- 애매한 점이 있거나 트레이드오프가 발생하면, 추천안과 근거를 함께 사용자에게 질문하고 결정한 뒤 진행한다.
- 가상환경, 캐시, 임시 산출물은 Git에 올리지 않는다.
- 폰트 바이너리(`*.ttf`, `*.otf`, `*.woff`, `*.woff2`, `*.ttc`, `*.fon`)와 루트 `fonts/` 디렉터리는 Git에 올리지 않는다.
- 테스트 원본, 실제 작품명, 사용자 로컬 절대경로, OCR/번역/인페인트/렌더 결과물, benchmark raw output은 파일 경로와 문서/테스트 내용 양쪽 모두에서 Git에 올리지 않는다.
- 로컬 작업용 가상환경은 `.venv-win`, `.venv-win-cuda13`만 공식 사용한다. `.venv`는 repo workflow 기준 환경으로 사용하지 않는다.
- 설치와 실행 진입점을 분리한다. `setup.bat`/`setup_cuda13.bat`은 기본 파이프라인 앱 모델 전체와 core 런타임(HunyuanOCR, PaddleOCR VL crop, Gemma)을 봉인한다. PaddleOCR VL crop은 detector와 텍스트 블록의 좌표로 OCR 영역을 정한다. `setup_full.bat`/`setup_full_cuda13.bat`은 여기에 MangaLMM, 독립 full-page 런타임인 PaddleOCR VL Spotting, MIT 48px AR/CTC OCR 모델·원본을 더해 준비한다. MIT 48px 자산은 core 및 기본 OCR 프로필에 포함하지 않는다. 넷 다 공통 Windows PowerShell bootstrap을 사용하고 앱을 실행하지 않으며, bootstrap이 선택 venv, application-model seal, managed model volume의 설치·검증·재사용을 전부 관리한다.
- `run_comic.bat`과 `run_comic_cuda13.bat`은 각각 CUDA12/CUDA13 전용 실행 진입점으로 유지한다. 이 둘과 앱은 venv/package/model/image/volume을 설치·다운로드·복구하거나 `prepare_*` script를 호출하지 않는다. core 봉인이 없거나 깨졌으면 `setup.bat` 또는 `setup_cuda13.bat` 중 해당 CUDA 버전의 BAT을 안내하고 앱을 시작하지 않는다. 선택한 MangaLMM, PaddleOCR VL Spotting 또는 MIT 48px AR/CTC OCR의 필수 설치 상태가 없으면 `setup_full.bat` 또는 `setup_full_cuda13.bat` 중 해당 CUDA 버전의 BAT을 안내하고 페이지 처리를 시작하지 않는다. 앱은 MIT OCR 자산을 다운로드하거나 다른 OCR로 대체하지 않는다.
- Python 3.12 x64, WSL2, Docker Desktop, NVIDIA driver는 준비물이다. pinned `mahotas` wheel이 Windows에서 cp312까지만 제공되므로 3.12 minor 고정은 선호가 아니라 요구 조건이다.
- Windows launcher CI는 source contract, PowerShell parse, release dependency closure만 빠르게 검사한다. 깨끗한 Windows에서 package/model 전체를 다시 받는 bootstrap CI는 만들지 않으며, 공식 source ZIP은 bootstrap이 import하는 module과 README/quickstart의 필수 로컬 문서를 빠짐없이 포함해야 한다.
- 현재 공식 Windows 개발 PC에서는 공통 Python 검사와 빠른 단위 테스트를 가능한 한 `.venv-win`, `.venv-win-cuda13` 양쪽에서 실행한다. CUDA 버전에 종속된 실행·패키징 검사는 해당 환경에서 따로 수행하고 결과를 구분해 기록한다.
- 같은 checkout에서 두 Windows 환경의 Python 검사를 동시에 실행하지 않는다. `__pycache__` 파일 잠금 충돌을 피하도록 `.venv-win` 검사 후 `.venv-win-cuda13` 검사를 순차 실행하고, 필요하면 Python `-B` 옵션을 사용한다.
- repository workflow, artifact handling, validation, branch, release, 또는 agent policy를 바꾸면 `AGENTS.md`, `CLAUDE.md`, `rules.md`를 같은 커밋과 PR에서 함께 갱신한다. 이 동기화는 local pre-commit hook과 PR CI가 검사한다. 기계적으로 강제할 수 있는 규칙이면 validator, hook, CI workflow, GitHub ruleset도 같은 PR에서 갱신한다.
- PR은 독립적인 논리 변경 하나를 다루고 기존 fingerprint가 같은 issue를 새로 만들지 않는다. PR 본문은 `Refs #N` 또는 `Closes #N`, 측정 분모, 검증 명령과 결과, 실패·미판정·미측정 수, 근거 상태, 영향, 되돌리기, 미실행 내용을 적는다. 이 형식은 `scripts/validate_pr_report_contract.py`가 검사한다.
- PR 본문 형식은 가벼운 `validate-pr-metadata` workflow가 `opened`, `reopened`, `synchronize`, `edited`, `ready_for_review`마다 재검사한다. 이 job은 PR merge checkout의 validator를 실행하고 `contents: read`만 허용하며 checkout credential을 저장하지 않는다. main/develop ruleset은 이 context를 필수 체크로 둔다.
- CI는 `main`, `develop`, `benchmarking/lab` push와 이 세 branch를 base로 하는 PR에서 실행한다. 필수 job 결과는 허용 목록으로 정제한 JSON/Markdown, job summary, sanitized artifact로 남기고, report guard가 생성·검증 실패를 실패 상태로 반영한다. 전체 워크플로 취소·강제 종료는 완료가 아니며 GitHub native 상태를 따른다.
- 기본 managed validation run은 시작·종료 event journal과 JSON/Markdown report를 private artifact harness로 기록한다. 종결 상태만 완료 검증을 통과하며 `running`은 거부한다. 새 manifest는 schema 2이고 기존 schema 1 완료 manifest는 다시 쓰지 않고 읽는다.

## 1-1. Orca 조정과 실행 책임

- 조정·제품 코드·테스트·실행은 Sol에 맡긴다. 기준 모델은 `gpt-6.2-sol`이며 고장 복구, 실제 장비 실행, 인수·공개 결정은 `max`, 경계가 확정된 구현과 독립 코드 감사는 `xhigh`, 근거표 정리는 `high`를 사용한다. 합성 화면·렌더 및 비식별 QA 검토는 `gpt-6.1-terra` / `xhigh`에 맡긴다. 필요한 모델을 실행 호스트에서 확인할 수 없으면 해당 배정을 보류한다.
- 조정자가 Run·Task·Dispatch, 같은 Dispatch의 실효 모델·effort·작업 경로, 소스 핀, 승인·읽기 범위, 소유권을 시작 전에 한 번 대조해 인계한다. 환경·모델·소스·권한·소유권이 달라졌을 때 해당 경계만 재검증한다. 같은 checkout의 편집·테스트와 실제 GPU 실행은 단독 소유자가 수행하고, 조정자는 diff와 종료 근거를 독립 검토한다. `worker_done`, 매니페스트 무결성, 기술 인수, 슬롯 반환을 각각 기록한다.
- 실제 실행은 기존 설치의 정확한 컨테이너·Compose·이미지·읽기 전용 모델 볼륨을 우선 재사용한다. 같은 포트·프로젝트 자원은 하나씩 사용한다. 소유권·핀·readiness·출력 격리 검증 뒤 실제 제품 호출에 생성 입력을 통과시킨다. 원자료는 이 검증과 승인 범위가 확인된 뒤에만 연다.
- 장기 job은 소유자 한 명의 detached chain으로 묶는다. 한 번의 모델 없는 사전 감사와 300초 이상 간격의 학습·후속 작업 부재 관측 두 번을 수행한다. 각 job은 대기 없이 소유권·컨테이너·GPU를 재확인하고 OCR·번역에 필요한 여유 메모리를 따로 판정한다. 집계 GPU 사용률과 다른 작업의 소유권을 구분하며 제품의 준비 조건을 지킨다. 원인을 확인한 최소 경계만 수정해 재실행하고 통과한 dry와 과거 근거는 해당 핀이 유지될 때 재사용한다.
- 운영자는 Orca 종료·상태 변경 알림으로 인계받아 원시 로그 대신 허용된 집계를 읽는다. 동일한 보류 사유는 한 번 기록하고 다음 확인 계획 또는 해결에 필요한 근거를 남긴다. 사용자 중지 시 소유 작업만 정리하고 기존 자원과 증거를 보존한다. 세부 인계와 검증 절차는 [저장소 작업과 검증 보고 계약](docs/repo/workflow-reporting-contract-ko.md)을 따른다.

## 2. 브랜치 모델

이 저장소는 엄격한 `main + develop + tag` 모델을 사용한다.

- `main`
  - 배포 기준 브랜치
  - 직접 커밋, 직접 push 금지
- `develop`
  - 통합 기준 브랜치
  - 일반 기능은 모두 이 브랜치로 PR
  - 직접 커밋, 직접 push 금지
- `benchmarking/lab`
  - benchmark 전용 장기 유지 브랜치
  - benchmark preset, runner, 보고서, 차트, generated asset은 이 브랜치에만 유지
  - 직접 제품 승격 브랜치로 간주하지 않으며, 검증된 제품 변경만 별도 작업 브랜치로 다시 승격
- 작업 브랜치
  - `feature/<slug>`
  - `fix/<slug>`
  - `chore/<slug>`
  - `hotfix/<slug>`

릴리스는 별도 `release/*` 브랜치가 아니라 `main`에 머지된 커밋에 버전 태그(`vX.Y.Z`)를 달아 발행한다.
`codex/` 접두사는 더 이상 사용하지 않는다.

### 병합 대상

- 일반 기능/수정: `feature/*`, `fix/*`, `chore/*` -> `develop`
- 벤치마크 harness 변경: `feature/*`, `fix/*`, `chore/*` 작업 브랜치 -> `benchmarking/lab`. 이 변경은 별도 승격 검토 없이 제품 branch에 섞지 않는다.
- 긴급 수정: `hotfix/<slug>` -> `main`, 이후 `main` -> `develop` 백머지
- 릴리스 발행: `main` 머지 후 버전 태그 생성 -> GitHub Release 작성
- 벤치마크 실험/리포트: `benchmarking/lab`에서만 유지하며 해당 branch를 제품 branch로 직접 PR하지 않는다.

## 2-1. 벤치마크 자산 규칙

벤치마크는 아래 원칙을 기본으로 한다.

- benchmark harness는 가능하면 실제 offscreen 앱 파이프라인을 기준으로 만든다.
- 공식 점수 범위가 파이프라인 일부일 경우, 실행 범위와 점수 범위를 문서에 분리해 명시한다.
- Windows benchmark family는 가능하면 `pipeline + suite`, `CUDA12 + CUDA13` BAT 쌍을 함께 제공한다.
- raw 결과는 checkout 밖 intake validation log 또는 ignored `banchmark_result_log/` private archive에 남긴다. `banchmark_result_log/`, `docs/assets/benchmarking/`, 이미지/아카이브/로그 산출물은 Git에 올리지 않는다.
- benchmark family는 최소한 아래 문서 세트를 함께 가진다.
  - workflow
  - usage
  - architecture
  - results history
  - generated/latest report
- benchmark 자산은 `benchmarking/lab`에만 두고, 제품 반영은 별도 `feature/*`, `fix/*`, `chore/*` 작업 브랜치 PR로 승격한다.
- `benchmarking/lab`도 실제 샘플 이미지, 테스트 결과 이미지, OCR/번역 로그, 작품명, 사용자 로컬 경로를 보관하는 장소로 쓰지 않는다.

### Gemma sampler 번역 품질 판정 불변조건

- Gemma sampler benchmark의 순위는 **추출·정규화한 번역문 품질만**으로 정한다. 정답과 글자가 다르다는 사실, 응답 envelope, 또는 strict parser 통과 여부만으로 품질 감점을 주지 않는다.
- 원문과 필요한 문맥에 비추어 의미, 화자·대상·행동·관계·숫자·정체성, 부정·질문/선언·동의/강제, 검열·삭제·이름 마스킹, 그리고 한국어 문장을 실제로 훼손하는 혼합 token/외국어 잔재를 판정한다. 이 항목의 변형은 품질 오류다.
- 의미를 보존한 존댓말·말투·어순·구두점·일반 동의어·의성어 차이는 통과시킨다. 자연스러움은 이들 의미 판정 다음의 순위 기준이다.
- 알려진 channel frame의 대소문자 변형과 그 안의 thought 본문은 `translation` 값 안에 있어도 먼저 제거한다. choice 수·index·finish reason·JSON 여분 key·앞뒤 wrapper·후행 텍스트는 private 진단만 남기고 순위에는 쓰지 않는다.
- 번역문을 하나도 추출할 수 없거나 서로 다른 번역문을 둘 이상 추출하면 `UNJUDGED`로 남기고 자동 승자를 막는다. 비어 있는 번역문 또는 정규화 뒤에도 남은 실제 혼합 token 손상만 자동 catastrophic이다.
- 완료된 raw 응답은 수정하지 않는다. 판정 계약이 바뀌면 raw envelope에서 새 quality view를 메모리로 다시 만들어 재사용하며, 그 이유만으로 GPU 재실행을 요구하지 않는다.

## 2-1-1. 민감 산출물 / 원본명 금지 규칙

아래 항목은 경로뿐 아니라 문서, 테스트 fixture, PR 설명에 내용으로도 넣지 않는다.

- 실제 작품명, 원본 파일명, 시리즈명, 사용자가 제공한 민감한 title/slug
- `C:\Users\...`, `/mnt/c/Users/...` 같은 사용자 로컬 절대경로
- `Sample/`, `testmodel/`, `build/`, `banchmark_result_log/`, `docs/assets/benchmarking/`
- `result_*`, `log_*` 형태의 자동번역/검증 출력 폴더
- `.zip`, `.cbz`, `.rar`, `.7z`, `.log` 산출물
- 앱 static/icon으로 명확히 허용된 자산을 제외한 `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.bmp`, `.tiff` 미디어

테스트에는 `example_source_chapter`, `example source chapter v01 c01 (E)`, `C:\ExampleWorkspace\...`, `<validation-log-root>`, `<benchmark-log-root>` 같은 중립 fixture만 사용한다.
이 규칙은 `scripts/validate_repo_policy.py`가 커밋, push, CI에서 검사한다.

## 2-1-2. 로컬 검증 아카이브와 metadata 보존 이동

- Git 제외 로컬 검증 아카이브의 canonical root는 저장소 루트의
  `banchmark_result_log/`다. 이 legacy spelling은 호환성을 위해 유지한다.
  올바른 철자의 `benchmark_result_log/`도 ignore 및 tracked-path 거부
  대상으로 두어 우회 경로로 사용하지 않는다.
- 이 아카이브에는 원문·실제 작품명·사용자 경로·raw OCR/번역 응답·검수표·이미지·mask·render·cache·모델·runtime log 등 private evidence를 보관한다. Git에 추적하거나 PR 본문·공개 문서에서 구체 경로를 인용하지 않는다.
- 외부 validation 자료를 통합할 때는 먼저 private manifest를 만든다.
  manifest에는 source identifier, relative path, 기능/PR 분류, size,
  creation/modified/access time, attributes, reparse target, move 또는 제외
  사유, post-move verification 결과를 기록한다.
- 같은 Windows volume 안에서는 copy-then-delete 대신 metadata를 보존하는
  atomic move만 사용한다. move 뒤에는 length, creation time, modified time,
  attributes, hash가 필요한 문서의 hash, 그리고 link target을 source
  manifest와 대조한다.
- large raster media, source archives, model weights, active project outputs,
  reparse points, SQLite DB와 WAL/SHM sidecar도 삭제하거나 public `docs/`에
  남기지 않는다. private archive로 옮길 때는 독립 파일로 쪼개지 말고,
  live writer가 없고 atomic unit이 확인된 경우에만 통째로 이동한다. reparse
  point는 link provenance를 manifest로 보존하고 필요하면 legacy junction으로
  해석을 유지한다.
- 아카이브는 최소한 `gemma-translation`, `paddle-ocr`, `mangalmm-coo`,
  `inpaint-mask-render`, `cache-checkpoint`, `runtime-release`,
  `project-output`, `pr-governance`, `cross-cutting`처럼 기능/PR 단위로
  크게 분류한다. 출처별 상대 경로도 보존하여 동명 실행 결과를 합치지 않는다.
- 새 debug/benchmark script가 기본 private output을 만들 때는 managed
  artifact harness를 사용하고, 분류 category를 명시한다. harness는
  canonical ignored root 아래에서만 run manifest를 만들며, 이 manifest
  contract는 빠른 unit test와 CI에서 검증한다. 사용자가 명시한 output
  directory는 자동 archive 대상이 아닌 local override로 유지한다.
- 민감 여부가 불명확하면 public `docs/`가 아니라 이 private archive에
  둔다. `.gitignore`는 편의 장치일 뿐 보안 경계가 아니므로, tracked-path
  validator와 PR redaction 검사를 계속 통과해야 한다.

## 2-2. 성능개선/버그수정 감사 문서 규칙

성능개선, 안정화, 버그 헌팅처럼 제품 동작을 장기간 추적하며 여러 문서가 생기는 작업은 `docs/repo/`에 섞지 않는다.

- 프로젝트별 문서 루트는 `docs/performance-and-bugfix-audits/<project-slug>/`를 사용한다.
- 성능개선 프로젝트는 `00-truth-specification-ko.md`를 최상단 진실명세서로 둔다.
- 진실명세서에는 현재 확정 사실, 불변 조건, 금지선, 검증 로그 위치, 후속 문서 링크를 적는다.
- 감사, 계산, 구현 명세, PR별 설계 문서는 `01-...`, `02-...`처럼 번호 prefix를 붙여 정렬한다.
- 서로 다른 주제는 같은 폴더에 합치지 않는다. 예를 들어 자동번역 성능개선과 Runtime/UI 버그 헌팅은 별도 project slug를 사용한다.
- 이미지 결과물, OCR/번역 품질, inpaint/render/export 산출물이 바뀌는 성능개선은 테스트 이미지와 결과물을 repo 밖 validation log에 저장한다. 검증된 develop 자동 병합은 품질·보존·실제 실행 검증을 대체하지 않으며, main 승격과 release는 해당 결과의 D2 사용자 검수가 끝나기 전에 진행하지 않는다.
- benchmark raw output, preset, runner, chart asset은 여전히 `benchmarking/lab` 정책을 따른다.

## 3. 기능 작업 절차

모든 기능 추가/수정은 아래 순서를 지킨다.

1. `develop` 기준 최신 상태 확인
2. 작업 브랜치 생성
3. 작업
4. 로컬 검증
5. 논리 단위 커밋
6. `git push -u origin <branch>` 또는 기존 업스트림으로 push
7. PR 생성 또는 기존 PR 업데이트

### 표준 명령 예시

```bash
git switch develop
git pull --ff-only origin develop
git switch -c feature/example-task
```

작업 후:

```bash
python scripts/validate_changed_python.py --all
python scripts/headless_smoke.py
python scripts/compile_translations.py --check
git status
git add <intended-files>
git commit -m "feat(workspace): add retry tooltips"
git push -u origin feature/example-task
```

Windows launcher/runtime 변경이 포함되면 아래 검증도 추가한다.

```bash
python scripts/verify_windows_launchers.py
```

공식 Windows 릴리스는 EXE가 아니라 첫 실행 때 지원 환경을 설치하는
deterministic launcher-source ZIP이다. 릴리스 workflow, release asset,
pinned Windows 런타임, launcher 또는 `main` 승격 후보를 다루는 변경은
CI 전에 Windows 로컬에서 아래 계약을 확인한다.

- `python scripts/compile_translations.py --check`
- `python scripts/build_windows_launcher_source_bundle.py build --version "<version>" --commit HEAD --output-dir build/release`
- builder가 생성한 ZIP과 `SHA256SUMS.txt`를 `verify` subcommand로 재검증
- ZIP을 새 폴더에 추출한 뒤 `COMIC_VERIFY_ONLY=1`로 `run_comic.bat`,
  `run_comic_cuda13.bat`, `setup.bat`, `setup_cuda13.bat`, `setup_full.bat`,
  `setup_full_cuda13.bat`를 모두 실행
- `python scripts/verify_windows_launchers.py`로 기존 설치 환경의
  CUDA12/CUDA13 launcher/runtime 계약 확인

공식 asset은
`comic-translate-v<version>-windows-launcher-source.zip`과
`SHA256SUMS.txt`뿐이다. venv, 모델, 캐시, benchmark runner/raw 결과,
사용자 로컬 절대경로, secret을 포함하지 않는다. PR 본문에는 실제
Windows 명령, ZIP SHA-256, launcher-source 무설치 검사 결과를 적는다.

`scripts/build_windows_gpu_portable.ps1`과
`scripts/build_windows_gpu_onefile.ps1`은 비공식 수동 Nuitka 도구로만
남긴다. 성공 여부와 무관하게 공식 릴리스 gate나 GitHub Release asset을
구성하지 않는다.

## 4. 커밋 규칙

커밋 제목은 아래 형식을 기본으로 사용한다.

```text
type(scope): summary
```

허용 타입:

- `feat`
- `fix`
- `docs`
- `chore`
- `refactor`
- `test`
- `ci`
- `build`
- `perf`
- `revert`

예시:

- `feat(batch): add one-page auto action`
- `fix(ocr): reuse page-local blk_list in batch cache writes`
- `docs(repo): define git and release rules`

## 5. 완료 조건

아래를 모두 만족해야 작업이 끝난 것으로 본다.

- 올바른 작업 브랜치에서 작업했다.
- `git status`에 의도한 변경만 남아 있다.
- 빠른 검증이 통과했다.
- UI 변경 시 번역 파일과 컴파일된 `.qm`을 갱신했다.
- 기능 단위 커밋을 만들었다.
- 브랜치를 원격에 push했다.
- 병합 대상 브랜치가 맞는 PR을 열었거나 갱신했다.
- Windows launcher/runtime 또는 pinned CUDA 의존성을 건드렸다면 `.venv-win`, `.venv-win-cuda13`과 여섯 개 BAT(`run_comic.bat`, `run_comic_cuda13.bat`, `setup.bat`, `setup_cuda13.bat`, `setup_full.bat`, `setup_full_cuda13.bat`)를 모두 검증했다.

## 6. 금지 사항

- `main`, `develop`에서 직접 작업
- 새 Git worktree를 만들어 작업
- 커밋 없이 장기간 변경 누적
- push 없이 기능 완료로 간주
- 서로 무관한 변경을 한 커밋/한 PR에 혼합
- 트래킹된 `.venv*`, `__pycache__`, 임시 DB, 캐시 파일 추가
- 트래킹된 폰트 바이너리 또는 루트 `fonts/` 디렉터리 추가
- 테스트 원본/결과 이미지, 로그, 압축 결과물, 실제 작품명/원본명, 사용자 로컬 절대경로 추가
- 번역이 필요한 UI 텍스트를 소스만 바꾸고 `.ts`/`.qm` 갱신 생략

## 7. 번역 규칙

사용자에게 보이는 텍스트를 바꾸면 아래를 반드시 수행한다.

1. 코드의 소스 문자열을 안정적인 `self.tr(...)` 또는 `QCoreApplication.translate(...)`로 유지
2. `resources/translations/ct_*.ts` 업데이트
3. `resources/translations/compiled/*.qm` 재생성
4. 최소한 다음 언어 세트 반영 확인
   - `ko`
   - `fr`
   - `zh-CN`
   - `ru`
   - `ja`
   - `de`
   - `es`
   - `it`
   - `tr`

번역 반영 명령:

```bash
python scripts/compile_translations.py
```

검증 전용:

```bash
python scripts/compile_translations.py --check
```

## 8. 로컬 Git Hooks

이 저장소는 `.githooks/`를 사용한다.

- `pre-commit`
  - 보호 브랜치 커밋 차단
  - 금지된 트래킹 경로 차단
  - 변경된 Python 파일 구문 검증
  - staged/unstaged 혼합 커밋 차단
- `commit-msg`
  - 커밋 제목 형식 검사
  - author, committer, contributor trailer의 AI 기여자 표기 차단
- `pre-push`
  - 브랜치 이름 검사
  - 잘못된 원격/업스트림 검사
  - 새로 push되는 커밋 범위의 AI 기여자 표기 차단
  - 빠른 검증 실행

초기 설정:

```bash
bash scripts/bootstrap_git_hooks.sh
```

이 설정은 로컬 Git 설정에 `core.hooksPath=.githooks`를 기록한다.

## 9. CI / CD 규칙

### CI

CI는 필수다. 다음 항목이 통과해야 병합 가능하다.

- 브랜치 이름 규칙 검사
- PR 대상 브랜치 흐름 검사
- PR/push에서 새로 추가되는 커밋의 AI 기여자 표기 검사
- `main` 문서 승격 allowlist 검사
- 저장소 위생 검사
- Python 구문/컴파일 검사
- 헤드리스 스모크 검사
- 합성 블록으로 OCR·배치 종료 판정을 검사한다. 원본을 보존한 페이지는 출력이 확인되면 완료로 기록하고, 필수 텍스트 누락은 실패로 기록한다.
- 번역 자산 검사

### CI evidence와 품질 검사

- CI 추가 품질 검사 비용은 5분 이내를 목표로 한다. 실제 실행 시간을 측정하기 전에는 이 목표를 보장값으로 말하지 않는다.
- Ruff는 `requirements-quality.txt`의 정확한 pin과 `ruff.toml`을 사용한다. 초기 E9/F lint는 변경된 Python 소스만 대상으로 하며 vendored/generated 경로는 제외한다. 저장소 전체 legacy 오류를 baseline으로 숨기거나 formatter 전체 적용으로 범위를 넓히지 않는다.
- report guard는 collection/finalization 성공, JSON·Markdown 존재, 모든 선행 job 결과, job summary, sanitized artifact와 SHA를 검증한 뒤 성공한다. publisher는 실제 `workflow_run.conclusion` 및 현재 열린 PR head/base를 artifact와 대조하고 stale 또는 비성공 completed report를 게시하지 않는다. comment 게시가 필요한 경우 기본 브랜치의 신뢰된 `workflow_run` publisher를 사용하고 PR 코드와 artifact 스크립트를 실행하지 않는다. `pull_request_target`은 사용하지 않는다.
- 정제된 report에는 Git SHA, event 종류, 고정 job ID와 결과, 생성 시각, 확인된 safe metric만 포함한다. argv, environment, raw output, 절대경로, 임의 텍스트를 복사하지 않는다. 측정 불가 값은 `null`과 상태·단위·source·reason으로 유지한다.

public/free 저장소의 ruleset은 보호 브랜치, PR 강제, 상태 체크, 태그 보호를 담당한다.
브랜치 이름 강제, 브랜치 계열별 base 브랜치 적합성, 금지된 tracked 경로, benchmark 전용 자산 분리, `main` 문서 승격 allowlist 검사는 로컬 훅과 CI 정책 스크립트가 계속 담당한다.
실제 import용 ruleset JSON은 `.github/rulesets/` 아래 파일을 기준으로 관리한다.

### CD

CD는 `main`에 포함된 `vX.Y.Z` 태그 기반 릴리스만 공식 경로로 인정한다.

- `develop`에서 충분히 검증된 변경만 `main`으로 승격
- release 후보는 `main` 승격 전에 Windows 로컬에서 deterministic
  launcher-source bundle과 두 launcher의 `COMIC_VERIFY_ONLY=1` 계약 확인
- `main`에 포함된 커밋에만 버전 태그(`vX.Y.Z`) 생성
- `main` 반영 후 Windows release-preflight CI로 같은 source bundle을 재현
- 해당 태그에서 launcher-source ZIP과 `SHA256SUMS.txt`를 GitHub Release
  자산으로 생성
- `develop`이나 feature 브랜치에 달린 태그는 공식 릴리스로 취급하지 않음
- 필요 시 `pre-release` 표기
- `hotfix/*`는 `main` 기준으로 처리 후 `develop`에 백머지

## 10. 브랜치 보호 설정 가이드

GitHub 저장소 설정에서 아래를 권장한다.

- `main`, `develop` 직접 push 금지
- PR 필수
- CI 체크 통과 필수
- force push 금지
- 버전 태그 보호
- 관리자 예외는 `hotfix` 절차에 한정
- public/free ruleset import는 `docs/repo/github-rulesets-public-free-ko.md`와 `.github/rulesets/*.json`을 기준으로 적용한다.

## 10-1. Main 문서 승격 정책

- `main`에는 운영 필수 문서만 허용한다.
  - 루트: `AGENTS.md`, `CLAUDE.md`, `README.md`, `README_ko.md`, `rules.md`
  - GitHub 운영: `.github/PULL_REQUEST_TEMPLATE.md`
  - 설치/운영: `docs/setup/quickstart*.md`
  - 제품 구조: `docs/architecture/codebase-map-ko.md`
  - 운영 문서: `docs/gemma/*.md`, `docs/hunyuan/*.md`, `docs/runtime/managed-llamacpp-only-ko.md`, `docs/runtime/obsolete-vllm-runtime-manifest.json`, `docs/repo/github-rulesets-public-free-ko.md`, `docs/repo/workflow-reporting-contract-ko.md`
  - 관리형 runtime: `hunyuanocr_docker_files/README.md`, `mangalmm_docker_files/README.md`, `paddleocr_vl_docker_files/README.md`, `paddleocr_vl_spotting_docker_files/README.md`
- `develop`에는 개발/감사/정책 문서를 허용한다.
- `benchmarking/lab`에는 benchmark 전용 문서를 허용한다.
- 아래 문서는 `main`에 올리지 않는다.
  - `docs/history/*`
  - `docs/i18n/*`
  - `docs/rendering/*`
  - `docs/repo/benchmark-branch-policy-ko.md`
  - `docs/repo/current-state-and-delivery-plan-ko.md`
  - benchmark/manual-review/dev-note 성격의 markdown
- 이 정책은 문서 설명만으로 두지 않고, `main` 대상 PR에서 changed markdown/doc path allowlist 검사로 강제한다.

## 11. 세션 종료 체크리스트

작업을 끝내기 전에 아래를 확인한다.

- 현재 브랜치가 유효한 작업 브랜치인가
- 의도하지 않은 변경이 없는가
- 커밋 메시지가 규칙에 맞는가
- 첫 push면 `git push -u origin <branch>`를 했는가
- 이후 push가 최신 상태인가
- Windows launcher/runtime 관련 변경이면 `python scripts/verify_windows_launchers.py`를 돌렸는가
- release/main 승격 후보이면 Windows 로컬에서 deterministic
  launcher-source ZIP·SHA·추출 후 두 launcher 무설치 검사를 통과했는가
- PR이 열려 있거나 최신 커밋이 반영되었는가

사용자가 명시적으로 `로컬만` 원한 경우에만 push 요구를 예외로 둔다.
