# Changelog

All notable changes to Mimic. Versions follow [Semantic Versioning](https://semver.org).

## [Unreleased]

## [1.3.1] - 2026-12-29

### Security
- The dashboard only answers to this computer: a request whose `Host` is not `localhost`,
  `127.0.0.1` or `::1`, or a state change or WebSocket coming from another site's page, is
  refused (DNS-rebinding protection, #16). Other host names can be allowed with
  `MIMIC_ALLOWED_HOSTS` (the Docker setup allows `mimic` for Prometheus).

### Fixed
- A model that never finishes its answer no longer holds a document for hours: each answer
  has a total deadline (`MIMIC_READ_TIMEOUT`, 300 s), and in the dashboard a document that
  cannot be read is shown with empty fields to type or skip instead of stopping the batch (#17).
- The done screen's time per invoice now counts reading as well as entering, and shows both
  ("13 s per invoice: 8 s to read, 5 s to enter") (#18).
- Opening the dashboard long after a run (15 min) starts on the drop zone instead of the old
  "All done" screen (#21).

## [1.3.0] - 2026-12-29

Every number now says how sure it is, Mimic is measured on bad documents, and it runs like a
service: one `docker compose up` with the GPU, metrics in Prometheus, a Grafana dashboard.

### Added
- **95% confidence intervals** on every benchmark (`eval`, `receipts`, `compare`, `robustness`):
  bootstrap resampled by document, printed next to each headline number and saved in the
  reports (and in MLflow, as `ci95.*.low` / `high`).
- **Paired model comparison**: `mimic extract compare` scores every model on the same documents
  and says if its difference with the first model is real or could be luck.
- **`mimic extract robustness`**: the same invoices (or `--receipts N` real receipts) blurred,
  tilted, dark, compressed, shrunk and noisy, at two strengths; fields right with their
  interval, the drop against clean pages, and the share of mistakes still flagged. Saved as
  `reports/robustness_*.md`, `.json` and an `.svg` chart.
- **Schema checks**: answers are asked for through a stricter JSON schema (no extra keys,
  confidence between 0 and 1); every benchmark counts the answers that still broke it.
- **Prometheus metrics** at `/metrics` (no new dependency): invoices by outcome, time per
  invoice and per read, values sent to a check, values corrected by field, agent steps by
  strategy and healing, checker precision in use, drift (PSI), models in use.
- **Docker**: a `Dockerfile` (dashboard, demo app, headless Chromium) and a `docker-compose.yml`
  with Ollama on the NVIDIA GPU, Prometheus and a provisioned **Grafana** dashboard. CI builds
  the image and checks that `/metrics` answers inside it. Postgres moved to the `postgres`
  profile (`docker compose --profile postgres up -d db`).
- **"Send all the rest"**: at the send step, one click sends this invoice and every next one
  (each is still filled for you to see, and duplicates or missing values still stop).

### Fixed
- Small models (qwen2.5vl:3b) no longer lose whole receipts: text values are capped in the
  schema (they copied the letterhead into "vendor" until the answer was cut off), a model that
  loops (`token repeat limit reached`) gets one more try, company registration numbers such as
  `(519537-X)` are removed from supplier names, and a lone `Invoice` before a number is dropped.
- Every file Mimic writes or reads is UTF-8, also on Windows: a cassette recorded there (with
  `é` in a supplier name) could not be replayed. Cassettes are now pure ASCII, and old ones load.
- Benchmarks report the median (and p95) time, so one stuck call no longer skews the average.
- On a phone, the top bar no longer runs off the screen, and the Excel / email buttons wrap.
- With Ollama off, a run said `ConnectError: [Errno 111]`; it now says Ollama is not running
  and how to start it, and a **Back** button returns to the start page.
- A model name that is not installed now points to Settings > Models.

## [1.2.0] - 2026-12-29

Mimic learns from the people who use it, knows which of its readings to doubt, and cannot get
worse without the build failing. Invoices can also come straight from email. (1.1.0 was never
published on its own: its changes, below, ship with this version.)

### Added
- **Supplier memory** (retrieval-augmented reading): every invoice a person approves is kept
  with an embedding of who sent it (`~/.mimic/memory.jsonl`). The next document from the same
  supplier is read again with those approved invoices as worked examples, and a supplier name
  read with a letter wrong takes the approved spelling. Measured with
  `mimic extract receipts --memory` (each receipt is learned only after it is read).
  `MIMIC_MEMORY=false` turns it off.
- **Field checker**: a model (XGBoost, compared with logistic regression and the old rule)
  trained on Mimic's own mistakes predicts which values are wrong, and decides what a person
  must check instead of the fixed "confidence below 0.6" rule. Benchmarks now collect labelled
  rows (`reports/field_features.jsonl`); `mimic extract checker` trains it with grouped
  cross-validation and compares everything at the same review budget; versions are registered
  in MLflow as `mimic-field-checker`.
- **Quality gate in CI**: `mimic extract eval --record tests/cassettes/<name>.json` saves the
  real model's answers on a GPU; CI regenerates the documents and replays them, and the build
  fails if reading accuracy drops below what was recorded.
- **Invoices from email**: drop `.eml` or Outlook `.msg` files (the invoice attachment is kept,
  or the body when the invoice is written in it), or "Get invoices from my email" (Gmail with
  an app password, or any IMAP server; read-only, the password is never saved).
- **Your forms** in Settings: rename or delete a learned form.
- Scanned TIFF invoices (all pages read like a PDF).
- **Choose the Ollama models** in Settings > Models: the dashboard lists the models installed,
  only vision models for documents, and the choice is saved (`~/.mimic/models.json`; the
  `VISION_MODEL` and `PLANNER_MODEL` variables still win).
- **`mimic extract compare --models a,b`**: the same benchmark on several models, with
  accuracy, time per document and errors by field side by side
  (`reports/model_comparison.md`), each run tracked in MLflow.
- **Continuous learning**: every value a person approves or corrects becomes a labelled row
  (`~/.mimic/corrections.jsonl`). Every 60 values a new checker is trained in the background
  and replaces the one in production only if it catches more mistakes on the newest corrections
  at the same review budget (champion/challenger).
- **Why a value is flagged**: the checker names its reasons ("not found in the text", "the two
  reads disagree") and its scores are calibrated (Platt scaling, with ECE and Brier score in
  its evaluation), so "may be wrong (70%)" means about 7 in 10.
- **Model health** page (pulse button): corrections by field and supplier, how many mistakes
  the checker flagged in real use, drift of new documents against what it learned from (PSI,
  shown once there are 100 values on each side), and the retraining history.

### Changed
- The field checker keeps the method that catches the most mistakes (logistic regression,
  XGBoost or the old rule) instead of always using XGBoost, and is promoted only if it beats
  the rule.
- Supplier memory only re-reads the values the checker doubts, so a correct reading is never
  changed by a similar supplier.
- A model answer cut off mid-JSON is retried once instead of stopping the benchmark.

## [1.1.0] - 2026-12-29

Mimic becomes a tool an accountant can use alone: install with one command, drop invoices,
check each one, and hand over an Excel file and an approval email.

### Added
- **One-command install**: `install.ps1` (Windows) and `install.sh` (macOS, Linux) install uv,
  Mimic and Ollama, then open Mimic. `mimic start` downloads the agent's browser the first time.
- **`mimic start`**: checks the computer, downloads the models the first time, starts the demo
  app with its invoice form already learned, and opens the dashboard. Falls back to the
  built-in database when Postgres is not answering.
- **New dashboard**: one screen at a time (drop invoices, check each one beside the live
  browser, done), values editable in place, a queue of invoices, settings and activity in a
  side panel, a green logo, light and dark mode.
- **Teach a form from the dashboard** (the + button): fill one invoice in the window that opens,
  press Finish; each step shows up live.
- **Stay signed in**: the app's sign-in from teaching is kept per form (`~/.mimic/sessions`,
  this user only) and reused by every run; "Sign out of this form" in Settings forgets it.
- **Download Excel** after a batch: one row per invoice, with the values, the status and what
  you corrected. **Email for approval**: a draft .eml with the summary, the total and the Excel
  attached, ready to send from Outlook or Mail.
- **Audit log**: every decision (who, when, which invoice, what was corrected) appended to
  `~/.mimic/audit.jsonl`.
- **Duplicate check**: an invoice already entered (same form, vendor and number) is flagged
  before it is entered again (`~/.mimic/entered.jsonl`).
- **Visible cursor**: a pointer glides to each field, ripples on clicks and types a few letters
  at a time (`--cursor`, `MIMIC_CURSOR=true`, on by default in the dashboard).
- **Invoices in more shapes**: multi-page PDFs, phone photos stored sideways, spreadsheets
  (.xlsx, .csv), HTML and text invoices, and emails with no attachment (the body is read).
- **A harder benchmark** in `sandbox/data/documents-hard`: two-page invoices, French invoices
  with TPS/TVQ, sideways photos, spreadsheets and email bodies.
- A user guide for non-developers: `docs/GUIDE.md`.

### Improved
- Reading: 50/50 demo invoices and 30/30 hard invoices fully right on a 7B model; 97.3% of
  fields on 50 real scanned receipts (SROIE), unchanged.
- The final total, not the subtotal or a tax line, is taken ("Total incl. GST" counts, "excluding
  GST" does not).
- Spreadsheets and email bodies are read by the text model; categories are chosen from the line
  items and the seller.
- A name misread by a letter or two ("RIDEKO" for "RIDECO") takes the spelling printed on the
  document; vendor names drop a trailing desk ("Hydro Services billing team").
- Ollama gets an 8192-token context (`OLLAMA_NUM_CTX`) so two-page invoices fit, and its errors
  now say why instead of a bare 400.
- `mimic extract eval` starts the demo app itself, keeps going when one document cannot be read,
  and stacks pages into one picture for models that take a single image.
- MLflow telemetry is off by default: nothing leaves the machine.

### Fixed
- Approve never sends a plan with an empty value: Mimic asks for it instead of skipping the
  invoice silently. "Approve all" stops on an empty value or a duplicate too.
- A text field that is not printed on the document is left empty for you to type, instead of a
  value the model made up.
- The results line counted skipped invoices as successes ("100%"); it now says "1 of 3".

## [1.0.0] - 2026-11-21

The first complete version: learn a task from one demo, run it on spreadsheets or documents,
chain skills across apps, approve everything from a live dashboard, and track every model
with MLflow. Every number in the README comes from a measured run; the failure-risk results
were measured again for this release.

### Changed
- Failure-risk model retrained on 1 938 steps (12 runs) and tested again on 50 flaky tasks:
  83% fewer failed actions than no mitigation, 58% faster than fixing every step, 90% of
  tasks done (96% when every step is fixed). The README shows these numbers, not the old ones.

### Added
- MLflow tracking and model registry (`pip install "mimic-agent[mlflow]"`): `mimic risk train`,
  `mimic risk evaluate`, `mimic matcher train`, `mimic extract eval` and `mimic extract receipts`
  log their parameters, metrics and files; trained models are registered as versions and Mimic
  loads the one with the `production` alias (the first version is promoted by itself).
  `mimic models` lists versions with their metrics, `mimic models promote KIND N` switches,
  `mimic models ui` opens the MLflow UI. Runs live in `~/.mimic/mlflow.db` or on any server
  (`MLFLOW_TRACKING_URI`); `MIMIC_TRACKING=off` turns it off. `mimic doctor` shows it.
- Workflows in the dashboard: choose "Run: Workflow" to start any workflow file found in the
  current folder, `workflows/` or `examples/`. Each email's plan is shown skill by skill (values
  read, flags, skills skipped by a rule and why); approve, skip, approve the rest, pause or stop
  from the page, and every skill's steps are streamed live. `GET /api/workflows` lists them.
- `mimic extract receipts --n N`: benchmark on real scanned receipts (ICDAR 2019 SROIE,
  downloaded at run time), scoring store name, date and total, with every mistake in a CSV.
  On 50 receipts with 7B models: 95.3% of fields right before this release, 97.3% after.
- Scans and photos (no text layer to check against) are read twice, worded differently and at
  another resolution; fields where the two readings disagree are flagged for review
  (`DOUBLE_CHECK_SCANS=false` to turn it off).
- Dates as printed on real receipts: two-digit years (12-01-19), month names in English and
  French (28 MAR 18, 15 janv. 2026), compact dates (20180304). 626 of 626 SROIE dates now parse,
  up from 463.
- `mimic skills edit`: fix a value, remove a step, turn a step into an input, rename inputs,
  change the description, interactively or with flags; every edit is checked, and the previous
  version is backed up. `mimic skills export` / `import` to share a skill or undo an edit.
- Model profiles picked from the hardware: 7B models with a GPU or 16 GB+ of RAM, 3B models
  ("light") otherwise; `MIMIC_PROFILE=auto|standard|light`.
- `mimic doctor` shows the hardware and the profile it chose, warns when models are too large
  for the machine, and `mimic doctor --pull` downloads the missing models.
- Document reading: labels printed before identifiers ("No.", "Ref #", "Facture n°") are
  removed; an identifier misread by a digit is repaired from the PDF's own text when exactly one
  printed token matches. Measured on the 50 demo invoices: 7B models 99.2% of fields right
  (96% of documents), 3B models 98.4% (92%, up from 6%), every error flagged in both cases.

### Fixed
- A workflow whose app is not running now stops at once with "Nothing answers at …, start the
  app first", instead of failing on every email; the dashboard shows the run's notes (rules,
  dropdown choices that could not be read).
- Workflows with a skill learned before 0.3 (no start address saved) stopped on "Cannot
  navigate to invalid URL"; they now start on the sandbox, like `mimic run`. The dropdown
  choices of such skills are read from the live app, so a document's text is matched to a real
  choice instead of being typed as free text.
- `mimic workflow check` (and starting a workflow from the dashboard) now refuses a workflow
  whose `with:` gives an input the skill does not have, or uses a `{field}` nothing provides,
  and says how to fix it (`mimic skills edit SKILL --rename OLD=NEW`, or the closest field).
  Before, every email failed at run time.
- `mimic record` says to start the app first instead of a long traceback when nothing answers.
- A one-character demo value (for example "X") was kept as literal text in the learned
  confirmation, so a replay whose value was different failed its check. Short demo values now
  match any word in their place.
- The dashboard showed step results against the wrong row when a skill's steps were not
  numbered from 0.
- An identifier read with a missing digit passed the PDF text check because it was part of a
  longer printed number; the check now needs the whole word.
- `mimic doctor` says when VISION_MODEL / PLANNER_MODEL in .env override the chosen profile.
- `mimic extract eval` warns clearly when dropdown choices cannot be read from the app.

## [0.3.0] - 2026-11-20

### Added
- WorkSuite sandbox: a mailbox (supplier emails with invoice PDFs, replies) and an approvals app.
- Workflows (`mimic workflow check | run`): chain skills across apps for every email or row;
  read attachments; `if:` conditions in plain words, translated into checked rules; one plan
  per email; every step verified with its own confirmation.
- Messages with email addresses or links are recognised as varying in success signals.
- New actions: checkboxes, radio buttons, Enter in a field, file uploads, multi-page flows.
- Success signal learned from the end of the demo (final page + confirmation message); runs are
  graded with it on any site.
- Excel / CSV input with your own column names; a results file per run; `--only-failed` retries.
- Steps on pages the app skips (already signed in) are skipped.
- Real-app test and benchmark on a stock Django admin: 30/30 rows saved correctly.
- The fine-tuned element matcher is published on the Hugging Face Hub and downloaded on first
  use; `mimic matcher push` publishes your own, with a model card.
- CI on Linux, Windows and macOS; releases published to PyPI by GitHub Actions.

### Fixed
- Labels without `for`, fields named by a `<fieldset>` legend, buttons written as
  `<input value="Save">`, dropdowns whose label differs from their value.

## [0.2.0] - 2026-11-19

### Added
- `pip install mimic-agent` and a single `mimic` command, with `mimic doctor`.
- SQLite storage by default (no Docker); Postgres + pgvector as an option.
- Passwords and other secret fields are never recorded.
- Live dashboard (`mimic serve`): streamed agent browser, approve / edit / skip / pause.

## [0.1.0] - 2026-11-17

### Added
- Learn a web task from one demonstration, replay it on a batch, review each plan.
- Self-healing with memory, embeddings, a fine-tuned matcher and a vision model.
- XGBoost failure-risk model; reading inputs from invoice PDFs.
