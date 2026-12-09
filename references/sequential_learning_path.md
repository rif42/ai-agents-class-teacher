# AI Mind Map — Sequential Learning Path (Agent → RAG → n8n Narrative)

Start: has heard of Python, never coded. End: can build, coordinate, ship, and maintain AI teammates.
Rule: one new mechanism per step. Each step reuses prior artifacts. `[R]` = recognition only (10-min look, know when to call a specialist, no challenge).

Ordering spine:
`terminal → python-basics → file-io/paths → json/schemas → git-basics → packages/docs → history/frameworks[R] → dev-loop/testing/tdd → ML-once → LLM-api/.env → stateless-messages → structured-outputs → context-size → LLM-intuition/arch[R] → context-engineering → benchmarks/costs → ReAct-loop → coding-tools → instruction-files → plan-mode → permissions → tool-contracts → MCP-expose → MCP-consume/tool-search → computer-use → tracing → SQLite → chunk/embed → RAG/parsing → measure/fix → systems-design → automate-vs-agent → local-LLM/GPU → webhooks/OAuth → n8n → triggers → frameworks[R] → evals → harness-comparison/memory → loop-vs-graph → multi-agent → subagents/worktrees → long-lived-agents → secrets/red-team/access-caps → docker/PaaS/cloud[R] → CI/CD → reliability/scaling[R] → capstone`

---

## Phase A — Hands on Basics

| Node | Why now | Do (goal→attempt→feedback→fix, ≤3 new verbs) |
| :--- | :--- | :--- |
| terminal | Can't run anything without it | `ls/cd/mkdir`, run `python hello.py`, read `stderr` + exit code. Artifact: setup note |
| basics of python | First code | vars, `if/for/def`, lists/dicts, `try/except`, read a traceback. Replace 1 Excel column. Artifact: script + error log |
| file I/O & paths | Bridges sheets/terminal to real scripts safely | `pathlib.Path`, read/write `.txt` and `.csv` cleanly without hardcoding paths. Artifact: CSV cleaner script |
| json + schemas | Dicts don't cross process boundaries | `json.loads/dumps` nested dicts/lists; validate keys/types/required on a spreadsheet-derived file. Artifact: validated JSON |
| git basics | Agents edit via diffs; safety net before changing code | `git init`, `status`, `diff`, `commit`, `.gitignore`. Artifact: local repo with 2 commits |
| python third party packages | Need `pip` before sklearn/HF/HTTP clients | `pip install`, `import`, venv, `requirements.txt`. Artifact: reproducible env |
| frameworks and programming languages `[R]` | Avoid framework-chasing | Library vs framework vs harness in one paragraph. No build |
| documentations | Practice = docs-first from here on | Find one function in official docs, use it. Artifact: doc link log |
| history and Overview of AI `[R]` | Map before territory | Rules→ML→DL→LLM→agents, one limit per jump. No build |
| dev cycle / software dev methods | Loop habit | Plan→build→run→check on one tiny task. Artifact: 1-page loop log |
| automated testing | Trust needs checks | `assert` + `pytest`, red→green once. Artifact: 5 passing tests |
| vertical tdd | One slice at a time | Write 1 failing test, then code, then pass. Artifact: slice + test |

---

## Phase B — Machine Learning once (judgment, not career)

| Node | Why now | Do |
| :--- | :--- | :--- |
| Feature engineering | Excel→columns bridge | Turn messy sheet into feature table. Artifact: feature CSV |
| regression and time series | Predict a number | Fit regression vs mean baseline. Artifact: score comparison |
| classification and clustering | Predict a group | Classify + cluster, show confusion/failure. Artifact: failure note |
| training methods | Score before trust | train/test split, overfit demo (more columns → worse test). Artifact: overfit plot/log |
| model exploration (huggingface) | Read, don't train | Read a model card, run `pipeline()` inference only. Artifact: card notes |
| COMPUTER VISION `[R]` | Images are arrays | What a vision model takes/returns, when you'd need it. No training |

---

## Phase C — How LLMs actually behave

| Node | Why now | Do |
| :--- | :--- | :--- |
| LLM API call + `.env` secrets | Need a live model before testing behavior; keep keys out of Git | Store API key in `.env` (in `.gitignore`), send one HTTP/SDK request with timeout. Artifact: 10-line caller |
| stateless messages | Experience zero memory first-hand | Build a 20-line terminal chatbot appending `system`/`user`/`assistant` to a Python list each turn. Artifact: chatbot + history list |
| structured outputs | Prose can't drive machines | Force strict schema-matching JSON from an error log (file paths + line numbers). Artifact: JSON extractor |
| context size | Window binds everything after | Count tokens, reproduce lost-in-middle, truncate. Artifact: truncation helper |
| Neural Network and setting weights `[intuition]` | Demystify "learning" after seeing live model outputs | Weights = knobs, training = turning knobs. Predict-then-run tiny net |
| transformers and attention `[intuition]` | Why prompts and context position matter | Attention as lookup, next-token prediction. No math |
| basics of LLM architecture (dense, moe, looped) `[R]` | Name the menu | One-line tradeoff per arch. No build |
| context engineering | Truncate is not a strategy | Summarize-at-threshold (>10k msgs) + prune stdout + lazy-load files. Artifact: compaction helper |
| LLM benchmarks and costs | Start the cost log here, keep to capstone | tokens×price + latency per call. Artifact: cost/speed log v1 |

---

## Phase D — Agents first (meet the teammate & hit context/hallucination limits)

| Node | Why now | Do (goal→attempt→feedback→fix, ≤3 new verbs) |
| :--- | :--- | :--- |
| ReAct loop | Core loop behind all harnesses; introduces an acting teammate | Hand-build: `while tool_use:` + max-steps + stop. Fix one file bug. Artifact: loop + trace |
| coding tool primitives | A loop without hands can't act | Equip the loop with `grep_search`, `edit_file` (surgical diff vs overwrite), `run_shell` (persistent session). Artifact: 3-tool loop |
| repo instruction files (`CLAUDE.md` / `AGENTS.md`) | Agents need workspace rules before planning/editing | Layer global user rules + repo-level instruction file (`CLAUDE.md` / `AGENTS.md`) enforcing project style/test commands. Artifact: instruction file |
| plan mode (research → approve → execute) | Plans are reviewable, diffs aren't | Two-phase: Markdown implementation plan first, wait for approval, then edit. Artifact: approved plan + diff |
| permissions (read-auto, destructive-asks) | One blast radius per verb | Tiered gate: auto-approve read/grep, prompt on `rm`/`git push`; injection filter at the gate. Artifact: permission policy |
| skills | Reuse without re-prompting | Turn one trusted routine into a skill. Artifact: skill file |
| tool contracts | Unvalidated args become real-world effects | Define one tool with a schema; reject bad inputs before they run. Artifact: validated tool |
| acp and mcp | Standard plug | Expose one tool as MCP server, inspect messages. Artifact: MCP server + log |
| consume MCP servers + tool search | Schemas flood the window past N tools | Connect one local MCP server (fs/SQLite/browser); dynamic tool search so only relevant schemas load. Artifact: MCP client log |
| computer use | Highest-risk tool, gated | One click/type behind approval + dry-run. Artifact: gated demo |
| tracing | Expose hallucinations, wrong lookups, and context bloat in the loop | Log step-by-step spans (prompt, tool args, stdout, tokens, latency); find where context bloats or facts get guessed. Artifact: trace log |

---

## Phase E — Grounding & memory for the agent (SQLite & RAG to fix context/hallucination)

| Node | Why now | Do |
| :--- | :--- | :--- |
| SQLite + SQL | Agent guesses or stuffs rows into context instead of querying | `SELECT/WHERE/LIMIT` on one `.db`; expose as `query_db(sql)` to the agent. Artifact: 5 checked queries |
| chunk + embed | Docs don't fit the context window | Fixed-size chunk + overlap → `embed()` → top-k cosine. Inspect chunks by hand. Artifact: chunk log |
| RAG + doc parsing | Ground answers so the agent stops fabricating facts | Retrieve → answer with `[doc:chunk]` per claim; verifier rejects uncited, says unknown when absent. Artifact: cited Q&A |
| measure + one fix | Fix retrieval failures with numbers | Reproduce 1 hallucination / wrong-chunk / lost-middle failure; try one change (size/overlap/top-k/filter), before/after hit-rate + cite precision. Artifact: delta table |
| systems design | Wire loop, DB, retriever, and tool boundaries cleanly | One page: boxes+arrows showing model, DB, retriever, and tool boundaries after hitting real loop/context limits. Artifact: architecture diagram |

---

## Phase F — Automate or agent? (n8n contrast & deterministic boundaries)

| Node | Why now | Do |
| :--- | :--- | :--- |
| what to automate | After feeling agent overhead/drift on rigid tasks, choose the right control plane | Decision table: rule vs workflow vs agent vs no-AI + rough $. Artifact: 3-row table |
| local LLM + GPU | Decide where the model runs | VRAM math, run one local model via Ollama+GPU, compare vs API cost. Artifact: GPU cost row |
| webhooks, OAuth & external APIs | Teammates integrate with external SaaS and event triggers | Receive one webhook + call one external API using OAuth scopes/consent; stream tokens via SSE; handle rate limits. Artifact: connected webhook tool |
| n8n and self hosting | Prove not everything needs an agent loop: deterministic path first | Build an `n8n` workflow for a fixed/repeatable process + error branch + schedule; compare predictability/cost vs the agent loop. Artifact: running workflow |
| JEV | One more real trigger | Connect JEV as event source/sink (owner defines contract; if unavailable, substitute one webhook tool — keep single-tool scope) |
| langchain? | Framework decision | Why we hand-build first; adopt only if measured. No new build |

---

## Phase G — Measure, compare & coordinate

| Node | Why now | Do |
| :--- | :--- | :--- |
| evals (one suite that grows) | Lock in gains across agents, RAG, and workflows with numbers | Write ~20 hand-written cases + one AI-grade check; record pass rate. Grow from error log; compare two models/prompts; turn red-team/live failures into regression; rerun in CI. Artifact: eval suite + pass-rate log |
| mainstream vs specialized harnesses | Choose by numbers using your evals | Same task on Codex/Claude vs niche; keep logs. Artifact: harness comparison |
| memory & hardware caps | Cross-session state + local limits | Persistent memory/knowledge items across sessions; never-store list (secrets/PII out of prompts/logs); note RAM/VRAM cap. Artifact: memory policy + never-store list |
| loop → graph (only if it earns it) | Graphs add power + complexity | Rebuild the loop as a graph where it helps; keep only if pass-rate/$ wins. Artifact: loop-vs-graph numbers |
| multi agent setup and roles | Split only if it earns it | Planner→doer→reviewer vs single; keep iff pass-rate/$ wins. Artifact: 1-vs-N numbers |
| subagents + worktrees + async runs | Parallel edits share one context otherwise | Spawn a read-only subagent for research while main keeps clean context; isolate parallel edits via `git worktree`; background/cron runs. Artifact: subagent report |
| long lived agents | Time is a failure mode | Background run + poll + idempotency key + resume. Artifact: overnight job log |

---

## Phase H — Survive production

| Node | Why now | Do |
| :--- | :--- | :--- |
| secrets + data audit | Leaked keys/logged PII turn demos into incidents | Audit `.env`/secrets; keep personal/client data out of prompts/logs/traces. Artifact: audit note |
| red-team (injection + misuse) | Adversarial inputs are production reality | Red-team incl prompt injection + misuse on the running system; log what broke. Feeds the eval suite. Artifact: break log |
| access re-check + spend cap | Bound the blast radius before live | Re-check every tool's access (least-access); set a hard spend cap. Artifact: access list + cap |
| docker | Ship clean | Containerize teammate, prove host untouched. Artifact: image |
| PaaS | One live URL | Deploy to Render/Streamlit, secrets on host. Artifact: live link |
| cloud infra `[R]` | Know the floor | Regions/zones/managed DB in one paragraph. No build |
| CI/CD | Check every push | Run tests+evals on push. Artifact: green CI |
| reliability | Production breaks | Retries/backoff/timeout, compensation on partial failure. Artifact: chaos note |
| scaling `[R]` | Many users change math | Horizontal vs vertical, what breaks first. No build |

---

## Phase I — Capstone: scope, build, prove, hand over

| Node | Why now | Do |
| :--- | :--- | :--- |
| scope + baseline | No baseline = no verdict | Scope whether to build at all; pass criteria, rough running $; measure + time the manual way. Artifact: scoped plan + baseline |
| build slices | Peer eyes + logs beat heroics | Walking-skeleton core flow; stand-up + peer review; demo mid-week → fix list ordered by evals/cost; freeze scope around the working core. Artifact: core + fix list |
| ship for someone else + real-user test | Private demo is not proof | Deploy once (container first, idempotency key on scheduled runs, secrets on host); a classmate does the real task; measure vs baseline. Artifact: live link + result note |
| handover + keep running | Unowned systems rot | One-page harness note (model/loop/tools/permissions/checks) + README + plain-language write-up (limits/cost/escalation); rehearse → demo; name owner, cost watch, eval reruns, kill rule. Artifact: README + keep-running plan |

---

### What Changed for the `Agent → RAG → n8n` Narrative
* **Phase D (Agents first):** Introduces the acting teammate via the `ReAct loop`, coding tools, instructions, permissions, MCP, and `tracing`—setting up real context overflow and hallucination pain points.
* **Phase E (RAG & SQLite second):** Brings in `SQLite`, `chunk + embed`, `RAG`, and `measure + one fix` specifically as remedies for context limits and grounded answers, followed by `systems design` once the pieces exist.
* **Phase F (n8n third):** Uses `what to automate` and `n8n` right after external triggers/APIs to prove when a deterministic workflow beats an agent loop.
* **Phase G (Measure & coordinate):** Puts `evals` right after the `Agent → RAG → n8n` contrast so learners can benchmark all three approaches before scaling into graphs, multi-agent setups, and long-lived runs.