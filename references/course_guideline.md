# Course Guideline (3 levels)

Reference pattern: existing course days in this repo (lecture notebook + challenges + closer). Concrete day names and file paths in earlier drafts were illustrative only — substitute the current course's stack, language, and tooling. Author source files; platform-exported wrappers (if any) are never hand-edited.

Source outline: `<course-outline>.md` (topics list). Source material: `<research-pack>` per topic where available.

---

# Level 1 — Course: how the course behaves

Course-wide rules. Every lesson and every component obeys these.

## 1.1 Teaching stance

- **Small experiments, not long lectures.** Each day introduces one idea, then the student runs it within minutes (e.g. edit → refresh → observe, or edit → run → read output).

- **Two ways to test, stated up front.** Never "just trust it": every challenge pairs a visible interactive check (observe the behavior or output) with a rerunnable automated check (test command or script).
- **Configure, don't rebuild.** Start from the course boilerplate or an existing platform or tool, not a from-scratch build — same spirit as using a prepared repo or harness instead of hand-rolling test setup.
- **Own the work.** The student must be able to re-run, point at the diff, and explain each change in one sentence. Where an assistant or tool drafts, the student disposes: accept or reject with reasons.
- **Disclose AI use (if AI tools are part of the course).** From Day 1: state what the assistant drafted vs what the student checked — in proposals and in delivery alike.
- **Preview tomorrow once per day.** One challenge uses the next lesson's concept with the new syntax pre-given and marked ❗don't change. The student reads and uses it before ever writing it.

## 1.2 Course shape

The course will take around 9 weeks

There will be project week for the last 4 weeks or 2 weeks depends on later discussions

per day there will be 1 lecture, a reading list reference that student can read more to gain extended understanding beyond the lecture, 3-5 challenges, and a tiny quiz/open discussion at the end of the day to recap everything

everything will be hosted on a git repo.

admins will upload to it, students will fork it, and pull from it to do challenges and submit automated test results

## 1.3 Repos, layout, and daily flow (course-wide)
+
+Two repos: `student` and `teacher`. Students only ever see `student`.
+
+- `student` (teacher-owned, forked by students): everything the student needs — lecture notebook, challenges, tests, references, quiz prompt. No solutions, no keys, no lecture-notes.
+- `teacher` (private, teachers only): mirrors `student` day-by-day plus `lecture-notes/` (lecture + extended notes for class engagement), `challenge-keys/`, and quiz answers. Never shared, never forked by students.
+
+### Layout of `student`
+
+```text
+student/
+  README.md                        # one-time setup + the daily loop (below)
+  dayNN-<slug>/
+    lecture/                       # student notebook, outputs cleared, keys commented out
+      references/                  # reading list for the day
+    challenges/
+      challenge1/INSTRUCTIONS.md + test/   # README + starter code + tests + run command
+      challenge2/INSTRUCTIONS.md + test/
+    quiz.md                        # student prompt only (answers live in teacher)
+```
+
+### Layout of `teacher`
+
+```text
+teacher/
+  dayNN-<slug>/
+    lecture-notes/                 # lecture + extended notes, engagement script, gotchas, doc pointers
+    challenge-keys/
+      challenge1/                  # solution diff, never pasted to students
+    quiz-answers.md                # answers + pointers (e.g. "→ Lecture §N, Challenge 0M")
+```
+
One folder per day, released as a unit — a single pull delivers that day's lecture, challenges, references, and quiz together.


### Teacher flow: publish and update via git

- Future days are drafted off-main (`draft/day-NN` branches, or inside `teacher`). `main` always equals "what students should have right now."
- Release a day: merge that day's folder to `main`, tag it `day-NN`, announce "pull now." Students who pull get exactly today's material — no spoilers for later days.
- Update or fix: commit to `main` (small hotfix) or merge a `fix/day-NN-...` branch, then announce "pull again." Never rewrite a released day's starter files in place in a way that conflicts with student work — fixes are additive (new hint, looser test, extra file), and the announcement says what changed.
- Lecture fixes follow the same path: edit the notebook, clear heavy outputs, merge, announce.
- Check progress: read `teacher/progress/<day>.md` or the check Action summary; spot-check greens via the fork diff — one sentence per change + AI disclosure.


### Student flow: pull, work, test, submit

One-time setup: fork `student`, clone the fork, add the teacher repo as `upstream`, follow `README.md` (install, credentials in `.env` which is git-ignored — a `.env.example` is committed).

Every day, in this order:

1. Attend the lecture (notebook already on disk from the morning pull, or presented live).
2. Pull today's material: `git pull upstream main` (then `git push origin main` to keep the fork in sync).
3. Work the challenges in order (Ch01 → Ch02 → Ch03): edit only the starter files, never the tests.
4. Run the day's tests locally until green (the challenge README names the exact command).
5. Commit and push to the fork: `git add -A && git commit -m "day-NN: <what is done>" && git push origin main`.
6. Submit: `git push origin main` — no PR. Submitted = pushed to the fork; proof is the checker verdict in `teacher/progress/<day>.md` (or the check Action summary).

Late or absent students check out the tag (`git fetch upstream --tags && git checkout day-NN`) to reproduce exactly what the class had that morning, then work forward from there.

### Test and submit contract

- Local first: every challenge README states its run command and what passing looks like. The tight loop is edit → run → read output, under a minute.
- Poller second: every 30 min (plus manual dispatch) `teacher/scripts/check-progress.sh` clones each fork clean, checks the fork's `test/` tree-sha equals the upstream `day-NN` tag, and runs `bash test/run.sh` per challenge. Matching tree-sha + green in that clean checkout = finished — no PR, no per-push CI.
- Keys stay local: tests that need credentials skip gracefully without them (or run against recorded fixtures); nothing requiring a secret ever blocks the rest of the suite, and `.env` is never committed.
- Submitted means: code pushed to the fork + checker GREEN for the day in `teacher/progress/`. Teacher review (fork diff read, one-line explanation per change + AI disclosure) happens off-PR.

## 1.4 Course-wide definitions of done

- **Every day ends committable.** "Make checks green, then commit and push." Each day ends with one artifact in git (sheet, diagram, log, config, demo, write-up — named per lesson).
- **Images are local assets** (`assets/...png`), never hotlinked except GIF demos; screenshots show the exact end state.

## 1.5 Deliberate practice — the course-wide operating loop

Deliberate practice here means a systematic, highly structured, goal-oriented method that continuously pushes the student just beyond their current ability. Every part of the course breathes it: each component states a goal, demands an attempt, returns fast feedback, and points at the exact fix.

- **Goal → attempt → feedback → fix, everywhere.** Lectures end with `Your turn!` / `🤔` prompts; challenges give visible output plus a rerunnable command with a loop under 60 seconds; quizzes map every miss back to one lecture section. Nothing says "just trust it".
- **Rehearse before extending.** Each lesson opens with a short rehearsal section that re-does yesterday's core skill in today's context before introducing the new knob.
- **One new knob per challenge.** Each challenge reuses prior mechanics; the only new logic is the one new operation, flag, or parameter. Budget: vary exactly one thing while everything else is rehearsal.
- **Decompose, model, wire incrementally.** The supervised-session template: `Break down the problem` into a numbered plan (5–8 steps), then one section per step, each ending with the code wired into the running whole, closing with a completion marker. Supervised or checkpoint sessions keep this shape; checkpoints replace code steps where appropriate.
- **Carry the artifact forward.** Multi-part work splits across days, and each later part starts with "copy your prior artifact forward" before adding the new layer. Each day starts from yesterday's artifact, never from blank.
- **Stretch without blocking.** Every day ships an `Optional` challenge. Comfort-zone work is required; beyond-comfort work is available and never on the critical path.

## 1.6 Balanced learning curve — one small step at a time

Progression is always one small step further, never a jump. Motivation comes from steady green, not from heroic leaps.

- **Challenge set, fixed roles.** 1–5 challenges per day, prefer ≤3; an Optional stretch sits outside the count. Ch01 familiarization: same sandbox as the lecture, goal is syntax + docs fluency, minimal newness. Ch02 extension: one new knob, guided but requires reading docs. Ch03 (and 04–05 if used): integrative and independent — the student explores new concepts, docs, and code by themselves to accomplish something visible; the tomorrow-preview (pre-given, ❗don't change) lives in the last numbered challenge or the Optional. Order: familiarize → extend → prove.
- **New appears as read-only first.** The previewed concept ships pre-written and untouchable; the student reads and uses it before ever writing it.
- **Cap newness per lesson.** Max three new verbs, methods, or parameters per day; Challenge 01 needs no new tooling; any new tooling gets an isolated `Setup` section. If a lesson needs more, split the lesson.
- **Trace every goal.** Each of the day's 3 goals maps to at least one challenge plus one closer question. No orphan goals, no surprise content in the closer.

---

# Level 2 — Lesson: one stop inside the course

One lesson = one day = one topic from the course outline. This level defines what the student learns that day and how the pieces fit together. (The §2.2 map below is a per-course placeholder — fill it in the course's own outline file; keep only the column structure here.)

## 2.1 Lesson anatomy

Every lesson has the same skeleton, in this order:

1. **Recap opener (5–10 min).** Redo yesterday's core move in today's context, using yesterday's artifact. Not a summary slide — a re-do. Day 1 has no prior day in the course, so its recap is the bridge from assumed prior knowledge (e.g. a familiar construct mapped to the course's first new construct).
2. **Goals (3 bullets max).** Each bullet carries all three, in one line each:
   - `What:` the capability plus the mental model that sticks (e.g. name the mechanism, not just the action).
   - `Why:` the reason this day exists in the arc of the course (e.g. what later work is impossible without it).
   - `How:` the lecture section plus the challenge numbers that prove it (e.g. Lecture §2 → Ch 01–02 → artifact committed).
   - Example goal: "What: call the tool through the UI and through the API and say what each part did. Why: every later decision in the course assumes control of the raw interface. How: Lecture §1 + Ch 01 → logged call committed."
3. **One lecture**
4. **A challenge set** (1–5 challenges, prefer ≤3, + Optional): Ch01 familiarization (close to the lecture, syntax + docs fluency) → Ch02 extension (one new knob, guided doc-reading) → Ch03+ integrative and increasingly independent (student explores new concepts, docs, code to accomplish something visible). The tomorrow-preview (pre-given, ❗don't change) goes in the last numbered challenge or the Optional.
5. **One open quiz** or open discussion (Level 3 components) that closes the day

## 2.2 Lesson map — continuity chain plus artifacts (per-course placeholder)

One row per day. Read each row as: yesterday's artifact → today's short re-do → the single new knob → why the course arc needs it → how lecture, challenges, and closer prove it.

| Day | Builds on (prior artifact) | Recap opener (≤10 min) | Delta — one new knob | Why this day (course arc) | How: lecture → challenges → closer |
|---|---|---|---|---|---|
| 1 — <topic> | Assumed prior knowledge (no prior day) | Bridge: familiar construct → first new construct | <single new operation + log> | <what later work is impossible without this> | Lecture: <core> → Ch 01 <…>, Ch 02 <…> → closer <…> |
| 2 — <topic> | Day 1 <artifact> | Re-run one Day 1 <action>, re-read its <output> | <swap one parameter / tool> | <why the arc needs it> | Lecture: <…> → Ch 01 <…>, Ch 02 <…> → closer <…> |
| 3 — <topic> | Day 2 <artifact> | Re-run Day 2 <comparison> on one input | <wrap the call in one new loop / structure> | <why the arc needs it> | Lecture: <…> → Ch 01 <…>, Ch 02 <…> → closer <…> |
| N — <topic> | Day N-1 <artifact> | <redo in today's context> | <one knob> | <why the arc needs it> | Lecture: <…> → Ch 01 <…> → closer <…> |

Research / reference backing per day (if any): one pack per topic (papers, official docs, decision notes) serving students and teachers alike.

## 2.3 Lesson authoring checklist

- [ ] Recap opener named, uses yesterday's artifact, runnable in under 10 minutes (Day 1: bridge from assumed prior knowledge instead).
- [ ] Each goal has What / Why / How with lecture § + challenge numbers; every goal traces to ≥1 challenge + 1 closer question.
- [ ] `Builds on` points at a real prior artifact, not "previous knowledge"; later-phase rows name the carried artifact explicitly.
- [ ] Challenge set is 1–5 (prefer ≤3, + Optional): Ch01 familiarization close to the lecture; Ch02+ progressively independent exploration; tomorrow-preview in the last numbered challenge or Optional.
- [ ] Exactly one tomorrow-preview, pre-given and marked ❗don't change; the student only writes the new parts.
- [ ] Artifact named + committable; closer references it explicitly.
# Level 3 — Components: lecture, challenge, supervised session, open quiz

The building blocks every lesson is assembled from. Templates and field-level rules.

## 3.1 Lecture — one notebook per day

File: `NN_<Topic>_Lecture.ipynb`, run in Jupyter nbclassic with RISE for presenting.
Pattern to follow: the existing lecture notebooks in this repo (roughly half text, half code; only `metadata.slideshow.slide_type` matters — `slide` or `fragment`).

### Setup rules

- One notebook per day, with the kernel matching the course language.
- First time a new dependency appears, install it in its own code cell (e.g. `!pip install <pkg>` next to the import in a Python course).
- Never put keys or secrets in cells. Load them from the course's standard secrets setup (e.g. `.env` file, ignored by git, read by a small config cell).
- Every code cell must run top-to-bottom after Restart & Run All, except for intentional `___` blanks in exercises.

### Every beat is a practice loop

Goal → attempt → fast feedback → fix. Each slide runs one loop, in at most 5 cells:

1. `slide` header with the beat goal in one line. Say what the student can do in 5 minutes, not what the topic is about.
2. `fragment` markdown with a short explanation (a few lines), one gotcha.
3. `fragment` code with the teacher demo. Runnable as-is. This is the model the student copies mentally.
4. `fragment` code with the micro-exercise. `___` blanks, a `# Hint:` line, and the expected output in a comment. The student fills and runs before seeing any answer.
5. `fragment` code with the answer key, fully commented out (header `# ✅ ANSWER KEY (uncomment to reveal — select all, Ctrl-/ or delete the "# ")`). It only runs after the student chooses to reveal it.

The loop fits the slide budget exactly (1 slide + 4 fragments). No answer fragment ever appears before its attempt — RISE hides later fragments, so the answer stays hidden until the attempt runs. If a concept needs more room, split it: first slide holds explain + demo, second slide titled `<Beat> (cont.)` holds attempt + feedback. Never shrink fonts to squeeze.

Rules for cells: all code stays editable and runnable live with Shift-Enter, top-to-bottom after Restart & Run All. Keep outputs small; clear heavy ones before commit.

### Order of the lecture — beats with practice jobs

Same beats every day, in this order. Each beat has a practice job (if applicable):

1. Recap — a redo, not a summary. One runnable cell from yesterday with one value changed. Students predict the output, then run it.
2. Today's Goals — copied word-for-word from Level 2. Each concept slide repeats its own one-line beat goal: the day goal says where the day goes, the beat goal says what the next 5 minutes prove.
3. Setup — repo or tool link plus version pin. Runnable setup cells, verified live.
4. Bridge — map assumed prior knowledge to the first new idea. One side-by-side demo cell.
5. Concepts — the 5-cell loop above, one idea per slide. Familiarize first (copy or change one line), then extend (one blank that needs a doc lookup). Never two new verbs on one slide.
6. Sandbox — the first independent attempt. Same idea as the concept, new numbers. Small enough to finish in minutes.
7. Worked example — the teacher thinking aloud. Run it, break one thing on purpose, read the error, fix it live. Students watch the fix move, not just clean code.
8. Documentation — links to keep open while working. One cell that opens or prints the exact doc section.
9. Diagram — one picture of the mental model (local file; motion only for demos). Students label or predict one part before the reveal.
10. Cookbook — most important call first, then one subsection per operation, with `🤔` and `Your turn!` prompts. Every prompt gets a runnable cell directly underneath it — a prompt with no cell under it does not count as practice.
11. Closer — advanced notes, one more thing, goodbye line. Ends with one prediction question for tomorrow, which becomes the next day's recap, plus the handoff cell (e.g. `# Let's code !`).

### Teacher moves that make it work

- Attempt before telling. Ask for a prediction before running any demo cell. Run, compare, then explain the gap.
- Live errors stay in. When a cell fails, read the message aloud and fix it in the cell. That models the fix step students skip on their own.
- One new thing per slide. Two new calls on one beat means two beats.
- Every miss points somewhere. The gotcha line names the exact doc section or the earlier challenge that fixes it.

### Authoring checklist

- Each lesson goal's `How` line points at the exact notebook section (Level 2 traceability).
- At most three new verbs, methods, or parameters per notebook (§1.6 cap).
- Tomorrow's preview ships as read-only cells the student runs but does not edit (❗don't change).
- Every `slide` cell carries a beat goal, an attempt cell, and a feedback cell — and no answer fragment appears before its attempt.

## 3.2 Challenge (one folder per challenge)

Required sections, in order:

1. `Background & Objectives` — narrative hook (concrete scenario), what the student will be able to do, **how they test** (visible output + script/test command).
2. `Specs` — file to open (`<path/to/file>`), function to implement, parameter + return types, 2+ input/output examples, one `⚠️ Warning` for the #1 gotcha, italic `Hint:` linking prior knowledge. No challenge ships without all four.
3. `Tasks` (multi-part only) — bullets naming exact method + contract + where to look (e.g. "Inspect `<data file>` for `<example rows>`").
4. `Setup` (only when new tooling is needed) — commands, then run target.
5. `Testing` — exact commands plus what green / passing looks like.
6. `Editor tips` — only if a new extension/setting is needed.
7. Closer: commit-and-push line + help footer.

Hints teach, solutions don't leak: hints name the concept + metaphor; code lives in the teacher view.

## 3.3 Supervised session (student view + teacher view; live-code form included)

Student view: title, 1-line pitch, "teacher will write the code today" note when previewing a future concept, one screenshot/GIF of the end state, `Hints:` bullets with one concept + one concrete metaphor each.

Teacher view: `Preparation` (prepare a runnable starting state: copy/clone boilerplate, reset history, open editor + output side by side) → `Context` (why this matters in real work — what exists around it and what this layer adds) → `Break down the problem` (numbered plan, 5–8 steps) → one section per step, each ending with code wired into the running whole → completion marker.

Later-phase build sessions reuse the teacher-view format with checkpoints instead of code steps (review, plan approval, diff review, demo).

## 3.4 Open quiz

Short formative check, not an exam. Use it to close concept-heavy lessons or open later-phase days as recall.

- **Format:** 5–8 questions, mixed: 1 bridge ("how is X different from <prior knowledge Y>?"), 2–3 predict-the-output (given input/params, what happens?), 1–2 decide-and-justify (which tool / option, and why?), 1 failure-spot ("what's wrong with this setup?").
- **Rules:** open-book, open-terminal; may run the snippet. Goal is calibrate, not rank — every question maps to one lesson goal, and a miss points back to the exact lecture section or challenge.
- **Authoring:** question stem + expected answer + one-line "why" + pointer (e.g. "→ Lecture §N, Challenge 0M"). Answers live in the teacher-only view. Keep it runnable in 10 minutes.
- **Example:** "<scenario forcing a tradeoff between two course options> → Lecture §N, Challenge 0M."

---

# Appendix A — Course-specific HOW: 9-week AI systems course (DRAFT)

> This appendix records delivery decisions for THIS course only. The generic
> Levels 1–3 above govern; anything here that contradicts them needs an explicit
> override note. Decided 16 Nov 2026: git knowledge assumed on entry, git flow
> optional (alternative submit path still open); pass = finish your project.
> The WHAT lives in `course_overview.md` §§1–10; contradictions resolve
> HOW→guideline, WHAT→overview.

## A.1 Delivery mechanics carried over from the draft (confirm or replace)

- Daily 9:00–18:00 full-time; Friday = weekly practical check + milestone demos
  (vs §1.2's generic day shape — confirm this replaces it).
- Weekly practical checks (diagnose + fix a provided problem) REPLACE the §3.4
  per-day open quiz for this course — decided 16 Nov: assessment is finishing
  your project, not per-day ranking. Quiz format stays available as an optional
  closer where a lesson needs it.
- Daily cost-log / right-wrong-log / project-notes update at 17:45 (new artefact
  type for §1.4 definitions of done).
- Build-sprint days (38–39, 41–42) replace lecture with stand-up + short clinics;
  demo day (45) has its own schedule (vs §3.3 supervised-session shape — confirm mapping).
- Peer red-team (day 40: test another student's setup and try to break it) and
  peer-tested handover (day 35) as assessment mechanics (new for §3.2/§3.4).
- Guest practitioner slots Fridays 15:45–17:00 (days 10/25/35/40) + demo-day
  judges (day 45): hosting, briefing and fallback if unconfirmed.
- Coding-agent ladder: Codex/Claude Code → OpenCode + OpenRouter → obscure/new
  (Orca, OpenBot, deepseek-harness-bot). Pin versions per cohort; obscure tier
  expected to churn. Order movable — course still draft.

## A.2 Platform + repo questions (open)

- [x] Git optional, assumed on entry — no git teaching. Fork/PR/CI stays as ONE
  submit path; a non-git alternative path is still open (decide: email + logs?
  shared drive + screenshots?).
- [ ] Notebook format (§3.1: Jupyter + RISE) vs assistant-led exercises for
  modules 1–2 (no code weeks)? Decide per module, not globally.
- [x] Quiz cadence: weekly practical check replaces per-day quiz (see A.1).
- [ ] CI (§1.3 test-and-submit contract): what is machine-checkable before day
  14 (no code)? Define the pre-code submit contract (logs? sheets? screenshots?).
- [ ] API keys: school key per student + BYOK preferred (overview §2). Still
  open: cap amount, hit-the-cap rule, rotation, secret handling in the repo flow.

## A.3 Cross-reference

- WHAT (outcomes, arc, day topics, threads, model menu): `course_overview.md` §§1–10.
- Decisions D3 + log: `course_overview.md` §§11–12.
- Ayaan 1:1 precursor: `course_overview.md` §10 (feeds this course; same HOW applies when shared).