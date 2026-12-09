---
title: "Context & Memory"
description: "Why an agent compacts its context near the limit — what a summary keeps, what it loses, and what a memory file carries into the next session."
source: https://vizlearn.app/ai/agents/context-and-memory
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Context & Memory

An agent's context window is its working memory: one finite token budget shared by user turns, model replies, and tool results. Context compaction keeps long sessions within that limit by replacing old messages with a model-written summary near the threshold, while durable facts go to a memory file that is re-read at every session start.

Think of the context window as a small desk and the memory file as a filing cabinet: when the desk fills, compaction compresses older piles into a short summary note that omits most raw detail, while the filing cabinet stores only facts explicitly written to disk. In this fixture, the memory file is the only information store restored for the next session (real harnesses may also persist transcripts or summaries). This lesson runs one coding session into the window limit under three policies so you can compare what each mechanism preserves and what it drops.

## How Context Compaction Works

Windows fill fast because tool results dwarf conversational prose. A user request costs a few hundred tokens, whereas in this session one `read("src/parser.ts")` returns a 19,000-token result that is taller than the entire conversation before it, and a test run adds 22,100 more. Large tool outputs dominate this example, though user messages, model outputs, and other supplied context can also fill a window. Block heights on the canvas are drawn to scale (small messages are floored to a readable minimum), and the meter beside the column shows the exact token arithmetic.

The harness guards the window with a gate checked before every model call: if the context exceeds 92% of the limit, it compacts first. Compaction is itself an LLM call that hands the older messages (everything between the standing header and the last two messages) to a model with an instruction such as "summarize: goal, decisions, open work," then rebuilds the context as `[system prompt, memory file, summary, recent tail]`. The recent tail survives verbatim, while older messages remain only as described in the summary. The gate sits at 92% rather than 100% because the model still needs headroom to reply; a request arriving already over the limit is rejected instead of summarized.

Memory is a separate, smaller mechanism for durable facts. When the model records a durable rule (in this session, the user's "always pnpm, never npm"), it writes the fact to a file on disk. That write does not change the current context because the in-context memory block was injected when the session started and acts as a snapshot rather than a live view. A summary is a context message and ends with the session; the file is read back in at the start of every new session, making it the channel that crosses session boundaries.

The three recipe buttons under the Inputs panel isolate these two mechanisms (the threshold and memory tabs set each axis directly). The default runs both. *No compaction* removes the gate so the same conversation hits the token limit. *No memory* compacts within the session but persists nothing to disk, so the failure appears in the next session.

## Context & Memory Step by Step

The default run uses a 50,000-token window (so the 92% threshold is 46,000). Every number below comes from the trace.

1. **Session 1 boots non-empty.** The system prompt (3.0k) and the injected MEMORY.md copy (1.0k) land before the first user turn: 4.0k used.
2. **The task arrives.** The user sends "Fix the failing parser test. Always pnpm, never npm." (0.5k), combining a task and a preference. The model replies that it will note the rule and read the parser (0.8k).
3. **The memory write.** A fact chip moves from the reply to the file: `MEMORY.md += "Always pnpm, never npm"`. The token meter does not move because this modeled write does not refresh the injected memory block. A real memory-writing tool request or result can itself consume context.
4. **The window fills.** `read("src/parser.ts")` (0.3k) returns 19.0k of file content containing the bug the agent is chasing (*an off-by-one loop bound at line 247*) beside incidental notes it is not investigating: a `MAX_DEPTH` recursion guard and a `TODO` about unicode surrogate pairs. The model names the bug and the fix (0.9k), runs `bash("apply patch && pnpm test")` (0.3k), and the test log lands at 22.1k. Total: **47.9k of 50k.**
5. **The gate trips.** 47.9k exceeds 46k, so the harness compacts before the next model call proceeds.
6. **The slice is selected.** A bracket appears beside the five messages between the standing header and the recent tail; those five messages will become one summary. The header (system prompt and memory copy) and the last two messages stay outside the bracket.
7. **Summarize.** A real model (claude-opus-5-5, recorded rather than hand-written) reads the bracketed messages and writes: *"User asked to fix the failing parser test and to always use pnpm, never npm; the bug is an off-by-one loop bound at src/parser.ts line 247 (`i <= n` should be `i < n`), and the next steps are to patch it and then run the tests with pnpm."* (0.8k). The summary keeps the bug, the fix, and the pnpm rule, while dropping the `MAX_DEPTH` guard and the unicode `TODO` from the same file read. It preserves the conclusion and leaves out the raw evidence.
8. **Compact.** The five bracketed blocks collapse into the summary's slot while the last two messages stay verbatim. The meter drops **47.9k → 27.2k** in one motion, leaving `[system, memory, summary, test command, test log]`.
9. **The lossy probe.** The user asks: "Wasn't there a TODO about unicode in that file?" Searching the summary finds nothing because the note lived in the 19.0k file read and was omitted from the summary. The model answers that it would have to re-read the file; *compaction working as designed can lose details that were not distilled*.
10. **Session boundary.** The session ends and the entire context column is cleared, including the summary. Only the memory panel persists.
11. **Session 2 boots from the file.** The system prompt loads alongside the updated MEMORY.md (now 1.1k with the pnpm line): 4.1k used and no prior history.
12. **The survival probe.** The user asks: "New repo — install date-fns for me." The lookup finds "Always pnpm, never npm" in the memory block, and the model answers `pnpm add date-fns`, recovering the rule from disk without retaining the previous session.

Switch to **no compaction** and the same conversation keeps climbing: 47.9k, 48.5k, 49.0k. A routine 4.2k changelog read then pushes the context to **53.5k**, and the next API call is rejected with `context_length_exceeded`. The request never reaches a model, so the model cannot recover from it. Switch to **no memory** and compaction still works within session 1: the summary carries "always use pnpm, never npm," so the in-session install probe succeeds. When the session ends and session 2 boots with a bare system prompt, the agent outputs `npm install lodash`, repeating the earlier mistake because nothing persisted the correction across sessions.

## What survives what?

These mechanisms define a hierarchy of lifetimes. An old message lasts until the next compaction, while the last two stay verbatim. A summary lasts until the session ends, unless a later compaction summarizes it again. A memory-file line lasts until someone edits or deletes it. Every piece of information an agent handles lands in one of these tiers, usually by default rather than by explicit decision, which is how a stray TODO can disappear while the bug being fixed survives.

Summaries do not automatically drop exact coordinates such as line numbers or code values. The summaries in this animation were recorded from a real model (five runs per summary card), and every recorded run covering the diagnosis kept `parser.ts` line 247, the `i < n` fix, and the pnpm rule because those facts formed the session's conclusion. Unreferenced raw details behaved less reliably: the single 92% summary dropped the unicode TODO in 4 of 5 runs, and the 50% run's summary of a summary dropped it in 2 of 5 runs, despite using the same model and input messages. Retention beyond the main conclusion cannot be counted on in either direction. Any detail needed *verbatim* after compaction, especially something noticed without being acted on, must either stay re-derivable (by re-reading the file) or be written to the memory tier before compaction runs.

The compaction threshold in the Inputs panel controls a trade-off. A 92% gate compacts once on this task, leaving only a few thousand tokens of headroom before the sweep. Dropping the threshold to 50% with MEMORY.md loaded trips the gate *twice*, so the second pass summarizes the first summary alongside newer messages, adding another chance to omit or distort details. Compacting early pays for more summarizer calls and drops raw details sooner; compacting late risks letting one oversized tool result push the context past the limit before the gate fires. Turning the gate off avoids summarization loss until the run hits the 50k limit and stops with an API error. Every setting trades headroom against compression frequency.

Raising the context limit does not remove this separation. Model limits vary, and larger retained inputs still consume window space and can add processing cost or latency, though prefix caching and provider pricing affect that cost. Working context and durable knowledge are separate storage classes: compaction keeps a single session inside its token limit, whereas the memory file carries selected facts into future sessions.

## Edge Cases

- **The gate runs before the call, not after.** The check `tokens(ctx) > 0.92 × LIMIT` happens on append and keeps requests within the limit in this fixture's compacting runs. A production harness must also recheck after compaction and reserve enough output space, since an oversized retained tail can still fail. Removing the gate causes overflow to surface as an API error rather than a harness decision.
- **The recent tail can be the heavy part.** Compaction keeps the last two messages verbatim. Because one of them is the 22.1k test log, the context drops to 27.2k rather than 4k. A harness that needs more headroom trims old tool results first.
- **The summary is model-written and inherits model failure modes.** If the summarizer misstates a decision, the error becomes the active history and later turns condition on it.
- **Memory can go stale.** "Always pnpm" persists even if the team switches tooling next quarter. Files that outlive sessions can outlive their accuracy, so curation and deletion are part of maintaining the file.
- **A second compaction compacts the first summary.** Set the threshold to 50% with MEMORY.md loaded: the gate trips on the diagnosis and again on the test log, so the second pass summarizes the first summary. In the recorded run shown here, that pass kept the unicode TODO, so the 50% probe finds it while the 92% probe does not.

## Common Mistakes

- **Believing the agent remembers the session.** The model is stateless between calls; only the context holds conversation state, and the context ends with the session. In this fixture only the memory file is restored next session, though other products may retain full histories or summaries too.
- **Expecting raw evidence to survive compaction.** The agent still knows the bug it fixed, while the unrelated TODO from the same file read was dropped in four of five recorded summaries. Details that matter later should be written down or re-derived from source files, because summaries preserve conclusions more reliably than raw context.
- **Treating the memory file as a log.** Writing everything to memory moves the window-overflow problem up one tier because the injected copy consumes context in every session. Memory stays effective when kept small and curated.
- **Confusing the in-context memory block with the file.** The block is a snapshot taken at session start. A `remember()` call mid-session updates the file rather than the active block; the new line arrives with the *next* session's injection.
- **Relying on the summary across sessions.** In the no-memory run, the summary held the preference and the agent still failed in session 2 because summaries belong to session context.
- **Fixing overflow only by raising the limit.** Larger windows still fill as 19k file reads accumulate. Scaling long workflows depends on choosing which lifetime tier holds each piece of information.

## A Note on Simplification

The 50k window is a teaching choice rather than a model specification. The file is simulated by a separate memory-state array; this lesson does not write MEMORY.md on your disk. Token counts are scripted so the arithmetic stays legible, whereas a real harness measures them with a tokenizer. The compaction summaries themselves are not scripted: each is recorded verbatim from a real model (claude-opus-5-5) compacting these exact messages, which is why the bug coordinate survives every time while the unicode TODO survives only sometimes. Real systems are also more layered than one gate. They trim or truncate old tool results before resorting to a full summary, cache the unchanging prefix so re-reading context costs less, expose manual triggers (such as Claude Code's `/compact`) alongside the automatic one, and vary thresholds by product. The architecture (a lossy working tier, a model-written summary at a threshold, and a durable file re-injected at session start) matches production harnesses, while the surrounding numbers are scaled for teaching.
