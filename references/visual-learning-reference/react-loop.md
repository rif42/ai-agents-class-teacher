---
title: "ReAct Loop"
description: "Thought → Action → Observation — why checking the world beats reasoning alone, and what written thoughts add to acting alone: a trace you can audit."
source: https://vizlearn.app/ai/agents/react-loop
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# ReAct Loop

The ReAct loop is an agent pattern that interleaves reasoning with tool use: a language model alternates Thought → Action → Observation, writing what it needs next, calling a tool to fetch it, and reading the result before reasoning again. Retrieval answers what the weights alone cannot; grounding each thought in a fresh observation leaves a checkable audit trail.

You can think of the agent as a researcher working from a single legal pad. The model has no memory outside the growing transcript: everything available to it mid-task is the text on the pad (the question, its prior thoughts, its actions, and tool outputs). On each turn, it re-reads the full pad and appends its next lines. Comparing the three policies in this lesson shows how behavior changes based on what gets written to that transcript.

Every model completion in this lesson comes from a recorded claude-opus-5-5 run, with one unedited run curated per policy to illustrate its behavior. The tool side re-executes live against the same knowledge base, so every observation on screen is the search function's real return value.

## How the ReAct Loop Works

Each turn in the loop consists of three moves under a turn budget. First, the model continues the transcript with a `Thought:` line stating its next step, followed in the same completion by an `Action:` line containing a structured command such as `search["Mara Voss"]` or `finish[1974]`. A `finish` action ends the loop with an answer. Any tool call is executed by the runtime (not the model), which appends the result as an `Observation:` line.

Separating text generation from tool execution is the core invariant of the loop. The model only writes text; the runtime parses the action string, executes the tool, and appends what came back. In the animation, every query and every result crosses a dashed boundary through a `runtime` gate separating the model's context on the left from the external knowledge base on the right. If a model generates its own observations instead of yielding to the runtime, it fabricates tool outputs rather than retrieving facts.

Because each thought follows an observation, it can cite retrieved text directly: the recorded run's "The film's director is Mara Voss" is copied from a retrieved page rather than recalled from training, and the animation draws a link from each observation to the thought grounded in it. The lesson runs three policies against the same two-hop question (*Which year was the director of Aurora Run born?*) over the same four-page knowledge base. Page 1 is a trap: it is the entry for the *novel* Aurora Run and places a decoy in the expected answer format (the novelist's "born 1951") one clause away from the relevant fact, "the 2011 film was directed by Mara Voss."

## ReAct Loop Step by Step

The default run replays the full ReAct policy from the recorded model run. Page numbers refer to the knowledge base as labeled in the animation (1–4).

1. **Start.** The pad holds one line: the question. The knowledge base sits unread on the right.
2. **Turn 1 (Thought).** "First I need to find out who directed Aurora Run." This sets a sub-goal rather than giving an answer.
3. **Turn 1 (Action).** `search["Aurora Run"]` is written onto the pad. Nothing has run yet; an action is plain text until the runtime executes it.
4. **Turn 1 (Lookup).** The query crosses to the knowledge base and matches page 1's title.
5. **Turn 1 (Observation).** The result crosses back: *"Aurora Run is a 1998 novel by Henrik Dahl (born 1951); the 2011 film was directed by Mara Voss."* The transcript now holds both the relevant fact and the decoy year.
6. **Turn 2.** The cycle repeats one level deeper. The thought "The film's director is Mara Voss; Henrik Dahl, born 1951, wrote the novel, so I need Voss's birth year." sets aside the decoy in writing and quotes the film clause (shown by the solid link to the observation above it). Then `search["Mara Voss"]` retrieves page 2: *"Mara Voss (born 1974) is a Norwegian film director."*
7. **Turn 3 (Thought).** "Mara Voss directed the 2011 film and was born in 1974." Again, a solid link anchors this thought to the page just read.
8. **Turn 3 (Action).** `finish[1974]` ends the loop.
9. **Verdict.** The answer 1974 is correct, and every hop traces back to a retrieved page.

Switching policies shows what each component contributes. **Reason only** thinks twice and never calls a tool. Rather than inventing a confident biography, the recorded model admits in writing that it does not reliably remember the film or its director; because the answer format requires a specific year, it calls its answer "a low-confidence guess for a typical contemporary director" and guesses `1975`. The guess is close yet wrong, and a final reveal lights pages 1 and 2, which went unconsulted. **Act only** runs the same two searches as ReAct, bypasses the "born 1951" decoy, and answers `1974`. Look at its transcript gutter, however: there is not a single grounding link because no thought is on the record. The reasoning that chose "Aurora Run", extracted "Mara Voss", and skipped the decoy happened invisibly inside the model, as the closing beat highlights. Across all three runs, the signal to track is the link structure: solid links into every ReAct thought after the first, dashed red thought-on-thought chains in reason-only, and an empty gutter in act-only.

## Why Agents Loop Instead of Plan

The question is two-hop by design. Hop two (`search["Mara Voss"]`) cannot be phrased until hop one's result is on the pad because the director's name comes from the retrieved page. A plan written up front cannot contain a fact the planner has not seen yet. Looping lets each decision condition on evidence gathered in earlier turns.

Since act-only gets the same answer here, what do written thoughts buy on a small task? Auditability rather than higher accuracy. Because a chat model re-reads the entire pad every turn, its silent reasoning crosses both hops reliably on a task this small (across the act-only runs recorded while building this lesson, the model usually crossed both hops with no visible struggle). What act-only cannot do is show its work. When ReAct skips the decoy year, the thought that rejected it is recorded on the pad and linked to the page it quotes. When act-only skips it, the rationale stays hidden; if it fails and answers `1951`, only the tool calls and observations remain for debugging, with no written sub-goal or reasoning step to inspect. Reason-only fails in the opposite direction: without tool calls, even a model willing to state "I cannot verify this" is forced into a guess.

Each turn incurs one LLM call (generating the thought and action in one completion) and at most one tool call, while the prompt context grows linearly because every prior line is re-read on every call. Longer episodes therefore cost more tokens per step. Here the budget is `max_turns = 4`, and each recorded episode finishes inside it. Written thoughts add tokens to each call rather than extra calls. On a two-hop toy task, those extra tokens buy an audit trail without extra accuracy; as tasks grow longer and messier, written sub-goals act both as working scaffolding the model conditions on and as a trace you can inspect afterward.

Control flow in a ReAct system stays with the model rather than hardcoded branches. Your harness supplies the tools, parses each action, enforces limits, and feeds observations back, without deciding *what* to think or *which* tool to reach for. That judgment belongs to the model, and the `runtime` box in the animation makes none of those choices. Trying to encode reasoning with branching glue code mixes those responsibilities: the model chooses the next step, while the harness executes tools, records observations, and enforces limits.

## Edge Cases

- **A search that misses:** returns "No matching page found." as a normal observation rather than an error, letting a competent agent reformulate its query. None of the three recorded runs missed, though the protocol handles misses the same way.
- **The budget runs out:** if no `finish` arrives within `max_turns`, the loop exits without an answer. All three recorded episodes finish in time.
- **A malformed action:** text the runtime cannot parse as a tool call has no handler in this minimal trace. Real runtimes catch parse errors and feed an error observation back so the model can recover.
- **Grounding is not infallibility:** ReAct anchors thoughts to what the tool returned; if the knowledge base itself were wrong, the agent would be confidently wrong with clear citations. Grounding buys traceability rather than guaranteed truth.

## Common Mistakes

- **Assuming the agent has hidden state.** There is no memory outside the transcript; anything not written onto the pad is gone by the next turn.
- **Letting the model write its own observations.** The runtime must execute tools and append results. Skipping that boundary rebuilds reason-only behavior, hallucinations included.
- **Reading "same answer" as "same agent".** Act-only matching ReAct on a two-hop toy task does not generalize to complex production tasks, and even where it matches, its reasoning cannot be inspected, replayed, or debugged.
- **Reading confidence as correctness, or hedging as safety.** The reason-only run hedges transparently and still ends in a wrong, specific year because the output format demands one. Grounded anchors, rather than tone, make an answer verifiable.
- **Checking `finish` after the tool call.** The `finish` guard must run first; otherwise the loop passes the final answer to the search tool as if it were a query.

## A Note on Simplification

The environment here is kept small: two tools, a four-page knowledge base, and a two-hop task. The transcripts come from unedited claude-opus-5-5 runs and the tool side re-executes live, while a production ReAct agent adds infrastructure this lesson omits: tool schemas in the system prompt, a parser hardened against malformed actions, retries, token budgets, and transcript summarization for long sessions. The animation covers the core control loop without that production wrapper.
