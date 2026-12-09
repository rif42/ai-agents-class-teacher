---
title: "Agent Loop"
description: "Every agent is one while-loop: call the model, run the tool it asks for, feed the result back, repeat until it stops. The loop never changes — everything else is harness."
source: https://vizlearn.app/ai/agents/agent-loop
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# The Agent Loop

The agent loop is the control flow that turns a language model into an agent: a `while` loop that calls the model, runs any tool the model requests, appends the result, and calls the model again until the model replies with text instead of a tool request.

The loop is a dozen lines of control flow: the model chooses which tool to request and when to answer, while the harness executes those requests, keeps the transcript, and enforces limits such as the turn budget.

The division of responsibility is easy to get backwards. Your code implements the harness loop, not task-specific decision logic: the loop does not know what the task is, which tool to call, or when to stop. Each iteration calls the model, reads one flag on the reply (`stop_reason`), and either executes the requested tool and loops again or returns the final text. Every decision about tools, arguments, and completion comes from the model.

This lesson focuses on the control flow of a structure covered from two other angles elsewhere: [tool-calling](https://vizlearn.app/ai/agents/tool-calling) inspects a single tool call on the wire (two stateless round trips to the model), and the [ReAct loop](https://vizlearn.app/ai/agents/react-loop) examines the model's reasoning trace over the same run. Both runs shown on screen are recorded replies from `claude-opus-5-5`: the multi-step task replays the recorded run from the ReAct lesson, and the one-shot example replays a separate reply from the same model.

## How The Agent Loop Works

Every iteration runs the same four steps. First, **call** the model with the entire conversation so far (`messages`). Second, **inspect** the reply's `stop_reason`: if it is not `tool_use`, return the model's text. Otherwise, **dispatch** every tool requested in that reply (current models often request several at once). Finally, **append** all tool results to `messages` as one message and repeat the loop.

Two properties define how the loop behaves. First, `messages` is the agent's only memory. Because the model API is stateless between calls, everything the model sees mid-task comes from the re-sent array: the user's question, its own prior replies, and every appended tool result. Dropping a result removes it from all future turns. Second, the loop itself never decides when the task is complete. The model sets `stop_reason: tool_use` to request a tool and `stop_reason: end_turn` to return a final answer; the harness only reads that flag. As a result, the loop runs once for each tool-requesting reply plus one final turn for the answer, and the harness does not know that count in advance.

Because the iteration count is unbounded in advance, production harnesses enforce a turn budget such as `for turn in range(max_turns)` (the same maximum-turn setting exposed by agent SDKs). If the model keeps requesting tools indefinitely, the loop exits once the budget runs out instead of looping forever. On a normal run, the model emits `end_turn` before hitting `max_turns`.

## The Agent Loop Step by Step

The default run executes the **multi-step** task with `max_turns = 10`. The question requires two lookups: *Which year was the director of Aurora Run born?* Because the model cannot answer from its weights, it must look up the film to identify the director and then look up the director. On screen, `messages` grows on the right while the four loop stages light up on the left.

1. **Start.** `messages` contains one entry (the user's question), `turn = 0`, and no call has run yet.
2. **Turn 0 (call).** The harness sends `messages` to the model. The reply returns `stop_reason: tool_use` with a request for `search["Aurora Run"]`, and that assistant message is appended to `messages`.
3. **Turn 0 (inspect).** The gate checks `stop_reason`. Because it is `tool_use`, the loop continues to tool execution rather than exiting.
4. **Turn 0 (dispatch).** The harness runs `search["Aurora Run"]`, not the model. The tool returns page 1: *"Aurora Run is a 1998 novel by Henrik Dahl (born 1951); the 2011 film was directed by Mara Voss."* Note the distractor: the novelist's birth year (`1951`) matches the type of answer requested, but belongs to the wrong person.
5. **Turn 0 (append).** The tool result is appended to `messages`, `turn` increments to 1, and execution returns to the top of the loop.
6. **Turn 1 (call).** Seeing page 1 in `messages`, the model replies with `stop_reason: tool_use` and requests `search["Mara Voss"]`, ignoring the `1951` decoy because the question asks for the director's birth year.
7. **Turn 1 (inspect, dispatch, append).** The gate sees `tool_use`, runs the search, and gets page 2: *"Mara Voss (born 1974) is a Norwegian film director."* That result joins `messages` and `turn` increments to 2.
8. **Turn 2 (call).** With both pages in `messages`, the model replies with text (`1974`) and `stop_reason: end_turn`.
9. **Turn 2 (inspect).** The gate reads `end_turn` and branches to exit.
10. **Exit.** The loop returns `"1974"` and stops. It made **three** model calls for **two** tool calls (the N + 1 rule), ending solely because the model emitted `end_turn`.

Switching to **one-shot** asks a question the model can answer directly (the default is "What is the capital of France?"). It replies `stop_reason: end_turn · "Paris"` on the first call with no tool request, so the same loop runs once and exits. Setting `max_turns` to `2` on the multi-step task demonstrates the turn limit: turns 0 and 1 run the two searches, then the `for` range ends before the third call that would produce the final answer. The loop returns `None` and the turn meter turns red because the counter enforces a fixed cap without inspecting how close the model is to finishing.

## How Many Model Calls?

Model calls dominate the cost and latency of an agent run. When each reply requests one tool, a task requiring **N** tool calls takes **N + 1** model calls: one for each tool request plus a final call that produces the answer. The multi-step run uses two tools and three calls; the one-shot run uses zero tools and one call. When a model requests several independent tools in a single reply, they share one call, so N generally counts rounds of tool requests rather than individual tools (the two searches here cannot share a round because the second query depends on the first result). In every case, `max_turns` caps the run at `max_turns` model calls.

Each call re-sends the entire `messages` array, so input context grows on every turn and later calls cost more than earlier ones. In a stateless API like the one modeled here, the client maintains `messages` explicitly because there is no hidden server-side state. Even when an API stores conversation state behind a session ID, the model still processes the growing transcript on each call.

## Edge Cases

- **A tool that returns nothing useful.** A miss ("No matching page found.") is a normal tool observation rather than a loop failure. It is appended to `messages` like any other result, allowing the model to reformulate its query on the next turn; the loop treats hits and misses identically.
- **The model answers on the first call.** In the one-shot case, `stop_reason` is `end_turn` on turn 0, so the loop executes once and invokes no tools.
- **The budget runs out.** If `max_turns` expires while the model is still requesting tools, the loop exits and returns `None` to signal that no answer was produced within budget.
- **A malformed tool request.** If the model names an unknown tool or sends unparseable arguments, the dispatch step should catch the error and append an error message to `messages` so the model can recover on the next turn instead of crashing the loop.
- **Other stop reasons.** A reply can also stop for hitting the output-token limit (`max_tokens`, which may truncate a tool request), a refusal (`refusal`), or a paused server-side tool turn (`pause_turn`, resumed by sending the conversation back). This lesson's `!= "tool_use"` check treats all three as a final answer, whereas a production loop branches on each stop reason explicitly.

## Common Mistakes

- **Thinking your code decides when the agent is done.** Completion is signaled by the model's `stop_reason`. Adding custom heuristics to break out of the loop early overrides the model's own stopping decision.
- **Hard-coding tool order in glue code.** Adding task-specific `if/else` branches around the loop to dictate which tool runs next turns a general agent harness into a fixed script. The harness executes tool requests and enforces limits while the model chooses tools.
- **Corrupting the stateless `messages` array.** Because `messages` is the only memory between calls, dropping a tool result, reordering replies, or skipping the assistant message leaves the next model call with a broken transcript.
- **Checking `stop_reason` after dispatching a tool.** Inspect the reply first, and dispatch a tool only when `stop_reason` is `tool_use`. Dispatching before checking tries to treat a final text answer as a tool request.
- **Returning parallel tool results one at a time.** When one reply requests multiple tools, execute all of them and return every result before the next model call; most APIs reject a conversation that leaves any tool call unmatched.
- **Omitting `max_turns`.** A model can get stuck repeating tool calls. Without a turn cap, a looping run has no exit condition and can burn unbounded tokens.

## A Note on Simplification

This lesson isolates the core control flow and omits production harness infrastructure: token streaming, concurrent execution of independent tool calls, retries and error handling around API calls, handling for stop reasons beyond `tool_use` and `end_turn`, and context management as `messages` grows (clearing old tool outputs or compacting earlier turns before reaching the context limit). In practice, SDK tool runners, agent frameworks, or hosted provider services often run this loop on your behalf. The recorded runs also use a four-page search tool in place of a real retrieval system. Those additions wrap the same call, inspect, dispatch, and append cycle without changing its structure.
