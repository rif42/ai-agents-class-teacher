---
title: "Tool Calling"
description: "The model never runs anything — it returns JSON and stops; your code executes and reports back. One tool call, two round trips."
source: https://vizlearn.app/ai/agents/tool-calling
interactive: step-by-step visualization at source (free, no account needed; play, single-step, edit input)
---

# Tool Calling

Tool calling (also called function calling) is how an LLM uses external code: you send the conversation plus tool schemas, and instead of answering directly, the model can return a structured JSON request naming a tool and its arguments. Your application runs the function, appends the result as a message, and calls the API again so the model can finish.

Think of the model as a consultant who works by mail and keeps no files: each letter carries the full conversation history and a menu of available functions, and the reply is either a final answer or a request such as "run `get_weather` on Tokyo." The consultant burns the case file after every reply, so after running the function you mail the updated history back in a new request.

## How Tool Calling Works

Three parties participate in this client-tool exchange, with your application mediating between them. On one side is the model, reached across the network via an HTTP API; on the other side is the tool, an ordinary function in your codebase (`def get_weather(city): ...`). There is no direct link between the model and the tool, so the model cannot execute code in your process.

The protocol is a loop:

```python
def ask(question: str) -> str:
    messages = [{"role": "user", "content": question}]
    while True:
        resp = claude.create(messages=messages, tools=TOOL_SCHEMAS,
                             tool_choice=CHOICE)
        messages.append(assistant(resp.content))
        if resp.stop_reason != "tool_use":
            return text_of(resp)
        results = []
        for call in tool_uses_of(resp):
            try:
                results.append(TOOLS[call.name](**call.input))
            except Exception as e:
                results.append(f"error: {e}")
        messages.append(tool_results(results))
```

Each entry in `TOOL_SCHEMAS` is documentation rather than executable code: a name, a natural-language description, and a parameter specification. The model selects tools by *reading those descriptions*, so write them as clearly as you would explain the tool to a new colleague. The response's `stop_reason` controls the loop branch. `"end_turn"` means the model has finished and returned an answer. `"tool_use"` means the model paused and included a tool request in its reply. At that point the HTTP request has ended, the model is idle, and your code decides what runs next.

In the loop, `TOOLS[call.name]` is a dispatch map from a tool's name to its handler function. Adding a tenth tool or a hundredth requires registering one more schema and one more handler, without adding branches to the loop control flow. That keeps the dispatch loop stable as tools are added, though each tool still needs an implementation, schema, validation, and policy. The same loop runs whether the agent exposes one tool or a thousand.

Two details govern how the result returns to the model. First, the result travels inside a `tool_result` block inside a **user-role** message. From the model's perspective, tool output is external input arriving from the caller, just like any other user message. Second, the next request contains the full history: the original question, the model's `tool_use` reply, and the tool result. This client-managed Messages API interaction supplies its history on each call (other APIs or hosts can retain conversation state), so each call sends the entire conversation again with one more turn appended.

This lesson covers the mechanism underneath agents. The [ReAct Loop](https://vizlearn.app/ai/agents/react-loop) lesson builds on top of it with Thought → Action → Observation as a reasoning pattern; that lesson treats the tool plumbing as a single "runtime" box, while this one opens that box.

## Tool Calling Step by Step

In the default scenario, the user asks **"What's the weather in Tokyo right now?"**, and the application provides one tool, `get_weather(city)`.

1. **Setup.** `messages = [user: "What's the weather in Tokyo right now?"]`. One message is ready, alongside the `get_weather` schema in `TOOL_SCHEMAS`.
2. **Build request #1.** The POST body is assembled from scratch: 1 message plus the tool schemas.
3. **Round trip #1.** The request crosses the network. The model reads the question and the schema description, and determines it cannot know today's weather from training data.
4. **The response is a work order.** Content: `{"name": "get_weather", "input": {"city": "Tokyo"}}`, with `stop_reason: "tool_use"`. The model produced *text describing a call* and executed nothing.
5. **Record it.** The assistant's `tool_use` reply is appended to `messages`, making the work order part of the conversation history.
6. **Check the stop.** Because `stop_reason == "tool_use"`, the guard `if resp.stop_reason != "tool_use"` is false, so the loop skips the return and proceeds to tool dispatch while the model remains idle.
7. **Parse.** Your runtime extracts `name` and `input` from the JSON to form `get_weather(city="Tokyo")`. Your code turns that data into a function call.
8. **Execute.** Your process runs the function locally without contacting the model.
9. **Return.** The function returns a plain string: `18°C · rain`.
10. **Record the result.** `messages.append(tool_result(...))` appends a user-role message. The history now holds the question, the work order, and the outcome.
11. **Build request #2.** All three messages plus the schemas are serialized into a new payload, larger than the first because nothing was retained server-side.
12. **Round trip #2.** The second request goes to the same endpoint with the same structure and a larger body.
13. **The response is an answer.** The model replies, "It's currently 18°C with rain in Tokyo. You might want an umbrella if you're heading out!", with `stop_reason: "end_turn"`. The 18°C comes from quoting your function's return value, not from training memory.
14. **Record it, exit the loop.** The guard evaluates true and runs `return text_of(resp)`.
15. **The bill.** 2 API calls and 1 tool run: two letters and one errand.

## Why Two Round Trips?

This client-tool protocol completes the model response at `tool_use` and requires the application to submit the result in another request. When the model needs the weather, it can only *end its turn and emit a request*; there is no callback channel or open connection waiting while your app fetches data. The request-response cycle closes, and continuing requires a new API call carrying the full conversation.

This design has direct operational costs. Latency: one tool call takes two full model invocations plus your tool's runtime, serially. Tokens: the entire history and all schemas are re-sent and re-read on every round trip, so long conversations repeatedly pay for earlier turns (prompt caching is designed to reduce that repeated-prefix cost). Retries add further round trips: in the error scenario, one inexact argument (`"Springfield"` against a service that only knows `"Springfield, Missouri"`) turns 2 API calls into 3. Because errors are messages, the model can recover, at the price of another round trip.

Representing tool output as ordinary messages also simplifies error handling and multi-tool workflows, since everything stays inside the same conversation context. A failed call with `is_error: true` is read like a successful one, allowing the model to inspect an error listing valid keys and retry on the next turn. In this lesson's recorded error run, the corrected `"Springfield, Missouri"` argument came verbatim from the error text.

## Edge Cases

- **No tool needed.** Offering tools does not force their use. Asking "What does HTTP stand for?" with the weather tool attached returns `end_turn` on the first response: 1 API call and 0 tool runs. The model decides whether external data is needed.
- **The tool throws.** Catch the exception, convert it to a string, and return it as a `tool_result` with `is_error: true` instead of crashing or swallowing it. The model treats the error as input; in this lesson's recorded error scenario, it retries with the exact key listed in the error message.
- **`tool_choice: "required"` in the lesson UI.** This is the demo's normalized label; Anthropic's native forced-any shape is `{"type":"any"}`, not this literal string. Toggling `tool_choice` to `required` on the no-tool question forces a tool request in that round, so the model invents an argument for a question that needs none, producing a wasted tool run. `auto` lets the model decide; `required` (and forcing one specific tool) overrides that judgment, which helps when a pipeline requires structured output and wastes work when it does not. Because `required` applies per request, leaving it set prevents the model from ever answering in text, since every round must issue another tool call. The lesson's app resets to `auto` after the forced round, and production code should do the same. Check model support before relying on forcing: Claude's newest models (Opus 5.5, Sonnet 5.5, Fable 5.1) reject `{"type":"any"}` and `{"type":"tool"}` with a 400 error, while Opus 5, Fable 5, and OpenAI's `"required"` still force. On models that reject forcing, use `auto` with an instruction to call the tool, and `strict: true` when you need schema-valid input. Because this lesson records `claude-opus-5-5`, its forced rounds are simulated by instructing the model in the prompt that a text-only reply is not allowed; that is weaker than API-level forcing, and one of three recorded samples answered in text anyway.
- **Parallel tool calls.** A response may contain *several* `tool_use` blocks at once. In the lesson's parallel scenario, asking about Tokyo *and* San Francisco causes the recorded model to batch two blocks into one reply. Your code runs both, and both `tool_result` blocks travel inside one user message, matched to their calls by `id`. Two lookups take two tool runs but only one extra round trip, so batching reduces latency.
- **Hallucinated calls.** The model can emit a nonexistent tool name or invalid arguments. Your runtime must validate calls before executing them and return mismatches as error results rather than stack traces.
- **Unbounded loops.** `while True` is clear for a teaching example and unsafe in production, where a model that keeps requesting tools will keep spending round trips. Cap the iteration count and fail explicitly.

## Common Mistakes

- **Believing the API runs your function.** The "call" in tool calling is a *request for* a call. For a client-side tool, your application must validate, authorize, and dispatch the request; receiving it does not execute anything. (Provider-hosted server tools follow a different arrangement.)
- **Dropping messages from the history.** The next request must include both the assistant's `tool_use` message and your `tool_result`, in order, with matching IDs. Sending a result without its corresponding work order causes the API to reject the request.
- **Assuming the model remembers round trip #1.** If you send only the new tool result, the model has no record of the original question. Each request is stateless by design, so the caller supplies the full history every time.
- **Wrong role on the result.** In the Anthropic API, `tool_result` rides inside a **user** message. (OpenAI Chat Completions uses `finish_reason: "tool_calls"` and a dedicated `role: "tool"` message; the protocol flow is the same under different field names.)
- **Schemas written like code comments.** The description and schema guide tool selection alongside system instructions and conversation context. "Gets weather" gives the model little to work with; "Returns current temperature and conditions; the city must match the service's listing exactly, e.g. 'Springfield, Missouri'" (or an enum of valid keys in the parameter spec) would have avoided the extra round trip in this lesson's error scenario.

## A Note on Simplification

The model decisions shown here (which tool to call, with what arguments, and every final answer) are recorded verbatim from real `claude-opus-5-5` runs, with one run selected per scenario and left unedited. The `required` cells simulate forcing with a prompt constraint because this model rejects a forced `tool_choice`. `get_weather` reads from a three-city table instead of a live API, but it still executes locally: every result string on screen is the function's return value, including the exception in the error scenario. The demo omits multiple tool types, streaming, and prompt caching. The Python listing is explanatory pseudocode: helpers must preserve call IDs and error flags, and production code must handle other stop reasons, validate and authorize calls, and enforce budgets. The recorded demo resets `required` to `auto` after the first round, which the compact listing's `CHOICE` placeholder does not show. For this client-tool Messages API, the protocol shape (the stop, the JSON work order, the user-role result, and the full-history resend) matches production tool calling.
