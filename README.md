# Tender change reader

**The deadline stayed the same. The required pricing workbook changed.**

On 24 December 2026, Maldon Town Council added this instruction to a public tender amendment.

> Tenderers must use Pricing Schedules Version 1.2 when preparing and submitting their tender.

The first version of this agent read the entire change note, answered **no** and kept monitoring. Sentry recorded a successful model call. The clue was what happened next. The agent ended the trace without checking the list of workbooks.

[Demo page](./index.html) · [Short video](./demo.mp4) · [Explore seven releases](./viewer.html) · [Python source](./agent/agent.py)

## Read the two hosted traces

We ran the same local model twice on the 24 December amendment and verified receipt of both traces in Sentry. Open the [original trace](./Sentry-before.jpg), the [revised trace](./Sentry-after.jpg) or the [comparison](./Sentry-comparison.jpg).

| What to inspect | Original | Revised |
| --- | --- | --- |
| Model input | Entire change note and question | One ranked sentence and the same question |
| Input tokens | 207 | 37 |
| Generated tokens | 2 | 2 |
| Answer | No | Yes |
| Tool calls after inference | None | Check workbook, verify obligation |
| Agent outcome | Monitor | Flag version 1.2 for replacement |
| Spans, including the agent | 3 | 6 |

The repair changes two decisions. First, a sentence selector gives priority to mandatory language about pricing schedules. Second, the agent compares the previous and current workbook descriptions even when the model answers no. A replacement alert requires a positive answer, one newly listed version and a matching obligation. Conflicting evidence goes to a reviewer.

A synthetic regression test shows why the second change matters. The model still said no to “Bidders shall submit the revised pricing workbook.” The version change triggered manual review.

## Reproduce the pair locally

Use a clean, activated virtual environment. The tested platform used 64-bit Python 3.14 on Windows. Other platforms need compatible wheels for the pinned packages. From the repository root, run these setup commands with internet access.

```sh
cd agent
python -m pip install --only-binary=:all: -r requirements.txt
python -B weights.py
```

[weights.py](./agent/weights.py) fetches a tokenizer and two quantized ONNX files at a pinned revision. The three files total 97,124,609 bytes. It validates their sizes and digests. No remote Python code is loaded by the model.

The following commands run offline. They require no Sentry account, project DSN or model API key.

```sh
python -B contest.py
python -B test_agent.py
python -B run.py --repeats 6
```

The first command should print the following lines.

```text
full | answer no | action monitor | version None
focused | answer yes | action replace | version 1.2
Verified two local traces with 3 and 6 spans. No upload.
```

The [tests](./agent/test_agent.py) exercise CPU inference, token counts, span parentage, the input limit, version conflicts, missing evidence, redaction and cancellation. The test suite blocks Python socket connections and checks for attempts.

The last command overwrites `agent/results/replay.json`. Compare `first_replay.full[5]` and `first_replay.focused[5]` for the same amendment. Entry 6 is a different authority's initial notice on the same day. The [interactive viewer](./viewer.html) displays the recorded local benchmark. Running the CLI creates a separate result on your machine.

## What the local benchmark measured

Six paired passes alternated execution order. Each pass covered seven public releases, including two initial notices that bypassed inference. The five amendments came from one procurement. The table reports per-pass counts and timing medians from the recorded local replay.

| Measurement | Original | Revised |
| --- | ---: | ---: |
| Required replacements found | 1 of 2 | 2 of 2 |
| False replacement alerts on the other amendments | 0 of 3 | 0 of 3 |
| Model calls | 5 | 5 |
| Tool calls | 9 | 19 |
| Input tokens | 710 | 236 |
| Generated tokens | 10 | 10 |
| Median agent time per amendment | 132.887 ms | 64.389 ms |
| Median total for the five amendments | 697.074 ms | 312.670 ms |

The revised path spent ten extra tool calls to cut input tokens by 66.8% and catch the missed revision. [run.py](./agent/run.py) reads timings and token counts from SDK envelopes and applies the answer key separately. Timings exclude initial model loading and vary by machine. [model.py](./agent/model.py) uses one CPU thread per ONNX session and greedy decoding. Token counts include end markers and exclude the decoder start token. Local inference incurred no hosted model fees. Hardware and electricity costs were unmeasured.

These are development examples. Repeating them measures timing variation. It leaves the number of independent amendments at five. Prompt selection and document checks both contribute to the result. Generalisation to other authorities, wording and document formats remains untested.

## Optional hosted verification

Only run this step if you control a Sentry-hosted project and want to use its quota. From `agent/`, in a private interactive terminal, run the following command.

```sh
python -B contest.py --hosted
```

Enter the project DSN at the hidden prompt. Check the displayed destination, then type exactly `SEND` to authorise the two public-example traces. Any other reply cancels before the hosted SDK starts. Keep credentials out of source files and command lines. A local flush cannot confirm ingestion. Check both traces in your Sentry project.

[contest.py](./agent/contest.py) disables automatic integrations, session tracking, error events and extra data collection. [tracing.py](./agent/tracing.py) uses [Sentry manual AI instrumentation](https://docs.sentry.io/platforms/python/agent-tracing/manual-instrumentation/) and an explicit span attribute allowlist. Hosted telemetry includes trace links, timestamps, duration, model and tool names, usage, decision labels, counts and SDK metadata. The receiving service can see the network IP. The spans omit prompt text, raw completions and documents. The local JSON also removes transient trace identifiers and keeps a public supporting sentence outside the spans.

## Scope and credits

This is a review aid for mandatory pricing workbook changes. It reads reduced notices and document descriptions. It cannot inspect the issued workbook contents, revise prices or submit bids. A bidder should verify the actual documents and review other obligations separately.

Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). The Cabinet Office published the [Maldon Town Council](https://www.find-tender.service.gov.uk/api/1.0/ocdsRecordPackages/ocds-h6vhtk-07d11f) and [Orchard Learning Alliance](https://www.find-tender.service.gov.uk/api/1.0/ocdsRecordPackages/ocds-h6vhtk-07db10) records through Find a Tender. The [reduced snapshots](./agent/samples/) were retrieved on 27 December 2026. They retain dates, deadlines, change text and relevant workbook descriptions, omitting contact details and document identifiers.

The model is [Google FLAN-T5-small](https://huggingface.co/google/flan-t5-small), using [Xenova's quantized ONNX export](https://huggingface.co/Xenova/flan-t5-small), under Apache 2.0. Model files and dependencies are installed separately and retain their own licences.

**AI disclosure.** OpenAI Codex assisted with the implementation, tests, trace analysis, demonstration and documentation. FLAN-T5-small generated the yes/no answers during the recorded runs. The sentence selector and version checks are deterministic Python code.
