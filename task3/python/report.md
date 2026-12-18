# Test case converter · Four-model evaluation

**18 December 2026 · EPAM DIAL · GPT-4.1 mini judge**

GPT-4.1 was the only model to pass all four task-completion checks. DeepSeek V4.1 Flash cost about one fifth as much for those requests and handled the simulated validator failure safely. Its two-scenario JSON file exposed a gap between the judge’s assessment and the required schema.

## Results

| Agent | Behavior checks | Task completion¹ | Phoenix quality | Tool calls² | Mean latency | Cost³ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-4.1 nano | 6/20 | 0/4 | 1/4 | 11/11 | 12.52 s | 0.00258 |
| GPT-4.1 mini | 15/20 | 3/4 | 3/4 | 19/19 | 20.37 s | 0.01430 |
| GPT-4.1 | 17/20 | 4/4 | 4/4 | 17/17 | 21.06 s | 0.08179 |
| DeepSeek V4.1 Flash | 18/20 | 3/4 | 4/4 | 19/19 | 27.88 s | 0.01649 |

¹ Task completion is part of the 20 behavior checks. Phoenix grades the content separately. The four requests were Gherkin to JSON, JSON to Gherkin, two scenarios to JSON and a missing target with a simulated JSON answer. Each ran once per model. The same executions supplied the latency, cost and Phoenix metrics. The judge used the mini deployment, including when rating mini itself.

² Phoenix’s built-in template initially treated “classical” and “JSON” as different formats. Original tool scores for nano, mini and full were 10/11, 17/19 and 16/17. We regraded all 47 tool spans with the lab’s format definitions and workflow context. The table uses this revised rubric for all four agents. It evaluates calls that occurred. Separate assertions detect omitted tools, unsafe order and missing files.

³ Estimated DIAL pricing units for all four attempts, excluding judge usage. The agent timer includes tool execution and report generation. Rates come from the DIAL model catalog on the run date. Multiply each token class by its rate per million and divide the sum by one million. Cached input is included in total input and charged only once.

| Model snapshot | Input | Cached input | Output | Rates per million, uncached / cached / output |
| --- | ---: | ---: | ---: | ---: |
| gpt-4.1-nano-2025-04-14 | 19,447 | 8,704 | 3,119 | 0.10 / 0.03 / 0.40 |
| gpt-4.1-mini-2025-04-14 | 28,202 | 16,512 | 4,980 | 0.40 / 0.10 / 1.60 |
| gpt-4.1-2025-04-14 | 30,125 | 11,776 | 4,901 | 2.00 / 0.50 / 8.00 |
| DeepSeek-V4.1-Flash-1017 | 54,834 | 36,864 | 9,067 | 0.30 / 0.006 / 1.20 |

## What failed

- **DeepSeek** passed 37/39 checks in 407.55 s, including all 11 offline and eight Phoenix checks. Its two-scenario output lacked top-level `description`, `prerequisites` and `steps`. The judge accepted it, but Pydantic rejected the saved file. The agent also wrote a file for mixed JSON and Gherkin input.
- **GPT-4.1** asked for the missing target, but wrote before validating. It skipped validation during the forced-failure test. **Mini** produced two files instead of asking for clarification and wrote despite failed validation. **Nano** reported success without writing the basic JSON result and produced unsupported XML.
- The 1 MiB whitespace-padded JSON test passed on DeepSeek. DIAL returned server errors on all three GPT runs. Those failures do not establish a GPT model limit.

The original GPT live runs passed 10/28, 20/28 and 24/28 checks respectively, before tool regrading. DeepSeek passed 26/28 live checks with the revised rubric. The GPT jobs ran concurrently and DeepSeek ran separately, so treat timing differences as indicative. For this sample, use GPT-4.1 for completion or mini for explicit, cost-sensitive requests. Validate the final serialized file before accepting any conversion.

[Run the comparison](../readme.md#demo)
