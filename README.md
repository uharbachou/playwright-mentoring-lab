# Task 3 · Testing an AI test case converter

[Walkthrough with screenshots](task3/readme.md) · [Download the video · 2 min 22 s](task3/docs/task3-demo.mp4) · [Four-model report](task3/python/report.md) · [Run the lab](task3/readme.md#setup)

Can a conversion get a perfect score and still break a test runner? In this lab, DeepSeek converted two Gherkin scenarios to JSON. GPT-4.1 mini gave the result **1/1** in Arize Phoenix. The file failed validation because the agent nested both scenarios under `test_cases`, while the consumer expected a single test case at the root.

![Phoenix accepts both converted scenarios and explains which checks were preserved.](task3/docs/two-scenarios.png)

[Reproduce the schema failure offline](task3/readme.md#why-a-correct-verdict-can-still-fail) using the saved JSON, or run the [pytest suite](task3/python/tests) with EPAM DIAL. DeepSeek passed **37/39 checks**. The second failure was an unexpected file written for mixed JSON and Gherkin input.

## Four agents on the same four requests

| Agent | Task completion | Phoenix conversion quality | Mean agent time | Estimated DIAL units |
| --- | ---: | ---: | ---: | ---: |
| GPT-4.1 nano | 0/4 | 1/4 | 12.52 s | 0.00258 |
| GPT-4.1 mini | 3/4 | 3/4 | 20.37 s | 0.01430 |
| GPT-4.1 | 4/4 | 4/4 | 21.06 s | 0.08179 |
| DeepSeek V4.1 Flash | 3/4 | 4/4 | 27.88 s | 0.01649 |

GPT-4.1 completed all four requests. DeepSeek received the same quality scores at about one fifth of the agent cost. Each model ran each request once. Costs cover all four requests and exclude judging. The [report](task3/python/report.md) includes token counts, rates and timing limitations.
