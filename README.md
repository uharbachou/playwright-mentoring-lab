# Playwright Mentoring Lab

Each lab is a self-contained subproject in a top-level `task<N>/` directory.

| Lab | Project |
| --- | --- |
| Task 2 | [Testing CandidateCVReviewer](task2/README.md) |

## Run Task 2 offline

```bash
cd task2
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pytest -m "not live"
```

See the [Task 2 README](task2/README.md) for model-backed tests and the [pytest report](task2/pytest-report.txt) for recorded results.

## Add a lab

Create the next `task<N>/` directory and keep its setup instructions, dependency files, lockfiles, tests, and any `.env.example` there. Run the lab's commands from its directory. The root `.gitignore` covers local credentials, dependencies, caches, and generated reports across subprojects.
