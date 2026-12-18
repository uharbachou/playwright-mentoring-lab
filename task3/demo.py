#!/usr/bin/env python3
"""Run the Task 3 demos from any working directory."""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PHOENIX = "http://127.0.0.1:6006"
MODELS = {
    "deepseek": "azure/DeepSeek-V4.1-Flash-1017",
    "mini": "azure/gpt-4.1-mini-2025-04-14",
    "nano": "azure/gpt-4.1-nano-2025-04-14",
    "full": "azure/gpt-4.1-2025-04-14",
}
# Each filter selects the existing agent and Phoenix checks for one conversion.
SCENARIOS = {
    "quick": ("to_json", "feature"),
    "gherkin": ("to_gherkin", "json"),
    "human": ("clarify or human_in_the_loop", "feature"),
}


def phoenix_ready():
    try:
        with urlopen(PHOENIX + "/arize_phoenix_version", timeout=1) as response:
            return response.read(64).decode().strip().split(".")[0].isdigit()
    except (URLError, TimeoutError, UnicodeError):
        return False


def start_phoenix():
    if not phoenix_ready():
        directory = ROOT / ".phoenix"
        directory.mkdir(exist_ok=True)
        log = directory / "demo.log"
        print("Запускаю Phoenix…", flush=True)
        with log.open("a") as output:
            server = subprocess.Popen(
                [VENV / "bin/phoenix", "serve"],
                env=dict(os.environ, PHOENIX_HOST="127.0.0.1", PHOENIX_TELEMETRY_ENABLED="false"),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        deadline = time.monotonic() + 60
        while not phoenix_ready():
            if server.poll() is not None or time.monotonic() > deadline:
                raise SystemExit(f"Phoenix недоступен. Проверьте {log}")
            time.sleep(0.5)
        print(f"Phoenix запущен в фоне. Для остановки: kill {server.pid}")
    print(f"Phoenix → {PHOENIX}/projects", flush=True)


def run_demo(mode, model):
    name = model.removeprefix("azure/").removesuffix("-2025-04-14")
    project = "task3-" + name.replace("/", "-")
    env = dict(os.environ, MODEL=model, PHOENIX_PROJECT_NAME=project)
    print(f"\nМодель — {model}  |  Проект — {project}", flush=True)
    command = [
        sys.executable,
        "-m",
        "pytest",
        "--phoenix",
        "-v",
        "--tb=short",
        "--disable-warnings",
    ]
    if mode == "full":
        return subprocess.run(command, env=env).returncode

    selection, extension = SCENARIOS[mode]
    source = ROOT / "data" / f"sample_test.{extension}"
    print(f"\nИсходный файл {source.name}\n{source.read_text()}\n", flush=True)
    if mode == "human":
        print("Целевой формат не указан. Тест имитирует ответ пользователя JSON.", flush=True)
    with tempfile.TemporaryDirectory(prefix="task3-") as directory:
        base = Path(directory) / "pytest"
        status = subprocess.run(command + ["-k", selection, "--basetemp", base], env=env).returncode
        outputs = [
            p
            for p in base.glob("*/*")
            if p.is_file()
            and p.name != f"case.{extension}"
            and not p.parent.is_symlink()
            and not p.is_symlink()
        ]
        for path in outputs:
            print(f"\nРезультат {path.name}\n{path.read_text()}")
        if not outputs:
            print("\nАгент не сохранил результат.")
        return status


def main():
    parser = argparse.ArgumentParser(
        description="Демонстрация Task 3. По умолчанию Gherkin → JSON."
    )
    parser.add_argument(
        "mode",
        nargs="?",
        default="quick",
        choices=[*SCENARIOS, "offline", "phoenix", "full"],
        help="quick → JSON, gherkin → BDD, human → уточнение, offline → без API, "
        "phoenix → интерфейс, full → весь набор",
    )
    parser.add_argument("--model", choices=[*MODELS, "all"], help="По умолчанию MODEL из .env")
    args = parser.parse_args()
    if args.model and args.mode in ("offline", "phoenix"):
        parser.error("Этот режим не использует модель.")
    if Path(sys.prefix) != VENV:
        python = VENV / "bin/python"
        if not python.is_file():
            raise SystemExit("Создайте .venv по инструкции в readme.md.")
        os.execv(python, [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])

    os.chdir(ROOT)
    if args.mode == "offline":
        return subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "python/tests/test_tools.py"]
        ).returncode

    os.environ["PHOENIX_WORKING_DIR"] = str(ROOT / ".phoenix")
    os.environ["PHOENIX_COLLECTOR_ENDPOINT"] = PHOENIX
    if args.mode == "phoenix":
        start_phoenix()
        return 0

    from dotenv import dotenv_values

    settings = dotenv_values(ROOT / ".env") | dict(os.environ)
    missing = [
        key
        for key in ("AZURE_API_KEY", "AZURE_API_BASE", "AZURE_API_VERSION")
        if not settings.get(key)
    ]
    if missing:
        parser.error(f"Заполните .env по образцу .env.example. Отсутствуют {', '.join(missing)}")
    if args.model:
        models = list(MODELS.values()) if args.model == "all" else [MODELS[args.model]]
    else:
        models = [settings.get("MODEL")]
    if not models[0]:
        parser.error("Укажите MODEL в .env или выберите --model mini.")
    if args.model == "all" and not settings.get("EVALUATOR_MODEL"):
        os.environ["EVALUATOR_MODEL"] = MODELS["mini"]
    judge = os.environ.get("EVALUATOR_MODEL") or settings.get("EVALUATOR_MODEL") or models[0]
    start_phoenix()
    print(f"Судья — {judge}")
    print("Запуск использует квоту API. Подробности в Phoenix → Spans → all spans → Annotations.")
    results = {model: run_demo(args.mode, model) for model in models}
    for model, code in results.items():
        print(f"{model} — {'OK' if code == 0 else f'pytest exit {code}'}")
    return max(abs(code) for code in results.values())


if __name__ == "__main__":
    sys.exit(main())
