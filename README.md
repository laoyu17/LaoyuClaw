# LaoyuClaw

A minimal ReAct coding agent CLI powered by DeepSeek (`deepseek-v4-flash`).

The model is given five sandboxed tools (read / write / edit files, grep, bash)
and loops — think, call a tool, observe — until the task is done. Every file and
shell operation is confined to the workspace directory.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## API key

Set `DEEPSEEK_API_KEY`, or keep an `deepseekAPI.md` (containing an `sk-...` key)
in a parent directory — it is discovered automatically and never committed.

```bash
export DEEPSEEK_API_KEY=sk-...
```

## Usage

```bash
laoyuclaw "create hello.py that prints hello and run it" --workspace ./ws
# or
python -m Laoyuclaw "..." -w ./ws
```

Options: `--workspace/-w`, `--model/-m`, `--reasoning-effort` (high|max),
`--max-steps`, `--quiet/-q`.

## Layout

```
src/Laoyuclaw/
├── core/       RuntimeState + workspace path sandbox
├── tools/      file/grep/bash tools + StructuredTool registry
├── providers/  DeepSeek model factory
└── cli/        Typer entry point + ReAct loop
```
