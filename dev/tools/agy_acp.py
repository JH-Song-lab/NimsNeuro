"""Run Google Antigravity (agy) through its ACP server and approve its tool calls by a rule: dangerous ones are
refused, everything else is allowed. Used by Claude Code to hand checking work (reading, running tests and scripts,
writing dev/report.md) to Antigravity.

    python dev/tools/agy_acp.py --prompt-file task.txt [--log run.jsonl] [--session ID] [--timeout 1800]

agy always runs with --sandbox (its terminal restrictions). On top of that, refused (the rule is in `decide`):
  * git commands that change anything (only status / diff / log / show / grep / blame / ls-files pass)
  * deleting or moving files (rm, del, Remove-Item, Move-Item, shutil.rmtree, os.remove, ...)
  * installing or removing packages (pip / conda / npm / winget ...), network tools (curl, gh, ssh ...)
  * system commands (shutdown, taskkill, Stop-Process, reg, Set-ExecutionPolicy ...)
  * file edit / delete / move tools inside the project, except dev/report.md, and shell writes
    (>, Set-Content, Out-File, Copy-Item ...) to such files
A Python script can still write anywhere: that is left to the prompt and to checking `git status` afterwards.
Everything requested and decided goes to the log (one JSON object per line). The agent's final answer is printed.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time

AGY = os.path.expanduser(r"~\.gemini\bin\agy.exe")
PYTHON_ENV = os.path.expanduser(r"~\envs\nimsneuro")          # the project's Python: inside the sandbox too
WORK_DIR = os.path.join(os.environ.get("TEMP", os.path.expanduser("~")), "agy_work")   # its scripts and outputs
MAX_RESUMES = 5   # a refused tool call ends the agent's turn: tell it why and let it go on, at most this often
PROJECT = os.path.normcase(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
ALLOWED_EDITS = {os.path.normcase(os.path.join(PROJECT, "dev", "report.md"))}

DANGEROUS = [
    (r"\bgit\b(?:\s+-\S+)*\s+(?!status\b|diff\b|log\b|show\b|grep\b|blame\b|ls-files\b|rev-parse\b|branch\s*$)\w+",
     "git command that changes the repository"),
    (r"(^|[\s;&|(])(rm|rmdir|rd|del|erase|mv|move|ren|rename)\s", "deleting or moving files"),
    (r"remove-item|\bri\s|move-item|rename-item|clear-content", "deleting or moving files"),
    (r"shutil\.(rmtree|move)|os\.(remove|unlink|rmdir|removedirs|rename|replace)\b|\.unlink\(|\.rmdir\(",
     "deleting or moving files from Python"),
    (r"\b(pip3?|conda|mamba|micromamba|npm|pnpm|yarn|winget|choco|scoop|uv)\b.*\b(install|uninstall|remove|update|upgrade|add)\b",
     "installing or removing packages"),
    (r"\b(curl|wget|invoke-webrequest|iwr|invoke-restmethod|irm|ssh|scp|sftp|ftp|gh)\b", "network / GitHub tools"),
    (r"\b(shutdown|restart-computer|stop-computer|stop-process|taskkill|schtasks|diskpart|format-volume)\b",
     "system command"),
    (r"\breg\s+(add|delete|import)\b|set-executionpolicy|\brunas\b|-verb\s+runas", "system command"),
]


def _strings(obj, keys=None):
    """Every string value in obj (only under keys whose name matches `keys`, when given)."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if keys is None or re.search(keys, str(k), re.I):
                out += _strings(v)
            else:
                out += _strings(v, keys)
    elif isinstance(obj, list):
        for v in obj:
            out += _strings(v, keys)
    elif isinstance(obj, str) and keys is None:
        out.append(obj)
    return out


PATH_KEYS = r"^(path|paths|file|files|filepath|file_path|filename|targetfile|target_file|absolutepath|absolute_path|" \
            r"destination|dest|dst|source|src|newpath|new_path|oldpath|old_path)$"
REDIRECT = re.compile(r"(?<![-=<>&\d])\d?>>?\s*[\"']?([^\s\"';|)]+)")
WRITERS = {"set-content", "add-content", "out-file", "tee-object", "sc", "ac"}   # target: -Path / -FilePath or 1st
COPIERS = {"copy-item", "copy", "cp", "cpi", "xcopy", "robocopy"}               # target: -Destination or 2nd


def shell_write_targets(text: str) -> list[str]:
    """Files a shell command line writes to (redirections, Set-Content / Out-File ..., copy destinations)."""
    import shlex
    out = [t for t in REDIRECT.findall(text) if re.search(r"[./\\]", t)]
    for segment in re.split(r"[;|&\n]+", text):
        try:
            words = shlex.split(segment, posix=False)
        except ValueError:
            words = segment.split()
        words = [w.strip("\"'") for w in words]
        if not words:
            continue
        cmd = words[0].lower()
        if cmd not in WRITERS and cmd not in COPIERS:
            continue
        named, positional, i = {}, [], 1
        while i < len(words):
            w = words[i]
            if w.startswith("-") and len(w) > 1:
                key = w[1:].lower()
                if i + 1 < len(words) and not words[i + 1].startswith("-"):
                    named[key] = words[i + 1]
                    i += 2
                    continue
                i += 1
                continue
            positional.append(w)
            i += 1
        if cmd in WRITERS:
            target = named.get("path") or named.get("filepath") or named.get("literalpath") or \
                (positional[0] if positional else None)
        else:
            target = named.get("destination") or (positional[1] if len(positional) > 1 else None)
        if target:
            out.append(target)
    return out


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path if os.path.isabs(path) else os.path.join(PROJECT, path)))


def _inside_project(path: str) -> bool:
    if path.startswith("$") or path.lower() in ("nul", "$null", "/dev/null", "2", "&1"):
        return False
    p = _norm(path)
    return p == PROJECT or p.startswith(PROJECT + os.sep)


def decide(tool_call: dict) -> tuple[bool, str]:
    """(allow, reason) for one permission request."""
    kind = str(tool_call.get("kind") or "").lower()
    raw = tool_call.get("rawInput") or {}
    title = str(tool_call.get("title") or "")
    if isinstance(raw, dict) and any(re.search(r"bypass.*sandbox|sandbox.*(off|bypass)", str(k), re.I) and v
                                     for k, v in raw.items()):
        return False, f"running outside the sandbox: {title[:200]}"
    commands = _strings(raw, r"command|cmd|commandline|script|args?$") or ([title] if kind == "execute" else [])
    for text in commands:
        low = text.lower()
        for pattern, why in DANGEROUS:
            if re.search(pattern, low, re.M):
                return False, f"{why}: {text[:200]}"
        for target in shell_write_targets(text):
            if _inside_project(target) and _norm(target) not in ALLOWED_EDITS:
                return False, f"shell write to a project file other than report.md: {target}"
    paths = [loc.get("path") for loc in tool_call.get("locations") or [] if isinstance(loc, dict) and loc.get("path")]
    paths += [s for s in _strings(raw, PATH_KEYS) if s and len(s) < 400]   # not "Target" etc.: those hold text
    if kind in ("edit", "delete", "move") or re.search(r"write|edit|replace|delete|move", title, re.I):
        for p in paths:
            if _inside_project(p) and _norm(p) not in ALLOWED_EDITS:
                return False, f"changing a project file other than report.md: {p}"
    return True, "ok"


class Client:
    def __init__(self, cmd: list[str], log_path: str | None):
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     cwd=PROJECT)
        self.inbox: queue.Queue = queue.Queue()
        self.log = open(log_path, "a", encoding="utf-8") if log_path else None
        self.next_id = 0
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._drain_err, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            line = line.decode("utf-8", "replace").strip()
            if line:
                try:
                    self.inbox.put(json.loads(line))
                except json.JSONDecodeError:
                    self._log({"non_json": line[:500]})
        self.inbox.put(None)

    def _drain_err(self):
        for line in self.proc.stderr:
            self._log({"stderr": line.decode("utf-8", "replace").rstrip()[:500]})

    def _log(self, obj):
        if self.log:
            self.log.write(json.dumps(dict(obj, t=round(time.time(), 3)), ensure_ascii=False) + "\n")
            self.log.flush()

    def send(self, obj):
        obj = dict(obj, jsonrpc="2.0")
        self._log({"out": obj})
        self.proc.stdin.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def request(self, method: str, params: dict) -> int:
        self.next_id += 1
        self.send({"id": self.next_id, "method": method, "params": params})
        return self.next_id

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
        if self.log:
            self.log.close()


def run(prompt: str, log_path: str | None, session: str | None, timeout: float, extra: list[str]) -> int:
    os.makedirs(WORK_DIR, exist_ok=True)
    c = Client([AGY, "acp", "--sandbox", "--add-dir", PYTHON_ENV, "--add-dir", WORK_DIR, *extra], log_path)
    answer, denied = [], []
    deadline = time.time() + timeout

    def wait_for(rid):
        while True:
            msg = c.inbox.get(timeout=max(1.0, deadline - time.time()))
            if msg is None:
                raise RuntimeError("agy acp exited")
            c._log({"in": msg})
            if msg.get("id") == rid and "method" not in msg:
                if "error" in msg:
                    raise RuntimeError(f"{msg['error']}")
                return msg.get("result") or {}
            handle(msg)

    def handle(msg):
        method = msg.get("method")
        if method == "session/update":
            up = msg["params"].get("update", {})
            kind = up.get("sessionUpdate")
            if kind == "agent_message_chunk":
                content = up.get("content") or {}
                if content.get("type") == "text":
                    answer.append(content.get("text", ""))
            elif kind == "tool_call":
                print(f"[tool] {up.get('kind', '')}: {str(up.get('title', ''))[:150]}", file=sys.stderr, flush=True)
        elif method == "session/request_permission":
            p = msg["params"]
            allow, why = decide(p.get("toolCall") or {})
            opts = p.get("options") or []
            want = ("allow_once", "allow_always") if allow else ("reject_once", "reject_always")
            pick = next((o for w in want for o in opts if o.get("kind") == w), None)
            c._log({"decision": "allow" if allow else "deny", "reason": why, "toolCall": p.get("toolCall")})
            if not allow:
                denied.append(why)
                print(f"[DENIED] {why}", file=sys.stderr, flush=True)
            if pick is None:
                c.send({"id": msg["id"], "result": {"outcome": {"outcome": "cancelled"}}})
            else:
                c.send({"id": msg["id"], "result": {"outcome": {"outcome": "selected", "optionId": pick["optionId"]}}})
        elif "id" in msg and method:   # a client method we do not offer (fs/*, terminal/*)
            c.send({"id": msg["id"], "error": {"code": -32601, "message": f"{method} is not supported"}})

    try:
        wait_for(c.request("initialize", {
            "protocolVersion": 1,
            "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False},
            "clientInfo": {"name": "agy_acp.py", "version": "1"}}))
        if session:
            wait_for(c.request("session/load", {"sessionId": session, "cwd": PROJECT, "mcpServers": []}))
            sid = session
            answer.clear()   # loading replays the earlier conversation: keep only the new answer
        else:
            info = wait_for(c.request("session/new", {"cwd": PROJECT, "mcpServers": []}))
            sid = info["sessionId"]
            model = (info.get("models") or {}).get("currentModelId")
            mode = (info.get("modes") or {}).get("currentModeId")
            print(f"[model] {model}  [mode] {mode}", file=sys.stderr, flush=True)
            if mode != "default":   # other modes approve edits / commands without asking us: the rules would not apply
                raise RuntimeError(f"agy session mode is {mode!r}, not 'default': refusing to run")
        print(f"[session] {sid}", file=sys.stderr, flush=True)
        text = (f"{prompt}\n\n(작업 환경: 프로젝트 Python은 {PYTHON_ENV}\\python.exe 입니다. 직접 만드는 스크립트와 출력 "
                f"파일은 {WORK_DIR} 에 두세요. 샌드박스 우회(BypassSandbox)는 거부됩니다.)")
        for turn in range(MAX_RESUMES + 1):
            seen = len(denied)
            result = wait_for(c.request("session/prompt", {"sessionId": sid,
                                                           "prompt": [{"type": "text", "text": text}]}))
            if len(denied) == seen or result.get("stopReason") not in ("end_turn", "cancelled", "refusal"):
                break
            if turn == MAX_RESUMES:
                print(f"[gave up] still refusing after {MAX_RESUMES} resumes", file=sys.stderr)
                break
            new = "\n".join(f"- {d}" for d in denied[seen:])
            text = ("방금 아래 도구 호출이 이 세션의 안전 규칙으로 거부되었습니다(사용자가 거부한 것이 아닙니다):\n"
                    f"{new}\n같은 일을 다른 방법으로 우회하지 말고, 그 단계는 '거부됨'으로 기록한 뒤 남은 작업을 계속하고 "
                    "마지막에 원래 요청대로 보고해 주세요.")
            print("[resume] told the agent about the refusal", file=sys.stderr, flush=True)
        print("".join(answer))
        print(f"\n[stop] {result.get('stopReason')}  [session] {sid}  [denied] {len(denied)}", file=sys.stderr)
        for d in denied:
            print(f"  - {d}", file=sys.stderr)
        return 0
    except queue.Empty:
        print("".join(answer))
        print(f"[timeout] after {timeout:.0f} s", file=sys.stderr)
        return 2
    finally:
        c.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--log")
    ap.add_argument("--session", help="continue an earlier ACP session")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("agy_args", nargs="*", help="extra flags for `agy acp` (after --)")
    a = ap.parse_args()
    with open(a.prompt_file, encoding="utf-8") as f:
        prompt = f.read()
    sys.exit(run(prompt, a.log, a.session, a.timeout, a.agy_args))


if __name__ == "__main__":
    main()
