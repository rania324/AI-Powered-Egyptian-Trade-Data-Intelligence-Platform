# -*- coding: utf-8 -*-
"""Offline GGUF generation for EgyptTradeAI — fast version (v4).

Why the old version was slow / showed no answer:
  1) Every question started llama-cli.exe from scratch, so the model was
     loaded from disk again on every click (often 10–60 s before the first word).
  2) Recent llama-cli builds open an interactive chat when the model has a chat
     template; with no keyboard input the process waits until the timeout, so
     Streamlit never received an answer.
  3) generate_pdf_answer() built its prompt with "\\n" (a literal backslash + n),
     which broke the Qwen chat template.

The fix:
  * llama-server.exe is started ONCE in the background and kept alive, so the
    model stays in RAM between questions.
  * Requests go to its OpenAI-compatible /v1/chat/completions endpoint with
    streaming, so the answer appears word by word in Streamlit.
  * The server applies the model's own chat template (no hand-written tags).
  * The fixed part of the prompt (system + context) is sent first, so the
    server's prompt cache can reuse it for follow-up questions.

Falls back to a one-shot CLI (llama-completion.exe, or llama-cli.exe in
non-interactive mode) only if llama-server.exe is not found.
No extra Python packages are needed (standard library only).
"""
from __future__ import annotations

import atexit
import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterator

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_DIR / "models" / "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
HOST = "127.0.0.1"
PORT = int(os.getenv("EGYPTTRADE_LLM_PORT", "8089"))
CTX_SIZE = int(os.getenv("EGYPTTRADE_CTX", "8192"))
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Grammar that forbids Cyrillic, Chinese, Japanese and Korean characters.
# Small Qwen models sometimes drift into them mid-word ("ونормالية").
_ALLOWED = r"[^\u0400-\u052F\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uFF00-\uFFEF]*"
NO_FOREIGN_SCRIPTS = "root ::= " + _ALLOWED


def grammar_starting_with(prefix: str) -> str:
    """Force the first words of the answer (e.g. '**الخلاصة:** '). Once the model has
    started in Arabic it keeps writing Arabic instead of switching to English."""
    return f'root ::= "{prefix}" rest\nrest ::= {_ALLOWED}'


# ----------------------------------------------------------------- prompts
FORMAT_RULES = (
    "نسّق الإجابة دائمًا بصيغة Markdown بهذا الترتيب:\n"
    "1) ابدأ بـ **الخلاصة:** ثم سطر أو سطرين يجيبان مباشرة عن السؤال.\n"
    "2) عنوان فرعي `### التفاصيل` ثم نقاط قصيرة (كل نقطة فكرة واحدة).\n"
    "3) استخدم جدولًا فقط عند المقارنة بين عناصر أو أرقام.\n"
    "لا تكرر السؤال، ولا تكتب مقدمات أو خاتمة إنشائية."
)

TERM_RULES = (
    "قواعد اللغة: اكتب جملًا عربية فصيحة كاملة. المصطلح التقني يُكتب بالإنجليزية كما هو "
    "مرة واحدة كاملة (مثل Self-Attention أو Encoder) ولا تكتب كلمة نصفها عربي ونصفها إنجليزي، "
    "ولا تضف سوابق أو لواحق عربية للكلمات الإنجليزية. لا تستخدم أي حروف غير العربية والإنجليزية. "
    "لا تنقل عناوين الأشكال والرسوم كما هي، ولا تكرر نفس الفكرة في أكثر من نقطة. "
    "لا تزد عن 6 نقاط.\n"
)

ASSISTANT_SYSTEM = (
    "أنت مساعد تحليلي داخل نظام EgyptTradeAI. أجب بالعربية الواضحة. "
    "اعتمد فقط على البيانات الموجودة في السياق، ولا تخترع أرقامًا أو أسماء أعمدة أو حقائق. "
    "إذا لم تتوفر المعلومة في السياق فقل ذلك صراحة.\n" + TERM_RULES + "\n" + FORMAT_RULES
)

PDF_SYSTEM_EN = (
    "You answer using ONLY the excerpts from one document. Write clear English. "
    "Do not use outside knowledge. If the excerpts do not cover something, say: "
    "\"The retrieved excerpts do not cover this point.\" "
    "After each fact add a citation like (p. N) using only page numbers shown in the context. "
    "Do not copy figure labels; do not repeat ideas; at most 6 bullet points.\n\n"
    "Format in Markdown: start with **Summary:** and one or two lines answering directly, then `### Details` "
    "with short bullets, and a table only when comparing items."
)

PDF_SYSTEM = (
    "أنت مساعد يجيب اعتمادًا على مقتطفات من مستند محدد فقط. اكتب بالعربية الواضحة. " + TERM_RULES +
    "لا تستخدم معرفتك العامة ولا تستنتج حقائق غير منصوص عليها. "
    "إذا لم تذكر المقتطفات معلومة فقل: «لا يوضح المستند هذه النقطة ضمن المقاطع المسترجعة». "
    "ضع بعد كل معلومة استشهادًا بالشكل (ص N) حيث N رقم الصفحة المذكور في السياق فقط. "
    "لا تغيّر المصطلحات الواردة في المستند، وتجنب التكرار.\n\n" + FORMAT_RULES
)


# ------------------------------------------------------------- discovery
def model_path() -> Path:
    configured = os.getenv("EGYPTTRADE_GGUF", "").strip()
    path = Path(configured).expanduser() if configured else DEFAULT_MODEL
    return path.resolve()


def _find_exe(names: list[str], env_var: str) -> Path | None:
    configured = os.getenv(env_var, "").strip()
    if configured:
        path = Path(configured).expanduser()
        return path.resolve() if path.is_file() else None
    folders = [PROJECT_DIR / "llama.cpp", PROJECT_DIR / "llama.cpp" / "bin",
               PROJECT_DIR / "llama", PROJECT_DIR / "bin", PROJECT_DIR]
    for name in names:
        for folder in folders:
            if (folder / name).is_file():
                return (folder / name).resolve()
        for path in PROJECT_DIR.glob(f"*/{name}"):
            if path.is_file():
                return path.resolve()
    return None


def server_path() -> Path | None:
    return _find_exe(["llama-server.exe", "llama-server"], "LLAMA_CPP_SERVER")


def cli_path() -> Path | None:
    # llama-completion is the non-interactive tool in recent llama.cpp releases.
    return _find_exe(["llama-completion.exe", "llama-cli.exe", "llama-completion", "llama-cli"],
                     "LLAMA_CPP_CLI")


def model_status() -> tuple[bool, str]:
    model = model_path()
    if not model.is_file():
        return False, f"ملف النموذج غير موجود: {model}"
    server = server_path()
    if server is not None:
        return True, f"Model: {model.name} | Runtime: llama-server (سريع)"
    cli = cli_path()
    if cli is not None:
        return True, (f"Model: {model.name} | Runtime: {cli.name} (بطيء — ضعي llama-server.exe "
                      "بجانبه ليبقى النموذج محمّلًا في الذاكرة)")
    return False, ("لم يتم العثور على llama-server.exe. حمّلي نسخة Windows x64 (CPU) من "
                   "إصدارات llama.cpp الرسمية وفكّي الضغط داخل مجلد llama.cpp في المشروع.")


# ---------------------------------------------------------------- server
_server_lock = threading.Lock()
_server_proc: subprocess.Popen | None = None


def _port_open() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        return sock.connect_ex((HOST, PORT)) == 0


def _healthy() -> bool:
    try:
        with urllib.request.urlopen(f"http://{HOST}:{PORT}/health", timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def _stop_server():
    global _server_proc
    if _server_proc and _server_proc.poll() is None:
        _server_proc.terminate()
    _server_proc = None


def ensure_server(threads: int, wait_seconds: int = 180) -> None:
    """Start llama-server once and wait until the model is loaded."""
    global _server_proc
    with _server_lock:
        if _healthy():
            return
        if not _port_open():
            exe = server_path()
            if exe is None:
                raise FileNotFoundError("llama-server.exe غير موجود.")
            log = open(PROJECT_DIR / "llama_server.log", "a", encoding="utf-8", errors="replace")
            _server_proc = subprocess.Popen(
                [str(exe), "-m", str(model_path()), "--host", HOST, "--port", str(PORT),
                 "-c", str(CTX_SIZE), "-t", str(threads), "-np", "1"],
                cwd=str(exe.parent), stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, creationflags=NO_WINDOW,
            )
            atexit.register(_stop_server)
        deadline = time.time() + wait_seconds
        while time.time() < deadline:
            if _server_proc is not None and _server_proc.poll() is not None:
                raise RuntimeError("توقف llama-server أثناء التحميل. راجعي llama_server.log في مجلد المشروع.")
            if _healthy():
                return
            time.sleep(0.5)
        raise TimeoutError("لم يكتمل تحميل النموذج خلال المهلة. راجعي llama_server.log.")


# ------------------------------------------------------------- generator
class LocalGenerator:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path).expanduser().resolve() if path else model_path()
        if not self.path.is_file():
            raise FileNotFoundError(f"لم يتم العثور على ملف النموذج: {self.path}")
        self.use_server = server_path() is not None
        self.cli = None if self.use_server else cli_path()
        if not self.use_server and self.cli is None:
            raise FileNotFoundError("لم يتم العثور على llama-server.exe أو llama-cli.exe.")
        self.threads = max(2, (os.cpu_count() or 4) - 1)
        if self.use_server:
            ensure_server(self.threads)  # model is loaded once, here

    # ---- core streaming call ------------------------------------------
    def stream_chat(self, system: str, user: str, max_tokens: int = 400,
                    temperature: float = 0.1, block_foreign: bool = True,
                    prefix: str = "") -> Iterator[str]:
        if not self.use_server:
            yield self._cli_once(system, user, max_tokens, temperature)
            return
        ensure_server(self.threads)
        payload = {
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "max_tokens": int(max_tokens), "temperature": temperature,
            # top_k + min_p cut off the rare, low-probability tokens that produce
            # broken words and random scripts; mild repeat penalty stops loops.
            "top_k": 20, "top_p": 0.8, "min_p": 0.05, "repeat_penalty": 1.08,
            "stream": True, "cache_prompt": True,
        }
        if block_foreign:
            payload["grammar"] = grammar_starting_with(prefix) if prefix else NO_FOREIGN_SCRIPTS
        request = urllib.request.Request(
            f"http://{HOST}:{PORT}/v1/chat/completions", data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            resp = urllib.request.urlopen(request, timeout=300)
        except urllib.error.HTTPError as exc:
            if block_foreign and exc.code == 400:
                # Older llama-server build without grammar support: retry without it.
                yield from self.stream_chat(system, user, max_tokens, temperature, False)
                return
            raise RuntimeError(f"خطأ من خادم النموذج: {exc}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"تعذر الاتصال بخادم النموذج: {exc}") from exc
        with resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    delta = json.loads(data)["choices"][0].get("delta", {})
                except (ValueError, KeyError, IndexError):
                    continue
                if delta.get("content"):
                    yield delta["content"]

    # ---- public helpers ------------------------------------------------
    def stream_assistant(self, question: str, context: str, max_tokens: int = 400):
        # Context lives in the system message so it is identical across questions
        # and the server can reuse its cached prefix -> faster follow-ups.
        system = ASSISTANT_SYSTEM + "\n\nالسياق (بيانات قاعدة البيانات):\n" + context[:9000]
        return self.stream_chat(system, question, max_tokens, temperature=0.2, prefix="**الخلاصة:** ")

    def stream_pdf_answer(self, instruction: str, context: str, max_tokens: int = 450,
                          answer_lang: str = "ar"):
        if answer_lang == "en":
            user = ("Excerpts from the selected file:\n" + context[:7000]
                    + "\n\nRequest:\n" + instruction + "\n\nAnswer in English.")
            return self.stream_chat(PDF_SYSTEM_EN, user, max_tokens, temperature=0.1, prefix="**Summary:** ")
        user = ("المقاطع المسترجعة من الملف المختار:\n" + context[:7000]
                + "\n\nالمطلوب:\n" + instruction
                + "\n\nأجب بالعربية حتى لو كانت المقاطع بالإنجليزية: ترجم المعنى ولا تنسخ الجمل الإنجليزية.")
        return self.stream_chat(PDF_SYSTEM, user, max_tokens, temperature=0.1, prefix="**الخلاصة:** ")

    # Backward-compatible non-streaming versions.
    def generate(self, instruction: str, context: str, max_tokens: int = 420) -> str:
        return "".join(self.stream_assistant(instruction, context, max_tokens)).strip()

    def generate_pdf_answer(self, instruction: str, context: str, max_tokens: int = 420) -> str:
        return "".join(self.stream_pdf_answer(instruction, context, max_tokens)).strip()

    # ---- fallback: one-shot CLI (slow, model reloads every time) --------
    def _cli_once(self, system: str, user: str, max_tokens: int, temperature: float) -> str:
        prompt = (f"<|im_start|>system\n{system}<|im_end|>\n"
                  f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
        command = [str(self.cli), "-m", str(self.path), "-p", prompt,
                   "-n", str(int(max_tokens)), "-t", str(self.threads), "-c", str(CTX_SIZE),
                   "--temp", str(temperature), "--no-display-prompt"]
        if "llama-cli" in self.cli.name:
            command.append("-no-cnv")  # never wait for keyboard input
        done = subprocess.run(command, cwd=str(self.cli.parent), capture_output=True,
                              stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
                              errors="replace", timeout=300, check=False,
                              creationflags=NO_WINDOW)
        output = (done.stdout or "").replace("<|im_end|>", "").strip()
        if done.returncode != 0 or not output:
            details = (done.stderr or output or "").strip()[-1500:]
            raise RuntimeError(f"فشل llama.cpp (exit={done.returncode}): {details}")
        return output
