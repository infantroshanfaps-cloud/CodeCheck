import ast
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

try:
    from google import genai
except ImportError:
    genai = None

BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = os.environ.get("DATABASE_PATH", str(BASE_DIR / "codecheck.db"))
MAX_CODE_CHARS = int(os.environ.get("MAX_CODE_CHARS", "30000"))
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024

LANGUAGE_NAMES = {
    "c": "C", "cpp": "C++", "python": "Python", "java": "Java",
    "javascript": "JavaScript", "typescript": "TypeScript",
    "csharp": "C#", "go": "Go", "php": "PHP", "rust": "Rust"
}

def db():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection

def init_db():
    Path(DATABASE_PATH).parent.mkdir(parents=True, exist_ok=True)
    with db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                language TEXT NOT NULL,
                code TEXT NOT NULL,
                compiler_ok INTEGER,
                compiler_message TEXT,
                ai_explanation TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

def run_check(command, cwd, timeout=8):
    """Run a fixed syntax-check command; never execute the submitted program."""
    try:
        completed = subprocess.run(
            command, cwd=cwd, capture_output=True, text=True,
            timeout=timeout, check=False,
            env={"PATH": os.environ.get("PATH", ""), "LANG": "C.UTF-8",
                 "HOME": cwd, "TMPDIR": cwd}
        )
        output = (completed.stderr or completed.stdout or "").strip()
        return completed.returncode == 0, output[:8000]
    except subprocess.TimeoutExpired:
        return False, "Syntax checker timed out."
    except FileNotFoundError:
        return None, f"Required compiler/tool not installed: {command[0]}"

def compiler_check(code, language):
    if language == "python":
        try:
            ast.parse(code)
            return {"ok": True, "status": "Passed", "message": "Python syntax is valid.", "diagnostics": []}
        except SyntaxError as exc:
            msg = f"Line {exc.lineno}, column {exc.offset}: {exc.msg}"
            if exc.text:
                msg += f"\n{exc.text.rstrip()}"
            return {"ok": False, "status": "Issues found", "message": "Python parser found a syntax error.", "diagnostics": [msg]}

    with tempfile.TemporaryDirectory(prefix="codecheck_") as tmp:
        root = Path(tmp)
        if language == "c":
            file = root / "main.c"
            file.write_text(code, encoding="utf-8")
            cmd = ["gcc", "-std=c11", "-Wall", "-Wextra", "-fsyntax-only", str(file)]
        elif language == "cpp":
            file = root / "main.cpp"
            file.write_text(code, encoding="utf-8")
            cmd = ["g++", "-std=c++17", "-Wall", "-Wextra", "-fsyntax-only", str(file)]
        elif language == "javascript":
            file = root / "main.js"
            file.write_text(code, encoding="utf-8")
            cmd = ["node", "--check", str(file)]
        elif language == "typescript":
            file = root / "main.ts"
            file.write_text(code, encoding="utf-8")
            cmd = ["tsc", "--noEmit", "--pretty", "false", str(file)]
        elif language == "php":
            file = root / "main.php"
            file.write_text(code, encoding="utf-8")
            cmd = ["php", "-l", str(file)]
        elif language == "rust":
            file = root / "main.rs"
            file.write_text(code, encoding="utf-8")
            cmd = ["rustc", "--emit=metadata", "--crate-type=lib", str(file), "-o", str(root / "check.rmeta")]
        elif language == "go":
            file = root / "main.go"
            file.write_text(code, encoding="utf-8")
            # gofmt parses Go source but does not run it.
            cmd = ["gofmt", "-d", str(file)]
        elif language == "java":
            match = re.search(r"\bpublic\s+class\s+([A-Za-z_$][\w$]*)", code)
            class_name = match.group(1) if match else "Main"
            file = root / f"{class_name}.java"
            file.write_text(code, encoding="utf-8")
            cmd = ["javac", "-proc:none", "-d", str(root), str(file)]
        elif language == "csharp":
            return {"ok": None, "status": "Unavailable", "message": "C# syntax checking is not configured on this server yet.", "diagnostics": []}
        else:
            return {"ok": None, "status": "Unsupported", "message": "Language is not supported.", "diagnostics": []}

        ok, output = run_check(cmd, str(root))
        if ok is None:
            return {"ok": None, "status": "Unavailable", "message": output, "diagnostics": []}
        # gofmt -d emits formatting differences even for valid source; parse success has empty output.
        if language == "go" and output:
            return {"ok": True, "status": "Passed", "message": "Go syntax parsed successfully. Formatting differences are shown below.", "diagnostics": [output]}
        return {
            "ok": ok,
            "status": "Passed" if ok else "Issues found",
            "message": "Syntax check passed." if ok else "The syntax checker reported an issue.",
            "diagnostics": [output] if output else []
        }

def gemini_explain(code, language, compiler):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or genai is None:
        reason = "Gemini is not configured. Add GEMINI_API_KEY to your environment."
        if genai is None:
            reason = "Gemini SDK is missing. Install the requirements.txt packages."
        return {"available": False, "explanation": reason, "suggestions": [], "corrected_code": None}

    diagnostics = "\n".join(compiler.get("diagnostics", [])) or "No compiler diagnostics were returned."
    prompt = f"""You are CodeCheck, a patient programming tutor for learners.
Analyze the user's {LANGUAGE_NAMES[language]} source code.
Explain the likely issue(s) in clear beginner-friendly language.
Use the compiler feedback when relevant, but do not invent errors.
If the code appears valid, say so and mention any meaningful improvements.
Give 2-4 concise actionable suggestions.
Provide corrected code only if a correction is genuinely useful; otherwise use null.
Do not claim that the code was executed. It was only syntax-checked.
Return ONLY valid JSON with this exact shape:
{{"explanation":"...","suggestions":["..."],"corrected_code":null}}

Compiler feedback:
{diagnostics}

Source code:
```{LANGUAGE_NAMES[language]}
{code}
```"""
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        raw = (response.text or "").strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
        data = json.loads(raw)
        return {
            "available": True,
            "explanation": str(data.get("explanation", "No explanation returned."))[:6000],
            "suggestions": [str(x)[:500] for x in data.get("suggestions", [])[:6]],
            "corrected_code": str(data["corrected_code"])[:MAX_CODE_CHARS] if data.get("corrected_code") else None
        }
    except Exception as exc:
        app.logger.exception("Gemini request failed")
        return {"available": False, "explanation": f"Gemini request failed: {type(exc).__name__}. Check server logs and API configuration.", "suggestions": [], "corrected_code": None}

@app.get("/")
def home():
    return send_from_directory(BASE_DIR, "index.html")

@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "service": "CodeCheck API",
        "gemini_configured": bool(os.environ.get("GEMINI_API_KEY") and genai is not None)
    })

@app.post("/api/analyze")
def analyze():
    payload = request.get_json(silent=True) or {}
    code = payload.get("code", "")
    language = payload.get("language", "")
    if not isinstance(code, str) or not code.strip():
        return jsonify({"error": "Please provide source code."}), 400
    if len(code) > MAX_CODE_CHARS:
        return jsonify({"error": f"Code is too large. Maximum is {MAX_CODE_CHARS} characters."}), 413
    if language not in LANGUAGE_NAMES:
        return jsonify({"error": "Choose a supported programming language."}), 400

    compiler = compiler_check(code, language)
    ai = gemini_explain(code, language, compiler)
    console_parts = [f"Language: {LANGUAGE_NAMES[language]}", f"Syntax check: {compiler['status']}", compiler["message"]]
    if compiler["diagnostics"]:
        console_parts.extend(compiler["diagnostics"])
    console_parts.append("AI explanation: " + ("available" if ai["available"] else "unavailable"))
    console_text = "\n".join(console_parts)

    try:
        with db() as conn:
            conn.execute(
                """INSERT INTO analyses(language, code, compiler_ok, compiler_message, ai_explanation)
                   VALUES (?, ?, ?, ?, ?)""",
                (language, code, None if compiler["ok"] is None else int(compiler["ok"]),
                 compiler["message"], ai.get("explanation", ""))
            )
    except sqlite3.Error:
        app.logger.exception("Could not save analysis history")

    return jsonify({"compiler": compiler, "ai": ai, "console": console_text})

@app.get("/api/history")
def history():
    try:
        with db() as conn:
            rows = conn.execute(
                "SELECT id, language, compiler_ok, compiler_message, created_at FROM analyses ORDER BY id DESC LIMIT 50"
            ).fetchall()
        return jsonify({"items": [dict(row) for row in rows]})
    except sqlite3.Error:
        app.logger.exception("History lookup failed")
        return jsonify({"error": "History is temporarily unavailable."}), 500

@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Request is too large."}), 413

@app.errorhandler(429)
def too_many(_error):
    return jsonify({"error": "Too many requests. Please wait and try again."}), 429

init_db()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
