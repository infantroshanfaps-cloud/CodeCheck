
import os
import re
import json
import time
import logging
import requests

from flask import Flask, request, jsonify, send_from_directory
from google import genai

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024

logging.basicConfig(level=logging.INFO)

# =====================================
# CONFIGURATION
# =====================================

GEMINI_MODEL = os.environ.get(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

JUDGE0_URL = os.environ.get(
    "JUDGE0_API_URL",
    "https://ce.judge0.com"
).rstrip("/")

JUDGE0_API_KEY = os.environ.get("JUDGE0_API_KEY")

client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY else None
)

MAX_CODE_SIZE = 30000
MAX_INPUT_SIZE = 10000

# Judge0 language IDs
LANGUAGES = {
    "c": {
        "name": "C",
        "id": 50
    },
    "cpp": {
        "name": "C++",
        "id": 54
    },
    "python": {
        "name": "Python",
        "id": 71
    },
    "java": {
        "name": "Java",
        "id": 62
    },
    "javascript": {
        "name": "JavaScript",
        "id": 63
    },
    "typescript": {
        "name": "TypeScript",
        "id": 74
    },
    "csharp": {
        "name": "C#",
        "id": 51
    },
    "go": {
        "name": "Go",
        "id": 60
    },
    "php": {
        "name": "PHP",
        "id": 68
    },
    "rust": {
        "name": "Rust",
        "id": 73
    }
}


# =====================================
# JUDGE0 HEADERS
# =====================================

def judge0_headers():

    headers = {
        "Content-Type": "application/json"
    }

    if JUDGE0_API_KEY:
        headers["X-Auth-Token"] = JUDGE0_API_KEY

    return headers


# =====================================
# CODE EXECUTION
# =====================================

def execute_code(code, language, stdin=""):
    """
    Submit code to Judge0 and poll for a terminal result.
    The polling window is bounded to avoid occupying a Gunicorn worker forever.
    """
    language_info = LANGUAGES.get(language)
    if not language_info:
        raise ValueError("Unsupported programming language.")

    payload = {
        "source_code": code,
        "language_id": language_info["id"],
        "stdin": stdin,
        "cpu_time_limit": 2,
        "cpu_extra_time": 1,
        "wall_time_limit": 5,
        "memory_limit": 128000
    }

    response = requests.post(
        f"{JUDGE0_URL}/submissions/",
        params={"base64_encoded": "false", "wait": "false"},
        headers=judge0_headers(),
        json=payload,
        timeout=(5, 12)
    )
    response.raise_for_status()

    try:
        submission = response.json()
    except ValueError as error:
        raise RuntimeError(
            "Execution service returned an unreadable submission response."
        ) from error

    token = submission.get("token") if isinstance(submission, dict) else None
    if not token:
        raise RuntimeError(
            "Execution service did not return a submission token."
        )

    # Allow up to 55 seconds for Judge0 queueing and execution.
    deadline = time.monotonic() + 55
    last_status = "Queued"

    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        time.sleep(min(1.0, max(0, remaining)))

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break

        result_response = requests.get(
            f"{JUDGE0_URL}/submissions/{token}",
            params={
                "base64_encoded": "false",
                "fields": (
                    "stdout,stderr,compile_output,"
                    "message,status,time,memory"
                )
            },
            headers=judge0_headers(),
            timeout=(5, min(8, max(1, remaining)))
        )
        result_response.raise_for_status()

        try:
            result = result_response.json()
        except ValueError as error:
            raise RuntimeError(
                "Execution service returned an unreadable result response."
            ) from error

        if not isinstance(result, dict):
            raise RuntimeError(
                "Execution service returned an unexpected result format."
            )

        status = result.get("status") or {}
        status_id = status.get("id")
        last_status = status.get("description", "Unknown")

        # Judge0 status 1 = In Queue; 2 = Processing.
        if status_id not in (1, 2):
            return result

    raise TimeoutError(
        "Judge0 is still processing this submission after 55 seconds "
        f"(last status: {last_status}). Please try again."
    )


# =====================================
# FORMAT EXECUTION RESULTS
# =====================================

def format_execution(result):

    status = result.get("status", {})
    status_name = status.get(
        "description",
        "Unknown"
    )

    stdout = result.get("stdout") or ""
    stderr = result.get("stderr") or ""
    compile_output = result.get("compile_output") or ""
    message = result.get("message") or ""

    status_id = status.get("id")

    diagnostics = []

    if compile_output.strip():
        diagnostics.append(compile_output.strip())

    if stderr.strip():
        diagnostics.append(stderr.strip())

    if message.strip():
        diagnostics.append(message.strip())

    success = status_id == 3

    compiler = {
        "ok": success,
        "status": status_name,
        "message": (
            "Program compiled and executed successfully."
            if success else
            f"Execution result: {status_name}"
        ),
        "diagnostics": diagnostics
    }

    console = []

    console.append("CODECHECK EXECUTION")
    console.append("=" * 35)
    console.append(f"Status: {status_name}")

    if result.get("time") is not None:
        console.append(
            f"Execution time: {result['time']} seconds"
        )

    if result.get("memory") is not None:
        console.append(
            f"Memory used: {result['memory']} KB"
        )

    console.append("")

    if compile_output.strip():
        console.append("COMPILATION OUTPUT")
        console.append(compile_output.strip())
        console.append("")

    if stderr.strip():
        console.append("ERROR OUTPUT")
        console.append(stderr.strip())
        console.append("")

    if stdout.strip():
        console.append("PROGRAM OUTPUT")
        console.append("-" * 35)
        console.append(stdout.rstrip())
    elif success:
        console.append("PROGRAM OUTPUT")
        console.append("(Program completed without printing output.)")

    if message.strip():
        console.append("")
        console.append(f"Additional information: {message}")

    return compiler, "\n".join(console), stdout


# =====================================
# GEMINI AI ANALYSIS
# =====================================

def ai_analysis(code, language, compiler, execution_output):

    if not client:

        return {
            "available": False,
            "explanation": "Gemini API key is not configured.",
            "suggestions": [],
            "corrected_code": None
        }

    prompt = f"""
You are CodeCheck, an expert programming tutor.

Analyze the following {LANGUAGES[language]['name']} program.

SOURCE CODE:
{code}

EXECUTION STATUS:
{compiler['status']}

COMPILER FEEDBACK:
{compiler['diagnostics']}

PROGRAM OUTPUT:
{execution_output}

Explain:
1. What the program does.
2. Whether it contains errors.
3. Why the errors occurred.
4. How to improve the program.

Use simple beginner-friendly language.

If the code has errors, provide corrected code.
If the code is already correct, corrected_code should be null.

Return ONLY valid JSON:

{{
    "explanation": "Your explanation",
    "suggestions": [
        "Suggestion 1",
        "Suggestion 2"
    ],
    "corrected_code": null
}}
"""

    try:

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        result = (response.text or "").strip()

        result = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            result,
            flags=re.IGNORECASE
        )

        data = json.loads(result)

        suggestions = data.get("suggestions", [])

        if not isinstance(suggestions, list):
            suggestions = []

        corrected = data.get("corrected_code")

        return {
            "available": True,
            "explanation": str(
                data.get("explanation", "")
            )[:6000],
            "suggestions": [
                str(item)[:500]
                for item in suggestions[:6]
            ],
            "corrected_code": (
                str(corrected)[:MAX_CODE_SIZE]
                if isinstance(corrected, str)
                else None
            )
        }

    except Exception:

        app.logger.exception("Gemini analysis failed")

        return {
            "available": False,
            "explanation": "Gemini could not complete the analysis. Check the server logs.",
            "suggestions": [],
            "corrected_code": None
        }


# =====================================
# HOME PAGE
# =====================================

@app.route("/")
def home():

    return send_from_directory(
        os.path.dirname(os.path.abspath(__file__)),
        "index.html"
    )


# =====================================
# HEALTH CHECK
# =====================================

@app.route("/api/health")
def health():

    return jsonify({
        "status": "ok",
        "service": "CodeCheck",
        "gemini": bool(client),
        "execution_engine": "Judge0 CE",
        "supported_languages": list(LANGUAGES.keys())
    })


# =====================================
# MAIN ANALYSIS API
# =====================================

@app.route("/api/analyze", methods=["POST"])
def analyze():

    data = request.get_json(silent=True) or {}

    code = data.get("code", "")
    language = data.get("language", "")
    stdin = data.get("stdin", "")

    if not isinstance(code, str) or not code.strip():

        return jsonify({
            "error": "Please enter some code."
        }), 400

    if len(code) > MAX_CODE_SIZE:

        return jsonify({
            "error": "Code exceeds the maximum size."
        }), 413

    if not isinstance(stdin, str):

        return jsonify({
            "error": "Input must be text."
        }), 400

    if len(stdin) > MAX_INPUT_SIZE:

        return jsonify({
            "error": "Input exceeds the maximum size."
        }), 413

    if language not in LANGUAGES:

        return jsonify({
            "error": "Unsupported programming language."
        }), 400

    # Execute through isolated Judge0 service
    try:

        execution_result = execute_code(
            code,
            language,
            stdin
        )

        compiler, console, stdout = format_execution(
            execution_result
        )

    except requests.RequestException:

        app.logger.exception("Judge0 connection failed")

        return jsonify({
            "error": "Could not connect to the execution service. Please try again."
        }), 503

    except TimeoutError as error:

        return jsonify({
            "error": str(error)
        }), 504

    except Exception:

        app.logger.exception("Execution failed")

        return jsonify({
            "error": "Code execution failed. Please try again."
        }), 500

    # Gemini explanation
    ai = ai_analysis(
        code,
        language,
        compiler,
        stdout
    )

    return jsonify({

        "compiler": compiler,

        "ai": ai,

        "execution": {
            "status": execution_result.get(
                "status", {}
            ).get("description", "Unknown"),

            "stdout": stdout,

            "time": execution_result.get("time"),

            "memory": execution_result.get("memory")
        },

        "console": console

    })


# =====================================
# ERROR HANDLERS
# =====================================

@app.errorhandler(413)
def request_too_large(error):

    return jsonify({
        "error": "Request is too large."
    }), 413


@app.errorhandler(500)
def server_error(error):

    return jsonify({
        "error": "Internal server error."
    }), 500


# =====================================
# START APPLICATION
# =====================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
