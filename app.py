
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

# OnlineCompiler.io provides a Judge0-compatible API.
EXECUTION_API_URL = os.environ.get(
    "JUDGE0_API_URL",
    "https://api.onlinecompiler.io/api/judge0"
).rstrip("/")

# Prefer the new variable name; retain the old one during migration.
EXECUTION_API_KEY = (
    os.environ.get("ONLINECOMPILER_API_KEY")
    or os.environ.get("JUDGE0_API_KEY")
)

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

def execution_headers():

    if not EXECUTION_API_KEY:
        raise RuntimeError(
            "OnlineCompiler API key is missing. "
            "Set ONLINECOMPILER_API_KEY in your Render environment."
        )

    return {
        "Content-Type": "application/json",
        "X-Auth-Token": EXECUTION_API_KEY
    }


def raise_api_error(response, operation):

    try:
        details = response.json().get("error", "")
    except (ValueError, AttributeError):
        details = ""

    if response.status_code in (401, 403):
        message = (
            "OnlineCompiler authentication failed. Check that "
            "ONLINECOMPILER_API_KEY contains a valid REST API key."
        )
    elif response.status_code == 429:
        message = (
            "OnlineCompiler account limit reached (HTTP 429). "
            "Please wait and check your API usage and plan."
        )
    elif response.status_code == 503:
        message = (
            "OnlineCompiler could not accept the run right now (HTTP 503). "
            "Please wait a few seconds and try again."
        )
    else:
        message = f"OnlineCompiler {operation} failed (HTTP {response.status_code})."

    if details:
        message += f" Details: {str(details)[:300]}"

    raise RuntimeError(message)


# =====================================
# CODE EXECUTION
# =====================================

def execute_code(code, language, stdin=""):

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

    headers = execution_headers()
    submission_url = f"{EXECUTION_API_URL}/submissions/"

    # Retry temporary service-busy responses a maximum of 3 times.
    response = None
    for attempt in range(3):
        response = requests.post(
            submission_url,
            params={
                "base64_encoded": "false",
                "wait": "false"
            },
            headers=headers,
            json=payload,
            timeout=15
        )

        if response.status_code == 503 and attempt < 2:
            app.logger.warning(
                "OnlineCompiler is temporarily unavailable; retry %s/2",
                attempt + 1
            )
            time.sleep(1 * (2 ** attempt))
            continue

        if not response.ok:
            raise_api_error(response, "submission")

        break

    try:
        result = response.json()
    except ValueError as error:
        raise RuntimeError(
            "OnlineCompiler returned an invalid response. Please try again."
        ) from error

    token = result.get("token")

    # Some compatible APIs may return a completed result immediately.
    if not token and result.get("status", {}).get("id") not in (1, 2):
        return result

    if not token:
        raise RuntimeError(
            "OnlineCompiler did not return a submission token."
        )

    # Poll until execution finishes.
    for _ in range(60):

        time.sleep(0.5)

        result_response = requests.get(
            f"{EXECUTION_API_URL}/submissions/{token}",
            params={
                "base64_encoded": "false",
                "fields": (
                    "stdout,stderr,compile_output,"
                    "message,status,time,memory"
                )
            },
            headers=headers,
            timeout=15
        )

        if not result_response.ok:
            raise_api_error(result_response, "result retrieval")

        try:
            result = result_response.json()
        except ValueError as error:
            raise RuntimeError(
                "OnlineCompiler returned an invalid execution result."
            ) from error

        status = result.get("status", {})
        status_id = status.get("id")

        # Judge0-compatible status IDs: 1 = In Queue, 2 = Processing.
        if status_id not in (1, 2):
            return result

    raise TimeoutError(
        "Code execution took too long. Please try again."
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
        "execution_engine": "OnlineCompiler.io (Judge0-compatible API)",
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

    except RuntimeError as error:

        app.logger.warning("Execution service issue: %s", error)

        return jsonify({
            "error": str(error)
        }), 503

    except requests.RequestException:

        app.logger.exception("OnlineCompiler connection failed")

        return jsonify({
            "error": "Could not connect to OnlineCompiler.io. Please try again."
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
