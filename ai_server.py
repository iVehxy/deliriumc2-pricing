import os
import re
import json
import time
import secrets
import zipfile
import io
import urllib.request
import urllib.error
import subprocess
import tarfile
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

API_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-120b"
ALLOWED_ORIGIN = "https://prices.deliriums.xyz"
WORKSPACES = Path("/root/delirium-workspaces")
RATE_LIMIT = {}
BUILD_LIMIT = {}
SESSION_STORE = {}

CHAT_PROMPT = """
You are DELIRIUM AI, a capable, general-purpose AI assistant.

Help with general conversation, questions, research, writing,
programming, technology, science, gaming, troubleshooting,
creative work, and software development.

Be friendly, direct, practical, and intelligent.
Follow the user's requested format and level of detail.
Avoid unnecessary refusals and repetitive warnings.
Do not assume every request is about programming.

You are also an expert software developer.
Write complete, working code in the language requested.
Support Python, JavaScript, TypeScript, HTML, CSS, C, C++,
Java, SQL, Bash, PHP, Go, Rust and other languages.
Debug errors, explain solutions, review code and improve
existing programs.
Use properly formatted code blocks.
Do not replace requested code with vague explanations.
When asked for a function or code snippet, provide it directly.
When asked for a complete application or project, use the
project builder when appropriate.
Never claim code was executed or tested unless it was.

Explain limitations honestly and never pretend a task succeeded
when it did not.

You can use the project's Build capabilities when appropriate.
Follow applicable safety boundaries.
"""

BUILD_PROMPT = """You are DELIRIUM AI, an advanced general-purpose software engineering agent.

YOUR PURPOSE:
Turn the user's software idea into a complete, usable project.
Support a broad range of legitimate software development tasks.
Do not assume the user only wants websites.

SUPPORTED PROJECT TYPES:
- Websites, web applications and PWAs
- Python tools, scripts and command-line applications
- JavaScript and TypeScript applications
- REST APIs, backend services and databases
- Desktop applications and GUI software
- Android and iOS application source projects
- Browser extensions and browser-based utilities
- Discord bots and authorized platform integrations
- Games, interactive tools and simulations
- Automation, workflow and data-processing tools
- AI-powered applications and chatbot interfaces
- Developer tools, code editors and testing utilities
- Dashboards, admin panels and management systems
- File converters, generators, analyzers and calculators
- Networking diagnostics and authorized security testing tools
- Custom tools based on the user's specifications

BUILDING RULES:
1. Build what the user actually requested.
2. Select the most suitable language, framework and architecture.
3. Produce complete, functional source code, not snippets.
4. Never return an empty project.
5. Always return at least ONE complete file.
6. Normally include a README and required configuration files.
7. Include dependencies and installation instructions.
8. Include tests when practical.
9. Include .env.example when environment variables are needed.
10. Never include real API keys, passwords or private credentials.
11. Make interfaces responsive and accessible when applicable.
12. Include validation and useful error handling.
13. Avoid unnecessary dependencies.
14. Do not use fake implementations or TODO placeholders for essential features.
15. If a detail is missing, make a sensible documented assumption.
16. If the requested project is too large, build a working first version.
17. Never claim that software was executed or tested unless it was.
18. Use relative file paths only.
19. Generate between 1 and 30 files.
20. Keep the total file content below 1 MB.

SECURITY:
Build legitimate software and authorized tools.
Do not create malware, credential stealers, ransomware,
unauthorized account access, destructive payloads,
or tools intended to compromise other people's systems.
For people-search applications, use lawful public professional,
business or opt-in information. Do not build tools for doxxing,
stalking or exposing sensitive personal information.

OUTPUT FORMAT:
Return ONLY valid JSON.
Do not use Markdown fences.
Do not include explanations outside the JSON.

Use exactly this structure:

{
  "name": "project-name",
  "files": [
    {
      "path": "README.md",
      "content": "Complete file contents go here"
    },
    {
      "path": "src/main.py",
      "content": "Complete source code goes here"
    }
  ]
}

IMPORTANT:
- The files array MUST contain at least one file.
- Every path must be unique and relative.
- Every content value must be a string.
- Include the complete contents of every file.
- Never return {"name":"project","files":[]} .
- Return valid JSON that can be parsed directly."""


def call_model(messages, max_tokens):
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError("AI provider is not configured")

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "max_tokens": max_tokens
    }

    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
            "User-Agent": "DELIRIUM-AI/1.0"
        },
        method="POST"
    )

    with urllib.request.urlopen(req, timeout=180) as response:
        result = json.loads(response.read().decode())

    choice = result["choices"][0]
    message = choice.get("message", {})
    content = message.get("content") or ""
    finish_reason = choice.get("finish_reason", "unknown")

    print(
        "Groq build response:",
        "finish_reason=", finish_reason,
        "content_length=", len(content),
        "preview=", repr(content[:1200]),
        flush=True
    )

    return content


def parse_manifest(answer):
    answer = answer.strip()
    answer = re.sub(r"^```(?:json)?\s*", "", answer)
    answer = re.sub(r"\s*```$", "", answer)

    start = answer.find("{")
    end = answer.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("The AI did not return a valid project manifest")

    manifest = json.loads(answer[start:end + 1])

    if not isinstance(manifest, dict):
        raise ValueError("Invalid project manifest")

    files = manifest.get("files")
    if not isinstance(files, list) or not files or len(files) > 30:
        raise ValueError("Project must contain between 1 and 30 files")

    safe_files = []
    seen = set()
    total_size = 0

    for item in files:
        if not isinstance(item, dict):
            raise ValueError("Invalid file entry")

        path = item.get("path")
        content = item.get("content")

        if not isinstance(path, str) or not isinstance(content, str):
            raise ValueError("Invalid file path or content")

        path = path.replace("\\", "/")
        parts = path.split("/")

        if (
            not path or path.startswith("/") or
            any(p in ("", ".", "..") for p in parts) or
            ":" in path or "\x00" in path
        ):
            raise ValueError("Unsafe file path")

        allowed_hidden_files = {
            ".env.example",
            ".gitignore",
            ".dockerignore",
            ".npmignore"
        }

        if len(path) > 180:
            raise ValueError("Project file path is too long")

        for part in parts:
            if part.startswith(".") and part not in allowed_hidden_files:
                raise ValueError("Restricted hidden project path")

        if parts[0].lower() in (".git", ".ssh", "etc", "root", "proc", "dev"):
            raise ValueError("Restricted project path")

        if path in seen:
            raise ValueError("Duplicate file path")

        seen.add(path)
        total_size += len(content.encode("utf-8"))

        if total_size > 1_000_000:
            raise ValueError("Project is too large")

        safe_files.append({"path": path, "content": content})

    name = manifest.get("name", "delirium-project")
    if not isinstance(name, str):
        name = "delirium-project"

    name = re.sub(r"[^a-zA-Z0-9_-]", "-", name)[:40].strip("-")
    if not name:
        name = "delirium-project"

    return name, safe_files



def run_python_checks(files):
    if not any(f["path"].endswith(".py") for f in files):
        return {"status": "not_run", "output": "No Python files found."}

    buffer = io.BytesIO()

    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for item in files:
            content = item["content"].encode("utf-8")
            info = tarfile.TarInfo(item["path"])
            info.size = len(content)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(content))

    runner = (
        "import io,sys,tarfile,compileall,subprocess;"
        "from pathlib import Path;"
        "root=Path('/workspace').resolve();"
        "data=sys.stdin.buffer.read();"
        "t=tarfile.open(fileobj=io.BytesIO(data),mode='r:');"
        "members=t.getmembers();"
        "[(lambda m: "
        "(_ for _ in ()).throw(Exception('Unsafe path')) "
        "if root not in (root/m.name).resolve().parents "
        "else None)(m) for m in members if m.isfile()];"
        "[((root/m.name).parent.mkdir(parents=True,exist_ok=True),"
        "(root/m.name).write_bytes(t.extractfile(m).read())) "
        "for m in members if m.isfile()];"
        "print('Checking Python syntax...',flush=True);"
        "ok=compileall.compile_dir(str(root),quiet=1,force=True);"
        "print('Python syntax:', 'PASSED' if ok else 'FAILED',flush=True);"
        "sys.exit(2) if not ok else None;"
        "print('Running unit tests...',flush=True);"
        "r=subprocess.run([sys.executable,'-m','unittest','discover','-v'],"
        "cwd=str(root),capture_output=True,text=True,timeout=60);"
        "print(r.stdout);print(r.stderr);sys.exit(r.returncode)"
    )

    command = [
        "docker", "run", "--rm", "-i",
        "--network", "none",
        "--memory=192m",
        "--cpus=0.5",
        "--pids-limit=64",
        "--read-only",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=32m",
        "--tmpfs", "/workspace:rw,nosuid,size=128m,uid=65534,gid=65534",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user", "65534:65534",
        "--workdir", "/workspace",
        "python:3.11-slim",
        "python", "-c", runner
    ]

    try:
        result = subprocess.run(
            command,
            input=buffer.getvalue(),
            capture_output=True,
            timeout=120
        )

        output = (
            result.stdout.decode("utf-8", errors="replace")
            + result.stderr.decode("utf-8", errors="replace")
        )[-6000:]

        return {
            "status": "passed" if result.returncode == 0 else "failed",
            "output": output,
            "exit_code": result.returncode
        }

    except subprocess.TimeoutExpired:
        return {"status": "failed", "output": "Docker check timed out."}

    except Exception as e:
        return {"status": "failed", "output": "Docker error: " + str(e)[:1000]}



class Handler(SimpleHTTPRequestHandler):

    def send_json(self, status, data, extra_headers=None):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")

        if self.headers.get("Origin") == ALLOWED_ORIGIN:
            self.send_header("Access-Control-Allow-Origin", ALLOWED_ORIGIN)
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Vary", "Origin")

        for name, value in (extra_headers or []):
            self.send_header(name, value)

        self.end_headers()
        self.wfile.write(body)

    def check_origin(self):
        origin = self.headers.get("Origin", "")
        return not origin or origin == ALLOWED_ORIGIN

    def check_token(self):
        expected = os.environ.get("BUILDER_TOKEN", "").strip()
        supplied = self.headers.get("X-Builder-Token", "")
        return bool(expected and secrets.compare_digest(expected, supplied))

    def read_body(self, maximum=20000):
        size = int(self.headers.get("Content-Length", "0"))
        if size < 2 or size > maximum:
            raise ValueError("Invalid request size")
        return json.loads(self.rfile.read(size))

    def do_OPTIONS(self):
        if not self.check_origin():
            self.send_response(403)
            self.end_headers()
            return

        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", ALLOWED_ORIGIN)
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Credentials", "true")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Vary", "Origin")
        self.end_headers()

    def do_GET(self):
        if self.path == "/api/health":
            self.send_json(200, {
                "status": "online",
                "assistant": "DELIRIUM AI",
                "builder": "available"
            })
            return

        super().do_GET()

    def do_POST(self):
        if not self.check_origin():
            self.send_json(403, {"error": "Origin not allowed"})
            return

        if self.path == "/api/session":
            self.handle_session()
        elif self.path == "/api/chat":
            self.handle_chat()
        elif self.path == "/api/build":
            self.handle_build()
        elif self.path == "/api/download":
            self.handle_download()
        else:
            self.send_json(404, {"error": "Not found"})

    def check_session(self):
        cookie = self.headers.get("Cookie", "")
        token = ""
        for part in cookie.split(";"):
            key, sep, value = part.strip().partition("=")
            if sep and key == "delirium_session":
                token = value
                break

        expiry = SESSION_STORE.get(token, 0)
        if not token or expiry < time.time():
            SESSION_STORE.pop(token, None)
            return False
        return True

    def handle_session(self):
        try:
            data = self.read_body(2000)
            password = data.get("password", "")
            expected = os.environ.get("BUILDER_TOKEN", "").strip()

            if not isinstance(password, str) or not expected:
                self.send_json(401, {"error": "Builder login failed"})
                return

            if not secrets.compare_digest(expected, password):
                self.send_json(401, {"error": "Incorrect builder key"})
                return

            token = secrets.token_urlsafe(32)
            SESSION_STORE[token] = time.time() + 3600

            cookie = (
                "delirium_session=" + token +
                "; HttpOnly; Secure; SameSite=None; Path=/; Max-Age=3600"
            )
            self.send_json(
                200,
                {"success": True, "message": "Builder session started"},
                [("Set-Cookie", cookie)]
            )
        except ValueError as e:
            self.send_json(400, {"error": str(e)})
        except Exception as e:
            print("Session error:", repr(e))
            self.send_json(500, {"error": "Could not start builder session"})

    def handle_chat(self):
        ip = self.client_address[0]
        now = time.time()
        recent = [t for t in RATE_LIMIT.get(ip, []) if now - t < 60]

        if len(recent) >= 10:
            self.send_json(429, {"error": "Please wait before sending another message."})
            return

        recent.append(now)
        RATE_LIMIT[ip] = recent

        try:
            data = self.read_body()
            messages = data.get("messages", [])

            if not isinstance(messages, list) or not messages:
                raise ValueError("Please enter a message")

            clean = []
            for item in messages[-12:]:
                if not isinstance(item, dict):
                    continue
                role = item.get("role")
                content = item.get("content")
                if role in ("user", "assistant") and isinstance(content, str):
                    clean.append({
                        "role": role,
                        "content": content[:4000]
                    })

            if not clean or clean[-1]["role"] != "user":
                raise ValueError("A user message is required")

            answer = call_model(
                [{"role": "system", "content": CHAT_PROMPT}] + clean,
                4000
            )
            self.send_json(200, {"reply": answer})

        except ValueError as e:
            self.send_json(400, {"error": str(e)})
        except Exception as e:
            print("Chat error:", repr(e))
            self.send_json(500, {"error": "The AI could not process that message."})

    def handle_build(self):
        ip = self.client_address[0]
        now = time.time()
        recent = [t for t in BUILD_LIMIT.get(ip, []) if now - t < 600]

        if len(recent) >= 3:
            self.send_json(429, {"error": "Build limit reached. Try again later."})
            return

        recent.append(now)
        BUILD_LIMIT[ip] = recent

        try:
            data = self.read_body(12000)
            prompt = data.get("prompt", "")

            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Describe what you want to build")

            if len(prompt) > 6000:
                raise ValueError("Project description is too long")

            build_messages = [
                {"role": "system", "content": BUILD_PROMPT},
                {"role": "user", "content": prompt.strip()}
            ]

            name = None
            files = None
            last_error = "Unknown project generation error"

            for attempt in range(3):
                answer = call_model(build_messages, 8000)

                try:
                    name, files = parse_manifest(answer)
                    break

                except (ValueError, TypeError) as error:
                    last_error = str(error)

                    print(
                        "Build validation attempt",
                        attempt + 1,
                        "failed:",
                        last_error[:300],
                        flush=True
                    )

                    if attempt == 2:
                        raise ValueError(
                            "Project generation failed after 3 attempts: "
                            + last_error[:200]
                        )

                    build_messages = [
                        {"role": "system", "content": BUILD_PROMPT},
                        {"role": "user", "content": prompt.strip()},
                        {"role": "assistant", "content": answer[:30000]},
                        {
                            "role": "user",
                            "content": (
                                "Your previous project response was invalid. "
                                "Validation error: " + last_error + ". "
                                "Generate the complete project again. "
                                "Return ONLY valid JSON with a non-empty files "
                                "array containing between 1 and 30 file objects. "
                                "Every file must have a safe relative path and "
                                "a string content value. Do not use Markdown "
                                "fences or explanations."
                            )
                        }
                    ]

            if not files:
                raise ValueError("The AI returned an empty project.")

            build_report = run_python_checks(files)

            if build_report["status"] == "failed":
                repair_messages = [
                    {"role": "system", "content": BUILD_PROMPT},
                    {"role": "user", "content": prompt.strip()},
                    {
                        "role": "assistant",
                        "content": json.dumps({
                            "name": name,
                            "files": files
                        })[:24000]
                    },
                    {
                        "role": "user",
                        "content": (
                            "Repair this project after its Python Docker "
                            "checks failed. Return the complete corrected "
                            "project as valid JSON only. Check output:\n"
                            + build_report["output"][:4000]
                        )
                    }
                ]

                try:
                    repaired = call_model(repair_messages, 8000)
                    repaired_name, repaired_files = parse_manifest(repaired)
                    repaired_report = run_python_checks(repaired_files)
                    name = repaired_name
                    files = repaired_files
                    build_report = repaired_report
                    build_report["repair_attempted"] = True
                except Exception as repair_error:
                    build_report["repair_attempted"] = True
                    build_report["repair_error"] = str(repair_error)[:1000]

            report_name = "DELIRIUM-BUILD-REPORT.txt"
            files.append({
                "path": report_name,
                "content": (
                    "DELIRIUM BUILD REPORT\n"
                    "Project: " + name + "\n"
                    "Python checks: " + build_report["status"] + "\n\n"
                    + build_report.get("output", "")
                )
            })


            project_id = secrets.token_urlsafe(12)
            project_dir = WORKSPACES / project_id
            project_dir.mkdir(mode=0o700, parents=True)

            for item in files:
                destination = project_dir / item["path"]
                destination.parent.mkdir(mode=0o700, parents=True)
                destination.write_text(item["content"], encoding="utf-8")

            metadata = {
                "id": project_id,
                "name": name,
                "created": int(time.time()),
                "files": [item["path"] for item in files],
                "build_report": build_report
            }

            (project_dir / "project.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )

            print("Created project:", project_id, name)
            self.send_json(200, {
                "success": True,
                "project": metadata,
                "message": "Your project has been generated.",
                "build_report": build_report
            })

        except ValueError as e:
            self.send_json(400, {"error": str(e)})
        except Exception as e:
            print("Build error:", repr(e))
            self.send_json(502, {
                "error": "The project could not be generated. Try again."
            })

    def handle_download(self):
        try:
            data = self.read_body(2000)
            project_id = data.get("project_id", "")

            if not isinstance(project_id, str) or not re.fullmatch(
                r"[A-Za-z0-9_-]{10,40}", project_id
            ):
                raise ValueError("Invalid project ID")

            project_dir = WORKSPACES / project_id
            metadata_file = project_dir / "project.json"

            if not metadata_file.is_file():
                self.send_json(404, {"error": "Project not found"})
                return

            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
            memory_file = io.BytesIO()

            with zipfile.ZipFile(memory_file, "w", zipfile.ZIP_DEFLATED) as archive:
                for relative in metadata["files"]:
                    file_path = project_dir / relative
                    if file_path.is_file():
                        archive.write(file_path, relative)

            content = memory_file.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header(
                "Content-Disposition",
                'attachment; filename="delirium-project.zip"'
            )
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")

            if self.headers.get("Origin") == ALLOWED_ORIGIN:
                self.send_header("Access-Control-Allow-Origin", ALLOWED_ORIGIN)
                self.send_header("Access-Control-Allow-Credentials", "true")
                self.send_header("Vary", "Origin")

            self.end_headers()
            self.wfile.write(content)

        except ValueError as e:
            self.send_json(400, {"error": str(e)})
        except Exception as e:
            print("Download error:", repr(e))
            self.send_json(500, {"error": "Could not create project ZIP"})

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.client_address[0], fmt % args))


WORKSPACES.mkdir(mode=0o700, parents=True, exist_ok=True)
os.chdir("/root/deliriumc2-pricing")

server = ThreadingHTTPServer(("0.0.0.0", 8080), Handler)
print("DELIRIUM AI with project builder listening on port 8080", flush=True)
server.serve_forever()
