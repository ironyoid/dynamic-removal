import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIECES = HERE.parent / "data_samples/dynamic/annotation"


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args):
        super().__init__(*args, directory=str(PIECES))

    def answer(self, content, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write(content)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        if self.path == "/":
            self.answer((HERE / "page.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/pieces":
            clips = sorted(p.name for p in PIECES.glob("new_*") if (p / "answers.json").is_file())
            self.answer(json.dumps(clips).encode(), "application/json")
        else:
            super().do_GET()

    def do_POST(self):
        folder = PIECES / Path(self.path).name
        if not folder.name.startswith("new_") or not (folder / "answers.json").is_file():
            self.send_error(404)
            return
        answers = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        (folder / "answers.json").write_text(json.dumps(answers))
        self.answer(b"saved", "text/plain")

    def log_message(self, *args):
        pass

print("Open http://localhost:8000    (stop with Ctrl+C)")
ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
