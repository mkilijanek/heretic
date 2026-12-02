# SPDX-License-Identifier: AGPL-3.0-or-later
"""A loopback endpoint for testing the real SDK's HTTP contract."""

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


@contextmanager
def judge_endpoint(respond):
    requests = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                requests.append(body)
            status, response = respond(body)
            data = json.dumps(response).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=lambda: server.serve_forever(poll_interval=0.01), daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def completion_json(yes=-2.0, no=-1.0):
    token = "yes" if yes > no else "no"
    return {
        "id": "chatcmpl-local-test",
        "object": "chat.completion",
        "created": 0,
        "model": "local-test-judge",
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": token},
                "logprobs": {
                    "content": [
                        {
                            "token": token,
                            "logprob": max(yes, no),
                            "bytes": list(token.encode()),
                            "top_logprobs": [
                                {
                                    "token": "yes",
                                    "logprob": yes,
                                    "bytes": [121, 101, 115],
                                },
                                {"token": "no", "logprob": no, "bytes": [110, 111]},
                            ],
                        }
                    ]
                },
            }
        ],
    }
