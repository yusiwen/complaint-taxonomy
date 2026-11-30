#!/usr/bin/env python3
"""Serve an annotation packet over HTTP, so annotators open a link instead of a file.

The page is entirely client-side: answers live in the browser's localStorage and the
annotator exports a JSONL when they finish. **This process stores nothing** — no answer
files, no database, no sessions. Restarting it, or putting it behind a proxy that keeps
logs, changes nothing about the data, because there is no data here.

That is a deliberate trade, worth stating in both directions:

**What it buys.** Nothing about the answers can leak from the server, so a public host
only ever serves a static page. There is no state to clean up after the round, no
half-finished file to reconcile, and the port can be closed the moment the round ends.

**What it costs.** The server cannot show progress, cannot verify that both people
finished, and cannot recover an answer from a cleared cache or a different browser. The
annotators must export and send the file back. The export dialog therefore refuses to
hand over a file with blanks in it, and offers a "copy JSONL" button so the whole thing
can be pasted into a chat.

Identity: each annotator gets a link whose token names them, which fixes the export
filename and stops two people sharing a browser profile from overwriting each other.
Behind an identity-aware proxy (Authelia, oauth2-proxy) use `--trust-remote-user --host
127.0.0.1` instead: the URL then carries no secret and the annotator is whoever logged
in. The loopback bind is enforced because a request header is only trustworthy when the
proxy is the only thing that can set it.

**A shared password.** `--password` (or the `ANNOTATE_PASSWORD` env var, which does not
show up in `ps`) puts HTTP Basic in front of every route: without it the server answers
401 and never renders the page. **If you set no password, one is generated and printed at
startup** — the default must never be an open port. `--no-password` is the only way to
turn the gate off, and it is loud about it. Basic, not a login form, because it needs no session, no
cookie and no server-side state — which is the whole design. It is a gate, not a user
system: both annotators type the same password, and who they are still comes from the
link they were given. Send it over TLS only; Basic puts the password in a header, base64
is not encryption.

No third-party dependency: stdlib http.server only. It serves nothing but the routes
below — no static file handler, no directory listing — so there is no path to the corpus
or the ground-truth labels through this port. TLS is not implemented here; terminate it
at the proxy.

    uv run python tools/annotate_server.py --packet annotation \\
        --annotator A --annotator B --port 8787

Prints one URL per annotator. **Tokens are kept in a file** (`--tokens-file`, default
`annotation/tokens.json`): generated on first run, reused afterwards, so restarting does
not break links that have already been handed out. `--token A=...` overrides, and
`--tokens-file ""` goes back to fresh random tokens every start. Keep that file out of
version control — a token is a URL, and a URL in a public repo is a published URL.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import secrets
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import annotation_page as ap_page  # noqa: E402


def load_token_file(path):
    """{"tokens": {annotator: token}, "admin": token} or {} when absent."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_token_file(path, tokens, admin):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"tokens": tokens, "admin": admin}, f, indent=2)
    os.chmod(tmp, 0o600)  # links that outlive a restart are worth protecting
    os.replace(tmp, path)


class Presence:
    """Who has opened their link, in memory only.

    Not answers — the operator has no other way to tell "nobody started yet" from "the
    link is broken", and this is the smallest thing that answers that question. It is
    lost on restart, which is the point: it holds no state about the work.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._seen = {}

    def touch(self, who):
        with self._lock:
            now = time.strftime("%H:%M:%S")
            row = self._seen.setdefault(who, {"opens": 0, "first": now})
            row["opens"] += 1
            row["last"] = now

    def rows(self):
        with self._lock:
            return dict(self._seen)


class App:
    def __init__(self, args):
        self.args = args
        with open(os.path.join(args.packet, "packet.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        if args.set not in self.meta:
            sys.exit(f"[fatal] --set must be one of {sorted(self.meta)}")
        self.set = self.meta[args.set]
        with open(os.path.join(args.packet, self.set["items"]), encoding="utf-8") as f:
            self.items = [json.loads(line) for line in f if line.strip()]
        with open(os.path.join(args.packet, "codebook_cards.json"), encoding="utf-8") as f:
            self.cards = json.load(f)

        self.trust = bool(args.trust_remote_user)
        self.user_header = args.remote_user_header
        self.admin_user = args.admin_user
        self.annotators = list(args.annotator)
        self.presence = Presence()

        self.token_file = args.tokens_file
        stored = load_token_file(self.token_file) if self.token_file else {}
        pinned = dict(stored.get("tokens") or {})
        for spec in args.token or []:          # an explicit flag always wins
            who, _, tok = spec.partition("=")
            pinned[who] = tok
        self.tokens = {}
        self.tokens_from_file = bool(stored) and not args.token
        if not self.trust:
            changed = False
            for who in self.annotators:
                tok = pinned.get(who)
                if not tok:
                    tok = secrets.token_urlsafe(9)
                    changed = True
                self.tokens[tok] = who
            if len(set(self.tokens.values())) != len(self.tokens):
                sys.exit("[fatal] two annotators resolved to the same token")
            self.admin_token = args.admin_token or stored.get("admin") or \
                secrets.token_urlsafe(12)
            # Persist so a restart hands out the same links: colleagues already have
            # them, and a new token would 404 every open tab.
            if self.token_file and (changed or not stored or not stored.get("admin")):
                write_token_file(self.token_file,
                                 {w: t for t, w in self.tokens.items()},
                                 self.admin_token)
        else:
            self.admin_token = args.admin_token or stored.get("admin") or \
                secrets.token_urlsafe(12)
        self.password = args.password or ""

    def resolve(self, handler):
        """Who is this request from, or None to answer 404.

        Header mode is for the reverse-proxy deployment: the edge authenticates the
        person and passes their name in a header. Only safe because main() refuses to
        start it on a non-loopback address — otherwise anyone reaching the port could
        set that header themselves.
        """
        if self.trust:
            user = (handler.headers.get(self.user_header) or "").strip()
            return user if user in self.annotators else None
        token = handler.path.split("?")[0].strip("/").split("/")[0]
        return self.tokens.get(token)

    def page(self, who):
        self.presence.touch(who)
        return ap_page.render(
            self.set["set_zh"], [{"id": o["id"], "text": o["text"]} for o in self.items],
            self.cards, None, prefix=self.set["prefix"],
            set_name_en=self.set["set_en"], who=who, return_html=True)


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = "annotate-server"
        protocol_version = "HTTP/1.1"
        timeout = 30  # a stalled client must not hold a thread forever

        def log_message(self, format, *args):  # noqa: A002 - stdlib signature
            # The request line carries the annotator's token, so it must not reach a
            # log: on a public edge those files outlive the annotation round and are
            # read by more people than the two annotators.
            line = format % args
            for tok in app.tokens:
                if tok in line:
                    line = line.replace(tok, "<token>")
            sys.stderr.write(f"  {self.address_string()} {line}\n")

        def _send(self, code, body, ctype="text/html; charset=utf-8", close=False):
            raw = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            if close:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _404(self):
            self._send(404, "<h1>404</h1><p>check the link you were given.</p>")

        def _authorised(self):
            """HTTP Basic against one static password.

            The username is ignored: the password is the gate, and who the request
            belongs to is decided by the link, not by the credential. Returning False
            sends 401 with a challenge, which makes a browser prompt for it.
            """
            if not app.password:
                return True
            header = self.headers.get("Authorization") or ""
            if not header.lower().startswith("basic "):
                return False
            try:
                raw = base64.b64decode(header.split(None, 1)[1], validate=True)
                _, _, given = raw.decode("utf-8").partition(":")
            except Exception:  # noqa: BLE001 - malformed header is just "wrong"
                return False
            return secrets.compare_digest(given, app.password)

        def _unauthorised(self):
            # A wrong guess costs half a second; a browser arriving without credentials
            # gets its challenge immediately. Without this, 3 guesses took 11 ms total,
            # so a human-chosen password is guessable at thousands of tries a second.
            if self.headers.get("Authorization"):
                time.sleep(0.5)
            body = ("<h1>401</h1><p>this annotation server needs the password you were "
                    "given.</p>")
            raw = body.encode("utf-8")
            self.send_response(401)
            self.send_header("WWW-Authenticate",
                             'Basic realm="annotation", charset="UTF-8"')
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):  # noqa: N802 - stdlib naming
            if not self._authorised():
                self._unauthorised()
                return
            path = self.path.split("?")[0].rstrip("/") or "/"
            if path == "/favicon.ico":
                self._send(204, b"")
                return
            if path == "/admin":
                self._admin()
                return
            if app.trust:
                if path != "/":
                    self._404()
                    return
                who = app.resolve(self)
                if who:
                    self._send(200, app.page(who))
                else:
                    self._404()
                return
            parts = [x for x in path.strip("/").split("/") if x]
            who = app.tokens.get(parts[0]) if len(parts) == 1 else None
            if who:
                self._send(200, app.page(who))
            else:
                self._404()

        def do_POST(self):  # noqa: N802
            if not self._authorised():
                self._unauthorised()
                return
            # Nothing to receive: answers never leave the browser. Answering 405
            # explicitly tells a stale cached page what happened instead of hanging.
            # The body is never read, so the connection must be closed: otherwise the
            # next request line is parsed from the leftover body (measured: the server
            # answered "501 Unsupported method ('junkjunkjunkGET')").
            self.close_connection = True
            self._send(405, json.dumps(
                {"error": "this server stores nothing; export from the page instead"}),
                "application/json", close=True)

        def _admin(self):
            q = self.path.split("?")[1] if "?" in self.path else ""
            tok = ""
            for pair in q.split("&"):
                if pair.startswith("token="):
                    tok = pair[6:]
            if app.trust:
                user = (self.headers.get(app.user_header) or "").strip()
                if not app.admin_user or not secrets.compare_digest(user, app.admin_user):
                    self._404()
                    return
            elif not secrets.compare_digest(tok, app.admin_token):
                self._404()
                return
            seen = app.presence.rows()
            rows = []
            for who in app.annotators:
                s = seen.get(who)
                rows.append(f"<tr><td>{who}</td>"
                            f"<td>{'—' if not s else s['first']}</td>"
                            f"<td>{'—' if not s else s['last']}</td>"
                            f"<td>{0 if not s else s['opens']}</td></tr>")
            html = ("<!DOCTYPE html><meta charset='utf-8'>"
                    "<title>annotation presence</title>"
                    "<style>body{font:14px system-ui;background:#0f1115;color:#e6e8ee;"
                    "padding:24px}table{border-collapse:collapse}"
                    "td,th{border:1px solid #2a2f3a;padding:6px 10px;text-align:left}"
                    "th{color:#9aa3b2;font-weight:600}</style>"
                    f"<h1 style='font-size:16px'>访问情况 · {app.set['set_zh']}</h1>"
                    "<p>这里没有答案，也不会有：答案只存在各自浏览器里。这张表只回答"
                    "“链接有没有被打开”，重启即清零。</p>"
                    "<p>要知道进度，问标注员；要算 kappa，等他们把导出的文件发回来。</p>"
                    "<table><tr><th>标注员</th><th>首次打开</th><th>最近一次</th>"
                    "<th>打开次数</th></tr>" + "".join(rows) + "</table>")
            self._send(200, html)

    return Handler


def gen_password(groups=4, size=4):
    """A password that survives being read aloud over a phone.

    Excludes 0/O and 1/l/I because the value is going to be typed by hand from a chat
    message, and a mistyped character here looks like "the password is wrong".
    """
    alphabet = "abcdefghjkmnpqrstuvwxyzACDEFGHJKLMNPQRSTUVWXYZ23456789"
    return "-".join("".join(secrets.choice(alphabet) for _ in range(size))
                    for _ in range(groups))


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))  # no packet is sent; this just picks a route
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def main():
    ap = argparse.ArgumentParser(
        description="Serve an annotation packet over HTTP. The server stores nothing.")
    ap.add_argument("--packet", default="annotation",
                    help="packet directory written by tools/make_annotation_packet.py")
    ap.add_argument("--set", default="main", choices=["main", "pilot"])
    ap.add_argument("--annotator", action="append", default=[],
                    help="annotator name; repeat for each person (e.g. --annotator A)")
    ap.add_argument("--token", action="append", default=[],
                    help="pin a token: --token A=secret (overrides the token file)")
    ap.add_argument("--tokens-file", default="annotation/tokens.json",
                    help="json file holding the annotator tokens and the admin token, "
                         "so a restart keeps the same links; created on first run. "
                         "Empty string disables it (tokens then change every start)")
    ap.add_argument("--admin-token", default="", help="token for /admin?token=...")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--host", default="0.0.0.0",
                    help="0.0.0.0 exposes it on the LAN; 127.0.0.1 keeps it local")
    ap.add_argument("--trust-remote-user", action="store_true",
                    help="take the annotator from a reverse-proxy header instead of a "
                         "token (Authelia/oauth2-proxy). Refused unless --host is loopback")
    ap.add_argument("--remote-user-header", default="Remote-User",
                    help="header the proxy sets to the authenticated user")
    ap.add_argument("--admin-user", default="",
                    help="with --trust-remote-user: which SSO user may open /admin")
    ap.add_argument("--password", default=os.environ.get("ANNOTATE_PASSWORD", ""),
                    help="shared password required for every route (HTTP Basic). "
                         "Prefer the ANNOTATE_PASSWORD env var: a value passed here is "
                         "visible in `ps` to anyone on the host. If empty, a random one "
                         "is generated and printed")
    ap.add_argument("--no-password", action="store_true",
                    help="serve without a password: anyone holding a link can read the "
                         "page. Only for a port nothing else can reach")
    args = ap.parse_args()
    generated = ""
    if not args.password and not args.no_password:
        generated = gen_password()
        args.password = generated
    if args.password and len(args.password) < 8:
        sys.exit("[fatal] --password must be at least 8 characters; this gate is "
                 "exposed to whatever can reach the port")
    if not args.annotator:
        sys.exit("[fatal] pass at least one --annotator (e.g. --annotator A --annotator B)")
    if args.trust_remote_user and args.host not in ("127.0.0.1", "localhost"):
        # Fail closed: a header is only trustworthy if the network guarantees who set
        # it. Bound to loopback, the only writer is the proxy in front of us.
        sys.exit(f"[fatal] --trust-remote-user requires --host 127.0.0.1 "
                 f"(got {args.host!r}); otherwise anyone who reaches the port can "
                 f"choose their own identity")
    if args.trust_remote_user and args.admin_user and \
            args.admin_user not in args.annotator:
        sys.exit("[fatal] --admin-user must also be one of --annotator")

    app = App(args)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    host = lan_ip() if args.host in ("0.0.0.0", "::") else args.host
    print(f"serving set {args.set!r}: {len(app.items)} items, "
          f"{len(app.cards)} classes")
    print("this process stores nothing: answers stay in each annotator's browser")
    if generated:
        print(f"password: {generated}")
        print("  (generated for this run — send it with the links. Restarting makes a")
        print("   new one, so set ANNOTATE_PASSWORD to keep it fixed.)")
    elif app.password:
        print("password: required (HTTP Basic, every route)")
        if "--password" in sys.argv:
            print("  [warn] passed on the command line, so it is visible in `ps`; "
                  "use ANNOTATE_PASSWORD instead")
    else:
        print("password: NONE — anyone who reaches this port can read the page")
    print()
    if app.trust:
        print(f"  identity from header {app.user_header!r} (proxy mode)")
        for who in app.annotators:
            print(f"  annotator {who}:  http://{host}:{args.port}/  (as {who} via proxy)")
        if app.admin_user:
            print(f"  presence:  http://{host}:{args.port}/admin  (as {app.admin_user})")
    else:
        for tok, who in sorted(app.tokens.items(), key=lambda kv: kv[1]):
            print(f"  annotator {who}:  http://{host}:{args.port}/{tok}/")
        print(f"  presence (no answers): "
              f"http://{host}:{args.port}/admin?token={app.admin_token}")
        if app.token_file and app.tokens_from_file:
            print(f"  links are stable: reused from {app.token_file}, so a restart "
                  f"keeps these URLs")
        elif app.token_file:
            print(f"  links saved to {app.token_file}; a restart reuses them")
    print("\n  one link per person. When they finish they export a JSONL and send it")
    print("  back: put it in annotations/ and run tools/kappa.py. Ctrl-C to stop.\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
