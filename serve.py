"""Read-only training results and persistent Pinochle tables."""
import argparse
from contextlib import ExitStack
from functools import lru_cache
import os
from threading import Thread
import ipaddress
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit
from zipfile import BadZipFile

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css"),"/run": ("index.html","text/html"),
          "/overview": ("overview.html","text/html"),"/overview.css":("overview.css","text/css"),
          "/overview.js":("overview.js","text/javascript"),"/cards.js":("cards.js","text/javascript"),
          "/play":("play.html","text/html"),"/play.css":("play.css","text/css"),
          "/play.js":("play.js","text/javascript"),"/score.js":("score.js","text/javascript")}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def panels(run):
    path = run / "evals.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_bytes().splitlines(keepends=True)
            if line.endswith(b"\n")]


@lru_cache(maxsize=1024)
def paired_counts(path, modified, expected):
    """Adjacent rows share a deal stream. The learner plays NS first and EW second."""
    import numpy as np

    results = {}
    with np.load(path, allow_pickle=False) as archive:
        for name, matches, wins, cutoffs in expected:
            games = archive[name]
            if games.shape != (matches, 9) or matches % 2:
                raise ValueError("Incomplete paired evaluation")
            winners = games[:, 8].reshape(-1, 2)
            won = winners == [0, 1]
            timeout = winners == -1
            if (won.sum() != wins or timeout.sum() != cutoffs
                    or not np.isin(winners, [-1, 0, 1]).all()):
                raise ValueError("Inconsistent paired evaluation")
            # A timeout cannot be counted as either a win or a loss.
            valid = won[~timeout.any(axis=1)]
            losses, second, first, both = np.bincount(2*valid[:, 0]+valid[:, 1], minlength=4).tolist()
            results[name] = dict(both=both, first=first, second=second, neither=losses,
                                 excluded=len(won)-len(valid))
    return results


def attach_pairs(run, reports):
    for panel in reports:
        path = run / f"paired-{panel['checkpoint']:04}.npz"
        try:
            expected = tuple((r['name'], r['matches'], r['wins'], r['cutoffs']) for r in panel['rows'])
            results = paired_counts(path, path.stat().st_mtime_ns, expected)
        except (OSError, KeyError, ValueError, BadZipFile, EOFError):
            # Keep a gap for unavailable pairs without losing unrelated training data.
            continue
        for row in panel['rows']:
            row['pairs'] = results[row['name']]


def listing():
    return sorted(p.parent.name for p in RUNS.glob("*/config.json")
                  if re.fullmatch("[a-zA-Z0-9_-]+", p.parent.name))


def api(path, default):
    if path == "/api/runs":
        names=listing()
        summary=[]
        for name in names:
            run=RUNS/name
            cfg=read(run/'config.json')
            if not cfg.get('architecture') or not (run/'status.json').exists():
                continue
            state=read(run/'status.json')
            summary.append(dict(name=name,start=cfg['plan']['start'],parameters=cfg['parameters'],
                                state=state['state'],seen=state['now'],plan=cfg['plan']))
        summary.sort(key=lambda r:(-r['start'],-r['parameters']))
        return dict(runs=names,default=default or (summary[0]['name'] if summary else None),summary=summary)
    match = re.fullmatch(r"/api/([a-zA-Z0-9_-]+)(?:/([0-9]{1,8}))?", path)
    if not match or match[1] not in listing():
        raise FileNotFoundError
    run = RUNS / match[1]
    reports = panels(run)
    if reports and reports[-1]["panel"] == "Fresh" and (run / "auction.json").exists():
        reports[-1]["rows"][0].setdefault("auction", read(run / "auction.json"))
    if match[2]:
        cp = int(match[2])
        if not any(r["checkpoint"] == cp for r in reports):
            raise FileNotFoundError
        return read(run / f"replay-{cp:04}.json")
    audit = run / "fourth-bids.json"
    if audit.exists():
        bids = read(audit)
        for panel in reports:
            row = bids.get(str(panel["checkpoint"]))
            if row and (row["step"], row["matches"]) == (panel["step"], panel["matches"]):
                panel["fourth"] = row
    config = read(run / "config.json")
    plan=config.get("plan", {})
    mixed = run / "mixed.json"
    if run.name=="Population" and mixed.exists():
        results = read(mixed)
        for panel in reports:
            row = results.get(str(panel["checkpoint"]))
            if row and (row["step"],row["matches"])==(panel["step"],panel["matches"]):
                panel["mixed"] = row
    if (plan.get("benchmarks") or plan.get("history_trial")) and plan.get("match_cap"):
        attach_pairs(run, reports)
    status = run / "status.json"
    return dict(config=config, evals=reports,
                status=read(status) if status.exists() else dict(state="Starting", hands=0, step=0))


def lan_interface(address):
    nic = ipaddress.IPv4Interface(address)
    private = ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')
    if not 16 <= nic.network.prefixlen <= 30 or not any(
            nic.network.subnet_of(ipaddress.IPv4Network(cidr)) for cidr in private):
        raise ValueError('Specify a private LAN address with its /16 to /30 subnet prefix')
    return nic


class Dashboard(ThreadingHTTPServer):
    rooms = None
    invite_base = None
    hostname = None

    def verify_request(self, request, client_address):
        return ipaddress.IPv4Address(client_address[0]) in self.network


class Handler(BaseHTTPRequestHandler):
    def log_request(self, code='-', size='-'):
        if self.path != '/play-api' or code != 200:
            super().log_request(code, size)

    def do_POST(self):
        if self.path != '/play-api' or self.server.rooms is None:
            return self.send_error(404)
        ip, port = self.server.server_address
        host = self.headers.get('Host')
        hosts = {f'{ip}:{port}', f'localhost:{port}'}
        if self.server.hostname:
            hosts.add(f'{self.server.hostname}.local:{port}')
        if (host not in hosts
                or self.headers.get('Origin') != f'http://{host}'
                or self.headers.get_content_type() != 'application/json'):
            return self.send_error(403)
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 1024:
                return self.send_error(400)
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                return self.send_error(400)
            reply = self.server.rooms.request(body)
            if reply.get('code') and not reply['private'] and self.server.invite_base:
                reply['invite'] = self.server.invite_base + reply['code']
        except (ValueError, RecursionError) as exc:
            reply = dict(error=str(exc))
        except sqlite3.Error:
            reply = dict(error='Room could not be saved. Please retry.')
        except OSError:
            reply = dict(error='Bot unavailable. Choose another model.')
        self.reply(json.dumps(reply).encode(), 'application/json')

    def do_GET(self):
        path = urlsplit(self.path).path
        try:
            if path == '/play' and not self.server.rooms:
                return self.send_error(404)
            if self.server.invite_base and re.fullmatch(r'/invite/[A-Z2-9]{6}\.svg', path):
                import qrcode
                from qrcode.image.svg import SvgPathImage
                url = self.server.invite_base + path[8:14]
                content_type = 'image/svg+xml'
                data = qrcode.make(url, image_factory=SvgPathImage).to_string()
            elif path == '/play-models' and self.server.rooms:
                from echo_player import play_options
                content_type = 'application/json'
                data = json.dumps(list(play_options())).encode()
            elif path in STATIC:
                name, content_type = STATIC[path]
                data = (ROOT / "web" / name).read_bytes()
            else:
                content_type = "application/json"
                result = api(path, self.server.default)
                if path == '/api/runs' and self.server.rooms:
                    result['play'] = self.server.rooms.instance
                data = json.dumps(result).encode()
        except FileNotFoundError:
            self.send_error(404)
            return
        except (OSError, ValueError):
            self.send_error(503)
            return
        self.reply(data, content_type)

    def reply(self, data, content_type):
        self.send_response(200)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?")
    parser.add_argument("--port", type=int, default=10003)
    parser.add_argument("--overview",action="store_true",help="Open the GPU comparison dashboard at /")
    parser.add_argument("--with-loopback",action="store_true",help="Share LAN rooms with the loopback dashboard")
    parser.add_argument("--interface",type=lan_interface,help="Private LAN interface in CIDR notation")
    parser.add_argument("--hostname",help="Optional mDNS host label for the LAN interface")
    args = parser.parse_args()
    if args.hostname and (not args.interface or not re.fullmatch(r'[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?',args.hostname)):
        parser.error("--hostname needs --interface and a valid single DNS label")
    rooms = None
    if args.overview:
        STATIC["/"]=STATIC["/overview"]
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
        from rooms import Rooms
    nic = args.interface or ipaddress.IPv4Interface('127.0.0.1/32')
    with ExitStack() as stack:
        def listen(address):
            http = stack.enter_context(Dashboard((str(address.ip),args.port),Handler))
            http.network, http.default = address.network, args.name
            if args.interface and args.overview:
                http.invite_base = f'http://{nic.ip}:{args.port}/play#'
            print(f"http://{address.ip}:{http.server_port}/", flush=True)
            return http
        server = listen(nic)
        server.hostname = args.hostname.lower() if args.hostname else None
        local = listen(ipaddress.IPv4Interface('127.0.0.1/32')) if args.interface and args.with_loopback else None
        if args.overview:
            server.rooms = Rooms(RUNS / f'play-{args.port}')
        if local:
            local.rooms = server.rooms
            Thread(target=local.serve_forever, daemon=True).start()
            stack.callback(local.shutdown)
        zc = None
        if server.hostname:
            try:
                from zeroconf import IPVersion, ServiceInfo, Zeroconf
                zc = Zeroconf(interfaces=[str(nic.ip)], ip_version=IPVersion.V4Only)
                service = ServiceInfo('_http._tcp.local.', 'Pinochle._http._tcp.local.',
                                      server=f'{server.hostname}.local.', addresses=[nic.ip.packed],
                                      port=server.server_port)
                zc.register_service(service)
                print(f"http://{server.hostname}.local:{server.server_port}/", flush=True)
            except Exception as error:
                print(f"Use the numeric address. mDNS failed with {error}", flush=True)
        try:
            server.serve_forever()
        finally:
            if zc:
                zc.close()
